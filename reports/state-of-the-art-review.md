# Which designs should be compared?

The [20 December 2026 version](https://github.com/BurnyCoder/hyperconnections-attention-residuals-diffusion-llm/blob/a15890cac4a6dd476ac59da40cfdcdc8807f592d/reports/state-of-the-art-review.md) records the initial comparison. This page also documents the fifth design and implementation checks. For subsequent experiments see [progress](progress.md), [all monitored comparisons](validation-effects.md) and [held-out results](endpoints.md).

See the [comparison of all eight combinations](combinations.md) for cited loss values, variant differences and the runs assigned to each comparison.

[Qin et al., Multi-Stream Attention Residuals, Table 2 and §4.4](https://arxiv.org/html/2610.13630v1#S4.SS4) report a direct comparison on a 10B mixture-of-experts language model. The [transcribed values](../results/literature/pairings.json) below are the paper’s results on the Pile.

| Residual method | Reported Pile loss ↓ |
| --- | --- |
| Standard residuals | 1.898 |
| mHC | 1.871 |
| Block AttnRes | 1.867 |
| **mHC + Block AttnRes (direct sum)** | 1.861 |
| MSAR (separate method) | 1.847 |

The direct sum lowered loss by 0.006 relative to AttnRes alone. Its improvement over standard residuals was 0.037, less than the 0.058 sum of the separate gains. Table 2 gives no uncertainty interval for the difference.

**How strong is the precedent?** The direct sum has a published result. The search found related versions of the other two pairings and no verified test of all three together in a text denoiser. The contribution we can defend is the controlled comparison. Priority remains uncertain.

[Alimaskina et al.](https://arxiv.org/html/2610.18407v1#A2) tested mHC-lite in masked text diffusion. A [Kairos checkpoint](https://huggingface.co/ffurfaro/kairos/blob/5b3d67cef3bc54003c0846a417ae9feaa4da3d73/README.md#L36-L47) supports a trained variant of attention across layers with denoising. Its [architecture](https://huggingface.co/ffurfaro/kairos/blob/5b3d67cef3bc54003c0846a417ae9feaa4da3d73/modeling.py#L251-L328) and the paper’s [separate single-sentence ablations](https://arxiv.org/html/2610.12495v1#S5.SS1) leave the held-out benefit of canonical Block AttnRes unresolved.

**Distinguish related methods.** The authors’ [main MSAR method](https://arxiv.org/html/2610.13630v1#S3.SS2) builds views of previous layers with convolutions and combines them with learned weights. [Dual Attention Residuals](https://arxiv.org/html/2607.18730v1#Sx3) weights each stream’s own historical values using keys from the opposite stream. Neither implements the direct sum of mHC and Block AttnRes.

**Adaptation for this study.** The [local hybrid](../src/residual_lab/model.py) uses the same sublayer output for both histories. At the output head it adds the average of the mHC streams to the final AttnRes read before normalization. The [authors’ repository snapshot](https://github.com/jianke0604/MSAR/tree/b4146055fde73cd81caddf667800f5af1af71b10) and [code release discussion](https://github.com/jianke0604/MSAR/issues/2) leave this part of the hybrid unspecified.

## What changes when the objective changes?

The [masked residual study, Tables 4 and 6](https://arxiv.org/html/2610.18407v1#A2) compares native cross-entropies. The standard-to-two-stream change is 3.605514 to 3.546667 for reconstruction and 3.018551 to 2.986202 for next-token prediction. The reconstruction score weights five corruption ratios equally. Each change describes its own objective, with different targets and available context. Their permutation-based routing also differs from the local iterative normalization. These figures cannot answer the present common-continuation question.

[Depth Memory, §3](https://arxiv.org/html/2610.18809v1#S3) is a framework that includes mHC and AttnRes. The paper’s Linear Depth Memory uses recursive least squares to update a fixed-size memory for each token. [Dual Attention Residuals](https://arxiv.org/html/2607.18730v1) retains two interacting histories. To limit total training cost, the [run matrix](../config/runs.csv) instead studies the published direct combination and one distinct way to recover multiple views from single summaries.

## Fifth design

**What this tests.** The direct hybrid maintains four mHC streams alongside a history of layer outputs. MSAR derives four views from each accumulated source. The comparison asks whether those views give better predictions than maintaining both histories.

**Storage matters.** [Qin et al., §3.4](https://arxiv.org/html/2610.13630v1#S3.SS4) describe storing single-stream summaries and expanding them on demand. Here [`Transformer.forward`](../src/residual_lab/model.py) calls [`Augment`](../src/residual_lab/residuals.py) when writing a source. The `completed` list retains the expanded views for reuse during the forward pass. Each subsequent sublayer reads them separately. The paper’s storage, pipeline communication and two-phase inference analysis therefore cannot be assumed for this implementation.

**Why include it.** [Qin et al., Table 2, rows 3–5](https://arxiv.org/html/2610.13630v1#S4.SS4) report Pile loss of 1.867 for Block AttnRes, 1.861 for the direct hybrid and 1.847 for Block MSAR in their 10B mixture-of-experts experiment. The 0.014 advantage over the hybrid motivates this test. It gives no reliable estimate for a small diffusion model on TinyStories.

**Reference choice.** Use [Xiaohan Qin’s NextTransformer contribution](https://github.com/Interactive-Active-AI/NextTransformer/commit/92e6f1c08b0f2a747b7de2a5886671bef685f438) for the residual operations and its [independent tests](https://github.com/Interactive-Active-AI/NextTransformer/blob/92e6f1c08b0f2a747b7de2a5886671bef685f438/tests/test_msar.py#L42-L179) for parity. The [benchmark notes](https://github.com/Interactive-Active-AI/NextTransformer/blob/92e6f1c08b0f2a747b7de2a5886671bef685f438/docs/src/content/docs/results/runs/msar.md#L11-L26) describe a different autoregressive backbone. Retain the study’s own backbone, optimizer and objectives. Check [license terms](https://github.com/Interactive-Active-AI/NextTransformer/blob/92e6f1c08b0f2a747b7de2a5886671bef685f438/LICENSE) and separate kernel notices before reuse.

**Grouping.** Use the [Table 2 configuration](https://arxiv.org/html/2610.13630v1#S4.SS4) with four views and four residual sublayers per group. That is two Transformer layers in the reference code. The six groups in the default backbone match the direct hybrid and Block AttnRes. The paper’s larger models used larger groups.

**Reads and writes.** Follow the [reference forward pass](https://github.com/Interactive-Active-AI/NextTransformer/blob/92e6f1c08b0f2a747b7de2a5886671bef685f438/nexttransformer/methods/msar/__init__.py#L29-L73). The first attention receives the embedding directly. Sum raw outputs within each depth group. Read from the embedding, completed sums and the current sum when nonempty. Use a separate convolution bank for the embedding and each nonterminal writer. The last feed-forward input plus its output goes to the shared final normalization and language head.

**Four views.** Keep the unmodified source and apply causal channel-wise convolutions with widths 4, 8 and 12. Each view attends independently over depth with normalized keys and raw values. Fuse the four retrieved vectors with input-dependent sigmoid gates. [Qin et al., Eqs. 9–17](https://arxiv.org/html/2610.13630v1#S3.SS2) give the equations. There is no persistent four-stream recurrence or Sinkhorn step in MSAR.

**Initialization and numerics.** Follow [the reference operations](https://github.com/Interactive-Active-AI/NextTransformer/blob/92e6f1c08b0f2a747b7de2a5886671bef685f438/nexttransformer/methods/msar/ops.py#L17-L73). Zero the convolution weights, depth queries and fusion biases. Initialize the fusion projection from a zero-mean normal distribution with standard deviation 0.006 and its learned scale at 0.01. Use the non-affine depth key normalization with epsilon 10⁻⁶ and handle a zero fusion vector before computing the reciprocal square root. Preserve the shared backbone’s normalization.

**Count the implemented model.** [Appendix C](https://arxiv.org/html/2610.13630v1#A3) counts a reader at each sublayer. The executable reference skips the first. With N = 2L residual sublayers (two per Transformer layer) and width d, use 24dN convolution parameters plus (20d + 5)(N − 1) reader parameters. For L = 12 layers (N = 24 sublayers) and d = 192 this adds 199,027 to 6,099,648, giving **6,298,675 parameters**. See the [archived tensor counts](../results/parameters.json) and [independent shape calculation](../tests/test_parameters.py). The [unused fallback configuration](../config/study.json) with eight layers (N = 16 sublayers), width 128 and feed-forward width 384 would give 2,318,027.

### Keep diffusion inputs separate

**Autoregressive.** Apply left-padded convolutions to the shifted input history. During cached generation retain the preceding 11 positions of each source before convolution. Reset history at document boundaries.

**Masked diffusion.** Apply the same directional convolutions to the corrupted sequence. Sequence attention remains bidirectional. Rebuild all source views after each reveal because the hidden states of earlier tokens can change. Keeping the original convolution direction is a study choice.

**Block diffusion.** Adapt [FLARE Appendix A.3.1, Eqs. 19–20](https://arxiv.org/pdf/2606.01774v2#page=34), [Algorithms 9–10](https://arxiv.org/pdf/2606.01774v2#page=35) and the [reference kernel](https://github.com/yuchen-zhu-zyc/HybridDiffusion/blob/6ca547aebb72bfe897e80e0a683c776789e5f38c/torchtitan/models/qwen3_5/model/block_gated_delta_rule/block_short_conv_ops.py#L56-L95) to the [BD3 training mask](https://arxiv.org/html/2503.09573v3#S3.SS2). Clean positions read clean history. A noisy position reads noisy values up to itself in its current block and clean history before that block. The [PyTorch path](../src/residual_lab/residuals.py) prepends clean tails, while the [Triton path](../src/residual_lab/msar_gpu.py) selects the source at each lag. Both use zeros at sequence start and avoid convolving across the join between noisy and clean buffers.

**Example.** With zero-based indices, a width-four read at noisy position 17 uses clean positions 14 and 15 and noisy positions 16 and 17. Gradients through allowed clean context remain active. During [denoising](../src/residual_lab/score.py), the committed clean prefix stays fixed. After finishing a block, replay the completed tokens once to advance the attention cache and convolution histories.

## Where the engineering evidence differs

The [independent small reproduction](https://daiwk.github.io/auto-research/reproductions/2610.13630-msar/README-en/) and [its source](https://github.com/daiwk/auto-research/blob/cce76eb4367df44fbb17cf5914fa02141b6516aa/src/auto_research/foundation_models/oct12_mechanisms.py#L100-L182) use identity-initialized convolution taps and a different terminal sum. [Another implementation](https://github.com/pilot7747/bux/blob/03d5031fcc842ae4a4992921356af31b1bceaee0/src/bux/export/hf/residual.py#L293-L360) illustrates why the convolution tails must travel with the attention cache. We follow the author's [published code](https://github.com/Interactive-Active-AI/NextTransformer/blob/92e6f1c08b0f2a747b7de2a5886671bef685f438/nexttransformer/methods/msar/__init__.py#L29-L73) in this study. Our input masks, dense backbone and training schedule remain controlled adaptations.

## Efficiency claims

The [local MSAR controls](../src/residual_lab/diagnose.py) change a frozen model at evaluation. [Copies](../src/residual_lab/residuals.py) replaces all filtered views with the raw source. Average replaces the learned gated sum with an arithmetic mean, changing the scale as well as relative weighting. Neither intervention estimates the outcome of retraining a reduced architecture.

The [MSAR scaling curves](https://arxiv.org/html/2610.13630v1#S4.SS3) are fitted iso-loss estimates. FLOP overheads assume particular implementations. [The author distinguishes arithmetic from elapsed time](https://github.com/jianke0604/MSAR/issues/2). Measure complete training updates, latency, throughput, memory, prediction targets and the clean block commits on the actual device. The [DUEL reference](https://arxiv.org/html/2603.01367v3#S3) makes the reveal policy part of the measured distribution. Parallel samples and matched continuation likelihood answer different questions.

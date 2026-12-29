# Independent review of data selection and information leakage

The question is whether training had access to the evaluation answers, either through overlapping data or through a path in the scoring code. This review uses the [registered protocol](../preregistration.md), [pinned sources](../../config/sources.json), local corpus, archived evidence and static code inspection. It includes no model calls, tokenizer fitting or GPU work.

**Finding.** The independent search recovered exactly the [frozen exclusions](../../results/data/manifest.json). No retained cross-split pair met the registered criteria. I found no split or masking error that would require replacement runs. Test reuse across waves limits claims about independent replication.

## What was fixed before training

The [initial registration](https://github.com/BurnyCoder/hyperconnections-attention-residuals-diffusion-llm/commit/bf0b68d84efb5171a6ad8875f1fb3d6271bde65d) specified deterministic hash sampling. The [first implementation](https://github.com/BurnyCoder/hyperconnections-attention-residuals-diffusion-llm/commit/e9b32dab502403b91b7d7fa868da7550de7ae410) supplied the exact hash function, input string and integer conversion before the [panel freeze](https://github.com/BurnyCoder/hyperconnections-attention-residuals-diffusion-llm/commit/f3780a5a9d876763841fde1fbc58c82255a172c2). The written registration alone does not determine the exact rows.

The [TinyStories GPT-4 Clean card](https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean/blob/0397e27157956705a0260709da3095bb9c43d6a7/README.md#suggested-splits-by-row-index-data-is-pre-shuffled) gives ordered ranges for test, validation and training. The [corpus builder](../../src/residual_lab/corpus.py) follows them before forming any windows. The [FineWeb-Edu shard](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) contributes a length-filtered, domain-limited sample from its initial rows. The [panel coordinates](../../results/data/transfer.json) identify the source pages. This supports a transfer check on those pages. It cannot characterize all educational web text.

## Independent duplicate screen

The protocol defines a conflict as normalized equality, a shared sequence of at least 50 words, or a Jaccard similarity of at least 0.8 between sets of five consecutive words. Jaccard similarity divides the number of shared elements by the number in either set. These are [study thresholds](../preregistration.md#data-boundaries) motivated by [Lee et al.](https://aclanthology.org/2022.acl-long.577/). The [production code](../../src/residual_lab/overlap.py) uses ranked prefixes in place of the proposed bottom-k sampling.

The [independent checker](../../scripts/check_frozen_splits.py) reconstructs the protected pool from the source files. It compares all protected rows against each other and every training candidate against that pool. For a protected set of size $n$, meeting the threshold requires at least $0.8n$ shared elements because the union contains the entire protected set. Thus any subset of $s$ protected elements must yield at least $s-\lfloor n/5\rfloor$ hits. The checker indexes more than one fifth of each set and searches every query position. Repeated query elements can add candidates. The final comparison uses the actual sets.

For long spans, matching first and last five-word groups at the required separation is necessary. A candidate still has to match on the words. Hash collisions can increase work. The checker verifies protected set cardinalities against strings and checks every protected row against itself. Synthetic cases include exact equality at the Jaccard threshold and a match at the final possible span position.

Every [verified conflict](../../results/independent-audit/2026-12-29/splits.json) shared a long span. None was an exact document duplicate or reached the Jaccard threshold. Training conflicts were with reserved stories. Conflicts within the protected pool were between web candidates. The record identifies the rejected story rows and maps rejected web pool indices back to source rows. Its pair totals describe the search space covered by the filters. Full word comparisons were needed only for candidates.

This screen tests direct pairs. It does not rule out common short phrases, paraphrases, or dependence from shared story templates. It does not check all training rows against one another. The [complete continuation search](../../results/data/target-overlap.json) asks another question, whether a scored token sequence appeared inside a scheduled training crop.

## What actually entered the packed corpus

The [verification script](../../scripts/check_frozen_splits.py) checked the source file digests, decoded the packed token IDs back to ASCII bytes and compared every eligible story with its indicated source row, including the document boundaries. All matched. Every packed row was retained and in the training range. Regenerating the permutation and crop offsets for each seed reproduced the full [saved schedules](../../results/data/manifest.json). [Shared training passages across seeds](../../results/data/exposure.json) are expected under sampling from the same pool.

The [tokenizer fitting path](../../src/residual_lab/corpus.py) passes only retained training stories to the trainer, before rejecting stories too short for a crop. A frozen vocabulary and matching decoded text are consistent with that code. They cannot establish the exact historical fitting inputs or rule out reuse of a pre-existing tokenizer file. This check also does not repeat the eligibility decision for every discarded short story.

## Data flow and masking

- [Training](../../src/residual_lab/train.py) slices the saved seed order by optimizer update. [Corruption](../../src/residual_lab/objective.py) depends on the seed, update and unit size. Validation is monitored, including the first model’s progress check. The [role intervention](../../src/residual_lab/diagnose.py) uses separate calibration and measurement rows within validation. These are development diagnostics.
- In the [scorer](../../src/residual_lab/score.py), autoregressive inputs are shifted by one token under causal attention. The masked model starts with the entire suffix hidden. Each selected group is scored before its reference tokens enter the input. Free generation receives only the prefix. This distinction is essential for interpreting [policy-specific likelihood](https://arxiv.org/html/2603.01367v3#S3).
- The [packed attention mask](../../src/residual_lab/model.py) lets a noisy block see its own noisy positions and strictly earlier clean blocks. Clean blocks cannot attend to noisy inputs or later clean blocks. This agrees with [Block Diffusion, Appendix B.6](https://arxiv.org/html/2503.09573v3#A2.SS6) and [PyTorch’s Boolean mask convention](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html). The [MSAR filters](../../src/residual_lab/residuals.py) and [optimized indexing](../../src/residual_lab/msar_gpu.py) use earlier clean blocks when a lag crosses the left edge of a noisy block. The scorer commits clean context only after completing a block.

I found no direct route to an unrevealed target in these definitions. Static inspection cannot certify runtime memory access or establish that a specific checkpoint emitted the recorded probabilities.

## Test reuse and reproducibility

The [first freeze](../../results/frozen-checkpoints.json) covers a prefix of the [run order](../../config/runs.csv). Its scores were already available when the [remaining runs](../../config/continuation.json) were authorized. I compared the two rosters in order, the protected file digests, training completion times, [second freeze](../../results/continuation-checkpoints.json), evaluation timestamps, weight identifiers and panel hashes. Each cohort completed training before its own freeze and started evaluation after it. The continuation used the same test and transfer panels. The [first evaluation](../../results/T01/evaluation.json) predates [continuation training](../../results/T20/train.json).

The completed matrix tests consistency across the scheduled seeds. It gives no independent replication on fresh documents. A change motivated by these scores would require new held-out documents for confirmation. See [Lones on test leakage and sequential overfitting](https://arxiv.org/html/2108.02497).

With the original local corpus and source files in the [configured paths](../../docs/guide.md#get-the-code-and-data), run the following from the repository root. The command reads the source files and writes a separate [screening record](../../results/independent-audit/2026-12-29/splits.json). It does not prepare data, fit a tokenizer, load checkpoints or modify any source archive.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --frozen python scripts/check_frozen_splits.py
```

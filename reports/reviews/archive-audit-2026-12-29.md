# Independent scientific review of the archived residual study

29 December 2026 · [Revision reviewed](https://github.com/BurnyCoder/hyperconnections-attention-residuals-diffusion-llm/tree/719ea93b9118ecc768a6f0b71933cab57e361b57) · [Protocol](../preregistration.md) · [Coverage and checks](../../results/independent-audit/2026-12-29/coverage.json)

**Recommendation — retain the narrow likelihood result. Require a redesigned evaluation before claiming two-fact reasoning.** The trained hybrid improved on plain residuals more under masked diffusion than under autoregression (AR) on this story panel. The design does not establish an advantage across training seeds, a benefit over both components, or an explanation for the effect. I found no defect in the inspected training equations or data split that warrants discarding these checkpoints or retraining them.

## What survives an independent calculation?

The [scoring rule](../preregistration.md#primary-endpoint) reveals the true continuation in a fixed left-to-right order. It measures the log loss of that policy, distinct from the training objective and parallel sampling. Each row uses nats per target token, equally weighted matched seeds and whole documents paired across models. The [intervals](../../results/analysis.json) describe document variation with checkpoints held fixed. Secondary intervals are descriptive.

| Story contrast | Estimate | Paired 95% document interval | Interpretation |
|---|---:|---:|---|
| Masked gain minus AR gain | +0.01148 | [+0.00700, +0.01609] | Meets the conditional direction rule |
| Masked plain minus hybrid | +0.03670 | [+0.03306, +0.04041] | Absolute improvement |
| AR plain minus hybrid | +0.02523 | [+0.02214, +0.02844] | Also improves |
| Masked mHC minus hybrid | -0.00393 | [-0.00708, -0.00071] | Fails to beat both components |
| Masked AttnRes minus hybrid | +0.01088 | [+0.00761, +0.01415] | Lower loss for the hybrid |
| Masked interaction S | -0.02976 | [-0.03437, -0.02535] | Less gain than the sum of separate gains |
| Masked S minus AR S | -0.02394 | [-0.03037, -0.01769] | More negative for masked diffusion |
| Masked hybrid minus MSAR | -0.00604 | [-0.00987, -0.00226] | Misses the transfer prediction for MSAR |
| Block gain minus AR gain | +0.01356 | [+0.00911, +0.01796] | Secondary comparison |

**Major limitation — replication.** The primary differences by seed are 17 (+0.028495), 29 (+0.005746), 43 (+0.000193). The mean exceeds the practical reference ln(1.01) = 0.00995, but its interval includes smaller improvements. The exploratory paired seed t interval is [-0.02577, +0.04873] (two-sided p = 0.316). Omitting seed 17 leaves a document interval of [-0.00255, +0.00857]. Omitting a single story made seed 43 nonpositive in 31 of 2,048 checks. The pooled sign never changed. These [post hoc sensitivity checks](statistical-inference-2026-12-29.md) do not replace the full sample.

**Major limitation — construct validity.** A rule reading placement, word identities and order solved 128/128 container-change pairs without binding containers to places. Swapping the subjects of the location sentences reversed every answer and left the rule at 0/128. The [counterexample](../template-cues.md) establishes that the task permits a shortcut. It cannot identify what the models computed. The other templates mention only the correct candidate. A shared fact-removed prompt cannot produce two strict opposite preferences. Preserve the observed scores, but test both assignments, both sentence orders and unseen templates on fresh examples before inferring deduction. See [HANS](https://aclanthology.org/P19-1334/) and [CheckList](https://aclanthology.org/2020.acl-main.442/).

**Selection and multiplicity.** The [first 25 runs](../../results/frozen-checkpoints.json) and [remaining 20](../../results/continuation-checkpoints.json) exhaust the ordered matrix. The [continuation decision](../amendments.md#completing-the-registered-matrix-after-seeing-test-scores) came after the first results became public. Reusing the panel limits independent confirmation. The previous explorer named a subset of unadjusted seed tests robust. Of 21 exploratory story tests, 11 pass an unadjusted 5% threshold and none passes Holm or Benjamini–Hochberg correction. The [separate paired document family](../pairwise.md) has 8 of 12 Holm rejections. These tests address different populations. The full seed family is now exposed. I found no omitted scheduled cell or evidence of deliberate score manipulation. Logs cannot exclude unrecorded trials, test access or intent.

## Controls, confounders and generalization

* **Mechanism.** Swap-minus-match loss was positive in 6 of 6 [validation diagnostics](../interventions.md), ranging from 0.13044 to 1.64324 nats per masked token. This meets the directional prediction about replacing gates. It cannot establish that role-specific routing caused the story gain. Read removal changes scale as well as information. [Derivations and comparison to reference implementations](methods-2026-12-29.md) cover visibility, cache boundaries, finite Sinkhorn normalization, the depth read and MSAR gradients.
* **Fairness.** Plain residuals, separately trained components, the hybrid and MSAR share the [training schedule](../../results/schedule.json). Capacity, processed tokens, supervised targets and wall time differ. The [cost ledger](../compute.md) describes the implementations and includes recovery effects. The fixed optimizer and scale leave tuning sensitivity unresolved. A follow-up should match capacity and compute separately, vary the learning rate under equal search budgets, and precommit fresh seeds and panels before tuning.
* **Leakage.** Independent [source checks](data-integrity-2026-12-29.md) recovered 10 training exclusions and 5 protected exclusions. No retained cross-split pair met the registered criteria. The scheduled windows had 0 exact target hits. Short common phrases and paraphrases remain possible. The [web panel and ASCII subset](../endpoints.md) have different text distributions and overlapping membership. The web contrast has mixed seed signs. The [window split](../window-scope.md) is observational.
* **Presentation.** The [forest plot](../../src/residual_lab/heldout_plot.py) compares paired effects on a common scale. The [seed plot](../../src/residual_lab/seed_plot.py) separates checkpoint-specific uncertainty from training variation. Reading only pooled intervals or treating illustrative power as measured reproducibility would overstate the evidence. See the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist).

## Scope and reproducibility

The [statistical checker](../../scripts/check_statistics.py) reconciled 45 runs, 2,949,120 story and 1,474,560 web token scores, 23,040 recorded question pairs, 80,640 timed samples, 945 validation snapshots, 81 interventions and 2,050 intervals. The [training records](../../scripts/check_data.py) span 737,280 retained updates. Repeated prompts, shared panels and timed repeats are not independent replications.

The [release check](../../scripts/check_archive_release.py) inventories 2,321 original paths, protects 1,917 configuration, protocol and result files, and checks all 22 original inline figures and the video across README, summary and model card. It compares all explorer trajectories, story and web losses, strict pair scores and role contrasts with run records. Historical reviews were excluded as evidence. File coverage and link checks do not certify every sentence, remote URL or media frame.

**No model inference, training, tokenizer fitting or GPU execution in this review.** The [reproduction steps](../../docs/guide.md#audit-without-training-or-inference) use saved scores and the existing corpus. These checks cannot independently regenerate predictions, establish that a given checkpoint emitted each record, verify compiled kernels, measure historical hardware use or validate live chat. No new run has been scheduled.

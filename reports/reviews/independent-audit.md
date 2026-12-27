# Independent review of the released study

2026-12-27 · [Study before review](https://github.com/BurnyCoder/hyperconnections-attention-residuals-diffusion-llm/tree/eb2d4e9f02382776f8ecf4600aea0525bc3d89ed) · [Checkpoint release](https://huggingface.co/BurnyCoder/diffusion-hyperconnections-attention-residuals-llm/tree/d6b2d9b1ec34dbf6a5bfc5a1dbc513dcbdb9f603/checkpoints) · [Coverage record](../../results/independent-audit/coverage.json) · [Corrections, sources and verification limits](independent-corrections.md)

## What survives independent calculation

The hybrid gained more over plain residuals in masked diffusion than in autoregression on the same stories. The difference in gains D was **+0.01148 nats/token**. Resampling the 2,048 stories in pairs gives a 95% interval of [+0.00700, +0.01609] conditional on the trained checkpoints. The separate absolute masked gain was +0.03670. The [decision rule](../preregistration.md#main-hypothesis-and-decision) distinguishes these questions. The [corrected implementation](../../src/residual_lab/analysis.py) reproduces the [frozen decisions](../../results/analysis.json).

Across 3 matched training seeds the exploratory 95% Student *t* interval was [-0.02577, +0.04873] with two-sided p = 0.316. Generalization to fresh runs remains uncertain. The [continuation](../amendments.md#completing-the-registered-matrix-after-seeing-test-scores) followed access to early test results. The masked hybrid also failed to beat both components on average. See the [statistical review](independent-statistics.md) for the secondary predictions, multiple comparisons and sensitivity assumptions.

The [calculation from archived scores](../../scripts/check_statistics.py) checked 2,949,120 story and 1,474,560 web token scores, 2,050 intervals, 23,040 paired probes and 80,640 timed generations. [Counts and estimates](../../results/independent-audit/statistics.json) refer to stored observations. Timing was not benchmarked again.

## Fresh validation inference

The [CPU replay](../../results/independent-audit/cpu-replay.json) used the first 16 saved examples from the final validation step of each of the 45 checkpoints. Local weights were matched by SHA-256 to the [first](../../results/frozen-checkpoints.json) and [second](../../results/continuation-checkpoints.json) freezes and the [Hub files](https://huggingface.co/BurnyCoder/diffusion-hyperconnections-attention-residuals-llm/tree/d6b2d9b1ec34dbf6a5bfc5a1dbc513dcbdb9f603/checkpoints). All models reused the same examples. This checks execution on a subset and supplies no new held-out estimate.

| Comparison with the archived batch | Observation |
|---|---:|
| Same most likely token given the true preceding tokens | 22,809 / 23,040 (99.00%) |
| Mean absolute difference in log probability of the reference token | 0.010069 nats |
| Largest absolute difference | 0.085707 nats (T10) |
| Exactly matching sampled continuations | 0 / 720 |

The [scorer](../../src/residual_lab/score.py) supplies true earlier tokens when scoring and feeds back its own sampled tokens when generating. Token agreement compares predictions across runs. Accuracy compares them with the reference. The [FP32 CPU path](../../src/residual_lab/reproduce.py) and [original CUDA path](../../src/residual_lab/train.py) differ in arithmetic and sampling environment. [PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html) does not guarantee identical CPU and GPU draws for a common seed. These comparisons cannot attribute the differences to any one cause. The earlier exact Hub matches refer to separate device-specific records such as [T01](../../results/T01/hub-replay.json).

The [hosted browser check](../../results/independent-audit/browser.json) separately compared T01, T05, T07, T43, T02 with CPU PyTorch on one dialogue prompt. All 16 greedy token choices and positions agreed for each. The largest absolute difference among the selected logits was 1.38e-05 against a tolerance of 0.002. The [comparison code](../../src/residual_lab/browser_verify.py) also checks tokenization. This exercise covers the residual designs and objectives individually, without testing their full Cartesian product or sampled dialogue quality.

## Data, methods and limits

- The [window analysis](../window-scope.md) separates continuations that reach the last document token from those that stop earlier. The [statistical checker](../../scripts/check_statistics.py) independently verifies all 48 exploratory group estimates and their document intervals. The [web subset correction](../audit-sensitivity.md#2-fineweb-edu-transfer-confounder-seen-bytes-prefix-unseen-bytes--clean-128-windows) uses actual bootstrap bounds to classify intervals.
- The [data review](independent-data.md) traces source splits, training exposure and exact matches using the [panel reconstruction](../../scripts/check_data.py). Exact matching cannot exclude partial overlap or paraphrases. For container changes, [archived preferences](../../results/independent-audit/data.json) include 5,257 strict repeats, 431 strict switches and 72 pairs with a tie. Both answers were correct in 186 of 5,760 model–pair observations. The same prompts recur across checkpoints.
- The [methods review](independent-methods.md) compares the objectives, masks, residual equations, normalization, interventions and scoring with primary sources. The [revised sensitivity analysis](../audit-sensitivity.md) uses the leave-one-out denominator and treats power calculations as scenarios. It cannot identify an optimizer or padding effect.
- The [inventory check](../../scripts/check_release.py) covers 2,300 original paths, including 1,910 unchanged configuration, protocol and result files. It checks all 65 original figure paths, 22 inline README images and the video link across the README, summary and model card. The 43 older review files remain historical records and were excluded as evidence. File coverage is distinct from verification of every sentence, source or code path. External links can change.
- No training, GPU execution, device-specific kernel validation or full model reevaluation was performed in this review. The [run ledger](../experiments/experiments.md) describes the original training and evaluation. No new training cost or device telemetry was measured.

## Reproduce the checks

Start at the repository root with the [locked environment](../../docs/guide.md). The first two commands below the environment setting check saved evidence without running a model. The release check requires the original Git history. The data and statistics scripts also require the [local corpus artifacts](../../results/data/manifest.json) and their pinned inputs.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --frozen python scripts/check_replays.py
uv run --frozen python scripts/check_release.py
uv run --frozen python scripts/check_data.py
uv run --frozen python scripts/check_statistics.py
```

For fresh inference choose a new output directory. This uses the pinned Hub copy of the same weights. Omit both Hub options to use local exports.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
$revision = "d6b2d9b1ec34dbf6a5bfc5a1dbc513dcbdb9f603"
Import-Csv config/runs.csv | ForEach-Object {
    uv run --frozen python -m residual_lab.reproduce $_.id --cpu --hub --revision $revision --record "tmp/new-replay/$($_.id).json"
    if ($LASTEXITCODE) { throw "Replay failed for $($_.id)" }
}
uv run --frozen python scripts/check_replays.py --collect tmp/new-replay --output tmp/new-replay/summary.json
```

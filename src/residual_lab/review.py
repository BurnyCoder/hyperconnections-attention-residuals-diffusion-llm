"""Publish the scope and limits of the CPU review from its evidence files."""

from .context import RESULTS, STUDY, read

HUB_REVISION = "d6b2d9b1ec34dbf6a5bfc5a1dbc513dcbdb9f603"


def cpu_note():
    """Short text for web, PDF and Markdown, using the same denominator in each edition."""
    cpu = read(RESULTS / "independent-audit/cpu-replay.json")["summary"]
    return (
        f"In an earlier replay of the first final-validation batch of each of {cpu['runs']} checkpoints, CPU predictions "
        f"matched the archived top token at {cpu['identical_predictions']:,} of {cpu['scores']:,} positions "
        f"given the true earlier tokens. Mean and maximum absolute differences in reference log probability "
        f"were {cpu['mean_abs']:.5f} and {cpu['max_abs']:.5f} nats. "
        f"Exactly {cpu['identical_samples']} of {cpu['examples']:,} sampled continuations matched. "
        "Different devices can produce different random draws with the same seed."
    )


def review():
    """Keep archived inference, fresh inference and statistical reconstruction distinct."""
    directory = RESULTS / "independent-audit"
    coverage = read(directory / "coverage.json")
    replay = read(directory / "cpu-replay.json")
    browser = read(directory / "browser.json")
    stats = read(directory / "statistics.json")
    tasks = read(directory / "data.json")["container"]
    checks = stats["checked"]
    d = stats["primary"]
    cpu = replay["summary"]
    rows = replay["records"]
    per_run, = {r["examples"] for r in rows}
    largest = max(rows, key=lambda row: row["max_abs"])
    browser_ids = ", ".join(r["id"] for r in browser["rows"])
    steps, = {len(r["ids"]) for r in browser["rows"]}
    git = f"https://github.com/{STUDY['github']}/tree/{coverage['base']}"
    hub = f"https://huggingface.co/{STUDY['repo']}/tree/{HUB_REVISION}"
    return f"""# Independent review of the released study

{browser["utc"][:10]} · [Study before review]({git}) · [Checkpoint release]({hub}/checkpoints) · [Coverage record](../../results/independent-audit/coverage.json) · [Corrections, sources and verification limits](independent-corrections.md)

## What survives independent calculation

The hybrid gained more over plain residuals in masked diffusion than in autoregression on the same stories. The difference in gains D was **{d["mean"]:+.5f} nats/token**. Resampling the {d["documents"]:,} stories in pairs gives a 95% interval of [{d["ci"][0]:+.5f}, {d["ci"][1]:+.5f}] conditional on the trained checkpoints. The separate absolute masked gain was {stats["masked_absolute_gain"]:+.5f}. The [decision rule](../preregistration.md#main-hypothesis-and-decision) distinguishes these questions. The [corrected implementation](../../src/residual_lab/analysis.py) reproduces the [frozen decisions](../../results/analysis.json).

Across {len(d["by_seed"])} matched training seeds the exploratory 95% Student *t* interval was [{stats["seed_t_ci"][0]:+.5f}, {stats["seed_t_ci"][1]:+.5f}] with two-sided p = {stats["seed_t_p"]:.3f}. Generalization to fresh runs remains uncertain. The [continuation](../amendments.md#completing-the-registered-matrix-after-seeing-test-scores) followed access to early test results. The masked hybrid also failed to beat both components on average. See the [statistical review](independent-statistics.md) for the secondary predictions, multiple comparisons and sensitivity assumptions.

The [calculation from archived scores](../../scripts/check_statistics.py) checked {checks["test_token_scores"]:,} story and {checks["transfer_token_scores"]:,} web token scores, {checks["paired_or_single_panel_intervals"]:,} intervals, {checks["reasoning_pairs"]:,} paired probes and {checks["timed_generations"]:,} timed generations. [Counts and estimates](../../results/independent-audit/statistics.json) refer to stored observations. Timing was not benchmarked again.

## Fresh validation inference

The [CPU replay](../../results/independent-audit/cpu-replay.json) used the first {per_run} saved examples from the final validation step of each of the {cpu["runs"]} checkpoints. Local weights were matched by SHA-256 to the [first](../../results/frozen-checkpoints.json) and [second](../../results/continuation-checkpoints.json) freezes and the [Hub files]({hub}/checkpoints). All models reused the same examples. This checks execution on a subset and supplies no new held-out estimate.

| Comparison with the archived batch | Observation |
|---|---:|
| Same most likely token given the true preceding tokens | {cpu["identical_predictions"]:,} / {cpu["scores"]:,} ({cpu["identical_predictions"]/cpu["scores"]:.2%}) |
| Mean absolute difference in log probability of the reference token | {cpu["mean_abs"]:.6f} nats |
| Largest absolute difference | {cpu["max_abs"]:.6f} nats ({largest["run"]}) |
| Exactly matching sampled continuations | {cpu["identical_samples"]} / {cpu["examples"]:,} |

The [scorer](../../src/residual_lab/score.py) supplies true earlier tokens when scoring and feeds back its own sampled tokens when generating. Token agreement compares predictions across runs. Accuracy compares them with the reference. The [FP32 CPU path](../../src/residual_lab/reproduce.py) and [original CUDA path](../../src/residual_lab/train.py) differ in arithmetic and sampling environment. [PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html) does not guarantee identical CPU and GPU draws for a common seed. These comparisons cannot attribute the differences to any one cause. The earlier exact Hub matches refer to separate device-specific records such as [T01](../../results/T01/hub-replay.json).

The [hosted browser check](../../results/independent-audit/browser.json) separately compared {browser_ids} with CPU PyTorch on one dialogue prompt. All {steps} greedy token choices and positions agreed for each. The largest absolute difference among the selected logits was {max(r["max_abs"] for r in browser["rows"]):.3g} against a tolerance of {browser["tolerance"]}. The [comparison code](../../src/residual_lab/browser_verify.py) also checks tokenization. This exercise covers the residual designs and objectives individually, without testing their full Cartesian product or sampled dialogue quality.

## Data, methods and limits

- The [window analysis](../window-scope.md) separates continuations that reach the last document token from those that stop earlier. The [statistical checker](../../scripts/check_statistics.py) independently verifies all {checks["window_group_comparisons"]} exploratory group estimates and their document intervals. The [web subset correction](../audit-sensitivity.md#2-fineweb-edu-transfer-confounder-seen-bytes-prefix-unseen-bytes--clean-128-windows) uses actual bootstrap bounds to classify intervals.
- The [data review](independent-data.md) traces source splits, training exposure and exact matches using the [panel reconstruction](../../scripts/check_data.py). Exact matching cannot exclude partial overlap or paraphrases. For container changes, [archived preferences](../../results/independent-audit/data.json) include {tasks["strict_same"]:,} strict repeats, {tasks["strict_switch"]:,} strict switches and {tasks["tied"]:,} pairs with a tie. Both answers were correct in {tasks["both_correct"]:,} of {tasks["pairs"]:,} model–pair observations. The same prompts recur across checkpoints.
- The [methods review](independent-methods.md) compares the objectives, masks, residual equations, normalization, interventions and scoring with primary sources. The [revised sensitivity analysis](../audit-sensitivity.md) uses the leave-one-out denominator and treats power calculations as scenarios. It cannot identify an optimizer or padding effect.
- The [inventory check](../../scripts/check_release.py) covers {coverage["files"]:,} original paths, including {coverage["protected_files"]:,} unchanged configuration, protocol and result files. It checks all {coverage["figure_files"]} original figure paths, {len(coverage["inline_figures"])} inline README images and the video link across the README, summary and model card. The {coverage["historical_reviews"]} older review files remain historical records and were excluded as evidence. File coverage is distinct from verification of every sentence, source or code path. External links can change.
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
$revision = "{HUB_REVISION}"
Import-Csv config/runs.csv | ForEach-Object {{
    uv run --frozen python -m residual_lab.reproduce $_.id --cpu --hub --revision $revision --record "tmp/new-replay/$($_.id).json"
    if ($LASTEXITCODE) {{ throw "Replay failed for $($_.id)" }}
}}
uv run --frozen python scripts/check_replays.py --collect tmp/new-replay --output tmp/new-replay/summary.json
```
"""

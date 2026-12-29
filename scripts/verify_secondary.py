"""Reproduce the exploratory deletion analysis and secondary tests without executing a model.

The only observations used here are log probabilities in the original archives.
The existing tables serve as comparators. See reports/preregistration.md for D.
"""

import csv
import io
import json
from pathlib import Path

import numpy as np
import zstandard
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "independent-audit/2026-12-29/secondary.json"
REPORT = ROOT / "reports/reviews/statistical-inference-2026-12-29.md"
STUDY = json.loads((ROOT / "config/study.json").read_text(encoding="utf-8"))
SEEDS = list(map(str, STUDY["seed_order"]))


def deletion_summary(x):
    """Delete each document in turn. The registered sign condition is strictly positive.

    https://stat.ethz.ch/R-manual/R-patched/RHOME/library/boot/help/empinf.html
    """
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite document differences")
    remaining = (x.sum() - x) / (len(x) - 1)
    return {
        "mean": float(x.mean()),
        "min": float(remaining.min()),
        "max": float(remaining.max()),
        "nonpositive_after_deletion": int(np.count_nonzero(remaining <= 0)),
    }


def influence(d):
    """Omit a matched seed across all four checkpoints, then resample whole documents."""
    if d.shape[0] != len(SEEDS) or d.ndim != 2:
        raise ValueError("Need a seed-by-document array")
    pooled = d.mean(axis=0)
    # Pair seeds before sampling so all arms always use the same test document.
    without = np.stack([np.delete(d, i, axis=0).mean(axis=0) for i in range(len(d))])
    samples = np.vstack((without, pooled))
    rng = np.random.default_rng(STUDY["seeds_for_bootstrap"])
    draws = np.empty((len(samples), STUDY["draws"]))
    for pos in range(0, draws.shape[1], 100):
        batch = draws[:, pos : pos + 100]
        idx = rng.integers(len(pooled), size=(batch.shape[1], len(pooled)), dtype=np.int32)
        batch[:] = samples[:, idx].mean(axis=-1)
    intervals = np.quantile(draws, (0.025, 0.975), axis=1).T.tolist()
    return {
        "documents": len(pooled),
        "per_seed": dict(zip(SEEDS, map(deletion_summary, d), strict=True)),
        "pooled": deletion_summary(pooled),
        "pooled_ci": intervals[-1],
        "without_seed": dict(zip(SEEDS, without.mean(axis=1).tolist(), strict=True)),
        "without_seed_ci": dict(zip(SEEDS, intervals[:-1], strict=True)),
        "draws": STUDY["draws"],
        "bootstrap_seed": STUDY["seeds_for_bootstrap"],
    }


def losses(run, panel):
    """Do not trust archive ordering. Index every document exactly once."""
    path = RESULTS / run / f"{panel}.jsonl.zst"
    width = STUDY["context"] - STUDY["prefix"]
    scores = np.full(STUDY[panel], np.nan)
    with path.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as stream:
        for line in io.TextIOWrapper(stream, encoding="utf-8"):
            record = json.loads(line)
            i = record["i"]
            values = np.asarray(record["logp"])
            if not (0 <= i < len(scores) and np.isnan(scores[i]) and record["order"] == list(range(width))):
                raise ValueError(f"{run} {panel} row {i} misaligned")
            if values.shape != (width,) or not np.isfinite(values).all() or values.max() > 0:
                raise ValueError(f"{run} {panel} invalid log probabilities")
            scores[i] = -values.mean()
    if not np.isfinite(scores).all():
        raise ValueError(f"{run} {panel} incomplete")
    return scores


def contrasts(panel):
    """Reconstruct gains algebraically from each model's reduction in loss vs standard."""
    with (ROOT / "config/runs.csv").open(encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    cells = {(r["family"], r["residual"], r["seed"]): losses(r["id"], panel) for r in runs}
    out = {}
    for family in ("ar", "masked", "block"):
        standard, mhc, attn, hybrid, msar = (
            np.stack([cells[family, method, seed] for seed in SEEDS])
            for method in ("standard", "mhc", "attnres", "hybrid", "msar")
        )
        gain = standard - hybrid
        out[family + ".G"] = gain
        out[family + ".M-J"] = mhc - hybrid
        out[family + ".A-J"] = attn - hybrid
        out[family + ".S"] = gain - (standard - mhc) - (standard - attn)
        out[family + ".J-MSAR"] = hybrid - msar
        out[family + ".A-MSAR"] = attn - msar
        if family != "ar":
            prefix = "" if family == "masked" else "block_"
            for key, suffix in (("D", ".G"), ("three_way", ".S"), ("msar_difference", ".J-MSAR")):
                out[prefix + key] = out[family + suffix] - out["ar" + suffix]
    return out, {
        family: np.stack([cells["ar", "hybrid", s] - cells[family, "hybrid", s] for s in SEEDS])
        for family in ("masked", "block")
    }


def equal(actual, expected):
    """Reject silent shape mismatches and compare double-precision summaries."""
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=False)


def diagnostics(x, row):
    """Check all per-seed t tests and exploratory influence, shape and power calculations."""
    docs, seeds = x.mean(axis=0), x.mean(axis=1)
    for seed, vec in zip(SEEDS, x, strict=True):
        item = row["per_seed"][seed]
        equal(stats.ttest_1samp(vec, 0), (item["t_doc"], item["p_doc"]))
        equal([vec.mean(), stats.sem(vec)], [item["mean"], item["se_doc"]])
        lo, hi = item["ci"]
        if item["spans_zero"] != (lo <= 0 <= hi):
            raise ValueError("Per-seed interval label mismatch")
    equal(stats.ttest_1samp(seeds, 0), (row["t_seed"], row["p_seed"]))
    equal(stats.ttest_1samp(docs, 0), (row["t_doc"], row["p_doc"]))
    np.testing.assert_allclose(stats.wilcoxon(docs).pvalue, row["p_wilcoxon"], atol=0, rtol=1e-8)
    equal(np.median(docs), row["median_doc"])
    equal(stats.skew(docs), row["skewness"])
    equal(stats.kurtosis(docs), row["excess_kurtosis"])
    equal(stats.sem(docs), row["se_doc"])
    equal(stats.sem(seeds), row["se_seed"])
    for pct in (1, 5):
        k = len(docs) * pct // 100
        equal(np.sort(docs)[k : len(docs) - k].mean(), row[f"trim_{pct}pct"])
    deleted = deletion_summary(docs)
    equal(max(docs.mean() - deleted["min"], deleted["max"] - docs.mean()), row["max_doc_leverage"])

    # Decompose total sum of squares orthogonally to avoid duplicating the production code.
    interaction = ((x - x.mean()) ** 2).sum() - len(docs) * len(seeds) * (docs.var() + seeds.var())
    noise = interaction / ((len(docs) - 1) * (len(seeds) - 1) * x.size)
    raw = stats.sem(docs) ** 2 + stats.sem(seeds) ** 2 - noise
    floor = max(stats.sem(seeds), stats.sem(docs)) ** 2
    equal(np.sqrt(max(raw, floor)), row["se_total"])
    # Squaring the noncentral t avoids NaNs in SciPy's negative tail for large noncentrality.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ncf.html
    n = np.arange(2, 501)
    critical = stats.t.isf(0.025, n - 1)
    power = stats.ncf.sf(critical**2, 1, n - 1, n * seeds.mean() ** 2 / seeds.var(ddof=1))
    if not np.isfinite(power).all():
        raise ArithmeticError("Nonfinite power calculation")
    np.testing.assert_allclose(power[len(seeds) - 2], row["power_at_n"], atol=1e-8, rtol=0)
    hits = n[power >= 0.8]
    if (int(hits[0]) if hits.size else None) != row["seeds_for_80pct_power"]:
        raise ValueError("Power threshold differs")
    return bool(floor > raw)


def adjusted(p):
    """Holm 1979 step-down familywise control, https://www.jstor.org/stable/4615733."""
    ranked = np.argsort(p)
    values = np.maximum.accumulate(np.asarray(p)[ranked] * np.arange(len(p), 0, -1)).clip(max=1)
    return values[np.argsort(ranked)]


def family_summary(data, published=None):
    """Preserve the complete contrast family, including AttnRes minus MSAR in each objective."""
    p = np.array([stats.ttest_1samp(x.mean(axis=1), 0).pvalue for x in data.values()])
    bh = stats.false_discovery_control(p)
    holm = adjusted(p)
    if published is not None:
        equal(bh, [published[key]["bh_q_seed"] for key in data])
        equal(holm, [published[key]["holm_p_seed"] for key in data])
    return {
        "tests": len(p),
        "nominal": int((p < 0.05).sum()),
        "bh_min": float(bh.min()),
        "bh_rejections": int((bh < 0.05).sum()),
        "holm_min": float(holm.min()),
        "holm_rejections": int((holm < 0.05).sum()),
    }


def pairwise(differences, saved):
    """Check all paired t and exact seed sign tests across both panels in one family."""
    actual, raw, sign = [], [], []
    for row in saved["rows"]:
        x = differences.pop((row["panel"], row["family"], row["pair"]))
        means = x.mean(axis=1)
        wins, n = int((means > 0).sum()), int((means != 0).sum())
        equal([wins, n], [row["wins"], row["non_ties"]])
        sign.append(min(1.0, 2 * stats.binom.cdf(min(wins, n - wins), n, 0.5)))
        equal(sign[-1], row["seed_p"])
        t = stats.ttest_1samp(x.mean(axis=0), 0)
        equal(t.statistic, row["t"])
        raw.append(max(t.pvalue, saved["p_floor"]))
        actual.append(row["holm_p"])
    if differences:
        raise ValueError("Incomplete panel comparisons")
    np.testing.assert_allclose(adjusted(raw), actual, rtol=1e-9, atol=0)
    return {
        "tests": len(raw),
        "alpha": saved["alpha"],
        "holm_rejections": int((adjusted(raw) < saved["alpha"]).sum()),
        "min_sign_p": float(min(sign)),
    }


def verify():
    """Verify the published results before writing a separate exploratory record."""

    def load(path):
        return json.loads((RESULTS / path).read_text(encoding="utf-8"))

    sensitivity = load("audit-sensitivity.json")
    registered = load("analysis.json")
    result = {"panels": {}}
    pairs = {}
    for name in ("test", "transfer"):
        data, across = contrasts(name)
        for family, diff in across.items():
            pairs[name, family, "mhc"] = data[family + ".M-J"]
            pairs[name, family, "attnres"] = data[family + ".A-J"]
            pairs[name, family, "ar"] = diff
        if data.keys() != registered[name].keys():
            raise ValueError("Missing or unexpected contrast")
        for key, x in data.items():
            equal(x.mean(axis=1), [registered[name][key]["by_seed"][s] for s in SEEDS])
        published = sensitivity["contrasts"][name]
        selected = {k: v for k, v in data.items() if not k.endswith(".A-MSAR")}
        if published.keys() != selected.keys():
            raise ValueError("Selected family changed")
        result["panels"][name] = {
            "published": family_summary(selected, published),
            "expanded": family_summary(data),
            "floor_active": [key for key, x in selected.items() if diagnostics(x, published[key])],
        }
        if name == "test":
            result["influence"] = influence(data["D"])
            equal(result["influence"]["pooled_ci"], registered[name]["D"]["ci"])
        else:
            transfer = data
    # Subgroups are determined by the saved byte mask and full document metadata.
    mask = load("data/transfer-unseen-mask.json")
    meta = load("data/transfer.json")
    prefix = np.isin(np.arange(len(meta)), mask["prefix_unseen_windows"])
    clean = np.array([str(i) not in mask["positions"] for i in range(len(meta))])
    subsets = {
        "clean_target_windows": clean,
        "clean_128_windows": clean & ~prefix,
        "prefix_unseen_only_windows": clean & prefix,
        "full_doc_unseen_zero": [m["unseen"] == 0 for m in meta],
        "ascii_subset": [m["ascii"] for m in meta],
    }
    checked = 0
    for key, subrows in sensitivity["transfer_bytes"]["contrasts"].items():
        for group, subset in subsets.items():
            diagnostics(transfer[key][:, subset], subrows[group])
            checked += 1
    result["transfer_subgroup_rows"] = checked
    result["paired"] = pairwise(pairs, load("pairwise.json"))
    return result


def report(result):
    """Keep empirical statements reproducible from archived results and test the stated directions."""
    audit = result["influence"]
    paired = result["paired"]
    all_seeds = audit["pooled"]
    per_seed = audit["per_seed"]
    weakest = min(per_seed, key=lambda s: per_seed[s]["mean"])
    largest = max(per_seed, key=lambda s: per_seed[s]["mean"])
    lo, hi = audit["pooled_ci"]
    threshold = np.log(1.01)
    if not (0 < lo < threshold < all_seeds["mean"] < hi and all_seeds["min"] > 0):
        raise ValueError("Review full-panel conclusions")
    if not (all(r["mean"] > 0 for r in per_seed.values()) and per_seed[weakest]["min"] < 0):
        raise ValueError("Review sign sensitivity")
    if [s for s, (a, b) in audit["without_seed_ci"].items() if a <= 0 <= b] != [largest]:
        raise ValueError("Review seed deletion results")
    lines = []
    for seed, row in {**per_seed, "All": all_seeds}.items():
        lines.append(
            f"| {seed} | {row['mean']:+.7f} | {row['min']:+.7f} | {row['max']:+.7f} | "
            f"{row['nonpositive_after_deletion']} |"
        )
    omissions = []
    for seed, value in audit["without_seed"].items():
        low, high = audit["without_seed_ci"][seed]
        omissions.append(f"| {seed} | {value:+.7f} | [{low:+.7f}, {high:+.7f}] |")
    tests = []
    for panel, summary in result["panels"].items():
        for label in ("published", "expanded"):
            row = summary[label]
            tests.append(
                f"| {panel} | {label} | {row['tests']} | {row['nominal']} | {row['bh_min']:.6f} | "
                f"{row['bh_rejections']} | {row['holm_min']:.6f} | {row['holm_rejections']} |"
            )
    return f"""# Independent review of statistical inference and sensitivity to individual observations

**Verdict.** The [registered conditional decision](../preregistration.md#main-hypothesis-and-decision) holds on the full story test. Its requirement that every seed show a positive difference is fragile. These results support a claim about the evaluated checkpoints under the specified scoring rule. Generalization to new training seeds remains uncertain.

## How much does one story matter?

For each document and seed, take the reduction in mean token loss from standard residuals to the hybrid under masked diffusion and subtract that reduction under autoregression. Call this difference D, in nats per token. On the full panel, D is {all_seeds["mean"]:+.7f} with a paired 95% document interval of [{lo:+.7f}, {hi:+.7f}]. Its point estimate exceeds the [practical reference](../preregistration.md#main-hypothesis-and-decision) of ln(1.01) = {threshold:.7f}. The interval includes smaller gains.

This **post hoc** [deletion analysis](https://www.stata.com/manuals/rjackknife.pdf) omits each document in turn from every matched model. Given n observations with mean m, deleting value x gives (n × m − x)/(n − 1). The table shows the extremes over all {audit["documents"]:,} omissions. Each row uses the same documents. The number of deletions measures sensitivity on this panel. It cannot estimate a probability of replication.

| Training seed | Full D | Lowest D after deletion | Highest D after deletion | Deletions with D ≤ 0 |
|---|---:|---:|---:|---:|
{chr(10).join(lines)}

For seed {weakest}, {per_seed[weakest]["nonpositive_after_deletion"]} individual omissions break the positive sign condition. The mean over seeds stays positive for every omission. We did not recalculate every reduced panel's interval or discard any observations from the registered analysis. The count addresses the sign condition alone.

## How much does one training seed matter?

Dropping seed {largest} leaves a positive point estimate with an interval spanning zero. Here each omission removes an entire matched seed. The remaining seeds are averaged within each document, then whole documents are sampled with replacement. These pointwise percentile intervals use {audit["draws"]:,} draws and random seed {audit["bootstrap_seed"]}, following the [registered bootstrap settings](../preregistration.md#main-hypothesis-and-decision). They condition on a different set of trained weights in each row. None is a new registered decision.

| Omitted seed | Remaining mean D | Paired 95% document interval |
|---|---:|---:|
{chr(10).join(omissions)}

These are overlapping subsets. The [continuation](../amendments.md) also reused the original test panel after initial results were public. Independent replication would require fresh training seeds and a new protected evaluation panel. A small seed sample gives little opportunity to check the normality assumption behind the [seed t tests](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html).

## Multiple comparisons and selective reporting

**Reporting concern.** The [original explorer export](https://github.com/BurnyCoder/hyperconnections-attention-residuals-diffusion-llm/blob/719ea93b9118ecc768a6f0b71933cab57e361b57/src/residual_lab/audit_sensitivity.py#L1114-L1123) labeled a handpicked subset of seed contrasts as robust. That label had no statistical criterion. Expose all unadjusted results and identify the correction family. The field names alone do not establish intentional selection of favorable outcomes.

The [published exploratory seed family](../../results/audit-sensitivity.json) omits AttnRes minus MSAR in each objective. The expanded family below adds those contrasts, covering the full [analysis table](../../results/analysis.json) separately for each complete panel. This expansion is exploratory. The ASCII subset overlaps the full transfer panel. Neither adjustment here includes it or the other exploratory subgroups.

| Panel | Seed test family | Tests | Unadjusted p < 0.05 | Min BH p | BH rejections | Min Holm p | Holm rejections |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(tests)}

The threshold is {paired["alpha"]:g}. [Benjamini–Hochberg (BH)](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html) controls the false discovery rate under independence or specified positive dependence. Shared baselines and signed interactions make that assumption uncertain. [Holm](https://www.jstor.org/stable/4615733) controls the familywise error rate given valid individual p-values under arbitrary dependence. Unadjusted examples alone cannot support broad claims of stability across seeds.

The [direct comparisons](../../results/pairwise.json) instead use {paired["tests"]} paired document t tests adjusted together across both panels as specified in the [amendment](../amendments.md). With weights fixed, {paired["holm_rejections"]} comparisons pass Holm adjustment. Across training seeds, the smallest two-sided [exact sign test](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/signtest.htm) p-value is {paired["min_sign_p"]:.2f}. The distinction reflects different sampling units. Failure to reject does not establish equivalence.

## Additional checks and limits

- The [sensitivity code](../../src/residual_lab/audit_sensitivity.py) sets its crossed variance estimate to at least the larger marginal estimate. The floor changed the estimated standard error for {", ".join(result["panels"]["test"]["floor_active"])} on the story test and {", ".join(result["panels"]["transfer"]["floor_active"])} on transfer. This is a local convention without a coverage guarantee.
- The [verification script](../../scripts/verify_secondary.py) reconstructed the test and transfer contrasts from token scores. Checks included per-seed t statistics, moment and trimming diagnostics, individual document influence, [Wilcoxon signed ranks](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html), variance calculations and the hypothetical power scenarios. The same diagnostics covered {result["transfer_subgroup_rows"]} transfer subgroup rows from the [stored byte mask](../../results/data/transfer-unseen-mask.json) and [document metadata](../../results/data/transfer.json). Subsets change the text distribution and cannot isolate a causal effect of byte coverage.
- For the power cross-check, the square of a noncentral t variate has a [noncentral F distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ncf.html). The calculations assume the observed standardized effect is true. They supply no independent evidence for that assumption. See [Hoenig and Heisey](https://doi.org/10.1198/000313001300339897).
- The [window split](../window-scope.md) conditions on reaching a document boundary. It neither randomizes the position within a story nor identifies a causal effect of position. The [forest plot](../../src/residual_lab/heldout_plot.py) uses a common linear scale and labels the uncertainty as conditional on fixed weights.

## Reproduce

From the locked checkout run the following in PowerShell. The first command after disabling CUDA reads the [run matrix](../../config/runs.csv) and frozen test and transfer log probabilities, then rebuilds this review and the [machine-readable results](../../results/independent-audit/2026-12-29/secondary.json). The [tests](../../tests/test_secondary_influence.py) also use literal deletion and bootstrap counts against separate per-document summaries. No model is run. These checks cannot establish whether the weights generated the original score records.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --frozen python scripts/verify_secondary.py
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
uv run --frozen python -m pytest -p no:cacheprovider -q tests/test_secondary_influence.py
~~~
"""


if __name__ == "__main__":
    result = verify()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    REPORT.write_text(report(result), encoding="utf-8", newline="\n")
    print(OUT)

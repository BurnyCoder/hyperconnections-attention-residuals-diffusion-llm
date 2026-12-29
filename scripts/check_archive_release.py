"""Reconcile the archived study, the rendered explorer and the pre-review Git tree."""

import argparse
import re
import tempfile
from math import log1p
from pathlib import Path
from urllib.parse import unquote, urlsplit

from check_release import FIGURE, git, verify

from residual_lab.context import RESULTS, ROOT, RUNS, read, write
from residual_lab.publish import model_card

BASE = "719ea93b9118ecc768a6f0b71933cab57e361b57"
ARCHIVE = RESULTS / "independent-audit"
OUT = ARCHIVE / "2026-12-29"
REPORT = ROOT / "reports/reviews/archive-audit-2026-12-29.md"


def compare_recalculation():
    """Recalculate from panels and token records into a temporary directory, never over the receipts."""
    import check_data
    import check_statistics

    with tempfile.TemporaryDirectory() as directory:
        for label, checker in (("data", check_data), ("statistics", check_statistics)):
            path = Path(directory) / f"{label}.json"
            checker.main(path)
            if read(path) != read(ARCHIVE / path.name):
                raise ValueError(f"{label} calculations differ from the saved numerical record")


def verify_explorer(study):
    """Compare every public run with the recorded row, validation trajectory and endpoints."""
    if study["analysis"] != read(RESULTS / "analysis.json"):
        raise ValueError("Explorer contrasts changed")
    swaps = {}
    steps = 0
    for row, shown in zip(RUNS, study["runs"], strict=True):
        run = row["id"]
        folder = RESULTS / run
        train = read(folder / "train.json")
        evaluation = read(folder / "evaluation.json")
        if train["row"] != row:
            raise ValueError(f"Training configuration differs for {run}")
        diagnostics = folder / "diagnostics.json"
        routing = read(diagnostics).get("routing", {}) if diagnostics.exists() else {}
        swap = routing.get("swap_minus_match", {}).get("mean")
        if swap is not None:
            swaps[run] = swap
        steps += train["steps"]
        expected = dict(
            id=run, residual=row["residual"], family=row["family"], seed=row["seed"],
            step=train["steps"], parameters=train["parameters"], tps=train["source_tps"],
            test=evaluation["test"]["nll"], web=evaluation["transfer"]["nll"],
            recall=evaluation["reasoning"]["recall.intact"]["both"],
            deduction=evaluation["reasoning"]["deduction.intact"]["both"], swap=swap,
            # The explorer shows the full example only for the final validation snapshot.
            validation=[
                {k: v for k, v in point.items() if k != "example" or point["step"] == train["steps"]}
                for point in train["validation"]
            ],
        )
        for key, value in expected.items():
            if value != shown[key]:
                raise ValueError(f"{run} explorer field differs: {key}")
        for name in ("experiment", "learnings"):
            if not (ROOT / f"reports/experiments/{run}/{name}.md").is_file():
                raise ValueError(f"Missing {name} for {run}")
    if not swaps or min(swaps.values()) <= 0:
        raise ValueError("Review the role assignment result")
    return dict(updates=steps, swap_minus_match=swaps)


def verify_links():
    """Resolve relative Markdown file destinations, excluding old reviews and in-page fragments."""
    checked = 0
    for name in git("ls-files", "--", "*.md").splitlines():
        if name.startswith(("reports/reviews/", "templates/")) and "2026-12-29" not in name:
            continue
        path = ROOT / name
        for dest in re.findall(r"\]\(([^ )\n]+)\)", path.read_text(encoding="utf-8")):
            url = urlsplit(dest)
            if url.scheme or url.netloc or not url.path:
                continue
            if not (path.parent / unquote(url.path)).exists():
                raise ValueError(f"Broken destination {dest} in {name}")
            checked += 1
    return checked


def audit(coverage):
    """Populate the review from numerical records using the registered sign and interval rule."""
    stats = read(ARCHIVE / "statistics.json")
    data = read(ARCHIVE / "data.json")
    checks = stats["checked"]
    stories = read(RESULTS / "analysis.json")["test"]
    primary = stories["D"]
    secondary = read(OUT / "secondary.json")
    influence = secondary["influence"]
    family = secondary["panels"]["test"]["published"]
    cues = read(OUT / "template-cues.json")
    splits = read(OUT / "splits.json")
    swaps = coverage["explorer"]["swap_minus_match"]
    fragile = min(primary["by_seed"], key=primary["by_seed"].get)
    largest = max(primary["by_seed"], key=primary["by_seed"].get)
    signs = ", ".join(f"{seed} ({gain:+.6f})" for seed, gain in primary["by_seed"].items())
    waves = [len(read(RESULTS / f"{w}-checkpoints.json")["checkpoints"]) for w in ("frozen", "continuation")]
    if stats["primary"] != primary or min(primary["by_seed"].values()) <= 0 or primary["ci"][0] <= 0:
        raise ValueError("Review the primary verdict")
    if family["holm_rejections"] or family["bh_rejections"] or stats["masked_msar_gain"] >= 0:
        raise ValueError("Review secondary decisions")
    if primary["mean"] != influence["pooled"]["mean"] or checks["runs"] != len(RUNS):
        raise ValueError("Cross-check of primary or run count failed")

    def interval(bounds):
        return f"[{bounds[0]:+.5f}, {bounds[1]:+.5f}]"

    rows = "\n".join(
        f"| {label} | {stories[key]['mean']:+.5f} | {interval(stories[key]['ci'])} | {interpretation} |"
        for key, label, interpretation in (
            ("D", "Masked gain minus AR gain", "Meets the conditional direction rule"),
            ("masked.G", "Masked plain minus hybrid", "Absolute improvement"),
            ("ar.G", "AR plain minus hybrid", "Also improves"),
            ("masked.M-J", "Masked mHC minus hybrid", "Fails to beat both components"),
            ("masked.A-J", "Masked AttnRes minus hybrid", "Lower loss for the hybrid"),
            ("masked.S", "Masked interaction S", "Less gain than the sum of separate gains"),
            ("three_way", "Masked S minus AR S", "More negative for masked diffusion"),
            ("masked.J-MSAR", "Masked hybrid minus MSAR", "Misses the transfer prediction for MSAR"),
            ("block_D", "Block gain minus AR gain", "Secondary comparison"),
        )
    )
    return f"""# Independent scientific review of the archived residual study

29 December 2026 · [Revision reviewed](https://github.com/BurnyCoder/hyperconnections-attention-residuals-diffusion-llm/tree/{BASE}) · [Protocol](../preregistration.md) · [Coverage and checks](../../results/independent-audit/2026-12-29/coverage.json)

**Recommendation — retain the narrow likelihood result. Require a redesigned evaluation before claiming two-fact reasoning.** The trained hybrid improved on plain residuals more under masked diffusion than under autoregression (AR) on this story panel. The design does not establish an advantage across training seeds, a benefit over both components, or an explanation for the effect. I found no defect in the inspected training equations or data split that warrants discarding these checkpoints or retraining them.

## What survives an independent calculation?

The [scoring rule](../preregistration.md#primary-endpoint) reveals the true continuation in a fixed left-to-right order. It measures the log loss of that policy, distinct from the training objective and parallel sampling. Each row uses nats per target token, equally weighted matched seeds and whole documents paired across models. The [intervals](../../results/analysis.json) describe document variation with checkpoints held fixed. Secondary intervals are descriptive.

| Story contrast | Estimate | Paired 95% document interval | Interpretation |
|---|---:|---:|---|
{rows}

**Major limitation — replication.** The primary differences by seed are {signs}. The mean exceeds the practical reference ln(1.01) = {log1p(.01):.5f}, but its interval includes smaller improvements. The exploratory paired seed t interval is {interval(stats['seed_t_ci'])} (two-sided p = {stats['seed_t_p']:.3f}). Omitting seed {largest} leaves a document interval of {interval(influence['without_seed_ci'][largest])}. Omitting a single story made seed {fragile} nonpositive in {influence['per_seed'][fragile]['nonpositive_after_deletion']} of {primary['documents']:,} checks. The pooled sign never changed. These [post hoc sensitivity checks](statistical-inference-2026-12-29.md) do not replace the full sample.

**Major limitation — construct validity.** A rule reading placement, word identities and order solved {cues['original']['correct_pairs']}/{cues['original']['pairs']} container-change pairs without binding containers to places. Swapping the subjects of the location sentences reversed every answer and left the rule at {cues['swapped']['correct_pairs']}/{cues['swapped']['pairs']}. The [counterexample](../template-cues.md) establishes that the task permits a shortcut. It cannot identify what the models computed. The other templates mention only the correct candidate. A shared fact-removed prompt cannot produce two strict opposite preferences. Preserve the observed scores, but test both assignments, both sentence orders and unseen templates on fresh examples before inferring deduction. See [HANS](https://aclanthology.org/P19-1334/) and [CheckList](https://aclanthology.org/2020.acl-main.442/).

**Selection and multiplicity.** The [first {waves[0]} runs](../../results/frozen-checkpoints.json) and [remaining {waves[1]}](../../results/continuation-checkpoints.json) exhaust the ordered matrix. The [continuation decision](../amendments.md#completing-the-registered-matrix-after-seeing-test-scores) came after the first results became public. Reusing the panel limits independent confirmation. The previous explorer named a subset of unadjusted seed tests robust. Of {family['tests']} exploratory story tests, {family['nominal']} pass an unadjusted 5% threshold and none passes Holm or Benjamini–Hochberg correction. The [separate paired document family](../pairwise.md) has {secondary['paired']['holm_rejections']} of {secondary['paired']['tests']} Holm rejections. These tests address different populations. The full seed family is now exposed. I found no omitted scheduled cell or evidence of deliberate score manipulation. Logs cannot exclude unrecorded trials, test access or intent.

## Controls, confounders and generalization

* **Mechanism.** Swap-minus-match loss was positive in {len(swaps)} of {len(swaps)} [validation diagnostics](../interventions.md), ranging from {min(swaps.values()):.5f} to {max(swaps.values()):.5f} nats per masked token. This meets the directional prediction about replacing gates. It cannot establish that role-specific routing caused the story gain. Read removal changes scale as well as information. [Derivations and comparison to reference implementations](methods-2026-12-29.md) cover visibility, cache boundaries, finite Sinkhorn normalization, the depth read and MSAR gradients.
* **Fairness.** Plain residuals, separately trained components, the hybrid and MSAR share the [training schedule](../../results/schedule.json). Capacity, processed tokens, supervised targets and wall time differ. The [cost ledger](../compute.md) describes the implementations and includes recovery effects. The fixed optimizer and scale leave tuning sensitivity unresolved. A follow-up should match capacity and compute separately, vary the learning rate under equal search budgets, and precommit fresh seeds and panels before tuning.
* **Leakage.** Independent [source checks](data-integrity-2026-12-29.md) recovered {len(splits['training_removed'])} training exclusions and {len(splits['protected_removed'])} protected exclusions. No retained cross-split pair met the registered criteria. The scheduled windows had {sum(row['exact_target_hits'] for row in data['exposure'].values())} exact target hits. Short common phrases and paraphrases remain possible. The [web panel and ASCII subset](../endpoints.md) have different text distributions and overlapping membership. The web contrast has mixed seed signs. The [window split](../window-scope.md) is observational.
* **Presentation.** The [forest plot](../../src/residual_lab/heldout_plot.py) compares paired effects on a common scale. The [seed plot](../../src/residual_lab/seed_plot.py) separates checkpoint-specific uncertainty from training variation. Reading only pooled intervals or treating illustrative power as measured reproducibility would overstate the evidence. See the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist).

## Scope and reproducibility

The [statistical checker](../../scripts/check_statistics.py) reconciled {checks['runs']} runs, {checks['test_token_scores']:,} story and {checks['transfer_token_scores']:,} web token scores, {checks['reasoning_pairs']:,} recorded question pairs, {checks['timed_generations']:,} timed samples, {checks['validation_steps']:,} validation snapshots, {checks['interventions']} interventions and {checks['paired_or_single_panel_intervals']:,} intervals. The [training records](../../scripts/check_data.py) span {coverage['explorer']['updates']:,} retained updates. Repeated prompts, shared panels and timed repeats are not independent replications.

The [release check](../../scripts/check_archive_release.py) inventories {coverage['files']:,} original paths, protects {coverage['protected_files']:,} configuration, protocol and result files, and checks all {len(coverage['inline_figures'])} original inline figures and the video across README, summary and model card. It compares all explorer trajectories, story and web losses, strict pair scores and role contrasts with run records. Historical reviews were excluded as evidence. File coverage and link checks do not certify every sentence, remote URL or media frame.

**No model inference, training, tokenizer fitting or GPU execution in this review.** The [reproduction steps](../../docs/guide.md#audit-without-training-or-inference) use saved scores and the existing corpus. These checks cannot independently regenerate predictions, establish that a given checkpoint emitted each record, verify compiled kernels, measure historical hardware use or validate live chat. No new run has been scheduled.
"""


def main():
    """Keep the original receipts and protocol unchanged, including post hoc numerical records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="requires the original packed corpus and sources")
    args = parser.parse_args()
    if args.recompute:
        compare_recalculation()
    study = read(ROOT / "docs/study.json")
    coverage = verify(base=BASE)
    coverage["explorer"] = verify_explorer(study)
    for text in ((ROOT / "README.md").read_text(encoding="utf-8"), model_card(study, "main")):
        figures = FIGURE.findall(text)
        if len(set(figures)) != len(figures) or study["template_note"] not in text:
            raise ValueError("Duplicate figure or missing template limitation")
    REPORT.write_text(audit(coverage), encoding="utf-8", newline="\n")
    write(OUT / "coverage.json", coverage)
    verify_links()
    print(REPORT)


if __name__ == "__main__":
    main()

"""Rebuild the README from the same frozen results used in the paper and explorer."""

import re

from .brief import brief
from .comparison_views import HEADLINE, intervention_table, overview_table, probe_table, story_table
from .comparisons import validation_table
from .completed_models import model_table
from .compute import hardware, pace
from .context import ROOT, STUDY, read
from .highlights import markdown_summary
from .interpretation import overview
from .numeric_checks import require
from .pair_report import summary_table
from .parameters import span, summary
from .readme_media import SEED, export
from .reports import HUB, PAGES, REPO, matrix, results_table, save, schedule_note
from .review import cpu_note
from .scope import included
from .seed_plot import seed_markdown
from .validation_effects import signed
from .window_scope import scope_note


def audit_summary_markdown(data, reports="reports/"):
    """Format key post-hoc independent audit diagnostics from study.json with zero hand-typed numbers."""
    audit = data.get("audit_sensitivity") or {}
    if not audit:
        return ""
    pd = audit["primary_D"]
    tb = audit["transfer_bytes"]
    sk = audit["sinkhorn"]
    ri = audit["reasoning"]
    rp = audit["unadjusted_seed_p"]
    check = audit["influence"]
    lo, hi = check["without_seed_ci"]["17"]
    return (
        f"- **How much more did the hybrid help masked diffusion?** The difference in gains over plain "
        f"residuals (D) averaged {signed(pd['mean'])} nats/token. Seed 17 accounted for "
        f"{pd['seed17_share_pct']:.1f}% of the sum. The paired document intervals for seeds 29 and 43 "
        f"each include zero (document t-test p = {pd['per_seed_p']['29']:.3f} and {pd['per_seed_p']['43']:.3f}). "
        f"Across seeds the paired t-test gives p = {pd['p_seed']:.3f}, with a 95% interval from "
        f"{signed(pd['seed_ci'][0])} to {signed(pd['seed_ci'][1])}. The exploratory standard error allowing "
        f"for both sources of variation is {pd['se_total']:.5f}, {pd['se_ratio']:.2f} times the document-only "
        f"estimate of {pd['se_doc']:.5f}. [Omitting seed 17]({reports}reviews/statistical-inference-2026-12-29.md) "
        f"leaves D = {signed(check['without_seed']['17'])} (paired document interval {signed(lo)} to {signed(hi)}). "
        f"This is an exploratory check on the same stories.\n"
        f"- **Exploratory tests.** {sum(p < .05 for p in rp.values())} of {len(rp)} TinyStories seed tests "
        f"gave unadjusted p < 0.05. None passed Holm or Benjamini–Hochberg correction at 5% "
        f"(minimum adjusted p values {audit['min_holm_p_seed']:.4f} and {audit['min_bh_q_seed']:.4f}). "
        f"If the observed standardized effects were the true effects, estimated power with three seeds "
        f"would be {100 * pd['power_at_3']:.1f}% for D and {100 * audit['masked_mj_power_at_3']:.1f}% "
        f"for masked mHC minus hybrid. The corresponding 80% scenarios use {pd['seeds_for_80pct_power']} "
        f"and {audit['masked_mj_n80']} seeds. These estimates depend on three observations each.\n"
        f"- **Web transfer.** The screened TinyStories training corpus contains **{tb['seen_byte_values']}/256** "
        f"byte values; `{tb['documents_full_unseen_gt0']}/{tb['documents_total']}` FineWeb-Edu docs "
        f"(`{tb['documents_ascii_with_full_unseen']}/{tb['documents_ascii']}` in ASCII) contain unseen bytes, "
        f"and `{tb['target_tokens_unseen']}/{tb['target_tokens_total']}` (`{tb['target_tokens_unseen_pct']:.2f}%`) "
        f"scored target tokens contain a byte absent from that corpus. On seen-byte targets (`{100 - tb['target_tokens_unseen_pct']:.2f}%`), "
        f"`masked.M-J` is `{signed(tb['masked_mj_seen_mean'])}` ({tb['masked_mj_seen_pos']}/3 seeds), yet `{tb['windows_prefix_unseen_only']}` "
        f"of the `{tb['windows_clean_target']}` clean-target windows still carry unseen prefix bytes; on the **`{tb['windows_clean_128']}` "
        f"Clean-128 windows** (zero unseen bytes in prefix or target), `masked.M-J` shrinks to **`{signed(tb['masked_mj_clean128_mean'])}`** "
        f"({tb['masked_mj_clean128_pos']}/3 seeds), transfer `D` is **`{signed(tb['d_clean128_mean'])}`**, and "
        f"`block.M-J` favors mHC (`{signed(tb['block_mj_clean128_mean'])}`).\n"
        f"- **Finite Sinkhorn normalization.** After 20 cycles the maximum absolute column-sum error "
        f"was {sk['mhc_max_col']:.6f} for mHC ({sk['mhc_max_col_run']}) and {sk['hybrid_max_col']:.6f} "
        f"for hybrids ({sk['hybrid_max_col_run']}). In {sk['mhc_max_over_0_1_run']}, "
        f"{sk['mhc_max_over_0_1_count']:,} matrices ({sk['mhc_max_over_0_1_pct']:.2f}%) had error above 0.1. "
        f"Maximum logit ranges were {sk['mhc_max_score_range']:.2f} ({sk['mhc_max_score_range_run']}) "
        f"and {sk['hybrid_max_score_range']:.2f} ({sk['hybrid_max_score_range_run']}). Both designs excluded "
        "mixers from weight decay. This comparison cannot determine its effect.\n"
        f"- **Changing a fact.** When both candidate locations appeared, the models strictly preferred the same "
        f"answer when the target container changed in {ri['constant_choice_min_pct']:.1f}%–{ri['constant_choice_max_pct']:.1f}% "
        f"of pairs per checkpoint (mean {ri['constant_choice_mean_pct']:.1f}%). Intact prompts had "
        f"{ri['prompt_tokens']} tokens. Masked evaluation used {ri['masked_eval_tokens']} positions versus "
        f"{STUDY['context']} during training. The effect of that length difference remains unknown.\n"
        f"- **Microbatch asymmetry, optimizer sensitivity & seed overlap:** Block MSAR (`{', '.join(audit['microbatch_8_runs'])}`) "
        f"used microbatch `8 × 8` vs. `16 × 4` for all other 42 runs (a potential memory confound); under the single "
        f"peak learning rate (`6e-4`), `{audit['peak_grad_run']}` peaked at gradient norm `{audit['peak_grad_norm']:.2f}` and "
        f"seed pairs share an average of `{audit['cross_seed_shared_stories_pct']:.1f}%` of training stories. "
        f"[Independent audit]({reports}reviews/42-independent-audit.md) · "
        f"[Deep forensic audit]({reports}reviews/43-deep-scientific-audit.md) · "
        f"[Full sensitivity tables]({reports}audit-sensitivity.md)\n"
        f"- **[Independent CPU replay]({reports}reviews/independent-audit.md).** {cpu_note()}"
    )


def render_markdown(data):
    """Assemble visible examples, the full results tables and the original run order."""
    result = overview(data)
    status = brief(data)
    if result:
        status += (
            f"\n\n**[What we found](reports/endpoints.md#paired-effects)** · {result}" + seed_markdown(data)
        )
    details = [
        model_table(data),
        markdown_summary(data["highlights"], analysis=data["analysis"]),
        validation_table(data),
        pace(data),
        summary(data),
    ]
    complete = data.get("completed_models")
    audit = data.get("audit_sensitivity") or {}
    sk = audit.get("sinkhorn", {})
    ri = audit.get("reasoning", {})
    pd = audit.get("primary_D", {})
    tb = audit.get("transfer_bytes", {})
    rp = audit.get("unadjusted_seed_p", {})
    nominal = [key for key, p in rp.items() if p < .05]
    mhc_col_note = (
        f"[20-cycle column errors reach {sk['mhc_max_col']:.4f}; up to {sk['mhc_max_over_0_1_pct']:.1f}% > 0.1]"
        "(reports/audit-sensitivity.md#3-finite-20-cycle-sinkhorn-non-convergence-mhc-alone-vs-direct-hybrid)."
        if sk
        else "[Some column errors remain](reports/interventions.md)."
    )
    reasoning_note = (
        f" Across all {len(data['runs'])} checkpoints, strict preferences for the same location "
        f"on both prompts accounted for {ri['constant_choice_min_pct']:.1f}%–{ri['constant_choice_max_pct']:.1f}% "
        f"of pairs per checkpoint (mean {ri['constant_choice_mean_pct']:.1f}%, including ties in the denominator). "
        f"Intact prompts had {ri['prompt_tokens']} tokens. The masked input had {ri['masked_eval_tokens']} "
        f"positions, compared with {STUDY['context']} in training. The experiment did not isolate length."
        if ri
        else ""
    )
    runs_by_id = {r["id"]: r for r in data["runs"]}
    t43_vram = runs_by_id["T43"]["vram"]
    t09_vram = runs_by_id["T09"]["vram"]
    t37_vram = runs_by_id["T37"]["vram"]
    t38_vram = runs_by_id["T38"]["vram"]
    t01_vram = runs_by_id["T01"]["vram"]
    t08_vram = runs_by_id["T08"]["vram"]
    block_msar_vram_note = (
        f"reported lower peak tensor memory (`{t43_vram:.2f} GiB` vs. `{t09_vram:.2f} GiB`)—note, however, "
        f"that Block MSAR ({', '.join(audit.get('microbatch_8_runs', ['T43', 'T44', 'T45']))}) trained with "
        "microbatch `8 × 8` accumulation whereas all other 42 runs used `16 × 4`, so its peak tensor "
        f"allocation reflects both design and microbatch. In masked diffusion and AR with microbatch `16`, MSAR "
        f"used `{t37_vram:.2f}` and `{t38_vram:.2f} GiB` respectively vs. `{min(t01_vram, t08_vram):.2f}–{max(t01_vram, t08_vram):.2f} GiB` for the hybrid"
        if all(v is not None for v in (t43_vram, t09_vram, t37_vram, t38_vram, t01_vram, t08_vram))
        else "used less GPU memory"
    )
    expert_audit_para = (
        f"The [paired analysis](reports/endpoints.md) estimates differences for trained checkpoints. "
        f"Of {len(rp)} exploratory TinyStories seed tests, the following gave unadjusted p < 0.05 "
        f"({', '.join(nominal)}). None passes the 5% Benjamini–Hochberg threshold "
        f"(minimum adjusted p = {audit['min_bh_q_seed']:.4f}). The primary seed test gives p = "
        f"{pd['p_seed']:.3f}. The crossed estimate of uncertainty for D is {pd['se_ratio']:.2f} times "
        "the document-only estimate. See [Bouthillier et al.](https://arxiv.org/abs/2103.03098) on "
        "sources of variation and [the sensitivity analysis](reports/audit-sensitivity.md) for the "
        "variance formula and assumptions.\n\n"
        f"The [finite Sinkhorn calculation](reports/interventions.md) has maximum column error "
        f"{sk['mhc_max_col']:.6f} for mHC. Both mHC and the hybrid use the same [mixer decay setting]"
        f"(src/residual_lab/objective.py). Restricting web evaluation to the {tb['windows_clean_128']} "
        f"windows containing only bytes observed in the story corpus gives masked mHC minus hybrid "
        f"{signed(tb['masked_mj_clean128_mean'])} and block mHC minus hybrid {signed(tb['block_mj_clean128_mean'])}. "
        "The restriction changes which passages are scored. Full "
        "tables appear in [reports/audit-sensitivity.md](reports/audit-sensitivity.md), "
        "[reports/reviews/42-independent-audit.md](reports/reviews/42-independent-audit.md), and "
        "[reports/reviews/43-deep-scientific-audit.md](reports/reviews/43-deep-scientific-audit.md)."
        if audit
        else ""
    )
    unseen_pct_str = f"{tb['target_tokens_unseen_pct']:.2f}%" if tb else "unseen-byte"
    unseen_classes_str = f"{256 - tb['seen_byte_values']}/256" if tb else "unseen"
    clean128_n_str = str(tb["windows_clean_128"]) if tb else "unavailable"
    model_cfg = STUDY["models"][data.get("plan", {}).get("size", "default")]
    fields = {
        "HEADLINE": HEADLINE if complete else "",
        "PAGES": PAGES,
        "SIZES": span(data["sizes"]),
        "LAYERS": str(model_cfg["layers"]),
        "WIDTH": str(model_cfg["width"]),
        "SEEDS": str(len(STUDY["seed_order"])),
        "SEED": str(SEED),
        "PREFIX": str(STUDY["prefix"]),
        "TARGETS": str(STUDY["context"] - STUDY["prefix"]),
        "TEST": f"{STUDY['test']:,}",
        "WINDOW_SCOPE": (
            f"{scope_note()} [Window counts and exploratory split](reports/window-scope.md)"
            if complete else ""
        ),
        "RUNS": str(len(data["runs"])),
        "SOURCE_M": f"{data['plan']['common_tokens'] / 1e6:.1f}" if data.get("plan") else "pending",
        "WEB_N": f"{data['audit_sensitivity']['transfer_bytes']['documents_total']:,}" if audit else "pending",
        "SCORES": overview_table(data),
        "PAIRWISE": summary_table(data),
        "AUDIT_SUMMARY": audit_summary_markdown(data),
        "MHC_COL_NOTE": mhc_col_note,
        "REASONING_NOTE": reasoning_note,
        "TEMPLATE_NOTE": data.get("template_note", ""),
        "BLOCK_MSAR_VRAM_NOTE": block_msar_vram_note,
        "EXPERT_AUDIT_PARA": expert_audit_para,
        "UNSEEN_PCT": unseen_pct_str,
        "UNSEEN_CLASSES": unseen_classes_str,
        "CLEAN128_N": clean128_n_str,
        "SAMPLES": story_table(data) if complete else "",
        "PROBES": probe_table() if complete else "",
        "INTERVENTIONS": intervention_table() if complete else "",
        "OVERVIEW": status,
        "LEAD": "\n\n".join(details),
        "HARDWARE": hardware(data),
        "SCHEDULE": schedule_note(data),
        "RESULTS_TABLE": results_table(data),
        "TRAINED": "x" if data["trained"] == len(included(data["runs"])) else " ",
        "EVALUATED": "x" if data["evaluated"] == len(included(data["runs"])) else " ",
        "MATRIX": matrix(data),
    }
    doc = (ROOT / "templates/overview.md").read_text(encoding="utf-8")
    for name, value in fields.items():
        doc = doc.replace("{{" + name + "}}", value)
    require("{{" not in doc, "Unresolved README template field")
    return doc.rstrip() + "\n"


def guide(data, sha=None):
    """Share the illustrated walkthrough, examples and controls without copying their prose.

    Relative image URLs let the Hub serve the media from the same model revision. Source
    and evidence links point at the matching Git revision. In the report use local files.
    """
    if not data.get("completed_models"):
        return ""
    doc = render_markdown(data)

    def excerpt(first, following):
        start = doc.index("\n" + first + "\n") + 1
        end = doc.index("\n" + following + "\n", start)
        return doc[start:end].rstrip()

    sections = [
        excerpt("## What did we measure?", "### What would count as evidence?"),
        excerpt("### First three-way checkpoint on validation", "### Can a better prediction save time?"),
        "### Validation gains at equal training exposure\n\n"
        "Each curve compares a design with the plain baseline at the same number of training "
        "tokens. Positive values indicate lower loss. [Training record](reports/trajectories.md)\n\n"
        "![Changes in validation loss relative to plain residuals](docs/figures/validation-gains.svg)",
        excerpt("### Learning curves and training cost", "## Time, hardware and energy"),
        "## Exploring the data\n\n"
        f"[Interactive results]({PAGES}#scores) · [Training monitor]({PAGES}#monitor) · "
        "[Installation, training and replay](docs/guide.md) · [Run order](reports/runs.md)\n\n"
        "![Study dashboard with the scores for all residual paths](docs/figures/dashboard.png)",
        excerpt("### Future work", "## Detailed results"),
    ]
    base = f"{REPO}/blob/{sha}/" if sha else "../"
    if sha:
        # Keep the fragment identifiers of the original Hub card for inbound replay links.
        for heading, original in (
            ("See the predictions one token at a time", "Predicting the original ending"),
            ("Watch the model fill the gaps", "Masked and block diffusion, one token per step"),
            ("What if the model fills four blanks at once?", "Four masked positions per round"),
        ):
            sections[0] = sections[0].replace("### " + heading + "\n", "### " + original + "\n")

    def resolve(match):
        target = match[1]
        if target.startswith("#"):
            target = "README.md" + target
        if sha and target.startswith("docs/figures/"):
            if target.endswith(".mp4"):
                return f"]({HUB}/resolve/main/{target}?download=true)"
            return match[0]
        return f"]({base}{target})"

    paths = r"\]\(((?:docs/|config/|reports/|results/|src/|tests/|#)[^)]+)\)"
    return re.sub(paths, resolve, "\n\n".join(sections))


def publish_readme(data):
    """Publish the same text used for the illustrated Hub and report sections."""
    save(ROOT / "README.md", render_markdown(data))


if __name__ == "__main__":
    snapshot = read(ROOT / "docs/study.json")
    if snapshot.get("completed_models"):
        export()
    publish_readme(snapshot)

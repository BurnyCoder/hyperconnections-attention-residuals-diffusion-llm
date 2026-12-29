"""Verify publication claims against the full test family and archived task text."""

from residual_lab.context import RESULTS, ROOT, read
from residual_lab.template_cues import note, summary


def test_explorer_discloses_the_entire_seed_family():
    """Unadjusted p-values must not be used as a list of robust effects."""
    snapshot = read(ROOT / "docs/study.json")["audit_sensitivity"]
    tests = read(RESULTS / "audit-sensitivity.json")["contrasts"]["test"]
    assert "seed_robust_contrasts" not in snapshot and "robust_p_seed" not in snapshot
    assert snapshot["unadjusted_seed_p"] == {k: v["p_seed"] for k, v in tests.items()}
    assert snapshot["min_holm_p_seed"] == min(v["holm_p_seed"] for v in tests.values())
    assert snapshot["min_bh_q_seed"] == min(v["bh_q_seed"] for v in tests.values())


def test_template_and_influence_checks_reach_the_publication():
    """Verify the exact evidence and counts, including both negative controls."""
    data = read(ROOT / "docs/study.json")
    influence = read(RESULTS / "independent-audit/2026-12-29/secondary.json")["influence"]
    assert data["audit_sensitivity"]["influence"] == influence
    fragile = min(influence["per_seed"], key=lambda s: abs(influence["per_seed"][s]["mean"]))
    count = influence["per_seed"][fragile]["nonpositive_after_deletion"]
    deletion = f"{count} of {influence['documents']:,}"
    assert deletion in data["seed_note"]
    assert data["template_note"] == note(summary())
    for path in ("README.md", "reports/summary.md", "reports/paper.html", "docs/paper.html"):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert data["template_note"] in text and deletion in text

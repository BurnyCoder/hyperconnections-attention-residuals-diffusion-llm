"""Reconcile the CPU review, original inputs and publication with the archived study."""

import re
import subprocess

import pytest

from residual_lab.context import RESULTS, ROOT, read
from residual_lab.publish import model_card
from residual_lab.review import review

BASE = "eb2d4e9f02382776f8ecf4600aea0525bc3d89ed"
AUDIT = RESULTS / "independent-audit"


def test_cpu_receipt():
    """Rebuild the pooled rates, then check whether a duplicate could hide a missing checkpoint."""
    import runpy

    check = runpy.run_path(str(ROOT / "scripts/check_replays.py"))
    receipt = read(AUDIT / "cpu-replay.json")
    rows = receipt["records"]
    assert check["summary"](rows) == receipt["summary"]
    with pytest.raises(ValueError):
        check["summary"](rows[1:] + rows[-1:])
    with pytest.raises(ValueError):
        check["summary"]([{**rows[0], "device": "cuda"}, *rows[1:]])


def test_independent_results():
    """Check that the two independent calculations describe the same inputs and endpoints."""
    assert review() == (ROOT / "reports/reviews/independent-audit.md").read_text(encoding="utf-8")
    data = read(AUDIT / "data.json")
    stats = read(AUDIT / "statistics.json")
    audit = read(RESULTS / "audit-sensitivity.json")
    test = audit["contrasts"]["test"]["D"]
    assert test["max_doc_leverage"] == pytest.approx(stats["maximum_deletion_change"], abs=1e-12)
    assert stats["primary"] == read(RESULTS / "analysis.json")["test"]["D"]
    counts = data["container"]
    assert counts["pairs"] == counts["strict_same"] + counts["strict_switch"] + counts["tied"]
    probe = audit["reasoning_invariance"]
    assert counts["strict_same"] / counts["pairs"] == pytest.approx(probe["overall_constant_choice_mean"])
    assert probe["removed_prompt_tokens"]["recall"] < probe["prompt_tokens_min"]
    assert data["coverage"]["timed_samples"] == stats["checked"]["timed_generations"]
    for row in read(AUDIT / "browser.json")["rows"]:
        assert row["ids"] == row["reference_ids"] and row["order"] == row["reference_order"]
        assert row["sha256"] == read(RESULTS / row["id"] / "train.json")["weights"]["sha256"]


def test_publications_keep_visible_figures_and_limit_claims():
    """Compare visible media with the pre-review README even in a checkout without Git history."""
    doc = (ROOT / "README.md").read_text(encoding="utf-8")
    summary = (ROOT / "reports/summary.md").read_text(encoding="utf-8")
    card = model_card(read(ROOT / "docs/study.json"), "main")
    pattern = r"!\[[^\]]*\]\((?:\.\./)?docs/figures/([^)]+)\)"
    original = set(read(AUDIT / "coverage.json")["inline_figures"])
    for text in (doc, summary, card):
        assert original <= set(re.findall(pattern, text))
        assert "token-replay.mp4" in text
    for text in (doc, summary, card, (ROOT / "reports/paper.html").read_text(encoding="utf-8")):
        for claim in ("causal GPU checks", "zero outlier distortion", "untrained output", "halving peak"):
            assert claim not in text
    if (ROOT / ".git").exists() and subprocess.run(
        ["git", "cat-file", "-e", BASE], cwd=ROOT, capture_output=True
    ).returncode == 0:
        source = subprocess.check_output(["git", "show", f"{BASE}:README.md"], cwd=ROOT)
        assert set(re.findall(pattern, source.decode())) == original

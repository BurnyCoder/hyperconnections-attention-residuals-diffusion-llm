"""Use the archived coordinates and losses to check the scope of the published comparisons."""

import numpy as np
import pytest

from residual_lab.context import RESULTS, ROOT, STUDY, read


def test_window_boundaries_and_errors():
    from residual_lab.window_scope import classify

    width = STUDY["context"]

    # Include a whole document, initial slice, interior slice and final slice.
    def row(start, length):
        return {"offset": start, "doc_tokens": width + length}

    flags = classify([row(0, 0), row(0, 1), row(1, 2), row(1, 1)])
    assert flags.tolist() == [True, False, False, True]
    with pytest.raises(ValueError):
        classify([row(-1, 2)])
    with pytest.raises(ValueError):
        classify([row(1, 0)])


def test_both_window_groups_recover_every_full_panel_gain():
    from residual_lab.window_scope import compute

    record = compute()
    full = read(RESULTS / "analysis.json")["test"]
    rows = read(RESULTS / "data/test.json")
    total = sum(row["doc_tokens"] - row["offset"] == STUDY["context"] for row in rows)
    assert 0 < total == record["panels"]["test"]["at_end"] < len(rows)
    for name, result in record["contrasts"].items():
        for key in ["mean", *full[name]["by_seed"]]:
            a, b = [v[key] if key == "mean" else v["by_seed"][key] for v in result.values()]
            pooled = np.average([a, b], weights=[total, len(rows) - total])
            expected = full[name]["mean"] if key == "mean" else full[name]["by_seed"][key]
            assert pooled == pytest.approx(expected, abs=1e-12)
    assert record == read(RESULTS / "independent-audit/window-scope.json")
    for name in ("README.md", "reports/summary.md", "docs/paper.html", "reports/paper.html"):
        assert "window-scope.md" in (ROOT / name).read_text(encoding="utf-8")

"""Model-free tests of the sign condition in reports/preregistration.md."""

import csv
import json
from pathlib import Path

import numpy as np

from scripts.verify_secondary import deletion_summary, influence


def test_strict_sign_includes_a_zero_after_deletion():
    """Recalculate means by dropping rows directly, including an exact zero."""
    values = np.array([3.0, -1.0, 1.0])
    direct = [np.delete(values, i).mean() for i in range(len(values))]
    result = deletion_summary(values)
    assert result["nonpositive_after_deletion"] == sum(x <= 0 for x in direct) == 1
    assert (result["min"], result["max"]) == (min(direct), max(direct))


def test_shared_deletions_and_paired_bootstrap():
    """Opposing seed changes cancel only with the same story ID in both rows."""
    x = np.array([[1.0, -4.0, 6.0], [1.0, 6.0, -4.0], [1.0, 1.0, 1.0]])
    result = influence(x)
    assert result["pooled"]["min"] == result["pooled"]["max"] == 1.0
    assert result["without_seed_ci"]["43"] == [1.0, 1.0]
    for i, seed in enumerate(("17", "29", "43")):
        assert result["without_seed"][seed] == np.delete(x, i, axis=0).mean()
        assert result["per_seed"][seed] == deletion_summary(x[i])


def test_archived_deletions_match_document_summaries():
    """Rebuild the JSON from evaluation summaries with literal deletes and percentile order statistics."""
    root = Path(__file__).resolve().parents[1]

    def read(path):
        return json.loads((root / path).read_text(encoding="utf-8"))

    study = read("config/study.json")
    seeds = list(map(str, study["seed_order"]))
    result = read("results/independent-audit/2026-12-29/secondary.json")["influence"]
    with (root / "config/runs.csv").open(encoding="utf-8") as f:
        loss = {
            (r["family"], r["residual"], r["seed"]): np.array(
                read(f"results/{r['id']}/evaluation.json")["test"]["per_document"]
            )
            for r in csv.DictReader(f)
            if r["family"] in {"masked", "ar"} and r["residual"] in {"hybrid", "standard"}
        }
    matched = np.array(
        [
            loss["masked", "standard", seed]
            - loss["ar", "standard", seed]
            - loss["masked", "hybrid", seed]
            + loss["ar", "hybrid", seed]
            for seed in seeds
        ]
    )
    n = result["documents"]
    assert n == matched.shape[1] == study["test"]
    means = np.array([np.delete(matched, i, axis=1).mean(axis=1) for i in range(n)])
    for row, values in zip(
        [result["per_seed"][s] for s in seeds] + [result["pooled"]],
        [*means.T, means.mean(axis=1)],
        strict=True,
    ):
        np.testing.assert_allclose([row["min"], row["max"]], [values.min(), values.max()], atol=1e-12)
        assert row["nonpositive_after_deletion"] == np.count_nonzero(values <= 0)

    # A multinomial count matrix applied to each fixed seed gives the same paired draws.
    rng = np.random.default_rng(study["seeds_for_bootstrap"])
    boot = np.empty((study["draws"], len(seeds)))
    for i in range(len(boot)):
        counts = np.bincount(rng.integers(n, size=n, dtype=np.int32), minlength=n)
        boot[i] = matched @ counts / n
    for i, seed in enumerate(seeds):
        actual = np.delete(boot, i, axis=1).mean(axis=1)
        np.testing.assert_allclose(result["without_seed"][seed], np.delete(matched, i, axis=0).mean())
        np.testing.assert_allclose(result["without_seed_ci"][seed], np.percentile(actual, [2.5, 97.5]))

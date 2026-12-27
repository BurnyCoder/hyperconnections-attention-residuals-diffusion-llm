"""Distinguish fixed-window continuation scores from prediction at the end of a document.

See corpus.panel for the zero-based offsets and reports/preregistration.md for the
full-panel estimand. This retrospective split never changes a registered decision.
"""

import numpy as np

from .analysis import analyze, frozen_cells
from .context import RESULTS, STUDY, digest, read, write
from .numeric_checks import require, same
from .reports import REPORTS, save, table

RECORD = RESULTS / "independent-audit/window-scope.json"


def classify(rows):
    """A window reaches the last token exactly when its exclusive stop equals the length."""
    starts = np.array([r["offset"] for r in rows])
    remaining = np.array([r["doc_tokens"] for r in rows]) - starts - STUDY["context"]
    require(len(rows) and (starts >= 0).all() and (remaining >= 0).all(), "Invalid document offsets")
    return remaining == 0


def compute():
    """Split paired document vectors identically for every checkpoint, then verify recombination."""
    panels = {}
    manifests = read(RESULTS / "data/manifest.json")["panels"]
    for name in ("validation", "test", "transfer"):
        path = RESULTS / f"data/{name}.json"
        require(digest(path) == manifests[name]["manifest"], f"{name} coordinates changed")
        rows = read(path)
        end = classify(rows)
        start = np.array([r["offset"] == 0 for r in rows])
        panels[name] = dict(
            windows=len(rows),
            at_start=int(start.sum()),
            at_end=int(end.sum()),
            both=int((start & end).sum()),
            neither=int((~start & ~end).sum()),
        )
        if name == "test":
            mask = end
    require(mask.any() and not mask.all(), "Expected both kinds of story window")
    cells = frozen_cells("test")
    groups = {
        group: analyze({key: vector[include] for key, vector in cells.items()})
        for group, include in (("at_end", mask), ("before_end", ~mask))
    }
    contrasts = {}
    for key, full in read(RESULTS / "analysis.json")["test"].items():
        estimates = {}
        for group, analysis in groups.items():
            row = analysis[key]
            estimates[group] = dict(
                documents=row["documents"],
                mean=row["mean"],
                ci=row["ci"],
                by_seed={str(seed): v for seed, v in row["by_seed"].items()},
            )
        count = sum(r["documents"] for r in estimates.values())
        require(count == full["documents"], "Lost test windows")
        same(sum(r["documents"] * r["mean"] for r in estimates.values()) / count, full["mean"], key)
        contrasts[key] = estimates
    return dict(panels=panels, contrasts=contrasts)


def scope_note():
    """Use the same empirical denominator in all publication formats."""
    test = read(RECORD)["panels"]["test"]
    return (
        f"Only {test['at_end']:,} of {test['windows']:,} test passages reach the story’s last token. "
        "The task measures continuation within a fixed window."
    )


def publish():
    """Describe the conditional estimates without selecting a new primary endpoint."""
    result = compute()
    write(RECORD, result)
    counts = [[key, *row.values()] for key, row in result["panels"].items()]
    rows = []
    for key, groups in result["contrasts"].items():
        values = [key]
        for row in groups.values():
            lo, hi = row["ci"]
            values.append(f"{row['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        rows.append(values)
    example = result["contrasts"]["block.M-J"]
    save(
        REPORTS / "window-scope.md",
        f"""# What does a continuation score measure?

{scope_note()} The [selection code](../src/residual_lab/corpus.py) chooses one {STUDY["context"]}-token window from each selected document using a hash. The model receives {STUDY["prefix"]} tokens and scores the following {STUDY["context"] - STUDY["prefix"]}. It can start mid-sentence. A window reaches the document boundary if its offset plus its length equals the document's token count. This says nothing about narrative closure.

{table(counts, ["Panel", "Windows", "Starts at first token", "Ends at last token", "Both", "Neither"])}

The start and end columns include whole documents. See the [validation](../results/data/validation.json), [test](../results/data/test.json) and [web](../results/data/transfer.json) coordinates. A document with L tokens has L − {STUDY["context"] - 1} eligible offsets, only one of which reaches the end. Shorter documents therefore have fewer candidate positions. The subsets can differ in length and content.

## Exploratory split of the TinyStories test panel

The [registered endpoint](preregistration.md#primary-endpoint) uses all test windows. We split them after seeing the results to check the scope of the phrase “story endings.” No checkpoints were rerun or selected. For example, block mHC minus hybrid is {example["at_end"]["mean"]:+.5f} nats/token at the end and {example["before_end"]["mean"]:+.5f} elsewhere. These are descriptive estimates. Different signs alone do not establish an effect of position.

Each cell gives a matched difference in nats/token and a pointwise 95% paired document interval conditional on the trained checkpoints. We average over matched seeds before the [percentile bootstrap](../src/residual_lab/analysis.py). We do not test for differences between groups. The [full-panel contrasts](endpoints.md) remain the basis of the study conclusions.

{table(rows, ["Contrast", "Reaches document end", "Stops earlier"])}

G is plain minus hybrid loss. M, A and J denote mHC, AttnRes and hybrid. Positive M−J and A−J favor the hybrid. Positive J−MSAR and A−MSAR favor MSAR. S is M + A − plain − J. D compares G, three_way compares S and msar_difference compares J−MSAR, each for masked diffusion minus autoregression. The block_ prefix replaces masked with block diffusion.

[Calculation](../src/residual_lab/window_scope.py) · [Per-seed results](../results/independent-audit/window-scope.json) · [Recombination tests](../tests/test_window_scope.py) · [Full estimates](../results/analysis.json)
""",
    )

"""Post hoc test of template artifacts in frozen container-change questions.

The intervention follows the logic of CheckList directional tests
(https://aclanthology.org/2020.acl-main.442/). Only the text and keys enter.
"""

import re

from .context import RESULTS, read, write
from .integrity import records, require
from .probe_check import solve
from .reports import REPORTS, save, table

DESTINATION = RESULTS / "independent-audit/2026-12-29/template-cues.json"
CONTAINERS = ("bag", "box", "basket", "hat")
PLACES = ("park", "garden", "kitchen", "room", "forest", "house", "yard", "school")
SUBJECT = re.compile(r"The (\w+)(?= was in the \w+\.)")


def cue(prompt, simple=False):
    """Use only the placement container, sentence order and ordered location words."""
    placement = re.search(r"left the \w+ in the (\w+)\.", prompt)
    locations = list(re.finditer(r" was in the (\w+)\.", prompt))
    require(placement and len(locations) == 2, "Expected two locations and one placement")
    c = CONTAINERS.index(placement[1])
    index = c % 2
    # For placement first, both containers have the same parity. The generator's
    # cyclic choice of locations identifies whether the second container was used.
    if not simple and placement.start() < locations[0].start():
        p = PLACES.index(locations[index][1])
        if (c - p) % 4 in (1, 2):
            index = 1 - index
    return locations[index][1]


def exchange(prompt):
    """Swap the two location subjects, leaving the location sequence unchanged."""
    first, second = SUBJECT.findall(prompt)
    subjects = iter((second, first))
    return SUBJECT.sub(lambda _: "The " + next(subjects), prompt)


def summary():
    """Read the actual evaluation questions, checking all keys by following the facts."""
    # This common panel is shared by all runs (scripts/check_statistics.py).
    archive = records(RESULTS / "T01/reasoning.jsonl.zst")
    rows = [r for r in archive if r["task"] == "deduction" and r["change"] == "container"]
    group = next(
        r for r in read(RESULTS / "data/probe-structure.json")["groups"] if r["change"] == "container"
    )
    require(len(rows) == len({r["pair"] for r in rows}) == group["pairs"], "Incomplete pair set")
    result = {}
    for mode in ("simple", "original", "swapped"):
        hits = []
        for row in rows:
            pair = []
            for prompt, label in zip(row["prompts"], row["correct"], strict=True):
                text = exchange(prompt) if mode == "swapped" else prompt
                key = row["answers"][1 - label if mode == "swapped" else label].strip()
                require(solve(text) == (key, 2), "Unexpected semantic key")
                pair.append(cue(text, simple=mode == "simple") == key)
            require(len(pair) == 2, "Expected a pair")
            hits.append(pair)
        result[mode] = dict(
            pairs=len(rows),
            correct_pairs=sum(map(all, hits)),
            prompts=sum(map(len, hits)),
            correct_prompts=sum(map(sum, hits)),
        )
    return result


def note(result):
    """Keep the original and manipulated denominators visible together."""
    a, b = result["original"], result["swapped"]
    return (
        f"A rule based on word order and word identities solved {a['correct_pairs']}/{a['pairs']} "
        f"container-change pairs without reading which container was where. Swapping the two "
        f"container names in the location statements reduced that to {b['correct_pairs']}/{b['pairs']}. "
        "This post hoc check identifies a shortcut in the questions. It cannot tell us whether any model used it."
    )


def publish():
    """Generate an inspectable counterexample and reproducible counts from archived text."""
    result = summary()
    write(DESTINATION, result)
    labels = {"simple": "Parity only", "original": "Full rule", "swapped": "Full rule after swapping"}
    rows = [
        [labels[key], f"{r['correct_prompts']}/{r['prompts']}", f"{r['correct_pairs']}/{r['pairs']}"]
        for key, r in result.items()
    ]
    first = next(r for r in records(RESULTS / "T01/reasoning.jsonl.zst") if r["change"] == "container")
    prompt = first["prompts"][0]
    example = [
        [label, text, solve(text)[0], cue(text)]
        for label, text in (("Original", prompt), ("Swapped", exchange(prompt)))
    ]
    save(
        REPORTS / "template-cues.md",
        f"""# Do both locations force a two-step deduction?

{note(result)}

{table(example, ["Case", "Prompt", "Follows the facts", "Follows the cue"])}

The control exchanges the subjects of the location sentences. It keeps the order of the locations and the object’s placement unchanged. A [symbolic check](../src/residual_lab/probe_check.py) follows both links and verifies the reversed key for every prompt. The intervention changes text only in memory. There are no new model scores.

{table(rows, ["Rule", "Correct prompts", "Both prompts correct"])}

## What the rule can see

The rule reads one prompt at a time. It never sees the candidate list, labels, pair ID, name, or subjects of the location sentences. It uses the [generator’s](../src/residual_lab/probes.py) fixed word lists. Count from zero in both lists.

1. Find the container in the placement sentence in this list — {", ".join(CONTAINERS)}. Call its index `c`. Choose the first location for even `c` and the second for odd `c`. This is the parity rule.
2. Only when placement comes first, find the chosen location in this list — {", ".join(PLACES)}. Call its index `p`. Switch to the other location if the remainder of `c − p` modulo four is one or two.

This is a counterexample to the claim that a perfect score would require connecting the two facts. We derived the rule after seeing the template. Its accuracy describes this finite set only. The original task results stand. The story continuation test uses different data and no template answers.

For a future evaluation, include both bindings for every fixed placement and sentence order, balance names and location order independently, and reserve unseen templates. Score whether answers change correctly when only the bindings change.

[Frozen questions and responses](../results/T01/reasoning.jsonl.zst) · [Counts](../results/independent-audit/2026-12-29/template-cues.json) · [Calculation](../src/residual_lab/template_cues.py) · [CheckList](https://aclanthology.org/2020.acl-main.442/) · [HANS](https://aclanthology.org/P19-1334/)
""",
    )
    return result

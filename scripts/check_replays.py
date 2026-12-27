"""Verify and summarize one final validation batch per checkpoint, separately from GPU results.

Collect the JSON files written by residual_lab.reproduce --cpu --record in a fresh directory.
The scorer uses natural logs. See reports/preregistration.md and
https://docs.pytorch.org/docs/stable/notes/randomness.html for the comparison limits.
"""

import argparse
import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

from residual_lab.context import RESULTS, RUNS, STUDY, digest, read, write

AUDIT = RESULTS / "independent-audit"
RECEIPT = AUDIT / "cpu-replay.json"


def input_digest(examples):
    """Hash ordered prefix and reference IDs separately from the original completions."""
    windows = [[e["prompt_ids"], e["reference_ids"]] for e in examples]
    if any(len(p) != STUDY["prefix"] or len(p) + len(y) != STUDY["context"] for p, y in windows):
        raise ValueError("Unexpected validation window")
    return hashlib.sha256(json.dumps(windows, separators=(",", ":")).encode()).hexdigest()


def verify(records):
    """Reject missing runs, duplicates, wrong checkpoints, invalid counts and nonfinite errors."""
    weights = {}
    for name in ("frozen-checkpoints", "continuation-checkpoints"):
        snapshot = read(RESULTS / f"{name}.json")["checkpoints"]
        if weights.keys() & snapshot.keys():
            raise ValueError("Overlapping freezes")
        weights.update(snapshot)
    if sorted(r["run"] for r in records) != sorted(weights) or set(weights) != {r["id"] for r in RUNS}:
        raise ValueError("Expected one CPU record for every frozen checkpoint")
    inputs = set()
    for record in records:
        run = record["run"]
        path = RESULTS / run
        train = read(path / "train.json")
        examples = read(path / "validation" / f"{train['steps']}.json")
        inputs.add(input_digest(examples))
        count = sum(len(e["reference_ids"]) for e in examples)
        if not (
            record["device"] == "cpu"
            and record["sha256"] == read(path / "evaluation.json")["checkpoint"]
            and record["sha256"] == weights[run] == train["weights"]["sha256"]
            and 0 <= record["identical_predictions"] <= record["scores"] == count
            and 0 <= record["identical_samples"] <= record["examples"] == len(examples)
            and 0 <= record["mean_abs"] <= record["max_abs"] < math.inf
        ):
            raise ValueError(f"{run} has inconsistent replay evidence")
    if len(inputs) != 1:
        raise ValueError("The checkpoints did not use the same ordered batch")
    return inputs.pop()


def summary(records):
    """Use one denominator for tokens and another for entire sampled sequences."""
    batch = verify(records)
    scores = sum(r["scores"] for r in records)
    return dict(
        ordered_input_sha256=batch,
        runs=len(records),
        scores=scores,
        identical_predictions=sum(r["identical_predictions"] for r in records),
        examples=sum(r["examples"] for r in records),
        identical_samples=sum(r["identical_samples"] for r in records),
        mean_abs=math.fsum(r["mean_abs"] * r["scores"] for r in records) / scores,
        max_abs=max(r["max_abs"] for r in records),
    )


def collect(directory, output):
    """Record the environment of the current replay session and protect previous measurements."""
    if output.exists():
        raise FileExistsError(output)
    records = [read(directory / f"{r['id']}.json") for r in RUNS]
    info = dict(python=platform.python_version(), torch=version("torch"), tokenizer=version("tokenizers"))
    write(
        output,
        dict(
            environment=info,
            tokenizer_sha256=digest(RESULTS / "data/tokenizer.json"),
            summary=summary(records),
            records=records,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="directory of fresh per-run JSON files")
    parser.add_argument("--output", type=Path, default=RECEIPT)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.output)
    saved = read(args.output)
    if saved["tokenizer_sha256"] != digest(RESULTS / "data/tokenizer.json"):
        raise ValueError("Tokenizer mismatch")
    if saved["summary"] != summary(saved["records"]):
        raise ValueError("Inconsistent aggregate")
    print(saved["summary"])

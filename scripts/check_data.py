"""Reconcile the frozen panels and per-run archives on CPU, without loading a model.

Run from the repository root with uv run --frozen python scripts/check_data.py.
The pinned Parquet files and packed corpus must be available as in docs/guide.md.
"""

import csv
import hashlib
import io
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tldextract
import zstandard
from dotenv import load_dotenv
from numba import njit
from tokenizers import Tokenizer

load_dotenv(".env")
HOME = Path(os.getenv("RESLAB_HOME", ".runtime"))
CORPUS = HOME / "corpus"
DATA = Path(os.getenv("RESLAB_DATA", HOME / "datasets"))
RESULTS = Path("results")
META = RESULTS / "data"


def read(path):
    """Keep the original archive fields, without importing the project's estimators."""
    return Path(path).read_text(encoding="utf-8")


def data(path):
    return json.loads(read(path))


def digest(path):
    """Match the study's LF convention for JSON and hash binary data byte for byte."""
    if path.suffix == ".json":
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lines(folder, name):
    """Stream compressed records. https://python-zstandard.readthedocs.io/en/latest/decompressor.html"""
    with (folder / f"{name}.jsonl.zst").open("rb") as raw:
        with zstandard.ZstdDecompressor().stream_reader(raw) as stream:
            return [json.loads(row) for row in io.TextIOWrapper(stream, encoding="utf-8")]


def rank(split, idx, purpose="order"):
    """Recreate the deterministic row and offset rule from src/residual_lab/corpus.py."""
    return int(hashlib.sha256(f"residual-study/v1/{split}/{idx}/{purpose}".encode()).hexdigest()[:16], 16)


def panels(meta, codec):
    """Reconstruct eligible protected rows and their exact token windows from the pinned sources."""
    files = []
    assert meta["sources"] == data("config/sources.json")
    for item in meta["sources"]:
        path = DATA / item["repo"] / item["revision"][:7] / item["file"]
        assert path.stat().st_size == item["bytes"] and digest(path) == item["sha256"]
        files.append(pq.ParquetFile(path))
    # https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean#suggested-splits-by-row-index-data-is-pre-shuffled
    story = next(files[0].iter_batches(20000, columns=["text"])).column(0)
    web = next(files[1].iter_batches(32768, columns=["id", "url", "text"]))
    extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
    domains = {}
    for idx in sorted(range(len(web)), key=lambda i: rank("transfer", i)):
        if 512 <= len(web["text"][idx].as_py()) <= 8192:
            domain = extract(web["url"][idx].as_py()).top_domain_under_public_suffix
            if domain:
                domains.setdefault(domain, idx)
        if len(domains) == 4096:
            break
    excluded = set(meta["screen"]["held_excluded"])
    assert len(domains) == meta["screen"]["web_considered"] and min(excluded) >= len(story)
    domain_ids = {i: d for j, (d, i) in enumerate(domains.items(), len(story)) if j not in excluded}
    pools = {"test": range(10000), "validation": range(10000, 20000), "transfer": domain_ids}
    arrays = {}
    for split, pool in pools.items():
        path = META / f"{split}.json"
        assert digest(path) == meta["panels"][split]["manifest"]
        chosen = data(path)
        arrays[split] = np.load(CORPUS / f"{split}.npy")
        index = 0
        for i in sorted(pool, key=lambda x: rank(split, x)):
            text = (web["text"] if split == "transfer" else story)[i].as_py()
            tokens = codec.encode(text).ids
            if len(tokens) < 128:
                continue
            offset = rank(split, i, "crop") % (len(tokens) - 127)
            assert codec.decode(tokens) == text
            assert chosen[index] == dict(
                row=i,
                offset=offset,
                domain=domain_ids[i] if split == "transfer" else None,
                source_id=web["id"][i].as_py() if split == "transfer" else i,
                ascii=text.isascii(),
                doc_bytes=len(text.encode()),
                doc_tokens=len(tokens),
                unseen=sum(b not in meta["training"]["byte_values"] for b in text.encode()),
            )
            assert arrays[split][index].tolist() == tokens[offset : offset + 128]
            index += 1
            if index == len(chosen):
                break
        assert index == len(arrays[split]) == len(chosen) == meta["panels"][split]["windows"]
    return arrays


@njit
def scan(store, begins, targets):
    """Compare every possible start directly, indexing suffixes by the first two token IDs."""
    head = np.full((4094, 4094), -1, np.int32)
    previous = np.empty(len(targets), np.int32)
    counts = np.zeros(4094, np.int64)
    for k in range(len(targets)):
        a, b = targets[k, :2]
        previous[k] = head[a, b]
        head[a, b] = k
    hits = 0
    for start in begins:
        for i in range(start, start + 128):
            counts[store[i]] += 1
            if i - start <= 96:
                j = head[store[i], store[i + 1]]
                while j != -1:
                    for t in range(2, 32):
                        if store[i + t] != targets[j, t]:
                            break
                    else:
                        hits += 1
                    j = previous[j]
    return hits, counts


def training(meta, panels, codec):
    """Check all scheduled coordinates, exact target overlap and token exposure by seed."""
    ids, keep, starts, lengths = (
        np.load(CORPUS / f"{name}.npy") for name in ("ids", "keep", "starts", "lengths")
    )
    assert ids.min() >= 20000 and keep[ids].all() and (np.diff(ids) > 0).all()
    assert len(ids) == meta["training"]["eligible"] and np.all(lengths >= 128)
    store = np.memmap(CORPUS / "train.bin", "uint16", "r")
    assert np.array_equal(starts + lengths, np.r_[starts[1:], len(store)]) and starts[0] == 0
    targets = np.concatenate(list(panels.values()))[:, -32:]
    assert store.max() < 4094 and targets.max() < 4094
    planned = data(RESULTS / "schedule.json")["common_windows"]
    exposures = data(META / "exposure.json")
    by_seed, offsets = {}, {}
    for seed in data("config/study.json")["seed_order"]:
        rows, pos = np.load(CORPUS / f"order-{seed}.npy")[:planned].T
        assert len(rows) == len(np.unique(rows)) == planned and rows.min() >= 0
        assert pos.min() >= 0 and np.all(pos + 128 <= lengths[rows])
        offsets[seed] = np.full(len(ids), -1)
        offsets[seed][rows] = pos
        hits, seen = scan(store, np.sort(starts[rows] + pos), targets)
        assert hits == sum(
            r["occurrences"] for r in data(META / "target-overlap.json")["rows"] if int(r["seed"]) == seed
        )
        by_seed[seed] = dict(
            windows=len(rows), exact_target_hits=hits, text_ids_absent_from_windows=int((seen == 0).sum())
        )
    assert np.bincount(sum(off >= 0 for off in offsets.values())).tolist() == exposures["visits"]
    for row in exposures["overlap"]:
        subset = [offsets[seed] for seed in row["seeds"]]
        lo, hi = np.minimum.reduce(subset), np.maximum.reduce(subset)
        assert (lo >= 0).sum() == row["shared_stories"]
        assert ((lo >= 0) & (hi == lo)).sum() == row["identical_windows"]
        assert np.clip((lo + 128 - hi)[lo >= 0], 0, None).sum() == row["shared_tokens"]
    # All training characters are ASCII. Single-token decoding exposes a replacement character for
    # an isolated non-ASCII byte. Any such byte is outside the training byte inventory by construction.
    alphabet = set(meta["training"]["byte_values"])
    assert max(alphabet) < 128
    unknown = np.array([any(b not in alphabet for b in codec.decode([i]).encode()) for i in range(4094)])
    assert not any(unknown[chunk].any() for chunk in np.array_split(store, 64))
    mask = unknown[panels["transfer"]]
    frozen = data(META / "transfer-unseen-mask.json")
    assert unknown.sum() == frozen["unseen_vocab_tokens"]
    assert mask[:, 96:].sum() == frozen["unseen_target_tokens"]
    assert np.where(mask[:, :96].any(1))[0].tolist() == frozen["prefix_unseen_windows"]
    assert {str(i): np.where(v)[0].tolist() for i, v in enumerate(mask[:, 96:]) if v.any()} == frozen[
        "positions"
    ]
    assert (~mask.any(1)).sum() == frozen["windows_clean_128"]
    return by_seed


def questions(codec):
    """Solve each synthetic prompt by following the object and its container, if present."""
    rows = data(CORPUS / "questions.json")
    counts = Counter()
    for row in rows:
        answers = row["answers"]
        assert all(len(codec.encode(a).ids) == 1 for a in answers)
        assert sorted(row["correct"]) == [0, 1]
        assert len(codec.encode(row["removed"]).ids) == (16 if row["task"] == "recall" else 32)
        for prompt, label in zip(row["prompts"], row["correct"], strict=True):
            assert len(codec.encode(prompt).ids) == 32
            obj, place = re.search(r"left the (\w+) in the (\w+)\.", prompt).groups()
            assert prompt.endswith(f"The {obj} was in the")
            links = dict(re.findall(r"The (\w+) was in the (\w+)\.", prompt))
            assert " " + links.get(place, place) == answers[label]
            assert sum(a + "." in prompt for a in answers) == 1 + (row["change"] == "container")
            for answer in answers:
                assert (
                    codec.encode(prompt + answer).ids == codec.encode(prompt).ids + codec.encode(answer).ids
                )
        counts[row["task"] + "_" + row["change"]] += 1
    return rows, counts


def reasoning(folder, prompts, metrics):
    """Treat ties as misses. Compare strict preference, correct switching and the shared coin control."""
    pairs = lines(folder, "reasoning")
    for p, q in zip(pairs, prompts, strict=True):
        assert all(p[k] == v for k, v in q.items())
    counts = Counter()
    for code, task in enumerate(("recall", "deduction"), 1):
        group = [p for p in pairs if p["task"] == task]
        score = np.array([p["scores"] for p in group])
        labels = np.array([p["correct"] for p in group])
        delta = score[:, :, 0] - score[:, :, 1]
        assert np.isfinite(score).all() and (score <= 0).all()
        coin = np.random.default_rng([2026, code]).integers(2, size=labels.shape)
        wins = {
            "intact": delta[:, :2] * (1 - 2 * labels) > 0,
            "removed": delta[:, 2:] * (1 - 2 * labels) > 0,
            "coin": coin == labels,
        }
        for name, result in wins.items():
            assert [p["wins"][name] for p in group] == result.tolist()
            for sub in ["", "location", "container"] if code == 2 else [""]:
                sel = np.array([not sub or p["change"] == sub for p in group])
                observed = metrics[task + ("_" + sub if sub else "") + "." + name]
                assert observed["pairs"] == sel.sum() and observed["individual"] == result[sel].mean()
                assert observed["both"] == result[sel].all(1).mean()
                if sub == "container" and name == "intact":
                    sign = np.sign(delta[sel, 0]) * np.sign(delta[sel, 1])
                    counts.update(
                        pairs=int(sel.sum()),
                        strict_same=int((sign > 0).sum()),
                        strict_switch=int((sign < 0).sum()),
                        tied=int((sign == 0).sum()),
                        both_correct=int(result[sel].all(1).sum()),
                    )
    return counts


def scores(labels, logp, predictions, metric):
    """Check token probabilities, top predictions and arithmetic independently of scoring code."""
    lp, pred = np.array(logp), np.array(predictions)
    assert labels.shape == pred.shape == lp.shape
    assert np.isfinite(lp).all() and lp.max() <= 0 and 0 <= pred.min() <= pred.max() < 4094
    loss = -lp.mean(1)
    correct = labels == pred
    assert not ((lp > -math.log(2) + 1e-6) & ~correct).any()
    assert math.isclose(loss.mean(), metric["nll"], abs_tol=1e-12)
    assert math.isclose(correct.mean(), metric["accuracy"], abs_tol=1e-7)
    if "ppl" in metric:
        assert math.isclose(math.exp(loss.mean()), metric["ppl"])
    if "per_document" in metric:
        assert np.array_equal(loss, metric["per_document"])
    return loss


def generation(folder, panel, summary, codec):
    """Rebuild the time denominator once per batch and verify the examples against their prompt IDs."""
    n = len(panel)
    batch = summary["batch"]
    events = lines(folder, f"generation-{summary['rule']}-{batch}")
    assert len(events) == 5 * batch + 3 * n
    durations, repetition = [], []
    for i, event in enumerate(events):
        offset = i - 5 * batch
        j = i if offset < 0 else offset % n
        example = event["example"]
        assert event["rep"] == offset // n and event["prompt_index"] == j
        assert example["prompt_ids"] == panel[j, :96].tolist()
        assert example["prompt"] == codec.decode(example["prompt_ids"])
        ids = example["output_ids"]
        assert (
            len(ids) == 32 and 0 <= min(ids) <= max(ids) < 4094 and example["output"] == codec.decode(ids)
        )
        fraction = 1 - len({tuple(ids[k : k + 4]) for k in range(29)}) / 29
        assert event["repeat4"] == fraction
        if offset >= 0:
            repetition.append(fraction)
            if j % batch == 0:
                durations.append(event["batch_s"])
            assert durations[-1] == event["batch_s"]
    assert summary["samples"] == len(repetition) and np.mean(repetition) == summary["repeat4"]
    assert math.isclose(sum(durations), summary["elapsed_s"])
    assert math.isclose(3 * n * 32 / sum(durations), summary["tokens_per_second"])
    return len(repetition)


def check_run(row, arrays, codec, prompts, freeze, counts):
    """Check panel order, scores, validation interventions and counterfactual answers for one run."""
    folder = RESULTS / row["id"]
    train, ev, diag = (data(folder / f"{name}.json") for name in ("train", "evaluation", "diagnostics"))
    assert row == train["row"] and train["utc"] <= freeze["utc"] <= ev["utc"]
    assert (
        train["weights"]["sha256"]
        == diag["checkpoint"]
        == ev["checkpoint"]
        == freeze["checkpoints"][row["id"]]
    )
    labels = arrays["validation"][:, 96:]
    for point, a, b in zip(
        train["validation"], lines(folder, "validation"), lines(folder, "predictions"), strict=True
    ):
        assert point["step"] == a["step"] == b["step"]
        reference = scores(labels, a["logp"], b["predictions"], point)
        counts["validation_snapshots"] += 1
    assert point["step"] == train["steps"]
    if diag["controls"]:
        assert diag["controls_sha256"] == digest(folder / "controls.jsonl.zst")
        controls = lines(folder, "controls")
        assert sorted(c["control"] for c in controls) == sorted(diag["controls"])
        for control in controls:
            metric = diag["controls"][control["control"]]
            loss = scores(labels, control["logp"], control["predictions"], metric)
            assert np.array_equal(loss - reference, metric["delta"]["per_document"])
            assert math.isclose((loss - reference).mean(), metric["delta"]["mean"])
            counts["validation_interventions"] += 1
    route = diag.get("routing", {})
    assert ("per_document" in route) == ("S" in row["extras"])
    if route:
        assert route["instrumentation_max_abs"] == 0
    if "per_document" in route:
        ce = {k: np.array(v) for k, v in route["per_document"].items()}
        for role, values in ce.items():
            assert len(values) == 128 and math.isclose(values.mean(), route["masked_ce"][role])
            if role != "intact":
                assert np.array_equal(values - ce["intact"], route["effects"][role]["per_document"])
        assert np.array_equal(ce["swap"] - ce["match"], route["swap_minus_match"]["per_document"])
        counts["role_diagnostics"] += 1
    cases = {"test": ev["test"], "transfer": ev["transfer"], **ev["policies"]}
    generation_panel = arrays["test"][:128]
    for split, metric in cases.items():
        if split == "left":
            assert math.isclose(np.mean(ev["test"]["per_document"][:128]), metric["nll"])
            continue
        target = arrays.get(split, generation_panel)[:, 96:]
        panel = lines(folder, split)
        assert [p["i"] for p in panel] == list(range(len(target)))
        assert metric["manifest"] == digest(
            META / ("transfer.json" if split == "transfer" else "test.json")
        )
        order = np.array([p["order"] for p in panel])
        assert (np.sort(order, axis=1) == np.arange(32)).all()
        if split in arrays:
            assert (order == np.arange(32)).all()
        if row["family"] == "block":
            assert (order // 16 == np.arange(32) // 16).all()
        loss = scores(target, [p["logp"] for p in panel], [p["prediction"] for p in panel], metric)
        counts[split + "_windows"] += len(target)
        if split == "transfer":
            ascii_subset = [a["ascii"] for a in data(META / "transfer.json")]
            assert (
                sum(ascii_subset) == metric["ascii_n"] and loss[ascii_subset].mean() == metric["ascii_nll"]
            )
    for summary in ev["generation"]:
        counts["timed_samples"] += generation(folder, generation_panel, summary, codec)
    counts["runs"] += 1
    return reasoning(folder, prompts, ev["reasoning"])


def main(out=RESULTS / "independent-audit" / "data.json"):
    """Emit only aggregate counts, keeping raw texts, frozen scores and seeds unchanged."""
    if not __debug__:
        raise RuntimeError("Run without -O so all consistency checks are active.")
    manifest = data(META / "manifest.json")
    assert data(RESULTS / "schedule.json")["corpus"] == digest(META / "manifest.json")
    for name, expected in manifest["artifacts"].items():
        assert digest(CORPUS / name) == expected
    assert digest(META / "tokenizer.json") == manifest["artifacts"]["tokenizer.json"]
    codec = Tokenizer.from_file(str(META / "tokenizer.json"))
    arrays = panels(manifest, codec)
    exposure = training(manifest, arrays, codec)
    prompts, groups = questions(codec)
    waves = [data(RESULTS / f"{name}-checkpoints.json") for name in ("frozen", "continuation")]
    assert waves[1]["previous"] == digest(RESULTS / "frozen-checkpoints.json")
    counts, totals, records = Counter(), Counter(), {}
    for row in csv.DictReader(read("config/runs.csv").splitlines()):
        (freeze,) = [w for w in waves if row["id"] in w["checkpoints"]]
        result = check_run(row, arrays, codec, prompts, freeze, counts)
        records[row["id"]] = dict(result)
        totals.update(result)
    assert len(records) == sum(len(w["checkpoints"]) for w in waves)
    out.parent.mkdir(exist_ok=True, parents=True)
    report = dict(
        sources=len(manifest["sources"]),
        corpus_files=len(manifest["artifacts"]),
        panels={k: len(v) for k, v in arrays.items()},
        exposure=exposure,
        coverage=counts,
        probe_pairs=groups,
        container=totals,
        container_by_run=records,
    )
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(counts, totals)


if __name__ == "__main__":
    main()

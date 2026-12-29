"""Rebuild paired statistics from archived scores on CPU without loading a model.

Run from the root with uv run --frozen python scripts/check_statistics.py.
The preregistration fixes the contrasts, bootstrap seed, draws and paired units.
Only the shared paths, JSON utilities and logger come from the project.
"""

import json
import logging
import math
from collections import Counter, defaultdict
from itertools import product

import numpy as np
import zstandard
from scipy import stats

from residual_lab.context import CORPUS, RESULTS, RUNS, STUDY, digest, read, setup_log, write

SEEDS = list(map(str, STUDY["seed_order"]))
DATA = RESULTS / "data"
OUT = RESULTS / "independent-audit" / "statistics.json"


def require(condition, label):
    """Make failed checks fatal even under Python optimization."""
    if not condition:
        raise ValueError(label)


def equal(actual, expected):
    """Compare scalars or aligned arrays without allowing missing entries or broadcasting."""
    require(np.shape(actual) == np.shape(expected), "Incompatible score shapes")
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10, equal_nan=False)


def records(folder, name):
    """Read the archived score stream in its original order, before reduction."""
    with zstandard.open(folder / f"{name}.jsonl.zst", "rt", encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


class Intervals:
    """Reconstruct percentile intervals from bootstrap multiplicities, grouped by unit count."""

    def __init__(self):
        self.pending = defaultdict(list)

    def add(self, values, reference):
        """One vector entry is one document or one intact pair of prompts."""
        self.pending[len(values)].append((values, reference))

    def verify(self):
        """Use count-weighted means rather than copying the production resampling code.

        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html.
        For a fixed number of units the registered seed gives the same indices for every row.
        """
        for size, rows in self.pending.items():
            values, reference = zip(*rows, strict=True)
            columns = np.array(values, dtype=float).T
            draws = np.empty((STUDY["draws"], len(rows)))
            rng = np.random.default_rng(STUDY["seeds_for_bootstrap"])
            for start in range(0, len(draws), 128):
                part = draws[start : start + 128]
                indices = rng.integers(size, size=(len(part), size), dtype=np.int32)
                counts = np.stack([np.bincount(x, minlength=size) for x in indices]).astype(float)
                part[:] = (counts @ columns) / size
            equal(np.quantile(draws, (0.025, 0.975), axis=0).T, reference)
        return sum(map(len, self.pending.values()))


def panel(folder, name, reference, targets, intervals):
    """Check order, target counts, likelihood, perplexity and, with local targets, accuracy."""
    raw = list(records(folder, name))
    require(len(raw) == reference["windows"] == len(targets), (folder, name, "windows"))
    equal([r["i"] for r in raw], np.arange(len(raw)))
    scores = np.asarray([r["logp"] for r in raw])
    require(scores.shape == targets.shape and np.all(scores <= 0), (folder, name, "logp"))
    order = np.asarray([r["order"] for r in raw])
    if name.startswith("confidence"):
        order.sort(axis=1)
    equal(order, np.broadcast_to(np.arange(scores.shape[1]), scores.shape))
    hits = np.asarray([r["prediction"] for r in raw]) == targets
    equal(hits.mean(), reference["accuracy"])
    losses = -scores.mean(axis=1)
    equal(losses, reference["per_document"])
    equal(losses.mean(), reference["nll"])
    equal(math.exp(losses.mean()), reference["ppl"])
    intervals.add(losses, reference["ci"])
    return -scores


def reasoning(folder, table, questions, intervals):
    """Reconstruct strict wins, unchanged-prompt controls and separate fair-coin draws."""
    rows = list(records(folder, "reasoning"))
    for saved, original in zip(rows, questions, strict=True):
        require(all(saved[k] == v for k, v in original.items()), (folder, "prompt identity"))
    for index, task in enumerate(("recall", "deduction"), 1):
        pairs = [r for r in rows if r["task"] == task]
        labels = np.asarray([r["correct"] for r in pairs])
        equal(labels.sum(axis=1), np.ones(STUDY["reasoning_pairs_per_task"]))
        scores = np.asarray([r["scores"] for r in pairs])
        require(np.isfinite(scores).all(), (folder, "reasoning scores"))
        signed = scores[:, :, 1] - scores[:, :, 0]
        rng = np.random.default_rng([2026, index])
        wins = {
            "intact": signed[:, :2] * (2 * labels - 1) > 0,
            "removed": signed[:, 2:] * (2 * labels - 1) > 0,
            "coin": rng.integers(2, size=labels.shape) == labels,
        }
        groups = {task: np.ones(len(pairs), dtype=bool)}
        if task == "deduction":
            groups.update(
                {
                    f"deduction_{c}": np.array([r["change"] == c for r in pairs])
                    for c in ("location", "container")
                }
            )
        for condition, mask in wins.items():
            equal(mask, [r["wins"][condition] for r in pairs])
            for group, selector in groups.items():
                summary = table[f"{group}.{condition}"]
                outcomes = mask[selector]
                require(len(outcomes) == summary["pairs"], (folder, group))
                for key, values in (("individual", outcomes.mean(1)), ("both", outcomes.all(1))):
                    equal(values.mean(), summary[key])
                    intervals.add(values, summary[key + "_ci"])
    return len(rows)


def generation(folder, row):
    """Rebuild warmup and latency quantiles. The data checker covers outputs and throughput."""
    batch = row["batch"]
    stream = records(folder, f"generation-{row['rule']}-{batch}")
    times, warmup = [], []
    for i, sample in enumerate(stream):
        if i % batch == 0:
            (warmup if sample["rep"] == -1 else times).append(sample["batch_s"])
        if i == 5 * batch:
            require(sample["example"] == row["example"], (folder, "first generation"))
    equal(warmup, row["warmup_s"])
    equal(len(times) * batch, row["samples"])
    equal(np.mean(times), row["mean_batch_s"])
    equal(np.quantile(times, (.5, .9)), [row["p50_batch_s"], row["p90_batch_s"]])
    return len(times) * batch


def validation(folder, train, targets, intervals, counts):
    """Verify all monitored checkpoints and compare frozen interventions to final validation."""
    expected_steps = [math.ceil(train["steps"] * k / 20) for k in range(21)]
    equal([v["step"] for v in train["validation"]], expected_steps)
    for scores, guesses, row in zip(
        records(folder, "validation"), records(folder, "predictions"), train["validation"], strict=True
    ):
        require(scores["step"] == guesses["step"] == row["step"], (folder, "validation step"))
        loss = -np.asarray(scores["logp"]).mean(axis=1)
        equal(loss.mean(), row["nll"])
        equal(math.exp(loss.mean()), row["ppl"])
        equal((np.asarray(guesses["predictions"]) == targets).mean(), row["accuracy"])
        counts["validation_steps"] += 1
    check = read(folder / "diagnostics.json")
    equal(check["intact"], loss.mean())
    if check["controls"]:
        entries = list(records(folder, "controls"))
        require(sorted(r["control"] for r in entries) == sorted(check["controls"]), (folder, "controls"))
        for change in entries:
            result = check["controls"][change["control"]]
            alt = -np.asarray(change["logp"]).mean(axis=1)
            equal(alt.mean(), result["nll"])
            equal((np.asarray(change["predictions"]) == targets).mean(), result["accuracy"])
            equal(alt - loss, result["delta"]["per_document"])
            equal((alt - loss).mean(), result["delta"]["mean"])
            intervals.add(alt - loss, result["delta"]["ci"])
            counts["interventions"] += 1
    routing = check.get("routing", {})
    if "per_document" in routing:
        vectors = {k: np.array(v) for k, v in routing["per_document"].items()}
        for key, values in vectors.items():
            equal(values.mean(), routing["masked_ce"][key])
        for key, effect in {**routing["effects"], "swap_minus_match": routing["swap_minus_match"]}.items():
            diff = (
                vectors["swap"] - vectors["match"]
                if key == "swap_minus_match"
                else vectors[key] - vectors["intact"]
            )
            equal(diff, effect["per_document"])
            equal(diff.mean(), effect["mean"])
            intervals.add(diff, effect["ci"])
            counts["routing_effects"] += 1
    return loss


def contrasts(cells):
    """Translate the preregistered equations directly, retaining both paired axes."""
    out = {}
    for family in ("ar", "masked", "block"):
        b, m, a, j, x = (cells[family, k] for k in ("standard", "mhc", "attnres", "hybrid", "msar"))
        terms = {
            "G": b - j,
            "M-J": m - j,
            "A-J": a - j,
            "J-MSAR": j - x,
            "A-MSAR": a - x,
            "S": (b - j) - (b - a) - (b - m),
            "B-M": b - m,
            "B-A": b - a,
            "B-MSAR": b - x,
        }
        out.update({f"{family}.{key}": term for key, term in terms.items()})
        if family != "ar":
            prefix = "" if family == "masked" else "block_"
            for label, term in (("D", "G"), ("three_way", "S"), ("msar_difference", "J-MSAR")):
                out[prefix + label] = terms[term] - out["ar." + term]
    return out


def holm(p):
    """Holm adjusted values in original order. See https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html."""
    ordered = sorted(p)
    return [min(1, max((len(p) - i) * v for i, v in enumerate(ordered) if v <= x)) for x in p]


def check_effects(rows, effects, intervals, first_wave=False):
    """Verify each paired estimator and the historical coverage of the first release."""
    for name, row in rows.items():
        seeds = SEEDS
        if first_wave:
            seeds = SEEDS[:2] if name.startswith(("masked.", "block.")) else SEEDS[:1]
        require(list(row["by_seed"]) == seeds, (name, "paired seeds"))
        values = effects[name][: len(seeds)]
        means = values.mean(axis=1)
        equal(means, list(row["by_seed"].values()))
        equal(means.mean(), row["mean"])
        equal([means.min(), means.max()], row["range"])
        if len(means) > 1:
            equal(means.std(ddof=1), row["sd"])
        else:
            require(row["sd"] is None, name)
        require(values.shape[1] == row["documents"], (name, "documents"))
        intervals.add(values.mean(axis=0), row["ci"])
        if first_wave:
            require(row["decision"] == "incomplete", (name, "first-wave status"))


def sensitivity(rows, effects, intervals):
    """Check exploratory seed tests, crossed variance and power via the noncentral F law."""
    p = []
    for name, row in rows.items():
        x = effects[name]
        seeds, docs = x.mean(axis=1), x.mean(axis=0)
        result = stats.ttest_1samp(seeds, 0)
        p.append(result.pvalue)
        equal([result.statistic, result.pvalue], [row["t_seed"], row["p_seed"]])
        equal(result.confidence_interval(), row["seed_ci"])
        equal(stats.ttest_1samp(docs, 0).pvalue, row["p_doc"])
        equal(stats.wilcoxon(docs).pvalue, row["p_wilcoxon"])
        equal(docs.mean(), row["mean"])
        intervals.add(docs, row["doc_ci"])
        # Var(grand mean) = seed and document variances minus the doubly counted residual.
        vs, vd = stats.sem(seeds) ** 2, stats.sem(docs) ** 2
        residual = x - seeds[:, None] - docs + x.mean()
        ve = np.square(residual).sum() / (x.size * (len(seeds) - 1) * (len(docs) - 1))
        equal(math.sqrt(max(vs, vd, vs + vd - ve)), row["se_total"])
        # Squaring a noncentral t variate gives a noncentral F with numerator df 1.
        d2 = seeds.mean() ** 2 / seeds.var(ddof=1)
        sizes = np.arange(2, max(len(seeds), row["seeds_for_80pct_power"] or 500) + 1)
        power = stats.ncf.sf(stats.f.isf(0.05, 1, sizes - 1), 1, sizes - 1, sizes * d2)
        np.testing.assert_allclose(power[len(seeds) - 2], row["power_at_n"], atol=1e-8, rtol=0)
        hits = sizes[power >= 0.8]
        require((int(hits[0]) if len(hits) else None) == row["seeds_for_80pct_power"], name)
        for seed, vector in zip(SEEDS, x, strict=True):
            intervals.add(vector, row["per_seed"][seed]["ci"])
    equal(holm(p), [r["holm_p_seed"] for r in rows.values()])
    equal(stats.false_discovery_control(p), [r["bh_q_seed"] for r in rows.values()])


def transfer(table, cells, intervals, manifest):
    """Classify tokens via raw ASCII bytes, independent of the stored UTF-8 token decoding."""
    # GPT-2 byte alphabet: ASCII 0..32 map to codepoints 256..288, visible ASCII maps to itself.
    # https://github.com/openai/gpt-2/blob/master/src/encoder.py#L8-L28
    seen = set(manifest["training"]["byte_values"])
    require(max(seen) < 127, "Revisit byte classification for a non-ASCII training corpus")
    chars = {chr(i if i > 32 else 256 + i) for i in seen}
    vocab = read(DATA / "tokenizer.json")["model"]["vocab"]
    valid = np.zeros(len(vocab), dtype=bool)
    for token, index in vocab.items():
        valid[index] = set(token) <= chars
    unseen = ~valid[np.load(CORPUS / "transfer.npy")]
    target = unseen[:, STUDY["prefix"] :]
    saved = read(DATA / "transfer-unseen-mask.json")
    flagged = {str(i): np.flatnonzero(row).tolist() for i, row in enumerate(target) if row.any()}
    require(flagged == saved["positions"], "Web target byte mask")
    equal(np.flatnonzero(unseen[:, : STUDY["prefix"]].any(1)), saved["prefix_unseen_windows"])
    equal(target.sum(), table["target_tokens_unseen"])
    metadata = read(DATA / "transfer.json")
    selectors = {
        "clean_target_windows": ~target.any(axis=1),
        "clean_128_windows": ~unseen.any(axis=1),
        "prefix_unseen_only_windows": unseen.any(axis=1) & ~target.any(axis=1),
        "full_doc_unseen_zero": [m["unseen"] == 0 for m in metadata],
        "ascii_subset": [m["ascii"] for m in metadata],
    }
    effects = contrasts(cells)
    for key, entry in table["contrasts"].items():
        delta = effects[key]
        for name, mask in (("seen_byte_tokens", ~target), ("unseen_byte_tokens", target)):
            means = delta[:, mask].mean(axis=1)
            equal(means, list(entry[name]["by_seed"].values()))
            equal(means.mean() * mask.mean(), entry[name]["weighted_contribution"])
        for name, mask in selectors.items():
            subset = delta[:, mask].mean(axis=2)
            equal(subset.shape[1], entry[name]["documents"])
            equal(subset.mean(), entry[name]["mean"])
            equal(subset.mean(axis=1), [r["mean"] for r in entry[name]["per_seed"].values()])
            intervals.add(subset.mean(axis=0), entry[name]["doc_ci"])
            for seed, vector in zip(SEEDS, subset, strict=True):
                row = entry[name]["per_seed"][str(seed)]
                intervals.add(vector, row["ci"])
                lo, hi = row["ci"]
                require(row["spans_zero"] == (lo <= 0 <= hi), f"{name} {key} {seed} interval")
    return len(table["contrasts"])


def check_window_groups(effects, registered, intervals):
    """Reconstruct both exploratory subsets from document lengths and raw token scores."""
    split = read(RESULTS / "independent-audit/window-scope.json")["contrasts"]
    require(split.keys() == registered.keys(), "Incomplete window comparisons")
    remaining = np.array([r["doc_tokens"] - r["offset"] for r in read(DATA / "test.json")])
    require(remaining.min() >= STUDY["context"], "Invalid test crop")
    count = 0
    for group, mask in (("at_end", remaining == STUDY["context"]), ("before_end", remaining > STUDY["context"])):
        for key in registered:
            row = split[key][group]
            vector = effects[key][:, mask]
            require(row["documents"] == int(mask.sum()), f"{key} window count")
            equal(vector.mean(axis=1), [row["by_seed"][s] for s in SEEDS])
            equal(vector.mean(), row["mean"])
            intervals.add(vector.mean(axis=0), row["ci"])
            count += 1
    return count


def pairwise(cells, intervals):
    """Test document means, enumerate seed signs and adjust across both panels together."""
    saved = read(RESULTS / "pairwise.json")
    expected = set(product(("test", "transfer"), ("masked", "block"), ("mhc", "attnres", "ar")))
    p = []
    for row in saved["rows"]:
        panel, family, comparator = row["panel"], row["family"], row["pair"]
        expected.remove((panel, family, comparator))
        ref = ("ar", "hybrid") if comparator == "ar" else (family, comparator)
        x = cells[panel][ref] - cells[panel][family, "hybrid"]
        test = stats.ttest_1samp(x.mean(axis=0), 0)
        equal(x.mean(), row["mean"])
        equal(x.mean(axis=1), list(row["by_seed"].values()))
        equal(test.statistic, row["t"])
        equal(test.df, row["df"])
        intervals.add(x.mean(axis=0), row["ci"])
        p.append(max(test.pvalue, saved["p_floor"]))
        np.testing.assert_allclose(p[-1], row["raw_p"], rtol=1e-9, atol=0)
        signs = np.sign(x.mean(axis=1))
        n = np.count_nonzero(signs)
        permutations = [abs(sum(seq)) for seq in product((-1, 1), repeat=n)]
        equal(np.mean(permutations >= abs(signs.sum())), row["seed_p"])
    require(not expected, "post hoc comparison omitted")
    np.testing.assert_allclose(holm(p), [r["holm_p"] for r in saved["rows"]], atol=0, rtol=1e-9)
    return len(p)


def main(out=OUT):
    """Link frozen target panels and each published summary back to the same score rows."""
    setup_log("statistics")
    manifest = read(DATA / "manifest.json")
    targets = {}
    for split in ("test", "transfer", "validation"):
        name = split + ".npy"
        require(digest(CORPUS / name) == manifest["artifacts"][name], name)
        require(digest(DATA / f"{split}.json") == manifest["panels"][split]["manifest"], split)
        targets[split] = np.load(CORPUS / name)[:, STUDY["prefix"] :]
    require(digest(CORPUS / "questions.json") == manifest["artifacts"]["questions.json"], "questions")
    questions = read(CORPUS / "questions.json")
    distinct_prompts = {}
    for task in ("recall", "deduction"):
        pairs = [q for q in questions if q["task"] == task]
        distinct_prompts[task] = {
            "pairs": len(pairs),
            "intact": len({prompt for q in pairs for prompt in q["prompts"]}),
            "removed": len({q["removed"] for q in pairs}),
        }
    ascii_idx = np.array([item["ascii"] for item in read(DATA / "transfer.json")])
    intervals, counts, collected = Intervals(), Counter(), defaultdict(dict)
    for row in RUNS:
        folder = RESULTS / row["id"]
        logging.info("Checking archived scores from %s", folder.name)
        ev, train = read(folder / "evaluation.json"), read(folder / "train.json")
        require(train["row"] == row and train["weights"]["sha256"] == ev["checkpoint"], folder)
        key = row["family"], row["residual"], row["seed"]
        for split in ("test", "transfer"):
            scores = panel(folder, split, ev[split], targets[split], intervals)
            collected[split][key] = scores.mean(axis=1)
            if split == "transfer":
                collected["web_tokens"][key] = scores
            counts[split + "_token_scores"] += scores.size
        ascii_loss = collected["transfer"][key][ascii_idx]
        collected["transfer_ascii"][key] = ascii_loss
        equal(ascii_loss.mean(), ev["transfer"]["ascii_nll"])
        intervals.add(ascii_loss, ev["transfer"]["ascii_ci"])
        for policy, summary in ev["policies"].items():
            if policy == "left":
                losses = collected["test"][key][: STUDY["sampling_prompts"]]
                equal(losses.mean(), summary["nll"])
                intervals.add(losses, summary["ci"])
            else:
                panel(folder, policy, summary, targets["test"][: STUDY["sampling_prompts"]], intervals)
            counts["policy_summaries"] += 1
        counts["reasoning_pairs"] += reasoning(folder, ev["reasoning"], questions, intervals)
        for summary in ev["generation"]:
            counts["timed_generations"] += generation(folder, summary)
        collected["validation"][key] = validation(folder, train, targets["validation"], intervals, counts)
        counts["runs"] += 1
    cells = {
        split: {(f, r): np.stack([rows[f, r, seed] for seed in SEEDS]) for f, r, s in rows if s == SEEDS[0]}
        for split, rows in collected.items()
    }
    decisions = read(RESULTS / "analysis.json")
    first = read(RESULTS / "first-wave/analysis.json")
    published = read(RESULTS / "audit-sensitivity.json")
    extra = published["contrasts"]
    counts["web_byte_contrasts"] = transfer(
        published["transfer_bytes"], cells["web_tokens"], intervals, manifest
    )
    for split in decisions:
        effects = contrasts(cells[split])
        planned = {name for name in effects if ".B-" not in name}
        require(decisions[split].keys() == first[split].keys() == planned, split)
        check_effects(decisions[split], effects, intervals)
        check_effects(first[split], effects, intervals, first_wave=True)
        if split == "test":
            counts["window_group_comparisons"] = check_window_groups(effects, decisions[split], intervals)
        counts["heldout_contrasts"] += len(decisions[split])
        counts["first_wave_contrasts"] += len(first[split])
        if split in extra:
            sensitivity(extra[split], effects, intervals)
            counts["sensitivity_contrasts"] += len(extra[split])
    val = read(RESULTS / "validation-effects.json")["effects"]
    require(val.keys() == contrasts(cells["validation"]).keys(), "validation contrast roster")
    check_effects(val, contrasts(cells["validation"]), intervals)
    counts["validation_contrasts"] = len(val)
    counts["post_hoc_document_tests"] = pairwise(cells, intervals)
    counts["paired_or_single_panel_intervals"] = intervals.verify()
    d = decisions["test"]["D"]
    verdict = "mixed or uncertain"
    if min(d["by_seed"].values()) > 0 and d["ci"][0] > 0:
        verdict = "consistent positive"
    elif max(d["by_seed"].values()) < 0 and d["ci"][1] < 0:
        verdict = "consistent reversal"
    require(d["decision"] == verdict, "registered directional decision")
    result = dict(
        checked=counts,
        distinct_prompts=distinct_prompts,
        primary=d,
        masked_absolute_gain=decisions["test"]["masked.G"]["mean"],
        masked_msar_gain=decisions["test"]["masked.J-MSAR"]["mean"],
        maximum_deletion_change=float(
            np.max(np.abs(contrasts(cells["test"])["D"].mean(axis=0) - d["mean"])) / (d["documents"] - 1)
        ),
        seed_t_p=extra["test"]["D"]["p_seed"],
        seed_t_ci=extra["test"]["D"]["seed_ci"],
    )
    write(out, result)
    logging.info("Verified %s", result)


if __name__ == "__main__":
    main()

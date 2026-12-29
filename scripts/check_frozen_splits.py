"""Recheck the raw source splits without importing the training or evaluation packages.

The rules are from reports/preregistration.md. This verification does not use the
study's prefix index. It scans every overlapping five-word shingle, then verifies
candidate pairs against the normalized words themselves. No tokenizer is fitted.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tldextract
from dotenv import load_dotenv
from numba import njit
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
META = RESULTS / "data"
OUT = RESULTS / "independent-audit" / "2026-12-29" / "splits.json"
BOUNDARY = 20_000
BUCKETS = 2**22


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    if path.suffix == ".json":
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def words(text):
    """Canonical comparison form. Case folding precedes Unicode word extraction."""
    return re.findall(r"\w+", text.casefold())


def shingles(row, width):
    return {tuple(row[j : j + width]) for j in range(len(row) - width + 1)}


def verify(left, right):
    """Return all satisfied criteria. Count an exact pair even when both sets are empty."""
    a, b = shingles(left, 5), shingles(right, 5)
    common = len(a & b)
    total = len(a | b)
    span = not shingles(left, 50).isdisjoint(shingles(right, 50))
    if left == right or span or (total and 5 * common >= 4 * total):
        return dict(exact=left == right, span=span, intersection=common, union=total)
    return None


@njit
def fingerprints(data, count):
    """Parse NUL-delimited rows. Training is ASCII, protected text is already normalized."""
    # Unsigned arithmetic is for fast lookup only. Every reported pair is verified in words.
    base = np.uint64(1000003)
    offsets = np.zeros(count + 1, np.int64)
    keys = np.empty(len(data), np.uint64)
    doc = cursor = length = 0
    h = np.uint64(0)
    for x in data:
        if 65 <= x <= 90:
            x += 32
        if x >= 128 or 97 <= x <= 122 or 48 <= x <= 57 or x == 95:
            h = h * np.uint64(257) + np.uint64(x)
            length += 1
            continue
        if length:
            keys[cursor] = h
            cursor += 1
            length = 0
            h = np.uint64(0)
        if x == 0:
            doc += 1
            offsets[doc] = cursor
    # Write over each first word only after using it for the last time.
    for doc in range(count):
        for i in range(offsets[doc], offsets[doc + 1] - 4):
            h = keys[i]
            for j in range(1, 5):
                h = h * base + keys[i + j]
            keys[i] = h ^ (h >> np.uint64(31))
    return offsets, keys[:cursor]


def encode(texts):
    require(all("\0" not in text for text in texts), "Unexpected NUL in source")
    raw = ("\0".join(texts) + "\0").encode()
    return fingerprints(np.frombuffer(raw, np.uint8), len(texts))


@njit
def lookup(keys, owners):
    """Keep every posting, including all collisions."""
    head = np.full(BUCKETS, -1, np.int32)
    links = np.empty(len(keys), np.int32)
    for i, key in enumerate(keys):
        bucket = key % np.uint64(BUCKETS)
        links[i] = head[bucket]
        head[bucket] = i
    return head, links, keys, owners


def index(protected):
    """Index the ends of every long span and a subset of distinct five-word strings."""
    offsets, keys = encode([" ".join(row) for row in protected])
    # Approximate frequency changes the speed only. Any subset of the chosen size works.
    frequency = np.bincount((keys % BUCKETS).astype(np.int32), minlength=BUCKETS)
    thresholds, subsets, spans = [], [], []
    for i, row in enumerate(protected):
        grams = keys[offsets[i] : offsets[i + 1] - 4]
        unique = np.unique(grams)
        n = len(unique)
        require(n > 0 and n == len(shingles(row, 5)), f"Invalid protected shingle count at {i}")
        size = n // 3 + 1
        subsets.append(unique[np.argsort(frequency[unique % BUCKETS])[:size]])
        # Jaccard >= 4/5 implies at most floor(n/5) protected shingles can be absent.
        thresholds.append(size - n // 5)
        # Every common 50-word span must agree on its first and last five words.
        spans.append(grams[:-45] ^ (grams[45:] * np.uint64(31337)))

    def build(rows):
        owners = np.repeat(np.arange(len(rows), dtype=np.int32), list(map(len, rows)))
        return lookup(np.concatenate(rows), owners)

    return np.array(thresholds), build(subsets), build(spans)


@njit
def candidates(offsets, keys, threshold, near, span):
    """Repeated query shingles can only add candidates, never remove a true match."""
    last = np.full(len(threshold), -1, np.int64)
    hits = np.zeros_like(last)
    pairs = []
    for doc in range(len(offsets) - 1):
        start, stop = offsets[doc], offsets[doc + 1] - 4
        for i in range(start, stop):
            for kind in range(2 if i + 45 < stop else 1):
                head, links, values, owners = near if kind == 0 else span
                key = keys[i] if kind == 0 else keys[i] ^ (keys[i + 45] * np.uint64(31337))
                j = head[key % np.uint64(BUCKETS)]
                while j != -1:
                    if key == values[j]:
                        other = owners[j]
                        if last[other] != doc:
                            last[other] = doc
                            hits[other] = 0
                        if hits[other] < threshold[other]:
                            hits[other] += 1 if kind == 0 else threshold[other]
                            if hits[other] >= threshold[other]:
                                pairs.append((doc, other))
                    j = links[j]
    return pairs


def check_search():
    """Exercise threshold equality, repeated words and both span boundaries."""
    a = [f"word{i}" for i in range(24)]
    b = [f"name{i}" for i in range(90)]
    reference = [a, b, ["a"] * 50]
    queries = [a[:20], a[:19], b[10:60], b[:49], ["a"] * 5, b[-50:], b[:50]]
    expected = {(i, j) for i, row in enumerate(queries) for j, r in enumerate(reference) if verify(row, r)}
    possible = candidates(*encode(["! ".join(q).upper() for q in queries]), *index(reference))
    actual = {(i, j) for i, j in possible if verify(queries[i], reference[j])}
    require(actual == expected and (0, 0) in actual and (1, 0) not in actual, "Filter test failed")


def web_pool(file):
    """Rebuild the precise source pool independently of the frozen removal indices."""
    extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
    block = next(file.iter_batches(32768, columns=["text", "url"]))
    pool = {}

    def key(i):
        return hashlib.sha256(f"residual-study/v1/transfer/{i}/order".encode()).digest()[:8]

    for i in sorted(range(len(block)), key=key):
        text = block["text"][i].as_py()
        if 512 <= len(text) <= 8192:
            domain = extract(block["url"][i].as_py()).top_domain_under_public_suffix
            if domain:
                pool.setdefault(domain, (i, text))
        if len(pool) == 4096:
            break
    return list(pool.values())


def scan(story, web, corpus, manifest):
    """Verify all protected-to-protected and training-to-protected pairs in the raw files."""
    protected = next(story.iter_batches(BOUNDARY, columns=["text"]))[0].to_pylist()
    pool = web_pool(web)
    protected = [words(text) for text in protected + [text for _, text in pool]]
    search = index(protected)
    conflicts = []
    excluded, rejected = set(), set()
    paired = candidates(*encode([" ".join(row) for row in protected]), *search)
    require(len({i for i, j in paired if i == j}) == len(protected), "Missing positive control")
    for i, j in paired:
        if i > j and (match := verify(protected[i], protected[j])):
            conflicts.append(dict(protected=i, other=j, **match))
            excluded.add(i)
    offset = 0
    for batch in story.iter_batches(8192, columns=["text"]):
        first = max(0, BOUNDARY - offset)
        texts = batch[0].slice(first).to_pylist() if first < len(batch) else []
        if texts:
            require(all(t.isascii() for t in texts), "Unexpected non-ASCII story")
            for i, j in candidates(*encode(texts), *search):
                if match := verify(words(texts[i]), protected[j]):
                    row = offset + first + i
                    conflicts.append(dict(training=row, other=j, **match))
                    if j < BOUNDARY:
                        rejected.add(row)
                    else:
                        excluded.add(j)
        offset += len(batch)
        if offset % (8192 * 64) == 0:
            print(f"Checked {offset:,} source rows", flush=True)
    keep = np.load(corpus / "keep.npy")
    require(offset == len(keep) and not keep[:BOUNDARY].any(), "Unexpected split boundary")
    removed = set((np.flatnonzero(~keep[BOUNDARY:]) + BOUNDARY).tolist())
    require(rejected == removed, "Different raw training exclusions")
    require(sorted(excluded) == manifest["screen"]["held_excluded"], "Different protected exclusions")
    require(len(pool) == manifest["screen"]["web_considered"], "Different web pool")
    return dict(
        story_rows=offset,
        protected_stories=BOUNDARY,
        protected_web=len(pool),
        cross_pairs=(offset - BOUNDARY) * len(protected),
        protected_pairs=len(protected) * (len(protected) - 1) // 2,
        training_removed=sorted(removed),
        protected_removed=sorted(excluded),
        web_source_rows={str(j): pool[j - BOUNDARY][0] for j in sorted(excluded) if j >= BOUNDARY},
        conflicts=conflicts,
    )


@njit
def matches(store, ends, vocab, widths, source):
    """Decode each packed ASCII document, matching its bytes and its exact endpoint."""
    # Check bounds before indexing. A single missing or added character is a failure.
    cursor = start = 0
    for stop in ends:
        for i in range(start, stop):
            token = store[i]
            for j in range(widths[token]):
                if cursor >= len(source) or source[cursor] != vocab[token, j]:
                    return False
                cursor += 1
        if cursor >= len(source) or source[cursor] != 0:
            return False
        cursor += 1
        start = stop
    return cursor == len(source)


def verify_storage(story, corpus, manifest):
    """Test raw-to-packed identities and independently regenerate every training coordinate."""

    def array(name):
        require(digest(corpus / name) == manifest["artifacts"][name], name)
        return np.load(corpus / name, mmap_mode="r")

    keep, ids, starts, lengths = map(array, ("keep.npy", "ids.npy", "starts.npy", "lengths.npy"))
    require(ids[0] >= BOUNDARY and keep[ids].all() and (np.diff(ids) > 0).all(), "Stored IDs")
    require(lengths.min() >= 128 and len(lengths) == len(ids), "Eligible story lengths")
    for seed, info in manifest["max_schedule"].items():
        rows = np.random.default_rng([int(seed), 0, 1]).permutation(len(ids))
        offsets = np.random.default_rng([int(seed), 0, 2]).integers(lengths[rows] - 127)
        saved = array(f"order-{seed}.npy")
        require(len(saved) == info["total"], "Schedule length")
        require(np.array_equal(saved, np.stack((rows, offsets), axis=1)[: len(saved)]), "Crop order")

    for name in ("tokenizer.json", "train.bin"):
        require(digest(corpus / name) == manifest["artifacts"][name], name)
    # Single-token decoding is sufficient for ASCII stories. Multi-byte UTF-8 web text is excluded.
    # https://huggingface.co/docs/tokenizers/api/tokenizer#tokenizers.Tokenizer.decode
    codec = Tokenizer.from_file(str(corpus / "tokenizer.json"))
    pieces = [codec.decode([i]).encode() for i in range(codec.get_vocab_size())]
    widths = np.array(list(map(len, pieces)))
    vocab = np.zeros((len(pieces), widths.max()), np.uint8)
    for i, piece in enumerate(pieces):
        vocab[i, : widths[i]] = np.frombuffer(piece, np.uint8)
    store = np.memmap(corpus / "train.bin", dtype=np.uint16, mode="r")
    ends = lengths.cumsum()
    require(store.max() < len(pieces) and len(store) == ends[-1], "Token range")
    require(starts[0] == 0 and np.array_equal(starts[1:], ends[:-1]), "Packed offsets")
    offset = count = 0
    for batch in story.iter_batches(8192, columns=["text"]):
        hi = int(ids.searchsorted(offset + len(batch)))
        if hi > count:
            rows = batch[0].take(ids[count:hi] - offset).to_pylist()
            raw = ("\0".join(rows) + "\0").encode("ascii")
            lo = starts[count]
            require(
                matches(store[lo:], ends[count:hi] - lo, vocab, widths, np.frombuffer(raw, np.uint8)),
                f"Packed text differs starting at batch {offset}",
            )
        count = hi
        offset += len(batch)
    require(count == len(ids) == manifest["training"]["eligible"], "Incomplete packed corpus")
    print(f"Verified the text of {count:,} training stories and the saved crop schedules.", flush=True)


def inputs():
    """Resolve the source files and verify their identities against the freeze."""
    load_dotenv(ROOT / ".env")
    home = Path(os.getenv("RESLAB_HOME", ROOT / ".runtime"))
    corpus = home / "corpus"
    data = Path(os.getenv("RESLAB_DATA", home / "datasets"))
    manifest = read(META / "manifest.json")
    require(digest(META / "manifest.json") == read(RESULTS / "schedule.json")["corpus"], "Manifest")
    require(digest(corpus / "keep.npy") == manifest["artifacts"]["keep.npy"], "Training mask")
    files = []
    for item in manifest["sources"]:
        path = data / item["repo"] / item["revision"][:7] / item["file"]
        require(digest(path) == item["sha256"], item["file"])
        files.append(pq.ParquetFile(path))
    return files, corpus, manifest


def main():
    """Run the small filter test before processing the entire frozen study."""
    check_search()
    files, corpus, manifest = inputs()
    verify_storage(files[0], corpus, manifest)
    result = scan(*files, corpus, manifest)
    result["manifest"] = digest(META / "manifest.json")
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(OUT)


if __name__ == "__main__":
    main()

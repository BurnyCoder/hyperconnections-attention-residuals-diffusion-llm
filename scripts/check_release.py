"""Reconcile the public study against the tree immediately before the CPU review.

Use the full Git history for this check. See https://git-scm.com/docs/git-ls-tree
and https://git-scm.com/docs/git-diff for the inventory and index comparisons.
"""

import argparse
import re
import subprocess
from collections import Counter
from pathlib import Path

from residual_lab.context import RESULTS, ROOT, read, write
from residual_lab.publish import model_card

BASE = "eb2d4e9f02382776f8ecf4600aea0525bc3d89ed"
LEDGER = RESULTS / "independent-audit/coverage.json"
FIGURE = re.compile(r"!\[[^\]]*\]\((?:\.\./)?docs/figures/([^)]+)\)")


def git(*args):
    """Run at the repository root and keep filenames independent of shell quoting."""
    return subprocess.check_output(["git", *args], cwd=ROOT).decode()


def inventory(files, destination):
    """Provide a line index to replay the review without duplicating text or previous reviews."""
    if destination.exists():
        raise FileExistsError(destination)
    entries = {}
    for path in files:
        source = ROOT / path
        if path.startswith("reports/reviews/"):
            item = {"scope": "historical review excluded"}
        elif source.suffix in {".md", ".py", ".js", ".html", ".svg", ".css"}:
            lines = source.read_text(encoding="utf-8").splitlines()
            headings = r"^#{1,6} |^ *(?:async )?(?:def|class|function) |<(?:section|h[1-4])\b"
            item = {
                "scope": "current text index",
                "sections": [n for n, line in enumerate(lines, 1) if re.search(headings, line)],
                "references": [
                    n for n, line in enumerate(lines, 1) if re.search(r"https?://|\]\(|href=", line)
                ],
            }
        elif path.startswith("results/T"):
            item = {"scope": "archived run"}
        elif path.startswith("docs/figures/") or source.suffix == ".pdf":
            item = {"scope": "publication media"}
        else:
            item = {"scope": "file inventory"}
        entries[path] = item
    write(destination, entries)


def verify(index=None, *, base=BASE):
    """Check all original paths, protected files and visible media on three surfaces."""
    files = git("ls-tree", "-r", "--name-only", "-z", base).rstrip("\0").split("\0")
    missing = [p for p in files if not (ROOT / p).is_file()]
    if missing:
        raise ValueError(f"Missing original files: {missing}")
    if index:
        inventory(files, index)
    changes = git("diff", "--name-only", base, "--", "config", "results", "reports/preregistration.md")
    frozen = [p for p in files if p.startswith(("config/", "results/")) or p == "reports/preregistration.md"]
    if base == BASE:
        frozen.remove("results/audit-sensitivity.json")
    modified = set(changes.splitlines()).intersection(frozen)
    if modified:
        raise ValueError(f"Changed protected records: {sorted(modified)}")
    images = FIGURE.findall(git("show", f"{base}:README.md"))
    publications = {
        "README": (ROOT / "README.md").read_text(encoding="utf-8"),
        "summary": (ROOT / "reports/summary.md").read_text(encoding="utf-8"),
        "model card": model_card(read(ROOT / "docs/study.json"), "main"),
    }
    for surface, doc in publications.items():
        visible = FIGURE.findall(doc)
        if not set(images) <= set(visible) or "token-replay.mp4" not in doc or "<details" in doc.lower():
            raise ValueError(f"Lost visible media in {surface}")
        if any(not (ROOT / "docs/figures" / name).is_file() for name in visible):
            raise ValueError(f"Broken image in {surface}")
    for path in ("README.md", "reports/summary.md", "reports/experiments/experiments.md",
                 "docs/index.html", "reports/paper.html", "docs/paper.html"):
        before = git("show", f"{base}:{path}")
        after = (ROOT / path).read_text(encoding="utf-8")
        for pattern in (r"^#{1,6} .+$", r"^\|", r"<table\b", r"<section\b", r'<img [^>]*?src="([^"]+)'):
            lost = Counter(re.findall(pattern, before, re.M)) - Counter(re.findall(pattern, after, re.M))
            if lost:
                raise ValueError(f"{path} lost {lost}")
    counts = Counter(p.split("/", 1)[0] if "/" in p else "root" for p in files)
    return dict(
        base=base,
        files=len(files),
        by_directory=dict(sorted(counts.items())),
        protected_files=len(frozen),
        historical_reviews=sum(p.startswith("reports/reviews/") for p in files),
        figure_files=sum(p.startswith("docs/figures/") for p in files),
        inline_figures=images,
        video="docs/figures/token-replay.mp4",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="write a local per-file section and reference index")
    result = verify(parser.parse_args().index)
    if LEDGER.exists() and read(LEDGER) != result:
        raise ValueError("Coverage differs from the recorded inventory")
    write(LEDGER, result)
    print(result)

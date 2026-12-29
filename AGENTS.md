# AGENTS.md — Repository Guide for Automated Contributors

This file summarizes the architecture, immutable study invariants, verification commands, and publication workflow for `diffusion-hyperconnections-attention-residuals-llm` (`residual-lab`).

## 1. Repository Layout

- `config/` — Pinned study configuration (`study.json`, `sources.json`, `runs.csv`, `held-out-scope.json`, `continuation.json`).
- `src/residual_lab/` — Modular Python package:
  - **Model & kernels:** `model.py`, `residuals.py`, `objective.py`, `kernels.py` (Triton 4×4 Sinkhorn), `msar_gpu.py` (Triton MSAR depth/conv).
  - **Data, training & scoring:** `corpus.py`, `overlap.py`, `train.py`, `engine.py`, `score.py`, `evaluate.py`, `probes.py`, `diagnose.py`, `balance.py`.
  - **Statistics & independent audit:** `analysis.py` (preregistered contrasts), `pairwise.py` (post hoc Holm tests), `audit_sensitivity.py` (per-seed CIs, 3-seed $t$-tests, crossed-effects `SE_total`, FineWeb-Edu unseen-byte split, Sinkhorn breakdown, reasoning invariance).
  - [Window selection](src/residual_lab/corpus.py) and [boundary analysis](src/residual_lab/window_scope.py) distinguish the end of a sampled passage from the end of a source document. The [exploratory split](reports/window-scope.md) uses the same checkpoints and document scores as the full test panel.
  - **Publication & rendering:** `reports.py`, `publication.py`, `paper.py`, `conference.py`, `art.py`, `seed_plot.py`, `heldout_plot.py`, `readme.py`, `publish.py`.
- `templates/` — `overview.md` (`README.md` source template), `paper.css`, `paper.js`, `conference.css`.
- `results/` — Frozen evaluation outputs (`T01`–`T45`), `analysis.json`, `pairwise.json`, `audit-sensitivity.json`, and `data/` manifests (`tokenizer.json`, `manifest.json`, `transfer-unseen-mask.json`, `exposure.json`).
- `reports/` — Preregistration (`preregistration.md`), amendments (`amendments.md`), literature/methods reviews, `audit-sensitivity.md`, `paper.html` / `paper.pdf`, `poster.pdf`, per-run `experiments/`, and adversarial `reviews/`.
- `docs/` — GitHub Pages explorer (`index.html`, `chat.html`, `study.json`, `figures/*.svg|png|gif|mp4`, `inference/*.onnx`).
- `tests/` — Pytest verification suite (`tests/test_*.py`) and Node.js tests of chat logic with a simulated forward function ([tests/chat.test.js](tests/chat.test.js)). The [browser verifier](src/residual_lab/browser_verify.py) separately exercises real weights.

## 2. Immutable Study Invariants

Never modify or overwrite any of the following frozen records:
- Trained model weights (`.runtime/models/` and Hugging Face Hub checkpoints) and weight manifests (`results/frozen-checkpoints.json`, `results/continuation-checkpoints.json`).
- Raw per-run archives (`results/T*/evaluation.json`, `*.jsonl.zst`, `train.json`, `balance.json`, `diagnostics.json`, `hub-replay.json`).
- Frozen protocol (`reports/preregistration.md`) and first-wave snapshot (`results/first-wave/analysis.json`).
- Preregistered contract keys in [results/analysis.json](results/analysis.json). Keep post hoc sensitivity analyses in [results/audit-sensitivity.json](results/audit-sensitivity.json) and separate verification records in [results/independent-audit/](results/independent-audit/).

## 3. Environment & Core Commands

Use [`uv`](https://docs.astral.sh/uv/) with the committed `uv.lock` (Python 3.13 on Windows x64). Never store secrets inside tracked files; use `.env` (gitignored).

```powershell
# Sync locked environment
uv sync --frozen

# Recompute independent audit sensitivity tables from frozen archives
uv run --frozen python -m residual_lab.audit_sensitivity

# Rebuild the publication from saved analysis and examples. See docs/guide.md for separate replay steps.
uv run --frozen reslab render

# Check saved CPU replay records. Neither this command nor the window tests load model weights.
uv run --frozen python scripts/check_replays.py
uv run --frozen python -m pytest -q tests/test_window_scope.py tests/test_audit_sensitivity.py

# Rebuild README and media only (fast check after editing templates/overview.md)
uv run --frozen python -m residual_lab.readme

# For an archive-only review use the guarded selection, even on a CPU-only machine.
$env:CUDA_VISIBLE_DEVICES = "-1"
uv run --frozen python scripts/test_archives.py
uv run --frozen python scripts/check_archive_release.py
node --test tests/chat.test.js
```

Only when model execution is permitted, use the general test suite and local server.

```powershell
# The full suite includes CPU model execution. GPU-only tests skip when CUDA is unavailable.
uv run --frozen python -m pytest -p no:cacheprovider -q

# Serve the local read-only explorer (no GPU required)
uv run --frozen reslab serve
```

## 4. Reporting, Numeric Integrity & Attribution Rules

- **Zero hand-typed numbers:** Every metric in `README.md`, `paper.html`, `poster.pdf`, `docs/study.json`, `reports/audit-sensitivity.md`, and the Hugging Face model card must come from a script reading frozen files under `results/`.
- **Keep `README.md` synchronized:** Edit `templates/overview.md` or `src/residual_lab/readme.py`, never hand-edit `README.md` directly. Do not use `<details>` tags or duplicate image paths in `README.md`, and ensure every inline `docs/figures/*` image in `README.md` is also included via `readme.guide()` in `summary.md` and the Hugging Face model card.
- **No AI attribution in `README.md`, `docs/index.html`, model cards, Git commits, PRs, or issues.** The AI provenance statement belongs solely in the dedicated `AI statement` block at the bottom of `reports/paper.html` / `reports/paper.pdf`.
- **Workflow:** Make changes on a feature branch, split commits into clean functional units, verify `uv run --frozen reslab render` (zero PDF/poster overflow, zero browser errors) and all Python + Node.js tests pass, then merge via pull request.
- For a CPU-only audit, set `$env:CUDA_VISIBLE_DEVICES = "-1"` before launching any subprocesses. If inference is excluded, follow [the archive-only workflow](docs/guide.md#audit-without-training-or-inference). It supersedes the general test command above. Hiding CUDA alone permits CPU inference. Report exclusions explicitly. [The training preflight](src/residual_lab/cli.py) requires GPU checks and writes a training verification record. Keep it separate from [CPU replay](reports/reviews/independent-audit.md).
- Treat [the template shortcut](reports/template-cues.md) and [the deletion checks](reports/reviews/statistical-inference-2026-12-29.md) as post hoc. Preserve the registered endpoints. Use fresh assignments and templates for any future claim of two-fact deduction. Report the full seed test family with its [adjustments](results/independent-audit/2026-12-29/secondary.json).
- For an independent calculation from archived token scores, [reconstruct the local panels](docs/guide.md#get-the-code-and-data) before running [the statistical checker](scripts/check_statistics.py). See [requirements and commands](reports/reviews/independent-audit.md#reproduce-the-checks). Determine zero inclusion from the endpoints of the reported interval. A separate test can disagree, as in the [FineWeb-Edu analysis](reports/audit-sensitivity.md).

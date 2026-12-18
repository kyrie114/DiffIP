---
name: verify-diffip
description: "Scripted verification skill for DiffIP (Python library + CLI pipelines for LLM lineage fingerprinting, paper evidence audit, SOTA suite, Stage 0, and Stage 1). Use when verifying any DiffIP change, proving CLI/scoring behavior, or auditing paper artifacts."
disable-model-invocation: true
---

# Verify DiffIP

DiffIP is a Python library (`diffip/`) and research CLI suite (`examples/`, `llm_migration_v4/`, `llm_migration_v5/`, `llm_migration_v6/`) for representation-reversion fingerprinting and LLM lineage verification. Use the helper harness `.cursor/skills/verify-diffip/scripts/control_diffip.py` and the feature recipes in [`features/README.md`](features/README.md) to prove user-facing CLI behavior and capture evidence.

## Launch

DiffIP has no long-running server daemon; every entry point is a short-lived Python CLI.

1. **Resolve the Python interpreter.** `control_diffip.py` picks it in this order: `$DIFFIP_PYTHON` if set; on Windows `D:\Dev\Miniconda3\envs\ai-eng\python.exe` when that file exists; on this Linux host `~/miniconda3/envs/diffip-llm/bin/python` (currently `/home/lushunxin/miniconda3/envs/diffip-llm/bin/python`) when that file exists; otherwise the interpreter that launched the helper. Invoke the helper with any `python3`; do not rely on the base conda env, which lacks `torch`.
2. **Ready means `doctor` exits 0** with `healthy: true`. `gpu_ready` may stay false when torch is the CPU build (`cuda_available: false`). That is still a usable state for offline CLI features. Full 7B/8B extraction additionally needs `gpu_ready: true`.
3. **Isolate mutating runs from the main working tree**:
   Any feature that writes output files (`diffip-core`, `stage0-clean-vs-residual`, `stage1-pilot-score`) MUST run inside an isolated git worktree and disposable `DIFFIP_DATA_DIR` created by:
   ```bash
   python .cursor/skills/verify-diffip/scripts/control_diffip.py setup-worktree --run-id <run-id>
   ```
   - This creates `.verify-scratch/<run-id>/worktree` (detached at `HEAD`) and `.verify-scratch/<run-id>/data/`.
   - Concurrent runs with distinct `--run-id` values do not share scratch state. Never double-drive the same `--run-id`.
   - Always tear down with `cleanup --run-id <run-id>` when done (including after failed attempts).

## Doctor

Run this read-only check first before driving any feature, or whenever anything looks off:

```bash
python .cursor/skills/verify-diffip/scripts/control_diffip.py doctor
```

Healthy offline CLI criteria (exit code `0`):
- `numpy`, `scipy`, `sklearn`, and `torch` all import cleanly;
- `llm_migration_v4/datasets/TruthfulQA.csv` exists;
- Frozen files (`diffip/__init__.py`, `llm_migration_v4/paths.py`, `llm_migration_v5/suite_sota.py`, `llm_migration_v5/exp_clean_vs_residual.py`, `llm_migration_v5/docs/实验章节.md`, `llm_migration_v5/sota_scores/summary_metrics.json`, `llm_migration_v6/pilot_gl_equiv.py`, `paper_overleaf/main.tex`) are present;
- `gpu_ready: true` is additionally required only when running full 7B/8B model extraction on the Linux GPU server (requires `cuda_available: true`, `transformers`, and an existing `models_dir`).

## Drive

Read [`features/README.md`](features/README.md) first, then follow the exact recipe for the feature you are verifying. Every command runs through `control_diffip.py run`:

```bash
python .cursor/skills/verify-diffip/scripts/control_diffip.py run \
  --run-id <run-id> \
  --feature <feature-id> \
  --cwd <repo-or-worktree-path> \
  [--data-dir <disposable-data-dir>] \
  [--models-dir <models-dir>] \
  [--copy-out <relative-src>:<artifact-name>] \
  -- python <script-and-args>
```

- Leading `python` or `python3` after `--` is automatically resolved to the verified interpreter (`DIFFIP_PYTHON` / `D:\Dev\Miniconda3\envs\ai-eng\python.exe`).
- `control_diffip.py run` enforces `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `OMP_NUM_THREADS=1`, UTF-8 encoding, and injects `<cwd>` + `<cwd>/llm_migration_v4` into `PYTHONPATH`.

## Evidence

Every `run` writes proof artifacts into `.verify-artifacts/<run-id>/<feature-id>/` (gitignored, survives `cleanup`):
- `transcript.json`: exact command, `cwd`, `DIFFIP_DATA_DIR`, `DIFFIP_MODELS_DIR`, exit code, elapsed seconds, and copied output file paths;
- `stdout.txt` and `stderr.txt`: full terminal output;
- Any generated files copied via `--copy-out` (e.g., `pilot_report.md`, `pilot_summary.json`, `exp_clean_vs_residual_result.json`, `key_properties.png`).

Proof standards:
- Drive the real CLI scripts (`check_paper_chapter.py`, `suite_sota.py`, `exp_clean_vs_residual.py`, `pilot_gl_equiv.py`, `key_properties.py`), never private helpers or bypassed thresholds.
- Verify both stdout/exit code AND written side effects (generated JSON/Markdown reports and `git status --short` remaining clean in the main repo).
- When `seed-stage0` or `seed-stage1` synthetic `.npz` scaffolding is used locally because 110 GB real server `.npz` caches and 7B weights are absent, **explicitly label the run as an offline scoring-pipeline stand-in** and list what remains unverified until executed on the real GPU server (`transformers` model loading, real `bfloat16` perturbations, GPU forward pass, and real 7B/8B Go/No-Go numbers).

## Cleanup

Tear down disposable worktree and scratch data (never touches `.verify-artifacts/`):

```bash
python .cursor/skills/verify-diffip/scripts/control_diffip.py cleanup --run-id <run-id>
```

- Uses `git worktree remove --force` on `.verify-scratch/<run-id>/worktree` and removes `.verify-scratch/<run-id>/`.
- Never kill unrelated system processes.
- Verify `surviving_evidence_count > 0` in the JSON output and confirm `git worktree list` only lists the main repo.

## Helpers

All verification logic lives in one executable helper script: [`.cursor/skills/verify-diffip/scripts/control_diffip.py`](scripts/control_diffip.py).

- **Health check**: `python .cursor/skills/verify-diffip/scripts/control_diffip.py doctor [--json] [--worktree <path>]`
- **Isolated workspace**: `python .cursor/skills/verify-diffip/scripts/control_diffip.py setup-worktree --run-id <run-id>`
- **Stage 0 offline stand-in scaffolding**: `python .cursor/skills/verify-diffip/scripts/control_diffip.py seed-stage0 --data-dir <data-dir> [--dim 32]`
- **Stage 1 offline stand-in scaffolding**: `python .cursor/skills/verify-diffip/scripts/control_diffip.py seed-stage1 --data-dir <data-dir> [--variant brd_raw_0.05] [--dim 32]`
- **Execute & record**: `python .cursor/skills/verify-diffip/scripts/control_diffip.py run --run-id <run-id> --feature <feature-id> [--cwd <dir>] [--data-dir <dir>] [--models-dir <dir>] [--copy-out <src:dst>] -- <cmd...>`
- **Teardown**: `python .cursor/skills/verify-diffip/scripts/control_diffip.py cleanup --run-id <run-id>`
- **Overleaf figure check**: `python .cursor/skills/verify-diffip/scripts/check_overleaf_figs.py` (also invoked through `run`, see `features/paper-audit.md`). Prints `overleaf_imgs_ok: 9` when every `\\includegraphics` target under `paper_overleaf/figures/` exists.

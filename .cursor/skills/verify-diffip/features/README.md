# DiffIP verification map

This directory is the maintained source for verifying the user-facing CLI and library behavior of DiffIP. Read this index before driving the repo, then follow the matching feature file.

## Baseline preconditions

- Run `python .cursor/skills/verify-diffip/scripts/control_diffip.py doctor` and require `healthy: true` (exit code `0`).
- For any feature that writes files (`diffip-core`, `stage0-clean-vs-residual`, `stage1-pilot-score`), run `setup-worktree --run-id <run-id>` first so concurrent runs and the main working tree never collide.
- Never modify frozen thresholds, random seeds, or paper JSONs in the main repo during verification.
- On offline machines without real 7B/8B `.npz` caches, `seed-stage0` and `seed-stage1` create disposable synthetic `.npz` scaffolding under `.verify-scratch/<run-id>/data/` — always mark those runs as offline scoring-pipeline stand-ins.

## Driving conventions

- Treat every command in the feature files as literal.
- Run every CLI command through `python .cursor/skills/verify-diffip/scripts/control_diffip.py run --run-id <run-id> --feature <feature-id> ... -- <cmd>`.
- Pass `--cwd <worktree>` and `--data-dir <scratch-data-dir>` for mutating features, and `--copy-out <rel-src>:<name>` to preserve generated outputs before `cleanup`.
- Run `cleanup --run-id <run-id>` after every run (including failed runs); never remove `.verify-artifacts/<run-id>/`.

## Proof and skip reporting

- CLI proof includes the command, stdout, stderr, exit code, and `transcript.json` in `.verify-artifacts/<run-id>/<feature-id>/`.
- File-producing proofs also copy the generated output artifacts (`pilot_report.md`, `pilot_summary.json`, `exp_clean_vs_residual_result.json`, `key_properties.png`) into `.verify-artifacts/<run-id>/<feature-id>/`.
- Report any unmet precondition (for example missing `cuda` / `transformers` / real 7B weights) with the attempted command and exact blocker. Do not claim a synthetic stand-in proves GPU model extraction.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior, followed by exactly four H2 sections in this order:

1. `Sub-features` lists short IDs with one line for each behavior.
2. `How to get to it (user POV)` lists every user CLI/library entry point.
3. `Driving it with control_diffip.py` starts with `Preconditions:` and uses labeled bullets pairing each action with an exact command and observable result.
4. `Gotchas` lists traps that can waste or invalidate a verification run.

## Features

- [DiffIP Core Library & Properties](./diffip-core.md) covers `DiffIPMetric` permutation invariance, scaling invariance, temporal DP alignment, and `examples/key_properties.py`.
- [Paper Evidence & Figure Audit](./paper-audit.md) covers `check_paper_chapter.py`, `test_boundary_scores.py`, and `paper_overleaf/main.tex` figure integrity.
- [SOTA 4x4 Suite & Path Resolution](./sota-suite.md) covers `suite_sota.py status` and `paths.py` resolution for `/data/lushunxin_data/` and legacy fallbacks.
- [Stage 0 Clean vs. Residual Control](./stage0-clean-vs-residual.md) covers `exp_clean_vs_residual.py` (Q1–Q4 and `fine_tune` identity check).
- [Stage 1 Token-Anchored Dual-View Pilot](./stage1-pilot-score.md) covers `pilot_gl_equiv.py --score-only` (Dual-View PCA, 20-dir calibration, A1–A4 retention, shuffled CRN, and `pilot_report.md`).

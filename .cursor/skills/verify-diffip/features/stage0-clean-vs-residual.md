# Stage 0 Clean vs. Residual Control

Stage 0 (`llm_migration_v5/exp_clean_vs_residual.py`) performs a zero-forward ablation over cached `[32, 3, 4, 128, D]` perturbation clouds, comparing clean inputs (`C32`), local displacements (`Residual`, `N=127`), and `Full` (`N=128`) on Q1–Q4 without modifying `sota_scores/mechanism_2x2.json`.

## Sub-features

- `stage0-views` computes `CKA-center`, `CKA-std`, `ALS-raw`, and `ALS-norm` across `C32`, `Residual`, and `Full`.
- `stage0-gates` evaluates `Q1` (clean vs. residual gap), `Q2` (bidirectional `Qwen2.5-7B <-> Llama-3-8B` Experiment D calibration), `Q3` (`NEG5` drop), and `Q4` (`rep_perm`/`scale` sensitivity), writing `sota_scores/exp_clean_vs_residual_result.json`.

## How to get to it (user POV)

- Run `python llm_migration_v5/exp_clean_vs_residual.py` on a machine with cached `.npz` features (or `DIFFIP_DATA_DIR/feats_v5`).

## Driving it with control_diffip.py

Preconditions:

- An isolated worktree and disposable data directory exist (`setup-worktree --run-id <run-id>`).
- Either real cached features exist in `DIFFIP_DATA_DIR`, or `seed-stage0 --data-dir <data-dir>` was run for an offline pipeline stand-in.

- **Seed offline stand-in (only when real `.npz` caches are absent).** Run `control_diffip.py seed-stage0 --data-dir .verify-scratch/<run-id>/data --dim 32`. Exit code `0` and `SCAFFOLD_STAGE0_MANIFEST.json` is written.
- **Execute Stage 0.** Run `control_diffip.py run --run-id <run-id> --feature stage0-clean-vs-residual --cwd .verify-scratch/<run-id>/worktree --data-dir .verify-scratch/<run-id>/data --copy-out llm_migration_v5/sota_scores/exp_clean_vs_residual_result.json:exp_clean_vs_residual_result.json -- python llm_migration_v5/exp_clean_vs_residual.py`. Exit code `0`; stdout prints `[Identity]`, `[Saved]`, and JSON containing `Q1`, `Q3_llama1`, and `Q4`.
- **Proof.** Confirm `.verify-artifacts/<run-id>/stage0-clean-vs-residual/exp_clean_vs_residual_result.json` contains keys `identity_check`, `Q1`, `Q2`, `Q3`, `Q4`, and `git status --short` in the main repo is unchanged.

## Gotchas

- `exp_clean_vs_residual.py` writes directly to `llm_migration_v5/sota_scores/exp_clean_vs_residual_result.json` relative to `cwd`. Never run it against the main repo during verification — always pass `--cwd <worktree>`.
- With `seed-stage0` synthetic tensors, `identity_check` skips the `main_fine_tune.json` diff assertion (`max_abs_diff: None`) because `llm_migration_v4/scores/` is not in Git. Synthetic numbers prove only the scoring/serialization pipeline, not real 7B Q1–Q4 claims.

# Stage 1 Token-Anchored Dual-View Pilot

Stage 1 (`llm_migration_v6/pilot_gl_equiv.py`) evaluates Token-Anchored Broadcast CRN probing and Dual-View PCA (`std`, `corr`, `dual`) across 11 models and 3 end-to-end weight attacks, outputting Go/No-Go gates (G1–G4) to `llm_migration_v6/results/pilot_summary.json` and `pilot_report.md`.

## Sub-features

- `stage1-dualview-score` computes FVU similarity matrices (`std`, `corr`, `dual`) from cached `feats_pilot` or `DIFFIP_DATA_DIR/feats_v6` via `--score-only`.
- `stage1-gates-report` evaluates 20-direction zero-leakage calibration (`G2`), attack retention (`G1`: `A1_perm`, `A2_fold_orth`, `A3_rot_rmsnorm`, `A4_aniso_scale`), and shuffled-CRN causal floor (`G4`), then writes `pilot_summary.json` and `pilot_report.md`.

## How to get to it (user POV)

- Run `python llm_migration_v6/pilot_gl_equiv.py` on the GPU server for full extraction + scoring.
- Run `python llm_migration_v6/pilot_gl_equiv.py --score-only --variants <variant>` when scoring cached `.npz` features.

## Driving it with control_diffip.py

Preconditions:

- An isolated worktree and disposable data directory exist (`setup-worktree --run-id <run-id>`).
- Either real cached `feats_v6/<variant>/*.npz` files exist in `DIFFIP_DATA_DIR`, or `seed-stage1 --data-dir <data-dir> --variant brd_raw_0.05` was run for an offline stand-in.

- **Seed offline stand-in (only when real `feats_pilot/*.npz` caches are absent).** Run `control_diffip.py seed-stage1 --data-dir .verify-scratch/<run-id>/data --variant brd_raw_0.05 --dim 32`. Exit code `0` and 14 `.npz` files are created under `feats_v6/brd_raw_0.05/`.
- **Score and generate report.** Run `control_diffip.py run --run-id <run-id> --feature stage1-pilot-score --cwd .verify-scratch/<run-id>/worktree --data-dir .verify-scratch/<run-id>/data --copy-out llm_migration_v6/results/pilot_report.md:pilot_report.md --copy-out llm_migration_v6/results/pilot_summary.json:pilot_summary.json -- python llm_migration_v6/pilot_gl_equiv.py --score-only --variants brd_raw_0.05`. Exit code `0` and stdout prints the Markdown Go/No-Go table.
- **Proof.** Confirm `.verify-artifacts/<run-id>/stage1-pilot-score/pilot_report.md` and `pilot_summary.json` exist, include `std`/`corr`/`dual` rows, A1–A4 retentions, `Causal_shuffle`, and `M4_sheared_2_7b` cross-width scores.

## Gotchas

- `pilot_gl_equiv.py` writes `results/pilot_summary.json` and `results/pilot_report.md` inside `llm_migration_v6/`. Always run inside `--cwd <worktree>` so frozen results in the main repo are not overwritten.
- `M9_internlm2_7b` and `A2/A3` `float32` logit equivalence checks (`< 1e-4`) only execute during live model extraction on the GPU server; `--score-only` with `seed-stage1` only proves the Dual-View PCA scoring, 20-direction calibration, and report writer.

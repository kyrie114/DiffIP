# SOTA 4x4 Suite & Path Resolution

The SOTA 4x4 suite (`llm_migration_v5/suite_sota.py`) manages the 36-model cross-base evaluation matrix and resolves model weights, `TruthfulQA.csv`, and private feature caches via `llm_migration_v4/paths.py`.

## Sub-features

- `sota-status` lists the readiness of all 36 `Ours` and `REEF` model keys without loading any LLM weights.
- `path-resolution` resolves `DIFFIP_MODELS_DIR` (`> V4_MODELS > data/models > /data/lushunxin_data/models > /data/luo_lixuan/llms`), `DIFFIP_DATA_DIR`, and `TruthfulQA.csv`.

## How to get to it (user POV)

- Run `python llm_migration_v5/suite_sota.py status` from the repo root.
- Configure `DIFFIP_MODELS_DIR` and `DIFFIP_DATA_DIR` on the GPU server as documented in `README.md`.

## Driving it with control_diffip.py

Preconditions:

- `control_diffip.py doctor` exits `0`.

- **Print 36-model status matrix.** Run `control_diffip.py run --run-id <run-id> --feature sota-suite --cwd . -- python llm_migration_v5/suite_sota.py status`. Exit code `0`; stdout prints the 36-row `Model Key | Base | Role | Ours (.npz) | REEF (.npz)` table and summary line (`Ours ready = X/36, REEF ready = Y/36`).
- **Verify private server path override.** Run `control_diffip.py run --run-id <run-id> --feature sota-suite-paths --cwd . --models-dir /data/lushunxin_data/models --data-dir .verify-scratch/<run-id>/data -- python -c "import os, llm_migration_v4.paths as p, llm_migration_v5.suite_sota as s; from pathlib import Path; assert str(p.resolve_models_dir()).replace('\\\\','/').endswith('/data/lushunxin_data/models'); assert p.resolve_tqa_csv().exists(); fd=Path(os.environ['DIFFIP_DATA_DIR'])/'feats_v5'; fd.mkdir(parents=True, exist_ok=True); f=fd/'sota_baseA_victim.npz'; f.write_bytes(b'x'); found=s.locate_ours_feat('baseA_victim'); assert found and found.resolve()==f.resolve(); print('paths_override_ok:', found.name)"` (setup worktree/data dir first, then cleanup). Exit code `0` and stdout prints `paths_override_ok: sota_baseA_victim.npz`.

## Gotchas

- `suite_sota.py` creates `llm_migration_v5/feats/`, `reef_acts/`, `sota_scores/`, and `figs_sota/` on import (`_d.mkdir(exist_ok=True)`). When testing `locate_ours_feat` with synthetic files, run inside `<worktree>` and `<scratch-data-dir>`.
- `collect_ours`, `collect_reef`, `run_static`, and `mechanism` require real 7B/8B model weights on the Linux GPU server; only `status` and path resolution run on an offline laptop.

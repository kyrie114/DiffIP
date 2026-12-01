# Paper Evidence & Figure Audit

Paper audit verifies that every headline metric in the experimental chapter matches the frozen JSON results, QKV unpacking and joint-layer scoring pass unit tests, and every figure referenced in `paper_overleaf/main.tex` exists and is tracked by Git.

## Sub-features

- `chapter-consistency` validates `llm_migration_v5/docs/实验章节.md` against frozen JSONs via `check_paper_chapter.py`.
- `boundary-unit` validates packed QKV splitting and joint-layer ALS score equivalence via `test_boundary_scores.py`.
- `paper-figures-integrity` verifies all `\includegraphics` targets in `paper_overleaf/main.tex` and all JSON inputs in `llm_migration_v5/paper_figures/`.

## How to get to it (user POV)

- Run `python llm_migration_v5/scripts/check_paper_chapter.py` from the repo root.
- Run `python llm_migration_v5/scripts/test_boundary_scores.py` from the repo root.

## Driving it with control_diffip.py

Preconditions:

- `control_diffip.py doctor` exits `0`.
- No worktree setup is strictly required because these commands are read-only, though `<worktree>` may also be used.

- **Check experimental chapter consistency.** Run `control_diffip.py run --run-id <run-id> --feature paper-audit --cwd . -- python llm_migration_v5/scripts/check_paper_chapter.py`. Exit code `0` and stdout ends with `CHECK_OK` (including `20-pair 18/20 accuracy 11409/11520` and `four-base Ours 0.9995 / 0.9999 / 0.9999 / 0.9757`).
- **Run boundary unit tests.** Run `control_diffip.py run --run-id <run-id> --feature paper-audit-unit --cwd . -- python llm_migration_v5/scripts/test_boundary_scores.py`. Exit code `0` and stderr reports `Ran 2 tests ... OK`.
- **Check Overleaf figures and plotting JSON inputs.** Run `control_diffip.py run --run-id <run-id> --feature paper-audit-figs --cwd . -- python -c "import re, pathlib; tex=pathlib.Path('paper_overleaf/main.tex').read_text(encoding='utf-8'); imgs=re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', tex); miss=[i for i in imgs if not (pathlib.Path('paper_overleaf/figures')/i).exists()]; assert imgs and not miss, (imgs, miss); print('overleaf_imgs_ok:', len(imgs))"`. Exit code `0` and stdout prints `overleaf_imgs_ok: 9`.

## Gotchas

- `check_paper_chapter.py` rejects forbidden legacy numbers (`0.6718`, `16 KB`, `1.48`, etc.) and requires `llm_migration_v5/docs/实验章节.md` to exist.
- Because `test_boundary_scores.py` lives in `llm_migration_v5/scripts/` and imports `suite_sota`, it relies on `sys.path.insert(0, parent_dir)`. Always verify it after moving or editing `suite_sota.py`.
- `.gitignore` must retain `!paper_overleaf/figures/*.pdf` after `*.pdf` or Git will stop tracking the PDF figures.

# DiffIP Core Library & Properties

DiffIP core provides independent PCA projection, alternating closed-form representation reversion (`fit_step_alignment`), and dynamic-programming step alignment (`align_local_distances`) to verify permutation invariance, anisotropic scaling invariance, and mismatched-depth temporal alignment.

## Sub-features

- `core-import` imports `DiffIPMetric`, `fit_step_alignment`, and `align_local_distances` cleanly from `diffip`.
- `core-properties` runs `examples/key_properties.py` end to end and renders the three-panel property verification plot `key_properties.png`.

## How to get to it (user POV)

- Import `from diffip import DiffIPMetric, align_local_distances, fit_step_alignment` in Python.
- Run `python examples/key_properties.py --output-dir <dir>` from the repo root.

## Driving it with control_diffip.py

Preconditions:

- `control_diffip.py doctor` exits `0` with `matplotlib`, `numpy`, `scipy`, `sklearn` available.
- An isolated worktree exists for `<run-id>` via `setup-worktree --run-id <run-id>`.

- **Verify package API invariants.** Run an inline CLI check via `control_diffip.py run --run-id <run-id> --feature diffip-core --cwd <worktree> -- python -c "import numpy as np; from diffip import DiffIPMetric; rng=np.random.default_rng(0); v=rng.normal(size=(4,32,8)); s=v[:,:,[3,0,5,1,4,2,7,6]]*np.array([1,2,4,0.5,3,1,2,0.25]); r=DiffIPMetric(n_components=4).compare(s,v); assert r.similarity>0.999, r; print('core_similarity:', round(r.similarity,6))"`. Exit code `0` and stdout prints `core_similarity: 1.0`.
- **Generate property figure.** Run `control_diffip.py run --run-id <run-id> --feature diffip-core --cwd <worktree> --copy-out out_figs/key_properties.png:key_properties.png -- python examples/key_properties.py --output-dir out_figs`. Exit code `0` and `key_properties.png` is copied into `.verify-artifacts/<run-id>/diffip-core/key_properties.png`.
- **Verify side effects.** Confirm `<worktree>/out_figs/key_properties.png` is non-empty and the main repo `git status --short` remains untouched.

## Gotchas

- `examples/key_properties.py` defaults to `--output-dir docs/figures`; always pass `--output-dir out_figs` inside the isolated worktree so it does not recreate deleted figure directories in the main repo.
- `diffip` is pure NumPy/SciPy/scikit-learn and does not require `torch` or GPU access.

"""PCA determinism guard.

`diffip.preprocessing.project_sequences` fits one PCA per side. sklearn's
`svd_solver='auto'` selects the randomized solver for every probe shape this
project uses, and that solver draws its projection from `random_state`. Leaving
it at None pulls from numpy's global RNG, so the basis changes on every run and
the ALS residual moves with it (measured at 1.7e-7 spread for d=8 and 3.7e-5
for d=20 on the real feature cache).

`DEFAULT_PCA_RANDOM_STATE` pins it. These tests hold that fix in place:

  * the probe shape must still select the randomized solver, otherwise the
    determinism checks would silently stop exercising the bug;
  * the default must be bit-reproducible within a process;
  * the default must be bit-reproducible across fork Pool workers, which is how
    exp_dim.py / exp_layers.py actually run;
  * passing random_state=None must still drift, so nobody can "fix" a future
    regression by quietly switching to the exact solver and changing every
    historical number with it.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from diffip.preprocessing import DEFAULT_PCA_RANDOM_STATE, project_sequences  # noqa: E402
from diffip.reversion import fit_step_alignment  # noqa: E402

# Big enough that `max(shape) > 500`, small enough to stay fast.
N_SAMPLES = 256
N_FEATURES = 600
N_STEPS = 4


def _cloud(seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    return g.standard_normal((N_STEPS, N_SAMPLES, N_FEATURES)).astype(np.float64)


SUS = _cloud(11)
VIC = SUS + 0.05 * _cloud(22)


def _sim(dims: int, random_state) -> float:
    pr = project_sequences(SUS, VIC, dims, random_state=random_state)
    dl = [fit_step_alignment(pr.suspect[i], pr.victim[i]).distance
          for i in range(pr.suspect.shape[0])]
    return math.exp(-sum(dl) / len(dl))


def _sim_default_kwarg(dims: int) -> float:
    """Call without the keyword at all, so the library default is exercised."""
    pr = project_sequences(SUS, VIC, dims)
    dl = [fit_step_alignment(pr.suspect[i], pr.victim[i]).distance
          for i in range(pr.suspect.shape[0])]
    return math.exp(-sum(dl) / len(dl))


def _pool_job(args):
    dims, random_state = args
    return _sim(dims, random_state)


class SolverSelectionTest(unittest.TestCase):
    def test_probe_shape_selects_randomized_solver(self):
        """The determinism tests below are only meaningful if `auto` picks
        `randomized` for this shape. If sklearn changes the heuristic, this
        fails first and says why the rest no longer proves anything."""
        flat = SUS.reshape(-1, N_FEATURES)
        for dims in (4, 8, 12, 20, 32):
            pca = PCA(n_components=dims, random_state=DEFAULT_PCA_RANDOM_STATE)
            pca.fit(flat)
            self.assertEqual(
                pca._fit_svd_solver, "randomized",
                f"dims={dims}: expected 'auto' to select the randomized solver "
                f"for shape {flat.shape}, got {pca._fit_svd_solver!r}",
            )


class SameProcessDeterminismTest(unittest.TestCase):
    def test_default_is_bit_reproducible(self):
        for dims in (4, 8, 12, 20, 32):
            with self.subTest(dims=dims):
                reps = [_sim(dims, DEFAULT_PCA_RANDOM_STATE) for _ in range(3)]
                self.assertEqual(len(set(reps)), 1, f"dims={dims} drifted: {reps}")

    def test_omitting_random_state_matches_the_default(self):
        """The default must actually be applied, not merely documented."""
        for dims in (4, 8, 20, 32):
            with self.subTest(dims=dims):
                self.assertEqual(_sim(dims, DEFAULT_PCA_RANDOM_STATE),
                                 _sim_default_kwarg(dims))

    def test_unseeded_still_drifts(self):
        """Guards the regression where someone swaps in the exact solver to get
        determinism. That would be deterministic too, but it silently rewrites
        every historical number. The bug must stay reachable via random_state=None."""
        for dims in (8, 20):
            with self.subTest(dims=dims):
                reps = [_sim(dims, None) for _ in range(6)]
                spread = max(reps) - min(reps)
                self.assertGreater(
                    spread, 0.0,
                    f"dims={dims}: random_state=None no longer drifts "
                    f"(spread={spread:.3e}); the randomized solver is probably gone",
                )


class CrossProcessDeterminismTest(unittest.TestCase):
    def test_fork_pool_workers_agree(self):
        """exp_dim.py and exp_layers.py score inside a fork Pool. Two workers
        running the same job must return the same bits."""
        ctx = mp.get_context("fork")
        with ctx.Pool(2) as pool:
            for dims in (4, 8, 12, 20, 32):
                with self.subTest(dims=dims):
                    job = (dims, DEFAULT_PCA_RANDOM_STATE)
                    a, b = pool.map(_pool_job, [job, job])
                    self.assertEqual(a, b, f"dims={dims}: {a!r} != {b!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

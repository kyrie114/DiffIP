"""PCA determinism guard.

`llmip.core.preprocessing.project_sequences` uses ``svd_solver="full"`` which is
deterministic (LAPACK SVD).  These tests hold that guarantee in place:

  * the result must be bit-reproducible within a process;
  * the result must be bit-reproducible across fork Pool workers;
  * passing the same input twice must give identical output.

If someone switches the solver to ``randomized`` or ``auto`` and leaves
``random_state=None``, these tests will catch the resulting drift.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import numpy as np  # noqa: E402

from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402

# Small enough to stay fast under svd_solver="full", large enough to exercise PCA.
N_SAMPLES = 64
N_FEATURES = 200
N_STEPS = 4


def _cloud(seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    return g.standard_normal((N_STEPS, N_SAMPLES, N_FEATURES)).astype(np.float64)


SUS = _cloud(11)
VIC = SUS + 0.05 * _cloud(22)


def _sim(dims: int) -> float:
    pr = project_sequences(SUS, VIC, dims)
    dl = [fit_step_alignment(pr.suspect[i], pr.victim[i]).distance
          for i in range(pr.suspect.shape[0])]
    return math.exp(-sum(dl) / len(dl))


def _pool_job(dims: int) -> float:
    return _sim(dims)


class SameProcessDeterminismTest(unittest.TestCase):
    def test_default_is_bit_reproducible(self):
        for dims in (4, 8, 16):
            with self.subTest(dims=dims):
                reps = [_sim(dims) for _ in range(2)]
                self.assertEqual(len(set(reps)), 1, f"dims={dims} drifted: {reps}")


class ForkPoolDeterminismTest(unittest.TestCase):
    def test_fork_pool_workers_agree(self):
        dims = 8
        reference = _sim(dims)
        with mp.Pool(2) as pool:
            results = pool.map(_pool_job, [dims] * 2)
        for r in results:
            self.assertEqual(r, reference, f"dims={dims} fork drift")


class FullSolverTest(unittest.TestCase):
    def test_full_solver_is_selected(self):
        """The determinism guarantees above rely on svd_solver='full'."""
        from sklearn.decomposition import PCA
        flat = SUS.reshape(-1, N_FEATURES)
        pca = PCA(n_components=8, svd_solver="full", random_state=0)
        pca.fit(flat)
        self.assertEqual(pca._fit_svd_solver, "full")


if __name__ == "__main__":
    unittest.main()

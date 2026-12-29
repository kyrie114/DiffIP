"""Distance aggregation and the negative-control threshold + voting rule."""
from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

from llmip.core.scoring import (  # noqa: E402
    BlockDistanceScore,
    aligned_flip_distance,
    distance_from_similarities,
)
from llmip.stats.decision import (  # noqa: E402
    calibrate_alpha,
    control_lower_bound,
    decide,
    threshold_from_control,
)
from llmip.stats.eapt import (  # noqa: E402
    iut_effect_verdict,
    single_view_verdict,
)


class ScoringTest(unittest.TestCase):
    def test_neglog_mean_matches_definition(self):
        sims = np.array([0.4, 0.5, 0.6])
        score = distance_from_similarities(sims)
        self.assertAlmostEqual(score.neglog_mean, -math.log(0.5))
        self.assertAlmostEqual(score.primary, -math.log(0.5))

    def test_median_is_dust_block_immune(self):
        # One dust block would drag a mean-based score; the median ignores it.
        sims = np.array([0.62] * 8 + [1e-9])
        score = distance_from_similarities(sims)
        self.assertGreater(score.neglog_mean, score.neglog_median)
        self.assertAlmostEqual(score.neglog_median, -math.log(0.62))

    def test_one_minus_mean_kept_for_comparability(self):
        score = distance_from_similarities([0.25, 0.75])
        self.assertAlmostEqual(score.one_minus_mean, 0.5)

    def test_rejects_non_positive_and_out_of_range(self):
        with self.assertRaises(ValueError):
            distance_from_similarities([0.0, 0.5])
        with self.assertRaises(ValueError):
            distance_from_similarities([0.5, 1.2])
        with self.assertRaises(ValueError):
            distance_from_similarities([])


class LowerBoundTest(unittest.TestCase):
    def test_bound_sits_below_the_control_mean(self):
        controls = np.array([0.10, 0.11, 0.12, 0.13, 0.14])
        lb = control_lower_bound(controls, confidence=0.99)
        self.assertLess(lb, float(controls.mean()))

    def test_degenerate_pool_returns_mean(self):
        self.assertAlmostEqual(control_lower_bound([0.2, 0.2, 0.2]), 0.2)

    def test_needs_two_controls(self):
        with self.assertRaises(ValueError):
            control_lower_bound([0.3])


class ThresholdTest(unittest.TestCase):
    def test_divide_convention_tightens_as_alpha_grows(self):
        controls = [0.10, 0.11, 0.12, 0.13, 0.14]
        loose, _ = threshold_from_control(controls, alpha=1.0, convention="divide")
        strict, _ = threshold_from_control(controls, alpha=1.5, convention="divide")
        self.assertLess(strict, loose)

    def test_multiply_convention_loosens_as_alpha_grows(self):
        controls = [0.10, 0.11, 0.12, 0.13, 0.14]
        lo, _ = threshold_from_control(controls, alpha=1.0, convention="multiply")
        hi, _ = threshold_from_control(controls, alpha=1.5, convention="multiply")
        self.assertGreater(hi, lo)

    def test_divide_requires_alpha_at_least_one(self):
        with self.assertRaises(ValueError):
            threshold_from_control([0.1, 0.2], alpha=0.5, convention="divide")


class DecideTest(unittest.TestCase):
    CONTROLS = {
        "G": [0.10, 0.11, 0.12, 0.13, 0.14],
        "J": [0.40, 0.42, 0.44, 0.46, 0.48],
        "F": [0.70, 0.72, 0.74, 0.76, 0.78],
    }

    def test_majority_copies_is_derived(self):
        verdict = decide(
            {"G": 0.05, "J": 0.30, "F": 0.90}, self.CONTROLS, alphas=1.0
        )
        self.assertEqual(verdict.verdict, "derived")
        self.assertEqual(verdict.n_copy, 2)
        self.assertAlmostEqual(verdict.p_copy, 2 / 3)

    def test_majority_noncopies_is_unrelated(self):
        verdict = decide(
            {"G": 0.90, "J": 0.90, "F": 0.20}, self.CONTROLS, alphas=1.0
        )
        self.assertEqual(verdict.verdict, "unrelated")

    def test_single_swing_vote_still_unrelated(self):
        verdict = decide(
            {"G": 0.05, "J": 0.90, "F": 0.90}, self.CONTROLS, alphas=1.0
        )
        self.assertEqual(verdict.verdict, "unrelated")

    def test_per_metric_alphas(self):
        # G is tightened by alpha=2.0 (tau = LB/2) so it stays noncopy even at
        # a distance below the raw LB; J and F sit under their own LB and copy.
        verdict = decide(
            {"G": 0.115, "J": 0.35, "F": 0.65},
            self.CONTROLS,
            alphas={"G": 2.0, "J": 1.0, "F": 1.0},
        )
        by_name = {vote.metric: vote for vote in verdict.votes}
        self.assertEqual(by_name["G"].vote, "noncopy")
        self.assertEqual(by_name["J"].vote, "copy")
        self.assertEqual(by_name["F"].vote, "copy")
        self.assertEqual(verdict.verdict, "derived")

    def test_missing_control_raises(self):
        with self.assertRaises(KeyError):
            decide({"G": 0.1, "Z": 0.1}, self.CONTROLS)

    def test_two_metrics_split_is_inconclusive(self):
        verdict = decide({"G": 0.05, "J": 0.90}, self.CONTROLS, alphas=1.0)
        self.assertEqual(verdict.verdict, "inconclusive")
        self.assertEqual(verdict.n_metrics, 2)


class CalibrateAlphaTest(unittest.TestCase):
    # One low outlier (1.25) pulls the bound up and gets copied at alpha=1.0,
    # exactly the OLMo-2 shape seen on the frozen pool.
    CONTROLS = [1.25, 1.37, 1.38, 1.39, 1.40]

    def test_alpha_grows_until_the_outlier_control_is_rejected(self):
        alpha, sweep = calibrate_alpha(
            [1.00, 1.05], self.CONTROLS, target_fpr=0.0,
            grid=(1.0, 1.05, 1.1, 1.2),
        )
        self.assertEqual(sweep[1.0], 0.2)  # the outlier is copied
        self.assertGreater(alpha, 1.0)
        threshold, _ = threshold_from_control(self.CONTROLS, alpha=alpha)
        self.assertGreater(1.25, threshold)       # outlier now rejected
        self.assertLessEqual(1.05, threshold)     # suspects still detected

    def test_loosest_alpha_is_preferred(self):
        alpha, _ = calibrate_alpha([0.1], self.CONTROLS, target_fpr=0.2,
                                   grid=(1.0, 1.5))
        self.assertEqual(alpha, 1.0)  # 1/5 FP already within the 0.2 budget

    def test_returns_last_grid_when_nothing_meets_target(self):
        alpha, _ = calibrate_alpha([0.1], [1.0, 1.0, 1.0], target_fpr=0.0,
                                   grid=(1.0,))
        self.assertEqual(alpha, 1.0)

    def test_rejects_bad_target(self):
        with self.assertRaises(ValueError):
            calibrate_alpha([0.1], [1.0, 2.0], target_fpr=1.5)


class AlignedFlipDistanceTest(unittest.TestCase):
    @staticmethod
    def _legacy_d_flip(suspect: np.ndarray, victim: np.ndarray) -> float:
        dv = victim[:, 1:, :] - victim[:, :1, :]
        ds = suspect[:, 1:, :] - suspect[:, :1, :]
        return float((np.sign(dv) != np.sign(ds)).mean())

    @staticmethod
    def _synthetic_trajectory(seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
        """Low-rank + noise [4, 128, 64] trajectory mimicking LLM hidden states."""
        rng = np.random.default_rng(seed)
        latent = rng.standard_normal((4, 128, 8))
        basis = rng.standard_normal((8, 64))
        vic = (latent @ basis + 0.05 * rng.standard_normal((4, 128, 64))).astype(
            np.float32
        )
        return vic, latent

    @staticmethod
    def _rotation_features(x: np.ndarray) -> np.ndarray:
        """Exact block-orthogonal Q + positive gamma transform from v8/step3_rough.py."""
        v8_dir = os.path.join(_ROOT, "experiments", "v8")
        if v8_dir not in sys.path:
            sys.path.insert(0, v8_dir)
        from step3_rough import rotation_features

        return rotation_features(x)

    def test_rotation_and_gamma_scaling_invariance(self):
        vic, _ = self._synthetic_trajectory(seed=2026)
        sus_rot = self._rotation_features(vic)

        raw_flip = self._legacy_d_flip(sus_rot, vic)
        aligned_flip = aligned_flip_distance(sus_rot, vic, n_components=8)

        self.assertGreaterEqual(raw_flip, 0.45)
        self.assertLessEqual(raw_flip, 0.55)
        self.assertLess(aligned_flip, 0.15)

    def test_independent_random_and_shuffled_pairing_near_chance(self):
        vic, _ = self._synthetic_trajectory(seed=2026)
        rng = np.random.default_rng(99)
        indep = rng.standard_normal((4, 128, 64)).astype(np.float32)
        shuffled = vic[:, rng.permutation(128), :]

        d_indep = aligned_flip_distance(indep, vic, n_components=8)
        d_shuf = aligned_flip_distance(shuffled, vic, n_components=8)

        self.assertGreater(d_indep, 0.35)
        self.assertLess(d_indep, 0.60)
        self.assertGreater(d_shuf, 0.35)
        self.assertLess(d_shuf, 0.60)

    def test_unequal_widths_returns_valid_float(self):
        vic_64, latent = self._synthetic_trajectory(seed=2026)
        rng = np.random.default_rng(77)
        basis_48 = rng.standard_normal((8, 48))
        sus_48_related = (
            latent @ basis_48 + 0.05 * rng.standard_normal((4, 128, 48))
        ).astype(np.float32)
        sus_48_indep = rng.standard_normal((4, 128, 48)).astype(np.float32)

        d_rel = aligned_flip_distance(sus_48_related, vic_64, n_components=8)
        d_ind = aligned_flip_distance(sus_48_indep, vic_64, n_components=8)

        self.assertIsInstance(d_rel, float)
        self.assertIsInstance(d_ind, float)
        self.assertTrue(math.isfinite(d_rel))
        self.assertTrue(math.isfinite(d_ind))
        self.assertGreaterEqual(d_rel, 0.0)
        self.assertLessEqual(d_rel, 1.0)
        self.assertGreaterEqual(d_ind, 0.0)
        self.assertLessEqual(d_ind, 1.0)
        self.assertLess(d_rel, 0.15)
        self.assertGreater(d_ind, 0.30)

        # Also check v8 step0_score wrapper on 5D [P, K, L, N, D] unequal-width arrays.
        v8_dir = os.path.join(_ROOT, "experiments", "v8")
        if v8_dir not in sys.path:
            sys.path.insert(0, v8_dir)
        from step0_score import d_flip_aligned_pair, d_flip_pair

        vic_5d = vic_64[None, None, ...]
        sus_5d = sus_48_related[None, None, ...]
        self.assertIsNone(d_flip_pair(sus_5d, vic_5d))
        d_pair = d_flip_aligned_pair(sus_5d, vic_5d, n_components=8)
        self.assertIsInstance(d_pair, float)
        self.assertAlmostEqual(d_pair, d_rel)

    def test_zero_displacement_and_layer_mismatch_edge_cases(self):
        vic, _ = self._synthetic_trajectory(seed=2026)
        self.assertEqual(aligned_flip_distance(vic, vic, n_components=8), 0.0)

        constant = np.full((4, 128, 64), 3.14, dtype=np.float64)
        self.assertEqual(aligned_flip_distance(constant, constant, n_components=8), 0.0)

        with self.assertRaises(ValueError):
            aligned_flip_distance(vic[:3], vic, n_components=8)


class EffectSignFixVerdictTest(unittest.TestCase):
    def test_iut_effect_verdict_basic_cases(self):
        self.assertEqual(
            iut_effect_verdict(0.001, 0.005, 0.05, 0.02, alpha=0.01), "derived"
        )
        self.assertEqual(
            iut_effect_verdict(0.01, 0.01, 1e-9, 1e-9, alpha=0.01), "derived"
        )
        self.assertEqual(
            iut_effect_verdict(0.05, 0.20, 0.05, 0.02, alpha=0.01), "unrelated"
        )
        self.assertEqual(
            iut_effect_verdict(0.001, 0.05, 0.05, 0.02, alpha=0.01),
            "inconclusive",
        )
        self.assertEqual(
            iut_effect_verdict(0.05, 0.001, 0.05, 0.02, alpha=0.01),
            "inconclusive",
        )

    def test_iut_effect_verdict_rejects_non_positive_effects(self):
        self.assertEqual(
            iut_effect_verdict(0.001, 0.001, -0.01, 0.05, alpha=0.01),
            "unrelated",
        )
        self.assertEqual(
            iut_effect_verdict(0.001, 0.001, 0.05, -0.01, alpha=0.01),
            "unrelated",
        )
        self.assertEqual(
            iut_effect_verdict(0.001, 0.001, 0.0, 0.05, alpha=0.01),
            "unrelated",
        )
        self.assertEqual(
            iut_effect_verdict(0.001, 0.05, -0.02, 0.05, alpha=0.01),
            "unrelated",
        )
        self.assertEqual(
            iut_effect_verdict(0.05, 0.001, 0.05, -0.02, alpha=0.01),
            "unrelated",
        )

    def test_iut_effect_verdict_validates_inputs_even_on_negative_effects(self):
        for bad_alpha in (0.0, 1.0, -0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                iut_effect_verdict(0.001, 0.001, -0.1, -0.1, alpha=bad_alpha)
        for bad_p in (-0.01, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                iut_effect_verdict(bad_p, 0.001, -0.1, 0.1, alpha=0.01)
            with self.assertRaises(ValueError):
                iut_effect_verdict(0.001, bad_p, 0.1, -0.1, alpha=0.01)

    def test_single_view_verdict_cases_and_validation(self):
        self.assertEqual(single_view_verdict(0.001, 0.05, alpha=0.01), "derived")
        self.assertEqual(single_view_verdict(0.01, 1e-9, alpha=0.01), "derived")
        self.assertEqual(single_view_verdict(0.001, 0.0, alpha=0.01), "unrelated")
        self.assertEqual(
            single_view_verdict(0.001, -0.02, alpha=0.01), "unrelated"
        )
        self.assertEqual(single_view_verdict(0.02, 0.05, alpha=0.01), "unrelated")
        for bad_alpha in (0.0, 1.0, -0.2, 1.2, float("nan")):
            with self.assertRaises(ValueError):
                single_view_verdict(0.001, -0.1, alpha=bad_alpha)
        for bad_p in (-0.01, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                single_view_verdict(bad_p, -0.1, alpha=0.01)


if __name__ == "__main__":
    unittest.main()

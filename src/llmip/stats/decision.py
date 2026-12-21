"""Negative-control threshold + majority voting for lineage attribution.

Decision rule (distance convention: smaller means closer to the victim):

1. Take a control pool of ``J`` independently trained negatives and, for each
   metric, a distance between every control and the victim.
2. Form the one-sided lower confidence bound on the control mean::

       LB = mean(d_neg) - t_{1-gamma, J-1} * sd(d_neg) / sqrt(J)

3. Threshold ``tau = LB / alpha`` with ``alpha >= 1``. Dividing (not
   multiplying) is the fix: on the *distance* convention a multiplicative
   ``alpha > 1`` pushes the threshold *up* and loosens the test until every
   suspect is called derived. Dividing makes larger ``alpha`` stricter, which
   is the direction callers expect.
4. A metric votes ``copy`` when its distance is ``<= tau``. Majority wins:
   ``#copy >= ceil((K+1)/2)`` -> derived, the mirror -> unrelated, else
   inconclusive.

The bound is a confidence bound on the *control mean*, not a tolerance bound
on individual controls; a hard negative can still fall below ``LB`` and eat a
vote. That is why several independent metrics must agree before a call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import numpy.typing as npt

from ..utils.types import FloatArray

__all__ = [
    "MetricVote",
    "Verdict",
    "calibrate_alpha",
    "control_lower_bound",
    "decide",
    "threshold_from_control",
]

COPY = "copy"
NONCOPY = "noncopy"
DERIVED = "derived"
UNRELATED = "unrelated"
INCONCLUSIVE = "inconclusive"


def _as_1d(values: npt.ArrayLike, *, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def control_lower_bound(
    control_distances: npt.ArrayLike,
    *,
    confidence: float = 0.99,
) -> float:
    """One-sided lower confidence bound on the control-pool mean.

    Returns ``mean - t_{confidence, J-1} * sd / sqrt(J)`` with the sample
    standard deviation (``ddof=1``). Requires ``J >= 2``.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    distances = _as_1d(control_distances, name="control_distances")
    if distances.size < 2:
        raise ValueError("need at least two control distances for a t bound")
    from scipy import stats

    mean = float(distances.mean())
    sd = float(distances.std(ddof=1))
    if sd == 0.0:
        # Degenerate pool: every control agrees. Fall back to the mean so the
        # caller sees a finite threshold instead of a zero-width interval.
        return mean
    t_crit = float(stats.t.ppf(confidence, distances.size - 1))
    return mean - t_crit * sd / math.sqrt(distances.size)


def threshold_from_control(
    control_distances: npt.ArrayLike,
    *,
    alpha: float = 1.0,
    confidence: float = 0.99,
    convention: str = "divide",
) -> tuple[float, float]:
    """Return ``(threshold, lower_bound)`` for one metric.

    ``convention="divide"`` (default) gives ``tau = LB / alpha``, where
    ``alpha >= 1`` tightens the call. ``convention="multiply"`` reproduces the
    older ``tau = alpha * LB`` form and is kept only for reproducing prior
    runs -- on the distance convention it *loosens* as alpha grows.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if convention == "divide":
        if alpha < 1.0:
            raise ValueError("divide convention requires alpha >= 1")
        factor = 1.0 / alpha
    elif convention == "multiply":
        factor = alpha
    else:
        raise ValueError("convention must be 'divide' or 'multiply'")
    lb = control_lower_bound(control_distances, confidence=confidence)
    return factor * lb, lb


def calibrate_alpha(
    suspect_distances: npt.ArrayLike,
    control_distances: npt.ArrayLike,
    *,
    target_fpr: float = 0.0,
    confidence: float = 0.99,
    grid: Sequence[float] | None = None,
) -> tuple[float, dict[float, float]]:
    """Pick the loosest ``alpha`` that keeps the control false-positive rate
    at or below ``target_fpr``.

    Sweeps ``alpha`` over ``grid`` (default 1.00 to 1.20 in 0.01 steps) and
    returns the smallest alpha whose ``tau = LB / alpha`` rejects every control
    beyond the allowed budget. Smaller alpha is looser, so this finds the least
    strict operating point that still meets the FPR target; everything stricter
    (larger alpha) also meets it.

    Returns ``(alpha, {grid_value: observed_fpr})`` so the caller can see how
    tight the safe band is. If no grid value meets the target, the strictest
    value in the grid is returned along with the full sweep.
    """
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must lie in [0, 1)")
    suspects = _as_1d(suspect_distances, name="suspect_distances")
    controls = _as_1d(control_distances, name="control_distances")
    if grid is None:
        grid = tuple(round(1.0 + 0.01 * i, 2) for i in range(21))
    if not grid:
        raise ValueError("grid must not be empty")

    allowed_fp = int(target_fpr * controls.size)
    sweep: dict[float, float] = {}
    for alpha in grid:
        threshold, _ = threshold_from_control(
            controls, alpha=float(alpha), confidence=confidence, convention="divide"
        )
        false_positives = int(np.sum(controls <= threshold))
        sweep[float(alpha)] = false_positives / controls.size
        if false_positives <= allowed_fp:
            return float(alpha), sweep
    return float(grid[-1]), sweep


@dataclass(frozen=True)
class MetricVote:
    """Per-metric outcome of the threshold test."""

    metric: str
    distance: float
    lower_bound: float
    threshold: float
    alpha: float
    vote: str

    @property
    def is_copy(self) -> bool:
        return self.vote == COPY


@dataclass(frozen=True)
class Verdict:
    """Final call assembled from per-metric votes."""

    verdict: str
    n_copy: int
    n_metrics: int
    votes: tuple[MetricVote, ...]

    @property
    def p_copy(self) -> float:
        return self.n_copy / self.n_metrics if self.n_metrics else 0.0


def decide(
    suspect_distances: Mapping[str, float],
    control_distances: Mapping[str, Sequence[float]],
    *,
    alphas: Mapping[str, float] | float = 1.0,
    confidence: float = 0.99,
    convention: str = "divide",
) -> Verdict:
    """Run the threshold-plus-vote decision over several metrics.

    Parameters
    ----------
    suspect_distances:
        ``metric -> distance`` for the suspect; smaller is closer.
    control_distances:
        ``metric ->`` iterable of distances from the control pool to the
        victim. Every metric in ``suspect_distances`` must be present.
    alphas:
        Either a scalar applied to every metric or a ``metric -> alpha``
        mapping. With the default ``divide`` convention larger is stricter.
    """
    if not suspect_distances:
        raise ValueError("suspect_distances must not be empty")

    if isinstance(alphas, Mapping):
        alpha_map = dict(alphas)
    else:
        alpha_map = {name: float(alphas) for name in suspect_distances}

    missing_controls = set(suspect_distances) - set(control_distances)
    if missing_controls:
        raise KeyError(f"missing control distances for: {sorted(missing_controls)}")
    missing_alpha = set(suspect_distances) - set(alpha_map)
    if missing_alpha:
        raise KeyError(f"missing alpha for: {sorted(missing_alpha)}")

    votes: list[MetricVote] = []
    for name, distance in suspect_distances.items():
        value = float(distance)
        if not math.isfinite(value):
            raise ValueError(f"suspect distance for {name!r} is not finite")
        threshold, lb = threshold_from_control(
            control_distances[name],
            alpha=float(alpha_map[name]),
            confidence=confidence,
            convention=convention,
        )
        votes.append(
            MetricVote(
                metric=name,
                distance=value,
                lower_bound=lb,
                threshold=threshold,
                alpha=float(alpha_map[name]),
                vote=COPY if value <= threshold else NONCOPY,
            )
        )

    n_copy = sum(1 for vote in votes if vote.is_copy)
    n_metrics = len(votes)
    majority = n_metrics // 2 + 1
    if n_copy >= majority:
        verdict = DERIVED
    elif (n_metrics - n_copy) >= majority:
        verdict = UNRELATED
    else:
        verdict = INCONCLUSIVE

    return Verdict(
        verdict=verdict,
        n_copy=n_copy,
        n_metrics=n_metrics,
        votes=tuple(votes),
    )

"""Block-level distance aggregation for lineage attribution.

The per-comparison similarity ``S = exp(-d)`` is monotone in ``d``, but it
compresses the positive/negative margin and saturates near the ``exp(-1)``
floor once residuals are variance-normalised and clipped. Aggregating in
``-log`` space recovers that margin (measured 3.9x on the frozen pool), and a
median over blocks is immune to the "dust block" structure where a minority of
blocks collapse to ``S < 1e-6`` for every model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..utils.types import DiffIPResult, FloatArray
from .preprocessing import project_sequences
from .reversion import fit_step_alignment

__all__ = [
    "BlockDistanceScore",
    "aligned_flip_distance",
    "distance_from_result",
    "distance_from_similarities",
]


def _as_1d(values: npt.ArrayLike, *, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


@dataclass(frozen=True)
class BlockDistanceScore:
    """Distances aggregated over per-block similarities.

    All three fields are *distances*: smaller means closer to the victim.
    ``neglog_mean`` is the primary score for thresholding; ``neglog_median``
    is the robust cross-check; ``one_minus_mean`` is kept only so old tables
    stay comparable.
    """

    neglog_mean: float
    neglog_median: float
    one_minus_mean: float
    n_blocks: int

    @property
    def primary(self) -> float:
        """Recommended thresholding distance: ``-log(mean(S))``."""
        return self.neglog_mean

    @property
    def robust(self) -> float:
        """Robust cross-check distance: ``median(-log S)``."""
        return self.neglog_median


def distance_from_similarities(
    similarities: npt.ArrayLike,
) -> BlockDistanceScore:
    """Aggregate per-block similarities into distance scores.

    Parameters
    ----------
    similarities:
        Per-block similarity values in ``(0, 1]``; one entry per
        (prompt, seed, layer-pooled) block.
    """
    sims = _as_1d(similarities, name="similarities")
    if (sims <= 0).any():
        raise ValueError("similarities must be strictly positive")
    if (sims > 1).any():
        raise ValueError("similarities must be <= 1")

    mean_sim = float(sims.mean())
    return BlockDistanceScore(
        neglog_mean=-math.log(mean_sim),
        neglog_median=float(np.median(-np.log(sims))),
        one_minus_mean=1.0 - mean_sim,
        n_blocks=int(sims.size),
    )


def distance_from_result(result: DiffIPResult) -> float:
    """Return the per-comparison distance already carried by ``DiffIPResult``.

    ``DiffIPResult.distance`` is defined as ``-log(similarity)``, so this is a
    plain accessor that makes the intent explicit at call sites.
    """
    return float(result.distance)


def _displacement_signs(step: FloatArray) -> FloatArray:
    """Return signs of displacements relative to sample 0, clamping numerical zero."""
    disp = step[1:] - step[:1]
    scale = max(float(np.max(np.abs(disp))), 1.0)
    tol = 1e-12 * scale
    return np.where(np.abs(disp) <= tol, 0.0, np.sign(disp))


def aligned_flip_distance(
    suspect_seq: npt.ArrayLike,
    victim_seq: npt.ArrayLike,
    n_components: int | None = 8,
) -> float:
    """Mean paired displacement sign-flip rate after PCA + step alignment.

    Projects ``suspect_seq`` and ``victim_seq`` independently via
    :func:`project_sequences`, fits a per-layer orthogonal + diagonal-scale
    alignment via :func:`fit_step_alignment`, transforms each suspect layer
    into the victim PCA frame via ``alignment.transform``, and returns the mean
    paired displacement sign mismatch ``sign(aligned[1:] - aligned[:1]) !=
    sign(victim[1:] - victim[:1])`` in ``[0, 1]``.
    """
    projected = project_sequences(suspect_seq, victim_seq, n_components)
    if projected.suspect.shape[0] != projected.victim.shape[0]:
        raise ValueError(
            "suspect_seq and victim_seq must have the same number of layers"
        )

    layer_mismatches: list[float] = []
    for layer_idx in range(projected.suspect.shape[0]):
        suspect_layer = projected.suspect[layer_idx]
        victim_layer = projected.victim[layer_idx]
        alignment = fit_step_alignment(suspect_layer, victim_layer)
        aligned_layer = alignment.transform(suspect_layer)

        ds_sign = _displacement_signs(aligned_layer)
        dv_sign = _displacement_signs(victim_layer)
        layer_mismatches.append(float(np.mean(ds_sign != dv_sign)))

    return float(np.mean(layer_mismatches))

"""EAPT statistical primitives: label-exchangeability permutation test (verdict)
and row-correspondence permutation test (probe-validity diagnostic).

The verdict test randomizes model labels inside each (prompt, seed) block:
under H0 the suspect is just another unrelated model from the reference pool,
so its conservative margin over the pool is exchangeable with every relabeling.
The row-correspondence test randomizes the pairing of the N anchored
perturbation samples instead; shared ε_j responses make that pairing informative
for *any* two models, so it validates the probe (G4 role) but cannot judge
lineage by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import numpy.typing as npt

from ..core.reversion import fit_step_alignment
from ..utils.types import FloatArray

View = Literal["std", "corr"]
CombineMode = Literal["global", "fisher"]
Verdict = Literal["derived", "inconclusive", "unrelated"]


@dataclass(frozen=True)
class BlockResult:
    """Permutation-test outcome for one (prompt, seed) block."""

    fvu_obs: FloatArray
    fvu_perm_mean: FloatArray
    delta_obs: FloatArray
    quality_obs: float
    quality_perm: FloatArray
    z: float
    p: float


@dataclass(frozen=True)
class CombinedResult:
    """Block-level combination of permutation evidence for one view."""

    p: float
    z: float
    t_obs: float
    t_perm: FloatArray
    mode: CombineMode


@dataclass(frozen=True)
class LabelPermResult:
    """Label-exchangeability permutation test over the suspect + reference pool."""

    margin_obs: FloatArray
    t_obs: float
    t_perm: FloatArray
    z: float
    p: float
    effect_mean: float
    effect_std: float


@dataclass(frozen=True)
class AnchorFisherResult:
    """Per-anchor label-permutation tests combined by calibrated Fisher method."""

    valid: bool
    p: float
    z: float
    anchor_ids: tuple[int, ...]
    anchor_p: FloatArray
    anchor_effect: FloatArray
    max_pool: LabelPermResult | None


def channel_standardize(hidden: npt.ArrayLike) -> FloatArray:
    """Per-channel z-score over the pooled ``[K*N, m]`` sample grid."""
    array = np.asarray(hidden, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError("hidden must have shape (layers, samples, features)")
    layers, samples, features = array.shape
    flat = array.reshape(layers * samples, features)
    mu = flat.mean(axis=0, keepdims=True)
    sd = flat.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return ((flat - mu) / sd).reshape(layers, samples, features)


def pca_project_full(hidden: npt.ArrayLike, d: int = 8) -> FloatArray:
    """Deterministic truncated-SVD projection ``[K, N, m] -> [K, N, d]``."""
    array = np.asarray(hidden, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError("hidden must have shape (layers, samples, features)")
    if d < 1:
        raise ValueError("d must be a positive integer")
    layers, samples, features = array.shape
    if d > min(layers * samples, features):
        raise ValueError("d exceeds the rank of the pooled hidden matrix")
    pooled = array.reshape(layers * samples, features)
    mean = pooled.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(pooled - mean, full_matrices=False)
    basis = vt[:d].T
    return (array - mean[None, :, :]) @ basis


def project_pair(
    suspect: npt.ArrayLike,
    victim: npt.ArrayLike,
    *,
    d: int = 8,
    view: View = "std",
) -> tuple[FloatArray, FloatArray]:
    """Project a suspect/victim feature pair into the shared d-dim probe space."""
    sus = np.asarray(suspect, dtype=np.float64)
    vic = np.asarray(victim, dtype=np.float64)
    if sus.shape != vic.shape:
        raise ValueError("suspect and victim features must share shape (K, N, m)")
    if view not in ("std", "corr"):
        raise ValueError("view must be 'std' or 'corr'")
    if view == "corr":
        sus = channel_standardize(sus)
        vic = channel_standardize(vic)
    return pca_project_full(sus, d=d), pca_project_full(vic, d=d)


def fvu_profile(suspect_proj: npt.ArrayLike, victim_proj: npt.ArrayLike) -> FloatArray:
    """Per-layer FVU of the ALS reversion fit; lower values mean tighter pairing."""
    z_s = np.asarray(suspect_proj, dtype=np.float64)
    z_v = np.asarray(victim_proj, dtype=np.float64)
    if z_s.shape != z_v.shape or z_s.ndim != 3:
        raise ValueError("projected arrays must share shape (layers, samples, d)")
    layers = z_s.shape[0]
    out = np.empty(layers, dtype=np.float64)
    for layer in range(layers):
        vic_l = z_v[layer]
        centered = vic_l - vic_l.mean(axis=0, keepdims=True)
        vvar = float(np.mean(np.sum(centered * centered, axis=1)))
        distance = fit_step_alignment(
            z_s[layer], vic_l, tolerance=1e-8, max_iterations=100
        ).distance
        out[layer] = float(np.clip(distance / max(vvar, 1e-12), 0.0, 1.0))
    return out


def _quality(fvu: FloatArray) -> float:
    """Alignment quality in the score space of the DiffIP pipeline: exp(-mean FVU)."""
    return float(np.exp(-float(np.mean(fvu))))


def perm_test_block(
    suspect_proj: npt.ArrayLike,
    victim_proj: npt.ArrayLike,
    *,
    b_permutations: int = 999,
    rng_seed: int = 0,
    same_perm_across_layers: bool = True,
) -> BlockResult:
    """Row-correspondence permutation test on one projected (prompt, seed) block."""
    z_s = np.asarray(suspect_proj, dtype=np.float64)
    z_v = np.asarray(victim_proj, dtype=np.float64)
    if z_s.shape != z_v.shape or z_s.ndim != 3:
        raise ValueError("projected arrays must share shape (layers, samples, d)")
    if b_permutations < 1:
        raise ValueError("b_permutations must be a positive integer")
    layers, samples, _ = z_s.shape
    rng = np.random.default_rng(rng_seed)

    fvu_obs = fvu_profile(z_s, z_v)
    quality_obs = _quality(fvu_obs)

    quality_perm = np.empty(b_permutations, dtype=np.float64)
    fvu_perm_sum = np.zeros(layers, dtype=np.float64)
    for b in range(b_permutations):
        if same_perm_across_layers:
            perm = rng.permutation(samples)
            shuffled = z_s[:, perm, :]
        else:
            shuffled = np.empty_like(z_s)
            for layer in range(layers):
                shuffled[layer] = z_s[layer][rng.permutation(samples)]
        fvu_perm = fvu_profile(shuffled, z_v)
        fvu_perm_sum += fvu_perm
        quality_perm[b] = _quality(fvu_perm)

    # Conservative mid-p-free permutation p-value: count ties against H1.
    p = float((1 + np.count_nonzero(quality_perm >= quality_obs)) / (1 + b_permutations))
    perm_std = float(np.std(quality_perm))
    z = (
        float((quality_obs - float(np.mean(quality_perm))) / perm_std)
        if perm_std > 1e-15
        else 0.0
    )
    fvu_perm_mean = fvu_perm_sum / b_permutations
    return BlockResult(
        fvu_obs=fvu_obs,
        fvu_perm_mean=fvu_perm_mean,
        delta_obs=fvu_perm_mean - fvu_obs,
        quality_obs=quality_obs,
        quality_perm=quality_perm,
        z=z,
        p=p,
    )


def _tail_p(values: FloatArray, observed: float) -> float:
    return float((1 + np.count_nonzero(values >= observed)) / (1 + values.size))


def combine_blocks(
    blocks: Sequence[BlockResult], *, mode: CombineMode = "global"
) -> CombinedResult:
    """Combine per-block permutation evidence for one view into a single verdict score."""
    if not blocks:
        raise ValueError("blocks must be non-empty")
    if mode not in ("global", "fisher"):
        raise ValueError("mode must be 'global' or 'fisher'")
    b_size = blocks[0].quality_perm.size
    if any(block.quality_perm.size != b_size for block in blocks):
        raise ValueError("all blocks must share the same permutation budget")

    quality_obs = np.array([block.quality_obs for block in blocks], dtype=np.float64)
    quality_perm = np.stack([block.quality_perm for block in blocks], axis=0)

    if mode == "global":
        t_obs = float(np.mean(quality_obs))
        t_perm = quality_perm.mean(axis=0)
        return CombinedResult(
            p=_tail_p(t_perm, t_obs),
            z=_standardize(t_obs, t_perm),
            t_obs=t_obs,
            t_perm=t_perm,
            mode=mode,
        )

    # Fisher combination with leave-one-out rank calibration on the same B replicates.
    x_obs = 0.0
    for block in blocks:
        x_obs += -2.0 * np.log(max(block.p, 1.0 / (1 + b_size)))
    x_perm = np.empty(b_size, dtype=np.float64)
    for b in range(b_size):
        x_b = 0.0
        for row in quality_perm:
            permuted = np.delete(row, b)
            # leave-one-out rank of the b-th replicate inside its own block
            p_b = float(
                (1 + np.count_nonzero(permuted >= row[b])) / (1 + b_size)
            )
            x_b += -2.0 * np.log(max(p_b, 1.0 / (1 + b_size)))
        x_perm[b] = x_b
    return CombinedResult(
        p=_tail_p(x_perm, x_obs),
        z=_standardize(x_obs, x_perm),
        t_obs=float(x_obs),
        t_perm=x_perm,
        mode=mode,
    )


def _standardize(observed: float, null: FloatArray) -> float:
    std = float(np.std(null))
    if std <= 1e-15:
        return 0.0
    return float((observed - float(np.mean(null))) / std)


def conservative_margin(qualities: npt.ArrayLike) -> FloatArray:
    """Per-block margin of the suspect (row 0) over the max of the reference pool."""
    q = np.asarray(qualities, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] < 2:
        raise ValueError("qualities must have shape (1 + n_references, n_blocks)")
    return q[0] - q[1:].max(axis=0)


def label_perm_test(
    qualities: npt.ArrayLike,
    *,
    b_permutations: int = 999,
    rng_seed: int = 0,
) -> LabelPermResult:
    """Fisher randomization test on suspect-vs-pool conservative margins.

    ``qualities[0]`` is the suspect, ``qualities[1:]`` the reference pool, each
    column one (prompt, seed) block.  Under H0 the model labels are exchangeable
    inside every block, so any model may play the suspect role; the observed
    statistic is compared against B relabelings.
    """
    q = np.asarray(qualities, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] < 2 or q.shape[1] < 1:
        raise ValueError("qualities must have shape (1 + n_references, n_blocks)")
    if b_permutations < 1:
        raise ValueError("b_permutations must be a positive integer")
    n_models, n_blocks = q.shape
    rng = np.random.default_rng(rng_seed)

    margin_obs = conservative_margin(q)
    t_obs = float(np.mean(margin_obs))

    # Per block: max and second-max let us score "max over the other labels"
    # for any suspect choice without touching the array again.
    blocks_idx = np.arange(n_blocks)
    top1 = q.max(axis=0)
    top1_arg = q.argmax(axis=0)
    q_wo_top = q.copy()
    q_wo_top[top1_arg, blocks_idx] = -np.inf
    top2 = q_wo_top.max(axis=0)

    suspects = rng.integers(0, n_models, size=(b_permutations, n_blocks))
    q_sus = q[suspects, blocks_idx[None, :]]
    max_others = np.where(suspects == top1_arg[None, :], top2[None, :], top1[None, :])
    t_perm = (q_sus - max_others).mean(axis=1)

    return LabelPermResult(
        margin_obs=margin_obs,
        t_obs=t_obs,
        t_perm=t_perm,
        z=_standardize(t_obs, t_perm),
        p=_tail_p(t_perm, t_obs),
        effect_mean=float(np.mean(margin_obs)),
        effect_std=float(np.std(margin_obs)),
    )


def per_anchor_label_perm_test(
    qualities: npt.ArrayLike,
    *,
    b_permutations: int = 999,
    rng_seed: int = 0,
) -> AnchorFisherResult:
    """Run one label-permutation test per reference anchor, combine via Fisher.

    For anchor ``a`` the exchangeable set is the suspect plus every pool member
    except ``a``, all measured as margins above ``a``.  This mirrors the
    multi-direction (anchor, held-out) protocol: a suspect only has to be
    elevated above each anchor *relative to the other references*, so a single
    close-relative anchor (hard negative) cannot mask or fake evidence.
    Requires at least two reference models (``qualities.shape[0] >= 3``).
    """
    q = np.asarray(qualities, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] < 2 or q.shape[1] < 1:
        raise ValueError("qualities must have shape (1 + n_references, n_blocks)")
    max_pool = label_perm_test(q, b_permutations=b_permutations, rng_seed=rng_seed)
    n_models = q.shape[0]
    if n_models < 3:
        return AnchorFisherResult(
            valid=False,
            p=1.0,
            z=0.0,
            anchor_ids=(),
            anchor_p=np.ones(0, dtype=np.float64),
            anchor_effect=np.zeros(0, dtype=np.float64),
            max_pool=max_pool,
        )

    anchor_ids: list[int] = []
    anchor_p: list[float] = []
    anchor_effect: list[float] = []
    anchor_perm: list[FloatArray] = []
    for anchor in range(1, n_models):
        rows = [0] + [i for i in range(1, n_models) if i != anchor]
        margins = q[rows] - q[anchor][None, :]
        lpr = label_perm_test(
            margins,
            b_permutations=b_permutations,
            rng_seed=rng_seed + 17 * anchor,
        )
        anchor_ids.append(anchor)
        anchor_p.append(lpr.p)
        anchor_effect.append(lpr.effect_mean)
        anchor_perm.append(lpr.t_perm)

    b_size = b_permutations
    x_obs = 0.0
    for p_a in anchor_p:
        x_obs += -2.0 * np.log(max(p_a, 1.0 / (1 + b_size)))
    x_perm = np.empty(b_size, dtype=np.float64)
    for b in range(b_size):
        x_b = 0.0
        for t_perm in anchor_perm:
            others = np.delete(t_perm, b)
            p_b = float((1 + np.count_nonzero(others >= t_perm[b])) / (1 + b_size))
            x_b += -2.0 * np.log(max(p_b, 1.0 / (1 + b_size)))
        x_perm[b] = x_b

    return AnchorFisherResult(
        valid=True,
        p=_tail_p(x_perm, x_obs),
        z=_standardize(x_obs, x_perm),
        anchor_ids=tuple(anchor_ids),
        anchor_p=np.asarray(anchor_p, dtype=np.float64),
        anchor_effect=np.asarray(anchor_effect, dtype=np.float64),
        max_pool=max_pool,
    )


JuryLane = Literal["derived", "unrelated", "abstain"]


@dataclass(frozen=True)
class JuryViewResult:
    """One score view of the jury label-permutation call."""

    t: float
    p: float
    jury: tuple[str, ...]
    close_present: bool
    lane: JuryLane


@dataclass(frozen=True)
class JuryDecision:
    """Final three-way call. ``passed`` of the old margin rule is not this."""

    verdict: Verdict
    views: tuple[JuryViewResult, ...]


def jury_view_call(
    qualities: npt.ArrayLike,
    *,
    close_present: bool,
    alpha: float = 0.01,
    b_permutations: int = 999,
    rng_seed: int = 2026,
    jury: tuple[str, ...] = (),
) -> JuryViewResult:
    """One view: label permutation, then the sign-and-presence lane.

    ``qualities[0]`` is the suspect and ``qualities[1:]`` the jury, one column
    per block. ``rng_seed`` is 2026 for the single view or the std view, and
    2027 when a second view is scored. A missing close relative cannot support
    ``derived``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    result = label_perm_test(
        qualities, b_permutations=b_permutations, rng_seed=rng_seed
    )
    t = float(result.t_obs)
    p = float(result.p)
    if close_present and p <= alpha and t > 0.0:
        lane: JuryLane = "derived"
    elif p > alpha:
        lane = "unrelated"
    else:
        lane = "abstain"
    return JuryViewResult(
        t=t, p=p, jury=tuple(jury), close_present=close_present, lane=lane
    )


def jury_verdict(views: Sequence[JuryViewResult]) -> JuryDecision:
    """Intersect the lanes. One view is enough; two views must agree."""
    if not views:
        raise ValueError("views must be non-empty")
    lanes = [view.lane for view in views]
    close_present = all(view.close_present for view in views)
    if close_present and all(lane == "derived" for lane in lanes):
        verdict: Verdict = "derived"
    elif all(lane == "unrelated" for lane in lanes):
        verdict = "unrelated"
    else:
        verdict = "inconclusive"
    return JuryDecision(verdict=verdict, views=tuple(views))


def iut_verdict(
    p_std: float, p_corr: float, *, alpha: float = 0.01
) -> Verdict:
    """Dual-view intersection-union verdict at significance ``alpha``."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    for name, value in (("p_std", p_std), ("p_corr", p_corr)):
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must lie in [0, 1]")
    std_reject = p_std <= alpha
    corr_reject = p_corr <= alpha
    if std_reject and corr_reject:
        return "derived"
    if not std_reject and not corr_reject:
        return "unrelated"
    return "inconclusive"


def iut_effect_verdict(
    p_std: float,
    p_corr: float,
    effect_std: float,
    effect_corr: float,
    *,
    alpha: float = 0.01,
) -> Verdict:
    """Dual-view IUT verdict with the zero-parameter effect-sign fix (ESF).

    Any non-positive effect returns ``"unrelated"`` even when permutation
    p-values are small; ``alpha``, ``p_std``, and ``p_corr`` are always
    validated first via :func:`iut_verdict`.
    """
    verdict = iut_verdict(p_std, p_corr, alpha=alpha)
    if effect_std <= 0.0 or effect_corr <= 0.0:
        return "unrelated"
    return verdict


def single_view_verdict(
    p_val: float,
    effect: float,
    *,
    alpha: float = 0.01,
) -> Verdict:
    """Single-view verdict requiring ``p_val <= alpha`` and ``effect > 0``."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if not (0.0 <= p_val <= 1.0):
        raise ValueError("p_val must lie in [0, 1]")
    if p_val <= alpha and effect > 0.0:
        return "derived"
    return "unrelated"


def evidence_tensor(
    delta_by_view: dict[str, npt.ArrayLike],
) -> FloatArray:
    """Stack per-view delta profiles ``[P, S, K]`` into ``[P, S, K, V]``."""
    if not delta_by_view:
        raise ValueError("delta_by_view must be non-empty")
    views = sorted(delta_by_view)
    stacked = [np.asarray(delta_by_view[v], dtype=np.float64) for v in views]
    shape = stacked[0].shape
    if len(shape) != 3:
        raise ValueError("each view must have shape (prompts, seeds, layers)")
    if any(arr.shape != shape for arr in stacked):
        raise ValueError("all views must share shape (prompts, seeds, layers)")
    return np.stack(stacked, axis=-1)

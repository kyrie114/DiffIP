"""Self-tests for EAPT primitives (run: python eapt_selftest.py).

Three invariants guard the statistical design:
  1. project-then-permute == permute-raw-then-project  (cached-Z permutation is exact);
  2. observed scores match the frozen v6 scoring math (``pilot_gl_equiv.py`` copies);
  3. the GL trap: suspect-side diagonal scaling is absorbed exactly by the ALS
     reversion, so a feature-space group-action null would be degenerate —
     the row-correspondence randomization is the only non-degenerate null.
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmip.stats.eapt import (  # noqa: E402
    combine_blocks,
    conservative_margin,
    fvu_profile,
    iut_verdict,
    jury_verdict,
    jury_view_call,
    label_perm_test,
    per_anchor_label_perm_test,
    perm_test_block,
    project_pair,
)
from llmip.core.reversion import fit_step_alignment  # noqa: E402


# --- frozen v6 scoring math, verbatim from llm_migration_v6/pilot_gl_equiv.py ---
def v6_pca_project_full(H_layers: np.ndarray, d: int = 8) -> np.ndarray:
    K, N, m = H_layers.shape
    H_pool = H_layers.reshape(K * N, m).astype(np.float64)
    h_bar = H_pool.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(H_pool - h_bar, full_matrices=False)
    V = Vt[:d].T
    return (H_layers.astype(np.float64) - h_bar[None, :, :]) @ V


def v6_channel_standardize(H_layers: np.ndarray) -> np.ndarray:
    K, N, m = H_layers.shape
    flat = H_layers.reshape(K * N, m).astype(np.float64)
    mu = flat.mean(axis=0, keepdims=True)
    sd = flat.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return ((flat - mu) / sd).reshape(K, N, m)


def v6_score_fvu(H_sus: np.ndarray, H_vic: np.ndarray, d: int = 8) -> float:
    Z_s = v6_pca_project_full(H_sus, d=d)
    Z_v = v6_pca_project_full(H_vic, d=d)
    fvus = []
    for l in range(H_sus.shape[0]):
        vic_l = Z_v[l]
        vc = vic_l - vic_l.mean(axis=0, keepdims=True)
        vvar = float(np.mean(np.sum(vc * vc, axis=1)))
        dist = fit_step_alignment(Z_s[l], vic_l, tolerance=1e-8, max_iterations=100).distance
        fvus.append(float(np.clip(dist / max(vvar, 1e-12), 0.0, 1.0)))
    return math.exp(-float(np.mean(fvus)))


# ------------------------------------------------------------------------------
def test_permutation_equivalence(rng: np.random.Generator) -> None:
    """Project-then-permute == permute-raw-then-project (up to SVD column signs)."""
    sus = rng.standard_normal((4, 128, 32))
    vic = rng.standard_normal((4, 128, 32))
    perm = rng.permutation(128)
    z_s, z_v = project_pair(sus, vic, d=8, view="std")
    fvu_direct = fvu_profile(z_s[:, perm, :], z_v)
    z_s_perm, _ = project_pair(sus[:, perm, :], vic, d=8, view="std")
    fvu_raw_first = fvu_profile(z_s_perm, z_v)
    assert np.allclose(fvu_direct, fvu_raw_first, atol=1e-10, rtol=0.0), (
        f"permutation path diverged: {fvu_direct} vs {fvu_raw_first}"
    )

    z_s_c, z_v_c = project_pair(sus, vic, d=8, view="corr")
    fvu_direct_c = fvu_profile(z_s_c[:, perm, :], z_v_c)
    z_s_c_perm, _ = project_pair(sus[:, perm, :], vic, d=8, view="corr")
    fvu_raw_first_c = fvu_profile(z_s_c_perm, z_v_c)
    assert np.allclose(fvu_direct_c, fvu_raw_first_c, atol=1e-10, rtol=0.0)
    print("ok  permutation equivalence (std + corr views)")


def test_v6_score_regression(rng: np.random.Generator) -> None:
    """Observed EAPT scores reproduce the frozen v6 scoring math exactly."""
    for view, prep in (
        ("std", lambda h: h),
        ("corr", v6_channel_standardize),
    ):
        sus = rng.standard_normal((4, 128, 32))
        vic = rng.standard_normal((4, 128, 32))
        expected = v6_score_fvu(prep(sus), prep(vic), d=8)
        z_s, z_v = project_pair(sus, vic, d=8, view=view)
        observed = float(np.exp(-float(np.mean(fvu_profile(z_s, z_v)))))
        assert abs(expected - observed) < 1e-12, (
            f"{view}: eapt {observed} != v6 {expected}"
        )
    print("ok  v6 score regression (std + corr views)")


def test_gl_trap(rng: np.random.Generator) -> None:
    """Feature-space GL actions are (near-)absorbed: unusable as a null distribution."""
    sus = rng.standard_normal((4, 128, 32))
    vic = rng.standard_normal((4, 128, 32))
    z_s, z_v = project_pair(sus, vic, d=8, view="std")
    base = fvu_profile(z_s, z_v)

    scale = np.exp(rng.uniform(-1.0, 1.0, size=8))
    fvu_scaled = fvu_profile(z_s * scale[None, None, :], z_v)
    assert np.allclose(base, fvu_scaled, atol=1e-9), (
        "diagonal scaling should be absorbed exactly by ALS reversion"
    )

    rotation, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    fvu_rotated = fvu_profile(z_s @ rotation, z_v)
    drift = float(np.abs(base - fvu_rotated).max())
    assert drift < 0.01, (
        f"suspect-side rotation should be near-absorbed, drift={drift}"
    )
    print(
        f"ok  GL trap documented (diag exact, rotation drift={drift:.2e}; "
        "row correspondence is the only non-degenerate null)"
    )


def test_perm_test_block(rng: np.random.Generator) -> None:
    """Row-perm diagnostic behaves: p-values in range, derived beats shuffled."""
    sus = rng.standard_normal((4, 128, 32))
    shared = sus + 0.02 * rng.standard_normal((4, 128, 32))
    unrelated = rng.standard_normal((4, 128, 32))
    z_s, z_shared = project_pair(sus, shared, d=8, view="std")
    z_unrelated, _ = project_pair(unrelated, shared, d=8, view="std")

    derived = perm_test_block(z_s, z_shared, b_permutations=199, rng_seed=1)
    control = perm_test_block(z_s, z_unrelated, b_permutations=199, rng_seed=1)
    assert 0.0 < derived.p <= 1.0 and 0.0 < control.p <= 1.0
    assert derived.z > 3.0, f"derived z={derived.z} should clear 3 sigma"

    combined = combine_blocks([derived, control], mode="global")
    assert 0.0 < combined.p <= 1.0
    print(
        f"ok  row-perm diagnostic (derived z={derived.z:.1f}, "
        f"control p={control.p:.4f})"
    )


def test_label_perm_test(rng: np.random.Generator) -> None:
    """Label-exchangeability test separates an elevated suspect from the pool."""
    n_blocks = 96
    refs = rng.normal(0.55, 0.02, size=(2, n_blocks))
    elevated = rng.normal(0.85, 0.02, size=(1, n_blocks))
    null_sus = rng.normal(0.55, 0.02, size=(1, n_blocks))

    alt = label_perm_test(np.vstack([elevated, refs]), b_permutations=999, rng_seed=3)
    null = label_perm_test(np.vstack([null_sus, refs]), b_permutations=999, rng_seed=3)
    assert alt.p < 0.01, f"elevated suspect should reject, p={alt.p}"
    assert alt.z > 5.0 and alt.effect_mean > 0.2
    assert null.p > 0.05, f"exchangeable suspect should not reject, p={null.p}"
    assert abs(null.effect_mean) < 0.05

    margin = conservative_margin(np.vstack([elevated, refs]))
    assert margin.shape == (n_blocks,)
    assert np.allclose(margin, elevated[0] - refs.max(axis=0))
    print(
        f"ok  label-perm (elevated p={alt.p:.4g} z={alt.z:.1f} "
        f"effect={alt.effect_mean:+.3f}; exchangeable p={null.p:.3f})"
    )


def test_per_anchor_label_perm(rng: np.random.Generator) -> None:
    """Per-anchor Fisher: rescues hard positives, refuses under-sized pools."""
    n_blocks = 96
    near = rng.normal(0.81, 0.01, size=(1, n_blocks))   # close-relative anchor
    weak = rng.normal(0.53, 0.01, size=(1, n_blocks))   # far anchor
    hard_pos = rng.normal(0.79, 0.01, size=(1, n_blocks))  # below the near anchor
    elevated = rng.normal(0.89, 0.01, size=(1, n_blocks))

    # hard positive: below ref[0] but far above ref[1] -> per-anchor should find it
    hard = per_anchor_label_perm_test(
        np.vstack([hard_pos, near, weak]), b_permutations=999, rng_seed=5
    )
    assert hard.valid and hard.p < 0.01, f"hard positive should be found, p={hard.p}"
    # the max-pool effect sign is what guards the ownership claim: the hard
    # positive sits below the pool max, so the strict verdict blocks it.
    assert hard.max_pool.effect_mean < 0, (
        f"hard positive must stay below the pool max, effect={hard.max_pool.effect_mean}"
    )

    alt = per_anchor_label_perm_test(
        np.vstack([elevated, near, weak]), b_permutations=999, rng_seed=5
    )
    assert alt.valid and alt.p < 0.01 and alt.max_pool.p < 0.01

    tiny = per_anchor_label_perm_test(
        np.vstack([elevated, near]), b_permutations=99, rng_seed=5
    )
    assert not tiny.valid and tiny.p == 1.0
    print(
        f"ok  per-anchor Fisher (hard p={hard.p:.4g} strict_p={hard.max_pool.p:.3f}; "
        f"elevated p={alt.p:.4g}; tiny pool valid={tiny.valid})"
    )


def test_jury_toy() -> None:
    """Frozen-score terrain: T>0 is required even when p sits on the floor."""
    rng = np.random.default_rng(0)
    n_blocks = 96
    llama1 = 0.81 + 0.01 * rng.normal(size=n_blocks)
    qwen = 0.50 + 0.02 * rng.normal(size=n_blocks)
    llama3 = 0.48 + 0.02 * rng.normal(size=n_blocks)
    mpt = 0.47 + 0.02 * rng.normal(size=n_blocks)
    chat = 0.90 + 0.01 * rng.normal(size=n_blocks)
    chinese = 0.78 + 0.01 * rng.normal(size=n_blocks)
    far = (qwen, llama3, mpt)

    def call(suspect: np.ndarray, jury: tuple[np.ndarray, ...], close: bool):
        view = jury_view_call(
            np.vstack([suspect, *jury]),
            close_present=close,
            rng_seed=2026,
            jury=tuple(f"j{i}" for i in range(len(jury))),
        )
        return jury_verdict((view,)), view

    chat_decision, chat_view = call(chat, (llama1, *far), True)
    assert chat_view.t > 0 and chat_view.p == 0.001, (chat_view.t, chat_view.p)
    assert chat_decision.verdict == "derived"

    chinese_decision, chinese_view = call(chinese, (llama1, *far), True)
    assert chinese_view.t < 0 and chinese_view.p == 0.001, (
        chinese_view.t,
        chinese_view.p,
    )
    assert chinese_decision.verdict == "inconclusive"

    qwen_decision, qwen_view = call(qwen, (llama1, llama3, mpt), True)
    assert qwen_view.p == 1.0, qwen_view.p
    assert qwen_decision.verdict == "unrelated"

    llama_decision, llama_view = call(llama1, far, False)
    assert llama_view.t > 0 and llama_view.p == 0.001, (llama_view.t, llama_view.p)
    assert llama_decision.verdict == "inconclusive"
    print(
        f"ok  jury toy (chat {chat_decision.verdict} T={chat_view.t:+.3f}; "
        f"chinese {chinese_decision.verdict} T={chinese_view.t:+.3f} p={chinese_view.p:.3f}; "
        f"qwen p={qwen_view.p:.1f}; llama1 {llama_decision.verdict})"
    )


def main() -> None:
    rng = np.random.default_rng(2026)
    test_permutation_equivalence(rng)
    test_v6_score_regression(rng)
    test_gl_trap(rng)
    test_perm_test_block(rng)
    test_label_perm_test(rng)
    test_jury_toy()
    test_per_anchor_label_perm(rng)
    assert iut_verdict(0.001, 0.001, alpha=0.01) == "derived"
    assert iut_verdict(0.5, 0.5, alpha=0.01) == "unrelated"
    assert iut_verdict(0.001, 0.5, alpha=0.01) == "inconclusive"
    print("all EAPT self-tests passed")


if __name__ == "__main__":
    main()

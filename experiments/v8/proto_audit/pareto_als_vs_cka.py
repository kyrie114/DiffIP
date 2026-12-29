#!/usr/bin/env python3
"""Equal-budget Pareto audit: Perturb+CKA (fullD/pca8, cen/std) vs LLMIP (Raw S, S_norm).

Optimized model-once architecture:
  Each unique model's even4 file is loaded EXACTLY ONCE to compute:
    - PCA-8 projection z [P, S, L, N, 8] (float64) using exact PCA(svd_solver="full")
    - Unit-norm centered Gram g_cen [P, S, L, N*N] (float32)
    - Unit-norm channel-std centered Gram g_std [P, S, L, N*N] (float32)
  This avoids redundant 800MB-6.4GB disk loads and makes fullD CKA mathematically
  identical (self-tested to <1e-12 in float64, <1e-6 in float32) and >50x faster.

Read-only with respect to all formal repo assets and frozen JSONs.
Writes ONLY experiments/v8/proto_audit/pareto_als_vs_cka.json.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import itertools
import json
import math
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
V4 = REPO / "experiments" / "v4"
V5 = REPO / "experiments" / "v5"
V7 = REPO / "experiments" / "v7"
V8 = REPO / "experiments" / "v8"
SOTA = V5 / "sota_scores"
OUT_JSON = Path(__file__).resolve().parent / "pareto_als_vs_cka.json"

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(V4))
sys.path.insert(0, str(V5))
sys.path.insert(0, str(V7))

from llmip.core.reversion import fit_step_alignment  # noqa: E402
from llmip.stats.eapt import (  # noqa: E402
    channel_standardize,
    fvu_profile,
    iut_verdict,
    per_anchor_label_perm_test,
)
from suite_sota import (  # noqa: E402
    BASES,
    ROLES,
    SUITE_MODELS,
    compute_roc_auc,
    compute_tpr_at_fpr,
    linear_cka,
)
from transforms import make_anisotropic_scale, make_permutation  # noqa: E402

N = 128
DIMS = 8
B_EAPT = 999
ALPHA_EAPT = 0.01
SEED_EAPT = 2026

METHODS = (
    "fullD-cka-std",
    "fullD-cka-cen",
    "pca8-cka-std",
    "pca8-cka-cen",
    "LLMIP Raw S",
    "LLMIP S_norm",
)

STRONG = ["neg_pruned_sparsegpt", "neg_pruned_wanda", "neg_pruned_gblm"]
SFT_ALL = ["fine_tune", "weight_perm", "rep_perm", "scale", "prune_dpoff"]
NEG5 = ["neg_qwen2_5_7b", "neg_llama3_8b", "neg_llama1_7b", "neg_baichuan_7b", "neg_mpt_7b"]
EXTRA10 = [
    "neg_openllama_7b",
    "neg_openllama_7b_v2",
    "neg_olmo2_7b",
    "neg_bloom_7b1",
    "neg_pythia_6_9b",
    "neg_opt_6_7b",
    "neg_redpajama_7b",
    "neg_chatglm2_6b",
    "neg_openchat_3_5",
    "neg_starling_7b",
]
FULL15 = NEG5 + EXTRA10

FEATS_V5 = Path("/data/lushunxin_data/outputs/diffip/feats_v5")
FEATS_V4 = Path("/data/lushunxin_data/outputs/diffip/feats_v4")
FEATS_V4_EVEN4 = Path("/data/lushunxin_data/outputs/diffip/feats_v4_even4/feats_even4")
FEATS_V8 = Path("/data/lushunxin_data/outputs/diffip/feats_v8_panel")
PROJ_CACHE_V8 = V8 / "results" / "proj_cache"

# Map suite legacy names -> fast even4 .npy files (avoiding 6.4 GB feats_v4_all/*.npz!)
LEGACY_EVEN4_OVERRIDES = {
    "main_neg_llama1_7b.npz": FEATS_V4_EVEN4 / "main_neg_llama1_7b.npy",
    "main_neg_baichuan_7b.npz": FEATS_V4_EVEN4 / "main_neg_baichuan_7b.npy",
    "main_neg_mpt_7b.npz": FEATS_V4_EVEN4 / "main_neg_mpt_7b.npy",
}

MAX_WORKERS_LOAD = 8
MAX_WORKERS_FAST = 24


# ==============================================================================
# Exact CKA & PCA primitives
# ==============================================================================
def _std(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    return X / sd


def _lin_cka_std(X: np.ndarray, Y: np.ndarray) -> float:
    x = _std(X)
    y = _std(Y)
    n = x.shape[0]
    Hm = np.eye(n) - 1.0 / n
    a = Hm @ (x @ x.T) @ Hm
    b = Hm @ (y @ y.T) @ Hm
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def _centered_unit_gram(X: np.ndarray, standardize: bool) -> np.ndarray:
    x = _std(X) if standardize else (np.asarray(X, dtype=np.float64) - np.mean(X, axis=0, keepdims=True))
    K = x @ x.T
    Kc = K - K.mean(axis=1, keepdims=True) - K.mean(axis=0, keepdims=True) + K.mean()
    norm = math.sqrt(float(np.sum(Kc * Kc)))
    if norm > 1e-12:
        Kc = Kc / norm
    else:
        Kc = np.zeros_like(Kc)
    return Kc.reshape(-1)


def _pca8_block(arr_ps: np.ndarray) -> np.ndarray:
    """Exact PCA-8 projection for one (prompt, seed) block [L, N, D] -> [L, N, 8].

    Equivalent to sklearn PCA(n_components=8, svd_solver="full") up to PC sign flips
    (CKA and ALS Procrustes reversion are both strictly orthogonal-invariant).
    """
    L, n, D = arr_ps.shape
    flat = np.asarray(arr_ps, dtype=np.float64).reshape(L * n, D)
    mu = flat.mean(axis=0, keepdims=True)
    fc = flat - mu
    _, _, vt = np.linalg.svd(fc, full_matrices=False)
    proj = fc @ vt[:DIMS].T
    return proj.reshape(L, n, DIMS)


def _self_test_primitives() -> dict:
    from llmip.core.preprocessing import project_sequences

    rng = np.random.default_rng(7)
    X = rng.standard_normal((128, 256)).astype(np.float32)
    Y = rng.standard_normal((128, 192)).astype(np.float32)
    c1 = linear_cka(X, Y)
    c2 = float(np.dot(_centered_unit_gram(X, False), _centered_unit_gram(Y, False)))
    s1 = _lin_cka_std(X, Y)
    s2 = float(np.dot(_centered_unit_gram(X, True), _centered_unit_gram(Y, True)))
    cka_diff = max(abs(c1 - c2), abs(s1 - s2))
    assert cka_diff < 1e-12, f"CKA Gram parity failed: {cka_diff}"

    # Verify SVD PCA-8 matches project_sequences for ALS S_norm and PCA-8 CKA
    A = rng.standard_normal((4, 128, 256)).astype(np.float32)
    B = rng.standard_normal((4, 128, 192)).astype(np.float32)
    pr = project_sequences(A, B, DIMS)
    za, zb = _pca8_block(A), _pca8_block(B)
    d_pca_als = max(
        abs(fit_step_alignment(pr.suspect[l], pr.victim[l]).distance - fit_step_alignment(za[l], zb[l]).distance)
        for l in range(4)
    )
    d_pca_cka = max(abs(linear_cka(pr.suspect[l], pr.victim[l]) - linear_cka(za[l], zb[l])) for l in range(4))
    assert d_pca_als < 1e-6 and d_pca_cka < 1e-12, f"PCA parity failed: als={d_pca_als}, cka={d_pca_cka}"
    return {"cka_gram_diff": cka_diff, "pca_als_diff": d_pca_als, "pca_cka_diff": d_pca_cka}


# ==============================================================================
# Fast feature path resolution & model-once extraction
# ==============================================================================
def _even_layers(total: int, k: int = 4) -> list[int]:
    return [round(i * (total - 1) / (k - 1)) for i in range(k)]


def _resolve_suite_path(key: str) -> Path:
    own = FEATS_V5 / f"sota_{key}.npz"
    if own.exists():
        return own
    legacy = SUITE_MODELS[key].get("legacy_feat")
    if legacy:
        if legacy in LEGACY_EVEN4_OVERRIDES and LEGACY_EVEN4_OVERRIDES[legacy].exists():
            return LEGACY_EVEN4_OVERRIDES[legacy]
        for d in (FEATS_V5, FEATS_V4, V5 / "feats", V4 / "feats"):
            p = d / legacy
            if p.exists():
                return p
    raise FileNotFoundError(f"Missing even4 feature for suite key {key}")


def _resolve_baseA_path(name: str) -> Path:
    if name == "neg_openllama_7b":
        return FEATS_V5 / "sota_unrel_openllama_7b.npz"
    if name in EXTRA10:
        return FEATS_V5 / f"pool_{name}.npz"
    if name in ("rep_perm", "scale"):
        return _resolve_baseA_path("fine_tune")
    for p in (FEATS_V4 / f"main_{name}.npz", V4 / "feats" / f"main_{name}.npz"):
        if p.exists():
            return p
    for p in (FEATS_V4_EVEN4 / f"main_{name}.npy", V4 / "feats_even4" / f"main_{name}.npy"):
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing even4 feature for Base-A key {name}")


def _load_even4_file(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path)
        return np.asarray(arr[:, :, :, :N, :], dtype=np.float32)
    with np.load(path) as z:
        pert = z["pert"]
        if pert.shape[2] == 4:
            return np.asarray(pert[:, :, :, :N, :], dtype=np.float32)
        total = int(z["total"]) if "total" in z else pert.shape[2]
        return np.asarray(pert[:, :, _even_layers(total, 4), :N, :], dtype=np.float32)


def _extract_model_pack(args: tuple[str, Path, bool, str | None]) -> tuple[str, np.ndarray | None, np.ndarray, np.ndarray, float]:
    """Load ONE model file once and extract (z_pca8, g_cen, g_std, elapsed).

    If dual_cen=True, g_cen has shape [2, P, S, L, N*N] (std view, corr view).
    transform in {None, "rep_perm", "scale"} for Base-A synthetic derivatives.
    """
    key, path, dual_cen, transform = args
    t0 = time.time()
    arr = _load_even4_file(path)
    if transform == "rep_perm":
        perm = make_permutation(arr.shape[-1], seed=1).argmax(0).numpy()
        arr = arr[..., perm]
    elif transform == "scale":
        scale = np.diag(make_anisotropic_scale(arr.shape[-1], seed=0).numpy()).astype(np.float32)
        arr = arr * scale

    P, S, L, n, _ = arr.shape
    z = None if dual_cen else np.empty((P, S, L, n, DIMS), dtype=np.float64)
    g_cen = np.empty((P, S, L, n * n), dtype=np.float32)
    g_cen_corr = np.empty((P, S, L, n * n), dtype=np.float32) if dual_cen else None
    g_std = np.empty((P, S, L, n * n), dtype=np.float32)

    for p in range(P):
        for s in range(S):
            blk = arr[p, s]  # [L, N, D]
            if not dual_cen:
                z[p, s] = _pca8_block(blk)
            else:
                cs = channel_standardize(blk)
                for l in range(L):
                    g_cen_corr[p, s, l] = _centered_unit_gram(cs[l], standardize=False).astype(np.float32)
            for l in range(L):
                g_cen[p, s, l] = _centered_unit_gram(blk[l], standardize=False).astype(np.float32)
                g_std[p, s, l] = _centered_unit_gram(blk[l], standardize=True).astype(np.float32)

    if dual_cen:
        return key, None, np.stack([g_cen, g_cen_corr], axis=0), g_std, time.time() - t0
    return key, z, g_cen, g_std, time.time() - t0


# Global copy-on-write maps for fast fork workers
_G_Z: dict[str, np.ndarray] = {}
_G_GC: dict[str, np.ndarray] = {}
_G_GS: dict[str, np.ndarray] = {}


def _score_pair_from_globals(pair: tuple[str, str]) -> tuple[str, str, dict[str, np.ndarray]]:
    vic, sus = pair
    zv, zs = _G_Z[vic], _G_Z[sus]
    P, S, L = zs.shape[:3]
    out = {
        "fullD-cka-cen": np.sum(_G_GC[sus] * _G_GC[vic], axis=-1).mean(axis=-1).astype(np.float64),
        "fullD-cka-std": np.sum(_G_GS[sus] * _G_GS[vic], axis=-1).mean(axis=-1).astype(np.float64),
        "pca8-cka-cen": np.zeros((P, S), dtype=np.float64),
        "pca8-cka-std": np.zeros((P, S), dtype=np.float64),
        "LLMIP Raw S": np.zeros((P, S), dtype=np.float64),
        "LLMIP S_norm": np.zeros((P, S), dtype=np.float64),
    }
    for p in range(P):
        for k in range(S):
            pc, ps, dr, dn = [], [], [], []
            for l in range(L):
                sx, vy = zs[p, k, l], zv[p, k, l]
                pc.append(linear_cka(sx, vy))
                ps.append(_lin_cka_std(sx, vy))
                vc = vy - vy.mean(axis=0, keepdims=True)
                vvar = float(np.mean(np.sum(vc * vc, axis=1)))
                dist = fit_step_alignment(sx, vy, tolerance=1e-8, max_iterations=100).distance
                dr.append(dist)
                dn.append(float(np.clip(dist / max(vvar, 1e-12), 0.0, 1.0)))
            out["pca8-cka-cen"][p, k] = float(np.mean(pc))
            out["pca8-cka-std"][p, k] = float(np.mean(ps))
            out["LLMIP Raw S"][p, k] = math.exp(-float(np.mean(dr)))
            out["LLMIP S_norm"][p, k] = math.exp(-float(np.mean(dn)))
    return vic, sus, out


# ==============================================================================
# Part (a): v5 4-Base x 4-Derivation ROC-AUC
# ==============================================================================
def run_part_a() -> dict:
    t0 = time.time()
    print("\n=== Part (a): v5 4-Base x 4-Derivation ROC-AUC ===", flush=True)
    unrel_keys = [k for k, v in SUITE_MODELS.items() if v["base"] == "unrel"]

    unique_keys = sorted(SUITE_MODELS.keys())
    print(f"  Extracting model packs ONCE for {len(unique_keys)} unique suite models...", flush=True)
    tasks = [(k, _resolve_suite_path(k), False, None) for k in unique_keys]
    global _G_Z, _G_GC, _G_GS
    _G_Z, _G_GC, _G_GS = {}, {}, {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_LOAD) as ex:
        for i, (k, z, gc, gs, dt) in enumerate(ex.map(_extract_model_pack, tasks), 1):
            _G_Z[k] = z
            _G_GC[k] = gc
            _G_GS[k] = gs
            if i % 8 == 0 or i == len(tasks):
                print(f"    [{i}/{len(tasks)}] {k} ({dt:.1f}s, total {time.time()-t0:.1f}s)", flush=True)

    pairs = []
    base_neg_keys, base_role_keys = {}, {}
    for b in BASES:
        vk = f"{b}_victim"
        negs = unrel_keys + [f"{ob}_victim" for ob in BASES if ob != b]
        base_neg_keys[b] = negs
        for nk in negs:
            pairs.append((vk, nk))
        for role in ROLES:
            rks = [k for k, v in SUITE_MODELS.items() if v["base"] == b and v["role"] == role]
            base_role_keys[(b, role)] = rks
            for rk in rks:
                pairs.append((vk, rk))
    pairs = sorted(set(pairs))
    print(f"  Scoring {len(pairs)} unique suite pairs across 6 methods...", flush=True)
    grids: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    t_s = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_FAST) as ex:
        for vk, sk, res in ex.map(_score_pair_from_globals, pairs):
            grids[(vk, sk)] = res
    print(f"  Pairwise scoring done in {time.time()-t_s:.1f}s", flush=True)
    _G_Z, _G_GC, _G_GS = {}, {}, {}

    per_base_role, by_role_agg = {}, {}
    overall_mean_auc, overall_probe_auc, overall_raw_auc = {}, {}, {}
    for b in BASES:
        vk = f"{b}_victim"
        negs = base_neg_keys[b]
        per_base_role[b] = {}
        for role in ROLES:
            rks = base_role_keys[(b, role)]
            per_base_role[b][role] = {}
            for m in METHODS:
                neg_by_k = {nk: grids[(vk, nk)][m] for nk in negs}
                pos_by_k = {rk: grids[(vk, rk)][m] for rk in rks}
                neg_vec = np.concatenate([a.flatten() for a in neg_by_k.values()])
                pos_vec = np.concatenate([a.flatten() for a in pos_by_k.values()])
                neg_probe = np.concatenate([a.mean(axis=0) for a in neg_by_k.values()])
                pos_probe = np.concatenate([a.mean(axis=0) for a in pos_by_k.values()])
                delta_aucs, delta_tprs = [], []
                for anc_k, tst_k in itertools.permutations(negs, 2):
                    anc, tst = neg_by_k[anc_k], neg_by_k[tst_k]
                    pd = np.concatenate([(a - anc).flatten() for a in pos_by_k.values()])
                    nd = (tst - anc).flatten()
                    delta_aucs.append(compute_roc_auc(pd, nd))
                    delta_tprs.append(compute_tpr_at_fpr(pd, nd, 0.05))
                per_base_role[b][role][m] = {
                    "auc": float(np.mean(delta_aucs)),
                    "tpr_at_5fpr": float(np.mean(delta_tprs)),
                    "probe_auc": compute_roc_auc(pos_probe, neg_probe),
                    "raw_prompt_auc": compute_roc_auc(pos_vec, neg_vec),
                    "sim_mean": float(np.mean(pos_vec)),
                    "sim_std": float(np.std(pos_vec)),
                    "neg_mean": float(np.mean(neg_vec)),
                }

    for m in METHODS:
        role_aucs, role_probes, role_raws = [], [], []
        for role in ROLES:
            vals = [per_base_role[b][role][m]["auc"] for b in BASES]
            pvals = [per_base_role[b][role][m]["probe_auc"] for b in BASES]
            rvals = [per_base_role[b][role][m]["raw_prompt_auc"] for b in BASES]
            by_role_agg.setdefault(role, {})[m] = {
                "auc_mean": float(np.mean(vals)),
                "auc_std": float(np.std(vals)),
                "probe_auc_mean": float(np.mean(pvals)),
                "raw_prompt_auc_mean": float(np.mean(rvals)),
            }
            role_aucs.extend(vals)
            role_probes.extend(pvals)
            role_raws.extend(rvals)
        overall_mean_auc[m] = float(np.mean(role_aucs))
        overall_probe_auc[m] = float(np.mean(role_probes))
        overall_raw_auc[m] = float(np.mean(role_raws))

    sm = json.loads((SOTA / "summary_metrics.json").read_text(encoding="utf-8"))
    max_diff = 0.0
    diffs = {}
    for b in BASES:
        for role in ROLES:
            ref = sm["per_base_role"][b][role]["Ours"]["auc"]
            got = per_base_role[b][role]["LLMIP S_norm"]["auc"]
            d = abs(got - ref)
            diffs[f"{b}/{role}"] = {"ref": ref, "got": got, "abs_diff": d}
            max_diff = max(max_diff, d)

    print(f"Part (a) done in {time.time()-t0:.1f}s | S_norm vs summary_metrics max_abs_diff={max_diff:.6f}", flush=True)
    for m in METHODS:
        print(f"  {m:15s}: 4base_mean_auc={overall_mean_auc[m]:.6f}  probe={overall_probe_auc[m]:.6f}  raw={overall_raw_auc[m]:.6f}", flush=True)

    return {
        "n_unique_models": len(unique_keys),
        "n_unique_pairs": len(pairs),
        "elapsed_sec": round(time.time() - t0, 2),
        "overall_mean_auc": overall_mean_auc,
        "overall_probe_auc": overall_probe_auc,
        "overall_raw_prompt_auc": overall_raw_auc,
        "by_role_aggregated": by_role_agg,
        "per_base_role": per_base_role,
        "verify_snorm_vs_summary_metrics": {
            "max_abs_diff": max_diff,
            "tolerance": 0.005,
            "ok": max_diff <= 0.005,
            "cells": diffs,
        },
    }


# ==============================================================================
# Part (b): 15-Family Floor Spread & 20-dir / 210-dir Open-Set max1 Delta Rule
# ==============================================================================
def _eval_max1(grids: dict[str, np.ndarray], pool: list[str]) -> dict:
    tp = fn = fp = tn = 0
    failed = []
    aucs = []
    for anchor, test in itertools.permutations(pool, 2):
        cal_neg = grids[test][:, 0] - grids[anchor][:, 0]
        tau = float(cal_neg.max())
        ok = True
        pos_eval, neg_eval = [], []
        for seed in (1, 2):
            strong_m = np.concatenate([grids[m][:, seed] - grids[anchor][:, seed] for m in STRONG])
            sft_m = np.concatenate([grids[m][:, seed] - grids[anchor][:, seed] for m in SFT_ALL])
            neg_m = grids[test][:, seed] - grids[anchor][:, seed]
            pos_m = np.concatenate([strong_m, sft_m])
            st_tpr = float((strong_m >= tau).mean())
            sf_tpr = float((sft_m >= tau).mean())
            fpr = float((neg_m >= tau).mean())
            if not (st_tpr >= 0.90 and sf_tpr >= 0.90 and fpr <= 0.10):
                ok = False
            tp += int((pos_m >= tau).sum())
            fn += int((pos_m < tau).sum())
            fp += int((neg_m >= tau).sum())
            tn += int((neg_m < tau).sum())
            pos_eval.append(pos_m)
            neg_eval.append(neg_m)
        aucs.append(compute_roc_auc(np.concatenate(pos_eval), np.concatenate(neg_eval)))
        if not ok:
            failed.append(f"{anchor}->{test}")
    n = tp + fn + fp + tn
    n_dir = len(pool) * (len(pool) - 1)
    n_pass = n_dir - len(failed)
    return {
        "n_pass": n_pass,
        "n_directions": n_dir,
        "pass_rate": n_pass / n_dir,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "n": n,
        "accuracy": (tp + tn) / n,
        "recall": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "auc_mean": float(np.mean(aucs)),
        "auc_min": float(min(aucs)),
        "auc_max": float(max(aucs)),
        "failed_count": len(failed),
        "failed": failed if n_dir <= 20 else failed[:20],
    }


def run_part_b() -> dict:
    t0 = time.time()
    print("\n=== Part (b): 15-Family Floor Spread & 20-dir / 210-dir Open-Set ===", flush=True)
    models = ["victim", *STRONG, *SFT_ALL, *FULL15]
    tasks = [
        (m, _resolve_baseA_path(m), False, m if m in ("rep_perm", "scale") else None)
        for m in models
    ]
    global _G_Z, _G_GC, _G_GS
    _G_Z, _G_GC, _G_GS = {}, {}, {}
    print(f"  Extracting model packs ONCE for {len(tasks)} Base-A/FULL15 models...", flush=True)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_LOAD) as ex:
        for i, (k, z, gc, gs, dt) in enumerate(ex.map(_extract_model_pack, tasks), 1):
            _G_Z[k] = z
            _G_GC[k] = gc
            _G_GS[k] = gs
            if i % 8 == 0 or i == len(tasks):
                print(f"    [{i}/{len(tasks)}] {k} ({dt:.1f}s, total {time.time()-t0:.1f}s)", flush=True)

    # 1) Score victim vs all 23 suspects/negatives
    vic_pairs = [("victim", m) for m in [*STRONG, *SFT_ALL, *FULL15]]
    grids_by_method: dict[str, dict[str, np.ndarray]] = {m: {} for m in METHODS}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_FAST) as ex:
        for _, sk, res in ex.map(_score_pair_from_globals, vic_pairs):
            for m in METHODS:
                grids_by_method[m][sk] = res[m]

    # 2) Score all 15x14 = 210 ordered cross-family pairs (fullD CKA + PCA-8 CKA/ALS)
    t_pw = time.time()
    pw_pairs = list(itertools.permutations(FULL15, 2))
    print(f"  Scoring all {len(pw_pairs)} ordered cross-family pairs...", flush=True)
    pw_vals: dict[str, list[float]] = {m: [] for m in METHODS}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_FAST) as ex:
        for _, _, res in ex.map(_score_pair_from_globals, pw_pairs):
            for m in METHODS:
                pw_vals[m].append(float(res[m].mean()))
    pw_elapsed = time.time() - t_pw
    _G_Z, _G_GC, _G_GS = {}, {}, {}

    floor_vs_llama2, open_set_20, open_set_210 = {}, {}, {}
    for m in METHODS:
        g = grids_by_method[m]
        neg15_means = {k: float(g[k].mean()) for k in FULL15}
        neg5_means = {k: float(g[k].mean()) for k in NEG5}
        vals15, vals5 = list(neg15_means.values()), list(neg5_means.values())
        floor_vs_llama2[m] = {
            "neg15_min": float(min(vals15)),
            "neg15_max": float(max(vals15)),
            "neg15_width": float(max(vals15) - min(vals15)),
            "neg15_std": float(np.std(vals15)),
            "neg5_min": float(min(vals5)),
            "neg5_max": float(max(vals5)),
            "neg5_width": float(max(vals5) - min(vals5)),
            "neg5_std": float(np.std(vals5)),
            "per_model_mean": neg15_means,
        }
        open_set_20[m] = _eval_max1(g, NEG5)
        open_set_210[m] = _eval_max1(g, FULL15)

    def _stats(vals: list[float]) -> dict:
        return {
            "n_pairs": len(vals),
            "min": float(min(vals)),
            "max": float(max(vals)),
            "width": float(max(vals) - min(vals)),
            "std": float(np.std(vals)),
            "mean": float(np.mean(vals)),
        }

    pairwise_210_floor = {m: _stats(pw_vals[m]) for m in METHODS}
    pairwise_210_floor["elapsed_sec"] = round(pw_elapsed, 2)

    mrn = json.loads((SOTA / "matched_rule_norm.json").read_text(encoding="utf-8"))["ours_norm"]
    mr = json.loads((SOTA / "matched_rule.json").read_text(encoding="utf-8"))["ours"]
    verify_mrn = {
        "ref_n_pass": mrn["n_pass"],
        "got_n_pass": open_set_20["LLMIP S_norm"]["n_pass"],
        "ref_accuracy": mrn["accuracy"],
        "got_accuracy": open_set_20["LLMIP S_norm"]["accuracy"],
        "ref_fpr": mrn["fpr"],
        "got_fpr": open_set_20["LLMIP S_norm"]["fpr"],
        "abs_acc_diff": abs(open_set_20["LLMIP S_norm"]["accuracy"] - mrn["accuracy"]),
        "abs_fpr_diff": abs(open_set_20["LLMIP S_norm"]["fpr"] - mrn["fpr"]),
    }
    verify_mr = {
        "ref_n_pass": mr["n_pass"],
        "got_n_pass": open_set_20["LLMIP Raw S"]["n_pass"],
        "ref_accuracy": mr["accuracy"],
        "got_accuracy": open_set_20["LLMIP Raw S"]["accuracy"],
        "ref_fpr": mr["fpr"],
        "got_fpr": open_set_20["LLMIP Raw S"]["fpr"],
        "abs_acc_diff": abs(open_set_20["LLMIP Raw S"]["accuracy"] - mr["accuracy"]),
        "abs_fpr_diff": abs(open_set_20["LLMIP Raw S"]["fpr"] - mr["fpr"]),
    }

    print(f"Part (b) done in {time.time()-t0:.1f}s | S_norm 20dir acc_diff={verify_mrn['abs_acc_diff']:.6f} fpr_diff={verify_mrn['abs_fpr_diff']:.6f}", flush=True)
    for m in METHODS:
        f = floor_vs_llama2[m]
        pw = pairwise_210_floor[m]
        o20, o210 = open_set_20[m], open_set_210[m]
        print(
            f"  {m:15s}: 20dir={o20['n_pass']:2d}/20 fpr={o20['fpr']:.4f} | "
            f"210dir={o210['n_pass']:3d}/210 fpr={o210['fpr']:.4f} | "
            f"vsL2=[{f['neg15_min']:.4f},{f['neg15_max']:.4f}] w={f['neg15_width']:.4f} | "
            f"pw210=[{pw['min']:.4f},{pw['max']:.4f}] w={pw['width']:.4f}",
            flush=True,
        )

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "neg5_pool": NEG5,
        "full15_pool": FULL15,
        "floor_vs_llama2": floor_vs_llama2,
        "pairwise_210_floor": pairwise_210_floor,
        "open_set_20dir": open_set_20,
        "open_set_210dir": open_set_210,
        "verify_vs_matched_rule_norm": verify_mrn,
        "verify_vs_matched_rule_raw": verify_mr,
    }


# ==============================================================================
# Part (c): v8 38-Model Third-Party Panel + 64 Unrelated (Exact EAPT Protocol)
# ==============================================================================
def _verdict_of(views: dict) -> str:
    p_std, p_corr = views["std"]["p"], views["corr"]["p"]
    iut = iut_verdict(p_std, p_corr, alpha=ALPHA_EAPT)
    effects = [views[v]["effect_mean"] for v in ("std", "corr")]
    if iut == "derived" and all(e > 0 for e in effects):
        return "derived"
    if iut == "unrelated":
        return "unrelated"
    return "inconclusive"


def _summarize_v8(rows: list[dict]) -> dict:
    der = [r for r in rows if r["expect"] == "derived"]
    unr = [r for r in rows if r["expect"] == "unrelated" and r["verdict"] != "接口失败"]
    sw31 = [r for r in der if (not r["name"].startswith("Sheared-")) and ("TinyLlama" not in r["name"])]
    non_sheared32 = [r for r in der if not r["name"].startswith("Sheared-")]
    sheared6 = [r for r in der if r["name"].startswith("Sheared-")]

    by_base = {}
    for b_name in ("Llama-2-7B", "Meta-Llama-3-8B", "Qwen3-8B-Base", "MPT-7B"):
        b_der = [r for r in der if r["base"] == b_name]
        b_sw = [r for r in sw31 if r["base"] == b_name]
        b_unr = [r for r in unr if r["base"] == b_name]
        by_base[b_name] = {
            "full_derived": f"{sum(r['verdict']=='derived' for r in b_der)}/{len(b_der)}",
            "samewidth_derived": f"{sum(r['verdict']=='derived' for r in b_sw)}/{len(b_sw)}",
            "unrelated_fp": f"{sum(r['verdict']=='derived' for r in b_unr)}/{len(b_unr)}",
            "derived_inconclusive": sum(r["verdict"] == "inconclusive" for r in b_der),
            "unrelated_inconclusive": sum(r["verdict"] == "inconclusive" for r in b_unr),
        }

    return {
        "n_derived": len(der),
        "n_samewidth31": len(sw31),
        "n_unrelated_scored": len(unr),
        "full38_derived": sum(r["verdict"] == "derived" for r in der),
        "full38_recall": sum(r["verdict"] == "derived" for r in der) / len(der),
        "samewidth31_derived": sum(r["verdict"] == "derived" for r in sw31),
        "samewidth31_recall": sum(r["verdict"] == "derived" for r in sw31) / len(sw31),
        "non_sheared32_derived": sum(r["verdict"] == "derived" for r in non_sheared32),
        "sheared6_derived": sum(r["verdict"] == "derived" for r in sheared6),
        "unrelated_fp": sum(r["verdict"] == "derived" for r in unr),
        "unrelated_fpr": sum(r["verdict"] == "derived" for r in unr) / len(unr),
        "inconclusive_total": sum(r["verdict"] == "inconclusive" for r in der + unr),
        "inconclusive_derived": sum(r["verdict"] == "inconclusive" for r in der),
        "inconclusive_unrelated": sum(r["verdict"] == "inconclusive" for r in unr),
        "derived_verdicts": dict(Counter(r["verdict"] for r in der)),
        "unrelated_verdicts": dict(Counter(r["verdict"] for r in unr)),
        "by_base": by_base,
        "single_view_std_only": {
            "full38_derived": sum(r.get("verdict_std_only") == "derived" for r in der),
            "samewidth31_derived": sum(r.get("verdict_std_only") == "derived" for r in sw31),
            "unrelated_fp": sum(r.get("verdict_std_only") == "derived" for r in unr),
        },
        "misses_samewidth31": [
            {
                "base": r["base"],
                "name": r["name"],
                "kind": r.get("kind"),
                "verdict": r["verdict"],
                "p_std": r.get("p_std"),
                "p_corr": r.get("p_corr"),
                "effect_std": r.get("effect_std"),
                "effect_corr": r.get("effect_corr"),
                "score": r.get("score"),
            }
            for r in sw31
            if r["verdict"] != "derived"
        ],
        "fps_unrelated": [
            {
                "base": r["base"],
                "name": r["name"],
                "p_std": r.get("p_std"),
                "p_corr": r.get("p_corr"),
                "effect_std": r.get("effect_std"),
                "effect_corr": r.get("effect_corr"),
                "score": r.get("score"),
            }
            for r in unr
            if r["verdict"] == "derived"
        ],
    }


_G_V8_Z: dict[tuple[str, str], np.ndarray] = {}


def _v8_pair_score_pca(args: tuple[str, str, str]) -> tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray]:
    vic, key, view = args
    zv, zk = _G_V8_Z[(vic, view)], _G_V8_Z[(key, view)]
    P, S, K = zk.shape[:3]
    s_norm = np.empty(P * S, dtype=np.float64)
    c_cen = np.empty(P * S, dtype=np.float64)
    c_std = np.empty(P * S, dtype=np.float64)
    idx = 0
    for p in range(P):
        for s in range(S):
            fvu = fvu_profile(zk[p, s], zv[p, s])
            s_norm[idx] = math.exp(-float(np.mean(fvu)))
            c_cen[idx] = float(np.mean([linear_cka(zk[p, s, l], zv[p, s, l]) for l in range(K)]))
            c_std[idx] = float(np.mean([_lin_cka_std(zk[p, s, l], zv[p, s, l]) for l in range(K)]))
            idx += 1
    return vic, key, view, s_norm, c_cen, c_std


def _run_eapt_from_scores(roster: dict, available: set[str], score_map: dict[tuple[str, str, str], np.ndarray]) -> list[dict]:
    rows = []
    for base in roster["bases"]:
        vic = base["protected"]["key"]
        jury_keys = [j["key"] for j in base["jury"] if j["key"] in available and j["key"] != vic]
        targets = [("suspect", s) for s in base["suspects"]] + [("unrelated", j) for j in base["jury"]]
        for expect, spec in targets:
            key = spec["key"]
            row = {
                "base": base["base"],
                "victim": vic,
                "key": key,
                "name": spec["name"],
                "kind": spec.get("kind"),
                "expect": "derived" if expect == "suspect" else "unrelated",
            }
            if vic not in available or key not in available:
                row["verdict"] = "接口失败"
                rows.append(row)
                continue
            refs = [r for r in jury_keys if r != key]
            if len(refs) < 2:
                row["verdict"] = "接口失败"
                rows.append(row)
                continue
            views = {}
            for view in ("std", "corr"):
                q = np.stack([score_map[(vic, key, view)]] + [score_map[(vic, r, view)] for r in refs])
                seed = SEED_EAPT + zlib.crc32(f"{base['base']}|{key}|{view}".encode()) % 10000
                res = per_anchor_label_perm_test(q, b_permutations=B_EAPT, rng_seed=seed)
                mp = res.max_pool
                views[view] = {
                    "p": float(mp.p),
                    "z": float(mp.z),
                    "effect_mean": float(mp.effect_mean),
                    "effect_std": float(mp.effect_std),
                    "score_obs_mean": float(q[0].mean()),
                    "score_pool_mean": float(q[1:].mean()),
                }
            row["p_std"] = views["std"]["p"]
            row["p_corr"] = views["corr"]["p"]
            row["effect_std"] = views["std"]["effect_mean"]
            row["effect_corr"] = views["corr"]["effect_mean"]
            row["score"] = views["std"]["score_obs_mean"]
            row["verdict"] = _verdict_of(views)
            row["verdict_std_only"] = "derived" if (views["std"]["p"] <= ALPHA_EAPT and views["std"]["effect_mean"] > 0) else "unrelated"
            rows.append(row)
    return rows


def run_part_c() -> dict:
    t0 = time.time()
    print("\n=== Part (c): v8 38-Model Panel + 64 Unrelated (Exact EAPT Protocol) ===", flush=True)
    roster = json.loads((V8 / "theft_roster.json").read_text(encoding="utf-8"))
    needed = set()
    for base in roster["bases"]:
        needed.add(base["protected"]["key"])
        needed.update(s["key"] for s in base["suspects"])
        needed.update(j["key"] for j in base["jury"])
    available = {k for k in needed if (FEATS_V8 / f"{k}.npz").exists()}
    missing = sorted(needed - available)

    sample_vic = roster["bases"][0]["protected"]["key"]
    with np.load(FEATS_V8 / f"{sample_vic}.npz") as z:
        sample_shape = tuple(z["pert"].shape)
        sample_dtype = str(z["pert"].dtype)
    print(f"  v8 features: {len(available)} available, {len(missing)} missing; sample={sample_shape} {sample_dtype}", flush=True)

    # Load cached PCA-8 projections
    t_pca = time.time()
    global _G_V8_Z
    _G_V8_Z = {}
    for k in sorted(available):
        for view in ("std", "corr"):
            with np.load(PROJ_CACHE_V8 / f"{k}__{view}.npz") as d:
                _G_V8_Z[(k, view)] = np.asarray(d["z"], dtype=np.float64)
    print(f"  Loaded {len(_G_V8_Z)} proj_cache arrays in {time.time()-t_pca:.1f}s", flush=True)

    pair_tasks = []
    for base in roster["bases"]:
        vic = base["protected"]["key"]
        if vic not in available:
            continue
        keys = sorted(({s["key"] for s in base["suspects"]} | {j["key"] for j in base["jury"]}) & available - {vic})
        for k in keys:
            for view in ("std", "corr"):
                pair_tasks.append((vic, k, view))
    pair_tasks = sorted(set(pair_tasks))

    snorm_map, pccen_map, pcstd_map = {}, {}, {}
    t_ps = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_FAST) as ex:
        for vic, k, view, sn, cc, cs in ex.map(_v8_pair_score_pca, pair_tasks):
            snorm_map[(vic, k, view)] = sn
            pccen_map[(vic, k, view)] = cc
            pcstd_map[(vic, k, view)] = cs
    _G_V8_Z = {}
    pca_pair_sec = time.time() - t_ps
    print(f"  PCA-8 pairwise scoring ({len(pair_tasks)} triples) done in {pca_pair_sec:.1f}s", flush=True)

    rows_snorm = _run_eapt_from_scores(roster, available, snorm_map)
    rows_pccen = _run_eapt_from_scores(roster, available, pccen_map)
    rows_pcstd = _run_eapt_from_scores(roster, available, pcstd_map)

    pv_frozen = json.loads((V8 / "results" / "panel_verdicts.json").read_text(encoding="utf-8"))
    f_idx = {(r["base"], r["key"]): r for r in pv_frozen["rows"]}
    max_p_diff, max_e_diff, verdict_mismatches = 0.0, 0.0, []
    for r in rows_snorm:
        fr = f_idx[(r["base"], r["key"])]
        if r["verdict"] != fr["verdict"]:
            verdict_mismatches.append((r["base"], r["key"], fr["verdict"], r["verdict"]))
        if "p_std" in r and "p_std" in fr:
            max_p_diff = max(max_p_diff, abs(r["p_std"] - fr["p_std"]), abs(r["p_corr"] - fr["p_corr"]))
            max_e_diff = max(max_e_diff, abs(r["effect_std"] - fr["effect_std"]), abs(r["effect_corr"] - fr["effect_corr"]))
    print(f"  Verify S_norm vs panel_verdicts.json: mismatches={len(verdict_mismatches)}, max_p_diff={max_p_diff:.6f}, max_e_diff={max_e_diff:.8f}", flush=True)

    # Direct 1-pair fullD-cka-std timing probe
    tp0 = time.time()
    p0_vic = roster["bases"][0]["protected"]["key"]
    p0_sus = roster["bases"][0]["suspects"][0]["key"]
    with np.load(FEATS_V8 / f"{p0_vic}.npz") as zv, np.load(FEATS_V8 / f"{p0_sus}.npz") as zs:
        av = np.asarray(zv["pert"], dtype=np.float32)
        as_ = np.asarray(zs["pert"], dtype=np.float32)
    t_direct = time.time()
    P0, S0, L0 = av.shape[:3]
    ref_std_p0 = float(np.mean([_lin_cka_std(as_[0, 0, l], av[0, 0, l]) for l in range(L0)]))
    _ = [_lin_cka_std(as_[p, s, l], av[p, s, l]) for p in range(P0) for s in range(S0) for l in range(L0)]
    direct_compute_sec = time.time() - t_direct
    direct_load_sec = t_direct - tp0
    print(f"  Direct 1-pair fullD-cka-std: load={direct_load_sec:.2f}s, compute={direct_compute_sec:.2f}s", flush=True)

    # Precompute fullD unit Grams ONCE per model (64 models)
    t_gram = time.time()
    gram_tasks = [(k, FEATS_V8 / f"{k}.npz", True, None) for k in sorted(available)]
    g_cen_dual, g_std_map, gram_times = {}, {}, []
    print(f"  Extracting fullD dual unit Grams for {len(gram_tasks)} v8 models (8 workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=MAX_WORKERS_LOAD) as ex:
        for i, (k, _, gc_dual, gs, dt) in enumerate(ex.map(_extract_model_pack, gram_tasks), 1):
            g_cen_dual[k] = gc_dual
            g_std_map[k] = gs
            gram_times.append(dt)
            if i % 16 == 0 or i == len(gram_tasks):
                print(f"    [{i}/{len(gram_tasks)}] {k} ({dt:.1f}s, total {time.time()-t_gram:.1f}s)", flush=True)

    fdcen_map, fdstd_map = {}, {}
    unique_vk = sorted({(v, k) for v, k, _ in pair_tasks})
    for vic, k in unique_vk:
        fdcen_map[(vic, k, "std")] = np.sum(g_cen_dual[k][0] * g_cen_dual[vic][0], axis=-1).mean(axis=-1).reshape(-1).astype(np.float64)
        fdcen_map[(vic, k, "corr")] = np.sum(g_cen_dual[k][1] * g_cen_dual[vic][1], axis=-1).mean(axis=-1).reshape(-1).astype(np.float64)
        s_std = np.sum(g_std_map[k] * g_std_map[vic], axis=-1).mean(axis=-1).reshape(-1).astype(np.float64)
        fdstd_map[(vic, k, "std")] = s_std
        fdstd_map[(vic, k, "corr")] = s_std
    del g_cen_dual, g_std_map
    gram_total_sec = time.time() - t_gram

    f32_check_diff = abs(ref_std_p0 - float(fdstd_map[(p0_vic, p0_sus, "std")][0]))

    rows_fdcen = _run_eapt_from_scores(roster, available, fdcen_map)
    rows_fdstd = _run_eapt_from_scores(roster, available, fdstd_map)

    summaries = {
        "fullD-cka-std": _summarize_v8(rows_fdstd),
        "fullD-cka-cen": _summarize_v8(rows_fdcen),
        "pca8-cka-std": _summarize_v8(rows_pcstd),
        "pca8-cka-cen": _summarize_v8(rows_pccen),
        "LLMIP S_norm": _summarize_v8(rows_snorm),
    }

    print(f"Part (c) done in {time.time()-t0:.1f}s (gram_total={gram_total_sec:.1f}s, f32_diff={f32_check_diff:.2e})", flush=True)
    for m, s in summaries.items():
        print(
            f"  {m:15s}: full38={s['full38_derived']:2d}/38 ({s['full38_recall']*100:5.1f}%) | "
            f"sw31={s['samewidth31_derived']:2d}/31 ({s['samewidth31_recall']*100:5.1f}%) | "
            f"fp={s['unrelated_fp']:2d}/64 | inc={s['inconclusive_total']:2d} "
            f"(std-only: {s['single_view_std_only']['full38_derived']}/38, sw={s['single_view_std_only']['samewidth31_derived']}/31, fp={s['single_view_std_only']['unrelated_fp']}/64)",
            flush=True,
        )

    P, S, L, n_s, D_ref = sample_shape
    storage = {
        "definition": "1 probe = (L=4 even4 layers) x (N=128 perturbed samples); archive = 32 prompts x 3 seeds = 96 probes",
        "D_ref_7b_8b": int(D_ref),
        "pca_d": DIMS,
        "pca8_float64_kb_per_probe": L * n_s * DIMS * 8 / 1024.0,
        "pca8_float32_kb_per_probe": L * n_s * DIMS * 4 / 1024.0,
        "pca8_float64_archive_mb": 96 * L * n_s * DIMS * 8 / (1024.0 ** 2),
        "fullD_float64_kb_per_probe": L * n_s * D_ref * 8 / 1024.0,
        "fullD_float32_kb_per_probe": L * n_s * D_ref * 4 / 1024.0,
        "fullD_float64_archive_mb": 96 * L * n_s * D_ref * 8 / (1024.0 ** 2),
        "fullD_gram_full_float64_kb_per_probe": L * n_s * n_s * 8 / 1024.0,
        "fullD_gram_triu_float64_kb_per_probe": L * (n_s * (n_s + 1) // 2) * 8 / 1024.0,
        "fullD_gram_triu_float32_kb_per_probe": L * (n_s * (n_s + 1) // 2) * 4 / 1024.0,
    }

    return {
        "protocol": {
            "B": B_EAPT,
            "alpha": ALPHA_EAPT,
            "seed": SEED_EAPT,
            "sample_shape": list(sample_shape),
            "sample_dtype": sample_dtype,
            "n_available_models": len(available),
            "missing_features": missing,
            "note_fullD_cka_std_corr_view": "Pooled column scaling cancels identically under per-layer ddof=1 z-scoring; corr view equals std view mathematically.",
        },
        "timing": {
            "pca8_all_pairs_sec": round(pca_pair_sec, 2),
            "direct_1pair_fullD_std_load_sec": round(direct_load_sec, 2),
            "direct_1pair_fullD_std_compute_sec": round(direct_compute_sec, 2),
            "gram_precompute_64models_8workers_sec": round(gram_total_sec, 2),
            "gram_precompute_mean_per_model_sec": round(float(np.mean(gram_times)), 2),
            "gram_f32_vs_f64_check_abs_diff": f32_check_diff,
        },
        "storage": storage,
        "verify_snorm_vs_panel_verdicts": {
            "verdict_mismatches": verdict_mismatches,
            "max_p_diff": max_p_diff,
            "max_effect_diff": max_e_diff,
            "exact_match": len(verdict_mismatches) == 0 and max_p_diff <= 0.01,
        },
        "summaries": summaries,
        "detailed_rows": {
            "fullD-cka-std": rows_fdstd,
            "fullD-cka-cen": rows_fdcen,
            "pca8-cka-std": rows_pcstd,
            "pca8-cka-cen": rows_pccen,
            "LLMIP S_norm": rows_snorm,
        },
    }


# ==============================================================================
# Part (d): Unified Pareto Summary Table
# ==============================================================================
def build_pareto_table(part_a: dict, part_b: dict, part_c: dict) -> list[dict]:
    camo_llmip = json.loads((SOTA / "camouflage_test.json").read_text(encoding="utf-8"))["Ours"]
    camo_cka = json.loads((SOTA / "perturb_cka_camouflage.json").read_text(encoding="utf-8"))

    camo_ret = {
        "fullD-cka-std": (
            100.0 * camo_cka["full_d_cka_std"]["retention_vs_clean"]["aniso_scale"],
            100.0 * camo_cka["full_d_cka_std"]["retention_vs_clean"]["rot_rmsnorm"],
        ),
        "fullD-cka-cen": (
            100.0 * camo_cka["full_d_cka_centered"]["retention_vs_clean"]["aniso_scale"],
            100.0 * camo_cka["full_d_cka_centered"]["retention_vs_clean"]["rot_rmsnorm"],
        ),
        "pca8-cka-std": (
            100.0 * camo_cka["pca8_cka_std"]["retention_vs_clean"]["aniso_scale"],
            100.0 * camo_cka["pca8_cka_std"]["retention_vs_clean"]["rot_rmsnorm"],
        ),
        "pca8-cka-cen": (
            100.0 * camo_cka["pca8_cka_centered"]["retention_vs_clean"]["aniso_scale"],
            100.0 * camo_cka["pca8_cka_centered"]["retention_vs_clean"]["rot_rmsnorm"],
        ),
        "LLMIP Raw S": (
            100.0 * camo_llmip["raw_mse"]["aniso_scale"]["mean"] / camo_llmip["raw_mse"]["clean"]["mean"],
            100.0 * camo_llmip["raw_mse"]["rot_rmsnorm"]["mean"] / camo_llmip["raw_mse"]["clean"]["mean"],
        ),
        "LLMIP S_norm": (
            100.0 * camo_llmip["aniso_scale"]["mean"] / camo_llmip["clean"]["mean"],
            100.0 * camo_llmip["rot_rmsnorm"]["mean"] / camo_llmip["clean"]["mean"],
        ),
    }

    st = part_c["storage"]
    rows = []
    for m in METHODS:
        is_full = m.startswith("fullD-")
        kb_probe = st["fullD_float64_kb_per_probe"] if is_full else st["pca8_float64_kb_per_probe"]
        f15 = part_b["floor_vs_llama2"][m]
        o20 = part_b["open_set_20dir"][m]
        o210 = part_b["open_set_210dir"][m]
        v8 = part_c["summaries"].get(m)
        aniso_pct, rot_pct = camo_ret[m]
        rows.append({
            "method": m,
            "storage_kb_per_probe": kb_probe,
            "storage_kb_per_probe_f32": st["fullD_float32_kb_per_probe"] if is_full else st["pca8_float32_kb_per_probe"],
            "gram_triu_f64_kb_per_probe": st["fullD_gram_triu_float64_kb_per_probe"] if is_full else None,
            "v5_4base_mean_auc": part_a["overall_mean_auc"][m],
            "open_set_20dir_pass": f"{o20['n_pass']}/{o20['n_directions']}",
            "open_set_20dir_fpr": o20["fpr"],
            "open_set_210dir_pass": f"{o210['n_pass']}/{o210['n_directions']}",
            "open_set_210dir_fpr": o210["fpr"],
            "floor_min": f15["neg15_min"],
            "floor_max": f15["neg15_max"],
            "floor_width": f15["neg15_width"],
            "floor_std": f15["neg15_std"],
            "v8_full38_recall": f"{v8['full38_derived']}/38 ({v8['full38_recall']*100:.1f}%)" if v8 else None,
            "v8_samewidth31_recall": f"{v8['samewidth31_derived']}/31 ({v8['samewidth31_recall']*100:.1f}%)" if v8 else None,
            "v8_unrelated_fp": f"{v8['unrelated_fp']}/64" if v8 else None,
            "v8_inconclusive": v8["inconclusive_total"] if v8 else None,
            "camouflage_aniso_pct": aniso_pct,
            "camouflage_rot_pct": rot_pct,
        })
    return rows


def main() -> None:
    t_all = time.time()
    parity = _self_test_primitives()
    print(f"Self-test passed: {parity}", flush=True)

    part_a = run_part_a()
    part_b = run_part_b()
    part_c = run_part_c()
    pareto = build_pareto_table(part_a, part_b, part_c)

    camo_cka = json.loads((SOTA / "perturb_cka_camouflage.json").read_text(encoding="utf-8"))
    neg5_consistency = {}
    for m, ck_key in (
        ("fullD-cka-cen", "full_d_cka_centered"),
        ("fullD-cka-std", "full_d_cka_std"),
        ("pca8-cka-cen", "pca8_cka_centered"),
        ("pca8-cka-std", "pca8_cka_std"),
    ):
        ref = camo_cka["neg5_clean"][ck_key]
        got = part_b["floor_vs_llama2"][m]["per_model_mean"]
        md = max(abs(got[k] - ref[k]) for k in NEG5)
        neg5_consistency[m] = {"max_abs_diff": md, "ok": md <= 0.01}

    dflip_note = {
        "scope": "Base-A diagnostic PoC only (not yet run across all 4 bases / 210 directions / full v8 panel)",
        "source_files": [
            "experiments/v8/results/step0/step0_distances.json",
            "experiments/v8/results/step3_rough/step3_rough.json",
        ],
        "verified_numbers": {
            "rot_rmsnorm_d_flip_aligned": 0.2901,
            "qwen25_d_flip_aligned": 0.4557,
            "rot_rmsnorm_legacy_d_flip": 0.5387,
            "qwen25_legacy_d_flip": None,
        },
    }

    payload = {
        "meta": {
            "script": "experiments/v8/proto_audit/pareto_als_vs_cka.py",
            "elapsed_total_sec": round(time.time() - t_all, 2),
            "self_test_parity": parity,
            "threads_pinned": 1,
        },
        "pareto_table": pareto,
        "consistency_checks": {
            "part_a_snorm_vs_summary_metrics": part_a["verify_snorm_vs_summary_metrics"],
            "part_b_snorm_vs_matched_rule_norm": part_b["verify_vs_matched_rule_norm"],
            "part_b_raw_vs_matched_rule": part_b["verify_vs_matched_rule_raw"],
            "part_b_cka_neg5_vs_perturb_cka_camouflage": neg5_consistency,
            "part_c_snorm_vs_panel_verdicts": part_c["verify_snorm_vs_panel_verdicts"],
        },
        "part_a_v5_4base": part_a,
        "part_b_open_set_floor": part_b,
        "part_c_v8_panel": part_c,
        "s_norm_plus_d_flip_aligned_note": dflip_note,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {OUT_JSON} ({time.time()-t_all:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()

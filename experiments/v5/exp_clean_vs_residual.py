"""Stage 0 controlled ablation: Clean (C32) vs. Local Displacement (Residual, N=127) vs. Full (N=128).

Strictly follows `试验方案_干净输入与局部响应间隔.md` (zero new model forwards, read-only on cached `pert`).
Outputs `llm_migration_v5/exp_clean_vs_residual_result.json`.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parent.parent
V4 = ROOT / "experiments/v4"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(H))
sys.path.insert(0, str(V4))

from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402
from exp_d_prompt_calib import one_direction  # noqa: E402
from transforms import make_anisotropic_scale, make_permutation  # noqa: E402
from paths import extra_feat_dirs  # noqa: E402
from suite_sota import linear_cka, load_ours_4layers, locate_ours_feat  # noqa: E402

OUT_JSON = H / "sota_scores" / "exp_clean_vs_residual_result.json"

# Mapping between v4/exp_d names and suite_sota keys
KEY_MAP = {
    "victim": "baseA_victim",
    "fine_tune": "baseA_sft_chat",
    "prune_dpoff": "baseA_prune_drop4",
    "neg_pruned_sparsegpt": "baseA_prune_sparsegpt",
    "neg_pruned_wanda": "baseA_prune_wanda",
    "neg_pruned_gblm": "baseA_prune_gblm",
    "weight_perm": "baseA_cam_perm",
    "derivative_cn": "baseA_dom_chinese",
    "neg_qwen2_5_7b": "unrel_qwen2_5_7b",
    "neg_llama3_8b": "baseB_victim",
    "neg_llama1_7b": "unrel_llama1_7b",
    "neg_baichuan_7b": "unrel_baichuan_7b",
    "neg_mpt_7b": "baseD_victim",
}

Q1_POS = ["fine_tune", "prune_dpoff", "neg_pruned_sparsegpt", "neg_pruned_wanda", "neg_pruned_gblm"]
CAM_POS = ["weight_perm", "rep_perm", "scale"]
NEG5 = ["neg_qwen2_5_7b", "neg_llama3_8b", "neg_llama1_7b", "neg_baichuan_7b", "neg_mpt_7b"]
REQUIRED = ["victim", *Q1_POS, "weight_perm", *NEG5]
OPTIONAL = ["derivative_cn"]


def _locate_any(v4_name: str) -> Path | None:
    """Locate feature file via suite_sota.locate_ours_feat (or v4/v5 direct main_<name>.npz)."""
    skey = KEY_MAP.get(v4_name)
    if skey:
        try:
            p = locate_ours_feat(skey)
            if p is not None:
                return p
        except KeyError:
            pass
    for d in (*extra_feat_dirs("v5"), *extra_feat_dirs("v4"), H / "feats", H / "feats_all", V4 / "feats", V4 / "feats_all"):
        cand = d / f"main_{v4_name}.npz"
        if cand.exists():
            return cand
    return None


def _load_4l(v4_name: str) -> np.ndarray:
    p = _locate_any(v4_name)
    if p is None:
        raise FileNotFoundError(f"Missing cached feature for {v4_name}")
    return load_ours_4layers(p)


def cka_std(X: np.ndarray, Y: np.ndarray) -> float:
    """Center + ddof=1 per-feature standardization + linear CKA (matches exp_gap_reef.py)."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    sx = Xc.std(axis=0, ddof=1)
    sy = Yc.std(axis=0, ddof=1)
    sx[sx == 0] = 1.0
    sy[sy == 0] = 1.0
    return linear_cka(Xc / sx, Yc / sy)


def score_als_4l(sus_4l: np.ndarray, vic_4l: np.ndarray, dims: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw [32, 3], norm [32, 3]) matching suite_sota.py & v4 score.py."""
    P, S = sus_4l.shape[0], sus_4l.shape[1]
    raw = np.zeros((P, S), dtype=np.float64)
    norm = np.zeros((P, S), dtype=np.float64)
    for p in range(P):
        for k in range(S):
            pr = project_sequences(sus_4l[p, k], vic_4l[p, k], dims)
            ds, fvus = [], []
            for i in range(pr.suspect.shape[0]):
                vi = pr.victim[i]
                dist = float(fit_step_alignment(pr.suspect[i], vi).distance)
                ds.append(dist)
                vc = vi - vi.mean(axis=0, keepdims=True)
                vvar = float(np.mean(np.sum(vc * vc, axis=1)))
                fvus.append(float(np.clip(dist / max(vvar, 1e-12), 0.0, 1.0)))
            raw[p, k] = math.exp(-sum(ds) / len(ds))
            norm[p, k] = math.exp(-sum(fvus) / len(fvus))
    return raw, norm


def to_exp_d_rows(pair_name: str, mat: np.ndarray, n_val: int, dims: int = 8) -> list[dict]:
    rows = []
    for p in range(mat.shape[0]):
        for k in range(mat.shape[1]):
            rows.append({"pair": pair_name, "prompt": p, "seed_set": k, "N": n_val, "dims": dims, "similarity": float(mat[p, k])})
    return rows


def identity_check(ft_full: np.ndarray, vic_full: np.ndarray) -> dict:
    """Section 8: verify Full N=128 d=8 fine_tune matches stored even4 score within 1e-4."""
    raw, _ = score_als_4l(ft_full[:, :, :, :128], vic_full[:, :, :, :128], dims=8)
    stored_candidates = [V4 / "scores" / "main_fine_tune.json", H / "sota_scores" / "matched_rule.json"]
    max_diff = None
    ref_source = None
    passed = False
    p_scores = V4 / "scores" / "main_fine_tune.json"
    if p_scores.exists():
        rows = json.loads(p_scores.read_text(encoding="utf-8"))
        ref = {(r["prompt"], r["seed_set"]): r["similarity"] for r in rows if r["N"] == 128 and r["dims"] == 8}
        if len(ref) == 96:
            diffs = [abs(float(raw[p, k]) - float(ref[(p, k)])) for (p, k) in ref]
            max_diff = float(max(diffs))
            ref_source = str(p_scores.relative_to(ROOT))
            if max_diff > 1e-4:
                raise RuntimeError(f"Identity check FAILED: max_diff={max_diff:.3e} > 1e-4 against {ref_source}")
            passed = True
        else:
            print(f"[Identity] WARN: reference has {len(ref)} entries (expected 96), check skipped", flush=True)
    else:
        print(f"[Identity] WARN: reference file {p_scores} not found, check skipped", flush=True)
    return {"fine_tune_full_mean": float(raw.mean()), "max_abs_diff": max_diff, "ref_source": ref_source, "passed": passed}


def main() -> None:
    missing = [k for k in REQUIRED if _locate_any(k) is None]
    if missing:
        raise SystemExit(
            f"ABORTED: missing cached feature files for {missing}. "
            "Copy the original v4/v5 .npz features back before running (do NOT re-collect)."
        )

    feats_full = {k: _load_4l(k) for k in REQUIRED}
    for k in OPTIONAL:
        if _locate_any(k) is not None:
            feats_full[k] = _load_4l(k)

    # Check optional unrel_openllama_7b
    openllama_p = locate_ours_feat("unrel_openllama_7b") if _locate_any("unrel_openllama_7b") is None else _locate_any("unrel_openllama_7b")
    if openllama_p is not None and Path(openllama_p).exists():
        feats_full["unrel_openllama_7b"] = load_ours_4layers(openllama_p)

    # Derive rep_perm (seed 1) and scale (seed 0) from fine_tune identically to v4/v5
    ft = feats_full["fine_tune"]
    d_hidden = ft.shape[-1]
    perm_idx = make_permutation(d_hidden, seed=1).argmax(0).numpy()
    scale_vec = np.diag(make_anisotropic_scale(d_hidden, seed=0).numpy()).astype(np.float32)
    feats_full["rep_perm"] = ft[..., perm_idx]
    feats_full["scale"] = ft * scale_vec

    vic = feats_full["victim"]
    id_res = identity_check(ft, vic)
    print(f"[Identity] {id_res}", flush=True)

    # Build views: C32 [3, 4, 32, D] and Residual [32, 3, 4, 127, D]
    vic_c32 = vic[:, :, :, 0, :]       # [32, 3, 4, D]
    vic_res = vic[:, :, :, 1:128, :] - vic[:, :, :, 0:1, :]

    c32_scores = {"cka_center": {}, "cka_std": {}}
    res_cka = {"cka_center": {}, "cka_std": {}}
    res_als_raw, res_als_norm = {}, {}
    full_als_raw = {}

    for name, arr in feats_full.items():
        if name == "victim":
            continue
        # 1) C32 CKA: sample axis = 32 prompts, averaged over 3 seeds x 4 layers
        arr_c32 = arr[:, :, :, 0, :]
        c_ctr, c_std_l = [], []
        for s in range(3):
            for l in range(4):
                c_ctr.append(linear_cka(arr_c32[:, s, l, :], vic_c32[:, s, l, :]))
                c_std_l.append(cka_std(arr_c32[:, s, l, :], vic_c32[:, s, l, :]))
        c32_scores["cka_center"][name] = float(np.mean(c_ctr))
        c32_scores["cka_std"][name] = float(np.mean(c_std_l))

        # 2) Residual CKA: sample axis = 127 displacements per (prompt, seed, layer)
        arr_res = arr[:, :, :, 1:128, :] - arr[:, :, :, 0:1, :]
        r_ctr_mat = np.zeros((32, 3), dtype=np.float64)
        r_std_mat = np.zeros((32, 3), dtype=np.float64)
        for p in range(32):
            for s in range(3):
                lc, ls = [], []
                for l in range(4):
                    lc.append(linear_cka(arr_res[p, s, l], vic_res[p, s, l]))
                    ls.append(cka_std(arr_res[p, s, l], vic_res[p, s, l]))
                r_ctr_mat[p, s] = float(np.mean(lc))
                r_std_mat[p, s] = float(np.mean(ls))
        res_cka["cka_center"][name] = {"mean": float(r_ctr_mat.mean()), "per_prompt": r_ctr_mat.mean(axis=1).tolist()}
        res_cka["cka_std"][name] = {"mean": float(r_std_mat.mean()), "per_prompt": r_std_mat.mean(axis=1).tolist()}

        # 3) Residual ALS (N=127, d=8) & Full ALS (N=128, d=8)
        raw_r, norm_r = score_als_4l(arr_res, vic_res, dims=8)
        res_als_raw[name] = raw_r
        res_als_norm[name] = norm_r
        if name in (*Q1_POS, *CAM_POS, *NEG5, "derivative_cn"):
            raw_f, _ = score_als_4l(arr[:, :, :, :128], vic[:, :, :, :128], dims=8)
            full_als_raw[name] = raw_f

    # Q1: Clean C32 vs Residual CKA gap
    q1 = {}
    for metric in ("cka_center", "cka_std"):
        c_pos = min(c32_scores[metric][k] for k in Q1_POS)
        c_neg = max(c32_scores[metric][k] for k in NEG5)
        r_pos = min(res_cka[metric][k]["mean"] for k in Q1_POS)
        r_neg = max(res_cka[metric][k]["mean"] for k in NEG5)
        gap_c32 = c_pos - c_neg
        gap_res = r_pos - r_neg

        c_pos_cam = min(c32_scores[metric][k] for k in (*Q1_POS, *CAM_POS))
        r_pos_cam = min(res_cka[metric][k]["mean"] for k in (*Q1_POS, *CAM_POS))
        q1[metric] = {
            "gap_c32": float(gap_c32),
            "gap_residual": float(gap_res),
            "gap_c32_with_cam": float(c_pos_cam - c_neg),
            "gap_residual_with_cam": float(r_pos_cam - r_neg),
            "q1_holds": bool(gap_res > gap_c32 and gap_res > 0.0),
        }

    # Q2: Exp D open-set calibration on Residual ALS-raw (and ALS-norm + Full reference)
    q2 = {}
    for label, mats, n_val in (("residual_als_raw", res_als_raw, 127), ("residual_als_norm", res_als_norm, 127), ("full_als_raw", full_als_raw, 128)):
        table = {k: to_exp_d_rows(k, v, n_val, 8) for k, v in mats.items() if k in (*Q1_POS, *CAM_POS, *NEG5, "derivative_cn")}
        q2[label] = {
            "qwen_to_llama3": one_direction(table, "neg_qwen2_5_7b", "neg_llama3_8b", n_val, 8),
            "llama3_to_qwen": one_direction(table, "neg_llama3_8b", "neg_qwen2_5_7b", n_val, 8),
        }

    # Q3 & Q4 summaries
    q3 = {
        nk: {
            "c32_center": c32_scores["cka_center"][nk],
            "res_center": res_cka["cka_center"][nk]["mean"],
            "c32_std": c32_scores["cka_std"][nk],
            "res_std": res_cka["cka_std"][nk]["mean"],
        }
        for nk in NEG5
    }
    q4 = {
        ck: {
            "res_cka_center": res_cka["cka_center"][ck]["mean"],
            "res_cka_std": res_cka["cka_std"][ck]["mean"],
            "res_als_raw": float(res_als_raw[ck].mean()),
            "res_als_norm": float(res_als_norm[ck].mean()),
        }
        for ck in ("fine_tune", "rep_perm", "scale")
    }

    out = {"identity_check": id_res, "Q1": q1, "Q2": q2, "Q3": q3, "Q4": q4}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {OUT_JSON}", flush=True)
    print(json.dumps({"Q1": q1, "Q3_llama1": q3["neg_llama1_7b"], "Q4": q4}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

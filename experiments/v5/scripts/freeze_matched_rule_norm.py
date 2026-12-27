#!/usr/bin/env python3
"""Freeze 20-direction matched-rule results for S_norm (and sanity-check S).

Reads only existing Base-A cached features (feats_v4/, feats_even4/).
Does NOT overwrite matched_rule.json; writes matched_rule_norm.json.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

H = Path(__file__).resolve().parent.parent
ROOT = H.parent.parent
V4 = ROOT / "experiments" / "v4"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(V4))

from exp_d_prompt_calib import SFT, STRONG, auc  # noqa: E402
from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402
from transforms import make_anisotropic_scale, make_permutation  # noqa: E402

N = 128
DIMS = 8
NEG5 = ["neg_qwen2_5_7b", "neg_llama3_8b", "neg_llama1_7b", "neg_baichuan_7b", "neg_mpt_7b"]
BASE_NAMES = ["fine_tune", "weight_perm", "prune_dpoff", *STRONG, *NEG5]
OUT_JSON = H / "sota_scores" / "matched_rule_norm.json"
FROZEN_MR = H / "sota_scores" / "matched_rule.json"


def load_even4(name: str) -> np.ndarray:
    npz_path = V4 / "feats" / f"main_{name}.npz"
    if npz_path.exists():
        return np.load(npz_path)["pert"][:, :, :, :N, :]
    npy_path = V4 / "feats_even4" / f"main_{name}.npy"
    if npy_path.exists():
        return np.load(npy_path)[:, :, :, :N, :]
    raise FileNotFoundError(f"Missing cached Base-A even4 features for {name}")


def _score_model(args: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray, np.ndarray]:
    name, sus, vic = args
    P, S, L = sus.shape[0], sus.shape[1], sus.shape[2]
    raw_grid = np.zeros((P, S), dtype=np.float64)
    norm_grid = np.zeros((P, S), dtype=np.float64)
    for p in range(P):
        for k in range(S):
            pr = project_sequences(sus[p, k, :, :N], vic[p, k, :, :N], DIMS)
            d_list = []
            phi_list = []
            for i in range(L):
                vic_i = pr.victim[i]
                vc = vic_i - vic_i.mean(axis=0, keepdims=True)
                vvar = float(np.mean(np.sum(vc * vc, axis=1)))
                dist = fit_step_alignment(pr.suspect[i], vic_i).distance
                d_list.append(dist)
                phi_list.append(float(np.clip(dist / max(vvar, 1e-12), 0.0, 1.0)))
            raw_grid[p, k] = math.exp(-sum(d_list) / len(d_list))
            norm_grid[p, k] = math.exp(-sum(phi_list) / len(phi_list))
    return name, raw_grid, norm_grid


def evaluate_matched_rule(grids: dict[str, np.ndarray]) -> dict:
    tp = fn = fp = tn = 0
    dirs = []
    failed = []
    aucs = []
    eval_pos_all = []
    eval_neg_all = []

    for anchor, test in itertools.permutations(NEG5, 2):
        cal_neg = grids[test][:, 0] - grids[anchor][:, 0]
        tau = float(cal_neg.max())
        ok = True
        held_strong = []
        held_sft = []
        held_fpr = []
        pos_eval = []
        neg_eval = []
        for seed in (1, 2):
            strong_m = np.concatenate([grids[m][:, seed] - grids[anchor][:, seed] for m in STRONG])
            sft_m = np.concatenate([grids[m][:, seed] - grids[anchor][:, seed] for m in SFT])
            neg_m = grids[test][:, seed] - grids[anchor][:, seed]
            pos_m = np.concatenate([strong_m, sft_m])

            st_tpr = float((strong_m >= tau).mean())
            sf_tpr = float((sft_m >= tau).mean())
            fpr = float((neg_m >= tau).mean())
            held_strong.append(st_tpr)
            held_sft.append(sf_tpr)
            held_fpr.append(fpr)
            if not (st_tpr >= 0.90 and sf_tpr >= 0.90 and fpr <= 0.10):
                ok = False

            tp += int((pos_m >= tau).sum())
            fn += int((pos_m < tau).sum())
            fp += int((neg_m >= tau).sum())
            tn += int((neg_m < tau).sum())
            pos_eval.append(pos_m)
            neg_eval.append(neg_m)

        pos_cat = np.concatenate(pos_eval)
        neg_cat = np.concatenate(neg_eval)
        dir_auc = float(auc(pos_cat, neg_cat))
        aucs.append(dir_auc)
        eval_pos_all.append(pos_cat)
        eval_neg_all.append(neg_cat)
        if not ok:
            failed.append(f"{anchor}->{test}")
        dirs.append({
            "anchor": anchor,
            "test": test,
            "t": tau,
            "pass": ok,
            "auc": dir_auc,
            "held_strong_tpr": held_strong,
            "held_sft_tpr": held_sft,
            "held_fpr": held_fpr,
        })

    n = tp + fn + fp + tn
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fpr_tot = fp / (fp + tn) if (fp + tn) else 0.0
    spec = tn / (fp + tn) if (fp + tn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    ep = np.concatenate(eval_pos_all)
    en = np.concatenate(eval_neg_all)

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "n": n,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "fpr": fpr_tot,
        "specificity": spec,
        "f1": f1,
        "n_pass": len(dirs) - len(failed),
        "n_directions": len(dirs),
        "failed": failed,
        "auc_min": float(min(aucs)),
        "auc_max": float(max(aucs)),
        "auc_mean": float(np.mean(aucs)),
        "eval_pos_min": float(ep.min()),
        "eval_pos_max": float(ep.max()),
        "eval_neg_min": float(en.min()),
        "eval_neg_max": float(en.max()),
        "directions": dirs,
    }


def main() -> None:
    t0 = time.time()
    vic = load_even4("victim")
    arrays: dict[str, np.ndarray] = {}
    for name in BASE_NAMES:
        arrays[name] = load_even4(name)
    ft = arrays["fine_tune"]
    perm = make_permutation(ft.shape[-1], seed=1).argmax(0).numpy()
    scale = np.diag(make_anisotropic_scale(ft.shape[-1], seed=0).numpy()).astype(np.float32)
    arrays["rep_perm"] = ft[..., perm]
    arrays["scale"] = ft * scale

    tasks = [(name, arr, vic) for name, arr in arrays.items()]
    raw_grids: dict[str, np.ndarray] = {}
    norm_grids: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=min(8, len(tasks))) as ex:
        for name, rg, ng in ex.map(_score_model, tasks):
            raw_grids[name] = rg
            norm_grids[name] = ng
            print(f"scored {name:22s}: raw={rg.mean():.6f} norm={ng.mean():.6f}", flush=True)

    raw_res = evaluate_matched_rule(raw_grids)
    norm_res = evaluate_matched_rule(norm_grids)

    frozen = json.loads(FROZEN_MR.read_text(encoding="utf-8"))["ours"]
    delta_raw_vs_frozen = {
        "tp": raw_res["tp"] - frozen["tp"],
        "fn": raw_res["fn"] - frozen["fn"],
        "fp": raw_res["fp"] - frozen["fp"],
        "tn": raw_res["tn"] - frozen["tn"],
        "n_pass": raw_res["n_pass"] - frozen["n_pass"],
        "failed_match": raw_res["failed"] == frozen["failed"],
        "auc_mean_diff": raw_res["auc_mean"] - frozen["auc_mean"],
    }

    # Check PCA solver from source
    import inspect
    pca_src = inspect.getsource(project_sequences)
    solver = "full" if 'svd_solver="full"' in pca_src or "svd_solver='full'" in pca_src else "auto/other"

    out = {
        "protocol": {
            "estimator": "S_norm = exp(-mean_l clip(J*_l / max(v_l, 1e-12), 0, 1))",
            "pca_solver": solver,
            "N": N,
            "dims": DIMS,
            "strong_group": STRONG,
            "sft_group": SFT,
            "neg5_pool": NEG5,
            "calibration_seed_idx": 0,
            "eval_seed_indices": [1, 2],
            "rule": "max1 (tau = max_p m_0(C; p)), per-seed strong_tpr>=0.90 & sft_tpr>=0.90 & fpr<=0.10",
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "ours_norm": norm_res,
        "ours_raw_recheck": {k: v for k, v in raw_res.items() if k != "directions"},
        "delta_raw_vs_frozen_matched_rule": delta_raw_vs_frozen,
        "per_model_means": {
            name: {
                "raw_mean": float(raw_grids[name].mean()),
                "norm_mean": float(norm_grids[name].mean()),
            }
            for name in sorted(raw_grids)
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.1f}s")
    print("S_norm:", {k: norm_res[k] for k in ("tp", "fn", "fp", "tn", "n", "accuracy", "precision", "recall", "fpr", "f1", "n_pass", "failed", "auc_min", "auc_max", "auc_mean")})
    print("S_raw recheck delta vs frozen matched_rule.json:", delta_raw_vs_frozen)


if __name__ == "__main__":
    main()

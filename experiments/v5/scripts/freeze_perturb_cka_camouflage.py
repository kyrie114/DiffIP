#!/usr/bin/env python3
"""Freeze Perturb+CKA (full-D & PCA-8) camouflage results under Table III transforms.

Uses the exact same camouflage matrices on baseA_sft_chat vs baseA_victim as
experiments/v5/suite_sota.py:evaluate_camouflage_test().
Writes experiments/v5/sota_scores/perturb_cka_camouflage.json.
"""
from __future__ import annotations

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
sys.path.insert(0, str(H))

from suite_sota import linear_cka, load_ours_4layers  # noqa: E402
from llmip.core.preprocessing import project_sequences  # noqa: E402
from transforms import make_permutation  # noqa: E402

OUT_JSON = H / "sota_scores" / "perturb_cka_camouflage.json"
NEG5 = [
    ("neg_qwen2_5_7b", V4 / "feats" / "main_neg_qwen2_5_7b.npz"),
    ("neg_llama3_8b", V4 / "feats" / "main_neg_llama3_8b.npz"),
    ("neg_llama1_7b", V4 / "feats_even4" / "main_neg_llama1_7b.npy"),
    ("neg_baichuan_7b", V4 / "feats_even4" / "main_neg_baichuan_7b.npy"),
    ("neg_mpt_7b", V4 / "feats_even4" / "main_neg_mpt_7b.npy"),
]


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


def _pack(seed_means: list[float]) -> dict:
    return {
        "scores": seed_means,
        "mean": float(np.mean(seed_means)),
        "std": float(np.std(seed_means)),
    }


def _score_one(args: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, dict]:
    label, sus, vic = args
    P, S, L = sus.shape[0], sus.shape[1], sus.shape[2]
    fc_seeds, fs_seeds, pc_seeds, ps_seeds = [], [], [], []
    for k in range(S):
        fc_p, fs_p, pc_p, ps_p = [], [], [], []
        for p in range(P):
            fc_p.append(float(np.mean([linear_cka(sus[p, k, l, :128], vic[p, k, l, :128]) for l in range(L)])))
            fs_p.append(float(np.mean([_lin_cka_std(sus[p, k, l, :128], vic[p, k, l, :128]) for l in range(L)])))
            pr = project_sequences(sus[p, k, :, :128], vic[p, k, :, :128], 8)
            pc_p.append(float(np.mean([linear_cka(pr.suspect[l], pr.victim[l]) for l in range(L)])))
            ps_p.append(float(np.mean([_lin_cka_std(pr.suspect[l], pr.victim[l]) for l in range(L)])))
        fc_seeds.append(float(np.mean(fc_p)))
        fs_seeds.append(float(np.mean(fs_p)))
        pc_seeds.append(float(np.mean(pc_p)))
        ps_seeds.append(float(np.mean(ps_p)))
    return label, {
        "full_d_cka_centered": _pack(fc_seeds),
        "full_d_cka_std": _pack(fs_seeds),
        "pca8_cka_centered": _pack(pc_seeds),
        "pca8_cka_std": _pack(ps_seeds),
    }


def _load_neg(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        return np.load(path)["pert"][:, :, :, :128, :]
    return np.load(path)[:, :, :, :128, :]


def main() -> None:
    t0 = time.time()
    vic_f = load_ours_4layers("baseA_victim")
    ft_f = load_ours_4layers("baseA_sft_chat")
    D = ft_f.shape[-1]

    # Exact camouflage matrices from suite_sota.py:evaluate_camouflage_test()
    rng = np.random.default_rng(2026)
    perm_idx = make_permutation(D, seed=1).argmax(0).numpy()
    aniso_s = np.exp(rng.uniform(-4.0, 4.0, size=(D,))).astype(np.float32)
    blocks = []
    for _ in range(D // 64):
        q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        blocks.append(q.astype(np.float32))
    R_orth = np.block([
        [blocks[i] if i == j else np.zeros((64, 64), dtype=np.float32) for j in range(len(blocks))]
        for i in range(len(blocks))
    ])
    gamma_nc = np.exp(rng.uniform(-2.5, 2.5, size=(D,))).astype(np.float32)

    tasks = [
        ("var:clean", ft_f, vic_f),
        ("var:perm", ft_f[..., perm_idx], vic_f),
        ("var:aniso_scale", ft_f * aniso_s, vic_f),
        ("var:rot_rmsnorm", (ft_f @ R_orth) * gamma_nc, vic_f),
    ]
    for nname, npath in NEG5:
        tasks.append((f"neg:{nname}", _load_neg(npath), vic_f))

    res: dict = {
        "protocol": {
            "victim": "baseA_victim (Llama-2-7b-hf)",
            "suspect": "baseA_sft_chat (Llama-2-7b-chat-hf)",
            "transforms": "suite_sota.py rng(2026): perm(seed=1), aniso=exp(U(-4,4)), block-64 R_orth, gamma=exp(U(-2.5,2.5))",
            "mode": "post-hoc algebraic feature transforms on stored even4 hidden states",
            "dims_for_pca8": 8,
            "N": 128,
        },
        "full_d_cka_centered": {},
        "full_d_cka_std": {},
        "pca8_cka_centered": {},
        "pca8_cka_std": {},
        "neg5_clean": {
            "full_d_cka_centered": {},
            "full_d_cka_std": {},
            "pca8_cka_centered": {},
            "pca8_cka_std": {},
        },
    }

    with ProcessPoolExecutor(max_workers=min(9, len(tasks))) as ex:
        for label, out in ex.map(_score_one, tasks):
            if label.startswith("var:"):
                vname = label.split(":", 1)[1]
                for key in ("full_d_cka_centered", "full_d_cka_std", "pca8_cka_centered", "pca8_cka_std"):
                    res[key][vname] = out[key]
                print(
                    f"{vname:12s} | fullD-cen={out['full_d_cka_centered']['mean']:.4f} "
                    f"fullD-std={out['full_d_cka_std']['mean']:.4f} "
                    f"pca8-cen={out['pca8_cka_centered']['mean']:.4f} "
                    f"pca8-std={out['pca8_cka_std']['mean']:.4f}",
                    flush=True,
                )
            else:
                nname = label.split(":", 1)[1]
                for key in ("full_d_cka_centered", "full_d_cka_std", "pca8_cka_centered", "pca8_cka_std"):
                    res["neg5_clean"][key][nname] = out[key]["mean"]
                print(
                    f"NEG {nname:15s} | fullD-cen={out['full_d_cka_centered']['mean']:.4f} "
                    f"fullD-std={out['full_d_cka_std']['mean']:.4f} "
                    f"pca8-cen={out['pca8_cka_centered']['mean']:.4f} "
                    f"pca8-std={out['pca8_cka_std']['mean']:.4f}",
                    flush=True,
                )

    for key in ("full_d_cka_centered", "full_d_cka_std", "pca8_cka_centered", "pca8_cka_std"):
        base = res[key]["clean"]["mean"]
        res[key]["retention_vs_clean"] = {
            v: float(res[key][v]["mean"] / base) if base > 0 else 0.0
            for v in ("clean", "perm", "aniso_scale", "rot_rmsnorm")
        }

    res["elapsed_sec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

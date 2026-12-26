"""Pearson correlation after a simple even4 Procrustes alignment.

The previous Pearson score failed on rotation camouflage. This script keeps
the same cached even4 clouds and asks whether a cheap alignment restores it.

Variants
- raw Pearson: no alignment, same-width models only.
- raw orthogonal Procrustes: one rotation per layer, fit on the pooled cloud.
- PCA-8 orthogonal Procrustes: per-probe PCA, then one rotation per layer.
- PCA-8 ALS: per-probe PCA, then the paper orthogonal + diagonal-scale fit.

Pearson is invariant to a global scale, so a scaled Procrustes is omitted.
A rotation-only camouflage, without RMSNorm gains, is scored as a diagnostic.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from exp_pearson_score import (  # noqa: E402
    FEAT4,
    PANEL,
    load_even4,
    mahalanobis_report,
    pauc_mclish,
    pearson,
    roc_curve,
    tpr_at_fpr,
    auc_trapz,
)
from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "pearson_procrustes"
PCA_DIM = 8


def rotation_and_gain(chat: np.ndarray, with_gain: bool) -> np.ndarray:
    dim = chat.shape[-1]
    rng = np.random.default_rng(2026)
    blocks = []
    for _ in range(dim // 64):
        q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        blocks.append(q.astype(np.float32))
    rot = np.block([
        [blocks[i] if i == j else np.zeros((64, 64), dtype=np.float32) for j in range(len(blocks))]
        for i in range(len(blocks))
    ])
    rotated = chat @ rot
    if not with_gain:
        return rotated
    gamma = np.exp(rng.uniform(-2.5, 2.5, size=(dim,))).astype(np.float32)
    return rotated * gamma


def fit_ortho(suspect: np.ndarray, victim: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    suspect_mean = suspect.mean(axis=0)
    victim_mean = victim.mean(axis=0)
    rotation, _ = orthogonal_procrustes(suspect - suspect_mean, victim - victim_mean)
    return rotation.astype(np.float64), suspect_mean, victim_mean


def apply_ortho(
    samples: np.ndarray,
    rotation: np.ndarray,
    suspect_mean: np.ndarray,
    victim_mean: np.ndarray,
) -> np.ndarray:
    return (samples - suspect_mean) @ rotation + victim_mean


def raw_probe_pearson(victim: np.ndarray, suspect: np.ndarray) -> list[float]:
    scores = []
    for p in range(victim.shape[0]):
        for k in range(victim.shape[1]):
            scores.append(pearson(victim[p, k], suspect[p, k]))
    return scores


def aligned_raw_pearson(victim: np.ndarray, suspect: np.ndarray) -> list[float]:
    n_layers = victim.shape[2]
    aligned = np.empty_like(suspect, dtype=np.float64)
    for layer in range(n_layers):
        vic = victim[:, :, layer].reshape(-1, victim.shape[-1]).astype(np.float64)
        sus = suspect[:, :, layer].reshape(-1, suspect.shape[-1]).astype(np.float64)
        rotation, sus_mean, vic_mean = fit_ortho(sus, vic)
        mapped = apply_ortho(
            suspect[:, :, layer].astype(np.float64), rotation, sus_mean, vic_mean
        )
        aligned[:, :, layer] = mapped
    return raw_probe_pearson(victim.astype(np.float64), aligned)


def pca_probe_scores(victim: np.ndarray, suspect: np.ndarray) -> dict[str, list[float]]:
    ortho, als = [], []
    for p in range(victim.shape[0]):
        for k in range(victim.shape[1]):
            projected = project_sequences(suspect[p, k], victim[p, k], PCA_DIM)
            ortho_layers = []
            als_layers = []
            for layer in range(projected.victim.shape[0]):
                vic = projected.victim[layer]
                sus = projected.suspect[layer]
                rotation, sus_mean, vic_mean = fit_ortho(sus, vic)
                ortho_layers.append(apply_ortho(sus, rotation, sus_mean, vic_mean))
                als_layers.append(fit_step_alignment(sus, vic).transform(sus))
            ortho.append(pearson(projected.victim, np.stack(ortho_layers, 0)))
            als.append(pearson(projected.victim, np.stack(als_layers, 0)))
    return {"pca_ortho": ortho, "pca_als": als}


def pack(scores: list[float] | None) -> dict:
    if scores is None:
        return {"scores": None, "mean": None}
    return {"scores": scores, "mean": float(np.mean(scores))}


def summarize(name: str, rows: list[dict], key: str) -> dict:
    pos = [r for r in rows if r["role"] == "positive" and r.get(key) is not None]
    neg = [r for r in rows if r["role"] == "negative" and r.get(key) is not None]
    pos_probe = np.concatenate([np.asarray(r[key]) for r in pos])
    neg_probe = np.concatenate([np.asarray(r[key]) for r in neg])
    fpr, tpr = roc_curve(pos_probe, neg_probe)
    model_pos = np.asarray([r[key + "_mean"] for r in pos])
    model_neg = np.asarray([r[key + "_mean"] for r in neg])
    mfpr, mtpr = roc_curve(model_pos, model_neg)
    md = mahalanobis_report(
        [np.asarray(r[key]) for r in pos],
        [np.asarray(r[key]) for r in neg],
    )
    return {
        "score": name,
        "n_positive_models": len(pos),
        "n_negative_models": len(neg),
        "probe_auc": auc_trapz(fpr, tpr),
        "probe_pauc": pauc_mclish(fpr, tpr),
        "probe_tpr_at_1pct_fpr": tpr_at_fpr(fpr, tpr, 0.01),
        "model_auc": auc_trapz(mfpr, mtpr),
        "model_tpr_at_1pct_fpr": tpr_at_fpr(mfpr, mtpr, 0.01),
        "positive_mean": float(model_pos.mean()),
        "negative_mean": float(model_neg.mean()),
        "positive_min": float(model_pos.min()),
        "negative_max": float(model_neg.max()),
        "margin": float(model_pos.min() - model_neg.max()),
        "mahalanobis": md,
    }


def score_model(victim: np.ndarray, suspect: np.ndarray) -> dict:
    same_width = victim.shape[-1] == suspect.shape[-1]
    out: dict = {"same_width": same_width}
    if same_width:
        raw = raw_probe_pearson(victim, suspect)
        raw_ortho = aligned_raw_pearson(victim, suspect)
        out["pearson"] = raw
        out["pearson_mean"] = float(np.mean(raw))
        out["raw_ortho"] = raw_ortho
        out["raw_ortho_mean"] = float(np.mean(raw_ortho))
    else:
        out["pearson"] = None
        out["pearson_mean"] = None
        out["raw_ortho"] = None
        out["raw_ortho_mean"] = None
        out["reason"] = "hidden width differs"
    pca = pca_probe_scores(victim, suspect)
    out["pca_ortho"] = pca["pca_ortho"]
    out["pca_ortho_mean"] = float(np.mean(pca["pca_ortho"]))
    out["pca_als"] = pca["pca_als"]
    out["pca_als_mean"] = float(np.mean(pca["pca_als"]))
    return out


def slim_row(row: dict) -> dict:
    keys = (
        "name", "role", "path", "same_width", "reason",
        "pearson_mean", "raw_ortho_mean", "pca_ortho_mean", "pca_als_mean",
    )
    return {k: row.get(k) for k in keys}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("load victim", flush=True)
    victim = load_even4(FEAT4 / "main_victim.npz")
    rows = []
    chat = None
    for name, role, path in PANEL:
        print(f"score {name}", flush=True)
        suspect = load_even4(path)
        scored = score_model(victim, suspect)
        row = {"name": name, "role": role, "path": str(path), **scored}
        rows.append(row)
        if name == "chat":
            chat = suspect
        print(
            "  "
            + " ".join(
                f"{k}={row[k + '_mean']}"
                for k in ("pearson", "raw_ortho", "pca_ortho", "pca_als")
            ),
            flush=True,
        )
        del suspect

    print("score rot_only", flush=True)
    rot_only = score_model(victim, rotation_and_gain(chat, with_gain=False))
    rows.append({"name": "rot_only", "role": "diagnostic", "path": "derived from chat", **rot_only})
    print(
        f"  pearson={rot_only['pearson_mean']} raw_ortho={rot_only['raw_ortho_mean']} "
        f"pca_ortho={rot_only['pca_ortho_mean']} pca_als={rot_only['pca_als_mean']}",
        flush=True,
    )

    print("score rot_rmsnorm", flush=True)
    rot = score_model(victim, rotation_and_gain(chat, with_gain=True))
    rows.append({"name": "rot_rmsnorm", "role": "positive", "path": "derived from chat", **rot})
    print(
        f"  pearson={rot['pearson_mean']} raw_ortho={rot['raw_ortho_mean']} "
        f"pca_ortho={rot['pca_ortho_mean']} pca_als={rot['pca_als_mean']}",
        flush=True,
    )

    same_width_rows = [r for r in rows if r.get("same_width")]
    pca_rows = rows
    report = {
        "score_definition": (
            "Pearson correlation after even4 alignment. raw_ortho fits one "
            "orthogonal map per layer on the pooled cloud. pca_ortho and pca_als "
            "first project each probe to 8 PCA dimensions."
        ),
        "models": [slim_row(r) for r in rows],
        "raw_pearson": summarize("pearson", same_width_rows, "pearson"),
        "raw_ortho": summarize("raw_ortho", same_width_rows, "raw_ortho"),
        "pca_ortho_same_width": summarize(
            "pca_ortho",
            [r for r in same_width_rows if r["role"] in ("positive", "negative")],
            "pca_ortho",
        ),
        "pca_als_same_width": summarize(
            "pca_als",
            [r for r in same_width_rows if r["role"] in ("positive", "negative")],
            "pca_als",
        ),
        "pca_ortho_all": summarize("pca_ortho", pca_rows, "pca_ortho"),
        "pca_als_all": summarize("pca_als", pca_rows, "pca_als"),
    }
    # Width-mismatched Qwen is a negative; Sheared stays boundary and is excluded
    # from AUC by role. The all-width summaries include Qwen.
    report["probe_scores"] = {
        row["name"]: {
            "pearson": row.get("pearson"),
            "raw_ortho": row.get("raw_ortho"),
            "pca_ortho": row.get("pca_ortho"),
            "pca_als": row.get("pca_als"),
        }
        for row in rows
    }
    (OUT / "pearson_procrustes_result.json").write_text(json.dumps(report, indent=2))
    slim = {
        k: report[k]
        for k in (
            "raw_pearson",
            "raw_ortho",
            "pca_ortho_same_width",
            "pca_als_same_width",
            "pca_ortho_all",
            "pca_als_all",
        )
    }
    print(json.dumps(slim, indent=2), flush=True)


if __name__ == "__main__":
    main()

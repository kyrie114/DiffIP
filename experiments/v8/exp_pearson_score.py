"""Replace the LLMIP difference score with Pearson correlation and remeasure.

For each prompt and seed, the fingerprint is the even4 perturbation cloud
flattened to one vector. The score is the Pearson correlation between the
victim cloud and the suspect cloud. Higher means more alike.

Also records the residual-cloud Pearson, where each sample is centered by
subtracting the clean row, and a rotation camouflage built from the chat
features. Metrics: ROC AUC, McClish standardized partial AUC on FPR in
[0, 0.1], TPR at FPR <= 1%, and Mahalanobis distance from the negative
score distribution.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "pearson_score"
FEAT4 = Path("/data/lushunxin_data/outputs/diffip/feats_v4")
FEAT_ALL = Path("/data/lushunxin_data/outputs/diffip/feats_v4_all")
FEAT5 = Path("/data/lushunxin_data/outputs/diffip/feats_v5")
FEAT8 = Path("/data/lushunxin_data/outputs/diffip/feats_v8_deepjudge")
EVEN4 = [0, 10, 21, 31]

PANEL = [
    ("sparsegpt", "positive", FEAT4 / "main_neg_pruned_sparsegpt.npz"),
    ("wanda", "positive", FEAT4 / "main_neg_pruned_wanda.npz"),
    ("gblm", "positive", FEAT4 / "main_neg_pruned_gblm.npz"),
    ("chat", "positive", FEAT4 / "main_fine_tune.npz"),
    ("vicuna", "positive", FEAT4 / "main_pos_vicuna.npz"),
    ("drop4", "positive", FEAT4 / "main_prune_dpoff.npz"),
    ("int4", "positive", FEAT5 / "sota_baseA_quant_int4.npz"),
    ("int8", "positive", FEAT5 / "sota_baseA_quant_int8.npz"),
    ("wizardmath", "positive", FEAT4 / "main_cpt_wizardmath.npz"),
    ("chinese", "positive", FEAT4 / "main_derivative_cn.npz"),
    ("codellama", "positive", FEAT4 / "main_cpt_codellama.npz"),
    ("llemma", "positive", FEAT4 / "main_cpt_llemma.npz"),
    ("fusellm", "positive", FEAT8 / "feats_FuseLLM-7B.npz"),
    ("abel", "boundary", FEAT8 / "feats_Abel-7B-002.npz"),
    ("sheared_2_7b", "boundary", FEAT4 / "main_pos_sheared_2_7b.npz"),
    ("qwen25", "negative", FEAT4 / "main_neg_qwen2_5_7b.npz"),
    ("llama3", "negative", FEAT4 / "main_neg_llama3_8b.npz"),
    ("llama1", "negative", FEAT_ALL / "main_neg_llama1_7b.npz"),
    ("mpt", "negative", FEAT_ALL / "main_neg_mpt_7b.npz"),
    ("baichuan", "negative", FEAT_ALL / "main_neg_baichuan_7b.npz"),
    ("openllama", "negative", FEAT5 / "sota_unrel_openllama_7b.npz"),
]


def load_even4(path: Path) -> np.ndarray:
    pert = np.load(path)["pert"]
    if pert.shape[2] == 4:
        return pert
    return pert[:, :, EVEN4, :, :]


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    den = np.linalg.norm(x) * np.linalg.norm(y)
    if den < 1e-12:
        return 0.0
    return float(np.dot(x, y) / den)


def probe_scores(victim: np.ndarray, suspect: np.ndarray) -> dict:
    if victim.shape[-1] != suspect.shape[-1]:
        return {"pearson": None, "pearson_residual": None, "reason": "hidden width differs"}
    full, resid = [], []
    for p in range(victim.shape[0]):
        for k in range(victim.shape[1]):
            v = victim[p, k]
            s = suspect[p, k]
            full.append(pearson(v, s))
            resid.append(pearson(v[:, 1:] - v[:, :1], s[:, 1:] - s[:, :1]))
    return {
        "pearson": full,
        "pearson_residual": resid,
        "pearson_mean": float(np.mean(full)),
        "pearson_residual_mean": float(np.mean(resid)),
    }


def roc_curve(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores, kind="mergesort")
    labels = labels[order]
    tps = np.cumsum(labels)
    fps = np.cumsum(1 - labels)
    tpr = np.concatenate([[0.0], tps / max(len(pos), 1)])
    fpr = np.concatenate([[0.0], fps / max(len(neg), 1)])
    return fpr, tpr


def auc_trapz(fpr: np.ndarray, tpr: np.ndarray) -> float:
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))


def pauc_mclish(fpr: np.ndarray, tpr: np.ndarray, max_fpr: float = 0.1) -> dict:
    # Integrate TPR over FPR in [0, max_fpr], then McClish-standardize to [0.5, 1]
    # when the partial curve is at least chance. Values below chance stay raw-scaled.
    xs = [0.0]
    ys = [0.0]
    for f, t in zip(fpr, tpr):
        if f <= max_fpr:
            xs.append(float(f))
            ys.append(float(t))
        else:
            if xs[-1] < max_fpr and f > xs[-1]:
                frac = (max_fpr - xs[-1]) / (f - xs[-1])
                ys.append(ys[-1] + frac * (float(t) - ys[-1]))
                xs.append(max_fpr)
            break
    if xs[-1] < max_fpr:
        xs.append(max_fpr)
        ys.append(ys[-1])
    xs_a = np.asarray(xs, dtype=np.float64)
    ys_a = np.asarray(ys, dtype=np.float64)
    raw = float(np.sum((xs_a[1:] - xs_a[:-1]) * (ys_a[1:] + ys_a[:-1]) * 0.5))
    chance = 0.5 * max_fpr * max_fpr
    perfect = max_fpr
    standardized = 0.5 * (1.0 + (raw - chance) / (perfect - chance))
    return {"pauc_raw": raw, "pauc_standardized": float(standardized), "max_fpr": max_fpr}


def tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, target: float = 0.01) -> float:
    ok = np.where(fpr <= target)[0]
    if len(ok) == 0:
        return 0.0
    return float(tpr[ok[-1]])


def mahalanobis_report(pos_vecs: list[np.ndarray], neg_vecs: list[np.ndarray]) -> dict:
    neg = np.stack(neg_vecs, 0)
    pos = np.stack(pos_vecs, 0)
    mu = neg.mean(axis=0)
    # Diagonal covariance with a ridge: 96 probes and only a handful of negatives.
    var = neg.var(axis=0) + 1e-6
    def md(vec):
        delta = vec - mu
        return float(np.sqrt(np.sum(delta * delta / var)))
    pos_md = [md(v) for v in pos]
    neg_md = [md(v) for v in neg]
    return {
        "positive_md": pos_md,
        "negative_md": neg_md,
        "positive_md_mean": float(np.mean(pos_md)),
        "negative_md_mean": float(np.mean(neg_md)),
        "md_gap": float(np.mean(pos_md) - np.mean(neg_md)),
        "covariance": "diagonal, ridge 1e-6, fit on negative models only",
    }


def rotation_features(chat: np.ndarray) -> np.ndarray:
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
    gamma = np.exp(rng.uniform(-2.5, 2.5, size=(dim,))).astype(np.float32)
    return (chat @ rot) * gamma


def summarize(name: str, rows: list[dict], key: str) -> dict:
    pos = [r for r in rows if r["role"] == "positive" and r[key] is not None]
    neg = [r for r in rows if r["role"] == "negative" and r[key] is not None]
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
        "model_pauc": pauc_mclish(mfpr, mtpr),
        "model_tpr_at_1pct_fpr": tpr_at_fpr(mfpr, mtpr, 0.01),
        "positive_mean": float(model_pos.mean()),
        "negative_mean": float(model_neg.mean()),
        "positive_min": float(model_pos.min()),
        "negative_max": float(model_neg.max()),
        "margin": float(model_pos.min() - model_neg.max()),
        "mahalanobis": md,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("load victim", flush=True)
    victim = load_even4(FEAT4 / "main_victim.npz")
    rows = []
    chat = None
    for name, role, path in PANEL:
        print(f"score {name}", flush=True)
        suspect = load_even4(path)
        scored = probe_scores(victim, suspect)
        row = {"name": name, "role": role, "path": str(path), **scored}
        rows.append(row)
        if name == "chat":
            chat = suspect
        if row["pearson"] is None:
            print(f"  skipped: {row['reason']}", flush=True)
        else:
            print(
                f"  pearson={row['pearson_mean']} residual={row['pearson_residual_mean']}",
                flush=True,
            )
        del suspect

    print("score rot_rmsnorm", flush=True)
    rot = probe_scores(victim, rotation_features(chat))
    rows.append({"name": "rot_rmsnorm", "role": "positive", "path": "derived from chat", **rot})

    report = {
        "score_definition": (
            "Pearson correlation between victim and suspect even4 perturbation clouds. "
            "Primary score is the full-cloud correlation. Residual correlation subtracts "
            "the clean row before correlating."
        ),
        "pauc_definition": "McClish standardized partial AUC for FPR in [0, 0.1]",
        "models": [
            {k: v for k, v in row.items() if k not in ("pearson", "pearson_residual")}
            | {
                "pearson_mean": row.get("pearson_mean"),
                "pearson_residual_mean": row.get("pearson_residual_mean"),
                "reason": row.get("reason"),
                "pearson_probe_std": None if row["pearson"] is None else float(np.std(row["pearson"])),
                "residual_probe_std": None if row["pearson_residual"] is None else float(np.std(row["pearson_residual"])),
            }
            for row in rows
        ],
        "full_cloud": summarize("pearson", rows, "pearson"),
        "residual": summarize("pearson_residual", rows, "pearson_residual"),
    }
    # Keep probe vectors for audit, but they are small.
    report["probe_scores"] = {
        row["name"]: {"pearson": row["pearson"], "pearson_residual": row["pearson_residual"]}
        for row in rows
    }
    (OUT / "pearson_score_result.json").write_text(json.dumps(report, indent=2))
    slim = {k: report[k] for k in ("full_cloud", "residual")}
    print(json.dumps(slim, indent=2))


if __name__ == "__main__":
    main()

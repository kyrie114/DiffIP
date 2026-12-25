"""Rough Step 3 vote. Not the 24-control protocol.

Negatives are the four already-scored unrelated models. Threshold for each
metric is the smallest negative distance: a model votes copy only when it is
strictly closer than every negative on that metric. Rotation camouflage is the
stored chat features after the same block rotation and gamma scaling used in
the camouflage test. Its output distribution is treated as unchanged, so d_JSD
is copied from chat.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step0_score import (  # noqa: E402
    FEAT4,
    PANEL,
    d_flip_aligned_pair,
    d_flip_pair,
    d_geo_pair,
    load_pert,
)

OUT = Path(__file__).resolve().parent / "results" / "step3_rough"
STEP0 = Path(__file__).resolve().parent / "results" / "step0" / "step0_distances.json"


def rotation_features(chat: np.ndarray) -> np.ndarray:
    dim = chat.shape[-1]
    rng = np.random.default_rng(2026)
    blocks = []
    for _ in range(dim // 64):
        q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        blocks.append(q.astype(np.float32))
    rot = np.block([
        [blocks[i] if i == j else np.zeros((64, 64), dtype=np.float32)
         for j in range(len(blocks))]
        for i in range(len(blocks))
    ])
    gamma = np.exp(rng.uniform(-2.5, 2.5, size=(dim,))).astype(np.float32)
    return (chat @ rot) * gamma


def auc_vote(pos: list[float], neg: list[float]) -> float:
    # Higher vote fraction means more copy-like.
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def evaluate_vote(
    rows: dict[str, dict],
    positives: list[str],
    negatives: list[str],
    metrics: list[str],
) -> dict:
    tau = {}
    for metric in metrics:
        vals = [rows[n][metric] for n in negatives if rows[n].get(metric) is not None]
        tau[metric] = min(vals)

    decided = []
    for name in positives + negatives:
        row = rows[name]
        votes = {}
        for metric in metrics:
            val = row.get(metric)
            votes[metric] = bool(val is not None and val < tau[metric])
        n_vote = sum(votes.values())
        decided.append({
            "name": name,
            "role": "positive" if name in positives else "negative",
            "votes": votes,
            "p_copy": n_vote / float(len(metrics)),
            "call_copy": n_vote / float(len(metrics)) > 0.5,
            "d_geo": row.get("d_geo"),
            "d_flip": row.get("d_flip"),
            "d_flip_aligned": row.get("d_flip_aligned"),
            "d_JSD": row.get("d_JSD"),
        })

    pos_calls = [d for d in decided if d["role"] == "positive"]
    neg_calls = [d for d in decided if d["role"] == "negative"]
    auc = auc_vote([d["p_copy"] for d in pos_calls], [d["p_copy"] for d in neg_calls])
    # 1% FPR is not estimable on 4 negatives; report whether any negative is called copy.
    caught = {d["name"]: d["call_copy"] for d in pos_calls}
    fp = [d["name"] for d in neg_calls if d["call_copy"]]

    margins = {}
    for metric in metrics:
        pos_vals = [rows[n][metric] for n in positives if rows[n].get(metric) is not None]
        neg_vals = [rows[n][metric] for n in negatives if rows[n].get(metric) is not None]
        margins[metric] = {
            "tau": tau[metric],
            "max_positive": max(pos_vals),
            "min_negative": min(neg_vals),
            "margin": min(neg_vals) - max(pos_vals),
        }

    return {
        "metrics": list(metrics),
        "tau": tau,
        "decisions": decided,
        "auc_vote": auc,
        "positive_called_copy": caught,
        "negative_false_copy": fp,
        "margins": margins,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    step0 = json.loads(STEP0.read_text())
    rows = {r["name"]: dict(r) for r in step0["rows"]}

    print("score rotation", flush=True)
    vic = load_pert(FEAT4 / "main_victim.npz")
    chat = load_pert(FEAT4 / "main_fine_tune.npz")
    rot = rotation_features(chat)
    geo, snorm, _ = d_geo_pair(rot, vic)
    flip = d_flip_pair(rot, vic)
    flip_aligned = d_flip_aligned_pair(rot, vic)
    rows["rot_rmsnorm"] = {
        "name": "rot_rmsnorm",
        "role": "positive",
        "d_geo": geo,
        "S_norm": snorm,
        "d_flip": flip,
        "d_flip_aligned": flip_aligned,
        "d_JSD": rows["fine_tune"]["d_JSD"],
        "note": "d_JSD reused from chat; the disguise is output-preserving",
    }
    print(json.dumps(rows["rot_rmsnorm"]), flush=True)

    positives = ["codellama", "llemma", "rot_rmsnorm", "fusellm", "abel", "fine_tune"]
    negatives = ["llama3", "llama1", "mpt", "qwen25"]

    # Backfill d_flip_aligned from stored feature caches when reading a legacy
    # step0_distances.json that predates d_flip_aligned (handles D_sus != D_vic).
    feat_by_name = {name: feat for name, _role, feat, _stem, _dim in PANEL}
    for name in positives + negatives:
        row = rows[name]
        if row.get("d_flip_aligned") is None and name in feat_by_name:
            feat_path = feat_by_name[name]
            if feat_path.exists():
                row["d_flip_aligned"] = d_flip_aligned_pair(load_pert(feat_path), vic)

    legacy = evaluate_vote(rows, positives, negatives, ["d_geo", "d_flip", "d_JSD"])

    aligned_vote = None
    if all(rows[n].get("d_flip_aligned") is not None for n in positives + negatives):
        aligned_vote = evaluate_vote(
            rows, positives, negatives, ["d_geo", "d_flip_aligned", "d_JSD"]
        )

    payload = {
        "protocol": "rough stand-in: 4 existing negatives, tau = min negative distance, copy iff votes/3 > 0.5",
        "tau": legacy["tau"],
        "decisions": legacy["decisions"],
        "auc_vote": legacy["auc_vote"],
        "positive_called_copy": legacy["positive_called_copy"],
        "negative_false_copy": legacy["negative_false_copy"],
        "margins": legacy["margins"],
        "aligned_vote": aligned_vote,
        "original_margin_reference": [0.01, 0.015],
    }
    (OUT / "step3_rough.json").write_text(json.dumps(payload, indent=2))
    summary = {
        "auc_vote": legacy["auc_vote"],
        "caught": legacy["positive_called_copy"],
        "false_copy": legacy["negative_false_copy"],
        "margins": legacy["margins"],
    }
    if aligned_vote is not None:
        summary["aligned_vote"] = {
            "auc_vote": aligned_vote["auc_vote"],
            "caught": aligned_vote["positive_called_copy"],
            "false_copy": aligned_vote["negative_false_copy"],
            "margins": aligned_vote["margins"],
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

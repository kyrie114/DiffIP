#!/usr/bin/env python3
"""Rescore FuseLLM against Llama-2 with the paper ALS / 1-R^2 protocol.

Frozen v5 reported S_norm=0.3767. Current v8 caches previously produced 0.765
under a different diagnostic. This script scores every available FuseLLM cache
against the paper victim with suite_sota.score_ours_pair(_normalized).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
V5 = ROOT / "experiments" / "v5"
sys.path[:0] = [str(V5), str(ROOT / "src"), str(ROOT / "experiments" / "v4")]

import suite_sota as S  # noqa: E402

OUT = V5 / "sota_scores" / "exp_fusellm_rescore_result.json"
DATA = Path("/data/lushunxin_data/outputs/diffip")

VICTIMS = {
    "v8_panel_llama2": DATA / "feats_v8_panel" / "Llama-2-7b-hf.npz",
    "v4_main_victim": ROOT / "experiments" / "v4" / "feats" / "main_victim.npz",
}
SUSPECTS = {
    "v8_panel_fusellm": DATA / "feats_v8_panel" / "FuseLLM-7B.npz",
    "v8_deepjudge_fusellm": DATA / "feats_v8_deepjudge" / "feats_FuseLLM-7B.npz",
}


def load_pert(path: Path) -> np.ndarray:
    z = np.load(path)
    arr = np.asarray(z["pert"], dtype=np.float32)
    z.close()
    return arr


def score_pair(sus: np.ndarray, vic: np.ndarray) -> dict:
    raw, raw_sec = S.score_ours_pair(sus, vic, 8)
    norm, nmse, vic_vars, norm_sec = S.score_ours_pair_normalized(sus, vic, 8)
    return {
        "raw_mean": float(raw.mean()),
        "raw_std": float(raw.std()),
        "norm_mean": float(norm.mean()),
        "norm_std": float(norm.std()),
        "seed_means_raw": [float(raw[:, k].mean()) for k in range(raw.shape[1])],
        "seed_means_norm": [float(norm[:, k].mean()) for k in range(norm.shape[1])],
        "nmse_layer_mean": [float(nmse[:, :, i].mean()) for i in range(nmse.shape[2])],
        "online_sec_raw": float(raw_sec),
        "online_sec_norm": float(norm_sec),
        "shape": list(sus.shape),
    }


def main() -> None:
    victims = {k: load_pert(p) for k, p in VICTIMS.items() if p.exists()}
    suspects = {k: load_pert(p) for k, p in SUSPECTS.items() if p.exists()}
    rows = []
    for s_name, sus in suspects.items():
        for v_name, vic in victims.items():
            rec = score_pair(sus, vic)
            rec["suspect"] = s_name
            rec["victim"] = v_name
            rec["suspect_path"] = str(SUSPECTS[s_name])
            rec["victim_path"] = str(VICTIMS[v_name])
            rows.append(rec)
            print(
                f"{s_name} vs {v_name}: raw={rec['raw_mean']:.4f} "
                f"norm={rec['norm_mean']:.4f}",
                flush=True,
            )
    frozen = json.loads((V5 / "sota_scores" / "p0_expanded_pool_result.json").read_text())
    out = {
        "protocol": "even4 PCA-8 ALS, N=128, paper S and S_norm",
        "frozen_v5_norm_mean": frozen["ours"]["pos_fusellm_7b"]["norm_mean"],
        "frozen_v5_raw_mean": frozen["ours"]["pos_fusellm_7b"]["raw_mean"],
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

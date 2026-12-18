"""Displacement-alignment diagnostic.

Sample 0 of each probe block is the clean sentence. Full-state alignment
mixes that shared direction into the score. This script aligns only the
displacement of the perturbed samples from the clean sample, then records
per-block alignment quality against every other model.

Writes compact projections to disp_cache/ and a score json. Does not touch
paper sources or the EAPT result files.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import wilcoxon

H = Path(__file__).resolve().parent
ROOT = H.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmip.stats.eapt import fvu_profile, pca_project_full  # noqa: E402

FEATS = Path("/data/lushunxin_data/outputs/diffip/feats_v6")
KEYS = [
    "M0_victim",
    "M1_chat",
    "M2_chinese",
    "M3_codellama",
    "M4_sheared_2_7b",
    "M5_llama1_7b",
    "M6_qwen2_5_7b",
    "M7_llama3_8b",
    "M8_mpt_7b",
]
D = 8
FAR = ["M6_qwen2_5_7b", "M7_llama3_8b", "M8_mpt_7b"]
POS = ["M1_chat", "M2_chinese", "M3_codellama", "M4_sheared_2_7b"]
VICTIM = "M0_victim"


def project_variant(variant: str) -> Path:
    out_dir = H / "disp_cache" / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in KEYS:
        dest = out_dir / f"{key}.npy"
        if dest.exists():
            print(f"[disp] cache {variant}/{key}", flush=True)
            continue
        t0 = time.perf_counter()
        with np.load(FEATS / variant / f"{key}.npz") as data:
            pert = np.asarray(data["pert"])
        prompts, seeds, layers, samples, _ = pert.shape
        out = np.empty((prompts, seeds, layers, samples - 1, D), dtype=np.float32)
        energy = np.empty((prompts, seeds), dtype=np.float64)
        for p in range(prompts):
            for s in range(seeds):
                block = np.asarray(pert[p, s], dtype=np.float64)
                disp = block[:, 1:] - block[:, :1]
                energy[p, s] = float(
                    np.mean(np.linalg.norm(disp, axis=-1))
                    / max(np.mean(np.linalg.norm(block, axis=-1)), 1e-12)
                )
                out[p, s] = pca_project_full(disp, d=D).astype(np.float32)
        np.save(dest, out)
        meta = dest.with_suffix(".energy.npy")
        np.save(meta, energy)
        print(
            f"[disp] {variant}/{key} shape={tuple(out.shape)} "
            f"rel_disp={float(energy.mean()):.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        del pert
    return out_dir


def _quality_scaled(sus: np.ndarray, vic: np.ndarray) -> float:
    return float(np.exp(-np.mean(fvu_profile(sus, vic))))


def _quality_unscaled(sus: np.ndarray, vic: np.ndarray) -> float:
    layers = sus.shape[0]
    fvu = np.empty(layers, dtype=np.float64)
    for layer in range(layers):
        x = sus[layer] - sus[layer].mean(axis=0, keepdims=True)
        y = vic[layer] - vic[layer].mean(axis=0, keepdims=True)
        rotation, _ = orthogonal_procrustes(x, y)
        resid = x @ rotation - y
        dist = float(np.mean(np.sum(resid * resid, axis=1)))
        vvar = float(np.mean(np.sum(y * y, axis=1)))
        fvu[layer] = float(np.clip(dist / max(vvar, 1e-12), 0.0, 1.0))
    return float(np.exp(-np.mean(fvu)))


def score_variant(variant: str, kind: str) -> dict:
    cache = H / "disp_cache" / variant
    z = {key: np.load(cache / f"{key}.npy") for key in KEYS}
    prompts, seeds = z[VICTIM].shape[:2]
    qualities: dict[str, dict[str, list[float]]] = {a: {} for a in KEYS}
    t0 = time.perf_counter()
    fn = _quality_scaled if kind == "scaled" else _quality_unscaled
    for sus in KEYS:
        for vic in KEYS:
            if sus == vic:
                continue
            vals = np.empty((prompts, seeds), dtype=np.float64)
            for p in range(prompts):
                for s in range(seeds):
                    vals[p, s] = fn(z[sus][p, s], z[vic][p, s])
            qualities[sus][vic] = vals.reshape(-1).tolist()
            print(
                f"[score {kind}] {sus} vs {vic} mean={float(vals.mean()):.4f}",
                flush=True,
            )
    print(f"[score {kind}] done in {time.perf_counter() - t0:.1f}s", flush=True)
    return qualities


def _wilcoxon_greater(delta: np.ndarray) -> dict:
    delta = np.asarray(delta, dtype=np.float64)
    nonzero = delta[delta != 0]
    if nonzero.size < 10:
        return {"p": None, "stat": None, "n": int(nonzero.size)}
    result = wilcoxon(nonzero, alternative="greater", zero_method="wilcox")
    return {
        "p": float(result.pvalue),
        "stat": float(result.statistic),
        "n": int(nonzero.size),
        "median": float(np.median(delta)),
        "mean": float(np.mean(delta)),
        "frac_pos": float(np.mean(delta > 0)),
    }


def summarize(qualities: dict) -> dict:
    rows = []
    for sus in POS + ["M5_llama1_7b"] + FAR:
        q_v = np.asarray(qualities[sus][VICTIM], dtype=np.float64)
        alts = [k for k in FAR if k != sus]
        q_alt = np.stack([np.asarray(qualities[sus][a]) for a in alts], axis=0)
        delta = q_v - q_alt.max(axis=0)
        # also: victim versus llama1 as an alternative, when the suspect is not llama1
        extra = {}
        if sus != "M5_llama1_7b" and "M5_llama1_7b" in qualities[sus]:
            delta_l1 = q_v - np.maximum(
                q_alt.max(axis=0), np.asarray(qualities[sus]["M5_llama1_7b"])
            )
            extra["with_llama1_in_alts"] = _wilcoxon_greater(delta_l1)
        rows.append(
            {
                "suspect": sus,
                "mean_vs_victim": float(q_v.mean()),
                "mean_vs_farthest_alt": float(q_alt.max(axis=0).mean()),
                "far_alts": alts,
                "far_only": _wilcoxon_greater(delta),
                **extra,
            }
        )
    return {"rows": rows}


def main() -> None:
    variant = sys.argv[1] if len(sys.argv) > 1 else "brd_raw_0.05"
    project_variant(variant)
    payload = {}
    for kind in ("scaled", "unscaled"):
        qualities = score_variant(variant, kind)
        payload[kind] = {"summary": summarize(qualities)}
        # keep victim-column means only in the json; full matrices are large but fine
        payload[kind]["vs_victim"] = {
            sus: qualities[sus][VICTIM] for sus in KEYS if sus != VICTIM
        }
    out = H / "results" / f"disp_diag_{variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[disp] wrote {out}", flush=True)
    for kind in ("scaled", "unscaled"):
        print(f"\n== {kind} ==")
        for row in payload[kind]["summary"]["rows"]:
            far = row["far_only"]
            print(
                f"{row['suspect']:18} qV={row['mean_vs_victim']:.4f} "
                f"qAlt={row['mean_vs_farthest_alt']:.4f} "
                f"p={far['p']} med={far.get('median')} frac={far.get('frac_pos')}"
            )


if __name__ == "__main__":
    main()

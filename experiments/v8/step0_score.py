"""Step 0: three independent distances, no weighted composite.

d_geo          : mean victim-variance-normalized ALS residual (the existing geometry).
                 Also stores S_norm = exp(-d_geo) so the old 0.376-0.380 floor is visible.
d_flip         : legacy raw sign-flip inconsistency of paired displacements h_j - h_0.
d_flip_aligned : PCA + Procrustes-aligned sign-flip inconsistency of h_j - h_0
                 (rotation-tolerant and width-agnostic when D_sus != D_vic).
d_JSD          : mean Jensen-Shannon divergence of last-token distributions on the
                 32 probe prompts, after aligning vocabularies by token string.

Each model gets one scalar per metric. Nothing is averaged across metrics.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "v4")]

from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402
from llmip.core.scoring import aligned_flip_distance  # noqa: E402

FEAT4 = Path("/data/lushunxin_data/outputs/diffip/feats_v4")
FEAT_ALL = Path("/data/lushunxin_data/outputs/diffip/feats_v4_all")
NEW = Path("/data/lushunxin_data/outputs/diffip/feats_v8_deepjudge")
OUT = Path(__file__).resolve().parent / "results" / "step0"
EVEN4 = [0, 10, 21, 31]

# role, feature path, logit file stem, hidden width
PANEL = [
    ("victim", "anchor", FEAT4 / "main_victim.npz", "Llama-2-7b-hf", 4096),
    ("fine_tune", "positive", FEAT4 / "main_fine_tune.npz", "Llama-2-7b-chat-hf", 4096),
    ("codellama", "positive", FEAT4 / "main_cpt_codellama.npz", "CodeLlama-7b-hf", 4096),
    ("llemma", "positive", FEAT4 / "main_cpt_llemma.npz", "llemma_7b", 4096),
    ("fusellm", "hard_positive", NEW / "feats_FuseLLM-7B.npz", "FuseLLM-7B", 4096),
    ("abel", "hard_positive", NEW / "feats_Abel-7B-002.npz", "Abel-7B-002", 4096),
    ("llama3", "negative", FEAT4 / "main_neg_llama3_8b.npz", "Meta-Llama-3-8B", 4096),
    ("llama1", "negative", FEAT_ALL / "main_neg_llama1_7b.npz", "llama-7b-hf", 4096),
    ("mpt", "negative", FEAT_ALL / "main_neg_mpt_7b.npz", "mpt-7b", 4096),
    ("qwen25", "negative", FEAT4 / "main_neg_qwen2_5_7b.npz", "Qwen2.5-7B", 3584),
]


def load_pert(path: Path) -> np.ndarray:
    z = np.load(path)
    pert = z["pert"]
    if pert.shape[2] == 4:
        return pert
    if pert.shape[2] > 4:
        return pert[:, :, EVEN4, :, :]
    raise RuntimeError(f"{path} has unexpected layer axis {pert.shape}")


def d_geo_pair(sus: np.ndarray, vic: np.ndarray) -> tuple[float, float, list[float]]:
    """Return mean nmse, mean S_norm, and per-probe S_norm."""
    nmses = []
    sims = []
    for p in range(sus.shape[0]):
        for k in range(sus.shape[1]):
            pr = project_sequences(sus[p, k], vic[p, k], 8)
            layer = []
            for i in range(sus.shape[2]):
                dist = float(fit_step_alignment(pr.suspect[i], pr.victim[i]).distance)
                y = pr.victim[i]
                yc = y - y.mean(axis=0, keepdims=True)
                vvar = float(np.mean(np.sum(yc * yc, axis=1)))
                layer.append(float(np.clip(dist / max(vvar, 1e-12), 0.0, 1.0)))
            nmse = float(np.mean(layer))
            nmses.append(nmse)
            sims.append(math.exp(-nmse))
    return float(np.mean(nmses)), float(np.mean(sims)), sims


def d_flip_pair(sus: np.ndarray, vic: np.ndarray) -> float | None:
    if sus.shape[-1] != vic.shape[-1]:
        return None
    # Paired displacement signs, samples 1..127 against the clean row.
    dv = vic[:, :, :, 1:, :] - vic[:, :, :, :1, :]
    ds = sus[:, :, :, 1:, :] - sus[:, :, :, :1, :]
    mismatch = np.sign(dv) != np.sign(ds)
    return float(mismatch.mean())


def d_flip_aligned_pair(
    sus: np.ndarray, vic: np.ndarray, n_components: int = 8
) -> float:
    """Mean PCA + step-aligned displacement sign-flip rate across (prompt, seed)."""
    vals = []
    for p in range(sus.shape[0]):
        for k in range(sus.shape[1]):
            vals.append(
                aligned_flip_distance(
                    sus[p, k], vic[p, k], n_components=n_components
                )
            )
    return float(np.mean(vals))


def jsd_from_logp(logp: np.ndarray, logq: np.ndarray) -> float:
    p = np.exp(logp.astype(np.float64))
    q = np.exp(logq.astype(np.float64))
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * (np.log(a[mask]) - np.log(b[mask]))))
    # base-2 so the divergence sits in [0, 1]
    return 0.5 * (kl(p, m) + kl(q, m)) / math.log(2)


def align_logp(logp: np.ndarray, tokens: np.ndarray, shared: list[str]) -> np.ndarray:
    index = {str(t): i for i, t in enumerate(tokens)}
    out = np.full(len(shared), -1e30, dtype=np.float64)
    for j, tok in enumerate(shared):
        i = index.get(tok)
        if i is not None and i < logp.shape[0]:
            out[j] = float(logp[i])
    return out


def d_jsd_pair(vic_blob, sus_blob) -> float:
    v_logp, v_tok = vic_blob["logp"], vic_blob["tokens"]
    s_logp, s_tok = sus_blob["logp"], sus_blob["tokens"]
    shared = sorted(set(map(str, v_tok)) & set(map(str, s_tok)))
    if len(shared) < 100:
        raise RuntimeError(f"shared vocab too small: {len(shared)}")
    vals = []
    for p in range(v_logp.shape[0]):
        vals.append(jsd_from_logp(
            align_logp(v_logp[p], v_tok, shared),
            align_logp(s_logp[p], s_tok, shared),
        ))
    return float(np.mean(vals))


def plot_metric(name: str, rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    colors = {"positive": "#1E4E79", "hard_positive": "#D4654A", "negative": "#5C6B7A"}
    for role, marker in (("negative", "o"), ("positive", "s"), ("hard_positive", "D")):
        xs, ys = [], []
        for i, row in enumerate(rows):
            if row["role"] != role or row.get(name) is None:
                continue
            xs.append(row[name])
            ys.append(i)
            ax.scatter(row[name], i, c=colors[role], marker=marker, s=36, zorder=3)
            ax.text(row[name], i + 0.18, row["name"], fontsize=7, ha="center")
    neg = [r[name] for r in rows if r["role"] == "negative" and r.get(name) is not None]
    if neg:
        ax.axvspan(min(neg), max(neg), color="#5C6B7A", alpha=0.12, label="negative band")
    ax.set_xlabel(name)
    ax.set_yticks([])
    ax.set_title(name)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [str(p) for _, _, p, _, _ in PANEL if not p.exists()]
    missing += [str(NEW / f"logits_{stem}.npz") for _, _, _, stem, _ in PANEL
                if not (NEW / f"logits_{stem}.npz").exists()]
    if missing:
        raise SystemExit("missing caches:\n" + "\n".join(missing))

    vic = load_pert(FEAT4 / "main_victim.npz")
    vic_logits = np.load(NEW / "logits_Llama-2-7b-hf.npz")
    rows = []
    for name, role, feat, stem, _dim in PANEL:
        if role == "anchor":
            continue
        print(f"score {name}", flush=True)
        sus = load_pert(feat)
        geo, snorm, sims = d_geo_pair(sus, vic)
        flip = d_flip_pair(sus, vic)
        flip_aligned = d_flip_aligned_pair(sus, vic)
        jsd = d_jsd_pair(vic_logits, np.load(NEW / f"logits_{stem}.npz"))
        row = {
            "name": name,
            "role": role,
            "d_geo": geo,
            "S_norm": snorm,
            "d_flip": flip,
            "d_flip_aligned": flip_aligned,
            "d_JSD": jsd,
            "S_norm_probe_std": float(np.std(sims)),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    bands = {}
    for metric in ("d_geo", "d_flip", "d_flip_aligned", "d_JSD", "S_norm"):
        neg = [r[metric] for r in rows if r["role"] == "negative" and r.get(metric) is not None]
        bands[metric] = {"min": min(neg), "max": max(neg)}

    verdict = {}
    for name in ("fusellm", "abel"):
        row = next(r for r in rows if r["name"] == name)
        left = []
        # Old floor: S_norm outside 0.376-0.380.
        if not (0.376 <= row["S_norm"] <= 0.380):
            left.append("S_norm")
        for metric in ("d_geo", "d_flip", "d_flip_aligned", "d_JSD"):
            val = row.get(metric)
            if val is None:
                continue
            band = bands[metric]
            if val < band["min"] or val > band["max"]:
                left.append(metric)
        verdict[name] = {"left_band_on": left, "outside_old_floor": "S_norm" in left}

    both_leave = all(verdict[n]["left_band_on"] for n in ("fusellm", "abel"))
    payload = {
        "rows": rows,
        "negative_bands": bands,
        "old_floor": [0.376, 0.380],
        "verdict": verdict,
        "step0_pass": both_leave,
        "next": "step3" if both_leave else "step1",
        "note": (
            "A hard positive leaves a metric band when its scalar is outside "
            "the min-max range of the four negative models. step0_pass requires "
            "both FuseLLM and Abel to leave on at least one of d_geo, d_flip, "
            "d_flip_aligned, d_JSD or to leave the old S_norm floor."
        ),
    }
    (OUT / "step0_distances.json").write_text(json.dumps(payload, indent=2))
    for metric in ("d_geo", "d_flip", "d_flip_aligned", "d_JSD", "S_norm"):
        plot_metric(metric, rows, OUT / f"dist_{metric}.png")
    print(json.dumps({"verdict": verdict, "next": payload["next"]}, indent=2))


if __name__ == "__main__":
    main()

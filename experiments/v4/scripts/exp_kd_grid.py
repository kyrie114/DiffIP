"""K x d grid: how probe depth (layer count) and PCA rank affect the ability to
separate derived models from unrelated ones.

Holds everything else fixed so only (K, d) move:
  N = 128 probe samples, sigma = 2e-3, seed sets [123, 1123, 2123], 32 prompts,
  features from feats_all/ (every decoder layer, sliced), PCA random_state = 0,
  the same ALS + exp(-mean_l d_l) score, and the same margin / threshold
  arithmetic as exp_layers.py so numbers line up with the frozen sweeps.

Layer positions come from even_layers(total, K) on each model's own depth.

Writes ONLY to results/exp_kd_grid_result.json. Never touches feats*/, scores*.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool, get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
H = SCRIPTS.parent
for _p in (SCRIPTS, H, H.parent.parent / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import even_layers  # noqa: E402
from score import als  # noqa: E402
from transforms import make_permutation, make_anisotropic_scale  # noqa: E402

FEATS = H / "feats_all"
RESULT = H / "results" / "exp_kd_grid_result.json"

N = 128
K_GRID = [2, 3, 4, 5, 6, 8]
D_GRID = [4, 8, 12, 20, 32]

# Roster. Strong positive = same-base pruned (lineage); SFT cluster = fine_tune
# plus the two feature-space disguises; unrelated = cross-family and siblings.
COLLECTED = ["fine_tune", "neg_pruned_sparsegpt",
             "neg_qwen2_5_7b", "neg_llama3_8b",
             "neg_llama1_7b", "neg_baichuan_7b", "neg_mpt_7b"]
DERIVED = ["rep_perm", "scale"]
SUSPECTS = COLLECTED + DERIVED

STRONG = ["neg_pruned_sparsegpt"]
SFT = ["fine_tune", "rep_perm", "scale"]
POS = STRONG + SFT
# Standard two-direction calibration pair, same as exp_layers.py.
NEG_PAIRS = (("neg_qwen2_5_7b", "neg_llama3_8b"), ("neg_llama3_8b", "neg_qwen2_5_7b"))
# Every unrelated model, for the broader discrimination metrics.
UNRELATED = ["neg_qwen2_5_7b", "neg_llama3_8b", "neg_llama1_7b",
             "neg_baichuan_7b", "neg_mpt_7b"]

MARGIN_GAIN = 0.02
STD_SLACK = 0.01
PASSED_RULE = "held seeds 1&2: strong_tpr>=0.90 and sft_tpr>=0.90 and fpr<=0.10"

ARRAYS: dict = {}


def _load(name):
    return np.load(FEATS / f"main_{name}.npz")["pert"]


def _layer_count(name):
    """Decoder depth for one model. Qwen2.5-7B is 28, the rest of the roster
    is 32, so layer positions must be computed per model — the two sides of a
    pair both get K entries but at different indices, matched by position."""
    return int(np.load(FEATS / f"main_{name}.npz")["total"])


def _derive(base, name):
    if name == "rep_perm":
        perm = make_permutation(base.shape[-1], seed=1).argmax(0).numpy()
        return base[..., perm]
    if name == "scale":
        s = np.diag(make_anisotropic_scale(base.shape[-1], seed=0).numpy())
        return base * s
    raise KeyError(name)


def _job_all_d(job):
    """One job = one (model, prompt, seed, K) slice; it scores every d in
    D_GRID so the layer slice is taken once instead of once per d.

    Must live at module level: `Pool.imap_unordered` pickles the callable, and
    nested functions are not picklable.
    """
    name, pi, ki, k, _d, s_idx, v_idx = job
    sus = ARRAYS[name]
    vic = ARRAYS["victim"]
    s_, v_ = sus[pi, ki, s_idx, :N], vic[pi, ki, v_idx, :N]
    rows = []
    for d in D_GRID:
        _dm, sim, _u = als(s_, v_, d)
        rows.append(dict(pair=name, prompt=pi, seed_set=ki, K=k,
                         dims=d, similarity=sim))
    return rows


def margins(table, names, anchor, k, d, seeds):
    ag = {(r["prompt"], r["seed_set"]): r["similarity"]
          for r in table[anchor] if r["K"] == k and r["dims"] == d}
    out = []
    for name in names:
        for r in table[name]:
            if r["K"] != k or r["dims"] != d:
                continue
            key = (r["prompt"], r["seed_set"])
            if key[1] in seeds:
                out.append(r["similarity"] - ag[key])
    return np.asarray(out, dtype=np.float64)


def auc(pos, neg):
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[order[j + 1]] == allv[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tpr_at_fpr(pos, neg, fpr_target):
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    thresh = float(np.quantile(neg, 1.0 - fpr_target))
    return float(np.mean(pos >= thresh))


def rates(pos, neg, t):
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    return float((pos >= t).mean()), float((neg >= t).mean())


def one_direction(table, anchor, test, k, d):
    """Same arithmetic as exp_layers.direction, plus separation metrics."""
    cal = margins(table, [test], anchor, k, d, {0})
    t = float(cal.max())
    held = {}
    passed = True
    for seed in (1, 2):
        strong_tpr, _ = rates(margins(table, STRONG, anchor, k, d, {seed}),
                              margins(table, [test], anchor, k, d, {seed}), t)
        sft_tpr, _ = rates(margins(table, SFT, anchor, k, d, {seed}),
                           margins(table, [test], anchor, k, d, {seed}), t)
        _, fpr = rates(margins(table, POS, anchor, k, d, {seed}),
                       margins(table, [test], anchor, k, d, {seed}), t)
        held[str(seed)] = {"strong_tpr": strong_tpr, "sft_tpr": sft_tpr, "fpr": fpr}
        if not (strong_tpr >= 0.90 and sft_tpr >= 0.90 and fpr <= 0.10):
            passed = False
    pos_all = margins(table, POS, anchor, k, d, {0, 1, 2})
    neg_all = margins(table, [test], anchor, k, d, {0, 1, 2})
    ft = margins(table, ["fine_tune"], anchor, k, d, {1, 2})
    return {
        "anchor": anchor, "test": test,
        "t": t, "pass": bool(passed), "held": held,
        "auc_deploy": auc(pos_all, neg_all),
        "tpr_at_5fpr": tpr_at_fpr(pos_all, neg_all, 0.05),
        "tpr_at_10fpr": tpr_at_fpr(pos_all, neg_all, 0.10),
        "pos_median": float(np.median(pos_all)),
        "neg_median": float(np.median(neg_all)),
        "separation": float(np.median(pos_all) - np.median(neg_all)),
        "ft_held_median": float(np.median(ft)),
        "ft_held_std": float(np.std(ft)),
    }


def cell_metrics(table, k, d):
    dirs = [one_direction(table, a, b, k, d) for a, b in NEG_PAIRS]

    # Broader discrimination: positives against every unrelated model, all
    # measured as margins over the same fixed unrelated reference so every
    # model is scored on the same footing. Fall back to whatever unrelated is
    # present so a narrowed roster still works.
    present = [u for u in UNRELATED if u in table]
    if len(present) < 2:
        out["broad"] = None
        return out
    ref = "neg_mpt_7b" if "neg_mpt_7b" in present else present[0]
    pos_ref = margins(table, POS, ref, k, d, {0, 1, 2})
    neg_ref = np.concatenate([margins(table, [u], ref, k, d, {0, 1, 2})
                              for u in present if u != ref])

    out = {
        "K": k, "dims": d,
        "layers": {"victim": even_layers(32, k)},
        "pass": all(x["pass"] for x in dirs),
        "margin": float(min(x["ft_held_median"] for x in dirs)),
        "std": float(max(x["ft_held_std"] for x in dirs)),
        "directions": dirs,
        "broad": {
            "auc_vs_all_unrelated": auc(pos_ref, neg_ref),
            "tpr_at_5fpr": tpr_at_fpr(pos_ref, neg_ref, 0.05),
            "tpr_at_10fpr": tpr_at_fpr(pos_ref, neg_ref, 0.10),
            "pos_median": float(np.median(pos_ref)),
            "neg_median": float(np.median(neg_ref)),
            "separation": float(np.median(pos_ref) - np.median(neg_ref)),
            "per_unrelated_auc": {
                u: auc(pos_ref, margins(table, [u], ref, k, d, {0, 1, 2}))
                for u in present if u != ref
            },
        },
    }
    return out


def main():
    print(f"K grid {K_GRID}  d grid {D_GRID}", flush=True)
    print("loading feats_all (8 npz, ~6 GiB each; expect several minutes)...",
          flush=True)
    for name in COLLECTED:
        print(f"  load {name}", flush=True)
        ARRAYS[name] = _load(name)
    print("  load victim", flush=True)
    ARRAYS["victim"] = _load("victim")
    for name in DERIVED:
        print(f"  derive {name}", flush=True)
        ARRAYS[name] = _derive(ARRAYS["fine_tune"], name)
    print(f"loaded {len(ARRAYS)} arrays", flush=True)

    # Per-model depth. Qwen2.5-7B is 28, the rest of the roster is 32; both
    # sides of a pair get K entries but at their own indices, paired by
    # position (same rule as exp_layers.subset_index).
    total = {n: _layer_count(n) for n in COLLECTED}
    total["victim"] = _layer_count("victim")
    for n in DERIVED:
        total[n] = total["fine_tune"]
    print(f"layer depths: {total}", flush=True)

    jobs = []
    for k in K_GRID:
        v_idx = even_layers(total["victim"], k)
        for name in SUSPECTS:
            s_idx = even_layers(total[name], k)
            if len(s_idx) != len(v_idx):
                raise SystemExit(f"{name} K={k}: {len(s_idx)} vs {len(v_idx)}")
            for p in range(32):
                for ki in range(3):
                    jobs.append((name, p, ki, k, D_GRID[0], s_idx, v_idx))
    # One job per (name, prompt, seed, K); every d is scored from the same
    # layer slice so the slice work is not repeated per d.
    print(f"jobs={len(jobs)} (x {len(D_GRID)} dims each)", flush=True)

    per_pair = defaultdict(list)
    nworkers = int(os.environ.get("V4_SCORE_WORKERS", "16"))
    with get_context("fork").Pool(nworkers) as pool:
        for i, rows in enumerate(pool.imap_unordered(_job_all_d, jobs, chunksize=4)):
            for row in rows:
                per_pair[row["pair"]].append(row)
            if (i + 1) % 400 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)}", flush=True)

    table = {n: rows for n, rows in per_pair.items()}
    records = []
    for k in K_GRID:
        for d in D_GRID:
            rec = cell_metrics(table, k, d)
            records.append(rec)
            b = rec["broad"]
            print(f"K={k} d={d:>2}  pass={str(rec['pass']):5} "
                  f"margin={rec['margin']:+.4f} std={rec['std']:.4f}  "
                  f"AUC={b['auc_vs_all_unrelated']:.4f} "
                  f"TPR@5%={b['tpr_at_5fpr']:.3f} TPR@10%={b['tpr_at_10fpr']:.3f} "
                  f"sep={b['separation']:+.4f}", flush=True)

    # Pre-registered comparison against the (K=4, d=8) default cell.
    base = next(r for r in records if r["K"] == 4 and r["dims"] == 8)
    better = [r for r in records
              if not (r["K"] == 4 and r["dims"] == 8)
              and r["margin"] >= base["margin"] + MARGIN_GAIN
              and r["std"] <= base["std"] + STD_SLACK]
    better.sort(key=lambda r: (-r["margin"], r["std"], r["K"] + r["dims"]))
    chosen = better[0] if better else base
    reason = "clear_gain" if better else "gap_not_clear"

    result = {
        "controls": {
            "N": N, "sigma": 2e-3, "seed_sets": [123, 1123, 2123],
            "n_prompts": 32, "pca_random_state": 0,
            "score": "exp(-mean_l d_l), d_l = ALS residual / N on PCA-projected cloud",
            "layer_rule": "even_layers(<model depth>, K), paired by position",
            "pass_rule": PASSED_RULE,
            "features": "feats_all/ (all decoder layers, sliced per K)",
            "positives": POS, "unrelated": UNRELATED,
            "layer_depths": total,
        },
        "k_grid": K_GRID,
        "d_grid": D_GRID,
        "margin_gain": MARGIN_GAIN,
        "std_slack": STD_SLACK,
        "default_cell": {"K": 4, "dims": 8,
                         "margin": base["margin"], "std": base["std"]},
        "chosen_cell": {"K": chosen["K"], "dims": chosen["dims"],
                        "margin": chosen["margin"], "std": chosen["std"],
                        "reason": reason},
        "records": records,
    }
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1, ensure_ascii=False),
                      encoding="utf-8")
    print(f"\nDONE  default K=4 d=8 margin={base['margin']:.4f} std={base['std']:.4f}",
          flush=True)
    print(f"      best clear-gain replacement: K={chosen['K']} d={chosen['dims']} "
          f"({reason}) margin={chosen['margin']:.4f} std={chosen['std']:.4f}",
          flush=True)
    print(f"      wrote {RESULT}", flush=True)


if __name__ == "__main__":
    main()

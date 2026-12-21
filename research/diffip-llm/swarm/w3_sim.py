"""W3: simulate the negative-control-pool + one-sided t LB + alpha*LB + majority-vote rule.

Frozen inputs only (no model forward passes):
  experiments/v5/sota_scores/usable_pool_sim/*.npy      22 models x (32 prompts x 3 seeds) raw ALS similarity
  experiments/v5/sota_scores/p0_boundary_result.json    FuseLLM/Abel + 9 negatives, 4 per-layer raw/norm means
  experiments/v5/sota_scores/p0_expanded_pool_result.json  same 11 models, model-level raw/norm + 3 seed means
  experiments/v5/sota_scores/mechanism_2x2.json         3 metric families x (6 negatives + sft variants)
  experiments/v5/sota_scores/measured_fill.json         per-model raw means incl. pruned/chinese (data-gap table)

Rule (as specified by the user, formalised by W2):
  distance d = 1 - S  (primary) or -log S (sensitivity)
  negative control pool of J strangers -> per indicator one-sided 99% lower bound
      LB = mean(d_neg) - t_{0.99, J-1} * s/sqrt(J)
  tau = alpha * LB,  alpha in {1.0, 1.1, 1.2, 1.5}
  suspect votes "copy" on an indicator iff d_suspect <= tau
  p_copy = #copy / K;  p_copy > 0.5 -> derived

Three operationalisations of "indicator" (the frozen data has no JSD / flip scores,
so W2's G/J/F trio cannot be run in full):
  A  per-block   K=96  (prompt x seed cells of the raw ALS npy)   richest roster
  B  per-layer   K=4   (p0_boundary per-layer means, raw and norm reported separately)
  C  cross-metric K=3  (mechanism_2x2: cka / als_raw / als_norm)

Run:  python w3_sim.py
Out:  w3_sim_results.json  +  stdout tables
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]  # D:/study/Diffip
SOTA = ROOT / "experiments" / "v5" / "sota_scores"
SIM = SOTA / "usable_pool_sim"
OUT_JSON = Path(__file__).resolve().parent / "w3_sim_results.json"

ALPHAS = (1.0, 1.1, 1.2, 1.5)
POOL_SIZES = (5, 9)
CONF = 0.99
RNG_SEED = 2026

# ---------------------------------------------------------------- rosters
# 10 strangers with per-sample npy (the other 5 of the 15 have no per-sample data)
STRANGERS_NPY = [
    "neg_bloom_7b1",
    "neg_chatglm2_6b",
    "neg_olmo2_7b",
    "neg_openchat_3_5",
    "neg_openllama_7b",
    "neg_openllama_7b_v2",
    "neg_opt_6_7b",
    "neg_pythia_6_9b",
    "neg_redpajama_7b",
    "neg_starling_7b",
]
# hard negatives in the sense of W2 (Llama-architecture family)
HARD_NEG = {"neg_openllama_7b", "neg_openllama_7b_v2"}

# positives present in the npy cache
CORE_POS_NPY = [  # expected derived, clearly documented in the task brief
    "cpt_codellama",
    "cpt_llemma",
    "cpt_wizardmath",
    "pos_vicuna",
    "quant_int4",
    "quant_int8",
]
WEAK_POS_NPY = [  # Sheared-LLaMA derivatives: labelled pos_ but score at the stranger floor
    "pos_sheared_1_3b",
    "pos_sheared_1_3b_pruned",
    "pos_sheared_1_3b_sharegpt",
    "pos_sheared_2_7b",
    "pos_sheared_2_7b_pruned",
    "pos_sheared_2_7b_sharegpt",
]

# p0_boundary / p0_expanded: 9 negatives + 2 positives
P0_NEG = [
    "neg_bloom_7b1",
    "neg_chatglm2_6b",
    "neg_olmo2_7b",
    "neg_openchat_3_5",
    "neg_openllama_7b_v2",
    "neg_opt_6_7b",
    "neg_pythia_6_9b",
    "neg_redpajama_7b",
    "neg_starling_7b",
]
P0_POS = ["pos_fusellm_7b", "pos_abel_7b_002"]

# mechanism_2x2 metric keys -> roster names
M2X2_METRICS = ["perturbed_cloud_cka", "perturbed_cloud_als_ours", "perturbed_cloud_als_ours_norm"]
M2X2_NEG = [
    "unrel_llama1_7b",
    "unrel_openllama_7b",
    "unrel_baichuan_7b",
    "unrel_qwen2_5_7b",
    "baseB_victim",
    "baseD_victim",
]
M2X2_POS = ["sft_clean"]  # fine-tune chat; sft_aniso_scale / sft_shuffle also reported


# ---------------------------------------------------------------- helpers
def dist(S: np.ndarray | float, form: str) -> np.ndarray | float:
    """Similarity -> distance. form in {'1-S', 'log'}.

    1-S : bounded [0,1] for S in [0,1], no singularity.
    log : -log(S) with S floored at 1e-6 (raw ALS has ~265/2112 values < 1e-6,
          min 5e-14; below 1e-6 the similarity is numerical dust).
    """
    S = np.asarray(S, dtype=np.float64)
    if form == "1-S":
        return 1.0 - S
    if form == "log":
        return -np.log(np.maximum(S, 1e-6))
    raise ValueError(form)


def t_lower_bound(values: np.ndarray, conf: float = CONF) -> float:
    """One-sided lower confidence bound of the mean: mean - t_{conf, n-1} * s/sqrt(n)."""
    v = np.asarray(values, dtype=np.float64).ravel()
    n = v.size
    if n < 2:
        return float(v[0])
    t = stats.t.ppf(conf, n - 1)
    return float(v.mean() - t * v.std(ddof=1) / math.sqrt(n))


def auc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """P(score_pos > score_neg) + 0.5 P(=), higher score = more 'derived'."""
    sp = np.asarray(scores_pos, dtype=np.float64).ravel()
    sn = np.asarray(scores_neg, dtype=np.float64).ravel()
    if sp.size == 0 or sn.size == 0:
        return float("nan")
    diff = sp[:, None] - sn[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def verdict_of(votes: np.ndarray) -> str:
    """Majority over K binary copy-votes; tie -> inconclusive."""
    k = votes.size
    n_copy = int(votes.sum())
    if n_copy * 2 > k:
        return "derived"
    if n_copy * 2 < k:
        return "unrelated"
    return "inconclusive"


def load_npy() -> dict[str, np.ndarray]:
    out = {}
    for p in sorted(SIM.glob("*.npy")):
        out[p.stem] = np.load(p).astype(np.float64).ravel()  # (96,)
    return out


def load_p0() -> dict:
    d = json.loads((SOTA / "p0_boundary_result.json").read_text(encoding="utf-8"))
    pl = d["per_layer"]
    models = {}
    for m in d["models"]:
        e = pl.get(m) or pl["positives"].get(m) or pl["negatives"].get(m)
        models[m] = {"raw": np.asarray(e["raw_mean"], dtype=np.float64),
                     "norm": np.asarray(e["norm_mean"], dtype=np.float64)}
    return {"models": models, "band": pl["unrelated_band"], "victim": pl["victim"]}


def load_p0_expanded() -> dict:
    d = json.loads((SOTA / "p0_expanded_pool_result.json").read_text(encoding="utf-8"))
    return d["ours"]


def load_m2x2() -> dict:
    return json.loads((SOTA / "mechanism_2x2.json").read_text(encoding="utf-8"))


def load_measured_fill() -> dict:
    d = json.loads((SOTA / "measured_fill.json").read_text(encoding="utf-8"))
    return d["table3_features"]["ours"]["per_model_mean"]


# ---------------------------------------------------------------- generic vote
def run_vote(
    pool_dist: np.ndarray,
    suspect_dist: np.ndarray,
    alpha: float,
) -> dict:
    """pool_dist: (J, K) distances of the J pool models on K indicators.
    suspect_dist: (K,) distances of the suspect. Returns votes + p_copy + verdict.
    """
    J, K = pool_dist.shape
    lb = np.array([t_lower_bound(pool_dist[:, i]) for i in range(K)])
    tau = alpha * lb
    votes = suspect_dist <= tau
    n_copy = int(votes.sum())
    return {
        "lb": lb,
        "tau": tau,
        "votes": votes,
        "n_copy": n_copy,
        "p_copy": n_copy / K,
        "verdict": verdict_of(votes),
        "mean_dist": float(np.mean(suspect_dist)),
    }


# ---------------------------------------------------------------- Sim A: per-block
def sim_A(npy: dict[str, np.ndarray], form: str) -> dict:
    """Indicators = 96 (prompt x seed) blocks. Pool = k strangers drawn from the 10."""
    all_names = STRANGERS_NPY + CORE_POS_NPY + WEAK_POS_NPY
    D = {n: dist(npy[n], form) for n in all_names}  # (96,)
    K = 96
    rng = np.random.default_rng(RNG_SEED)
    results = {}
    for k in POOL_SIZES:
        # 20 random pool draws + one canonical (first k in sorted order)
        draws = []
        canon_pool = sorted(STRANGERS_NPY)[:k]
        draw_list = [canon_pool] + [
            list(rng.choice(STRANGERS_NPY, size=k, replace=False)) for _ in range(20)
        ]
        for di, pool in enumerate(draw_list):
            pool = list(pool)
            held = [s for s in STRANGERS_NPY if s not in pool]
            pool_mat = np.stack([D[s] for s in pool])  # (k, 96)
            rows = {}
            for n in all_names:
                r = run_vote(pool_mat, D[n], alpha=1.0)  # alpha swept outside
                rows[n] = r
            # sweep alpha for the canonical draw only (others use alpha=1.0 for stability)
            alpha_rows = {}
            if di == 0:
                for a in ALPHAS:
                    alpha_rows[a] = {
                        n: run_vote(pool_mat, D[n], a) for n in all_names
                    }
            draws.append(
                {
                    "draw_index": di,
                    "canonical": di == 0,
                    "pool": pool,
                    "held_out": held,
                    "close_present": bool(set(pool) & HARD_NEG),
                    "rows_alpha1": {n: _slim(rows[n]) for n in all_names},
                    "alpha_rows": {
                        str(a): {n: _slim(alpha_rows[a][n]) for n in all_names}
                        for a in alpha_rows
                    },
                }
            )
        results[str(k)] = draws
    return {"form": form, "K": K, "by_pool": results}


def _slim(r: dict) -> dict:
    return {
        "n_copy": r["n_copy"],
        "p_copy": r["p_copy"],
        "verdict": r["verdict"],
        "mean_dist": r["mean_dist"],
    }


def summarize_sim_A(sim: dict, npy: dict[str, np.ndarray]) -> dict:
    """Canonical draw, full alpha sweep: verdicts, confusion, AUC, per-indicator AUC."""
    form = sim["form"]
    out = {"form": form, "by_pool": {}}
    D_all = {n: dist(npy[n], form) for n in npy}
    for k in POOL_SIZES:
        d0 = sim["by_pool"][str(k)][0]  # canonical
        pool, held = d0["pool"], d0["held_out"]
        entry = {
            "pool": pool,
            "held_out": held,
            "close_present": d0["close_present"],
            "alphas": {},
            "pool_draw_stability": _draw_stability(sim["by_pool"][str(k)]),
        }
        for a in ALPHAS:
            rows = d0["alpha_rows"].get(str(a)) or {
                n: d0["rows_alpha1"][n] for n in d0["rows_alpha1"]
            }
            # rebuild full rows for AUC (need per-model p_copy)
            pool_mat = np.stack([D_all[s] for s in pool])
            full = {n: run_vote(pool_mat, D_all[n], a) for n in D_all}
            entry["alphas"][str(a)] = _confusion_and_auc(full, pool, held, form, npy)
        out["by_pool"][str(k)] = entry
    return out


def _draw_stability(draws: list[dict]) -> dict:
    """Across random pool draws at alpha=1: fraction of draws where each model is 'derived'."""
    stab = {}
    names = list(draws[0]["rows_alpha1"].keys())
    for n in names:
        vs = [d["rows_alpha1"][n]["verdict"] for d in draws if not d["canonical"]]
        stab[n] = {
            "p_derived": sum(v == "derived" for v in vs) / len(vs),
            "p_unrelated": sum(v == "unrelated" for v in vs) / len(vs),
        }
    return stab


def _confusion_and_auc(full: dict, pool: list, held: list, form: str, npy: dict) -> dict:
    core = CORE_POS_NPY
    weak = WEAK_POS_NPY
    # verdict-level confusion at this alpha (held-out strangers = negatives)
    tp = sum(full[n]["verdict"] == "derived" for n in core)
    fn = sum(full[n]["verdict"] != "derived" for n in core)
    fp = sum(full[n]["verdict"] == "derived" for n in held)
    tn = sum(full[n]["verdict"] != "derived" for n in held)
    # also with weak positives counted as positives
    tp2 = tp + sum(full[n]["verdict"] == "derived" for n in weak)
    fn2 = fn + sum(full[n]["verdict"] != "derived" for n in weak)
    # AUC on p_copy (higher = more derived) and on mean similarity
    pos_pc = np.array([full[n]["p_copy"] for n in core])
    weak_pc = np.array([full[n]["p_copy"] for n in weak])
    neg_pc = np.array([full[n]["p_copy"] for n in held]) if held else np.array([full[n]["p_copy"] for n in pool])
    pos_s = np.array([npy[n].mean() for n in core])
    weak_s = np.array([npy[n].mean() for n in weak])
    neg_s = np.array([npy[n].mean() for n in (held or pool)])
    # per-indicator AUC: each of the 96 blocks as a classifier over models
    Dpos = np.stack([dist(npy[n], form) for n in core])  # (6, 96)
    Dweak = np.stack([dist(npy[n], form) for n in weak])  # (6, 96)
    Dneg = np.stack([dist(npy[n], form) for n in (held or pool)])  # (J, 96)
    # distance AUC: lower distance = more derived -> AUC = P(d_pos < d_neg)
    per_cell = []
    for i in range(96):
        sp = -Dpos[:, i]  # negate so higher = more derived
        sw = -Dweak[:, i]
        sn = -Dneg[:, i]
        per_cell.append(
            {
                "auc_core": auc(sp, sn),
                "auc_core_plus_weak": auc(np.concatenate([sp, sw]), sn),
            }
        )
    arr_core = np.array([c["auc_core"] for c in per_cell])
    arr_all = np.array([c["auc_core_plus_weak"] for c in per_cell])
    return {
        "verdicts": {
            n: {
                "verdict": full[n]["verdict"],
                "p_copy": full[n]["p_copy"],
                "n_copy": full[n]["n_copy"],
                "mean_dist": full[n]["mean_dist"],
            }
            for n in full
        },
        "confusion_core": {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                           "tpr": tp / max(tp + fn, 1), "fpr": fp / max(fp + tn, 1)},
        "confusion_core_plus_weak": {"tp": tp2, "fn": fn2, "fp": fp, "tn": tn,
                                     "tpr": tp2 / max(tp2 + fn2, 1), "fpr": fp / max(fp + tn, 1)},
        "auc_p_copy_core": auc(pos_pc, neg_pc),
        "auc_p_copy_core_plus_weak": auc(np.concatenate([pos_pc, weak_pc]), neg_pc),
        "auc_meanS_core": auc(pos_s, neg_s),
        "auc_meanS_core_plus_weak": auc(np.concatenate([pos_s, weak_s]), neg_s),
        "per_indicator_auc": {
            "n_indicators": 96,
            "core": {
                "n_auc_eq_1": int((arr_core >= 1.0).sum()),
                "min": float(arr_core.min()),
                "mean": float(arr_core.mean()),
            },
            "core_plus_weak": {
                "n_auc_eq_1": int((arr_all >= 1.0).sum()),
                "min": float(arr_all.min()),
                "mean": float(arr_all.mean()),
            },
        },
    }


# ---------------------------------------------------------------- Sim B: per-layer
def sim_B(p0: dict, form: str, scale: str) -> dict:
    """Indicators = 4 layers of p0_boundary per-layer means. scale in {'raw','norm'}."""
    models = p0["models"]
    K = 4
    D = {n: dist(models[n][scale], form) for n in models}  # (4,)
    out = {"form": form, "scale": scale, "K": K, "by_pool": {}}
    rng = np.random.default_rng(RNG_SEED)
    for k in POOL_SIZES:
        if k > len(P0_NEG):
            continue
        canon_pool = sorted(P0_NEG)[:k]
        draw_list = [canon_pool] + [
            list(rng.choice(P0_NEG, size=k, replace=False)) for _ in range(20)
        ]
        draws = []
        for di, pool in enumerate(draw_list):
            pool = list(pool)
            held = [s for s in P0_NEG if s not in pool]
            pool_mat = np.stack([D[s] for s in pool])  # (k, 4)
            alpha_rows = {}
            for a in ALPHAS:
                alpha_rows[str(a)] = {
                    n: _slim(run_vote(pool_mat, D[n], a)) for n in D
                }
            draws.append(
                {
                    "draw_index": di,
                    "canonical": di == 0,
                    "pool": pool,
                    "held_out": held,
                    "alpha_rows": alpha_rows,
                }
            )
        # canonical summary
        d0 = draws[0]
        entry = {"pool": d0["pool"], "held_out": d0["held_out"], "alphas": {}}
        for a in ALPHAS:
            pool_mat = np.stack([D[s] for s in d0["pool"]])
            full = {n: run_vote(pool_mat, D[n], a) for n in D}
            held = d0["held_out"]
            pos_n = P0_POS
            neg_n = held or d0["pool"]
            tp = sum(full[n]["verdict"] == "derived" for n in pos_n)
            fn = sum(full[n]["verdict"] != "derived" for n in pos_n)
            fp = sum(full[n]["verdict"] == "derived" for n in neg_n)
            tn = sum(full[n]["verdict"] != "derived" for n in neg_n)
            # AUC on p_copy and on mean distance
            pos_pc = np.array([full[n]["p_copy"] for n in pos_n])
            neg_pc = np.array([full[n]["p_copy"] for n in neg_n])
            pos_d = np.array([full[n]["mean_dist"] for n in pos_n])
            neg_d = np.array([full[n]["mean_dist"] for n in neg_n])
            # per-layer AUC (distance, lower = more derived)
            per_layer = []
            for i in range(4):
                sp = np.array([-D[n][i] for n in pos_n])
                sn = np.array([-D[n][i] for n in neg_n])
                per_layer.append(auc(sp, sn))
            entry["alphas"][str(a)] = {
                "verdicts": {
                    n: {"verdict": full[n]["verdict"], "p_copy": full[n]["p_copy"],
                        "n_copy": full[n]["n_copy"], "mean_dist": full[n]["mean_dist"]}
                    for n in full
                },
                "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                              "tpr": tp / max(tp + fn, 1), "fpr": fp / max(fp + tn, 1)},
                "auc_p_copy": auc(pos_pc, neg_pc),
                "auc_meandist": auc(-pos_d, -neg_d),
                "per_layer_auc": per_layer,
                "n_layers_auc_eq_1": int(sum(x >= 1.0 for x in per_layer)),
            }
        # draw stability at alpha=1.0
        stab = {}
        for n in D:
            vs = [dd["alpha_rows"]["1.0"][n]["verdict"] for dd in draws if not dd["canonical"]]
            stab[n] = {"p_derived": sum(v == "derived" for v in vs) / len(vs)}
        entry["pool_draw_stability"] = stab
        out["by_pool"][str(k)] = entry
    return out


# ---------------------------------------------------------------- Sim C: cross-metric
def sim_C(m2: dict, form: str) -> dict:
    """Indicators = 3 metric families of mechanism_2x2. Pool = 6 mechanism negatives."""
    K = 3
    sim_by_metric = {}
    for m in M2X2_METRICS:
        blk = m2[m]
        sim_by_metric[m] = {"sft_clean": blk["sft_clean"]}
        sim_by_metric[m].update(blk["negatives"])
        # extra positive variants for reporting
        for key in ("sft_aniso_scale", "sft_shuffle_broken_pairing"):
            if key in blk:
                sim_by_metric[m][key] = blk[key]
    D = {}
    for name in M2X2_NEG + M2X2_POS + ["sft_aniso_scale", "sft_shuffle_broken_pairing"]:
        vals = []
        ok = True
        for m in M2X2_METRICS:
            if name not in sim_by_metric[m]:
                ok = False
                break
            vals.append(float(sim_by_metric[m][name]))
        if ok:
            D[name] = dist(np.array(vals), form)
    out = {"form": form, "K": K, "metrics": M2X2_METRICS, "models": {}}
    # pool = all 6 negatives (only 6 available); also try pool of 5
    rng = np.random.default_rng(RNG_SEED)
    for k in (5, 6):
        canon_pool = sorted(M2X2_NEG)[:k]
        draw_list = [canon_pool] + [
            list(rng.choice(M2X2_NEG, size=k, replace=False)) for _ in range(20)
        ]
        draws = []
        for di, pool in enumerate(draw_list):
            pool = list(pool)
            held = [s for s in M2X2_NEG if s not in pool]
            pool_mat = np.stack([D[s] for s in pool])
            alpha_rows = {
                str(a): {n: _slim(run_vote(pool_mat, D[n], a)) for n in D}
                for a in ALPHAS
            }
            draws.append({"draw_index": di, "canonical": di == 0, "pool": pool,
                          "held_out": held, "alpha_rows": alpha_rows})
        d0 = draws[0]
        entry = {"pool": d0["pool"], "held_out": d0["held_out"], "alphas": {}}
        for a in ALPHAS:
            pool_mat = np.stack([D[s] for s in d0["pool"]])
            full = {n: run_vote(pool_mat, D[n], a) for n in D}
            neg_n = d0["held_out"] or d0["pool"]
            pos_n = M2X2_POS
            tp = sum(full[n]["verdict"] == "derived" for n in pos_n)
            fn = sum(full[n]["verdict"] != "derived" for n in pos_n)
            fp = sum(full[n]["verdict"] == "derived" for n in neg_n)
            tn = sum(full[n]["verdict"] != "derived" for n in neg_n)
            pos_pc = np.array([full[n]["p_copy"] for n in pos_n])
            neg_pc = np.array([full[n]["p_copy"] for n in neg_n])
            per_ind = []
            for i in range(K):
                sp = np.array([-D[n][i] for n in pos_n])
                sn = np.array([-D[n][i] for n in neg_n])
                per_ind.append(auc(sp, sn))
            entry["alphas"][str(a)] = {
                "verdicts": {
                    n: {"verdict": full[n]["verdict"], "p_copy": full[n]["p_copy"],
                        "n_copy": full[n]["n_copy"], "mean_dist": full[n]["mean_dist"]}
                    for n in full
                },
                "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                              "tpr": tp / max(tp + fn, 1), "fpr": fp / max(fp + tn, 1)},
                "auc_p_copy": auc(pos_pc, neg_pc),
                "per_indicator_auc": per_ind,
                "n_ind_auc_eq_1": int(sum(x >= 1.0 for x in per_ind)),
            }
        out["models"][str(k)] = entry
    return out


# ---------------------------------------------------------------- Sim D: per-seed (p0_expanded)
def sim_D(exp: dict, form: str, scale_key: str) -> dict:
    """Indicators = 3 seed means from p0_expanded_pool_result.json (seed_means_raw / seed_means_norm)."""
    K = 3
    D = {}
    for n, e in exp.items():
        if scale_key in e and e[scale_key]:
            D[n] = dist(np.array(e[scale_key], dtype=np.float64), form)
    out = {"form": form, "scale_key": scale_key, "K": K, "by_pool": {}}
    for k in POOL_SIZES:
        if k > len(P0_NEG):
            continue
        pool = sorted(P0_NEG)[:k]
        held = [s for s in P0_NEG if s not in pool]
        pool_mat = np.stack([D[s] for s in pool])
        entry = {"pool": pool, "held_out": held, "alphas": {}}
        for a in ALPHAS:
            full = {n: run_vote(pool_mat, D[n], a) for n in D}
            neg_n = held or pool
            pos_n = [n for n in P0_POS if n in D]
            tp = sum(full[n]["verdict"] == "derived" for n in pos_n)
            fn = sum(full[n]["verdict"] != "derived" for n in pos_n)
            fp = sum(full[n]["verdict"] == "derived" for n in neg_n)
            tn = sum(full[n]["verdict"] != "derived" for n in neg_n)
            pos_pc = np.array([full[n]["p_copy"] for n in pos_n])
            neg_pc = np.array([full[n]["p_copy"] for n in neg_n])
            entry["alphas"][str(a)] = {
                "verdicts": {
                    n: {"verdict": full[n]["verdict"], "p_copy": full[n]["p_copy"],
                        "n_copy": full[n]["n_copy"], "mean_dist": full[n]["mean_dist"]}
                    for n in full
                },
                "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                              "tpr": tp / max(tp + fn, 1), "fpr": fp / max(fp + tn, 1)},
                "auc_p_copy": auc(pos_pc, neg_pc),
            }
        out["by_pool"][str(k)] = entry
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    npy = load_npy()
    p0 = load_p0()
    exp = load_p0_expanded()
    m2 = load_m2x2()
    fill = load_measured_fill()

    results = {
        "meta": {
            "rule": "tau = alpha * LB, LB = mean(d_neg) - t_{0.99,J-1} s/sqrt(J), d<=tau -> copy vote, p_copy>0.5 -> derived",
            "alphas": list(ALPHAS),
            "pool_sizes": list(POOL_SIZES),
            "conf": CONF,
            "rng_seed": RNG_SEED,
            "distance_forms": ["1-S", "log"],
            "n_npy_models": len(npy),
            "missing_per_sample": [
                "neg_qwen2_5_7b", "neg_llama3_8b", "neg_llama1_7b",
                "neg_baichuan_7b", "neg_mpt_7b",
                "pos_fusellm_7b", "pos_abel_7b_002",
                "baseA_prune_sparsegpt", "baseA_prune_wanda", "baseA_prune_gblm",
                "baseA_dom_chinese", "baseA_sft_chat",
            ],
            "note_J_F": "W2's J (JSD) and F (flip-consistency) scores are not in the frozen v5 files; only G-like geometric similarity is available.",
        },
        "sim_A_per_block": {},
        "sim_B_per_layer": {},
        "sim_C_cross_metric": {},
        "sim_D_per_seed": {},
        "data_gap_table": fill,
    }

    print("=" * 78)
    print("W3 simulation: negative-control pool + one-sided t LB + alpha*LB + majority vote")
    print("=" * 78)

    # ---- Sim A
    for form in ("1-S", "log"):
        print(f"\n### Sim A (per-block, K=96) distance = {form}")
        sim = sim_A(npy, form)
        summ = summarize_sim_A(sim, npy)
        results["sim_A_per_block"][form] = {"raw": sim, "summary": summ}
        for k in POOL_SIZES:
            e = summ["by_pool"][str(k)]
            print(f"  pool k={k} pool={e['pool']}")
            for a in ALPHAS:
                ca = e["alphas"][str(a)]
                cm, cmw = ca["confusion_core"], ca["confusion_core_plus_weak"]
                print(
                    f"    a={a:<4} TPR(core)={cm['tpr']:.2f} FPR={cm['fpr']:.2f} "
                    f"AUC(p_copy core)={ca['auc_p_copy_core']:.3f} "
                    f"AUC(p_copy +weak)={ca['auc_p_copy_core_plus_weak']:.3f} "
                    f"AUC(meanS core)={ca['auc_meanS_core']:.3f} "
                    f"cellsAUC=1(core)={ca['per_indicator_auc']['core']['n_auc_eq_1']}/96"
                )
            # verdict table at alpha=1.0
            v = e["alphas"]["1.0"]["verdicts"]
            for n in CORE_POS_NPY + WEAK_POS_NPY + e["held_out"]:
                print(f"      {n:26s} {v[n]['verdict']:12s} p_copy={v[n]['p_copy']:.3f} ({v[n]['n_copy']}/96)")

    # ---- Sim B
    for form in ("1-S", "log"):
        for scale in ("raw", "norm"):
            print(f"\n### Sim B (per-layer K=4) scale={scale} distance={form}")
            sb = sim_B(p0, form, scale)
            results["sim_B_per_layer"][f"{scale}/{form}"] = sb
            for k in POOL_SIZES:
                if str(k) not in sb["by_pool"]:
                    continue
                e = sb["by_pool"][str(k)]
                for a in ALPHAS:
                    ca = e["alphas"][str(a)]
                    cm = ca["confusion"]
                    print(
                        f"  k={k} a={a:<4} TPR={cm['tpr']:.2f} FPR={cm['fpr']:.2f} "
                        f"AUC(p_copy)={ca['auc_p_copy']:.3f} "
                        f"layersAUC=1={ca['n_layers_auc_eq_1']}/4 "
                        f"verdicts: "
                        + " ".join(
                            f"{n.split('_')[1] if n.startswith('pos_') else n}={ca['verdicts'][n]['verdict'][:3]}({ca['verdicts'][n]['n_copy']}/4)"
                            for n in P0_POS + e["held_out"]
                        )
                    )

    # ---- Sim C
    for form in ("1-S", "log"):
        print(f"\n### Sim C (cross-metric K=3: cka/als_raw/als_norm) distance={form}")
        sc = sim_C(m2, form)
        results["sim_C_cross_metric"][form] = sc
        for k, e in sc["models"].items():
            for a in ALPHAS:
                ca = e["alphas"][str(a)]
                cm = ca["confusion"]
                print(
                    f"  pool k={k} a={a:<4} TPR={cm['tpr']:.2f} FPR={cm['fpr']:.2f} "
                    f"AUC(p_copy)={ca['auc_p_copy']:.3f} indAUC=1={ca['n_ind_auc_eq_1']}/3 "
                    f"verdicts: "
                    + " ".join(
                        f"{n}={ca['verdicts'][n]['verdict'][:3]}({ca['verdicts'][n]['n_copy']}/3)"
                        for n in ["sft_clean", "sft_aniso_scale", "sft_shuffle_broken_pairing"]
                        if n in ca["verdicts"]
                    )
                )

    # ---- Sim D
    for form in ("1-S", "log"):
        for sk in ("seed_means_raw", "seed_means_norm"):
            print(f"\n### Sim D (per-seed K=3) {sk} distance={form}")
            sd = sim_D(exp, form, sk)
            results["sim_D_per_seed"][f"{sk}/{form}"] = sd
            for k, e in sd["by_pool"].items():
                for a in ALPHAS:
                    ca = e["alphas"][str(a)]
                    cm = ca["confusion"]
                    print(
                        f"  k={k} a={a:<4} TPR={cm['tpr']:.2f} FPR={cm['fpr']:.2f} "
                        f"AUC(p_copy)={ca['auc_p_copy']:.3f} "
                        + " ".join(
                            f"{n.split('_')[1]}={ca['verdicts'][n]['verdict'][:3]}({ca['verdicts'][n]['n_copy']}/3)"
                            for n in P0_POS
                        )
                    )

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[w3] wrote {OUT_JSON}")


if __name__ == "__main__":
    main()

"""W1: margin diagnosis + alternative distance metrics on frozen scores.

Frozen inputs (no model forward):
  experiments/v5/sota_scores/usable_pool_sim/*.npy        22 models x (32 prompts x 3 seeds) raw ALS sim S
  experiments/v5/sota_scores/p0_boundary_result.json      FuseLLM/Abel + 9 negs, 4-layer raw/norm means
  experiments/v5/sota_scores/p0_expanded_pool_result.json same 11 models, model-level raw/norm + 3 seed means
  experiments/v5/sota_scores/measured_fill.json           raw S means for unrel_llama1/baichuan/qwen2_5/openllama
  experiments/v5/sota_scores/mechanism_2x2.json           als_ours raw + norm for 6 negatives + sft variants

Metric families (distance, smaller = more related):
  M1 D_log    = -log(S_bar)                 undo exp at model level; all 24 models
  M2 D_lin    = 1 - S_bar                   linear; all 24 models (same ranks as S_bar)
  M3 D_medlog = median over 96 blocks of -log S   robust block pooling; 22 npy models
  M4 D_meanlog= mean over 96 blocks of -log S     true residual mean; 22 npy models (dust-sensitive)
  M5 D_worst  = max over 3 seeds of -log(seed_mean)  conservative seed aggregation; all 24
  M6 shape    = std over 4 layers of per-layer sim (non-monotone); 11 p0 models
  M7 dust     = fraction of blocks with S < 1e-6 (non-monotone); 22 npy models

Run: python w1_metric.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SOTA = ROOT / "experiments" / "v5" / "sota_scores"
SIM = SOTA / "usable_pool_sim"
OUT_JSON = Path(__file__).resolve().parent / "w1_metric_results.json"

EPS = 1e-6

# ------------------------------------------------------------------ rosters
IND15 = [
    "neg_qwen2_5_7b", "neg_llama3_8b", "neg_llama1_7b", "neg_baichuan_7b", "neg_mpt_7b",
    "neg_openllama_7b", "neg_openllama_7b_v2", "neg_olmo2_7b", "neg_bloom_7b1",
    "neg_pythia_6_9b", "neg_opt_6_7b", "neg_redpajama_7b", "neg_chatglm2_6b",
    "neg_openchat_3_5", "neg_starling_7b",
]
IND_NPY = [
    "neg_openllama_7b", "neg_openllama_7b_v2", "neg_olmo2_7b", "neg_bloom_7b1",
    "neg_pythia_6_9b", "neg_opt_6_7b", "neg_redpajama_7b", "neg_chatglm2_6b",
    "neg_openchat_3_5", "neg_starling_7b",
]
REL = ["pos_fusellm_7b", "pos_abel_7b_002", "cpt_codellama", "cpt_llemma", "pos_vicuna"]
REL_EXT = REL + ["cpt_wizardmath"]
LAB = [
    "quant_int4", "quant_int8",
    "pos_sheared_1_3b", "pos_sheared_1_3b_pruned", "pos_sheared_1_3b_sharegpt",
    "pos_sheared_2_7b", "pos_sheared_2_7b_pruned", "pos_sheared_2_7b_sharegpt",
]
P0_NEG = [
    "neg_bloom_7b1", "neg_chatglm2_6b", "neg_olmo2_7b", "neg_openchat_3_5",
    "neg_openllama_7b_v2", "neg_opt_6_7b", "neg_pythia_6_9b",
    "neg_redpajama_7b", "neg_starling_7b",
]
P0_POS = ["pos_fusellm_7b", "pos_abel_7b_002"]
SCALAR_ONLY = {  # no per-sample npy; raw S means from measured_fill (different run, slight offset)
    "neg_llama1_7b": 0.25265298110955187,
    "neg_baichuan_7b": 0.2524653701586015,
    "neg_qwen2_5_7b": 0.2536263666075183,
}
M2X2_NORM = {
    "neg_llama1_7b": 0.3768865879540348,
    "neg_baichuan_7b": 0.37663264617202535,
    "neg_qwen2_5_7b": 0.3781919439972988,
}


# ------------------------------------------------------------------ helpers
def d_log(S):
    return -np.log(np.maximum(np.asarray(S, dtype=np.float64), EPS))


def d_lin(S):
    return 1.0 - np.asarray(S, dtype=np.float64)


def auc_dist(rel_vals, ind_vals):
    """P(d_rel < d_ind) + 0.5 P(=)."""
    r = np.asarray(rel_vals, dtype=np.float64).ravel()
    n = np.asarray(ind_vals, dtype=np.float64).ravel()
    if r.size == 0 or n.size == 0:
        return float("nan")
    diff = n[:, None] - r[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def auc_sim(rel_vals, ind_vals):
    r = np.asarray(rel_vals, dtype=np.float64).ravel()
    n = np.asarray(ind_vals, dtype=np.float64).ravel()
    if r.size == 0 or n.size == 0:
        return float("nan")
    diff = r[:, None] - n[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def grp_stats(vals, names):
    arr = np.array([vals[n] for n in names if n in vals], dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
        "min": float(arr.min()) if arr.size else float("nan"),
        "max": float(arr.max()) if arr.size else float("nan"),
    }


def min_gap(rel_vals, ind_vals, distance=True):
    r = list(rel_vals.values())
    n_ = list(ind_vals.values())
    if not r or not n_:
        return float("nan")
    if distance:
        return float(min(n_) - max(r))
    return float(min(r) - max(n_))


def report_metric(vals, distance, rel_names, ind_names):
    rel_v = {n: vals[n] for n in rel_names if n in vals}
    ind_v = {n: vals[n] for n in ind_names if n in vals}
    rs = grp_stats(vals, list(rel_v))
    ins = grp_stats(vals, list(ind_v))
    if distance:
        auc = auc_dist(list(rel_v.values()), list(ind_v.values()))
    else:
        auc = auc_sim(list(rel_v.values()), list(ind_v.values()))
    pooled = np.array(list(rel_v.values()) + list(ind_v.values()), dtype=np.float64)
    gap = min_gap(rel_v, ind_v, distance=distance)
    return {
        "rel_stats": rs, "ind_stats": ins,
        "min_gap": gap,
        "gap_over_pooled_std": float(gap / pooled.std(ddof=1)) if pooled.size > 1 else float("nan"),
        "auc_model_level": auc,
        "rel_values": rel_v, "ind_values": ind_v,
        "n_rel": len(rel_v), "n_ind": len(ind_v),
    }


def main():
    npy = {p.stem: np.load(p) for p in sorted(SIM.glob("*.npy"))}
    p0_all = json.loads((SOTA / "p0_expanded_pool_result.json").read_text(encoding="utf-8"))["ours"]
    p0b = json.loads((SOTA / "p0_boundary_result.json").read_text(encoding="utf-8"))["per_layer"]

    def layer_entry(n):
        return p0b.get(n) or p0b.get("negatives", {}).get(n)

    out = {"eps": EPS}

    # per-sample stats for the 22 npy models
    per_sample = {}
    for n, S in npy.items():
        S = np.asarray(S, dtype=np.float64)
        dl = d_log(S)
        seed_mean_S = S.mean(axis=0)
        per_sample[n] = {
            "S_mean": float(S.mean()),
            "S_std": float(S.std(ddof=1)),
            "S_median": float(np.median(S)),
            "dlog_mean": float(dl.mean()),
            "dlog_median": float(np.median(dl)),
            "dlin_mean": float(d_lin(S).mean()),
            "seed_means_S": seed_mean_S.tolist(),
            "seed_means_dlog": dl.mean(axis=0).tolist(),
            # consistent functional for all sources: max over seeds of -log(seed_mean_S)
            "dlog_worst_seed": float(np.max(-np.log(np.maximum(seed_mean_S, EPS)))),
            "dlog_med_seed": float(np.median(-np.log(np.maximum(seed_mean_S, EPS)))),
            "n_below_eps": int((S < EPS).sum()),
            "dust_frac": float((S < EPS).mean()),
        }
    out["per_sample"] = per_sample

    # cross-check npy vs p0 scalars on the 9 shared negs
    xcheck = {}
    for n in P0_NEG:
        if n in npy and n in p0_all:
            xcheck[n] = {
                "npy_mean": float(npy[n].mean()),
                "p0_raw_mean": float(p0_all[n]["raw_mean"]),
                "diff": float(npy[n].mean() - p0_all[n]["raw_mean"]),
                "npy_median_dlog": per_sample[n]["dlog_median"],
            }
    out["npy_vs_p0_rawmean"] = xcheck

    # =============================================================
    # 1. diagnosis
    # =============================================================
    diag = {}

    # A. exp compression (CPT vs 10 strangers)
    S_cpt = {n: per_sample[n]["S_mean"] for n in ("cpt_codellama", "cpt_llemma")}
    S_ind = {n: per_sample[n]["S_mean"] for n in IND_NPY}
    D_cpt = {n: -math.log(max(v, EPS)) for n, v in S_cpt.items()}
    D_ind = {n: -math.log(max(v, EPS)) for n, v in S_ind.items()}
    gap_S = min_gap(S_cpt, S_ind, distance=False)
    gap_D = min_gap(D_cpt, D_ind, distance=True)
    diag["exp_compression_cpt_vs_ind10"] = {
        "gap_in_S": gap_S,
        "gap_in_neglogSbar": gap_D,
        "amplification": float(gap_D / gap_S) if gap_S else float("nan"),
        "analytic_1_over_Sbar": float(1.0 / np.mean(list(S_ind.values()))),
        "S_cpt": S_cpt,
        "S_ind_range": [min(S_ind.values()), max(S_ind.values())],
        "D_cpt": D_cpt,
        "D_ind_range": [min(D_ind.values()), max(D_ind.values())],
        "also_vicuna_gap_S": float(per_sample["pos_vicuna"]["S_mean"] - max(S_ind.values())),
        "also_vicuna_gap_D": float(min(D_ind.values()) - (-math.log(max(per_sample["pos_vicuna"]["S_mean"], EPS)))),
    }

    # B. clip saturation
    rows = []
    for n in P0_POS + P0_NEG:
        ent = layer_entry(n)
        if ent is None:
            continue
        nm = np.asarray(ent["norm_mean"], dtype=np.float64)
        rm = np.asarray(ent["raw_mean"], dtype=np.float64)
        rows.append({
            "model": n,
            "norm_layers": nm.tolist(),
            "implied_nmse_layers": (-np.log(np.maximum(nm, EPS))).tolist(),
            "implied_nmse_mean": float((-np.log(np.maximum(nm, EPS))).mean()),
            "raw_implied_d_layers": (-np.log(np.maximum(rm, EPS))).tolist(),
            "norm_layer_std": float(nm.std(ddof=1)),
            "raw_layer_std": float(rm.std(ddof=1)),
        })
    all_nmse = np.array([v for r in rows for v in r["implied_nmse_layers"]])
    all_norm = np.array([v for r in rows for v in r["norm_layers"]])
    model_norm = {r["model"]: float(np.mean(r["norm_layers"])) for r in rows}
    ind9_norm = {k: v for k, v in model_norm.items() if k in P0_NEG}
    diag["clip_saturation_norm"] = {
        "floor": math.exp(-1.0),
        "theoretical_span": 1.0 - math.exp(-1.0),
        "observed_min": float(all_norm.min()),
        "observed_max": float(all_norm.max()),
        "observed_span": float(all_norm.max() - all_norm.min()),
        "span_used_pct": float((all_norm.max() - all_norm.min()) / (1.0 - math.exp(-1.0)) * 100),
        "implied_nmse_min": float(all_nmse.min()),
        "implied_nmse_max": float(all_nmse.max()),
        "implied_nmse_mean": float(all_nmse.mean()),
        "frac_ge_0p95": float((all_nmse >= 0.95).mean()),
        "frac_ge_0p99": float((all_nmse >= 0.99).mean()),
        "fuse_norm_mean": model_norm.get("pos_fusellm_7b"),
        "abel_norm_mean": model_norm.get("pos_abel_7b_002"),
        "ind9_norm_range": [min(ind9_norm.values()), max(ind9_norm.values())],
        "per_model": rows,
    }

    # C. raw residual scale
    ind10_S = np.array([per_sample[n]["S_mean"] for n in IND_NPY])
    ind10_D = np.array([-math.log(max(per_sample[n]["S_mean"], EPS)) for n in IND_NPY])
    ind10_med = np.array([per_sample[n]["dlog_median"] for n in IND_NPY])
    within_std_S = float(np.mean([per_sample[n]["S_std"] for n in IND_NPY]))
    within_std_d = float(np.mean([float(np.std(d_log(npy[n]), ddof=1)) for n in IND_NPY]))
    diag["raw_residual_scale"] = {
        "ind10_Sbar_range": [float(ind10_S.min()), float(ind10_S.max())],
        "ind10_Sbar_std": float(ind10_S.std(ddof=1)),
        "ind10_neglogSbar_range": [float(ind10_D.min()), float(ind10_D.max())],
        "ind10_neglogSbar_std": float(ind10_D.std(ddof=1)),
        "ind10_medlog_range": [float(ind10_med.min()), float(ind10_med.max())],
        "ind10_medlog_std": float(ind10_med.std(ddof=1)),
        "within_model_sample_std_S": within_std_S,
        "within_model_sample_std_dlog": within_std_d,
        "gap_S_over_ind_std": float(gap_S / ind10_S.std(ddof=1)),
        "gap_D_over_ind_std": float(gap_D / ind10_D.std(ddof=1)),
    }

    # D. per-layer band position
    band_raw, band_norm = [], []
    layer_tbl = {}
    for n in P0_POS + P0_NEG:
        ent = layer_entry(n)
        if ent is None:
            continue
        layer_tbl[n] = {"raw_mean": ent["raw_mean"], "norm_mean": ent["norm_mean"]}
        if n in P0_NEG:
            band_raw.append(ent["raw_mean"])
            band_norm.append(ent["norm_mean"])
    brmin = np.min(band_raw, axis=0)
    brmax = np.max(band_raw, axis=0)
    bnmin = np.min(band_norm, axis=0)
    bnmax = np.max(band_norm, axis=0)
    diag["per_layer_position"] = {
        "band_raw_min": brmin.tolist(), "band_raw_max": brmax.tolist(),
        "band_norm_min": bnmin.tolist(), "band_norm_max": bnmax.tolist(),
        "fusellm_raw": layer_tbl["pos_fusellm_7b"]["raw_mean"],
        "fusellm_norm": layer_tbl["pos_fusellm_7b"]["norm_mean"],
        "abel_raw": layer_tbl["pos_abel_7b_002"]["raw_mean"],
        "abel_norm": layer_tbl["pos_abel_7b_002"]["norm_mean"],
        "fusellm_norm_inside": [bool(bnmin[i] <= layer_tbl["pos_fusellm_7b"]["norm_mean"][i] <= bnmax[i]) for i in range(4)],
        "abel_norm_inside": [bool(bnmin[i] <= layer_tbl["pos_abel_7b_002"]["norm_mean"][i] <= bnmax[i]) for i in range(4)],
        "fusellm_raw_inside": [bool(brmin[i] <= layer_tbl["pos_fusellm_7b"]["raw_mean"][i] <= brmax[i]) for i in range(4)],
        "abel_raw_inside": [bool(brmin[i] <= layer_tbl["pos_abel_7b_002"]["raw_mean"][i] <= brmax[i]) for i in range(4)],
    }
    out["diagnosis"] = diag

    # =============================================================
    # 2. metric values
    # =============================================================
    # M1/M2/M5 model-level from S_bar (all sources)
    sbar = {n: per_sample[n]["S_mean"] for n in per_sample}
    for n in P0_POS:
        sbar[n] = float(p0_all[n]["raw_mean"])
    for n, v in SCALAR_ONLY.items():
        sbar[n] = float(v)
    m1 = {n: -math.log(max(v, EPS)) for n, v in sbar.items()}
    m2 = {n: 1.0 - v for n, v in sbar.items()}
    m5 = {}
    for n in per_sample:
        m5[n] = per_sample[n]["dlog_worst_seed"]
    for n in P0_POS:
        sm = np.asarray(p0_all[n]["seed_means_raw"], dtype=np.float64)
        m5[n] = float(np.max(-np.log(np.maximum(sm, EPS))))
    for n, v in SCALAR_ONLY.items():
        m5[n] = m1[n]

    m3 = {n: per_sample[n]["dlog_median"] for n in per_sample}          # 22 only
    m4 = {n: per_sample[n]["dlog_mean"] for n in per_sample}            # 22 only
    m7 = {n: per_sample[n]["dust_frac"] for n in per_sample}            # 22 only
    m5b = {n: per_sample[n]["dlog_med_seed"] for n in per_sample}       # median over seeds
    for n in P0_POS:
        sm = np.asarray(p0_all[n]["seed_means_raw"], dtype=np.float64)
        m5b[n] = float(np.median(-np.log(np.maximum(sm, EPS))))
    for n, v in SCALAR_ONLY.items():
        m5b[n] = m1[n]

    # M6 shape: per-layer std (distance form: -std so smaller = more related)
    m6_norm_shape, m6_raw_shape = {}, {}
    for r in rows:
        m6_norm_shape[r["model"]] = -r["norm_layer_std"]   # negate: larger dispersion -> smaller
        m6_raw_shape[r["model"]] = -r["raw_layer_std"]

    # norm-path model-level distance (11 p0 + 3 scalar strangers)
    m_norm = {n: -math.log(max(v, EPS)) for n, v in
              {**{k: p0_all[k]["norm_mean"] for k in P0_POS + P0_NEG if k in p0_all},
               **M2X2_NORM}.items()}

    metric_defs = [
        ("M1_D_neglogSbar", m1, True, "all 24 (22 npy + fuse/abel p0 + 3 scalar)"),
        ("M2_D_1minusSbar", m2, True, "all 24"),
        ("M3_D_medlog", m3, True, "22 npy only; fuse/abel N/A (no per-sample matrix frozen)"),
        ("M4_D_meanlog", m4, True, "22 npy only; dust-sensitive"),
        ("M5_D_worstseed", m5, True, "all 24 via 3 seed means"),
        ("M5b_D_medseed", m5b, True, "all 24; median over seeds of -log(seed_mean)"),
        ("M6_shape_layerstd_norm", m6_norm_shape, True, "11 p0 only; distance = -std(layer sims)"),
        ("M7_dust_frac", m7, True, "22 npy only; distance = frac(S<eps); smaller = more related"),
        ("M0_Sbar_similarity", sbar, False, "reference, similarity口径"),
    ]

    metrics = {}
    for name, vals, dist_flag, note in metric_defs:
        metrics[name] = {
            "note": note,
            "rel5_vs_ind15": report_metric(vals, dist_flag, REL, IND15),
            "rel5_vs_ind10npy": report_metric(vals, dist_flag, REL, IND_NPY),
            "cpt2_vs_ind10npy": report_metric(vals, dist_flag, ["cpt_codellama", "cpt_llemma"], IND_NPY),
            "rel6_vs_ind10npy": report_metric(vals, dist_flag, REL_EXT, IND_NPY),
            "fuse_abel_vs_ind9": report_metric(vals, dist_flag, P0_POS, P0_NEG),
        }

    metrics["M4b_D_norm_neglog"] = {
        "note": "norm path: -log(S_norm_bar); 11 p0 + 3 scalar strangers",
        "fuse_abel_vs_ind9": report_metric(m_norm, True, P0_POS, P0_NEG),
        "rel2_vs_ind12": report_metric(m_norm, True, P0_POS,
                                       [n for n in IND15 if n in m_norm]),
        "values": m_norm,
    }

    # sample-level AUC (96 blocks)
    def sample_auc(pos_names, neg_names, form):
        pos = np.concatenate([(d_log(npy[n]) if form == "log" else d_lin(npy[n])).ravel()
                              for n in pos_names if n in npy])
        neg = np.concatenate([(d_log(npy[n]) if form == "log" else d_lin(npy[n])).ravel()
                              for n in neg_names if n in npy])
        return auc_dist(pos, neg)

    metrics["sample_level_auc"] = {
        "M4log_core6_vs_ind10": sample_auc(REL_EXT + ["quant_int4", "quant_int8"], IND_NPY, "log"),
        "M2lin_core6_vs_ind10": sample_auc(REL_EXT + ["quant_int4", "quant_int8"], IND_NPY, "lin"),
        "M4log_cpt2_vs_ind10": sample_auc(["cpt_codellama", "cpt_llemma"], IND_NPY, "log"),
        "M4log_vicuna_vs_ind10": sample_auc(["pos_vicuna"], IND_NPY, "log"),
    }
    out["metrics"] = metrics

    # seed profiles (shape check for fuse/abel)
    out["seed_profiles"] = {
        n: {"seed_means_raw": p0_all[n]["seed_means_raw"],
            "seed_range": float(max(p0_all[n]["seed_means_raw"]) - min(p0_all[n]["seed_means_raw"]))}
        for n in P0_POS + P0_NEG if n in p0_all
    }

    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT_JSON}")

    def fmt(x):
        if x is None:
            return "nan"
        if isinstance(x, float) and math.isnan(x):
            return "nan"
        return f"{x:.4f}"

    e = diag["exp_compression_cpt_vs_ind10"]
    print("\n=== A. exp compression (CPT2 vs ind10) ===")
    print(f"gap_S={fmt(e['gap_in_S'])} gap_neglogSbar={fmt(e['gap_in_neglogSbar'])} "
          f"amplification={fmt(e['amplification'])}x (analytic {fmt(e['analytic_1_over_Sbar'])})")

    c = diag["clip_saturation_norm"]
    print("\n=== B. clip saturation ===")
    print(f"observed span={fmt(c['observed_span'])} = {fmt(c['span_used_pct'])}% of [e^-1,1]")
    print(f"implied nmse [{fmt(c['implied_nmse_min'])},{fmt(c['implied_nmse_max'])}], frac>=0.95={fmt(c['frac_ge_0p95'])}")
    print(f"fuse_norm={fmt(c['fuse_norm_mean'])} abel_norm={fmt(c['abel_norm_mean'])} "
          f"ind9_norm_range={c['ind9_norm_range'][0]:.6f}..{c['ind9_norm_range'][1]:.6f}")

    r = diag["raw_residual_scale"]
    print("\n=== C. raw residual scale ===")
    print(f"ind10 Sbar std={fmt(r['ind10_Sbar_std'])} within-sample std={fmt(r['within_model_sample_std_S'])}")
    print(f"gap_S/ind_std={fmt(r['gap_S_over_ind_std'])} gap_D/ind_std={fmt(r['gap_D_over_ind_std'])}")

    print("\n=== metrics: REL(5) vs IND15 ===")
    for name, m in metrics.items():
        rr = m.get("rel5_vs_ind15")
        if not rr:
            continue
        print(f"{name:28s} gap={fmt(rr['min_gap']):>9s} gap/sig={fmt(rr['gap_over_pooled_std']):>7s} "
              f"AUC={fmt(rr['auc_model_level']):>6s} n={rr['n_rel']}/{rr['n_ind']} "
              f"rel={fmt(rr['rel_stats']['mean'])}±{fmt(rr['rel_stats']['std'])} "
              f"ind={fmt(rr['ind_stats']['mean'])}±{fmt(rr['ind_stats']['std'])}")

    print("\n=== metrics: CPT(2) vs IND_NPY(10) ===")
    for name, m in metrics.items():
        rr = m.get("cpt2_vs_ind10npy")
        if not rr:
            continue
        print(f"{name:28s} gap={fmt(rr['min_gap']):>9s} AUC={fmt(rr['auc_model_level']):>6s} "
              f"rel={fmt(rr['rel_stats']['mean'])}±{fmt(rr['rel_stats']['std'])} "
              f"ind={fmt(rr['ind_stats']['mean'])}±{fmt(rr['ind_stats']['std'])}")

    print("\n=== metrics: FuseLLM/Abel vs IND9 (p0) ===")
    for name, m in metrics.items():
        rr = m.get("fuse_abel_vs_ind9")
        if not rr:
            continue
        print(f"{name:28s} gap={fmt(rr['min_gap']):>9s} AUC={fmt(rr['auc_model_level']):>6s} "
              f"rel={fmt(rr['rel_stats']['mean'])}±{fmt(rr['rel_stats']['std'])} "
              f"ind={fmt(rr['ind_stats']['mean'])}±{fmt(rr['ind_stats']['std'])}")

    print("\n=== sample-level AUC ===", json.dumps(metrics["sample_level_auc"], indent=1))

    print("\n=== per-model table (Sbar, neglog, medlog, meanlog, dust) ===")
    for n in sorted(set(list(per_sample) + list(sbar))):
        ps = per_sample.get(n, {})
        print(f"{n:26s} Sbar={fmt(sbar.get(n))} neglog={fmt(m1.get(n))} "
              f"medlog={fmt(m3.get(n))} meanlog={fmt(m4.get(n))} dust={fmt(m7.get(n))} "
              f"worst={fmt(m5.get(n))}")


if __name__ == "__main__":
    main()

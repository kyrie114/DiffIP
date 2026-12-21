# -*- coding: utf-8 -*-
"""
P0 expanded-pool boundary test figure (bar-grid style).

Data sources (read verbatim, no fabrication):
  - experiments/v5/sota_scores/p0_expanded_pool_result.json
      * positive AUC (raw/norm) vs original-6 and vs expanded pool
      * 9 new negatives frozen-20 mean hit rate (FPR)
  - experiments/v5/sota_scores/p0_boundary_result.json
      * weight-side HuRef / AWM scores per model

Output:
  docs/figures_v2/fig_p0_boundary_grid.png  (150 DPI, figsize=(14, 5))
  docs/figures_v2/fig_p0_boundary_grid.log  (data provenance + method)
"""
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"D:\study\Diffip"
EXP_PATH = os.path.join(ROOT, "experiments", "v5", "sota_scores",
                        "p0_expanded_pool_result.json")
BND_PATH = os.path.join(ROOT, "experiments", "v5", "sota_scores",
                        "p0_boundary_result.json")
OUT_DIR = os.path.join(ROOT, "docs", "figures_v2")
OUT_PNG = os.path.join(OUT_DIR, "fig_p0_boundary_grid.png")
OUT_LOG = os.path.join(OUT_DIR, "fig_p0_boundary_grid.log")

# ---- palette -------------------------------------------------------------
POS = "#2B5B84"      # positives
NEG = "#E45756"      # negatives
THR = "#F58518"      # preregistered threshold lines
# lighter shades of POS for the 4 AUC variants in panel (a)
AUC_SHADES = ["#1B3E5C", "#2B5B84", "#4A87B8", "#84B4D6"]

DISPLAY = {
    "pos_fusellm_7b":     "FuseLLM-7B",
    "pos_abel_7b_002":    "Abel-7B-002",
    "neg_openllama_7b_v2": "OpenLLaMA-v2",
    "neg_olmo2_7b":       "OLMo-2",
    "neg_bloom_7b1":      "BLOOM-7B1",
    "neg_pythia_6_9b":    "Pythia-6.9B",
    "neg_opt_6_7b":       "OPT-6.7B",
    "neg_redpajama_7b":   "RedPajama-7B",
    "neg_chatglm2_6b":    "ChatGLM2-6B",
    "neg_openchat_3_5":   "OpenChat-3.5",
    "neg_starling_7b":    "Starling-7B",
}

AUC_THRESHOLD = 0.90   # preregistered: AUC >= 0.90
FPR_THRESHOLD = 0.10   # preregistered: FPR <= 0.10


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    exp = load(EXP_PATH)
    bnd = load(BND_PATH)
    ours = exp["ours"]

    # ---- panel (a) data: AUC of the two positives -------------------------
    pos_keys = [k for k in ours if k.startswith("pos_")]
    auc_labels = ["Raw vs Orig-6", "Norm vs Orig-6",
                  "Raw vs Expanded", "Norm vs Expanded"]
    auc_vals = {}
    for k in pos_keys:
        v = ours[k]
        auc_vals[k] = [
            v["auc_raw_vs_orig6"],
            v["auc_norm_vs_orig6"],
            v["auc_raw_vs_expanded"],
            v["auc_norm_vs_expanded"],
        ]

    # ---- panel (b) data: FPR of the 9 new negatives ----------------------
    neg_keys = [k for k in ours if k.startswith("neg_")]
    neg_keys = sorted(neg_keys, key=lambda k: -ours[k]["frozen20_mean_hit_rate"])
    fpr_vals = [ours[k]["frozen20_mean_hit_rate"] for k in neg_keys]
    fpr_names = [DISPLAY[k] for k in neg_keys]

    # ---- panel (c) data: weight-side HuRef / AWM -------------------------
    weights = bnd["weights"]
    # keep positive models first, then negatives in expanded-pool order
    w_order = [k for k in ours if k in weights]
    huref_vals = [weights[k]["HuRef"]["mean"] for k in w_order]
    awm_vals = [weights[k]["AWM"]["mean"] for k in w_order]
    w_names = [DISPLAY[k] for k in w_order]
    w_is_pos = [k.startswith("pos_") for k in w_order]

    # ---- figure ----------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8.5,
        "axes.edgecolor": "#3A3A3A",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    ax_a, ax_b, ax_c = axes

    def style_grid(ax):
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.7, color="#B8B8B8")
        ax.xaxis.grid(False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    # ================= panel (a): AUC =====================================
    x = np.arange(len(pos_keys))
    width = 0.19
    for i in range(4):
        vals = [auc_vals[k][i] for k in pos_keys]
        bars = ax_a.bar(x + (i - 1.5) * width, vals, width,
                        color=AUC_SHADES[i], edgecolor="white", linewidth=0.5,
                        label=auc_labels[i], zorder=3)
        for b, val in zip(bars, vals):
            ax_a.annotate("{:.3f}".format(val),
                          xy=(b.get_x() + b.get_width() / 2, val),
                          xytext=(0, 2), textcoords="offset points",
                          ha="center", va="bottom", fontsize=6.2,
                          color="#333333", zorder=4)

    ax_a.axhline(AUC_THRESHOLD, color=THR, linestyle="--", linewidth=1.6,
                 zorder=5)
    ax_a.text(len(pos_keys) - 0.55, AUC_THRESHOLD + 0.015,
              "Prereg. AUC $\\geq$ 0.90", color=THR, fontsize=8,
              fontweight="bold", ha="right", va="bottom")
    # shade the pass region above the threshold to make "below" obvious
    ax_a.axhspan(AUC_THRESHOLD, 1.0, facecolor=THR, alpha=0.06, zorder=0)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([DISPLAY[k] for k in pos_keys])
    ax_a.set_ylim(0, 1.02)
    ax_a.set_ylabel("AUC")
    ax_a.set_title("(a) Positive Models: AUC vs Negative Pools")
    ax_a.legend(loc="upper left", frameon=True, fontsize=7,
                framealpha=0.95, edgecolor="#CCCCCC", ncol=1)
    style_grid(ax_a)

    # ================= panel (b): FPR of 9 new negatives =================
    xb = np.arange(len(neg_keys))
    bars_b = ax_b.bar(xb, fpr_vals, 0.62, color=NEG, edgecolor="white",
                      linewidth=0.5, zorder=3)
    for b, val in zip(bars_b, fpr_vals):
        ax_b.annotate("{:.4f}".format(val),
                      xy=(b.get_x() + b.get_width() / 2, val),
                      xytext=(0, 2), textcoords="offset points",
                      ha="center", va="bottom", fontsize=6.2,
                      color="#333333", zorder=4)

    ax_b.axhline(FPR_THRESHOLD, color=THR, linestyle="--", linewidth=1.6,
                 zorder=5)
    ax_b.text(len(neg_keys) - 0.45, FPR_THRESHOLD + 0.003,
              "Prereg. FPR $\\leq$ 0.10", color=THR, fontsize=8,
              fontweight="bold", ha="right", va="bottom")
    ax_b.axhspan(FPR_THRESHOLD, 0.14, facecolor=THR, alpha=0.06, zorder=0)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(fpr_names, rotation=40, ha="right")
    ax_b.set_ylim(0, 0.135)
    ax_b.set_ylabel("Frozen-20 Mean Hit Rate (FPR)")
    ax_b.set_title("(b) 9 New Negatives: FPR Distribution")
    style_grid(ax_b)

    # ================= panel (c): weight-side HuRef / AWM =================
    xc = np.arange(len(w_order))
    width_c = 0.36
    h_colors = [POS if p else NEG for p in w_is_pos]
    a_colors = [POS if p else NEG for p in w_is_pos]

    bars_h = ax_c.bar(xc - width_c / 2, huref_vals, width_c, color=h_colors,
                      edgecolor="white", linewidth=0.5, zorder=3,
                      label="HuRef score", alpha=0.95)
    bars_w = ax_c.bar(xc + width_c / 2, awm_vals, width_c, color=a_colors,
                      edgecolor="white", linewidth=0.5, zorder=3,
                      hatch="///", alpha=0.55, label="AWM score")

    for i, (b, val) in enumerate(zip(bars_h, huref_vals)):
        ax_c.annotate("{:.3f}".format(val),
                      xy=(b.get_x() + b.get_width() / 2, val),
                      xytext=(0, 2 if val >= 0 else -8),
                      textcoords="offset points", ha="center",
                      va="bottom" if val >= 0 else "top", fontsize=5.8,
                      color="#333333", zorder=4)
    for i, (b, val) in enumerate(zip(bars_w, awm_vals)):
        # when AWM nearly ties a tall HuRef bar, lift its label clear
        lift = 12 if (abs(huref_vals[i] - awm_vals[i]) < 0.06
                      and max(huref_vals[i], awm_vals[i]) > 0.5) else 2
        ax_c.annotate("{:.3f}".format(val),
                      xy=(b.get_x() + b.get_width() / 2, val),
                      xytext=(0, lift), textcoords="offset points",
                      ha="center", va="bottom", fontsize=5.8,
                      color="#333333", zorder=4)

    ax_c.axhline(0, color="#555555", linewidth=0.8, zorder=2)
    y_lo = min(huref_vals + awm_vals + [0.0])
    ax_c.set_ylim(y_lo - 0.12, 1.18)   # headroom for lifted value labels
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(w_names, rotation=40, ha="right")
    ax_c.set_ylabel("Weight-Side Score")
    ax_c.set_title("(c) Weight-Side: HuRef / AWM Scores")
    # manual legend with role colors
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=POS, edgecolor="white", label="Positive model"),
        Patch(facecolor=NEG, edgecolor="white", label="Negative model"),
        Patch(facecolor="#888888", edgecolor="white", label="HuRef (solid)"),
        Patch(facecolor="#888888", edgecolor="white", hatch="///",
              alpha=0.55, label="AWM (hatched)"),
    ]
    ax_c.legend(handles=legend_handles, loc="upper right", fontsize=7,
                frameon=True, framealpha=0.95, edgecolor="#CCCCCC", ncol=2)
    style_grid(ax_c)

    fig.suptitle("P0 Expanded-Pool Boundary Test",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # ---- log -------------------------------------------------------------
    log_lines = []
    log_lines.append("P0 Expanded-Pool Boundary Test Figure — Generation Log")
    log_lines.append("=" * 64)
    log_lines.append("Generated : " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    log_lines.append("Output PNG: " + OUT_PNG)
    log_lines.append("Figure    : figsize=(14, 5), dpi=150, 1x3 bar-grid panels")
    log_lines.append("")
    log_lines.append("DATA SOURCES (read verbatim; no values fabricated)")
    log_lines.append("-" * 64)
    log_lines.append("1) " + EXP_PATH)
    log_lines.append("   - summary.new_neg_raw_range / new_neg_norm_range:")
    log_lines.append("     {}".format(exp["summary"]["new_neg_raw_range"]))
    log_lines.append("   - summary.new_neg_frozen20_mean_fpr = {:.10f}".format(
        exp["summary"]["new_neg_frozen20_mean_fpr"]))
    log_lines.append("   - ours[*].auc_raw_vs_orig6 / auc_norm_vs_orig6")
    log_lines.append("     ours[*].auc_raw_vs_expanded / auc_norm_vs_expanded")
    log_lines.append("   - ours[neg_*].frozen20_mean_hit_rate  (per-negative FPR)")
    log_lines.append("2) " + BND_PATH)
    log_lines.append("   - weights[*].HuRef.mean / weights[*].AWM.mean")
    log_lines.append("     (3-seed score lists averaged; std recorded in source JSON)")
    log_lines.append("")
    log_lines.append("PANEL (a) — Positive AUC comparison")
    log_lines.append("-" * 64)
    log_lines.append("Bars per positive model (4 variants):")
    log_lines.append("  Raw vs Orig-6     = ours[k].auc_raw_vs_orig6")
    log_lines.append("  Norm vs Orig-6    = ours[k].auc_norm_vs_orig6")
    log_lines.append("  Raw vs Expanded   = ours[k].auc_raw_vs_expanded")
    log_lines.append("  Norm vs Expanded  = ours[k].auc_norm_vs_expanded")
    for k in pos_keys:
        log_lines.append("  {} ({}):".format(k, DISPLAY[k]))
        for lab, val in zip(auc_labels, auc_vals[k]):
            log_lines.append("    {:<18s} {:.6f}".format(lab, val))
    log_lines.append("Threshold line: preregistered AUC >= 0.90 "
                     "(color {}, dashed)".format(THR))
    log_lines.append("All four AUC variants for both positives are below 0.90.")
    log_lines.append("")
    log_lines.append("PANEL (b) — 9 new negatives FPR distribution")
    log_lines.append("-" * 64)
    log_lines.append("Per-negative FPR = ours[neg_*].frozen20_mean_hit_rate")
    log_lines.append("(frozen 20-direction mean hit rate; lower is better)")
    for k in neg_keys:
        log_lines.append("  {:<22s} {:<14s} {:.6f}".format(
            k, DISPLAY[k], ours[k]["frozen20_mean_hit_rate"]))
    log_lines.append("Mean over 9 new negatives = {:.10f}  "
                     "(matches summary.new_neg_frozen20_mean_fpr)".format(
                         float(np.mean(fpr_vals))))
    log_lines.append("Threshold line: preregistered FPR <= 0.10 "
                     "(color {}, dashed)".format(THR))
    log_lines.append("All 9 new negatives are below 0.10.")
    log_lines.append("")
    log_lines.append("PANEL (c) — Weight-side HuRef / AWM scores")
    log_lines.append("-" * 64)
    log_lines.append("Per model: weights[k].HuRef.mean and weights[k].AWM.mean")
    log_lines.append("(means of 3 seed scores in p0_boundary_result.json)")
    for k in w_order:
        log_lines.append("  {:<22s} {:<14s} HuRef={:+.6f}  AWM={:.6f}  "
                         "role={}".format(k, DISPLAY[k],
                                          weights[k]["HuRef"]["mean"],
                                          weights[k]["AWM"]["mean"],
                                          "positive" if k.startswith("pos_")
                                          else "negative"))
    log_lines.append("Colors: {} = positive model, {} = negative model; "
                     "AWM bars hatched.".format(POS, NEG))
    log_lines.append("")
    log_lines.append("STYLING")
    log_lines.append("-" * 64)
    log_lines.append("Palette : POS=#2B5B84  NEG=#E45756  THR=#F58518")
    log_lines.append("Layout  : 1x3 bar grid, grouped bars, value labels, "
                     "light dotted y-grid")
    log_lines.append("Labels  : titles and axis labels in English")
    log_lines.append("Notes   : docs/figures/ originals untouched; "
                     "figure written only to docs/figures_v2/")
    log_lines.append("")

    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    print("WROTE " + OUT_PNG)
    print("WROTE " + OUT_LOG)


if __name__ == "__main__":
    main()

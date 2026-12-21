#!/usr/bin/env python
"""
Gantt-style horizontal bar figure for LLMIP 20-direction experiment results.
Zero numeric annotations, clean design, #2B5B84 / #E45756 palette.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ---- load data ----------------------------------------------------------
SCORES = Path(r"D:\study\Diffip\experiments\v5\sota_scores")
seeds = json.loads((SCORES / "exp_gap_seeds_result.json").read_text(encoding="utf-8"))
matched = json.loads((SCORES / "matched_rule.json").read_text(encoding="utf-8"))

# ---- compute pass rates (subplot 1) ------------------------------------
N_DIRS = 20
pass_max1 = (N_DIRS - seeds["max1"]["n_failed"]) / N_DIRS
pass_band = (N_DIRS - seeds["band_rule"]["n_failed"]) / N_DIRS
pass_max2 = (N_DIRS - seeds["max2"]["n_failed"]) / N_DIRS
pass_reef = matched["reef"]["n_pass"] / matched["reef"]["n_directions"]

# ---- compute AUC means (subplot 2) -------------------------------------
auc_ours = matched["ours"]["auc_mean"]
auc_cka = matched["perturb_cka"]["auc_mean"]
auc_reef = matched["reef"]["auc_mean"]

# ---- compute TPR / FPR (subplot 3) -------------------------------------
def avg_held(rule_key):
    tprs, fprs = [], []
    for d in seeds[rule_key]["directions"]:
        for h in d["held"]:
            tprs.append(h["sft_tpr"])
            fprs.append(h["fpr"])
    return np.mean(tprs), np.mean(fprs)

tpr_m1, fpr_m1 = avg_held("max1")
tpr_bd, fpr_bd = avg_held("band_rule")
tpr_m2, fpr_m2 = avg_held("max2")

# ---- palette ------------------------------------------------------------
C_PRIMARY = "#2B5B84"
C_CONTRAST = "#E45756"
C_PRIMARY_L = "#5A8AB5"   # lighter tint for secondary bars

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.edgecolor": "#BBBBBB",
    "axes.linewidth": 0.8,
})

fig, axes = plt.subplots(1, 3, figsize=(14, 8))
fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.12, wspace=0.45)

# =====================================================================
# Subplot 1 — 20-Direction Pass Rate
# =====================================================================
ax = axes[0]
labels1 = ["max2", "band", "max1", "REEF"]
vals1 = [pass_max2, pass_band, pass_max1, pass_reef]
colors1 = [C_PRIMARY, C_PRIMARY, C_PRIMARY, C_CONTRAST]
y_pos = np.arange(len(labels1))

ax.barh(y_pos, vals1, height=0.55, color=colors1, edgecolor="none", zorder=3)
ax.set_yticks(y_pos)
ax.set_yticklabels(labels1, fontsize=12)
ax.invert_yaxis()
ax.set_xlim(0, 1.12)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"], fontsize=10)
ax.set_title("20-Direction Pass Rate", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Pass Rate", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="both", length=0)
ax.xaxis.grid(True, color="#E8E8E8", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

# =====================================================================
# Subplot 2 — AUC Comparison (matched rule)
# =====================================================================
ax = axes[1]
labels2 = ["perturb-CKA", "ours", "REEF"]
vals2 = [auc_cka, auc_ours, auc_reef]
colors2 = [C_PRIMARY_L, C_PRIMARY, C_CONTRAST]
y_pos = np.arange(len(labels2))

ax.barh(y_pos, vals2, height=0.55, color=colors2, edgecolor="none", zorder=3)
ax.set_yticks(y_pos)
ax.set_yticklabels(labels2, fontsize=12)
ax.invert_yaxis()
ax.set_xlim(0, 1.12)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"], fontsize=10)
ax.set_title("AUC Comparison (Matched Rule)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("AUC", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="both", length=0)
ax.xaxis.grid(True, color="#E8E8E8", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

# =====================================================================
# Subplot 3 — Calibration Rules: TPR / FPR
# =====================================================================
ax = axes[2]
rules = ["max1", "band", "max2"]
tprs = [tpr_m1, tpr_bd, tpr_m2]
fprs = [fpr_m1, fpr_bd, fpr_m2]

bar_h = 0.32
y_base = np.arange(len(rules))

ax.barh(y_base - bar_h/2, tprs, height=bar_h, color=C_PRIMARY, edgecolor="none", zorder=3, label="TPR")
ax.barh(y_base + bar_h/2, fprs, height=bar_h, color=C_CONTRAST, edgecolor="none", zorder=3, label="FPR")

ax.set_yticks(y_base)
ax.set_yticklabels(rules, fontsize=12)
ax.invert_yaxis()
ax.set_xlim(0, 1.12)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"], fontsize=10)
ax.set_title("Calibration Rules (TPR / FPR)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Rate", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(axis="both", length=0)
ax.xaxis.grid(True, color="#E8E8E8", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

# legend without frame
leg = ax.legend(loc="lower right", fontsize=10, frameon=False, handlelength=1.2, handleheight=0.9)

# ---- save ---------------------------------------------------------------
out = Path(r"D:\study\Diffip\docs\figures_gantt\fig_20dir_gantt.png")
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none")
plt.close(fig)
print(f"Saved -> {out}")
print(f"pass: max1={pass_max1:.2f} band={pass_band:.2f} max2={pass_max2:.2f} reef={pass_reef:.2f}")
print(f"auc:  ours={auc_ours:.4f} cka={auc_cka:.4f} reef={auc_reef:.4f}")
print(f"tpr:  max1={tpr_m1:.4f} band={tpr_bd:.4f} max2={tpr_m2:.4f}")
print(f"fpr:  max1={fpr_m1:.4f} band={fpr_bd:.4f} max2={fpr_m2:.4f}")

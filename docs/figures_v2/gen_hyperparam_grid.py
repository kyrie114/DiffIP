#!/usr/bin/env python3
"""
Generate fig_hyperparam_grid.png - hyperparameter sensitivity (bar-grid style)
for LLMIP: (a) PCA dimension, (b) layer selection, (c) seed rule.

Data sources (verbatim, no fabrication):
  - experiments/v4/results/exp_dim_result.json      -> PCA dimension sweep
  - experiments/v4/results/exp_layers_result.json   -> layer subset sweep
  - experiments/v5/sota_scores/exp_gap_seeds_result.json -> seed-rule comparison

Bar-grid style: grouped bars with horizontal grid, value annotations,
dashed marker on the selected configuration (d=8, even4, max1).
"""

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- paths ----
ROOT = r"D:\study\Diffip"
SRC_DIM = os.path.join(ROOT, "experiments", "v4", "results", "exp_dim_result.json")
SRC_LAY = os.path.join(ROOT, "experiments", "v4", "results", "exp_layers_result.json")
SRC_SEED = os.path.join(ROOT, "experiments", "v5", "sota_scores", "exp_gap_seeds_result.json")
OUT_DIR = os.path.join(ROOT, "docs", "figures_v2")
OUT_PNG = os.path.join(OUT_DIR, "fig_hyperparam_grid.png")
OUT_LOG = os.path.join(OUT_DIR, "fig_hyperparam_grid.log")

SEM_DENOM = math.sqrt(32.0)  # paper convention: SEM = std / sqrt(N), N = 128 held cells / 32 pairs


# ------------------------------------------------------------- load data ----
with open(SRC_DIM, encoding="utf-8") as f:
    dim_data = json.load(f)
with open(SRC_LAY, encoding="utf-8") as f:
    lay_data = json.load(f)
with open(SRC_SEED, encoding="utf-8") as f:
    seed_data = json.load(f)


def dim_metrics(rec):
    """AUC / SFT recall / margin(+SEM) for one exp_dim_result record."""
    dirs = rec["directions"]
    auc = float(np.mean([d["auc_deploy"] for d in dirs]))
    sft = float(np.mean([np.mean(d["held_sft_tpr"]) for d in dirs]))
    margin = float(rec["margin"])
    sem = float(rec["std"]) / SEM_DENOM
    return auc, sft, margin, sem


def lay_metrics(rec):
    """AUC / SFT recall / margin(+SEM) for one exp_layers_result record."""
    dirs = rec["directions"]
    auc = float(np.mean([d["auc_deploy"] for d in dirs]))
    sft = float(np.mean([
        0.5 * (d["held"]["1"]["sft_tpr"] + d["held"]["2"]["sft_tpr"]) for d in dirs
    ]))
    margin = float(rec["margin"])
    sem = float(rec["std"]) / SEM_DENOM
    return auc, sft, margin, sem


def seed_metrics(rule):
    """AUC / SFT recall / n_failed for one exp_gap_seeds_result rule."""
    dirs = rule["directions"]
    auc = float(np.mean([d["auc_deploy"] for d in dirs]))
    sft_vals = [h["sft_tpr"] for d in dirs for h in d["held"]]
    sft = float(np.mean(sft_vals))
    n_failed = int(rule["n_failed"])
    n_pass = int(sum(1 for d in dirs if d["pass"]))
    return auc, sft, n_failed, n_pass, len(dirs)


# (a) PCA dimension
dim_recs = dim_data["records"]
dim_x = [r["dims"] for r in dim_recs]
dim_auc, dim_sft, dim_mar, dim_sem = [], [], [], []
for r in dim_recs:
    a, s, m, e = dim_metrics(r)
    dim_auc.append(a)
    dim_sft.append(s)
    dim_mar.append(m)
    dim_sem.append(e)
DIM_SEL = 8  # chosen_dims from JSON == task-selected config
dim_sel_idx = dim_x.index(DIM_SEL)

# (b) layer selection (control == even4 == default)
LAY_ORDER = ["control", "uniform8", "all", "last4"]
LAY_LABELS = ["Even-4\n(control)", "Uniform-8", "All-32", "Last-4"]
lay_by = {r["subset"]: r for r in lay_data["records"]}
lay_auc, lay_sft, lay_mar, lay_sem = [], [], [], []
for k in LAY_ORDER:
    a, s, m, e = lay_metrics(lay_by[k])
    lay_auc.append(a)
    lay_sft.append(s)
    lay_mar.append(m)
    lay_sem.append(e)
LAY_SEL = "control"  # even4 == control, chosen_subset from JSON
lay_sel_idx = LAY_ORDER.index(LAY_SEL)

# (c) seed rules
SEED_ORDER = ["max1", "band_rule", "max2"]
SEED_LABELS = ["max1", "band", "max2"]
seed_auc, seed_sft, seed_fail, seed_pass = [], [], [], []
seed_ntot = []
for k in SEED_ORDER:
    a, s, nf, npass, ntot = seed_metrics(seed_data[k])
    seed_auc.append(a)
    seed_sft.append(s)
    seed_fail.append(nf)
    seed_pass.append(npass)
    seed_ntot.append(ntot)
SEED_SEL = "max1"
seed_sel_idx = SEED_ORDER.index(SEED_SEL)

# --------------------------------------------------------------- palette ----
C_PRIMARY = "#2B5B84"   # deep blue - Deploy AUC
C_CONTRAST = "#E45756"  # red - twin-axis metric (margin / failed)
C_GREEN = "#97C459"     # green - SFT recall
C_GRID = "#E0E0E0"
C_MARK = "#C0392B"      # dashed marker

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "grid.color": C_GRID,
    "grid.linewidth": 0.6,
})


def style_ax(ax):
    ax.yaxis.grid(True, linestyle="-", alpha=0.75, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 5))
fig.subplots_adjust(wspace=0.40, left=0.055, right=0.935, top=0.84, bottom=0.20)

W = 0.26  # bar width
ANN = dict(fontsize=7.6, fontweight="bold", color="#333333", rotation=90,
           ha="center", va="bottom")

# =============================== (a) PCA dimension =========================
x1 = np.arange(len(dim_x))
style_ax(ax1)
b_auc = ax1.bar(x1 - W, dim_auc, width=W, color=C_PRIMARY,
                edgecolor="white", linewidth=0.7, zorder=3, label="Deploy AUC")
b_sft = ax1.bar(x1, dim_sft, width=W, color=C_GREEN,
                edgecolor="white", linewidth=0.7, zorder=3, label="SFT Recall")
ax1.set_ylim(0.935, 1.075)
ax1.set_xticks(x1)
ax1.set_xticklabels([str(d) for d in dim_x], fontsize=10.5, fontweight="bold")
ax1.set_xlabel("PCA Subspace Dimension d", fontsize=11, fontweight="bold", labelpad=6)
ax1.set_ylabel("AUC / Recall", fontsize=11, fontweight="bold",
               color=C_PRIMARY, labelpad=6)
ax1.set_title("(a)  PCA Dimension Sensitivity", fontsize=13, fontweight="bold", pad=12)

ax1t = ax1.twinx()
b_mar = ax1t.bar(x1 + W, dim_mar, yerr=dim_sem, width=W, color=C_CONTRAST,
                 edgecolor="white", linewidth=0.7, zorder=3,
                 error_kw=dict(elinewidth=1.0, ecolor="#1F2937", capsize=2.5),
                 label="Margin Δ")
ax1t.set_ylim(0.0, 0.24)
ax1t.spines["top"].set_visible(False)
ax1t.set_ylabel("Margin Δ", fontsize=11, fontweight="bold",
                color=C_CONTRAST, labelpad=6)
ax1t.tick_params(axis="y", labelsize=9)

for xi in range(len(dim_x)):
    ax1.text(xi - W, dim_auc[xi] + 0.004, f"{dim_auc[xi]:.4f}", **ANN)
    ax1.text(xi, dim_sft[xi] + 0.004, f"{dim_sft[xi]:.3f}", **ANN)
    ax1t.text(xi + W, dim_mar[xi] + dim_sem[xi] + 0.006, f"{dim_mar[xi]:.3f}", **ANN)

ax1.axvline(dim_sel_idx, color=C_MARK, linestyle=(0, (5, 3)), linewidth=1.5, zorder=2.5)
ax1.annotate("Selected d = 8", xy=(dim_sel_idx, 1.062), ha="center", va="top",
             fontsize=9, fontweight="bold", color=C_MARK,
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_MARK, lw=0.9))

# =============================== (b) layer selection =======================
x2 = np.arange(len(LAY_ORDER))
style_ax(ax2)
ax2.bar(x2 - W, lay_auc, width=W, color=C_PRIMARY,
        edgecolor="white", linewidth=0.7, zorder=3, label="Deploy AUC")
ax2.bar(x2, lay_sft, width=W, color=C_GREEN,
        edgecolor="white", linewidth=0.7, zorder=3, label="SFT Recall")
ax2.set_ylim(0.55, 1.16)
ax2.set_xticks(x2)
ax2.set_xticklabels(LAY_LABELS, fontsize=10, fontweight="bold")
ax2.set_xlabel("Layer Selection Strategy", fontsize=11, fontweight="bold", labelpad=6)
ax2.set_ylabel("AUC / Recall", fontsize=11, fontweight="bold",
               color=C_PRIMARY, labelpad=6)
ax2.set_title("(b)  Layer Selection Sensitivity", fontsize=13, fontweight="bold", pad=12)

ax2t = ax2.twinx()
ax2t.bar(x2 + W, lay_mar, yerr=lay_sem, width=W, color=C_CONTRAST,
         edgecolor="white", linewidth=0.7, zorder=3,
         error_kw=dict(elinewidth=1.0, ecolor="#1F2937", capsize=2.5),
         label="Margin Δ")
ax2t.set_ylim(0.0, 0.36)
ax2t.spines["top"].set_visible(False)
ax2t.set_ylabel("Margin Δ", fontsize=11, fontweight="bold",
                color=C_CONTRAST, labelpad=6)
ax2t.tick_params(axis="y", labelsize=9)

for xi in range(len(LAY_ORDER)):
    ax2.text(xi - W, lay_auc[xi] + 0.012, f"{lay_auc[xi]:.4f}", **ANN)
    ax2.text(xi, lay_sft[xi] + 0.012, f"{lay_sft[xi]:.3f}", **ANN)
    ax2t.text(xi + W, lay_mar[xi] + lay_sem[xi] + 0.014, f"{lay_mar[xi]:.3f}", **ANN)

ax2.axvline(lay_sel_idx, color=C_MARK, linestyle=(0, (5, 3)), linewidth=1.5, zorder=2.5)
ax2.annotate("Selected: even4", xy=(lay_sel_idx, 1.128), ha="center", va="top",
             fontsize=9, fontweight="bold", color=C_MARK,
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_MARK, lw=0.9))

# =============================== (c) seed rules ============================
x3 = np.arange(len(SEED_ORDER))
style_ax(ax3)
ax3.bar(x3 - W, seed_auc, width=W, color=C_PRIMARY,
        edgecolor="white", linewidth=0.7, zorder=3, label="Deploy AUC")
ax3.bar(x3, seed_sft, width=W, color=C_GREEN,
        edgecolor="white", linewidth=0.7, zorder=3, label="SFT Recall")
ax3.set_ylim(0.82, 1.10)
tick_labels = [
    f"{lab}\n{p}/{t} pass" for lab, p, t in zip(SEED_LABELS, seed_pass, seed_ntot)
]
ax3.set_xticks(x3)
ax3.set_xticklabels(tick_labels, fontsize=10, fontweight="bold")
ax3.set_xlabel("Seed Rule", fontsize=11, fontweight="bold", labelpad=6)
ax3.set_ylabel("AUC / Recall", fontsize=11, fontweight="bold",
               color=C_PRIMARY, labelpad=6)
ax3.set_title("(c)  Seed Rule Comparison", fontsize=13, fontweight="bold", pad=12)

ax3t = ax3.twinx()
ax3t.bar(x3 + W, seed_fail, width=W, color=C_CONTRAST,
         edgecolor="white", linewidth=0.7, zorder=3,
         hatch="///", label="Failed Directions")
ax3t.set_ylim(0.0, 4.6)
ax3t.set_yticks([0, 1, 2, 3])
ax3t.spines["top"].set_visible(False)
ax3t.set_ylabel("Failed Directions (of 20)", fontsize=11, fontweight="bold",
                color=C_CONTRAST, labelpad=6)
ax3t.tick_params(axis="y", labelsize=9)

for xi in range(len(SEED_ORDER)):
    ax3.text(xi - W, seed_auc[xi] + 0.004, f"{seed_auc[xi]:.4f}", **ANN)
    ax3.text(xi, seed_sft[xi] + 0.004, f"{seed_sft[xi]:.3f}", **ANN)
    ax3t.text(xi + W, seed_fail[xi] + 0.10, f"{seed_fail[xi]}", **ANN)

ax3.axvline(seed_sel_idx, color=C_MARK, linestyle=(0, (5, 3)), linewidth=1.5, zorder=2.5)
ax3.annotate("Selected: max1", xy=(seed_sel_idx, 1.082), ha="center", va="top",
             fontsize=9, fontweight="bold", color=C_MARK,
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_MARK, lw=0.9))

# ----------------------------------------------------------- shared legend --
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=C_PRIMARY, edgecolor="white", label="Deploy AUC"),
    Patch(facecolor=C_GREEN, edgecolor="white", label="SFT Recall"),
    Patch(facecolor=C_CONTRAST, edgecolor="white", label="Margin Δ"),
    Patch(facecolor=C_CONTRAST, edgecolor="white", hatch="///",
          label="Failed Directions"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=4, fontsize=10.5,
           frameon=False, bbox_to_anchor=(0.5, 0.005),
           handlelength=1.5, handleheight=1.0, columnspacing=2.4)

fig.suptitle("LLMIP Hyperparameter Sensitivity:  PCA Dimension, Layer Selection, Seed Rule",
             fontsize=14.5, fontweight="bold", y=0.975)

os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------- log ----
def fmt(v, n=6):
    return f"{v:.{n}f}"


log = []
log += [
    "fig_hyperparam_grid.png - data provenance & computation log",
    "=" * 68,
    "",
    "OUTPUT:",
    f"  {OUT_PNG}",
    "",
    "DATA SOURCES:",
    f"  [1] {SRC_DIM}",
    "      task prompt pointed at experiments/v5/sota_scores/exp_dim_result.json;",
    "      that path does not exist. Located the only copy at experiments/v4/results/.",
    "      field: records[]  (one entry per PCA dimension)",
    "      field: records[].dims, .margin, .std, .directions[]",
    "      field: chosen_dims (selected configuration)",
    f"  [2] {SRC_LAY}",
    "      task prompt pointed at experiments/v5/sota_scores/exp_layers_result.json;",
    "      that path does not exist. Located the only copy at experiments/v4/results/.",
    "      field: records[]  (one entry per layer subset)",
    "      field: records[].subset, .margin, .std, .directions[]",
    "      field: chosen_subset (selected configuration)",
    f"  [3] {SRC_SEED}",
    "      field: max1 / band_rule / max2",
    "      field: each rule -> n_failed, claim_holds, directions[]",
    "      field: directions[].auc_deploy, .t, .pass, .held[]",
    "",
    "NOTE ON SWEEP GRIDS (task text vs. file contents):",
    "  task text claimed PCA dims d = 4/8/12/16/20/32;",
    "  exp_dim_result.json actually sweeps d = 8/10/15/20/30/40 (dims_compared).",
    "  Figure uses the JSON values verbatim (no fabrication). Selected d = 8 matches.",
    "  task text 'even4' == exp_layers_result.json subset 'control'",
    "  (Even-4 default, layer indices [0, 10, 21, 31] on a 32-layer model;",
    "   see experiments/v5/suite_sota.py label map: control -> 'Even-4 (Default)').",
    "",
    "COMPUTATION (shared by panels a and b):",
    "  Deploy AUC   = mean(directions[].auc_deploy)",
    "  SFT Recall   = mean over directions of mean(held sft_tpr)",
    "                 panel (a): mean(directions[].held_sft_tpr)",
    "                 panel (b): 0.5*(held['1'].sft_tpr + held['2'].sft_tpr)",
    "  Margin d     = records[].margin          (verbatim from JSON)",
    "  SEM          = records[].std / sqrt(32)  (paper convention, fig6 panel d)",
    "",
    "PANEL (a) - PCA Dimension Sensitivity:",
    f"  source: exp_dim_result.json -> records[]   chosen_dims = {dim_data['chosen_dims']} ({dim_data['reason']})",
    f"  {'d':>4}  {'AUC':>10}  {'SFT':>10}  {'Margin':>10}  {'SEM':>10}  selected",
]
for i, d in enumerate(dim_x):
    mark = "  <-- selected" if i == dim_sel_idx else ""
    log.append(f"  {d:>4}  {fmt(dim_auc[i]):>10}  {fmt(dim_sft[i]):>10}  "
               f"{fmt(dim_mar[i]):>10}  {fmt(dim_sem[i]):>10}{mark}")
log += [
    "",
    "PANEL (b) - Layer Selection Sensitivity:",
    f"  source: exp_layers_result.json -> records[]   chosen_subset = {lay_data['chosen_subset']} ({lay_data['reason']})",
    f"  {'subset':>10}  {'AUC':>10}  {'SFT':>10}  {'Margin':>10}  {'SEM':>10}  selected",
]
for i, k in enumerate(LAY_ORDER):
    mark = "  <-- selected (even4)" if i == lay_sel_idx else ""
    log.append(f"  {k:>10}  {fmt(lay_auc[i]):>10}  {fmt(lay_sft[i]):>10}  "
               f"{fmt(lay_mar[i]):>10}  {fmt(lay_sem[i]):>10}{mark}")
log += [
    "",
    "PANEL (c) - Seed Rule Comparison:",
    "  source: exp_gap_seeds_result.json -> {max1, band_rule, max2}",
    "  Deploy AUC   = mean(directions[].auc_deploy)",
    "  SFT Recall   = mean of held[].sft_tpr over all directions and held seeds",
    "  Failed Dir.  = rule.n_failed  (out of 20 anchor->test directions)",
    "  Pass count   = count(directions[].pass == true)",
    f"  {'rule':>10}  {'AUC':>10}  {'SFT':>10}  {'failed':>6}  {'pass':>7}  claim_holds  selected",
]
for i, k in enumerate(SEED_ORDER):
    mark = "  <-- selected" if i == seed_sel_idx else ""
    ch = seed_data[k]["claim_holds"]
    log.append(f"  {k:>10}  {fmt(seed_auc[i]):>10}  {fmt(seed_sft[i]):>10}  "
               f"{seed_fail[i]:>6}  {seed_pass[i]:>4}/{seed_ntot[i]:<2}  {str(ch):>11}{mark}")
log += [
    "",
    "RENDERING:",
    "  style: bar-grid (grouped bars, horizontal grid lines, value annotations)",
    "  panels: 1x3 subplots, figsize (14, 5)",
    "  series: Deploy AUC + SFT Recall on left axis; Margin d / Failed Dir. on twin axis",
    "  marker: dashed vertical line + badge on the selected configuration",
    "          (d = 8, even4 / control, max1)",
    "  colors: Deploy AUC=#2B5B84  SFT Recall=#97C459  Margin/Failed=#E45756",
    "  dpi: 150",
    "  fonts: Segoe UI / Arial / Helvetica / DejaVu Sans",
    "",
    "GENERATED BY: gen_hyperparam_grid.py",
]

with open(OUT_LOG, "w", encoding="utf-8") as f:
    f.write("\n".join(log) + "\n")

print(f"Saved: {OUT_PNG}")
print(f"Saved: {OUT_LOG}")

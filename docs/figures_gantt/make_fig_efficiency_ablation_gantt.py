"""fig_efficiency_ablation_gantt.png — 3-panel gantt-style horizontal bar summary.

Panels:
  1. Efficiency          — runtime + storage, 2 groups x (Ours, REEF)
  2. Hyperparameter Sensitivity — d=8..40 + layer subset + seed rule
  3. Stage 0 Ablation    — clean vs residual CKA center/std separation gap

Style: horizontal bars, zero numeric annotations, palette
#2B5B84 / #E45756 / #97C459 / #F58518.

Data sources (verbatim, no fabrication):
  experiments/v5/sota_scores/measured_fill.json
  experiments/v4/results/exp_dim_result.json
  experiments/v4/results/exp_layers_result.json
  experiments/v5/sota_scores/exp_gap_seeds_result.json   (seed rules)
  experiments/v5/sota_scores/exp_clean_vs_residual_result.json
"""

import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = r"D:\study\Diffip"
SRC_EFF = os.path.join(ROOT, "experiments", "v5", "sota_scores", "measured_fill.json")
SRC_DIM = os.path.join(ROOT, "experiments", "v4", "results", "exp_dim_result.json")
SRC_LAY = os.path.join(ROOT, "experiments", "v4", "results", "exp_layers_result.json")
SRC_SEED = os.path.join(ROOT, "experiments", "v5", "sota_scores", "exp_gap_seeds_result.json")
SRC_S0 = os.path.join(ROOT, "experiments", "v5", "sota_scores", "exp_clean_vs_residual_result.json")
OUT = os.path.join(ROOT, "docs", "figures_gantt", "fig_efficiency_ablation_gantt.png")

BLUE = "#2B5B84"
RED = "#E45756"
GREEN = "#97C459"
ORANGE = "#F58518"
GRID = "#E0E0E0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
})

with open(SRC_EFF, encoding="utf-8") as f:
    eff = json.load(f)["table3_features"]
with open(SRC_DIM, encoding="utf-8") as f:
    dim_data = json.load(f)
with open(SRC_LAY, encoding="utf-8") as f:
    lay_data = json.load(f)
with open(SRC_SEED, encoding="utf-8") as f:
    seed_data = json.load(f)
with open(SRC_S0, encoding="utf-8") as f:
    s0 = json.load(f)

# ------------------------------------------------------------- helpers ----

FLOOR = 0.03  # render floor so order-of-magnitude slivers stay visible


def norm_group(vals):
    """Normalize within a group to max=1 (relative comparison, no numbers)."""
    v = np.asarray(vals, dtype=float)
    m = v.max()
    if m <= 0:
        return np.ones_like(v)
    out = v / m
    return np.maximum(out, FLOOR)


def clean_style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])


fig, axes = plt.subplots(
    3, 1, figsize=(14, 8),
    gridspec_kw={"height_ratios": [1.15, 2.6, 1.15], "hspace": 0.42},
)

bar_h, gap = 0.33, 0.07

# =============================== 1. Efficiency ============================
# Two groups (Runtime, Storage) x two series (Ours, REEF).
# Each group normalized to its own max (units differ); no value labels.

ax = axes[0]
groups1 = ["Runtime\nper chat pair", "Storage\none model"]
raw1 = {
    "Runtime\nper chat pair": [eff["ours_seconds_chat_pair"],
                               eff["reef_seconds_chat_bootstrap"]],
    "Storage\none model": [eff["ours_fingerprint_bytes_one_model"],
                           eff["reef_stored_bytes"]],
}
series1 = [("Ours", BLUE), ("REEF", RED)]

y1 = np.arange(len(groups1))
for si, (name, col) in enumerate(series1):
    off = (si - (len(series1) - 1) / 2.0) * (bar_h + gap)
    vals = [norm_group(raw1[g])[si] for g in groups1]
    ax.barh(y1 + off, vals, height=bar_h, color=col, zorder=3)

ax.set_yticks(y1)
ax.set_yticklabels(groups1, fontsize=11, color="#333333")
ax.invert_yaxis()
ax.set_ylim(len(groups1) - 0.35, -0.65)
ax.set_xlim(0, 1.12)
ax.set_title("Efficiency", fontsize=13, fontweight="bold", pad=10, loc="left")
clean_style(ax)
handles1 = [Patch(facecolor=col, label=name) for name, col in series1]
ax.legend(handles=handles1, loc="lower right", frameon=False, fontsize=10,
          handlelength=1.1, handleheight=0.9, handletextpad=0.5)

# ======================= 2. Hyperparameter Sensitivity ====================
# Three families: PCA dimension d, layer subset, seed rule.
# One bar per config; family encoded by color; selected config in orange.
# Family metrics: margin (d, layers) and pass rate (seed rules). No numbers.

ax = axes[1]

dim_recs = {r["dims"]: r for r in dim_data["records"]}
DIMS = [8, 10, 15, 20, 30, 40]
dim_vals = [dim_recs[d]["margin"] for d in DIMS]
dim_labels = [f"d = {d}" for d in DIMS]

lay_by = {r["subset"]: r for r in lay_data["records"]}
LAY_KEYS = ["control", "uniform8", "all", "last4"]
LAY_LABELS = ["Even-4", "Uniform-8", "All-32", "Last-4"]
lay_vals = [lay_by[k]["margin"] for k in LAY_KEYS]

SEED_KEYS = ["max1", "band_rule", "max2"]
SEED_LABELS = ["max1", "band", "max2"]
seed_vals = [(len(seed_data[k]["directions"]) - seed_data[k]["n_failed"])
             / float(len(seed_data[k]["directions"])) for k in SEED_KEYS]

families = [
    ("Dimension d", dim_labels, norm_group(dim_vals), 8),
    ("Layer subset", LAY_LABELS, norm_group(lay_vals), "control"),
    ("Seed rule", SEED_LABELS, norm_group(seed_vals), "max1"),
]

items = []  # (y, label, value, color, is_header)
ycur = 0.0
for fam_name, labels, vals, sel_key in families:
    sel_idx = (DIMS.index(sel_key) if isinstance(sel_key, int)
               else (LAY_KEYS if fam_name == "Layer subset" else SEED_KEYS).index(sel_key))
    items.append((ycur, fam_name, None, None, True))
    ycur += 1.0
    for i, (lab, val) in enumerate(zip(labels, vals)):
        is_sel = (i == sel_idx)
        items.append((ycur, lab, val, ORANGE if is_sel else BLUE, False))
        ycur += 1.0
    ycur += 0.55  # family gap

bar_rows = [it for it in items if not it[4]]
ys_bar = [it[0] for it in bar_rows]
ax.barh(ys_bar, [it[2] for it in bar_rows], height=0.62,
        color=[it[3] for it in bar_rows], zorder=3)
ax.set_yticks([it[0] for it in items])
ax.set_yticklabels([it[1] for it in items], fontsize=10.5, color="#333333")
for lbl, it in zip(ax.get_yticklabels(), items):
    if it[4]:
        lbl.set_fontweight("bold")
        lbl.set_color("#111111")
        lbl.set_fontsize(11)
ax.invert_yaxis()
ys_all = [it[0] for it in items]
ax.set_ylim(ys_all[-1] + 0.7, -0.7)
ax.set_xlim(0, 1.12)
ax.set_title("Hyperparameter Sensitivity", fontsize=13, fontweight="bold",
             pad=10, loc="left")
clean_style(ax)

handles2 = [
    Patch(facecolor=ORANGE, label="Selected"),
    Patch(facecolor=BLUE, label="Alternative"),
]
ax.legend(handles=handles2, loc="lower right", frameon=False, fontsize=10,
          handlelength=1.1, handleheight=0.9, handletextpad=0.5)

# ============================ 3. Stage 0 Ablation =========================
# Clean (c32) vs Residual, CKA-center and CKA-std separation gaps.

ax = axes[2]
q1 = s0["Q1"]
groups3 = ["CKA center gap", "CKA std gap"]
raw3 = {
    "CKA center gap": [q1["cka_center"]["gap_c32"], q1["cka_center"]["gap_residual"]],
    "CKA std gap": [q1["cka_std"]["gap_c32"], q1["cka_std"]["gap_residual"]],
}
series3 = [("Clean", BLUE), ("Residual", GREEN)]

y3 = np.arange(len(groups3))
for si, (name, col) in enumerate(series3):
    off = (si - (len(series3) - 1) / 2.0) * (bar_h + gap)
    vals = [norm_group(raw3[g])[si] for g in groups3]
    ax.barh(y3 + off, vals, height=bar_h, color=col, zorder=3)

ax.set_yticks(y3)
ax.set_yticklabels(groups3, fontsize=11, color="#333333")
ax.invert_yaxis()
ax.set_ylim(len(groups3) - 0.35, -0.65)
ax.set_xlim(0, 1.12)
ax.set_title("Stage 0 Ablation", fontsize=13, fontweight="bold", pad=10, loc="left")
clean_style(ax)
handles3 = [Patch(facecolor=col, label=name) for name, col in series3]
ax.legend(handles=handles3, loc="lower right", frameon=False, fontsize=10,
          handlelength=1.1, handleheight=0.9, handletextpad=0.5)

fig.subplots_adjust(left=0.125, right=0.985, top=0.94, bottom=0.045)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved:", OUT)

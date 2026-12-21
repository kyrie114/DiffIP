import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

DATA = r"D:\study\Diffip\experiments\v5\sota_scores\summary_metrics.json"
OUT = r"D:\study\Diffip\docs\figures_gantt\fig_main_results_gantt.png"

with open(DATA) as f:
    d = json.load(f)

# palette
COLORS = {
    "LLMIP": "#2B5B84",
    "REEF":  "#E45756",
    "HuRef": "#97C459",
    "AWM":   "#F58518",
}
METHODS = ["LLMIP", "REEF", "HuRef", "AWM"]
KEYMAP = {"LLMIP": "Ours", "REEF": "REEF", "HuRef": "HuRef", "AWM": "AWM"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

fig, axes = plt.subplots(3, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [4, 3, 1.2], "hspace": 0.42})

# ─────────────────────────────────────────────
# Panel 1: AUC by Derivation Type
# ─────────────────────────────────────────────
ax = axes[0]
der_types = ["pruning", "quantization", "finetune", "domain"]
der_labels = ["Pruning", "Quantization", "Finetune", "Domain"]
agg = d["by_role_aggregated"]

bar_h = 0.62
group_gap = 0.85  # gap between derivation-type groups

rows = []  # (y_center, method, value)
y = 0.0
for di, dt in enumerate(der_types):
    for mi, m in enumerate(METHODS):
        val = agg[dt][KEYMAP[m]]["auc_mean"]
        rows.append((y, m, val))
        y += 1.0
    y += group_gap  # gap after each group

ys = [r[0] for r in rows]
vals = [r[2] for r in rows]
cols = [COLORS[r[1]] for r in rows]

ax.barh(ys, vals, height=bar_h, color=cols, zorder=3)

# group label ticks (at group center, left side)
ax.set_yticks([])
ax.set_ylim(y - group_gap + 0.6, -0.9)  # invert so first group (Pruning) at top

# derivation-type group labels on the right margin via text
for di, dt in enumerate(der_types):
    y_start = di * (len(METHODS) + group_gap)
    y_mid = y_start + (len(METHODS) - 1) / 2.0
    ax.text(-0.015, y_mid, der_labels[di], transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=11, fontweight="bold", color="#333333")

ax.set_xlim(0, 1.02)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"], fontsize=9, color="#666666")
ax.set_title("AUC by Derivation Type", fontsize=13, fontweight="bold", pad=10, loc="left")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors="#999999", length=3)
ax.xaxis.grid(True, color="#E8E8E8", linewidth=0.6, zorder=0)

# ─────────────────────────────────────────────
# Panel 2: Camouflage Retention (%)
# ─────────────────────────────────────────────
ax = axes[1]
cam = d["camouflage_test"]
cam_types = ["perm", "aniso_scale", "rot_rmsnorm"]
cam_labels = ["Perm", "Aniso Scale", "Rot RMSNorm"]

rows2 = []
y = 0.0
for ci, ct in enumerate(cam_types):
    for m in METHODS:
        clean = cam[KEYMAP[m]]["clean"]["mean"]
        val = cam[KEYMAP[m]][ct]["mean"] / clean * 100.0
        rows2.append((y, m, val))
        y += 1.0
    y += group_gap

ys2 = [r[0] for r in rows2]
vals2 = [r[2] for r in rows2]
cols2 = [COLORS[r[1]] for r in rows2]

ax.barh(ys2, vals2, height=bar_h, color=cols2, zorder=3)
ax.set_yticks([])
ax.set_ylim(y - group_gap + 0.6, -0.9)  # invert so Perm at top

for ci, ct in enumerate(cam_types):
    y_start = ci * (len(METHODS) + group_gap)
    y_mid = y_start + (len(METHODS) - 1) / 2.0
    ax.text(-0.015, y_mid, cam_labels[ci], transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=11, fontweight="bold", color="#333333")

ax.set_xlim(0, 105)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=9, color="#666666")
ax.set_title("Camouflage Retention", fontsize=13, fontweight="bold", pad=10, loc="left")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors="#999999", length=3)
ax.xaxis.grid(True, color="#E8E8E8", linewidth=0.6, zorder=0)

# ─────────────────────────────────────────────
# Panel 3: TPR at 5% FPR (mean over 4 deriv types)
# ─────────────────────────────────────────────
ax = axes[2]
tpr_vals = {}
for m in METHODS:
    vals_m = [agg[dt][KEYMAP[m]]["tpr_mean"] for dt in der_types]
    tpr_vals[m] = float(np.mean(vals_m))

ys3 = list(range(len(METHODS)))
vals3 = [tpr_vals[m] for m in METHODS]
cols3 = [COLORS[m] for m in METHODS]

ax.barh(ys3, vals3, height=0.62, color=cols3, zorder=3)
ax.set_yticks(ys3)
ax.set_yticklabels(METHODS, fontsize=11, color="#333333")
ax.invert_yaxis()
ax.set_ylim(len(METHODS) - 0.5, -0.6)

ax.set_xlim(0, 1.02)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.00"], fontsize=9, color="#666666")
ax.set_title("TPR at 5% FPR", fontsize=13, fontweight="bold", pad=10, loc="left")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors="#999999", length=3)
ax.xaxis.grid(True, color="#E8E8E8", linewidth=0.6, zorder=0)

# ─────────────────────────────────────────────
# Legend (single, at top)
# ─────────────────────────────────────────────
handles = [Patch(facecolor=COLORS[m], label=m) for m in METHODS]
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.985),
           ncol=4, frameon=False, fontsize=12, handlelength=1.2, handleheight=1.0,
           columnspacing=1.4, handletextpad=0.5)

fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.07)
fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
print("Saved:", OUT)

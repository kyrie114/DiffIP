import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

POOL = r"D:\study\Diffip\experiments\v5\sota_scores\p0_expanded_pool_result.json"
BOUND = r"D:\study\Diffip\experiments\v5\sota_scores\p0_boundary_result.json"
OUT = r"D:\study\Diffip\docs\figures_gantt\fig_p0_gantt.png"

with open(POOL) as f:
    pool = json.load(f)
with open(BOUND) as f:
    bound = json.load(f)

BLUE = "#2B5B84"
RED = "#E45756"
THRESH = "#F58518"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

fig, axes = plt.subplots(
    3, 1, figsize=(14, 8),
    gridspec_kw={"height_ratios": [1.5, 2.1, 3.1], "hspace": 0.52},
)

ours = pool["ours"]


def clean_style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#DDDDDD")
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])


# Panel 1: Positive AUC (4 variants, FuseLLM vs Abel)
ax = axes[0]
variants = [
    ("auc_raw_vs_orig6", "Raw \u00b7 Original"),
    ("auc_norm_vs_orig6", "Norm \u00b7 Original"),
    ("auc_raw_vs_expanded", "Raw \u00b7 Expanded"),
    ("auc_norm_vs_expanded", "Norm \u00b7 Expanded"),
]
series1 = [
    ("pos_fusellm_7b", "FuseLLM", BLUE),
    ("pos_abel_7b_002", "Abel", RED),
]

bar_h, gap = 0.33, 0.07
y = np.arange(len(variants))
for si, (key, name, col) in enumerate(series1):
    off = (si - (len(series1) - 1) / 2.0) * (bar_h + gap)
    vals = [ours[key][vf] for vf, _ in variants]
    ax.barh(y + off, vals, height=bar_h, color=col, zorder=3)

ax.set_yticks(y)
ax.set_yticklabels([lab for _, lab in variants], fontsize=11, color="#333333")
ax.invert_yaxis()
ax.set_ylim(len(variants) - 0.4, -0.6)
ax.set_xlim(0, 0.56)
ax.axvline(0.5, color=THRESH, linestyle="--", linewidth=1.8, zorder=4)
ax.set_title("Positive AUC", fontsize=13, fontweight="bold", pad=10, loc="left")
clean_style(ax)

handles1 = [Patch(facecolor=col, label=name) for _, name, col in series1]
ax.legend(handles=handles1, loc="lower right", frameon=False, fontsize=10,
          handlelength=1.1, handleheight=0.9, handletextpad=0.5)

# Panel 2: New Negatives FPR (9 negatives, descending)
ax = axes[1]
NAME = {
    "neg_openllama_7b_v2": "OpenLLaMA",
    "neg_olmo2_7b": "OLMo",
    "neg_bloom_7b1": "BLOOM",
    "neg_pythia_6_9b": "Pythia",
    "neg_opt_6_7b": "OPT",
    "neg_redpajama_7b": "RedPajama",
    "neg_chatglm2_6b": "ChatGLM",
    "neg_openchat_3_5": "OpenChat",
    "neg_starling_7b": "Starling",
}
neg_items = [
    (NAME[k], v["frozen20_mean_hit_rate"])
    for k, v in ours.items()
    if k.startswith("neg_")
]
neg_items.sort(key=lambda t: t[1], reverse=True)

y = np.arange(len(neg_items))
ax.barh(y, [v for _, v in neg_items], height=0.6, color=BLUE, zorder=3)
ax.set_yticks(y)
ax.set_yticklabels([n for n, _ in neg_items], fontsize=11, color="#333333")
ax.invert_yaxis()
ax.set_ylim(len(neg_items) - 0.4, -0.6)
ax.set_xlim(0, 0.115)
ax.axvline(0.10, color=THRESH, linestyle="--", linewidth=1.8, zorder=4)
ax.set_title("New Negatives FPR", fontsize=13, fontweight="bold", pad=10, loc="left")
clean_style(ax)

# Panel 3: Weight-Side Scores (HuRef / AWM, 11 models)
ax = axes[2]
weights = bound["weights"]
NAME3 = {
    "pos_fusellm_7b": "FuseLLM",
    "pos_abel_7b_002": "Abel",
    **NAME,
}
pos_keys = ["pos_fusellm_7b", "pos_abel_7b_002"]
neg_keys = [k for k in weights if k.startswith("neg_")]
neg_keys.sort(key=lambda k: weights[k]["HuRef"]["mean"], reverse=True)
order = pos_keys + neg_keys

group_gap = 0.9
ys, ycur = [], 0.0
for i in range(len(order)):
    if i == len(pos_keys):
        ycur += group_gap
    ys.append(ycur)
    ycur += 1.0

series3 = [("HuRef", BLUE), ("AWM", RED)]
for si, (met, col) in enumerate(series3):
    off = (si - (len(series3) - 1) / 2.0) * (bar_h + gap)
    vals = [weights[k][met]["mean"] for k in order]
    ax.barh(np.array(ys) + off, vals, height=bar_h, color=col, zorder=3)

ax.set_yticks(ys)
ax.set_yticklabels([NAME3[k] for k in order], fontsize=11, color="#333333")
ax.invert_yaxis()
ax.set_ylim(ys[-1] + 0.6, -0.6)
ax.set_xlim(-0.16, 1.10)
ax.axvline(0.5, color=THRESH, linestyle="--", linewidth=1.8, zorder=4)
ax.set_title("Weight-Side Scores", fontsize=13, fontweight="bold", pad=10, loc="left")
clean_style(ax)

handles3 = [Patch(facecolor=col, label=met) for met, col in series3]
ax.legend(handles=handles3, loc="lower right", frameon=False, fontsize=10,
          handlelength=1.1, handleheight=0.9, handletextpad=0.5)

fig.subplots_adjust(left=0.135, right=0.985, top=0.93, bottom=0.05)
fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
print("Saved:", OUT)

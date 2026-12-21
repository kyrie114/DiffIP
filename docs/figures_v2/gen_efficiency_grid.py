#!/usr/bin/env python3
"""
Generate fig_efficiency_grid.png — efficiency comparison (online runtime + storage)
for LLMIP vs REEF / HuRef / AWM.

Data sources (verbatim, no fabrication):
  - experiments/v5/sota_scores/measured_fill.json  -> efficiency.storage_mb
  - experiments/v5/sota_scores/summary_metrics.json -> camouflage_test.*.online_pair_seconds

Bar-grid style: grouped bars with horizontal grid, value annotations, log scale on storage.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT = r"D:\study\Diffip"
SRC_EFF = os.path.join(ROOT, "experiments", "v5", "sota_scores", "measured_fill.json")
SRC_SUM = os.path.join(ROOT, "experiments", "v5", "sota_scores", "summary_metrics.json")
OUT_DIR = os.path.join(ROOT, "docs", "figures_v2")
OUT_PNG = os.path.join(OUT_DIR, "fig_efficiency_grid.png")
OUT_LOG = os.path.join(OUT_DIR, "fig_efficiency_grid.log")

# ── load data ──────────────────────────────────────────────────────────────────
with open(SRC_EFF, encoding="utf-8") as f:
    eff = json.load(f)["efficiency"]

with open(SRC_SUM, encoding="utf-8") as f:
    cam = json.load(f)["camouflage_test"]

methods = ["LLMIP", "REEF", "HuRef", "AWM"]
key_map = {"LLMIP": "Ours", "REEF": "REEF", "HuRef": "HuRef", "AWM": "AWM"}

# Online runtime: camouflage_test.*.online_pair_seconds
online_sec = [cam[key_map[m]]["online_pair_seconds"] for m in methods]

# Storage: efficiency.storage_mb  (index order = LLMIP, REEF, HuRef, AWM)
storage_mb = eff["storage_mb"]
storage_labels = eff["storage_labels"]

# Sanity: storage labels order matches methods
assert len(storage_mb) == 4 and len(storage_labels) == 4

# ── palette ────────────────────────────────────────────────────────────────────
COLORS = {
    "LLMIP": "#2B5B84",
    "REEF":  "#E45756",
    "HuRef": "#97C459",
    "AWM":   "#F58518",
}
bar_colors = [COLORS[m] for m in methods]

# ── figure ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "grid.color": "#E0E0E0",
    "grid.linewidth": 0.6,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.subplots_adjust(wspace=0.28, left=0.07, right=0.96, top=0.86, bottom=0.16)

x = np.arange(len(methods))
bar_w = 0.52

# ── (a) Online runtime (seconds) — log scale for readability ──────────────────
bars1 = ax1.bar(x, online_sec, width=bar_w, color=bar_colors,
                edgecolor="white", linewidth=0.8, zorder=3)

ax1.set_yscale("log")
ax1.set_ylim(0.03, 800)
ax1.set_xticks(x)
ax1.set_xticklabels(methods, fontsize=11, fontweight="bold")
ax1.set_ylabel("Online Runtime  (seconds, log scale)", fontsize=11, labelpad=8)
ax1.set_title("(a)  Online Pair Runtime", fontsize=13, fontweight="bold", pad=12)

# Horizontal grid lines (bar-grid style)
ax1.yaxis.grid(True, linestyle="-", alpha=0.7, zorder=0)
ax1.xaxis.grid(False)
ax1.set_axisbelow(True)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Value annotations
for bar, val in zip(bars1, online_sec):
    ax1.annotate(f"{val:.2f}s", xy=(bar.get_x() + bar.get_width() / 2, val),
                 xytext=(0, 5), textcoords="offset points",
                 ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold", color="#333333")

# ── (b) Storage (MB) — log scale (large dynamic range) ────────────────────────
bars2 = ax2.bar(x, storage_mb, width=bar_w, color=bar_colors,
                edgecolor="white", linewidth=0.8, zorder=3)

ax2.set_yscale("log")
ax2.set_ylim(0.015, 6000)
ax2.set_xticks(x)
ax2.set_xticklabels(methods, fontsize=11, fontweight="bold")
ax2.set_ylabel("Storage Size  (MB, log scale)", fontsize=11, labelpad=8)
ax2.set_title("(b)  Fingerprint Storage", fontsize=13, fontweight="bold", pad=12)

ax2.yaxis.grid(True, linestyle="-", alpha=0.7, zorder=0)
ax2.xaxis.grid(False)
ax2.set_axisbelow(True)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

# Value annotations with human-readable sub-labels
for bar, val, sub in zip(bars2, storage_mb, storage_labels):
    if val < 1:
        label = f"{val*1024:.0f} KB"
    elif val < 10:
        label = f"{val:.2f} MB"
    else:
        label = f"{val:.0f} MB"
    short = sub.split("\n")[1] if "\n" in sub else ""
    cx = bar.get_x() + bar.get_width() / 2
    # main value right above bar top
    ax2.annotate(label, xy=(cx, val), xytext=(0, 6),
                 textcoords="offset points", ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold", color="#333333")
    # sub-descriptor above the value, light italic
    if short:
        ax2.annotate(short, xy=(cx, val), xytext=(0, 22),
                     textcoords="offset points", ha="center", va="bottom",
                     fontsize=7.5, color="#999999", style="italic")

# ── legend (shared) ────────────────────────────────────────────────────────────
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=COLORS[m], edgecolor="white", label=m) for m in methods]
fig.legend(handles=legend_elements, loc="lower center", ncol=4,
           fontsize=10.5, frameon=False, bbox_to_anchor=(0.5, 0.005),
           handlelength=1.4, handleheight=1.0, columnspacing=2.2)

fig.suptitle("LLMIP Efficiency Comparison:  Runtime vs. Storage",
             fontsize=14, fontweight="bold", y=0.97)

os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ── write log ──────────────────────────────────────────────────────────────────
log_lines = [
    "fig_efficiency_grid.png — data provenance & computation log",
    "=" * 64,
    "",
    "OUTPUT:",
    f"  {OUT_PNG}",
    "",
    "DATA SOURCES:",
    f"  [1] {SRC_EFF}",
    "      field: efficiency.storage_mb  (list of 4 floats, MB)",
    "      field: efficiency.storage_labels (human-readable sub-labels)",
    "      field: efficiency.notes (method descriptions)",
    f"  [2] {SRC_SUM}",
    "      field: camouflage_test.{Ours,REEF,HuRef,AWM}.online_pair_seconds",
    "",
    "METHOD ORDER (both panels): LLMIP, REEF, HuRef, AWM",
    "",
    "PANEL (a) — Online Pair Runtime (seconds, log scale):",
    "  source: summary_metrics.json -> camouflage_test.*.online_pair_seconds",
]
for m, v in zip(methods, online_sec):
    log_lines.append(f"    {m:6s}: {v:.6f} s")
log_lines += [
    "  computation: read verbatim from JSON; no averaging or transformation.",
    "",
    "PANEL (b) — Fingerprint Storage (MB, log scale):",
    "  source: measured_fill.json -> efficiency.storage_mb",
]
for m, v, lab in zip(methods, storage_mb, storage_labels):
    log_lines.append(f"    {m:6s}: {v} MB  ({lab.replace(chr(10), ' | ')})")
log_lines += [
    "  computation: read verbatim from JSON; converted to display label for annotation.",
    "",
    "NOTES FROM SOURCE (efficiency.notes):",
]
for k, v in eff.get("notes", {}).items():
    log_lines.append(f"    {k}: {v}")
log_lines += [
    "",
    "RENDERING:",
    "  style: bar-grid (grouped bars, horizontal grid lines, value annotations)",
    "  scale: log y-axis on both panels (large dynamic range)",
    "  colors: LLMIP=#2B5B84, REEF=#E45756, HuRef=#97C459, AWM=#F58518",
    "  dpi: 150   figsize: (12, 5)",
    "  fonts: Segoe UI / Arial / Helvetica / DejaVu Sans",
    "",
    "GENERATED BY: gen_efficiency_grid.py",
]

with open(OUT_LOG, "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines) + "\n")

print(f"Saved: {OUT_PNG}")
print(f"Saved: {OUT_LOG}")

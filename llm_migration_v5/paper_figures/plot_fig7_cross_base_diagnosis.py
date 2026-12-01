"""Figure 7: Multi-Base Normalized Discrimination Matrix, Variance Diagnosis & Pre/Post-Fix AUC Gains."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from style_config import (
    V5_DIR, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)


def build_fig7():
    setup_publication_style(base_fontsize=9.2)

    sm = load_json(SOTA_DIR / "summary_metrics.json")
    cd = load_json(SOTA_DIR / "cross_base_diagnosis.json")

    fig = plt.figure(figsize=(16.2, 5.4), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.04, 1.08, 1.08], wspace=0.30)

    # =========================================================================
    # PANEL (a): Post-Fix Normalized 4x4 Cross-Base Matrix (summary_metrics.json)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    bases = ["baseA", "baseB", "baseC", "baseD"]
    b_labels = ["Base A\nLlama-2-7B", "Base B\nLlama-3-8B", "Base C\nQwen3-8B", "Base D\nMPT-7B"]
    mat = np.zeros((4, 4))
    for i, bs in enumerate(bases):
        for j, bd in enumerate(bases):
            mat[i, j] = sm["cross_base_matrix"][bs][bd]["mean"]

    vmin_a, vmax_a = float(max(0.0, mat.min() - 0.02)), float(min(1.0, mat.max() + 0.02))
    mid_a = 0.5 * (vmin_a + vmax_a)
    im = ax_a.imshow(mat, cmap="YlGnBu", vmin=vmin_a, vmax=vmax_a)
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            tc = "#FFFFFF" if val > mid_a else PALETTE["ink"]
            ax_a.text(j, i, f"{val:.3f}", ha="center", va="center",
                      fontsize=8.8, fontweight="bold", color=tc)
        ax_a.add_patch(plt.Rectangle((i - 0.48, i - 0.48), 0.96, 0.96,
                                     fill=False, ec=PALETTE["ours"], lw=1.7, zorder=5))

    ax_a.set_xticks(range(4))
    ax_a.set_yticks(range(4))
    ax_a.set_xticklabels(b_labels, fontsize=7.9, fontweight="bold")
    ax_a.set_yticklabels(b_labels, fontsize=7.9, fontweight="bold")
    ax_a.set_xlabel("Target Suspect Cluster", fontsize=9.0, fontweight="bold")
    ax_a.set_ylabel("Source Victim Model", fontsize=9.0, fontweight="bold")
    ax_a.set_title("Normalized 4×4 Cross-Base Discrimination Matrix",
                   fontsize=9.8, fontweight="bold", pad=8)
    cb = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
    cb.set_label(r"Normalized Trajectory Similarity", fontsize=8.2, fontweight="bold")

    # =========================================================================
    # PANEL (b): Root-Cause Layer Profile on Qwen3-8B (Base C) & Variance Disparity
    # Verified numbers: cross_base_diagnosis.json & exp_gap_qwen3_result.json
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_open_axes(ax_b, grid_axis="y")

    q_layers = ["L0", "L12", "L23", "L35"]
    q_sims = [0.998, float(np.exp(-210.0)), float(np.exp(-189.0)), 0.608]
    q_dists = [float(-np.log(0.998)), 210.0, 189.0, float(-np.log(0.608))]

    xb = np.arange(4)
    wb = 0.34
    ax_b.bar(xb - wb / 2, q_sims, width=wb, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++",
             label="Raw Layer Similarity", zorder=3)
    ax_b_t = ax_b.twinx()
    ax_b_t.bar(xb + wb / 2, q_dists, width=wb, facecolor="#FFFFFF", edgecolor="#D62728", lw=1.1, hatch="///",
               label=r"Raw Residual $\delta_{p,\ell}$", zorder=3)
    ax_b_t.set_yscale("log")
    ax_b_t.spines["top"].set_visible(False)

    ax_b.text(0 - wb / 2, 0.998 + 0.025, "0.998", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1F77B4")
    ax_b.text(3 - wb / 2, 0.608 + 0.025, "0.608", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1F77B4")
    ax_b_t.text(1 + wb / 2, 210 * 1.25, r"$\delta$=210", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#D62728")
    ax_b_t.text(2 + wb / 2, 189 * 1.25, r"$\delta$=189", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#D62728")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(q_layers, fontsize=8.0, fontweight="bold")
    ax_b.set_xlim(-0.48, 3.68)
    ax_b.set_ylim(0.0, 1.24)
    ax_b_t.set_ylim(1e-3, 3500)
    ax_b.set_ylabel("Raw Per-Layer Similarity", fontsize=8.8, fontweight="bold", color="#1F77B4")
    ax_b_t.set_ylabel(r"Raw Unnormalized Residual $\delta_{p,\ell}$", fontsize=8.8, fontweight="bold", color="#D62728")
    ax_b.set_title("Base-C Mid-Layer Energy Explosion",
                   fontsize=9.8, fontweight="bold", pad=8)
    lh1, ll1 = ax_b.get_legend_handles_labels()
    lh2, ll2 = ax_b_t.get_legend_handles_labels()
    ax_b_t.legend(lh1 + lh2, ll1 + ll2, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=7.0, frameon=True)

    # =========================================================================
    # PANEL (c): Pre-Fix Raw vs. Post-Fix Normalized Mean ROC AUC Across 4 Bases
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    style_open_axes(ax_c, grid_axis="y")

    roles = ["pruning", "quantization", "finetune", "domain"]

    def _base_mean_auc(b, m):
        return float(np.mean([sm["per_base_role"][b][r][m]["auc"] for r in roles]))

    def _raw_delta_auc(b):
        return float(np.mean([cd["bases"][b]["roles"][r]["raw_mse"]["delta_auc"] for r in roles]))

    xc = np.arange(4)
    wc = 0.175
    ours_pre = [_raw_delta_auc(b) for b in bases]
    ours_norm = [_base_mean_auc(b, "Ours") for b in bases]
    reef_b = [_base_mean_auc(b, "REEF") for b in bases]
    huref_b = [_base_mean_auc(b, "HuRef") for b in bases]
    awm_b = [_base_mean_auc(b, "AWM") for b in bases]

    ax_c.bar(xc - 2.0 * wc, ours_pre, width=wc, facecolor="#FFFFFF", edgecolor="#8C564B", lw=1.1, hatch="|||",
             label=r"Ours Raw MSE", zorder=3)
    ax_c.bar(xc - 1.0 * wc, ours_norm, width=wc, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++",
             label=r"Ours Normalized $1-R_\ell^2$", zorder=3)
    ax_c.bar(xc + 0.0 * wc, reef_b, width=wc, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---",
             label="REEF", zorder=3)
    ax_c.bar(xc + 1.0 * wc, huref_b, width=wc, facecolor="#FFFFFF", edgecolor="#FF7F0E", lw=1.1, hatch="\\\\\\",
             label="HuRef", zorder=3)
    ax_c.bar(xc + 2.0 * wc, awm_b, width=wc, facecolor="#FFFFFF", edgecolor="#9467BD", lw=1.1, hatch="xx",
             label="AWM", zorder=3)

    for i in range(4):
        ax_c.text(xc[i] - 1.0 * wc, ours_norm[i] + 0.014, f"{ours_norm[i]:.3f}",
                  ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1F77B4", rotation=90)
        if i in (2, 3):
            ax_c.annotate(
                "", xy=(xc[i] - 1.0 * wc, ours_norm[i] - 0.01),
                xytext=(xc[i] - 2.0 * wc, ours_pre[i] + 0.01),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["pass"], lw=1.1, connectionstyle="arc3,rad=-0.22"),
                zorder=6
            )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(b_labels, fontsize=7.9, fontweight="bold")
    ax_c.set_ylim(0.0, 1.34)
    ax_c.set_ylabel("Mean ROC AUC Across 4 Roles", fontsize=8.8, fontweight="bold")
    ax_c.set_title("Pre-Fix Raw vs. Post-Fix Normalized Mean ROC AUC",
                   fontsize=9.8, fontweight="bold", pad=8)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=6.4, frameon=True)

    fig.subplots_adjust(bottom=0.16, top=0.86, left=0.05, right=0.98)
    save_figure(fig, "fig7_cross_base_diagnosis")


if __name__ == "__main__":
    build_fig7()

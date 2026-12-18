"""Figure 7: Multi-Base Normalized Discrimination Matrix, Variance Diagnosis & Pre/Post-Fix AUC Gains."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from style_config import (
    V5_DIR, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)
from audit_figures import audit_figure


def build_fig7():
    setup_publication_style(base_fontsize=10.3)

    sm = load_json(SOTA_DIR / "summary_metrics.json")
    cd = load_json(SOTA_DIR / "cross_base_diagnosis.json")

    fig = plt.figure(figsize=(9.15, 3.65), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.00, 0.96, 1.12], wspace=0.66)

    # =========================================================================
    # PANEL (a): Post-Fix Normalized 4x4 Cross-Base Matrix (summary_metrics.json)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    bases = ["baseA", "baseB", "baseC", "baseD"]
    b_labels = ["Base A\nLlama2", "Base B\nLlama3", "Base C\nQwen3", "Base D\nMPT-7B"]
    b_short = ["A\nLlama2", "B\nLlama3", "C\nQwen3", "D\nMPT"]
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
                      fontsize=10.0, fontweight="bold", color=tc)
        ax_a.add_patch(plt.Rectangle((i - 0.48, i - 0.48), 0.96, 0.96,
                                     fill=False, ec=PALETTE["ours"], lw=1.7, zorder=5))

    ax_a.set_xticks(range(4))
    ax_a.set_yticks(range(4))
    ax_a.set_xticklabels(b_short, fontsize=10.0, fontweight="bold")
    ax_a.set_yticklabels(["Base A", "Base B", "Base C", "Base D"], fontsize=10.0, fontweight="bold")
    ax_a.set_xlabel("Target Cluster", fontsize=10.4, fontweight="bold")
    ax_a.set_ylabel("Source Victim", fontsize=10.4, fontweight="bold")
    ax_a.set_title("Cross-Base Matrix", fontsize=11.0, fontweight="bold", pad=8)
    cb = fig.colorbar(im, ax=ax_a, fraction=0.044, pad=0.025)
    cb.ax.tick_params(labelsize=10.0)
    cb.set_label(r"$S_{\mathrm{norm}}$", fontsize=10.2, fontweight="bold", labelpad=2)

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
    wb = 0.36
    ax_b.bar(xb - 0.20, q_sims, width=wb, color="#2B5B84", edgecolor="#FFFFFF", lw=0.6,
             label="Layer Sim.", zorder=3)
    ax_b_t = ax_b.twinx()
    ax_b_t.bar(xb + 0.20, q_dists, width=wb, color="#C94A4A", edgecolor="#FFFFFF", lw=0.6,
               label=r"Residual $\delta_{p,\ell}$", zorder=3)
    ax_b_t.set_yscale("log")
    ax_b_t.spines["top"].set_visible(False)
    ax_b_t.tick_params(axis="x", bottom=False, labelbottom=False, labelsize=10.0)

    ax_b.text(0 - 0.20, 0.998 + 0.030, "0.998", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#2B5B84")
    ax_b.text(3 - 0.20, 0.608 + 0.030, "0.608", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#2B5B84")
    ax_b_t.text(1 + 0.20, 210 * 1.45, "210", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#C94A4A")
    ax_b_t.text(2 + 0.20, 189 * 1.45, "189", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#C94A4A")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(q_layers, fontsize=10.0, fontweight="bold")
    ax_b.tick_params(axis="y", labelsize=10.0)
    ax_b_t.tick_params(axis="y", labelsize=10.0)
    ax_b.set_xlim(-0.52, 3.62)
    ax_b.set_ylim(0.0, 1.45)
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b_t.set_ylim(1e-3, 9e4)
    ax_b_t.set_yticks([1e-2, 1e0, 1e2, 1e4])
    ax_b.set_xlabel("Qwen3-8B Layer", fontsize=10.4, fontweight="bold")
    ax_b.set_ylabel("Layer Sim.", fontsize=10.4, fontweight="bold", color="#2B5B84", labelpad=2)
    ax_b_t.set_ylabel(r"Residual $\delta_{p,\ell}$", fontsize=10.4, fontweight="bold", color="#C94A4A", labelpad=2)
    ax_b.set_title("Base-C Energy Explosion", fontsize=11.0, fontweight="bold", pad=8)
    lh1, ll1 = ax_b.get_legend_handles_labels()
    lh2, ll2 = ax_b_t.get_legend_handles_labels()
    ax_b_t.legend(lh1 + lh2, ll1 + ll2, loc="upper center", bbox_to_anchor=(0.50, 1.00),
                  ncol=2, fontsize=10.0, frameon=True, columnspacing=0.6, handlelength=1.1, handletextpad=0.3, borderpad=0.22)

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
    wc = 0.165
    ours_pre = [_raw_delta_auc(b) for b in bases]
    ours_norm = [_base_mean_auc(b, "Ours") for b in bases]
    reef_b = [_base_mean_auc(b, "REEF") for b in bases]
    huref_b = [_base_mean_auc(b, "HuRef") for b in bases]
    awm_b = [_base_mean_auc(b, "AWM") for b in bases]

    ax_c.bar(xc - 2.0 * wc, ours_pre, width=wc, color="#8C564B", edgecolor="#FFFFFF", lw=0.5,
             label="Ours Raw", zorder=3)
    ax_c.bar(xc - 1.0 * wc, ours_norm, width=wc, color="#2B5B84", edgecolor="#FFFFFF", lw=0.5,
             label="Ours Norm.", zorder=3)
    ax_c.bar(xc + 0.0 * wc, reef_b, width=wc, color="#2A9D8F", edgecolor="#FFFFFF", lw=0.5,
             label="REEF", zorder=3)
    ax_c.bar(xc + 1.0 * wc, huref_b, width=wc, color="#E68A2E", edgecolor="#FFFFFF", lw=0.5,
             label="HuRef", zorder=3)
    ax_c.bar(xc + 2.0 * wc, awm_b, width=wc, color="#7A68A6", edgecolor="#FFFFFF", lw=0.5,
             label="AWM", zorder=3)

    for i in range(4):
        ax_c.text(xc[i] - 1.0 * wc, ours_norm[i] + 0.020, f"{ours_norm[i]:.3f}",
                  ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#2B5B84", rotation=90)
        if i in (2, 3):
            ax_c.annotate(
                "", xy=(xc[i] - 1.0 * wc, ours_norm[i] - 0.015),
                xytext=(xc[i] - 2.0 * wc, ours_pre[i] + 0.015),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["pass"], lw=1.4, connectionstyle="arc3,rad=-0.22"),
                zorder=6
            )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(b_short, fontsize=10.0, fontweight="bold")
    ax_c.tick_params(axis="y", labelsize=10.0)
    ax_c.set_ylim(0.0, 1.72)
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_xlabel("Base Cluster", fontsize=10.4, fontweight="bold")
    ax_c.set_ylabel("Mean ROC AUC", fontsize=10.4, fontweight="bold", labelpad=2)
    ax_c.set_title("Pre/Post-Fix Mean AUC", fontsize=11.0, fontweight="bold", pad=8)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, 1.00), ncol=2, fontsize=10.0,
                frameon=True, columnspacing=0.6, handlelength=1.1, handletextpad=0.3, borderpad=0.20)

    fig.subplots_adjust(bottom=0.19, top=0.90, left=0.080, right=0.985)
    audit_figure(fig, "fig7_cross_base_diagnosis", print_width_in=6.44, min_eff_pt=6.8)
    save_figure(fig, "fig7_cross_base_diagnosis", tight_pad=0.06)


if __name__ == "__main__":
    build_fig7()

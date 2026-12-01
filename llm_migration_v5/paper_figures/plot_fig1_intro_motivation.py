"""Figure 1 (Introduction Motivation): Hatched IEEE TIFS Style Matching GMFIP & Figs. 3-7."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from style_config import PALETTE, setup_publication_style, style_open_axes, save_figure


def build_fig1_motivation():
    setup_publication_style(base_fontsize=9.2)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 4.65), dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.26}
    )

    # =========================================================================
    # PANEL (a): Clean Representations (REEF) vs. Paired Perturbation (DiffIP-LLM)
    # =========================================================================
    style_open_axes(ax1, grid_axis="x")
    rows = [
        ("SparseGPT (Prune)",     0.980, 0.559, True),
        ("Llama-2-chat (SFT)",    0.968, 0.363, True),
        ("Chinese-LLaMA-2 (CPT)", 0.966, 0.311, True),
        ("CodeLlama (CPT)",       0.957, 0.268, True),
        ("Llama-1-7B (Indep.)",   0.970, 0.253, False),
        ("OpenLLaMA-7B (Indep.)", 0.950, 0.253, False),
        ("Llama-3-8B (Indep.)",   0.947, 0.254, False),
        ("MPT-7B (Indep.)",       0.940, 0.253, False),
        ("Qwen2.5-7B (Indep.)",   0.923, 0.254, False),
        ("Baichuan-7B (Indep.)",  0.069, 0.252, False),
    ]
    n_rows = len(rows)
    y = np.arange(n_rows)[::-1]
    h = 0.35

    reef_vals = [r[1] for r in rows]
    ours_vals = [r[2] for r in rows]

    # Subtle rose band separating hard independent negatives below row index 3 (y <= 5)
    ax1.axhspan(-0.5, 5.5, color="#FDF2F2", alpha=0.85, zorder=0)
    ax1.axhline(5.5, color="#94A3B8", ls="--", lw=0.9, zorder=1)
    ax1.axvline(0.254, color="#1F77B4", ls="--", lw=1.05, alpha=0.75, zorder=2)

    bars_r = ax1.barh(
        y + h / 2, reef_vals, height=h, facecolor="#FFFFFF", edgecolor="#2CA02C",
        linewidth=1.1, hatch="////", label="REEF", zorder=3
    )
    bars_o = ax1.barh(
        y - h / 2, ours_vals, height=h, facecolor="#FFFFFF", edgecolor="#1F77B4",
        linewidth=1.1, hatch="+++", label="DiffIP-LLM", zorder=3
    )

    # Selective crisp value callouts highlighting REEF inversion vs DiffIP-LLM margin
    for idx, (name, rv, ov, is_pos) in enumerate(rows):
        yi = y[idx]
        if is_pos:
            ax1.text(ov + 0.014, yi - h / 2, f"{ov:.3f}", va="center", ha="left",
                     fontsize=7.1, fontweight="bold", color="#1B4F72", zorder=4)
        if name == "Llama-2-chat (SFT)":
            ax1.text(rv + 0.014, yi + h / 2, f"{rv:.3f}", va="center", ha="left",
                     fontsize=7.1, fontweight="bold", color="#1E847F", zorder=4)
        elif name == "Llama-1-7B (Indep.)":
            ax1.text(rv + 0.014, yi + h / 2, f"{rv:.3f}", va="center", ha="left",
                     fontsize=7.1, fontweight="bold", color=PALETTE["neg"], zorder=4)

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.0, fontweight="bold")
    for tick_lbl, (_, _, _, is_pos) in zip(ax1.get_yticklabels(), rows):
        tick_lbl.set_color("#1B4F72" if is_pos else PALETTE["neg"])

    ax1.set_xlim(0.0, 1.11)
    ax1.set_ylim(-0.55, n_rows - 0.45)
    ax1.set_xlabel("Raw Similarity to Victim Llama-2-7B", fontsize=8.8, fontweight="bold")
    ax1.set_title("(a) Clean Representations vs. Paired Perturbation", fontsize=9.8, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), ncol=1, fontsize=7.6,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # =========================================================================
    # PANEL (b): Resilience Under White-Box Reparameterizations (Llama-2-7b-chat)
    # =========================================================================
    style_open_axes(ax2, grid_axis="y")
    groups = ["Clean", "Aniso-Scale", r"Rot+RMSNorm $\gamma'$"]
    x2 = np.arange(len(groups))
    w2 = 0.175

    series_b = [
        ("HuRef",      [0.9959, 0.3153, 0.5248], "#FF7F0E", "\\\\\\"),
        ("AWM",        [0.9993, 0.2184, 0.0362], "#9467BD", "xx"),
        ("REEF",       [0.9676, 0.9104, 0.9410], "#2CA02C", "////"),
        ("DiffIP-LLM", [0.634905, 0.6025000555, 0.6201], "#1F77B4", "+++"),
    ]

    ax2.axhline(0.970, color="#2CA02C", ls=":", lw=1.35, label="REEF neg. 0.970", zorder=2)
    ax2.axhline(0.379, color="#1F77B4", ls="--", lw=1.25, label="Ours neg. 0.379", zorder=2)

    for idx, (lbl, vals, ec, ht) in enumerate(series_b):
        offset = (idx - 1.5) * w2
        ax2.bar(x2 + offset, vals, width=w2, facecolor="#FFFFFF", edgecolor=ec,
                linewidth=1.1, hatch=ht, label=lbl, zorder=3)
        for bi, v in enumerate(vals):
            if lbl == "DiffIP-LLM":
                ax2.text(x2[bi] + offset, v + 0.020, f"{v:.3f}", ha="center", va="bottom",
                         fontsize=7.0, fontweight="bold", color="#1B4F72", zorder=4)
            elif bi >= 1 and lbl in ("HuRef", "AWM"):
                ax2.text(x2[bi] + offset, v + 0.020, f"{v:.2f}", ha="center", va="bottom",
                         fontsize=7.0, fontweight="bold", color=ec, zorder=4)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=8.3, fontweight="bold")
    ax2.set_ylim(0.0, 1.24)
    ax2.set_ylabel("Similarity on Llama-2-7b-chat", fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) Resilience Under White-Box Reparameterizations", fontsize=9.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=7.0,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", columnspacing=0.9)

    fig.subplots_adjust(left=0.145, right=0.99, top=0.91, bottom=0.14, wspace=0.25)
    save_figure(fig, "fig1_intro_motivation")
    plt.close(fig)


if __name__ == "__main__":
    build_fig1_motivation()

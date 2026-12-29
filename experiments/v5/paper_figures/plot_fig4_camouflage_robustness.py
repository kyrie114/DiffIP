"""Figure 4: Robustness Against White-Box Weight Camouflage, Nonlinear Transforms & Dose Mixing."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from style_config import (
    SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)
from audit_figures import audit_figure


def build_fig4():
    setup_publication_style(base_fontsize=10.5)

    camo = load_json(SOTA_DIR / "camouflage_test.json")
    meas = load_json(SOTA_DIR / "measured_fill.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(9.0, 3.70), dpi=300,
        gridspec_kw={"width_ratios": [1.01, 0.95, 1.28], "wspace": 0.48},
    )
    halo = [pe.withStroke(linewidth=2.2, foreground="#FFFFFF", alpha=0.92)]

    # =========================================================================
    # PANEL (a): Retention under White-Box & Feature Reparameterization Attacks
    # =========================================================================
    style_open_axes(ax1, grid_axis="y")
    attacks = ["Clean", "Perm.", "Aniso\nScale", "Rot+\nNorm"]
    x1 = np.arange(len(attacks))
    w1 = 0.18
    step1 = 0.205

    def _ret(method_key, k):
        c0 = camo[method_key]["clean"]["mean"]
        return camo[method_key][k]["mean"] / c0 * 100.0

    series_a = [
        ("Ours",  [_ret("Ours", "clean"),  _ret("Ours", "perm"),  _ret("Ours", "aniso_scale"),  _ret("Ours", "rot_rmsnorm")],  "#2B5B84"),
        ("REEF",  [_ret("REEF", "clean"),  _ret("REEF", "perm"),  _ret("REEF", "aniso_scale"),  _ret("REEF", "rot_rmsnorm")],  "#2A9D8F"),
        ("HuRef", [_ret("HuRef", "clean"), _ret("HuRef", "perm"), _ret("HuRef", "aniso_scale"), _ret("HuRef", "rot_rmsnorm")], "#E68A2E"),
        ("AWM",   [_ret("AWM", "clean"),   _ret("AWM", "perm"),   _ret("AWM", "aniso_scale"),   _ret("AWM", "rot_rmsnorm")],   "#7A68A6"),
    ]

    for idx, (lbl, vals, col) in enumerate(series_a):
        offset = (idx - 1.5) * step1
        ax1.bar(x1 + offset, vals, width=w1, color=col, edgecolor="#FFFFFF", lw=0.6, label=lbl, zorder=3)
        for bi, val in enumerate(vals):
            if bi >= 2 and val < 65.0:
                xnudge = -0.065 if idx == 2 else 0.065
                ax1.text(x1[bi] + offset + xnudge, val + 3.0, f"{val:.1f}%", ha="center", va="bottom",
                         fontsize=10.0, fontweight="bold", color=PALETTE["neg"], rotation=90).set_path_effects(halo)
            elif bi in (2, 3) and lbl == "REEF":
                ax1.text(x1[bi] + offset + 0.065, val + 3.0, r"$\times$<neg", ha="center", va="bottom",
                         fontsize=10.0, fontweight="bold", color=PALETTE["neg"], rotation=90).set_path_effects(halo)
            elif bi in (2, 3) and lbl == "Ours":
                ax1.text(x1[bi] + offset - 0.065, val + 3.0, f"{val:.1f}%", ha="center", va="bottom",
                         fontsize=10.0, fontweight="bold", color=PALETTE["ours"], rotation=90).set_path_effects(halo)

    ax1.axhline(100.0, color=PALETTE["muted"], ls="--", lw=1.0, alpha=0.75, zorder=2)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(attacks, fontsize=10.0, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=10.0)
    ax1.set_ylim(0.0, 162.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax1.set_ylabel("Score Retention %", fontsize=10.6, fontweight="bold")
    ax1.set_title("White-Box Reparam.", fontsize=11.0, fontweight="bold", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=10.0,
               frameon=True, columnspacing=0.9, handletextpad=0.4, borderpad=0.28)

    # =========================================================================
    # PANEL (b): 9 Feature-Space Nonlinear Transforms (Horizontal Dot-Stems)
    # =========================================================================
    style_open_axes(ax2, grid_axis="x")
    nl_rows = [
        ("Identity", 0.363, 0.006, True),
        ("f2: Block64+sqrt", 0.373, 0.007, True),
        ("f1: tanh", 0.371, 0.007, True),
        ("f2: Low-Rank tanh", 0.364, 0.006, True),
        ("f1: Signed sqrt", 0.362, 0.006, True),
        ("f1: Perm+sqrt", 0.362, 0.006, True),
        ("f3: LayerMix", 0.362, 0.005, True),
        ("f3: LayerPow", 0.356, 0.005, True),
        ("f1: Scale+tanh", 0.353, 0.006, True),
        ("f1: Signed sq.", 0.344, 0.006, False),
    ]
    y2 = np.arange(len(nl_rows))[::-1]
    ax2.axvspan(0.363 - 0.018, 0.363 + 0.018, color=PALETTE["ours_light"], alpha=0.7,
                label=r"$\pm 0.018$ band", zorder=1)
    ax2.axvline(0.254, color=PALETTE["neg"], ls="--", lw=1.4, label="Unrel. Floor", zorder=4)

    for yi, (lbl, sv, sd, ok) in zip(y2, nl_rows):
        col = "#2A9D8F" if yi == len(nl_rows) - 1 else ("#2B5B84" if ok else "#E68A2E")
        ax2.hlines(yi, 0.22, sv, color=col, lw=2.2, alpha=0.85, zorder=2)
        ax2.errorbar(sv, yi, xerr=sd, fmt="o", ms=5.6, color=col, mec="#FFFFFF", mew=0.8,
                     ecolor="#1F2937", elinewidth=1.1, capsize=2.5, zorder=4)
        ax2.text(sv + sd + 0.005, yi, f"{sv:.3f}", ha="left", va="center",
                 fontsize=10.0, fontweight="bold", color=PALETTE["ink"], zorder=6)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in nl_rows], fontsize=10.0, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=10.0)
    ax2.set_xlim(0.22, 0.452)
    ax2.set_xticks([0.25, 0.30, 0.35, 0.40])
    ax2.set_xlabel("Trajectory Similarity S", fontsize=10.6, fontweight="bold")
    ax2.set_title("9 Nonlinear Transforms", fontsize=11.0, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.46, -0.22), ncol=2, fontsize=10.0,
               frameon=True, columnspacing=0.9, handletextpad=0.4, borderpad=0.28)

    # =========================================================================
    # PANEL (c): Marginal Equalization & Equal-RMS Mixing Dose Curve
    # =========================================================================
    style_open_axes(ax3, grid_axis="y")
    f5 = meas["fig5a"]
    idx_keep = [0, 3, 4, 5, 6, 7]
    c_labels = ["Clean", "Rank-\nGauss", "25%\nMix", "50%\nMix", "75%\nMix", "Shuf."]
    c_sims = [f5["sims"][i] for i in idx_keep]
    c_stds = [f5["stds"][i] for i in idx_keep]
    c_cols = ["#2B5B84", "#2A9D8F", "#2E86AB", "#7A68A6", "#8C564B", "#C94A4A"]

    x3 = np.arange(len(c_labels))
    ax3.bar(x3, c_sims, yerr=c_stds, width=0.58, color=c_cols, edgecolor="#FFFFFF", lw=0.6,
            capsize=3.0, error_kw={"elinewidth": 1.1, "ecolor": "#1F2937", "zorder": 5}, zorder=3)
    ax3.axhline(0.2533, color=PALETTE["neg"], ls="--", lw=1.4, label="Unrel. Floor", zorder=4)
    ax3.axhspan(0.234, 0.274, color=PALETTE["neg_light"], alpha=0.45, label=r"Floor $\pm 0.020$", zorder=1)

    for xi, sv, sd in zip(x3, c_sims, c_stds):
        ax3.text(xi, sv + sd + 0.006, f"{sv:.3f}", ha="center", va="bottom",
                 fontsize=10.0, fontweight="bold",
                 color=PALETTE["neg"] if xi == 5 else PALETTE["ink"], zorder=6)

    ax3.set_xticks(x3)
    ax3.set_xticklabels(c_labels, fontsize=9.6, fontweight="bold", linespacing=1.06)
    ax3.set_xlim(-0.58, len(c_labels) - 0.42)
    ax3.tick_params(axis="y", labelsize=10.0)
    ax3.set_ylim(0.20, 0.455)
    ax3.set_yticks([0.20, 0.25, 0.30, 0.35, 0.40, 0.45])
    ax3.set_ylabel("Trajectory Similarity S", fontsize=10.6, fontweight="bold")
    ax3.set_title("RankGauss & Equal-RMS Mix", fontsize=11.0, fontweight="bold", pad=8)
    ax3.legend(loc="upper right", fontsize=10.0, frameon=True, borderpad=0.3)

    fig.subplots_adjust(bottom=0.25, top=0.90, left=0.065, right=0.988)
    res = audit_figure(fig, "fig4_camouflage_robustness", print_width_in=6.44, min_eff_pt=6.8)
    pdf_p, _ = save_figure(fig, "fig4_camouflage_robustness", tight_pad=0.06)
    import shutil
    from style_config import ROOT
    shutil.copyfile(pdf_p, ROOT / "paper_overleaf" / "figures" / pdf_p.name)
    print("FIG4_PASSED", res["passed"])


if __name__ == "__main__":
    build_fig4()

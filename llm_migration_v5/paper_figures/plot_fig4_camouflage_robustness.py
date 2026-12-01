"""Figure 4: Robustness Against White-Box Weight Camouflage, Nonlinear Transforms & Dose Mixing."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from style_config import (
    V5_DIR, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)


def build_fig4():
    setup_publication_style(base_fontsize=9.2)

    camo = load_json(SOTA_DIR / "camouflage_test.json")
    meas = load_json(SOTA_DIR / "measured_fill.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.4, 5.2), dpi=300,
                                        gridspec_kw={"width_ratios": [1.05, 1.05, 1.05], "wspace": 0.30})

    # =========================================================================
    # PANEL (a): Retention under White-Box & Feature Reparameterization Attacks
    # =========================================================================
    style_open_axes(ax1, grid_axis="y")
    attacks = ["Clean", "Perm.", "Aniso Scale", "Rot + RMSNorm"]
    x1 = np.arange(len(attacks))
    w1 = 0.165

    def _ret(method_key, k):
        c0 = camo[method_key]["clean"]["mean"]
        return camo[method_key][k]["mean"] / c0 * 100.0

    # Ours (Norm 1-R^2), REEF, HuRef, AWM retention (%) under white-box attacks
    series_a = [
        ("Ours", [_ret("Ours", "clean"), _ret("Ours", "perm"), _ret("Ours", "aniso_scale"), _ret("Ours", "rot_rmsnorm")], "#FFFFFF", "#1F77B4", "+++"),
        ("REEF", [_ret("REEF", "clean"), _ret("REEF", "perm"), _ret("REEF", "aniso_scale"), _ret("REEF", "rot_rmsnorm")], "#FFFFFF", "#2CA02C", "---"),
        ("HuRef", [_ret("HuRef", "clean"), _ret("HuRef", "perm"), _ret("HuRef", "aniso_scale"), _ret("HuRef", "rot_rmsnorm")], "#FFFFFF", "#FF7F0E", "\\\\\\"),
        ("AWM", [_ret("AWM", "clean"), _ret("AWM", "perm"), _ret("AWM", "aniso_scale"), _ret("AWM", "rot_rmsnorm")], "#FFFFFF", "#9467BD", "xx"),
    ]

    for idx, (lbl, vals, fcol, ecol, hatch) in enumerate(series_a):
        offset = (idx - 1.5) * w1
        bars = ax1.bar(x1 + offset, vals, width=w1, facecolor=fcol, edgecolor=ecol, linewidth=1.1,
                       hatch=hatch, label=lbl, zorder=3)
        for bi, val in enumerate(vals):
            if bi >= 2 and val < 65.0:
                ax1.text(x1[bi] + offset, val + 2.2, f"{val:.1f}%", ha="center", va="bottom",
                         fontsize=6.8, fontweight="bold", color=PALETTE["neg"], rotation=90)
            elif bi in (2, 3) and lbl == "REEF":
                ax1.text(x1[bi] + offset, val + 2.2, r"$\times$ < neg", ha="center", va="bottom",
                         fontsize=6.6, fontweight="bold", color=PALETTE["neg"], rotation=90)
            elif bi in (2, 3) and lbl.startswith("Ours"):
                ax1.text(x1[bi] + offset, val + 2.0, f"{val:.1f}%", ha="center", va="bottom",
                         fontsize=6.9, fontweight="bold", color=PALETTE["ours"], rotation=90)

    ax1.axhline(100.0, color=PALETTE["muted"], ls="--", lw=0.95, alpha=0.7, zorder=2)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(attacks, fontsize=7.9, fontweight="bold")
    ax1.set_ylim(0.0, 136.0)
    ax1.set_ylabel("Score Retention %", fontsize=9.0, fontweight="bold")
    ax1.set_title("White-Box & Activation Reparameterization", fontsize=10.2, fontweight="bold", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=7.3, frameon=True)

    # =========================================================================
    # PANEL (b): 9 Feature-Space Nonlinear Transforms (Exp C Verified Table)
    # =========================================================================
    style_open_axes(ax2, grid_axis="x")
    # Exact verified values from llm_migration_v4/实验ABC结果.md lines 99-108
    nl_rows = [
        ("Identity", 0.363, 0.006, "32/32", True),
        ("f2: Block64 + sqrt", 0.373, 0.007, "32/32", True),
        ("f1: tanh", 0.371, 0.007, "32/32", True),
        ("f2: Low-Rank tanh", 0.364, 0.006, "32/32", True),
        ("f1: Signed sqrt", 0.362, 0.006, "32/32", True),
        ("f1: Perm + sqrt", 0.362, 0.006, "32/32", True),
        ("f3: LayerMix", 0.362, 0.005, "32/32", True),
        ("f3: LayerPow", 0.356, 0.005, "32/32", True),
        ("f1: Scale + tanh", 0.353, 0.006, "32/32", True),
        ("f1: Signed square", 0.344, 0.006, "31/32", False),
    ]
    y2 = np.arange(len(nl_rows))[::-1]
    sims2 = [r[1] for r in nl_rows]
    stds2 = [r[2] for r in nl_rows]
    fcols2 = ["#FFFFFF" for _ in nl_rows]
    ecols2 = ["#1F77B4" if r[4] else "#FF7F0E" for r in nl_rows]
    hatches2 = ["+++" if r[4] else "\\\\\\" for r in nl_rows]
    fcols2[0], ecols2[0], hatches2[0] = "#FFFFFF", "#2CA02C", "///"

    ax2.axvspan(0.363 - 0.018, 0.363 + 0.018, color=PALETTE["ours_light"], alpha=0.65,
                label=r"Pre-registered $\pm 0.018$ band", zorder=1)
    ax2.axvline(0.254, color=PALETTE["neg"], ls="--", lw=1.35, label="Unrelated Floor", zorder=4)

    bars2 = ax2.barh(y2, sims2, xerr=stds2, height=0.58, facecolor="#FFFFFF", edgecolor="#1F77B4", linewidth=1.1,
                     capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#1F2937", "zorder": 5}, zorder=3)
    for rect, fc, ec, ht in zip(bars2, fcols2, ecols2, hatches2):
        rect.set_facecolor(fc)
        rect.set_edgecolor(ec)
        rect.set_hatch(ht)
    for yi, (lbl, sv, sd, win, _) in zip(y2, nl_rows):
        ax2.text(sv + sd + 0.004, yi, f"{sv:.3f}", ha="left", va="center",
                 fontsize=7.0, fontweight="bold", color=PALETTE["ink"], zorder=6)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in nl_rows], fontsize=7.6, fontweight="bold")
    ax2.set_xlim(0.22, 0.455)
    ax2.set_xlabel("Trajectory Similarity S", fontsize=9.0, fontweight="bold")
    ax2.set_title("9 Nonlinear Feature Transforms", fontsize=10.2, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.2, frameon=True)

    # =========================================================================
    # PANEL (c): Marginal Equalization & Equal-RMS Mixing Dose Curve (Exp E & G)
    # =========================================================================
    style_open_axes(ax3, grid_axis="y")
    f5 = meas["fig5a"]
    # Select verified feature invariance + dose-response progression clearly
    idx_keep = [0, 3, 4, 5, 6, 7]  # Clean, RankGauss, 25% Mix, 50% Mix, 75% Mix, Shuffle
    c_labels = [
        "Clean\nSFT",
        "RankGauss",
        "Equal-RMS\n25% Mix",
        "Equal-RMS\n50% Mix",
        "Equal-RMS\n75% Mix",
        "Shuffle",
    ]
    c_sims = [f5["sims"][i] for i in idx_keep]
    c_stds = [f5["stds"][i] for i in idx_keep]
    c_wins = [f5["wins"][i] for i in idx_keep]
    c_fcols = ["#FFFFFF"] * 6
    c_ecols = ["#1F77B4", "#2CA02C", "#17BECF", "#9467BD", "#8C564B", "#D62728"]
    c_hatches = ["+++", "---", "++", "xx", "|||", "///"]

    x3 = np.arange(len(c_labels))
    bars3 = ax3.bar(x3, c_sims, yerr=c_stds, width=0.56, facecolor="#FFFFFF", edgecolor="#1F77B4", linewidth=1.1,
                    capsize=3.2, error_kw={"elinewidth": 1.1, "ecolor": "#1F2937", "zorder": 5}, zorder=3)
    for rect, fc, ec, ht in zip(bars3, c_fcols, c_ecols, c_hatches):
        rect.set_facecolor(fc)
        rect.set_edgecolor(ec)
        rect.set_hatch(ht)
    ax3.axhline(0.2533, color=PALETTE["neg"], ls="--", lw=1.35, label="Unrelated Floor", zorder=4)
    ax3.axhspan(0.234, 0.274, color=PALETTE["neg_light"], alpha=0.35, label=r"Floor $\pm 0.020$ Band", zorder=1)

    for xi, sv, sd, win in zip(x3, c_sims, c_stds, c_wins):
        ax3.text(xi, sv + sd + 0.005, f"{sv:.3f}", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold",
                 color=PALETTE["neg"] if xi == 5 else PALETTE["ink"], zorder=6)

    ax3.set_xticks(x3)
    ax3.set_xticklabels(c_labels, fontsize=7.8, fontweight="bold")
    ax3.set_ylim(0.20, 0.422)
    ax3.set_ylabel("Trajectory Similarity S", fontsize=9.0, fontweight="bold")
    ax3.set_title("Marginal Normalization & Equal-RMS Mixing", fontsize=10.2, fontweight="bold", pad=8)
    ax3.legend(loc="upper right", fontsize=7.3, frameon=True)

    fig.subplots_adjust(bottom=0.17, top=0.88, left=0.05, right=0.985)
    save_figure(fig, "fig4_camouflage_robustness")


if __name__ == "__main__":
    build_fig4()

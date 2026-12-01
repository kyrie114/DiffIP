"""Figure 5: Mechanism 2x2 Matrix, Calibration Protocol Premise, and Multi-Seed Threshold Stability."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

from style_config import (
    V4_DIR, V5_DIR, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)


def build_fig5():
    setup_publication_style(base_fontsize=9.2)

    mech2x2 = load_json(SOTA_DIR / "mechanism_2x2.json")
    f_data = load_json(V4_DIR / "exp_f_premise.json")
    eb = load_json(V4_DIR / "exp_b_roc_even4.json")
    egs = load_json(V5_DIR / "exp_gap_seeds_result.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.4, 5.3), dpi=300,
                                        gridspec_kw={"width_ratios": [1.05, 1.12, 1.05], "wspace": 0.28})

    # =========================================================================
    # PANEL (a): 2x2 Orthogonal Dissection (Cloud Type x Alignment Operator)
    # =========================================================================
    style_open_axes(ax1, grid_axis="y")
    tqa = mech2x2["truthfulqa_heterogeneous"]
    p_cka = mech2x2["perturbed_cloud_cka"]
    p_als = mech2x2["perturbed_cloud_als_ours"]

    tqa_neg_max = max(tqa["cka_negatives"].values())
    cells_2x2 = [
        ("TQA +\nCKA", tqa["cka_sft_clean"], tqa_neg_max, PALETTE["reef"]),
        ("Perturb +\nCKA", p_cka["sft_clean"], p_cka["max_neg"], "#2980B9"),
        ("Perturb +\nALS", p_als["sft_clean"], p_als["max_neg"], PALETTE["ours"]),
        ("TQA +\nALS", float(tqa["als_sft_clean"]), max(float(v) for v in tqa["als_negatives"].values()), "#94A3B8"),
    ]
    x1 = np.arange(len(cells_2x2))
    w1 = 0.34
    pos_v = [c[1] for c in cells_2x2]
    neg_v = [c[2] for c in cells_2x2]

    ax1.bar(x1 - w1 / 2, pos_v, width=w1, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++",
            label="Chat SFT", zorder=3)
    ax1.bar(x1 + w1 / 2, neg_v, width=w1, facecolor="#FFFFFF", edgecolor="#D62728", lw=1.1, hatch="///",
            label="Worst Hard Negative", zorder=3)

    gap_notes = [
        (0, 0.995, "Gap = −0.002", PALETTE["neg"]),
        (1, max(pos_v[1], neg_v[1]) + 0.03, "Gap = +0.404", PALETTE["ours"]),
        (2, max(pos_v[2], neg_v[2]) + 0.03, "Gap = +0.110", PALETTE["pass"]),
        (3, 0.04, "~0.000", PALETTE["muted"]),
    ]
    for xi, y_pos, txt, col in gap_notes:
        ax1.text(xi, y_pos, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col)

    ax1.set_xticks(x1)
    ax1.set_xticklabels([c[0] for c in cells_2x2], fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0.0, 1.19)
    ax1.set_ylabel("Raw Similarity", fontsize=9.0, fontweight="bold")
    ax1.set_title("2×2 Mechanism Dissection: Cloud × Operator", fontsize=10.2, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", fontsize=7.3, frameon=True)

    # =========================================================================
    # PANEL (b): Same-Prompt Calibration Premise Ablation (Exp B / Exp F)
    # =========================================================================
    style_open_axes(ax2, grid_axis="y")
    by_mode = defaultdict(list)
    for r in f_data["rows"]:
        by_mode[r["mode"]].append(r)

    eb128 = [s for s in eb["settings"] if s["N"] == 128][0]
    raw_auc = float(eb128["auc_strong_sft_vs_neg"])
    raw_sft_tpr = float(np.mean([eb128["operating_points"]["fpr0"]["by_seed"][s]["sft"]["tpr"] for s in ("1", "2")]))

    cal_rows = [
        ("Same-Prompt\nΔ_p",
         float(np.mean([r["auc_deploy"] for r in by_mode["aligned"]])),
         float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_mode["aligned"]]))),
        ("Raw Global\nThreshold", raw_auc, raw_sft_tpr),
        ("Subtract Const\nMean",
         float(np.mean([r["auc_deploy"] for r in by_mode["constant"]])),
         float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_mode["constant"]]))),
        ("Misaligned\nPrompt Δ",
         float(np.mean([r["auc_deploy"] for r in by_mode["misaligned"]])),
         float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_mode["misaligned"]]))),
        ("0.5B→7B\nAbs. Thresh.", raw_auc, 0.154),  # 0.154 verified in 实验ABC结果.md line 77
    ]

    x2 = np.arange(len(cal_rows))
    w2 = 0.34
    aucs2 = [c[1] for c in cal_rows]
    tprs2 = [c[2] for c in cal_rows]

    ax2.bar(x2 - w2 / 2, aucs2, width=w2, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++",
            label="Held-out Deploy ROC AUC", zorder=3)
    ax2.bar(x2 + w2 / 2, tprs2, width=w2, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---",
            label="Held-out SFT Recall", zorder=3)
    ax2.axhline(0.90, color=PALETTE["neg"], ls="--", lw=1.25, label="Pass Gate ≥ 0.90", zorder=4)

    for xi, av, tv in zip(x2, aucs2, tprs2):
        ax2.text(xi - w2 / 2, av + 0.018, f"{av:.3f}", ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color=PALETTE["ours"])
        ax2.text(xi + w2 / 2, tv + 0.018, f"{tv:.3f}", ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color=PALETTE["pass"] if tv >= 0.9 else PALETTE["neg"])

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[0] for c in cal_rows], fontsize=7.6, fontweight="bold")
    ax2.set_ylim(0.0, 1.18)
    ax2.set_ylabel("ROC AUC / Held-out SFT Recall", fontsize=9.0, fontweight="bold")
    ax2.set_title("Calibration Premise Ablation", fontsize=10.2, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True)

    # =========================================================================
    # PANEL (c): Multi-Seed Threshold Rules (New Seeds 3123/4123/5123)
    # =========================================================================
    style_open_axes(ax3, grid_axis="y")
    rules = [
        ("max1", "max1"),
        ("band +0.002", "band_rule"),
        ("max2", "max2"),
    ]
    x3 = np.arange(len(rules))
    w3 = 0.22
    r_aucs, r_tprs, r_fprs = [], [], []
    for _, rk in rules:
        dirs = egs[rk]["directions"]
        r_aucs.append(float(np.mean([d["auc_deploy"] for d in dirs])))
        r_tprs.append(float(np.mean([h["sft_tpr"] for d in dirs for h in d["held"]])))
        r_fprs.append(float(np.mean([h["fpr"] for d in dirs for h in d["held"]])))

    ax3.bar(x3 - w3, r_aucs, width=w3, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++",
            label="Deploy ROC AUC", zorder=3)
    ax3.bar(x3, r_tprs, width=w3, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---",
            label="Held-out SFT Recall", zorder=3)
    ax3.bar(x3 + w3, r_fprs, width=w3, facecolor="#FFFFFF", edgecolor="#D62728", lw=1.1, hatch="///",
            label="Held-out FPR", zorder=3)

    ax3.axhline(0.90, color=PALETTE["pass"], ls="--", lw=1.15, alpha=0.85)
    ax3.axhline(0.10, color=PALETTE["neg"], ls=":", lw=1.15, alpha=0.85)
    ax3.text(2.38, 0.915, "Recall ≥ 0.90", ha="left", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["pass"])
    ax3.text(2.38, 0.115, "FPR ≤ 0.10", ha="left", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["neg"])

    for xi, tv, fv in zip(x3, r_tprs, r_fprs):
        ax3.text(xi, tv + 0.02, f"{tv:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["ink"])
        ax3.text(xi + w3, fv + 0.02, f"{fv:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["pass"])

    # Place Margin Hierarchy cleanly above the 1.00 bars (y=1.08..1.38) so no bars are covered
    sft_med = float(np.mean([r["sft_margin_median"] for r in by_mode["aligned"]]))
    hard_med = float(np.mean([r["hard_margin_median"] for r in by_mode["aligned"]]))
    t_med = float(np.mean([r["t_fpr0"] for r in by_mode["aligned"]]))
    ax3.text(
        0.02, 0.85,
        f"Margin Hierarchy:\n"
        f"SFT = +{sft_med:.3f} | CPT = +{hard_med:.3f}\n"
        f"Gate " + r"$\tau_0$" + f" = +{t_med:.3f} | Neg = 0.000",
        transform=ax3.transAxes, ha="left", va="center", fontsize=6.9, color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CBD5E1", lw=0.85), zorder=7
    )

    ax3.set_xticks(x3)
    ax3.set_xticklabels([r[0] for r in rules], fontsize=8.0, fontweight="bold")
    ax3.set_xlim(-0.48, 2.88)
    ax3.set_ylim(0.0, 1.44)
    ax3.set_ylabel("AUC / Recall / FPR", fontsize=9.0, fontweight="bold")
    ax3.set_title("New-Seed Generalization", fontsize=10.2, fontweight="bold", pad=8)
    ax3.legend(loc="upper right", fontsize=6.9, frameon=True)

    fig.subplots_adjust(bottom=0.16, top=0.88, left=0.05, right=0.985)
    save_figure(fig, "fig5_mechanism_calibration")


if __name__ == "__main__":
    build_fig5()

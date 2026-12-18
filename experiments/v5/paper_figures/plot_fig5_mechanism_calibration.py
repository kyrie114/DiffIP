"""Figure 5: Mechanism 2x2 Matrix, Calibration Protocol Premise, and Multi-Seed Threshold Stability."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from collections import defaultdict

from style_config import (
    V4_RES, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)
from audit_figures import audit_figure


def build_fig5():
    setup_publication_style(base_fontsize=10.5)

    mech2x2 = load_json(SOTA_DIR / "mechanism_2x2.json")
    f_data = load_json(V4_RES / "exp_f_premise.json")
    eb = load_json(V4_RES / "exp_b_roc_even4.json")
    egs = load_json(SOTA_DIR / "exp_gap_seeds_result.json")

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(9.0, 3.65), dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.18, 1.04], "wspace": 0.30},
    )
    halo = [pe.withStroke(linewidth=2.3, foreground="#FFFFFF", alpha=0.94)]

    # =========================================================================
    # PANEL (a): 2x2 Orthogonal Dissection (Cloud Type x Alignment Operator)
    # =========================================================================
    style_open_axes(ax1, grid_axis="y")
    tqa = mech2x2["truthfulqa_heterogeneous"]
    p_cka = mech2x2["perturbed_cloud_cka"]
    p_als = mech2x2["perturbed_cloud_als_ours"]

    tqa_neg_max = max(tqa["cka_negatives"].values())
    cells_2x2 = [
        ("TQA+\nCKA", tqa["cka_sft_clean"], tqa_neg_max),
        ("Pert.+\nCKA", p_cka["sft_clean"], p_cka["max_neg"]),
        ("Pert.+\nALS", p_als["sft_clean"], p_als["max_neg"]),
        ("TQA+\nALS", float(tqa["als_sft_clean"]), max(float(v) for v in tqa["als_negatives"].values())),
    ]
    x1 = np.arange(len(cells_2x2))
    w1 = 0.34
    pos_v = [c[1] for c in cells_2x2]
    neg_v = [c[2] for c in cells_2x2]

    ax1.bar(x1 - w1 / 2, pos_v, width=w1, color="#2B5B84", edgecolor="#FFFFFF", lw=0.6, label="Chat SFT", zorder=3)
    ax1.bar(x1 + w1 / 2, neg_v, width=w1, color="#C94A4A", edgecolor="#FFFFFF", lw=0.6, label="Worst Negative", zorder=3)

    gap_notes = [
        (0, 0.995, "Gap\n−0.002", PALETTE["neg"]),
        (1, max(pos_v[1], neg_v[1]) + 0.03, "Gap\n+0.404", PALETTE["ours"]),
        (2, max(pos_v[2], neg_v[2]) + 0.03, "Gap\n+0.110", PALETTE["pass"]),
        (3, 0.04, "~0.000", PALETTE["muted"]),
    ]
    for xi, y_pos, txt, col in gap_notes:
        ax1.text(xi, y_pos, txt, ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=col, zorder=6).set_path_effects(halo)

    ax1.set_xticks(x1)
    ax1.set_xticklabels([c[0] for c in cells_2x2], fontsize=10.0, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=10.0)
    ax1.set_ylim(0.0, 1.32)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("Raw Similarity", fontsize=10.6, fontweight="bold")
    ax1.set_title("2×2 Mechanism Dissection", fontsize=11.0, fontweight="bold", pad=8)
    ax1.legend(loc="upper right", fontsize=10.0, frameon=True, borderpad=0.3)

    # =========================================================================
    # PANEL (b): Same-Prompt Calibration Premise Ablation
    # =========================================================================
    style_open_axes(ax2, grid_axis="y")
    by_mode = defaultdict(list)
    for r in f_data["rows"]:
        by_mode[r["mode"]].append(r)

    eb128 = [s for s in eb["settings"] if s["N"] == 128][0]
    raw_auc = float(eb128["auc_strong_sft_vs_neg"])
    raw_sft_tpr = float(np.mean([eb128["operating_points"]["fpr0"]["by_seed"][s]["sft"]["tpr"] for s in ("1", "2")]))

    cal_rows = [
        ("Same\n" + r"$\Delta_p$",
         float(np.mean([r["auc_deploy"] for r in by_mode["aligned"]])),
         float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_mode["aligned"]]))),
        ("Global\nGate", raw_auc, raw_sft_tpr),
        ("Const.\nMean",
         float(np.mean([r["auc_deploy"] for r in by_mode["constant"]])),
         float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_mode["constant"]]))),
        ("Wrong\n" + r"$\Delta$",
         float(np.mean([r["auc_deploy"] for r in by_mode["misaligned"]])),
         float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_mode["misaligned"]]))),
        ("0.5B\n→7B", raw_auc, 0.154),
    ]

    x2 = np.arange(len(cal_rows))
    w2 = 0.35
    aucs2 = [c[1] for c in cal_rows]
    tprs2 = [c[2] for c in cal_rows]

    ax2.bar(x2 - w2 / 2, aucs2, width=w2, color="#2B5B84", edgecolor="#FFFFFF", lw=0.6, label="Deploy AUC", zorder=3)
    ax2.bar(x2 + w2 / 2, tprs2, width=w2, color="#2A9D8F", edgecolor="#FFFFFF", lw=0.6, label="SFT Recall", zorder=3)
    ax2.axhline(0.90, color=PALETTE["neg"], ls="--", lw=1.25, label="Gate ≥ 0.90", zorder=4)

    for xi, av, tv in zip(x2, aucs2, tprs2):
        ax2.text(xi - w2 / 2, av + 0.025, f"{av:.3f}", ha="center", va="bottom",
                 fontsize=10.0, fontweight="bold", color=PALETTE["ours"], rotation=90 if xi == 0 else 0).set_path_effects(halo)
        ax2.text(xi + w2 / 2 + (0.04 if xi == 0 else 0.0), tv + 0.025, f"{tv:.3f}", ha="center", va="bottom",
                 fontsize=10.0, fontweight="bold", color=PALETTE["pass"] if tv >= 0.9 else PALETTE["neg"],
                 rotation=90 if xi == 0 else 0).set_path_effects(halo)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[0] for c in cal_rows], fontsize=10.0, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=10.0)
    ax2.set_ylim(0.0, 1.44)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("ROC AUC / SFT Recall", fontsize=10.6, fontweight="bold")
    ax2.set_title("Calibration Premise Ablation", fontsize=11.0, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=10.0, frameon=True, borderpad=0.3)

    # =========================================================================
    # PANEL (c): Multi-Seed Threshold Rules (Unseen Seeds 3123/4123/5123)
    # =========================================================================
    style_open_axes(ax3, grid_axis="y")
    rules = [("max1", "max1"), ("band\n+0.002", "band_rule"), ("max2", "max2")]
    x3 = np.arange(len(rules))
    w3 = 0.23
    r_aucs, r_tprs, r_fprs = [], [], []
    for _, rk in rules:
        dirs = egs[rk]["directions"]
        r_aucs.append(float(np.mean([d["auc_deploy"] for d in dirs])))
        r_tprs.append(float(np.mean([h["sft_tpr"] for d in dirs for h in d["held"]])))
        r_fprs.append(float(np.mean([h["fpr"] for d in dirs for h in d["held"]])))

    ax3.bar(x3 - w3, r_aucs, width=w3, color="#2B5B84", edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax3.bar(x3,      r_tprs, width=w3, color="#2A9D8F", edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax3.bar(x3 + w3, r_fprs, width=w3, color="#C94A4A", edgecolor="#FFFFFF", lw=0.6, zorder=3)

    ax3.axhline(0.90, color=PALETTE["pass"], ls="--", lw=1.2, alpha=0.85, zorder=4)
    ax3.axhline(0.10, color=PALETTE["neg"], ls=":", lw=1.2, alpha=0.85, zorder=4)

    for xi, tv, fv in zip(x3, r_tprs, r_fprs):
        ax3.text(xi + 0.04, tv + 0.025, f"{tv:.3f}", ha="center", va="bottom",
                 fontsize=10.0, fontweight="bold", color=PALETTE["ink"]).set_path_effects(halo)
        ax3.text(xi + w3 + 0.04, fv + 0.022, f"{fv:.3f}", ha="center", va="bottom",
                 fontsize=10.0, fontweight="bold", color=PALETTE["pass"]).set_path_effects(halo)

    ax3.set_xticks(x3)
    ax3.set_xticklabels([r[0] for r in rules], fontsize=10.0, fontweight="bold")
    ax3.tick_params(axis="y", labelsize=10.0)
    ax3.set_xlim(-0.52, 2.58)
    ax3.set_ylim(0.0, 1.56)
    ax3.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.set_ylabel("AUC / Recall / FPR", fontsize=10.6, fontweight="bold")
    ax3.set_title("Unseen-Seed Stability", fontsize=11.0, fontweight="bold", pad=8)

    leg3 = [
        Patch(fc="#2B5B84", ec="none", label="AUC"),
        Patch(fc="#2A9D8F", ec="none", label="SFT Rec."),
        Patch(fc="#C94A4A", ec="none", label="FPR"),
        Line2D([0], [0], color=PALETTE["pass"], ls="--", lw=1.3, label="Rec.≥0.90"),
        Line2D([0], [0], color=PALETTE["neg"], ls=":", lw=1.3, label="FPR≤0.10"),
    ]
    ax3.legend(handles=leg3, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=10.0,
               frameon=True, columnspacing=0.8, handletextpad=0.38, borderpad=0.28)

    fig.subplots_adjust(bottom=0.17, top=0.90, left=0.065, right=0.985)
    audit_figure(fig, "fig5_mechanism_calibration", print_width_in=6.44, min_eff_pt=6.8)
    save_figure(fig, "fig5_mechanism_calibration", tight_pad=0.06)


if __name__ == "__main__":
    build_fig5()

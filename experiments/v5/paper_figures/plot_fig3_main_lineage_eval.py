"""Figure 3: Main Lineage Verification on Llama-2-7B & 20-Pair Open-Set Matched-Rule Evaluation."""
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


def build_fig3():
    setup_publication_style(base_fontsize=10.5)

    meas = load_json(SOTA_DIR / "measured_fill.json")
    mr = load_json(SOTA_DIR / "matched_rule.json")
    sro = load_json(SOTA_DIR / "same_rule_others.json")
    udata = load_json(V4_RES / "exp_unrel_result.json")

    assert mr["ours"]["n_pass"] == 18 and mr["ours"]["n_directions"] == 20
    assert abs(mr["ours"]["auc_mean"] - 0.999817) < 1e-4

    fig = plt.figure(figsize=(9.0, 5.95), dpi=300)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.26, 0.96], hspace=0.36)

    halo = [pe.withStroke(linewidth=2.4, foreground="#FDF2F2", alpha=0.92)]

    # =========================================================================
    # PANEL (a): 4-Column Horizontal Lollipop Similarity Spectrum
    # =========================================================================
    gs_a = outer[0].subgridspec(1, 4, wspace=0.09)
    ckpt_order = [
        ("SparseGPT", "baseA_prune_sparsegpt", True),
        ("GBLM", "baseA_prune_gblm", True),
        ("Wanda", "baseA_prune_wanda", True),
        ("Quant-INT4", "baseA_quant_int4", True),
        ("Quant-INT8", "baseA_quant_int8", True),
        ("Chat SFT", "baseA_sft_chat", True),
        ("Drop-4", "baseA_prune_drop4", True),
        ("Vicuna-7B", "baseA_sft_vicuna", True),
        ("Chinese-LLaMA", "baseA_dom_chinese", True),
        ("CodeLlama-7B", "baseA_dom_codellama", True),
        ("Llama-1-7B", "unrel_llama1_7b", False),
        ("OpenLLaMA-7B", "unrel_openllama_7b", False),
        ("Llama-3-8B", "baseB_victim", False),
        ("Qwen2.5-7B", "unrel_qwen2_5_7b", False),
        ("MPT-7B", "baseD_victim", False),
        ("Baichuan-7B", "unrel_baichuan_7b", False),
    ]
    y_pos = np.arange(len(ckpt_order))[::-1]

    ours_m = meas["table3_features"]["ours"]["per_model_mean"]
    reef_m = meas["table3_features"]["reef"]["per_model_mean"]
    huref_m = meas["table3_static"]["HuRef"]["per_model_mean"]
    awm_m = meas["table3_static"]["AWM"]["per_model_mean"]

    cols_spec = [
        ("Ours (DiffIP-LLM)", ours_m, PALETTE["ours"], (0.18, 0.72), [0.2, 0.4, 0.6], "Max Neg = 0.254"),
        ("REEF", reef_m, PALETTE["reef"], (-0.04, 1.24), [0.0, 0.4, 0.8, 1.0], "Max Neg = 0.970"),
        ("HuRef", huref_m, PALETTE["huref"], (-0.18, 1.28), [0.0, 0.4, 0.8, 1.0], "Max Neg = 0.279"),
        ("AWM", awm_m, PALETTE["awm"], (-0.08, 1.28), [0.0, 0.4, 0.8, 1.0], "Max Neg = 0.040"),
    ]

    for c_i, (m_title, m_dict, m_col, xlim_r, xticks_r, note_txt) in enumerate(cols_spec):
        ax = fig.add_subplot(gs_a[c_i])
        style_open_axes(ax, grid_axis="x")
        ax.axhspan(-1.85, 5.5, color="#FDF2F2", alpha=0.68, zorder=0)
        ax.axhline(5.5, color="#94A3B8", ls="-", lw=0.95, alpha=0.8, zorder=2)

        vals = [m_dict[k] for _, k, _ in ckpt_order]
        neg_max = max(m_dict[k] for _, k, isp in ckpt_order if not isp)
        span = xlim_r[1] - xlim_r[0]
        x_base = xlim_r[0]

        for yi, v, (_, _, isp) in zip(y_pos, vals, ckpt_order):
            col = m_col if isp else PALETTE["neg"]
            if v >= x_base:
                ax.hlines(yi, x_base, v, color=col, lw=2.2, alpha=0.88 if isp else 0.74, zorder=3)
            else:
                ax.hlines(yi, v, 0.0, color=col, lw=2.2, alpha=0.74, zorder=3)

            marker = "o" if isp else "D"
            ms = 5.6 if isp else 5.0
            ax.plot(v, yi, marker=marker, ms=ms, color=col, mec="#FFFFFF", mew=0.85, zorder=4)

            x_txt = max(v, 0.0) + 0.025 * span
            t_v = ax.text(
                x_txt, yi, f"{v:.3f}", ha="left", va="center", fontsize=9.8,
                fontweight="bold" if isp else "normal",
                color=PALETTE["ink"] if isp else PALETTE["neg"],
                zorder=6,
            )
            if not isp:
                t_v.set_path_effects(halo)

        ax.axvline(neg_max, color=PALETTE["neg"], ls="--", lw=1.4, zorder=5)
        ax.set_xlim(*xlim_r)
        # Extra footer band [-1.85, -0.5] keeps Max Neg pill completely separate from all 16 rows
        ax.set_ylim(-1.85, len(ckpt_order) - 0.35)
        ax.set_xticks(xticks_r)
        ax.tick_params(axis="x", labelsize=9.8)
        ax.set_yticks(y_pos)
        if c_i == 0:
            ax.set_yticklabels([lbl for lbl, _, _ in ckpt_order], fontsize=10.0, fontweight="bold")
            for tick, (_, _, isp) in zip(ax.get_yticklabels(), ckpt_order):
                tick.set_color(PALETTE["ours"] if isp else PALETTE["neg"])
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(m_title, fontsize=11.0, fontweight="bold", pad=6, color=PALETTE["ink"])
        ax.text(
            0.50, -1.20, note_txt,
            transform=ax.get_yaxis_transform(), ha="center", va="center",
            fontsize=9.6, fontweight="bold",
            color=PALETTE["pass"] if c_i == 0 else (PALETTE["neg"] if c_i == 1 else PALETTE["muted"]),
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec="#CBD5E1", lw=0.8, alpha=0.96),
            zorder=8,
        )

    fig.text(
        0.55, 0.968,
        "Llama-2-7B Checkpoint Similarity Spectrum: 10 Derived Positives vs. 6 Hard Negatives",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color=PALETTE["ink"],
    )

    # =========================================================================
    # BOTTOM ROW: Panel (b) Open-Set 20-Pair Matched Rule + Panel (c) Per-Anchor
    # =========================================================================
    gs_bot = outer[1].subgridspec(1, 2, width_ratios=[1.10, 1.0], wspace=0.24)

    # --- Panel (b) Matched-Rule 20-Pair Open-Set Evaluation ---
    ax_b = fig.add_subplot(gs_bot[0])
    style_open_axes(ax_b, grid_axis="y")

    methods_b = [
        ("Ours", mr["ours"]["auc_mean"], mr["ours"]["f1"], mr["ours"]["fpr"], mr["ours"]["n_pass"] / 20.0, "18/20"),
        ("Perturb-\nCKA", mr["perturb_cka"]["auc_mean"], mr["perturb_cka"]["f1"], mr["perturb_cka"]["fpr"], mr["perturb_cka"]["n_pass"] / 20.0, "20/20"),
        ("REEF", mr["reef"]["auc_mean"], mr["reef"]["f1"], mr["reef"]["fpr"], mr["reef"]["n_pass"] / 20.0, "6/20"),
        ("HuRef", sro["methods"]["HuRef"]["auc_mean"], sro["methods"]["HuRef"]["f1"], sro["methods"]["HuRef"]["fpr"], sro["methods"]["HuRef"]["n_pass"] / 20.0, "7/20"),
        ("AWM", sro["methods"]["AWM"]["auc_mean"], sro["methods"]["AWM"]["f1"], sro["methods"]["AWM"]["fpr"], sro["methods"]["AWM"]["n_pass"] / 20.0, "9/20"),
    ]
    xb = np.arange(len(methods_b))
    wb = 0.19
    auc_v = [m[1] for m in methods_b]
    f1_v = [m[2] for m in methods_b]
    fpr_v = [m[3] for m in methods_b]
    pass_v = [m[4] for m in methods_b]

    ax_b.bar(xb - 1.5 * wb, auc_v, width=wb, color="#2B5B84", edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax_b.bar(xb - 0.5 * wb, f1_v, width=wb, color="#2A9D8F", edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax_b.bar(xb + 0.5 * wb, pass_v, width=wb, color="#E68A2E", edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax_b.bar(xb + 1.5 * wb, fpr_v, width=wb, color="#C94A4A", edgecolor="#FFFFFF", lw=0.6, zorder=3)

    ax_b.axhline(0.10, color=PALETTE["neg"], ls=":", lw=1.35, alpha=0.9, zorder=4)

    for xi, (_, _, _, fpv, pv, ptag) in enumerate(methods_b):
        x_pt = xi + (0.88 * wb if xi == 0 else (0.55 * wb if xi == 1 else 0.36 * wb))
        t_pt = ax_b.text(x_pt, pv + 0.022, ptag, ha="center", va="bottom", fontsize=9.5,
                         fontweight="bold", color="#B45309" if pv >= 0.9 else PALETTE["ink"], zorder=7)
        t_pt.set_path_effects([pe.withStroke(linewidth=2.5, foreground="#FFFFFF", alpha=0.95)])
        x_f = xi + (1.72 * wb if xi < 3 else 1.62 * wb)
        y_f = fpv + 0.085 if xi >= 3 else fpv + 0.020
        t_f = ax_b.text(
            x_f, y_f, f"{fpv * 100:.1f}%", ha="center", va="bottom",
            fontsize=9.5, fontweight="bold",
            color=PALETTE["pass"] if fpv <= 0.10 else PALETTE["neg"], zorder=7,
        )
        t_f.set_path_effects([pe.withStroke(linewidth=2.5, foreground="#FFFFFF", alpha=0.95)])

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([m[0] for m in methods_b], fontsize=9.8, fontweight="bold")
    ax_b.tick_params(axis="y", labelsize=9.8)
    ax_b.set_ylim(0.0, 1.56)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_ylabel("Rate / AUC / Score", fontsize=10.6, fontweight="bold")
    ax_b.set_title("Open-Set Calibration (20-Pair Seed-0)", fontsize=11.0, fontweight="bold", pad=7)

    leg_b = [
        Patch(fc="#2B5B84", ec="none", label="AUC"),
        Patch(fc="#2A9D8F", ec="none", label="F1"),
        Patch(fc="#E68A2E", ec="none", label="20-Pair Pass"),
        Patch(fc="#C94A4A", ec="none", label="Held FPR"),
        Line2D([0], [0], color=PALETTE["neg"], ls=":", lw=1.4, label="FPR ≤ 0.10"),
    ]
    ax_b.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=9.6,
                frameon=True, columnspacing=0.8, handletextpad=0.38, borderpad=0.28)

    # --- Panel (c) Per-Anchor Generalization across 5 Reference Families ---
    ax_c = fig.add_subplot(gs_bot[1])
    style_open_axes(ax_c, grid_axis="y")

    anchor_order = [
        ("neg_qwen2_5_7b", "Qwen2.5\n7B"),
        ("neg_llama3_8b", "Llama-3\n8B"),
        ("neg_llama1_7b", "Llama-1\n7B"),
        ("neg_baichuan_7b", "Baichuan\n7B"),
        ("neg_mpt_7b", "MPT\n7B"),
    ]
    by_anc = defaultdict(list)
    for d in udata["directions"]:
        by_anc[d["anchor"]].append(d)

    xc = np.arange(len(anchor_order))
    wc = 0.20
    c_aucs = [float(np.mean([x["auc_deploy"] for x in by_anc[k]])) for k, _ in anchor_order]
    c_strong = [float(np.mean([np.mean(x["held_strong_tpr"]) for x in by_anc[k]])) for k, _ in anchor_order]
    c_sft = [float(np.mean([np.mean(x["held_sft_tpr"]) for x in by_anc[k]])) for k, _ in anchor_order]
    c_fpr = [float(np.mean([np.mean(x["held_fpr"]) for x in by_anc[k]])) for k, _ in anchor_order]

    ax_c.bar(xc - 1.5 * wc, c_aucs, width=wc, color="#2B5B84", edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax_c.bar(xc - 0.5 * wc, c_strong, width=wc, color="#7A68A6", edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax_c.bar(xc + 0.5 * wc, c_sft, width=wc, color="#2A9D8F", edgecolor="#FFFFFF", lw=0.6, zorder=3)
    ax_c.bar(xc + 1.5 * wc, c_fpr, width=wc, color="#C94A4A", edgecolor="#FFFFFF", lw=0.6, zorder=3)

    ax_c.axhline(0.90, color=PALETTE["pass"], ls="--", lw=1.25, alpha=0.85, zorder=4)
    ax_c.axhline(0.10, color=PALETTE["neg"], ls=":", lw=1.25, alpha=0.85, zorder=4)

    for xi, fpr_val in zip(xc, c_fpr):
        t_fp = ax_c.text(
            xi + 1.5 * wc, fpr_val + 0.022, f"{fpr_val:.3f}", ha="center", va="bottom",
            fontsize=9.6, fontweight="bold", color=PALETTE["neg"], zorder=6,
        )
        t_fp.set_path_effects([pe.withStroke(linewidth=2.5, foreground="#FFFFFF", alpha=0.92)])

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in anchor_order], fontsize=9.8, fontweight="bold")
    ax_c.tick_params(axis="y", labelsize=9.8)
    ax_c.set_xlim(-0.55, 4.55)
    ax_c.set_ylim(0.0, 1.58)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel("AUC / TPR / FPR", fontsize=10.6, fontweight="bold")
    ax_c.set_title("Per-Anchor Generalization (5 Reference Families)", fontsize=11.0, fontweight="bold", pad=7)

    leg_c = [
        Patch(fc="#2B5B84", ec="none", label="Deploy AUC"),
        Patch(fc="#7A68A6", ec="none", label="Pruning Recall"),
        Patch(fc="#2A9D8F", ec="none", label="SFT Recall"),
        Patch(fc="#C94A4A", ec="none", label="Held-out FPR"),
        Line2D([0], [0], color=PALETTE["pass"], ls="--", lw=1.3, label="Recall ≥ 0.90"),
        Line2D([0], [0], color=PALETTE["neg"], ls=":", lw=1.3, label="FPR ≤ 0.10"),
    ]
    ax_c.legend(handles=leg_c, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=9.5,
                frameon=True, columnspacing=0.9, handletextpad=0.45, borderpad=0.30)

    fig.subplots_adjust(top=0.89, bottom=0.09, left=0.14, right=0.985)
    audit_figure(fig, "fig3_main_lineage_eval", print_width_in=6.44, min_eff_pt=6.8)
    save_figure(fig, "fig3_main_lineage_eval", tight_pad=0.06)


if __name__ == "__main__":
    build_fig3()

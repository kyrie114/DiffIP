"""Figure 3: Main Lineage Verification on Llama-2-7B & 20-Pair Open-Set Matched-Rule Evaluation."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

from style_config import (
    V4_DIR, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)


def build_fig3():
    setup_publication_style(base_fontsize=9.2)

    meas = load_json(SOTA_DIR / "measured_fill.json")
    mr = load_json(SOTA_DIR / "matched_rule.json")
    sro = load_json(SOTA_DIR / "same_rule_others.json")
    udata = load_json(V4_DIR / "exp_unrel_result.json")

    # Sanity assertions
    assert mr["ours"]["n_pass"] == 18 and mr["ours"]["n_directions"] == 20
    assert abs(mr["ours"]["auc_mean"] - 0.999817) < 1e-4

    fig = plt.figure(figsize=(15.8, 8.5), dpi=300)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.18, 0.95], hspace=0.33)

    # =========================================================================
    # PANEL (a): 4-Column Aligned Similarity Profile across 16 Llama-2-7B Models
    # =========================================================================
    gs_a = outer[0].subgridspec(1, 4, wspace=0.08)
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

    # Victim self or same-weight fallback check: Table3 has all 10 pos + 6 neg
    cols_spec = [
        ("Ours", ours_m, "#1F77B4", (0.20, 0.62), "Max Neg = 0.254"),
        ("REEF", reef_m, "#2CA02C", (0.00, 1.08), "Max Neg = 0.970"),
        ("HuRef", huref_m, "#FF7F0E", (-0.12, 1.12), "Max Neg = 0.279"),
        ("AWM", awm_m, "#9467BD", (-0.04, 1.12), "Max Neg = 0.040"),
    ]
    pos_styles = {
        "#1F77B4": ("#FFFFFF", "+++"),
        "#2CA02C": ("#FFFFFF", "///"),
        "#FF7F0E": ("#FFFFFF", "\\\\\\"),
        "#9467BD": ("#FFFFFF", "xx"),
    }
    neg_fill, neg_edge, neg_hatch = "#FFFFFF", "#D62728", "|||"

    for c_i, (m_title, m_dict, m_col, xlim_r, note_txt) in enumerate(cols_spec):
        ax = fig.add_subplot(gs_a[c_i])
        style_open_axes(ax, grid_axis="x")
        ax.axhspan(-0.5, 5.5, color="#FDF2F2", alpha=0.55, zorder=0)
        ax.axhline(5.5, color=PALETTE["muted"], ls="-", lw=0.8, alpha=0.6, zorder=2)

        vals = [m_dict[k] for _, k, _ in ckpt_order]
        neg_vals = [m_dict[k] for _, k, isp in ckpt_order if not isp]
        neg_max = max(neg_vals)

        pos_fill, pos_hatch = pos_styles[m_col]
        bars = ax.barh(y_pos, vals, height=0.62, facecolor=pos_fill, edgecolor=m_col, lw=1.1, zorder=3)
        for rect, (_, _, isp) in zip(bars, ckpt_order):
            if isp:
                rect.set_facecolor(pos_fill)
                rect.set_edgecolor(m_col)
                rect.set_hatch(pos_hatch)
            else:
                rect.set_facecolor(neg_fill)
                rect.set_edgecolor(neg_edge)
                rect.set_hatch(neg_hatch)
        ax.axvline(neg_max, color=PALETTE["neg"], ls="--", lw=1.35, zorder=5)

        for yi, v, (_, _, isp) in zip(y_pos, vals, ckpt_order):
            x_txt = max(v, 0.0) + 0.014 * (xlim_r[1] - xlim_r[0])
            ax.text(x_txt, yi, f"{v:.3f}", ha="left", va="center", fontsize=6.6,
                    fontweight="bold" if isp else "normal",
                    color=PALETTE["ink"] if isp else PALETTE["neg"],
                    bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.78), zorder=6)

        ax.set_xlim(*xlim_r)
        ax.set_ylim(-0.6, len(ckpt_order) - 0.4)
        ax.set_yticks(y_pos)
        if c_i == 0:
            ax.set_yticklabels([lbl for lbl, _, _ in ckpt_order], fontsize=7.8, fontweight="bold")
            for tick, (_, _, isp) in zip(ax.get_yticklabels(), ckpt_order):
                tick.set_color(PALETTE["ours"] if isp else PALETTE["neg"])
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(m_title, fontsize=9.8, fontweight="bold", pad=6, color=PALETTE["ink"])
        ax.text(0.97, 0.04, note_txt, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.0, fontweight="bold",
                color=PALETTE["pass"] if c_i == 0 else (PALETTE["neg"] if c_i == 1 else PALETTE["muted"]),
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", alpha=0.94), zorder=8)

    fig.text(0.52, 0.945,
             "Llama-2-7B Checkpoint Similarity Spectrum: 10 Derived Positives vs. 6 Hard Unrelated Negatives",
             ha="center", va="center", fontsize=10.8, fontweight="bold", color=PALETTE["ink"])

    # =========================================================================
    # BOTTOM ROW: Panel (b) Open-Set 20-Pair Matched Rule + Panel (c) Per-Anchor
    # =========================================================================
    gs_bot = outer[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.24)

    # --- Panel (b) Matched-Rule 20-Pair Open-Set Evaluation ---
    ax_b = fig.add_subplot(gs_bot[0])
    style_open_axes(ax_b, grid_axis="y")

    methods_b = [
        ("Ours", mr["ours"]["auc_mean"], mr["ours"]["accuracy"], mr["ours"]["f1"], mr["ours"]["fpr"], mr["ours"]["n_pass"] / 20.0, "18/20"),
        ("Perturb-CKA", mr["perturb_cka"]["auc_mean"], mr["perturb_cka"]["accuracy"], mr["perturb_cka"]["f1"], mr["perturb_cka"]["fpr"], mr["perturb_cka"]["n_pass"] / 20.0, "20/20"),
        ("REEF", mr["reef"]["auc_mean"], mr["reef"]["accuracy"], mr["reef"]["f1"], mr["reef"]["fpr"], mr["reef"]["n_pass"] / 20.0, "6/20"),
        ("HuRef", sro["methods"]["HuRef"]["auc_mean"], sro["methods"]["HuRef"]["accuracy"], sro["methods"]["HuRef"]["f1"], sro["methods"]["HuRef"]["fpr"], sro["methods"]["HuRef"]["n_pass"] / 20.0, "7/20"),
        ("AWM", sro["methods"]["AWM"]["auc_mean"], sro["methods"]["AWM"]["accuracy"], sro["methods"]["AWM"]["f1"], sro["methods"]["AWM"]["fpr"], sro["methods"]["AWM"]["n_pass"] / 20.0, "9/20"),
    ]
    xb = np.arange(len(methods_b))
    wb = 0.19
    auc_v = [m[1] for m in methods_b]
    f1_v = [m[3] for m in methods_b]
    pass_v = [m[5] for m in methods_b]
    fpr_v = [m[4] for m in methods_b]

    b1 = ax_b.bar(xb - 1.5 * wb, auc_v, width=wb, facecolor="#FFFFFF", edgecolor="#1F77B4", linewidth=1.1, hatch="+++", label="Deploy ROC AUC", zorder=3)
    b2 = ax_b.bar(xb - 0.5 * wb, f1_v, width=wb, facecolor="#FFFFFF", edgecolor="#2CA02C", linewidth=1.1, hatch="---", label="Deployed F1 Score", zorder=3)
    b3 = ax_b.bar(xb + 0.5 * wb, pass_v, width=wb, facecolor="#FFFFFF", edgecolor="#FF7F0E", linewidth=1.1, hatch="\\\\\\", label="20-Pair Gate Pass Rate", zorder=3)
    b4 = ax_b.bar(xb + 1.5 * wb, fpr_v, width=wb, facecolor="#FFFFFF", edgecolor="#D62728", linewidth=1.1, hatch="///", label="Held-out FPR", zorder=3)

    ax_b.axhline(0.10, color=PALETTE["neg"], ls=":", lw=1.25, alpha=0.85, zorder=4)
    ax_b.text(2.38, 0.118, "FPR ≤ 0.10", ha="center", va="bottom", fontsize=7.2, color=PALETTE["neg"], fontweight="bold")

    for xi, (name, av, _, fv, fpv, pv, ptag) in enumerate(methods_b):
        x_pt = xi + (0.72 * wb if xi == 0 else 0.50 * wb)
        ax_b.text(x_pt, pv + 0.022, ptag, ha="center", va="bottom", fontsize=6.9,
                  fontweight="bold", color=PALETTE["huref"] if pv >= 0.9 else PALETTE["ink"],
                  bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.80))
        ax_b.text(xi + 1.55 * wb, fpv + 0.022, f"{fpv * 100:.1f}%", ha="center", va="bottom",
                  fontsize=6.9, fontweight="bold", color=PALETTE["pass"] if fpv <= 0.10 else PALETTE["neg"],
                  bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.80))

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([m[0] for m in methods_b], fontsize=8.2, fontweight="bold")
    ax_b.set_ylim(0.0, 1.26)
    ax_b.set_ylabel("Rate / AUC / Score", fontsize=9.2, fontweight="bold")
    ax_b.set_title("Open-Set Calibration under Identical 20-Pair Seed-0 Protocol",
                   fontsize=9.6, fontweight="bold", pad=8)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=7.4, frameon=True)

    # --- Panel (c) Per-Anchor Generalization across 5 Hard Unrelated Reference Families ---
    ax_c = fig.add_subplot(gs_bot[1])
    style_open_axes(ax_c, grid_axis="y")

    anchor_order = [
        ("neg_qwen2_5_7b", "Qwen2.5-7B"),
        ("neg_llama3_8b", "Llama-3-8B"),
        ("neg_llama1_7b", "Llama-1-7B"),
        ("neg_baichuan_7b", "Baichuan-7B"),
        ("neg_mpt_7b", "MPT-7B"),
    ]
    by_anc = defaultdict(list)
    for d in udata["directions"]:
        by_anc[d["anchor"]].append(d)

    xc = np.arange(len(anchor_order))
    wc = 0.21
    c_aucs = [float(np.mean([x["auc_deploy"] for x in by_anc[k]])) for k, _ in anchor_order]
    c_strong = [float(np.mean([np.mean(x["held_strong_tpr"]) for x in by_anc[k]])) for k, _ in anchor_order]
    c_sft = [float(np.mean([np.mean(x["held_sft_tpr"]) for x in by_anc[k]])) for k, _ in anchor_order]
    c_fpr = [float(np.mean([np.mean(x["held_fpr"]) for x in by_anc[k]])) for k, _ in anchor_order]

    ax_c.bar(xc - 1.5 * wc, c_aucs, width=wc, facecolor="#FFFFFF", edgecolor="#1F77B4", linewidth=1.1, hatch="+++", label="Deploy ROC AUC", zorder=3)
    ax_c.bar(xc - 0.5 * wc, c_strong, width=wc, facecolor="#FFFFFF", edgecolor="#9467BD", linewidth=1.1, hatch="xx", label="Pruning Recall", zorder=3)
    ax_c.bar(xc + 0.5 * wc, c_sft, width=wc, facecolor="#FFFFFF", edgecolor="#2CA02C", linewidth=1.1, hatch="---", label="SFT Recall", zorder=3)
    ax_c.bar(xc + 1.5 * wc, c_fpr, width=wc, facecolor="#FFFFFF", edgecolor="#D62728", linewidth=1.1, hatch="///", label="Held-out FPR", zorder=3)

    ax_c.axhline(0.90, color=PALETTE["pass"], ls="--", lw=1.15, alpha=0.85)
    ax_c.text(4.42, 0.915, "Recall ≥ 0.90", ha="left", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["pass"])
    ax_c.axhline(0.10, color=PALETTE["neg"], ls=":", lw=1.15, alpha=0.85)
    ax_c.text(4.42, 0.115, "FPR ≤ 0.10", ha="left", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE["neg"])

    for xi, fpr_val in zip(xc, c_fpr):
        ax_c.text(xi + 1.5 * wc, fpr_val + 0.018, f"{fpr_val:.3f}", ha="center", va="bottom",
                  fontsize=6.8, fontweight="bold", color=PALETTE["neg"],
                  bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.80))

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in anchor_order], fontsize=7.9, fontweight="bold")
    ax_c.set_xlim(-0.52, 5.10)
    ax_c.set_ylim(0.0, 1.26)
    ax_c.set_ylabel("AUC / TPR / FPR", fontsize=9.2, fontweight="bold")
    ax_c.set_title("Per-Anchor Calibration Generalization Across 5 Reference Families",
                   fontsize=9.6, fontweight="bold", pad=8)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, 0.995), ncol=2, fontsize=7.2, frameon=True)

    fig.subplots_adjust(top=0.90, bottom=0.09, left=0.145, right=0.985)
    save_figure(fig, "fig3_main_lineage_eval")


if __name__ == "__main__":
    build_fig3()

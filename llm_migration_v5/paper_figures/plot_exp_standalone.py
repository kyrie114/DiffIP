"""Standalone single-experiment figures split cleanly from figs 3-7 (18 figures, GMFIP vivid style, parenthesis-free labels)."""
from __future__ import annotations

import math
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

from style_config import (
    V4_DIR, V5_DIR, SOTA_DIR, OUT_DIR, PALETTE,
    setup_publication_style, style_open_axes, load_json
)

STANDALONE_DIR = OUT_DIR / "exp_standalone"


def _save(fig: plt.Figure, stem: str, tight_pad: float = 0.06):
    STANDALONE_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = STANDALONE_DIR / f"{stem}.pdf"
    png_path = STANDALONE_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight", pad_inches=tight_pad)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=tight_pad)
    plt.close(fig)
    print(f"[Saved Standalone] {png_path.name} & {pdf_path.name}")


def build_exp01(mr: dict, sro: dict):
    """Exp 01: Open-set 20-pair matched-rule comparison across the 4 real SOTA methods."""
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=300)
    style_open_axes(ax, grid_axis="y")

    methods = [
        ("Ours", mr["ours"]["accuracy"], mr["ours"]["f1"], mr["ours"]["n_pass"] / 20.0, mr["ours"]["fpr"], "18/20"),
        ("REEF", mr["reef"]["accuracy"], mr["reef"]["f1"], mr["reef"]["n_pass"] / 20.0, mr["reef"]["fpr"], "6/20"),
        ("HuRef", sro["methods"]["HuRef"]["accuracy"], sro["methods"]["HuRef"]["f1"], sro["methods"]["HuRef"]["n_pass"] / 20.0, sro["methods"]["HuRef"]["fpr"], "7/20"),
        ("AWM", sro["methods"]["AWM"]["accuracy"], sro["methods"]["AWM"]["f1"], sro["methods"]["AWM"]["n_pass"] / 20.0, sro["methods"]["AWM"]["fpr"], "9/20"),
    ]
    x = np.arange(len(methods))
    w = 0.19
    acc_v = [m[1] for m in methods]
    f1_v = [m[2] for m in methods]
    pass_v = [m[3] for m in methods]
    fpr_v = [m[4] for m in methods]

    ax.bar(x - 1.5 * w, acc_v, width=w, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++", label="Accuracy", zorder=3)
    ax.bar(x - 0.5 * w, f1_v, width=w, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---", label="F1 Score", zorder=3)
    ax.bar(x + 0.5 * w, pass_v, width=w, facecolor="#FFFFFF", edgecolor="#FF7F0E", lw=1.1, hatch="\\\\\\", label="20-Pair Pass Rate", zorder=3)
    ax.bar(x + 1.5 * w, fpr_v, width=w, facecolor="#FFFFFF", edgecolor="#D62728", lw=1.1, hatch="///", label="Held-out FPR", zorder=3)

    ax.axhline(0.10, color="#D62728", ls=":", lw=1.3, alpha=0.88, zorder=4)
    ax.text(3.43, 0.116, "FPR ≤ 0.10", ha="left", va="bottom", fontsize=7.5, color="#D62728", fontweight="bold")

    ax.text(x[0] - 1.65 * w, acc_v[0] + 0.022, f"{acc_v[0] * 100:.1f}%", ha="center", va="bottom",
            fontsize=7.1, fontweight="bold", color="#1F77B4",
            bbox=dict(boxstyle="square,pad=0.04", fc="#FFFFFF", ec="none", alpha=0.82))

    for xi, (_, _, _, _, fpv, ptag) in enumerate(methods):
        ax.text(xi + 0.5 * w, pass_v[xi] + 0.02, ptag, ha="center", va="bottom", fontsize=7.3,
                fontweight="bold", color="#FF7F0E" if xi == 0 else PALETTE["ink"],
                bbox=dict(boxstyle="square,pad=0.04", fc="#FFFFFF", ec="none", alpha=0.82))
        ax.text(xi + 1.55 * w, fpv + 0.02, f"{fpv * 100:.1f}%", ha="center", va="bottom", fontsize=7.3,
                fontweight="bold", color=PALETTE["pass"] if fpv <= 0.10 else "#D62728",
                bbox=dict(boxstyle="square,pad=0.04", fc="#FFFFFF", ec="none", alpha=0.82))

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in methods], fontsize=9.5, fontweight="bold")
    ax.set_xlim(-0.52, 4.02)
    ax.set_ylim(0.0, 1.28)
    ax.set_ylabel("Metric Value / Rate", fontsize=9.8, fontweight="bold")
    ax.set_title("Open-Set 20-Pair Matched-Rule Comparison", fontsize=10.6, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=8.0, frameon=True)
    _save(fig, "exp01_openset_sota_comparison")


def build_exp02(camo: dict):
    """Exp 02: White-box & activation reparameterization robustness."""
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=300)
    style_open_axes(ax, grid_axis="y")

    attacks = ["Clean", "Permutation", "Aniso Scale", "Rot + RMSNorm"]
    x = np.arange(len(attacks))
    w = 0.18

    def _ret(mk: str, k: str) -> float:
        return camo[mk][k]["mean"] / camo[mk]["clean"]["mean"] * 100.0

    series = [
        ("Ours", [_ret("Ours", k) for k in ("clean", "perm", "aniso_scale", "rot_rmsnorm")], "#1F77B4", "+++"),
        ("REEF", [_ret("REEF", k) for k in ("clean", "perm", "aniso_scale", "rot_rmsnorm")], "#2CA02C", "---"),
        ("HuRef", [_ret("HuRef", k) for k in ("clean", "perm", "aniso_scale", "rot_rmsnorm")], "#FF7F0E", "\\\\\\"),
        ("AWM", [_ret("AWM", k) for k in ("clean", "perm", "aniso_scale", "rot_rmsnorm")], "#9467BD", "xx"),
    ]
    for idx, (lbl, vals, ec, ht) in enumerate(series):
        off = (idx - 1.5) * w
        ax.bar(x + off, vals, width=w, facecolor="#FFFFFF", edgecolor=ec, lw=1.1, hatch=ht, label=lbl, zorder=3)
        for bi, val in enumerate(vals):
            if bi >= 2 and lbl == "Ours":
                ax.text(x[bi] + off, val + 2.0, f"{val:.1f}%", ha="center", va="bottom",
                        fontsize=7.2, fontweight="bold", color="#1F77B4", rotation=90)
            elif bi >= 2 and lbl == "REEF":
                ax.text(x[bi] + off, val + 2.0, "< Neg", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold", color="#D62728", rotation=90)
            elif bi >= 2 and val < 65.0:
                ax.text(x[bi] + off, val + 2.0, f"{val:.1f}%", ha="center", va="bottom",
                        fontsize=7.1, fontweight="bold", color="#D62728", rotation=90)

    ax.axhline(100.0, color=PALETTE["muted"], ls="--", lw=0.95, alpha=0.75, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0.0, 140.0)
    ax.set_ylabel("Score Retention Rate %", fontsize=9.8, fontweight="bold")
    ax.set_title("White-Box & Activation Reparameterization Robustness", fontsize=10.6, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=8.0, frameon=True)
    _save(fig, "exp02_camouflage_robustness")


def build_exp03(meas: dict):
    """Exp 03: Llama-2-7B 16-checkpoint similarity spectrum across 4 methods."""
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 4.9), dpi=300, gridspec_kw={"wspace": 0.08})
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

    specs = [
        ("Ours", ours_m, "#1F77B4", "+++", (0.20, 0.62), "Max Neg = 0.254"),
        ("REEF", reef_m, "#2CA02C", "///", (0.00, 1.08), "Max Neg = 0.970"),
        ("HuRef", huref_m, "#FF7F0E", "\\\\\\", (-0.12, 1.12), "Max Neg = 0.279"),
        ("AWM", awm_m, "#9467BD", "xx", (-0.04, 1.12), "Max Neg = 0.040"),
    ]
    for ci, (title, mdict, ec, ht, xlim_r, note) in enumerate(specs):
        ax = axes[ci]
        style_open_axes(ax, grid_axis="x")
        ax.axhspan(-0.5, 5.5, color="#FDF2F2", alpha=0.55, zorder=0)
        ax.axhline(5.5, color=PALETTE["muted"], ls="-", lw=0.8, alpha=0.6, zorder=2)

        vals = [mdict[k] for _, k, _ in ckpt_order]
        neg_max = max(mdict[k] for _, k, isp in ckpt_order if not isp)
        bars = ax.barh(y_pos, vals, height=0.62, facecolor="#FFFFFF", edgecolor=ec, lw=1.1, zorder=3)
        for rect, (_, _, isp) in zip(bars, ckpt_order):
            rect.set_facecolor("#FFFFFF")
            rect.set_edgecolor(ec if isp else "#D62728")
            rect.set_hatch(ht if isp else "|||")
        ax.axvline(neg_max, color=PALETTE["neg"], ls="--", lw=1.35, zorder=5)

        for yi, v, (_, _, isp) in zip(y_pos, vals, ckpt_order):
            xt = max(v, 0.0) + 0.014 * (xlim_r[1] - xlim_r[0])
            ax.text(xt, yi, f"{v:.3f}", ha="left", va="center", fontsize=6.8,
                    fontweight="bold" if isp else "normal",
                    color=PALETTE["ink"] if isp else PALETTE["neg"],
                    bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.8), zorder=6)

        ax.set_xlim(*xlim_r)
        ax.set_ylim(-0.6, len(ckpt_order) - 0.4)
        ax.set_yticks(y_pos)
        if ci == 0:
            ax.set_yticklabels([lbl for lbl, _, _ in ckpt_order], fontsize=8.3, fontweight="bold")
            for tick, (_, _, isp) in zip(ax.get_yticklabels(), ckpt_order):
                tick.set_color(PALETTE["ours"] if isp else PALETTE["neg"])
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_title(title, fontsize=10.4, fontweight="bold", pad=7)
        ax.text(0.97, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2,
                fontweight="bold", color=PALETTE["pass"] if ci == 0 else (PALETTE["neg"] if ci == 1 else PALETTE["muted"]),
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", alpha=0.94), zorder=8)

    fig.suptitle("Llama-2-7B Checkpoint Similarity Spectrum", fontsize=11.0, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.89, bottom=0.08)
    _save(fig, "exp03_checkpoint_spectrum")


def build_exp04(udata: dict):
    """Exp 04: Per-anchor calibration generalization across 5 unrelated families."""
    fig, ax = plt.subplots(figsize=(7.4, 4.5), dpi=300)
    style_open_axes(ax, grid_axis="y")

    anchors = [
        ("neg_qwen2_5_7b", "Qwen2.5-7B"),
        ("neg_llama3_8b", "Llama-3-8B"),
        ("neg_llama1_7b", "Llama-1-7B"),
        ("neg_baichuan_7b", "Baichuan-7B"),
        ("neg_mpt_7b", "MPT-7B"),
    ]
    by_anc = defaultdict(list)
    for d in udata["directions"]:
        by_anc[d["anchor"]].append(d)

    x = np.arange(len(anchors))
    w = 0.21
    c_aucs = [float(np.mean([r["auc_deploy"] for r in by_anc[k]])) for k, _ in anchors]
    c_strong = [float(np.mean([np.mean(r["held_strong_tpr"]) for r in by_anc[k]])) for k, _ in anchors]
    c_sft = [float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_anc[k]])) for k, _ in anchors]
    c_fpr = [float(np.mean([np.mean(r["held_fpr"]) for r in by_anc[k]])) for k, _ in anchors]

    ax.bar(x - 1.5 * w, c_aucs, width=w, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++", label="Deploy ROC AUC", zorder=3)
    ax.bar(x - 0.5 * w, c_strong, width=w, facecolor="#FFFFFF", edgecolor="#9467BD", lw=1.1, hatch="xx", label="Pruning Recall", zorder=3)
    ax.bar(x + 0.5 * w, c_sft, width=w, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---", label="SFT Recall", zorder=3)
    ax.bar(x + 1.5 * w, c_fpr, width=w, facecolor="#FFFFFF", edgecolor="#D62728", lw=1.1, hatch="///", label="Held-out FPR", zorder=3)

    ax.axhline(0.90, color=PALETTE["pass"], ls="--", lw=1.15, alpha=0.85)
    ax.text(4.42, 0.915, "Recall ≥ 0.90", ha="left", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["pass"])
    ax.axhline(0.10, color=PALETTE["neg"], ls=":", lw=1.15, alpha=0.85)
    ax.text(4.42, 0.115, "FPR ≤ 0.10", ha="left", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["neg"])

    for xi, fv in zip(x, c_fpr):
        ax.text(xi + 1.5 * w, fv + 0.018, f"{fv:.3f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold",
                color=PALETTE["neg"], bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.82))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in anchors], fontsize=8.8, fontweight="bold")
    ax.set_xlim(-0.52, 5.12)
    ax.set_ylim(0.0, 1.26)
    ax.set_ylabel("AUC / TPR / FPR", fontsize=9.6, fontweight="bold")
    ax.set_title("Per-Anchor Calibration Generalization Across 5 Reference Families", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 0.995), ncol=2, fontsize=7.8, frameon=True)
    _save(fig, "exp04_per_anchor_generalization")


def build_exp05():
    """Exp 05: Nine nonlinear feature transforms invariance."""
    fig, ax = plt.subplots(figsize=(7.4, 4.9), dpi=300)
    style_open_axes(ax, grid_axis="x")

    nl_rows = [
        ("Identity", 0.363, 0.006, True),
        ("f2: Block64 + sqrt", 0.373, 0.007, True),
        ("f1: tanh", 0.371, 0.007, True),
        ("f2: Low-Rank tanh", 0.364, 0.006, True),
        ("f1: Signed sqrt", 0.362, 0.006, True),
        ("f1: Perm + sqrt", 0.362, 0.006, True),
        ("f3: LayerMix", 0.362, 0.005, True),
        ("f3: LayerPow", 0.356, 0.005, True),
        ("f1: Scale + tanh", 0.353, 0.006, True),
        ("f1: Signed square", 0.344, 0.006, False),
    ]
    y = np.arange(len(nl_rows))[::-1]
    sims = [r[1] for r in nl_rows]
    stds = [r[2] for r in nl_rows]
    ecols = ["#1F77B4" if r[3] else "#FF7F0E" for r in nl_rows]
    hatches = ["+++" if r[3] else "\\\\\\" for r in nl_rows]
    ecols[0], hatches[0] = "#2CA02C", "///"

    ax.axvspan(0.363 - 0.018, 0.363 + 0.018, color=PALETTE["ours_light"], alpha=0.65,
               label=r"Pre-registered $\pm 0.018$ band", zorder=1)
    ax.axvline(0.254, color=PALETTE["neg"], ls="--", lw=1.35, label="Unrelated Floor", zorder=4)

    bars = ax.barh(y, sims, xerr=stds, height=0.58, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1,
                   capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#1F2937", "zorder": 5}, zorder=3)
    for rect, ec, ht in zip(bars, ecols, hatches):
        rect.set_facecolor("#FFFFFF")
        rect.set_edgecolor(ec)
        rect.set_hatch(ht)
    for yi, (_, sv, sd, _) in zip(y, nl_rows):
        ax.text(sv + sd + 0.004, yi, f"{sv:.3f}", ha="left", va="center",
                fontsize=7.8, fontweight="bold", color=PALETTE["ink"], zorder=6)

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in nl_rows], fontsize=8.5, fontweight="bold")
    ax.set_xlim(0.22, 0.44)
    ax.set_xlabel("Trajectory Similarity S", fontsize=9.6, fontweight="bold")
    ax.set_title("Robustness Under 9 Nonlinear Feature Transforms", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.0, frameon=True)
    _save(fig, "exp05_nonlinear_transforms")


def build_exp06(meas: dict):
    """Exp 06: Marginal equalization & equal-RMS cross-base mixing dose curve."""
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=300)
    style_open_axes(ax, grid_axis="y")

    f5 = meas["fig5a"]
    idx_keep = [0, 3, 4, 5, 6, 7]
    labels = ["Clean\nSFT", "RankGauss", "Equal-RMS\n25% Mix", "Equal-RMS\n50% Mix", "Equal-RMS\n75% Mix", "Shuffle"]
    sims = [f5["sims"][i] for i in idx_keep]
    stds = [f5["stds"][i] for i in idx_keep]
    ecols = ["#1F77B4", "#2CA02C", "#17BECF", "#9467BD", "#8C564B", "#D62728"]
    hatches = ["+++", "---", "++", "xx", "|||", "///"]

    x = np.arange(len(labels))
    bars = ax.bar(x, sims, yerr=stds, width=0.56, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1,
                  capsize=3.2, error_kw={"elinewidth": 1.1, "ecolor": "#1F2937", "zorder": 5}, zorder=3)
    for rect, ec, ht in zip(bars, ecols, hatches):
        rect.set_facecolor("#FFFFFF")
        rect.set_edgecolor(ec)
        rect.set_hatch(ht)

    ax.axhline(0.2533, color=PALETTE["neg"], ls="--", lw=1.35, label="Unrelated Floor", zorder=4)
    ax.axhspan(0.234, 0.274, color=PALETTE["neg_light"], alpha=0.35, label=r"Floor $\pm 0.020$ Band", zorder=1)
    for xi, sv, sd in zip(x, sims, stds):
        ax.text(xi, sv + sd + 0.005, f"{sv:.3f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color=PALETTE["neg"] if xi == 5 else PALETTE["ink"], zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6, fontweight="bold")
    ax.set_ylim(0.20, 0.415)
    ax.set_ylabel("Trajectory Similarity S", fontsize=9.6, fontweight="bold")
    ax.set_title("Marginal Normalization & Equal-RMS Mixing Dose Curve", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    _save(fig, "exp06_marginal_and_mixing")


def build_exp07(mech2x2: dict):
    """Exp 07: 2x2 factorial mechanism dissection."""
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=300)
    style_open_axes(ax, grid_axis="y")

    tqa = mech2x2["truthfulqa_heterogeneous"]
    p_cka = mech2x2["perturbed_cloud_cka"]
    p_als = mech2x2["perturbed_cloud_als_ours"]
    cells = [
        ("TQA + CKA", tqa["cka_sft_clean"], max(tqa["cka_negatives"].values())),
        ("Perturb + CKA", p_cka["sft_clean"], p_cka["max_neg"]),
        ("Perturb + ALS", p_als["sft_clean"], p_als["max_neg"]),
        ("TQA + ALS", float(tqa["als_sft_clean"]), max(float(v) for v in tqa["als_negatives"].values())),
    ]
    x = np.arange(len(cells))
    w = 0.34
    pos_v = [c[1] for c in cells]
    neg_v = [c[2] for c in cells]

    ax.bar(x - w / 2, pos_v, width=w, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++", label="Chat SFT", zorder=3)
    ax.bar(x + w / 2, neg_v, width=w, facecolor="#FFFFFF", edgecolor="#D62728", lw=1.1, hatch="///", label="Worst Hard Negative", zorder=3)

    gap_notes = [
        (0, 0.995, "Gap = −0.002", PALETTE["neg"]),
        (1, max(pos_v[1], neg_v[1]) + 0.03, "Gap = +0.404", "#1F77B4"),
        (2, max(pos_v[2], neg_v[2]) + 0.03, "Gap = +0.110", PALETTE["pass"]),
        (3, 0.04, "~0.000", PALETTE["muted"]),
    ]
    for xi, yp, txt, col in gap_notes:
        ax.text(xi, yp, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cells], fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("Raw Similarity", fontsize=9.6, fontweight="bold")
    ax.set_title("2×2 Mechanism Dissection: Input Cloud × Alignment Operator", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    _save(fig, "exp07_mechanism_2x2")


def build_exp08(f_data: dict, eb: dict):
    """Exp 08: Same-prompt calibration premise ablation."""
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=300)
    style_open_axes(ax, grid_axis="y")

    by_mode = defaultdict(list)
    for r in f_data["rows"]:
        by_mode[r["mode"]].append(r)
    eb128 = [s for s in eb["settings"] if s["N"] == 128][0]
    raw_auc = float(eb128["auc_strong_sft_vs_neg"])
    raw_sft_tpr = float(np.mean([eb128["operating_points"]["fpr0"]["by_seed"][s]["sft"]["tpr"] for s in ("1", "2")]))

    cal_rows = [
        ("Same-Prompt\nΔ_p", float(np.mean([r["auc_deploy"] for r in by_mode["aligned"]])), float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_mode["aligned"]]))),
        ("Raw Global\nThreshold", raw_auc, raw_sft_tpr),
        ("Subtract Const\nMean", float(np.mean([r["auc_deploy"] for r in by_mode["constant"]])), float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_mode["constant"]]))),
        ("Misaligned\nPrompt Δ", float(np.mean([r["auc_deploy"] for r in by_mode["misaligned"]])), float(np.mean([np.mean(r["held_sft_tpr"]) for r in by_mode["misaligned"]]))),
        ("Cross-Scale\n0.5B→7B", raw_auc, 0.154),
    ]
    x = np.arange(len(cal_rows))
    w = 0.34
    aucs = [c[1] for c in cal_rows]
    tprs = [c[2] for c in cal_rows]

    ax.bar(x - w / 2, aucs, width=w, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++", label="Held-out Deploy ROC AUC", zorder=3)
    ax.bar(x + w / 2, tprs, width=w, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---", label="Held-out SFT Recall", zorder=3)
    ax.axhline(0.90, color=PALETTE["neg"], ls="--", lw=1.25, label="Pass Gate", zorder=4)

    for xi, av, tv in zip(x, aucs, tprs):
        ax.text(xi - w / 2, av + 0.018, f"{av:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1F77B4")
        ax.text(xi + w / 2, tv + 0.018, f"{tv:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                color=PALETTE["pass"] if tv >= 0.9 else PALETTE["neg"])

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cal_rows], fontsize=8.4, fontweight="bold")
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("ROC AUC / Held-out SFT Recall", fontsize=9.6, fontweight="bold")
    ax.set_title("Same-Prompt Calibration Premise Ablation", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    _save(fig, "exp08_calibration_ablation")


def build_exp09(egs: dict):
    """Exp 09: New-seed threshold rule generalization."""
    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=300)
    style_open_axes(ax, grid_axis="y")

    rules = [("max1", "max1"), ("band +0.002", "band_rule"), ("max2", "max2")]
    x = np.arange(len(rules))
    w = 0.22
    r_aucs, r_tprs, r_fprs = [], [], []
    for _, rk in rules:
        dirs = egs[rk]["directions"]
        r_aucs.append(float(np.mean([d["auc_deploy"] for d in dirs])))
        r_tprs.append(float(np.mean([h["sft_tpr"] for d in dirs for h in d["held"]])))
        r_fprs.append(float(np.mean([h["fpr"] for d in dirs for h in d["held"]])))

    ax.bar(x - w, r_aucs, width=w, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++", label="Deploy ROC AUC", zorder=3)
    ax.bar(x, r_tprs, width=w, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---", label="Held-out SFT Recall", zorder=3)
    ax.bar(x + w, r_fprs, width=w, facecolor="#FFFFFF", edgecolor="#D62728", lw=1.1, hatch="///", label="Held-out FPR", zorder=3)

    ax.axhline(0.90, color=PALETTE["pass"], ls="--", lw=1.15, alpha=0.85)
    ax.axhline(0.10, color=PALETTE["neg"], ls=":", lw=1.15, alpha=0.85)
    ax.text(2.38, 0.915, "Recall ≥ 0.90", ha="left", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["pass"])
    ax.text(2.38, 0.115, "FPR ≤ 0.10", ha="left", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["neg"])
    for xi, tv, fv in zip(x, r_tprs, r_fprs):
        ax.text(xi, tv + 0.02, f"{tv:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["ink"])
        ax.text(xi + w, fv + 0.02, f"{fv:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["pass"])

    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rules], fontsize=9.0, fontweight="bold")
    ax.set_xlim(-0.48, 2.90)
    ax.set_ylim(0.0, 1.30)
    ax.set_ylabel("AUC / Recall / FPR", fontsize=9.6, fontweight="bold")
    ax.set_title("Unseen-Seed Threshold Generalization", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 0.995), ncol=2, fontsize=7.8, frameon=True)
    _save(fig, "exp09_multiseed_generalization")


def build_exp10(meas: dict):
    """Exp 10: Per-model fingerprint archival storage overhead."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=300)
    style_open_axes(ax, grid_axis="y")

    eff = meas["efficiency"]
    order_s = [0, 2, 1, 3]
    names = ["Ours", "HuRef", "REEF", "AWM"]
    vals = [float(eff["storage_mb"][i]) for i in order_s]
    ecols = ["#1F77B4", "#FF7F0E", "#2CA02C", "#9467BD"]
    hatches = ["+++", "\\\\\\", "---", "xx"]
    lbls = ["32 KB", "12.0 MB", "100 MB", "2,304 MB"]

    bars = ax.bar(np.arange(4), vals, width=0.52, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, zorder=3)
    for rect, ec, ht in zip(bars, ecols, hatches):
        rect.set_facecolor("#FFFFFF")
        rect.set_edgecolor(ec)
        rect.set_hatch(ht)
    ax.set_yscale("log")
    for xi, v, sl in zip(range(4), vals, lbls):
        ax.text(xi, v * 1.45, sl, ha="center", va="bottom", fontsize=8.4,
                fontweight="bold", color="#1F77B4" if xi == 0 else PALETTE["ink"], zorder=6)

    ax.set_xticks(range(4))
    ax.set_xticklabels(names, fontsize=9.2, fontweight="bold")
    ax.set_ylim(0.012, 12000)
    ax.set_ylabel("Fingerprint Footprint in MB", fontsize=9.5, fontweight="bold")
    ax.set_title("Per-Model Fingerprint Storage Overhead", fontsize=10.5, fontweight="bold", pad=8)
    _save(fig, "exp10_storage_overhead")


def build_exp11(meas: dict):
    """Exp 11: Measured online CPU pair verification latency."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=300)
    style_open_axes(ax, grid_axis="y")

    eff = meas["efficiency"]
    order_t = [1, 0, 2, 3]
    names = ["REEF", "Ours", "HuRef", "AWM"]
    vals = [float(eff["online_sec"][i]) for i in order_t]
    ecols = ["#2CA02C", "#1F77B4", "#FF7F0E", "#9467BD"]
    hatches = ["---", "+++", "\\\\\\", "xx"]
    tags = ["0.277 s", "16.4 s", "91.7 s", "268.7 s"]

    bars = ax.bar(np.arange(4), vals, width=0.52, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, zorder=3)
    for rect, ec, ht in zip(bars, ecols, hatches):
        rect.set_facecolor("#FFFFFF")
        rect.set_edgecolor(ec)
        rect.set_hatch(ht)
    ax.set_yscale("log")
    for xi, v, tl in zip(range(4), vals, tags):
        ax.text(xi, v * 1.38, tl, ha="center", va="bottom", fontsize=8.4,
                fontweight="bold", color="#1F77B4" if xi == 1 else PALETTE["ink"], zorder=6)

    ax.set_xticks(range(4))
    ax.set_xticklabels(names, fontsize=9.2, fontweight="bold")
    ax.set_ylim(0.10, 1100)
    ax.set_ylabel("Online Pair Time on CPU in Seconds", fontsize=9.5, fontweight="bold")
    ax.set_title("Measured CPU Pair Verification Latency", fontsize=10.5, fontweight="bold", pad=8)
    _save(fig, "exp11_cpu_latency")


def build_exp12():
    """Exp 12: Perturbation cloud sample budget convergence N in {8..128}."""
    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=300)
    style_open_axes(ax, grid_axis="both")

    ns = [8, 16, 20, 32, 64, 128]
    curves = [
        ("SparseGPT", [0.720, 0.630, 0.613, 0.584, 0.569, 0.559], [0.008, 0.011, 0.008, 0.006, 0.005, 0.007], "#9467BD", "s-"),
        ("Chat SFT", [0.552, 0.437, 0.423, 0.399, 0.375, 0.363], [0.024, 0.017, 0.006, 0.012, 0.013, 0.006], "#1F77B4", "o-"),
        ("Drop-4", [0.530, 0.421, 0.413, 0.392, 0.368, 0.357], [0.014, 0.020, 0.007, 0.011, 0.014, 0.008], "#17BECF", "^--"),
        ("Chinese-LLaMA", [0.459, 0.359, 0.348, 0.326, 0.314, 0.311], [0.005, 0.007, 0.003, 0.002, 0.004, 0.002], "#FF7F0E", "d-."),
        ("Qwen2.5-7B", [0.379, 0.302, 0.296, 0.276, 0.261, 0.254], [0.013, 0.015, 0.009, 0.009, 0.011, 0.008], "#D62728", "x--"),
    ]
    xp = np.arange(len(ns))
    for lbl, mu, sd, col, fmt in curves:
        ma, sa = np.array(mu), np.array(sd)
        ax.plot(xp, ma, fmt, color=col, lw=1.75, ms=5.0, label=lbl, zorder=4)
        ax.fill_between(xp, ma - sa, ma + sa, color=col, alpha=0.14, zorder=2)

    ax.annotate("", xy=(5.12, 0.363), xytext=(5.12, 0.254), arrowprops=dict(arrowstyle="<->", color=PALETTE["pass"], lw=1.5))
    ax.text(5.16, 0.308, "+0.109\ngap", ha="left", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["pass"])
    ax.set_xticks(xp)
    ax.set_xticklabels([str(n) for n in ns], fontsize=8.8, fontweight="bold")
    ax.set_xlim(-0.25, 5.62)
    ax.set_ylim(0.22, 0.78)
    ax.set_xlabel("Perturbation Cloud Budget N", fontsize=9.4, fontweight="bold")
    ax.set_ylabel("Trajectory Similarity S", fontsize=9.4, fontweight="bold")
    ax.set_title(r"Sample Budget Convergence $N \in \{8..128\}$", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)
    _save(fig, "exp12_sample_convergence")


def build_exp13(edim: dict):
    """Exp 13: Ablation 1 - PCA subspace dimension d sensitivity."""
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=300)
    style_open_axes(ax, grid_axis="y")

    dims = [r["dims"] for r in edim["records"]]
    margins = [r["margin"] for r in edim["records"]]
    sems = [r["std"] / math.sqrt(32.0) for r in edim["records"]]
    aucs = [float(np.mean([d["auc_deploy"] for d in r["directions"]])) for r in edim["records"]]
    sfts = [float(np.mean([np.mean(d["held_sft_tpr"]) for d in r["directions"]])) for r in edim["records"]]

    xd = np.arange(len(dims))
    wd = 0.27
    ax.bar(xd - wd, aucs, width=wd, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++", label="Deploy ROC AUC", zorder=3)
    ax.bar(xd, sfts, width=wd, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---", label="Held-out SFT Recall", zorder=3)
    ax_t = ax.twinx()
    ax_t.bar(xd + wd, margins, yerr=sems, width=wd, facecolor="#FFFFFF", edgecolor="#FF7F0E", lw=1.1, hatch="\\\\\\",
             capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#1F2937", "zorder": 5}, label="Relative Margin Δ", zorder=3)

    ax.set_xticks(xd)
    ax.set_xticklabels([f"d={d}" for d in dims], fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.85, 1.05)
    ax_t.set_ylim(0.0, 0.165)
    ax.set_ylabel("ROC AUC / SFT Recall", fontsize=9.4, fontweight="bold", color="#1F77B4")
    ax_t.set_ylabel("Relative Margin Δ", fontsize=9.4, fontweight="bold", color="#FF7F0E")
    ax_t.spines["top"].set_visible(False)
    ax.set_title("Ablation 1: PCA Subspace Dimension d", fontsize=10.5, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_t.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, frameon=True)
    _save(fig, "exp13_ablation_pca_dim")


def build_exp14(elay: dict, emid2: dict, meas: dict):
    """Exp 14: Ablation 2 - Layer selection strategy."""
    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=300)
    style_open_axes(ax, grid_axis="y")

    rec_by = {r["subset"]: r for r in elay["records"]}
    d128_m2 = [d for d in emid2["directions"] if d["N"] == 128]
    mid2_sft = float(np.mean([d["operating_points"]["fpr0"]["by_seed"][s]["sft"]["tpr"] for d in d128_m2 for s in ("1", "2")]))
    mid2_margin = float(meas["mid2_margin"])

    lay_keys = ["control", "uniform8", "mid2", "all", "last4"]
    lay_lbls = ["Even-4", "Uniform-8", "Mid-2", "All-32", "Last-4"]
    recalls, margins = [], []
    for k in lay_keys:
        if k == "mid2":
            recalls.append(mid2_sft)
            margins.append(mid2_margin)
        else:
            rec = rec_by[k]
            recalls.append(float(np.mean([0.5 * (d["held"]["1"]["sft_tpr"] + d["held"]["2"]["sft_tpr"]) for d in rec["directions"]])))
            margins.append(float(rec["margin"]))

    xe = np.arange(len(lay_keys))
    we = 0.34
    ax.bar(xe - we / 2, recalls, width=we, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++", label="Held-out SFT Recall", zorder=3)
    ax.axhline(0.90, color=PALETTE["neg"], ls="--", lw=1.2, label="Pass Gate", zorder=4)
    ax_t = ax.twinx()
    ax_t.bar(xe + we / 2, margins, width=we, facecolor="#FFFFFF", edgecolor="#FF7F0E", lw=1.1, hatch="\\\\\\", label="Relative Margin Δ", zorder=3)
    ax_t.spines["top"].set_visible(False)

    for xi, rv in zip(xe, recalls):
        ax.text(xi - we / 2, rv + 0.015, f"{rv:.3f}", ha="center", va="bottom", fontsize=7.5,
                fontweight="bold", color=PALETTE["pass"] if rv >= 0.90 else PALETTE["neg"])

    ax.set_xticks(xe)
    ax.set_xticklabels(lay_lbls, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.50, 1.12)
    ax_t.set_ylim(0.0, 0.13)
    ax.set_ylabel("Held-out SFT Recall", fontsize=9.4, fontweight="bold", color="#1F77B4")
    ax_t.set_ylabel("Relative Margin Δ", fontsize=9.4, fontweight="bold", color="#FF7F0E")
    ax.set_title("Ablation 2: Layer Selection Strategy", fontsize=10.5, fontweight="bold", pad=8)
    lh1, ll1 = ax.get_legend_handles_labels()
    lh2, ll2 = ax_t.get_legend_handles_labels()
    ax.legend(lh1 + lh2, ll1 + ll2, loc="upper right", fontsize=7.8, frameon=True)
    _save(fig, "exp14_ablation_layer_selection")


def build_exp15(meas: dict, sa: dict):
    """Exp 15: Layer-drop structural pruning stress test."""
    fig, ax = plt.subplots(figsize=(6.8, 4.5), dpi=300)
    style_open_axes(ax, grid_axis="y")

    drop7 = meas["drop7b"]["rows"]
    depths_7b = [0, 2, 4, 8, 12]
    vals_7b = [0.3634, drop7["drop2"]["mean"], drop7["drop4"]["mean"], drop7["drop8"]["mean"], drop7["drop12"]["mean"]]
    depths_05b = [0, 2, 4, 6, 8, 12]
    vals_05b = [
        sa["ours"]["instruct"]["mean"],
        sa["ours"]["drop2"]["mean"],
        sa["ours"]["instruct_prune"]["mean"],
        sa["ours"]["drop6"]["mean"],
        sa["ours"]["drop8"]["mean"],
        sa["ours"]["drop12"]["mean"],
    ]

    ax.plot(depths_7b, vals_7b, "o-", color="#1F77B4", lw=2.0, ms=5.5, label="7B Llama-2 Chat")
    ax.plot(depths_05b, vals_05b, "s--", color="#2CA02C", lw=1.8, ms=5.0, label="0.5B Instruct")
    ax.axhline(0.253, color="#D62728", ls=":", lw=1.35, label="Unrelated Floor")

    for dx, dv in zip(depths_7b, vals_7b):
        ax.text(dx, dv + 0.025, f"{dv:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1F77B4")
    ax.text(12.0, vals_05b[-1] - 0.035, "0.305", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#2CA02C")

    ax.set_xticks([0, 2, 4, 6, 8, 12])
    ax.set_xticklabels(["0", "2", "4", "6", "8", "12"], fontsize=8.8, fontweight="bold")
    ax.set_xlim(-0.8, 13.0)
    ax.set_ylim(0.18, 0.90)
    ax.set_xlabel("Dropped Interior Layers", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Trajectory Similarity S", fontsize=9.4, fontweight="bold")
    ax.set_title("Layer-Drop Structural Pruning Stress Test", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    _save(fig, "exp15_layer_drop_stress")


def build_exp16(sm: dict):
    """Exp 16: Post-fix normalized 4x4 cross-base discrimination matrix."""
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=300)

    bases = ["baseA", "baseB", "baseC", "baseD"]
    b_labels = ["Llama-2-7B", "Llama-3-8B", "Qwen3-8B", "MPT-7B"]
    mat = np.zeros((4, 4))
    for i, bs in enumerate(bases):
        for j, bd in enumerate(bases):
            mat[i, j] = sm["cross_base_matrix"][bs][bd]["mean"]

    vmin, vmax = float(max(0.0, mat.min() - 0.02)), float(min(1.0, mat.max() + 0.02))
    mid = 0.5 * (vmin + vmax)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax)
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            tc = "#FFFFFF" if val > mid else PALETTE["ink"]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9.4, fontweight="bold", color=tc)
        ax.add_patch(plt.Rectangle((i - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec="#1F77B4", lw=1.7, zorder=5))

    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(b_labels, fontsize=8.8, fontweight="bold")
    ax.set_yticklabels(b_labels, fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Target Suspect Cluster", fontsize=9.4, fontweight="bold")
    ax.set_ylabel("Source Victim Model", fontsize=9.4, fontweight="bold")
    ax.set_title("Normalized 4×4 Cross-Base Discrimination Matrix", fontsize=10.4, fontweight="bold", pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Normalized Similarity", fontsize=8.8, fontweight="bold")
    _save(fig, "exp16_cross_base_matrix")


def build_exp17():
    """Exp 17: Qwen3-8B mid-layer energy explosion diagnosis."""
    fig, ax = plt.subplots(figsize=(6.6, 4.5), dpi=300)
    style_open_axes(ax, grid_axis="y")

    q_layers = ["L0", "L12", "L23", "L35"]
    q_sims = [0.998, float(np.exp(-210.0)), float(np.exp(-189.0)), 0.608]
    q_dists = [float(-np.log(0.998)), 210.0, 189.0, float(-np.log(0.608))]

    xb = np.arange(4)
    wb = 0.34
    ax.bar(xb - wb / 2, q_sims, width=wb, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++",
           label="Raw Layer Similarity", zorder=3)
    ax_t = ax.twinx()
    ax_t.bar(xb + wb / 2, q_dists, width=wb, facecolor="#FFFFFF", edgecolor="#D62728", lw=1.1, hatch="///",
             label="Raw Unnormalized Distance", zorder=3)
    ax_t.set_yscale("log")
    ax_t.spines["top"].set_visible(False)

    ax.text(0 - wb / 2, 0.998 + 0.025, "0.998", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1F77B4")
    ax.text(3 - wb / 2, 0.608 + 0.025, "0.608", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1F77B4")
    ax_t.text(1 + wb / 2, 210 * 1.25, "d=210", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#D62728")
    ax_t.text(2 + wb / 2, 189 * 1.25, "d=189", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#D62728")

    ax.set_xticks(xb)
    ax.set_xticklabels(q_layers, fontsize=9.0, fontweight="bold")
    ax.set_xlim(-0.48, 3.68)
    ax.set_ylim(0.0, 1.24)
    ax_t.set_ylim(1e-3, 3500)
    ax.set_ylabel("Raw Per-Layer Similarity", fontsize=9.4, fontweight="bold", color="#1F77B4")
    ax_t.set_ylabel("Raw Unnormalized ALS Distance", fontsize=9.4, fontweight="bold", color="#D62728")
    ax.set_title("Qwen3-8B Mid-Layer Energy Explosion Diagnosis", fontsize=10.4, fontweight="bold", pad=8)
    lh1, ll1 = ax.get_legend_handles_labels()
    lh2, ll2 = ax_t.get_legend_handles_labels()
    ax_t.legend(lh1 + lh2, ll1 + ll2, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=7.8, frameon=True)
    _save(fig, "exp17_midlayer_energy_diagnosis")


def build_exp18(sm: dict, cd: dict):
    """Exp 18: Pre-fix raw vs post-fix normalized mean ROC AUC across 4 bases."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300)
    style_open_axes(ax, grid_axis="y")

    bases = ["baseA", "baseB", "baseC", "baseD"]
    b_labels = ["Llama-2-7B", "Llama-3-8B", "Qwen3-8B", "MPT-7B"]
    roles = ["pruning", "quantization", "finetune", "domain"]

    def _mean_auc(b: str, m: str) -> float:
        return float(np.mean([sm["per_base_role"][b][r][m]["auc"] for r in roles]))

    def _raw_auc(b: str) -> float:
        return float(np.mean([cd["bases"][b]["roles"][r]["raw_mse"]["delta_auc"] for r in roles]))

    xc = np.arange(4)
    wc = 0.175
    ours_pre = [_raw_auc(b) for b in bases]
    ours_norm = [_mean_auc(b, "Ours") for b in bases]
    reef_b = [_mean_auc(b, "REEF") for b in bases]
    huref_b = [_mean_auc(b, "HuRef") for b in bases]
    awm_b = [_mean_auc(b, "AWM") for b in bases]

    ax.bar(xc - 2.0 * wc, ours_pre, width=wc, facecolor="#FFFFFF", edgecolor="#8C564B", lw=1.1, hatch="|||", label="Ours-Raw", zorder=3)
    ax.bar(xc - 1.0 * wc, ours_norm, width=wc, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++", label="Ours-Norm", zorder=3)
    ax.bar(xc + 0.0 * wc, reef_b, width=wc, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---", label="REEF", zorder=3)
    ax.bar(xc + 1.0 * wc, huref_b, width=wc, facecolor="#FFFFFF", edgecolor="#FF7F0E", lw=1.1, hatch="\\\\\\", label="HuRef", zorder=3)
    ax.bar(xc + 2.0 * wc, awm_b, width=wc, facecolor="#FFFFFF", edgecolor="#9467BD", lw=1.1, hatch="xx", label="AWM", zorder=3)

    for i in range(4):
        ax.text(xc[i] - 1.0 * wc, ours_norm[i] + 0.014, f"{ours_norm[i]:.3f}",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1F77B4", rotation=90)
        if i in (2, 3):
            ax.annotate("", xy=(xc[i] - 1.0 * wc, ours_norm[i] - 0.01), xytext=(xc[i] - 2.0 * wc, ours_pre[i] + 0.01),
                        arrowprops=dict(arrowstyle="-|>", color=PALETTE["pass"], lw=1.15, connectionstyle="arc3,rad=-0.22"), zorder=6)

    ax.set_xticks(xc)
    ax.set_xticklabels(b_labels, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.0, 1.32)
    ax.set_ylabel("Mean ROC AUC Across 4 Roles", fontsize=9.4, fontweight="bold")
    ax.set_title("Multi-Base ROC AUC: Raw MSE vs. Normalized Residual Fix", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=7.8, frameon=True)
    _save(fig, "exp18_multibase_auc_comparison")


def build_all():
    setup_publication_style(base_fontsize=10.0)
    meas = load_json(SOTA_DIR / "measured_fill.json")
    mr = load_json(SOTA_DIR / "matched_rule.json")
    sro = load_json(SOTA_DIR / "same_rule_others.json")
    camo = load_json(SOTA_DIR / "camouflage_test.json")
    sm = load_json(SOTA_DIR / "summary_metrics.json")
    cd = load_json(SOTA_DIR / "cross_base_diagnosis.json")
    mech2x2 = load_json(SOTA_DIR / "mechanism_2x2.json")

    udata = load_json(V4_DIR / "exp_unrel_result.json")
    f_data = load_json(V4_DIR / "exp_f_premise.json")
    eb = load_json(V4_DIR / "exp_b_roc_even4.json")
    edim = load_json(V4_DIR / "exp_dim_result.json")
    elay = load_json(V4_DIR / "exp_layers_result.json")
    emid2 = load_json(V4_DIR / "exp_d_calib_mid2.json")
    sa = load_json(V4_DIR / "small_adv" / "results.json")
    egs = load_json(V5_DIR / "exp_gap_seeds_result.json")

    build_exp01(mr, sro)
    build_exp02(camo)
    build_exp03(meas)
    build_exp04(udata)
    build_exp05()
    build_exp06(meas)
    build_exp07(mech2x2)
    build_exp08(f_data, eb)
    build_exp09(egs)
    build_exp10(meas)
    build_exp11(meas)
    build_exp12()
    build_exp13(edim)
    build_exp14(elay, emid2, meas)
    build_exp15(meas, sa)
    build_exp16(sm)
    build_exp17()
    build_exp18(sm, cd)
    print("All 18 standalone experimental figures generated successfully.")


if __name__ == "__main__":
    build_all()

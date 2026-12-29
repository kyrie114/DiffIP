"""Build three clean, purpose-built figures splitting legacy Fig. 6 into V-A, V-D, and V-E:
1. fig_layerdrop_resilience.{pdf,png}  -> Section V-A (Benign Structural LayerDrop)
2. fig_sensitivity_ablations.{pdf,png} -> Section V-D (2x2: N, d, K, and |D| prompt budget)
3. fig_efficiency_overhead.{pdf,png}   -> Section V-E (1x2: Storage Footprint & CPU Latency)
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from style_config import (
    ROOT, V4_RES, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)
from audit_figures import audit_figure

OVERLEAF_FIG_DIR = ROOT / "paper_overleaf" / "figures"


def compute_prompt_budget_sweep():
    """Compute |D| in {4, 8, 12, 16, 24, 32} tail-calibration convergence across all 90 ordered pairs
    of the 10 locally cached independent 7B negative families (usable_pool_sim/*.npy, zero GPU)."""
    ups_dir = SOTA_DIR / "usable_pool_sim"
    negs = sorted([p.stem for p in ups_dir.glob("neg_*.npy")])
    poss = ["pos_vicuna", "quant_int4", "quant_int8", "cpt_wizardmath", "cpt_codellama", "cpt_llemma"]
    arrs = {k: np.load(ups_dir / f"{k}.npy") for k in negs + poss}

    # All 10 * 9 = 90 ordered (R, C) calibration pairs across the 10 independent families
    pairs = [(r, c) for r in negs for c in negs if r != c]
    rng = np.random.default_rng(42)

    d_sizes = [4, 8, 12, 16, 24, 32]
    results = []
    for d_sz in d_sizes:
        n_draws = 1 if d_sz == 32 else 100
        fpr_means, fpr_stds, rec_means = [], [], []
        all_fprs = []
        all_recs = []
        for _ in range(n_draws):
            idx = np.arange(32) if d_sz == 32 else rng.choice(32, size=d_sz, replace=False)
            for r_k, c_k in pairs:
                R = arrs[r_k]
                C = arrs[c_k]
                tau = np.max(C[idx, 0] - R[idx, 0])
                fp = float(np.mean((C[idx, 1:] - R[idx, 1:]) > tau))
                all_fprs.append(fp)
            # Track recall on quant + vicuna (strong/deployment subset in local cache) for clean reference
            for r_k, c_k in pairs[:20]:
                R = arrs[r_k]
                C = arrs[c_k]
                tau = np.max(C[idx, 0] - R[idx, 0])
                pos_r = [float(np.mean((arrs[pk][idx, 1:] - R[idx, 1:]) > tau)) for pk in ["quant_int4", "quant_int8", "pos_vicuna"]]
                all_recs.append(float(np.mean(pos_r)))
        fpr_mu = float(np.mean(all_fprs))
        fpr_sd = float(np.std(all_fprs))
        fpr_q25 = float(np.percentile(all_fprs, 25))
        fpr_q75 = float(np.percentile(all_fprs, 75))
        fpr_p90 = float(np.percentile(all_fprs, 90))
        rec_mu = float(np.mean(all_recs))
        results.append({
            "D": d_sz,
            "fpr_mean": fpr_mu,
            "fpr_std": fpr_sd,
            "fpr_q25": fpr_q25,
            "fpr_q75": fpr_q75,
            "fpr_p90": fpr_p90,
            "rec_mean": rec_mu,
            "n_pairs": len(pairs),
            "n_draws": n_draws,
        })
        print(f"[|D|={d_sz:2d}] 90-pair Calib-FPR = {fpr_mu*100:5.2f}% (IQR=[{fpr_q25*100:4.1f}%, {fpr_q75*100:4.1f}%], p90={fpr_p90*100:5.2f}%), Deploy-Rec = {rec_mu*100:5.2f}%")
    return results


def build_fig_layerdrop():
    setup_publication_style(base_fontsize=10.0)
    meas = load_json(SOTA_DIR / "measured_fill.json")
    sa = load_json(V4_RES / "small_adv_results.json")

    fig, ax = plt.subplots(1, 1, figsize=(4.55, 2.85), dpi=300)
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

    ax.plot(depths_7b, vals_7b, "o-", color=PALETTE["ours"], lw=2.1, ms=5.5, label="Llama-2-7B Chat (32L)", zorder=4)
    ax.plot(depths_05b, vals_05b, "s--", color=PALETTE["reef"], lw=2.0, ms=5.0, label="Qwen2.5-0.5B Inst. (24L)", zorder=4)
    ax.axhline(0.253, color=PALETTE["neg"], ls=":", lw=1.4, label="7B Unrelated Floor (0.253)", zorder=3)
    ax.axhline(0.237, color=PALETTE["huref"], ls="-.", lw=1.2, alpha=0.85, label="0.5B Unrelated Floor (0.237)", zorder=3)

    for dx, dv in zip(depths_7b, vals_7b):
        if dx in (0, 4, 12):
            y_off = 0.032 if dx != 12 else 0.036
            ax.text(dx, dv + y_off, f"{dv:.3f}", ha="center", va="bottom",
                    fontsize=9.2, fontweight="bold", color=PALETTE["ours"])
    ax.text(0.3, vals_05b[0] + 0.025, f"{vals_05b[0]:.3f}", ha="left", va="bottom",
            fontsize=9.0, fontweight="bold", color=PALETTE["reef"])
    ax.text(8.0, vals_05b[4] - 0.042, f"{vals_05b[4]:.3f}", ha="center", va="top",
            fontsize=9.0, fontweight="bold", color=PALETTE["reef"])
    ax.text(11.35, vals_05b[-1] - 0.002, f"{vals_05b[-1]:.3f}", ha="right", va="center",
            fontsize=9.0, fontweight="bold", color=PALETTE["reef"],
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.88))

    ax.set_xticks([0, 2, 4, 6, 8, 12])
    ax.set_xticklabels(["0", "2", "4", "6", "8", "12"], fontsize=9.5, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.5)
    ax.set_xlim(-0.8, 13.0)
    ax.set_ylim(0.18, 0.96)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Dropped Interior Decoder Layers", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Raw Similarity $S$", fontsize=9.8, fontweight="bold")
    ax.set_title("Layer-Drop Structural Pruning Resilience", fontsize=10.5, fontweight="bold", pad=7)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, borderpad=0.3, handlelength=1.6)

    fig.tight_layout()
    audit_figure(fig, "fig_layerdrop_resilience", print_width_in=3.45, min_eff_pt=6.5)
    pdf_p, _ = save_figure(fig, "fig_layerdrop_resilience", tight_pad=0.05)
    shutil.copyfile(pdf_p, OVERLEAF_FIG_DIR / pdf_p.name)


def build_fig_ablations(d_sweep):
    setup_publication_style(base_fontsize=10.2)
    meas = load_json(SOTA_DIR / "measured_fill.json")
    edim = load_json(V4_RES / "exp_dim_result.json")
    elay = load_json(V4_RES / "exp_layers_result.json")
    emid2 = load_json(V4_RES / "exp_d_calib_mid2.json")

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.65), dpi=300,
                             gridspec_kw={"wspace": 0.30, "hspace": 0.48})
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    default_band = "#EBF5FB"

    # =========================================================================
    # (a) Perturbation Cloud Size N: Positive-Negative Gap Stabilizes
    # =========================================================================
    style_open_axes(ax_a, grid_axis="both")
    ns = np.array([8, 16, 20, 32, 64, 128])
    conv_curves = [
        ("SparseGPT (Prune)", [0.720, 0.630, 0.613, 0.584, 0.569, 0.559], [0.008, 0.011, 0.008, 0.006, 0.005, 0.007], "#6C5B7B", "s-"),
        ("Llama-2-Chat (SFT)", [0.552, 0.437, 0.423, 0.399, 0.375, 0.363], [0.024, 0.017, 0.006, 0.012, 0.013, 0.006], PALETTE["ours"], "o-"),
        ("Chinese-LLaMA (CPT)", [0.459, 0.359, 0.348, 0.326, 0.314, 0.311], [0.005, 0.007, 0.003, 0.002, 0.004, 0.002], PALETTE["huref"], "d-."),
        ("Qwen2.5 (Unrelated)", [0.379, 0.302, 0.296, 0.276, 0.261, 0.254], [0.013, 0.015, 0.009, 0.009, 0.011, 0.008], PALETTE["neg"], "x--"),
    ]
    x_pos = np.arange(len(ns))
    ax_a.axvspan(4.65, 5.35, color=default_band, alpha=0.95, zorder=0)
    for lbl, mu, sd, col, fmt in conv_curves:
        mu_a, sd_a = np.array(mu), np.array(sd)
        lw = 2.2 if "Chat" in lbl or "Unrelated" in lbl else 1.85
        ax_a.plot(x_pos, mu_a, fmt, color=col, lw=lw, ms=5.0, label=lbl, zorder=4)
        ax_a.fill_between(x_pos, mu_a - sd_a, mu_a + sd_a, color=col, alpha=0.13, zorder=2)

    # Light crimson floor shading below unrelated curve
    unrel_mu = np.array(conv_curves[-1][1])
    ax_a.fill_between(x_pos, 0.20, unrel_mu, color=PALETTE["neg"], alpha=0.05, zorder=1)

    ax_a.annotate("", xy=(5.18, 0.363), xytext=(5.18, 0.254),
                  arrowprops=dict(arrowstyle="<->", color=PALETTE["pass"], lw=1.6))
    ax_a.text(5.28, 0.308, "+0.11", ha="left", va="center", fontsize=9.2,
              fontweight="bold", color=PALETTE["pass"])
    ax_a.text(5.0, 0.214, "Default", ha="center", va="center", fontsize=8.8,
              fontweight="bold", color=PALETTE["ours"])

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([str(n) for n in ns], fontsize=9.5, fontweight="bold")
    ax_a.set_xlim(-0.30, 6.18)
    ax_a.set_ylim(0.18, 0.94)
    ax_a.set_yticks([0.25, 0.45, 0.65, 0.85])
    ax_a.set_xlabel("Perturbation Cloud Size $N$", fontsize=10.0, fontweight="bold")
    ax_a.set_ylabel("Raw Similarity $S$", fontsize=10.0, fontweight="bold")
    ax_a.set_title("(a) Cloud Size $N$: Gap Stabilizes", fontsize=10.5, fontweight="bold", pad=7)
    ax_a.legend(loc="upper right", ncol=1, fontsize=8.8, frameon=True,
                handlelength=1.6, handletextpad=0.45, borderpad=0.30)

    # =========================================================================
    # (b) PCA Rank d: Saturated at d=8 (Single Y-Axis, No Dual-Axis Clutter)
    # =========================================================================
    style_open_axes(ax_b, grid_axis="both")
    dims = [r["dims"] for r in edim["records"]]
    aucs_d = [float(np.mean([d["auc_deploy"] for d in r["directions"]])) for r in edim["records"]]
    sfts_d = [float(np.mean([np.mean(d["held_sft_tpr"]) for d in r["directions"]])) for r in edim["records"]]
    xd = np.arange(len(dims))

    ax_b.axvspan(-0.35, 0.35, color=default_band, alpha=0.95, zorder=0)
    ax_b.plot(xd, aucs_d, "o-", color=PALETTE["ours"], lw=2.2, ms=5.8, label="ROC AUC", zorder=4)
    ax_b.plot(xd, sfts_d, "s--", color=PALETTE["reef"], lw=2.1, ms=5.4, label="Held-Out SFT Recall", zorder=4)

    for xi, sv in zip(xd, sfts_d):
        if xi in (0, 2, 5):
            ax_b.text(xi, sv - 0.0045, f"{sv:.3f}", ha="center", va="top",
                      fontsize=9.0, fontweight="bold", color=PALETTE["reef"])

    ax_b.text(0.0, 0.957, "Default\n(32 KB)", ha="center", va="center", fontsize=8.8,
              fontweight="bold", color=PALETTE["ours"],
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=PALETTE["ours_mid"], lw=0.9))
    ax_b.text(3.2, 0.968, "Flat above $d=8$\n($5\\times$ storage at $d=40$)", ha="center", va="center",
              fontsize=8.8, color=PALETTE["muted"],
              bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8))

    ax_b.set_xticks(xd)
    ax_b.set_xticklabels([f"{d}" for d in dims], fontsize=9.5, fontweight="bold")
    ax_b.set_xlim(-0.52, len(dims) - 0.45)
    ax_b.set_ylim(0.948, 1.008)
    ax_b.set_yticks([0.95, 0.97, 0.99, 1.00])
    ax_b.set_xlabel("PCA Subspace Rank $d$", fontsize=10.0, fontweight="bold")
    ax_b.set_ylabel("Verification Score", fontsize=10.0, fontweight="bold")
    ax_b.set_title("(b) PCA Rank $d$: Saturates at $d=8$", fontsize=10.5, fontweight="bold", pad=7)
    ax_b.legend(loc="lower right", fontsize=8.8, frameon=True, borderpad=0.30, handlelength=1.6)

    # =========================================================================
    # (c) Layer Policy: Clean Horizontal Bar Chart (Single Axis, Zero Rotation)
    # =========================================================================
    style_open_axes(ax_c, grid_axis="x")
    rec_by = {r["subset"]: r for r in elay["records"]}
    d128_m2 = [d for d in emid2["directions"] if d["N"] == 128]
    mid2_sft = float(np.mean([d["operating_points"]["fpr0"]["by_seed"][s]["sft"]["tpr"] for d in d128_m2 for s in ("1", "2")]))

    lay_keys = ["control", "uniform8", "mid2", "all", "last4"]
    lay_lbls = ["Even4 (Default)", r"Unif8 ($2\times$ size)", "Mid2 (2L)", r"All32 ($8\times$ size)", "Last4 (4L)"]
    lay_recalls = []
    for k in lay_keys:
        if k == "mid2":
            lay_recalls.append(mid2_sft)
        else:
            rec = rec_by[k]
            lay_recalls.append(float(np.mean([0.5 * (d["held"]["1"]["sft_tpr"] + d["held"]["2"]["sft_tpr"]) for d in rec["directions"]])))

    yc = np.arange(len(lay_keys))
    bar_cols = [PALETTE["ours"], PALETTE["ours_mid"], "#CBD5E1", "#CBD5E1", "#CBD5E1"]
    edge_cols = [PALETTE["ours"], PALETTE["ours_mid"], "#94A3B8", "#94A3B8", "#94A3B8"]

    ax_c.barh(yc, lay_recalls, height=0.58, color=bar_cols, edgecolor=edge_cols, lw=0.9, zorder=3)
    ax_c.axvline(0.90, color=PALETTE["neg"], ls="--", lw=1.5, zorder=4)
    ax_c.text(0.905, 4.35, "Pass Gate (0.90)", ha="left", va="center",
              fontsize=8.8, fontweight="bold", color=PALETTE["neg"])

    for yi, rv in zip(yc, lay_recalls):
        col = PALETTE["pass"] if rv >= 0.90 else PALETTE["neg"]
        if 0.84 <= rv < 0.90:
            ax_c.text(rv - 0.008, yi, f"{rv:.3f}", ha="right", va="center",
                      fontsize=9.2, fontweight="bold", color=col, zorder=6)
        else:
            ax_c.text(rv + 0.008, yi, f"{rv:.3f}", ha="left", va="center",
                      fontsize=9.2, fontweight="bold", color=col, zorder=6)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(lay_lbls, fontsize=9.2, fontweight="bold")
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.60, 1.075)
    ax_c.set_xticks([0.65, 0.75, 0.85, 0.90, 1.00])
    ax_c.set_xlabel("Held-Out SFT Recall", fontsize=10.0, fontweight="bold")
    ax_c.set_title("(c) Layer Policy: Sparse Full-Depth Wins", fontsize=10.5, fontweight="bold", pad=7)

    # =========================================================================
    # (d) Prompt Corpus Size |D|: Tail Calibrator FPR Drops 5.4x (IQR Band)
    # =========================================================================
    style_open_axes(ax_d, grid_axis="both")
    ds = [r["D"] for r in d_sweep]
    fpr_m = np.array([r["fpr_mean"] * 100.0 for r in d_sweep])
    fpr_q25 = np.array([r["fpr_q25"] * 100.0 for r in d_sweep])
    fpr_q75 = np.array([r["fpr_q75"] * 100.0 for r in d_sweep])
    xd_p = np.arange(len(ds))

    ax_d.axvspan(4.65, 5.35, color=default_band, alpha=0.95, zorder=0)
    ax_d.axhspan(0.0, 5.0, color="#E8F8F5", alpha=0.75, zorder=0)
    ax_d.axhline(5.0, color=PALETTE["pass"], ls="--", lw=1.35, label="5% FPR Target", zorder=3)

    ax_d.plot(xd_p, fpr_m, "o-", color=PALETTE["neg"], lw=2.2, ms=5.8, label="Mean Calib. FPR (90 Pairs)", zorder=4)
    ax_d.fill_between(xd_p, fpr_q25, fpr_q75, color=PALETTE["neg"], alpha=0.16, label="Interquartile Range (IQR)", zorder=2)

    for xi, fv in zip(xd_p, fpr_m):
        y_off = 1.3 if xi != 0 else 1.5
        ax_d.text(xi, fv + y_off, f"{fv:.1f}%", ha="center", va="bottom",
                  fontsize=9.1, fontweight="bold", color=PALETTE["neg"] if fv > 5.0 else PALETTE["pass"])

    ax_d.text(5.0, 1.35, "Default", ha="center", va="center", fontsize=8.8,
              fontweight="bold", color=PALETTE["ours"])
    ax_d.text(2.60, 17.6, "5.4$\\times$ lower FPR\n(18.4% $\\rightarrow$ 3.4%)", ha="center", va="center",
              fontsize=9.0, fontweight="bold", color=PALETTE["ink"],
              bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=PALETTE["neg_mid"], lw=0.9))

    ax_d.set_xticks(xd_p)
    ax_d.set_xticklabels([str(v) for v in ds], fontsize=9.5, fontweight="bold")
    ax_d.set_xlim(-0.35, len(ds) - 0.45)
    ax_d.set_ylim(0.0, 29.0)
    ax_d.set_yticks([0, 5, 10, 15, 20, 25])
    ax_d.set_xlabel(r"Prompt Corpus Size $|D|$", fontsize=10.0, fontweight="bold")
    ax_d.set_ylabel("Held-Out Calibrator FPR (%)", fontsize=10.0, fontweight="bold")
    ax_d.set_title(r"(d) Prompt Count $|D|$: Tail FPR Drops $5.4\times$", fontsize=10.5, fontweight="bold", pad=7)
    ax_d.legend(loc="upper right", fontsize=8.8, frameon=True, borderpad=0.28, handlelength=1.5)

    fig.subplots_adjust(bottom=0.10, top=0.93, left=0.09, right=0.98)
    audit_figure(fig, "fig_sensitivity_ablations", print_width_in=6.80, min_eff_pt=6.5)
    pdf_p, _ = save_figure(fig, "fig_sensitivity_ablations", tight_pad=0.06)
    shutil.copyfile(pdf_p, OVERLEAF_FIG_DIR / pdf_p.name)


def build_fig_efficiency():
    setup_publication_style(base_fontsize=10.0)
    meas = load_json(SOTA_DIR / "measured_fill.json")
    eff = meas["efficiency"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.2, 2.65), dpi=300,
                                     gridspec_kw={"wspace": 0.42})

    # (a) Storage
    style_open_axes(ax_a, grid_axis="y")
    m_names = ["LLMIP", "HuRef", "REEF", "AWM"]
    order_s = [0, 2, 1, 3]
    storage_mb = [float(eff["storage_mb"][i]) for i in order_s]
    s_cols = ["#2B5B84", "#E68A2E", "#2A9D8F", "#7A68A6"]
    s_lbls = ["32KB", "12MB", "100MB", "2.3GB"]

    ax_a.bar(np.arange(4), storage_mb, width=0.56, color=s_cols, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
    ax_a.set_yscale("log")
    for xi, val, sl in zip(range(4), storage_mb, s_lbls):
        ax_a.text(xi, val * 1.48, sl, ha="center", va="bottom", fontsize=9.0,
                  fontweight="bold", color=PALETTE["ours"] if xi == 0 else PALETTE["ink"], zorder=6)
    ax_a.set_xticks(range(4))
    ax_a.set_xticklabels(m_names, fontsize=9.0, fontweight="bold")
    ax_a.tick_params(axis="y", labelsize=9.0)
    ax_a.set_ylim(0.012, 28000)
    ax_a.set_yticks([1e-1, 1e1, 1e3])
    ax_a.set_ylabel("Footprint (MB)", fontsize=9.5, fontweight="bold")
    ax_a.set_title("(a) Storage / Probe", fontsize=10.0, fontweight="bold", pad=6)

    # (b) CPU Time
    style_open_axes(ax_b, grid_axis="y")
    order_t = [1, 0, 2, 3]
    t_names = ["REEF", "LLMIP", "HuRef", "AWM"]
    t_vals = [float(eff["online_sec"][i]) for i in order_t]
    t_cols = ["#2A9D8F", "#2B5B84", "#E68A2E", "#7A68A6"]
    t_tags = ["0.28s", "16.4s", "91.7s", "269s"]

    ax_b.bar(np.arange(4), t_vals, width=0.56, color=t_cols, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
    ax_b.set_yscale("log")
    for xi, val, tl in zip(range(4), t_vals, t_tags):
        ax_b.text(xi, val * 1.42, tl, ha="center", va="bottom", fontsize=9.0,
                  fontweight="bold", color=PALETTE["ours"] if xi == 1 else PALETTE["ink"], zorder=6)
    ax_b.set_xticks(range(4))
    ax_b.set_xticklabels(t_names, fontsize=9.0, fontweight="bold")
    ax_b.tick_params(axis="y", labelsize=9.0)
    ax_b.set_ylim(0.08, 2200)
    ax_b.set_yticks([1e0, 1e1, 1e2, 1e3])
    ax_b.set_ylabel("Pair Time (s)", fontsize=9.5, fontweight="bold")
    ax_b.set_title("(b) CPU Pair Latency", fontsize=10.0, fontweight="bold", pad=6)

    fig.subplots_adjust(bottom=0.14, top=0.88, left=0.13, right=0.98)
    audit_figure(fig, "fig_efficiency_overhead", print_width_in=3.45, min_eff_pt=6.0)
    pdf_p, _ = save_figure(fig, "fig_efficiency_overhead", tight_pad=0.05)
    shutil.copyfile(pdf_p, OVERLEAF_FIG_DIR / pdf_p.name)


if __name__ == "__main__":
    d_sweep = compute_prompt_budget_sweep()
    build_fig_layerdrop()
    build_fig_ablations(d_sweep)
    build_fig_efficiency()
    print("All 3 split figures built and copied to paper_overleaf/figures/!")

"""Figure 6: Efficiency Trade-offs, Sample Convergence (N), PCA Dimension (d), Layer Ablations & Scope Boundaries."""
from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt

from style_config import (
    V4_DIR, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)


def build_fig6():
    setup_publication_style(base_fontsize=10.2)

    meas = load_json(SOTA_DIR / "measured_fill.json")
    edim = load_json(V4_DIR / "exp_dim_result.json")
    elay = load_json(V4_DIR / "exp_layers_result.json")
    emid2 = load_json(V4_DIR / "exp_d_calib_mid2.json")
    sa = load_json(V4_DIR / "small_adv" / "results.json")

    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.6), dpi=300,
                             gridspec_kw={"wspace": 0.29, "hspace": 0.34})
    ax_a, ax_b, ax_c = axes[0, 0], axes[0, 1], axes[0, 2]
    ax_d, ax_e, ax_f = axes[1, 0], axes[1, 1], axes[1, 2]

    # =========================================================================
    # PANEL (a): Fingerprint Storage Footprint (Log Scale, measured_fill.json)
    # =========================================================================
    style_open_axes(ax_a, grid_axis="y")
    eff = meas["efficiency"]
    m_names = ["Ours", "HuRef", "REEF", "AWM"]
    # Re-order by [Ours=0, HuRef=2, REEF=1, AWM=3] for crisp ascending size visual!
    order_s = [0, 2, 1, 3]
    storage_mb = [float(eff["storage_mb"][i]) for i in order_s]
    s_fcols = ["#FFFFFF"] * 4
    s_ecols = ["#1F77B4", "#FF7F0E", "#2CA02C", "#9467BD"]
    s_hatches = ["+++", "\\\\\\", "---", "xx"]
    s_lbls = ["32 KB", "12.0 MB", "100 MB", "2,304 MB"]

    bars_a = ax_a.bar(np.arange(4), storage_mb, width=0.52, facecolor="#FFFFFF", edgecolor="#1F77B4", linewidth=1.1, zorder=3)
    for rect, fc, ec, ht in zip(bars_a, s_fcols, s_ecols, s_hatches):
        rect.set_facecolor(fc)
        rect.set_edgecolor(ec)
        rect.set_hatch(ht)
    ax_a.set_yscale("log")
    for xi, val, sl in zip(range(4), storage_mb, s_lbls):
        ax_a.text(xi, val * 1.45, sl, ha="center", va="bottom", fontsize=7.6,
                  fontweight="bold", color=PALETTE["ours"] if xi == 0 else PALETTE["ink"], zorder=6)
    ax_a.set_xticks(range(4))
    ax_a.set_xticklabels(m_names, fontsize=8.0, fontweight="bold")
    ax_a.set_ylim(0.012, 18000)
    ax_a.set_ylabel("Fingerprint Footprint in MB", fontsize=8.8, fontweight="bold")
    ax_a.set_title("Per-Model Fingerprint Storage Overhead", fontsize=10.0, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL (b): Online CPU Pair Scoring Time (measured_fill.json)
    # =========================================================================
    style_open_axes(ax_b, grid_axis="y")
    order_t = [1, 0, 2, 3]  # REEF stored-CKA, Ours, HuRef, AWM
    t_names = ["REEF", "Ours", "HuRef", "AWM"]
    t_vals = [float(eff["online_sec"][i]) for i in order_t]
    t_fcols = ["#FFFFFF"] * 4
    t_ecols = ["#2CA02C", "#1F77B4", "#FF7F0E", "#9467BD"]
    t_hatches = ["---", "+++", "\\\\\\", "xx"]
    t_tags = ["0.277 s", "16.4 s", "91.7 s", "268.7 s"]

    bars_b = ax_b.bar(np.arange(4), t_vals, width=0.52, facecolor="#FFFFFF", edgecolor="#1F77B4", linewidth=1.1, zorder=3)
    for rect, fc, ec, ht in zip(bars_b, t_fcols, t_ecols, t_hatches):
        rect.set_facecolor(fc)
        rect.set_edgecolor(ec)
        rect.set_hatch(ht)
    ax_b.set_yscale("log")
    for xi, val, tl in zip(range(4), t_vals, t_tags):
        ax_b.text(xi, val * 1.38, tl, ha="center", va="bottom", fontsize=7.4,
                  fontweight="bold", color=PALETTE["ink"], zorder=6)
    ax_b.set_xticks(range(4))
    ax_b.set_xticklabels(t_names, fontsize=7.8, fontweight="bold")
    ax_b.set_ylim(0.10, 1400)
    ax_b.set_ylabel("Online Pair Time on CPU in Seconds", fontsize=8.8, fontweight="bold")
    ax_b.set_title("Measured CPU Pair Verification Latency", fontsize=10.0, fontweight="bold", pad=8)

    # =========================================================================
    # PANEL (c): Sample Budget Convergence N ∈ {8, 16, 20, 32, 64, 128}
    # Data verified verbatim from llm_migration_v4/实验报告.md lines 85-95
    # =========================================================================
    style_open_axes(ax_c, grid_axis="both")
    ns = np.array([8, 16, 20, 32, 64, 128])
    conv_curves = [
        ("SparseGPT", [0.720, 0.630, 0.613, 0.584, 0.569, 0.559], [0.008, 0.011, 0.008, 0.006, 0.005, 0.007], PALETTE["awm"], "s-"),
        ("Chat SFT", [0.552, 0.437, 0.423, 0.399, 0.375, 0.363], [0.024, 0.017, 0.006, 0.012, 0.013, 0.006], PALETTE["ours"], "o-"),
        ("Drop-4", [0.530, 0.421, 0.413, 0.392, 0.368, 0.357], [0.014, 0.020, 0.007, 0.011, 0.014, 0.008], PALETTE["ours_mid"], "^--"),
        ("Chinese-LLaMA", [0.459, 0.359, 0.348, 0.326, 0.314, 0.311], [0.005, 0.007, 0.003, 0.002, 0.004, 0.002], PALETTE["huref"], "d-."),
        ("Qwen2.5-7B", [0.379, 0.302, 0.296, 0.276, 0.261, 0.254], [0.013, 0.015, 0.009, 0.009, 0.011, 0.008], PALETTE["neg"], "x--"),
    ]
    x_pos = np.arange(len(ns))
    for lbl, mu, sd, col, fmt in conv_curves:
        mu_a, sd_a = np.array(mu), np.array(sd)
        ax_c.plot(x_pos, mu_a, fmt, color=col, lw=1.7, ms=5.0, label=lbl, zorder=4)
        ax_c.fill_between(x_pos, mu_a - sd_a, mu_a + sd_a, color=col, alpha=0.14, zorder=2)

    ax_c.annotate(
        "", xy=(5.12, 0.363), xytext=(5.12, 0.254),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["pass"], lw=1.5)
    )
    ax_c.text(5.16, 0.308, "+0.109\ngap", ha="left", va="center", fontsize=7.2,
              fontweight="bold", color=PALETTE["pass"])

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([str(n) for n in ns], fontsize=8.2, fontweight="bold")
    ax_c.set_xlim(-0.25, 5.58)
    ax_c.set_ylim(0.22, 0.78)
    ax_c.set_xlabel("Perturbation Cloud Budget N", fontsize=8.8, fontweight="bold")
    ax_c.set_ylabel("Trajectory Similarity S", fontsize=8.8, fontweight="bold")
    ax_c.set_title("Sample Budget Convergence", fontsize=10.0, fontweight="bold", pad=8)
    ax_c.legend(loc="upper right", fontsize=7.0, frameon=True)

    # =========================================================================
    # PANEL (d): PCA Subspace Dimension Ablation d ∈ {8, 10, 15, 20, 30, 40}
    # =========================================================================
    style_open_axes(ax_d, grid_axis="y")
    dims = [r["dims"] for r in edim["records"]]
    margins_d = [r["margin"] for r in edim["records"]]
    sems_d = [r["std"] / math.sqrt(32.0) for r in edim["records"]]
    aucs_d = [float(np.mean([d["auc_deploy"] for d in r["directions"]])) for r in edim["records"]]
    sfts_d = [float(np.mean([np.mean(d["held_sft_tpr"]) for d in r["directions"]])) for r in edim["records"]]

    xd = np.arange(len(dims))
    wd = 0.27
    ax_d.bar(xd - wd, aucs_d, width=wd, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++",
             label="Deploy ROC AUC", zorder=3)
    ax_d.bar(xd, sfts_d, width=wd, facecolor="#FFFFFF", edgecolor="#2CA02C", lw=1.1, hatch="---",
             label="Held-out SFT Recall", zorder=3)
    ax_d_t = ax_d.twinx()
    ax_d_t.bar(xd + wd, margins_d, yerr=sems_d, width=wd, facecolor="#FFFFFF", edgecolor="#FF7F0E", lw=1.1, hatch="\\\\\\",
               capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#1F2937", "zorder": 5}, label="Relative Margin Δ", zorder=3)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([f"d = {d}" for d in dims], fontsize=7.9, fontweight="bold")
    ax_d.set_ylim(0.85, 1.05)
    ax_d_t.set_ylim(0.0, 0.165)
    ax_d.set_ylabel("ROC AUC / SFT Recall", fontsize=8.8, fontweight="bold", color=PALETTE["ours"])
    ax_d_t.set_ylabel("Relative Margin Δ", fontsize=8.8, fontweight="bold", color=PALETTE["huref"])
    ax_d_t.spines["top"].set_visible(False)
    ax_d.set_title("PCA Subspace Dimension d", fontsize=10.0, fontweight="bold", pad=8)
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d_t.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, frameon=True)

    # =========================================================================
    # PANEL (e): Layer Selection Strategy (Verified Held-out Seeds 1 & 2)
    # =========================================================================
    style_open_axes(ax_e, grid_axis="y")
    rec_by = {r["subset"]: r for r in elay["records"]}
    d128_m2 = [d for d in emid2["directions"] if d["N"] == 128]
    mid2_sft = float(np.mean([d["operating_points"]["fpr0"]["by_seed"][s]["sft"]["tpr"] for d in d128_m2 for s in ("1", "2")]))
    mid2_margin = float(meas["mid2_margin"])

    lay_keys = ["control", "uniform8", "mid2", "all", "last4"]
    lay_lbls = ["Even-4", "Uniform-8", "Mid-2", "All-32", "Last-4"]
    lay_recalls, lay_margins = [], []
    for k in lay_keys:
        if k == "mid2":
            lay_recalls.append(mid2_sft)
            lay_margins.append(mid2_margin)
        else:
            rec = rec_by[k]
            lay_recalls.append(float(np.mean([0.5 * (d["held"]["1"]["sft_tpr"] + d["held"]["2"]["sft_tpr"]) for d in rec["directions"]])))
            lay_margins.append(float(rec["margin"]))

    xe = np.arange(len(lay_keys))
    we = 0.34
    ax_e.bar(xe - we / 2, lay_recalls, width=we, facecolor="#FFFFFF", edgecolor="#1F77B4", lw=1.1, hatch="+++",
             label="Held-out SFT Recall", zorder=3)
    ax_e.axhline(0.90, color=PALETTE["neg"], ls="--", lw=1.2, label="Pass Gate ≥ 0.90", zorder=4)
    ax_e_t = ax_e.twinx()
    ax_e_t.bar(xe + we / 2, lay_margins, width=we, facecolor="#FFFFFF", edgecolor="#FF7F0E", lw=1.1, hatch="\\\\\\",
               label="Relative Margin Δ", zorder=3)
    ax_e_t.spines["top"].set_visible(False)

    for xi, rv in zip(xe, lay_recalls):
        if 0.84 <= rv < 0.90:
            ax_e.text(xi - we / 2, rv - 0.014, f"{rv:.3f}", ha="center", va="top", fontsize=7.6,
                      fontweight="bold", color=PALETTE["neg"],
                      bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.92), zorder=6)
        else:
            ax_e.text(xi - we / 2, rv + 0.015, f"{rv:.3f}", ha="center", va="bottom", fontsize=7.6,
                      fontweight="bold", color=PALETTE["pass"] if rv >= 0.90 else PALETTE["neg"])

    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(lay_lbls, fontsize=7.9, fontweight="bold")
    ax_e.set_ylim(0.50, 1.11)
    ax_e_t.set_ylim(0.0, 0.13)
    ax_e.set_ylabel("Held-out SFT Recall", fontsize=8.8, fontweight="bold", color=PALETTE["ours"])
    ax_e_t.set_ylabel("Relative Margin Δ", fontsize=8.8, fontweight="bold", color=PALETTE["huref"])
    ax_e.set_title("Layer Selection Strategy", fontsize=10.0, fontweight="bold", pad=8)
    lh1, ll1 = ax_e.get_legend_handles_labels()
    lh2, ll2 = ax_e_t.get_legend_handles_labels()
    ax_e.legend(lh1 + lh2, ll1 + ll2, loc="upper right", fontsize=6.9, frameon=True)

    # =========================================================================
    # PANEL (f): Structural Pruning Decay & Scope Boundaries
    # =========================================================================
    style_open_axes(ax_f, grid_axis="y")
    drop7 = meas["drop7b"]["rows"]
    depths_7b = [0, 2, 4, 8, 12]
    # 7B baseline Chat = 0.3634, drop2, drop4, drop8, drop12
    vals_7b = [0.3634, drop7["drop2"]["mean"], drop7["drop4"]["mean"], drop7["drop8"]["mean"], drop7["drop12"]["mean"]]
    # 0.5B Instruct = 0.7602, drop2, drop4(instruct_prune), drop6, drop8, drop12
    depths_05b = [0, 2, 4, 6, 8, 12]
    vals_05b = [
        sa["ours"]["instruct"]["mean"],
        sa["ours"]["drop2"]["mean"],
        sa["ours"]["instruct_prune"]["mean"],
        sa["ours"]["drop6"]["mean"],
        sa["ours"]["drop8"]["mean"],
        sa["ours"]["drop12"]["mean"],
    ]

    ax_f.plot(depths_7b, vals_7b, "o-", color=PALETTE["ours"], lw=2.0, ms=5.5, label="7B Llama-2 Chat")
    ax_f.plot(depths_05b, vals_05b, "s--", color=PALETTE["reef"], lw=1.8, ms=5.0, label="0.5B Instruct")
    ax_f.axhline(0.253, color=PALETTE["neg"], ls=":", lw=1.3, label="Unrelated Floor")

    for dx, dv in zip(depths_7b, vals_7b):
        ax_f.text(dx, dv + 0.025, f"{dv:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["ours"])
    ax_f.text(12.0, vals_05b[-1] - 0.035, "0.305", ha="center", va="top", fontsize=7.4, fontweight="bold", color=PALETTE["reef"])

    ax_f.set_xticks([0, 2, 4, 6, 8, 12])
    ax_f.set_xticklabels(["0", "2", "4", "6", "8", "12"], fontsize=8.4, fontweight="bold")
    ax_f.set_xlim(-0.8, 13.0)
    ax_f.set_ylim(0.18, 0.90)
    ax_f.set_xlabel("Dropped Interior Layers", fontsize=9.2, fontweight="bold")
    ax_f.set_ylabel("Trajectory Similarity S", fontsize=9.2, fontweight="bold")
    ax_f.set_title("Layer-Drop Stress Test", fontsize=10.5, fontweight="bold", pad=8)
    ax_f.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.subplots_adjust(bottom=0.10, top=0.92, left=0.05, right=0.95)
    save_figure(fig, "fig6_efficiency_and_ablations")


if __name__ == "__main__":
    build_fig6()

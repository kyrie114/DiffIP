"""Figure 6: Efficiency Trade-offs, Sample Convergence (N), PCA Dimension (d), Layer Ablations & Scope Boundaries."""
from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt

from style_config import (
    V4_RES, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)
from audit_figures import audit_figure


def build_fig6():
    setup_publication_style(base_fontsize=10.5)

    meas = load_json(SOTA_DIR / "measured_fill.json")
    edim = load_json(V4_RES / "exp_dim_result.json")
    elay = load_json(V4_RES / "exp_layers_result.json")
    emid2 = load_json(V4_RES / "exp_d_calib_mid2.json")
    sa = load_json(V4_RES / "small_adv_results.json")

    fig, axes = plt.subplots(2, 3, figsize=(8.95, 5.45), dpi=300,
                             gridspec_kw={"wspace": 0.56, "hspace": 0.45})
    ax_a, ax_b, ax_c = axes[0, 0], axes[0, 1], axes[0, 2]
    ax_d, ax_e, ax_f = axes[1, 0], axes[1, 1], axes[1, 2]

    # =========================================================================
    # PANEL (a): Fingerprint Storage Footprint (Log Scale, measured_fill.json)
    # =========================================================================
    style_open_axes(ax_a, grid_axis="y")
    eff = meas["efficiency"]
    m_names = ["Ours", "HuRef", "REEF", "AWM"]
    order_s = [0, 2, 1, 3]
    storage_mb = [float(eff["storage_mb"][i]) for i in order_s]
    s_cols = ["#2B5B84", "#E68A2E", "#2A9D8F", "#7A68A6"]
    s_lbls = ["32KB", "12MB", "100MB", "2.3GB"]

    ax_a.bar(np.arange(4), storage_mb, width=0.56, color=s_cols, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
    ax_a.set_yscale("log")
    for xi, val, sl in zip(range(4), storage_mb, s_lbls):
        ax_a.text(xi, val * 1.48, sl, ha="center", va="bottom", fontsize=10.0,
                  fontweight="bold", color=PALETTE["ours"] if xi == 0 else PALETTE["ink"], zorder=6)
    ax_a.set_xticks(range(4))
    ax_a.set_xticklabels(m_names, fontsize=10.0, fontweight="bold")
    ax_a.tick_params(axis="y", labelsize=10.0)
    ax_a.set_ylim(0.012, 26000)
    ax_a.set_yticks([1e-1, 1e1, 1e3])
    ax_a.set_ylabel("Footprint (MB)", fontsize=10.2, fontweight="bold")
    ax_a.set_title("Storage Overhead", fontsize=10.8, fontweight="bold", pad=7)

    # =========================================================================
    # PANEL (b): Online CPU Pair Scoring Time (measured_fill.json)
    # =========================================================================
    style_open_axes(ax_b, grid_axis="y")
    order_t = [1, 0, 2, 3]
    t_names = ["REEF", "Ours", "HuRef", "AWM"]
    t_vals = [float(eff["online_sec"][i]) for i in order_t]
    t_cols = ["#2A9D8F", "#2B5B84", "#E68A2E", "#7A68A6"]
    t_tags = ["0.28s", "16.4s", "91.7s", "269s"]

    ax_b.bar(np.arange(4), t_vals, width=0.56, color=t_cols, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
    ax_b.set_yscale("log")
    for xi, val, tl in zip(range(4), t_vals, t_tags):
        ax_b.text(xi, val * 1.42, tl, ha="center", va="bottom", fontsize=10.0,
                  fontweight="bold", color=PALETTE["ours"] if xi == 1 else PALETTE["ink"], zorder=6)
    ax_b.set_xticks(range(4))
    ax_b.set_xticklabels(t_names, fontsize=10.0, fontweight="bold")
    ax_b.tick_params(axis="y", labelsize=10.0)
    ax_b.set_ylim(0.08, 1900)
    ax_b.set_yticks([1e0, 1e1, 1e2, 1e3])
    ax_b.set_ylabel("Pair Time (s)", fontsize=10.2, fontweight="bold")
    ax_b.set_title("CPU Pair Latency", fontsize=10.8, fontweight="bold", pad=7)

    # =========================================================================
    # PANEL (c): Sample Budget Convergence N ∈ {8, 16, 20, 32, 64, 128}
    # =========================================================================
    style_open_axes(ax_c, grid_axis="both")
    ns = np.array([8, 16, 20, 32, 64, 128])
    conv_curves = [
        ("SparseGPT", [0.720, 0.630, 0.613, 0.584, 0.569, 0.559], [0.008, 0.011, 0.008, 0.006, 0.005, 0.007], "#7A68A6", "s-"),
        ("Chat SFT",  [0.552, 0.437, 0.423, 0.399, 0.375, 0.363], [0.024, 0.017, 0.006, 0.012, 0.013, 0.006], "#2B5B84", "o-"),
        ("Drop-4",    [0.530, 0.421, 0.413, 0.392, 0.368, 0.357], [0.014, 0.020, 0.007, 0.011, 0.014, 0.008], "#2E86AB", "^--"),
        ("Chi-LLaMA", [0.459, 0.359, 0.348, 0.326, 0.314, 0.311], [0.005, 0.007, 0.003, 0.002, 0.004, 0.002], "#E68A2E", "d-."),
        ("Qwen2.5",   [0.379, 0.302, 0.296, 0.276, 0.261, 0.254], [0.013, 0.015, 0.009, 0.009, 0.011, 0.008], "#C94A4A", "x--"),
    ]
    x_pos = np.arange(len(ns))
    for lbl, mu, sd, col, fmt in conv_curves:
        mu_a, sd_a = np.array(mu), np.array(sd)
        ax_c.plot(x_pos, mu_a, fmt, color=col, lw=1.8, ms=4.8, label=lbl, zorder=4)
        ax_c.fill_between(x_pos, mu_a - sd_a, mu_a + sd_a, color=col, alpha=0.14, zorder=2)

    ax_c.annotate(
        "", xy=(5.12, 0.363), xytext=(5.12, 0.254),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["pass"], lw=1.6)
    )
    ax_c.text(5.18, 0.308, "+0.11", ha="left", va="center", fontsize=10.0,
              fontweight="bold", color=PALETTE["pass"])

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([str(n) for n in ns], fontsize=10.0, fontweight="bold")
    ax_c.tick_params(axis="y", labelsize=10.0)
    ax_c.set_xlim(-0.30, 6.28)
    ax_c.set_ylim(0.22, 1.02)
    ax_c.set_yticks([0.25, 0.45, 0.65, 0.85])
    ax_c.set_xlabel("Perturbation Budget N", fontsize=10.2, fontweight="bold")
    ax_c.set_ylabel("Similarity S", fontsize=10.2, fontweight="bold")
    ax_c.set_title("Sample Convergence", fontsize=10.8, fontweight="bold", pad=7)
    ax_c.legend(loc="upper right", ncol=2, fontsize=10.0, frameon=True,
                columnspacing=0.6, handlelength=1.4, handletextpad=0.35, borderpad=0.25)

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
    ax_d.bar(xd - wd, aucs_d, width=wd, color="#2B5B84", edgecolor="#FFFFFF", lw=0.6,
             label="AUC", zorder=3)
    ax_d.bar(xd, sfts_d, width=wd, color="#2A9D8F", edgecolor="#FFFFFF", lw=0.6,
             label="SFT Rec.", zorder=3)
    ax_d_t = ax_d.twinx()
    ax_d_t.bar(xd + wd, margins_d, yerr=sems_d, width=wd, color="#E68A2E", edgecolor="#FFFFFF", lw=0.6,
               capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#1F2937", "zorder": 5},
               label=r"Margin $\Delta$", zorder=3)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([str(d) for d in dims], fontsize=10.0, fontweight="bold")
    ax_d.tick_params(axis="y", labelsize=10.0)
    ax_d_t.tick_params(axis="y", labelsize=10.0)
    ax_d_t.tick_params(axis="x", bottom=False, labelbottom=False, labelsize=10.0)
    ax_d.set_ylim(0.85, 1.11)
    ax_d.set_yticks([0.85, 0.90, 0.95, 1.00])
    ax_d_t.set_ylim(0.0, 0.195)
    ax_d_t.set_yticks([0.00, 0.05, 0.10, 0.15])
    ax_d_t.xaxis.set_visible(False)
    ax_d.set_xlabel("PCA Subspace Dim. d", fontsize=10.2, fontweight="bold")
    ax_d.set_ylabel("AUC / Recall", fontsize=10.2, fontweight="bold", color="#2B5B84")
    ax_d_t.set_ylabel(r"Margin $\Delta$", fontsize=10.2, fontweight="bold", color="#E68A2E", labelpad=2)
    ax_d_t.spines["top"].set_visible(False)
    ax_d.set_title("Subspace Dimension d", fontsize=10.8, fontweight="bold", pad=7)
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d_t.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.50, 1.00), ncol=3,
                fontsize=10.0, frameon=True, columnspacing=0.5, handlelength=1.0, handletextpad=0.28, borderpad=0.20)

    # =========================================================================
    # PANEL (e): Layer Selection Strategy (Verified Held-out Seeds 1 & 2)
    # =========================================================================
    style_open_axes(ax_e, grid_axis="y")
    rec_by = {r["subset"]: r for r in elay["records"]}
    d128_m2 = [d for d in emid2["directions"] if d["N"] == 128]
    mid2_sft = float(np.mean([d["operating_points"]["fpr0"]["by_seed"][s]["sft"]["tpr"] for d in d128_m2 for s in ("1", "2")]))
    mid2_margin = float(meas["mid2_margin"])

    lay_keys = ["control", "uniform8", "mid2", "all", "last4"]
    lay_lbls = ["Even4", "Unif8", "Mid2", "All32", "Last4"]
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
    ax_e.bar(xe - 0.19, lay_recalls, width=we, color="#2B5B84", edgecolor="#FFFFFF", lw=0.6,
             label="SFT Rec.", zorder=3)
    ax_e.axhline(0.90, color=PALETTE["neg"], ls="--", lw=1.3, label=r"Gate $\geq$0.90", zorder=4)
    ax_e_t = ax_e.twinx()
    ax_e_t.bar(xe + 0.19, lay_margins, width=we, color="#E68A2E", edgecolor="#FFFFFF", lw=0.6,
               label=r"Margin $\Delta$", zorder=3)
    ax_e_t.spines["top"].set_visible(False)
    ax_e_t.xaxis.set_visible(False)

    for xi, rv in zip(xe, lay_recalls):
        if 0.84 <= rv < 0.90:
            ax_e.text(xi - 0.19, 0.74, f"{rv:.2f}", ha="center", va="center", fontsize=10.0,
                      fontweight="bold", color="#FFFFFF", rotation=90, zorder=6)
        else:
            ax_e.text(xi - 0.19, rv + 0.016, f"{rv:.2f}", ha="center", va="bottom", fontsize=10.0,
                      fontweight="bold", color=PALETTE["pass"] if rv >= 0.90 else PALETTE["neg"])

    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(lay_lbls, fontsize=10.0, fontweight="bold")
    ax_e.tick_params(axis="y", labelsize=10.0)
    ax_e_t.tick_params(axis="y", labelsize=10.0)
    ax_e_t.tick_params(axis="x", bottom=False, labelbottom=False, labelsize=10.0)
    ax_e.set_ylim(0.50, 1.27)
    ax_e.set_yticks([0.5, 0.7, 0.9, 1.0])
    ax_e_t.set_ylim(0.0, 0.165)
    ax_e_t.set_yticks([0.00, 0.05, 0.10, 0.15])
    ax_e.set_ylabel("SFT Recall", fontsize=10.2, fontweight="bold", color="#2B5B84", labelpad=2)
    ax_e_t.set_ylabel(r"Margin $\Delta$", fontsize=10.2, fontweight="bold", color="#E68A2E", labelpad=2)
    ax_e.set_title("Layer Selection", fontsize=10.8, fontweight="bold", pad=7)
    lh1, ll1 = ax_e.get_legend_handles_labels()
    lh2, ll2 = ax_e_t.get_legend_handles_labels()
    ax_e.legend(lh1 + lh2, ll1 + ll2, loc="upper center", bbox_to_anchor=(0.50, 1.00), ncol=2,
                fontsize=10.0, frameon=True, columnspacing=0.6, handlelength=1.2, handletextpad=0.3, borderpad=0.20)

    # =========================================================================
    # PANEL (f): Structural Pruning Decay & Scope Boundaries
    # =========================================================================
    style_open_axes(ax_f, grid_axis="y")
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

    ax_f.plot(depths_7b, vals_7b, "o-", color=PALETTE["ours"], lw=2.0, ms=5.2, label="7B Chat")
    ax_f.plot(depths_05b, vals_05b, "s--", color=PALETTE["reef"], lw=1.9, ms=4.8, label="0.5B Inst.")
    ax_f.axhline(0.253, color=PALETTE["neg"], ls=":", lw=1.4, label="Unrel. Floor")

    # Label non-overlapping key points on 7B and endpoint of 0.5B
    for dx, dv in zip(depths_7b, vals_7b):
        if dx in (0, 4, 12):
            ax_f.text(dx, dv + 0.032, f"{dv:.3f}", ha="center", va="bottom",
                      fontsize=10.0, fontweight="bold", color=PALETTE["ours"])
    ax_f.text(11.3, vals_05b[-1] - 0.004, f"{vals_05b[-1]:.3f}", ha="right", va="center",
              fontsize=10.0, fontweight="bold", color=PALETTE["reef"])

    ax_f.set_xticks([0, 2, 4, 6, 8, 12])
    ax_f.set_xticklabels(["0", "2", "4", "6", "8", "12"], fontsize=10.0, fontweight="bold")
    ax_f.tick_params(axis="y", labelsize=10.0)
    ax_f.set_xlim(-1.0, 13.4)
    ax_f.set_ylim(0.18, 0.94)
    ax_f.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax_f.set_xlabel("Dropped Interior Layers", fontsize=10.2, fontweight="bold")
    ax_f.set_ylabel("Similarity S", fontsize=10.2, fontweight="bold", labelpad=2)
    ax_f.set_title("Layer-Drop Stress Test", fontsize=10.8, fontweight="bold", pad=7)
    ax_f.legend(loc="upper right", fontsize=10.0, frameon=True, borderpad=0.25, handlelength=1.4)

    fig.subplots_adjust(bottom=0.09, top=0.93, left=0.065, right=0.985)
    audit_figure(fig, "fig6_efficiency_and_ablations", print_width_in=6.44, min_eff_pt=6.8)
    save_figure(fig, "fig6_efficiency_and_ablations", tight_pad=0.06)


if __name__ == "__main__":
    build_fig6()

"""Figure 2: Mathematical Principle & Empirical Mechanism (WitnessOverlap + GMFIP Fig. 3 + Verified Data)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

from style_config import (
    V4_DIR, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    add_panel_label, save_figure, load_json
)


def _draw_geometric_subbox(ax, x_rng, y_rng, mode: str):
    """Draw 2.5D tilted tangent-subspace correspondence matching fig2_principle_subspace."""
    x0, x1 = x_rng
    y0, y1 = y_rng
    w, h = x1 - x0, y1 - y0
    card = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0,rounding_size=0.04",
        facecolor="#F6F8FA", edgecolor="#CBD5E1", linewidth=0.9, zorder=1
    )
    ax.add_patch(card)

    cx = 0.50 * (x0 + x1)
    cy = 0.49 * (y0 + y1)

    # 2.5D orthographic mapping inside miniature card bounds
    def p25(u, v, z=0.0):
        return cx + (0.31 * u + 0.12 * v) * w, cy + (-0.06 * u + 0.14 * v + 0.34 * z) * h

    # Tilted Victim reference parallelogram & ochre key subspace oval
    v_poly = np.array([p25(-1.05, -0.95), p25(1.05, -0.95), p25(1.05, 0.95), p25(-1.05, 0.95)])
    ax.add_patch(Polygon(v_poly, closed=True, facecolor="#DCE7F5", edgecolor="#1F4E79", lw=0.95, alpha=0.65, zorder=2))

    th = np.linspace(0, 2 * np.pi, 72)
    ox, oy = p25(0.76 * np.cos(th), 0.66 * np.sin(th))
    ax.add_patch(Polygon(np.column_stack([ox, oy]), closed=True, facecolor="#FCE9C8", edgecolor="#C47412", lw=1.05, alpha=0.85, zorder=3))

    pu = np.array([-0.46, -0.18,  0.14,  0.48,  0.10, -0.32])
    pv = np.array([ 0.20, -0.34,  0.34,  0.04, -0.26, -0.04])
    vx, vy = p25(pu, pv)

    if mode == "derived":
        dx, dy = p25(pu + np.array([0.04, -0.03, 0.03, -0.04, 0.03, -0.03]),
                     pv + np.array([0.03,  0.04, -0.03, 0.03, -0.03, 0.04]), 0.04)
        for i in range(len(vx)):
            ax.plot([vx[i], dx[i]], [vy[i], dy[i]], color="#0E7C61", lw=1.35, zorder=5)
        ax.scatter(vx, vy, s=26, color="#1F4E79", edgecolor="#FFFFFF", lw=0.5, zorder=7)
        ax.scatter(dx, dy, s=26, marker="^", color="#0E7C61", edgecolor="#FFFFFF", lw=0.45, zorder=8)
        title_txt = "Derived: Paired Alignment\n" r"($\mathbf{Q}_\ell \mathbf{S}_\ell \mathbf{X}_\ell \approx \mathbf{Y}_\ell$)"
    else:
        # Steep cross-tilted crimson incompatible plane + broken correspondence / vertical residual
        w_ind = lambda u, v: -0.38 * u + 0.44 * v + 0.04
        ip_corners = [(-0.74, -0.68), (0.74, -0.68), (0.74, 0.68), (-0.74, 0.68)]
        ip_poly = np.array([p25(u, v, w_ind(u, v)) for u, v in ip_corners])
        ax.add_patch(Polygon(ip_poly, closed=True, facecolor="#F7D4D4", edgecolor="#B83A3A", lw=0.95, alpha=0.44, zorder=4))
        perm = [3, 5, 4, 0, 2, 1]
        su, sv = pu[perm] * 0.85, pv[perm] * 0.85
        sx, sy = p25(su, sv, w_ind(su, sv))
        for i in range(len(vx)):
            ax.plot([vx[i], sx[i]], [vy[i], sy[i]], color="#B83A3A", lw=1.0, ls=":", alpha=0.88, zorder=6)
        ax.scatter(vx, vy, s=26, color="#1F4E79", edgecolor="#FFFFFF", lw=0.5, zorder=7)
        ax.scatter(sx, sy, s=24, marker="X", color="#B83A3A", edgecolor="#FFFFFF", lw=0.45, zorder=8)
        title_txt = "Indep. / Shuffle: Mismatched\n" r"(Residual floor $1 - R_\ell^2 \to 1$)"

    ax.text(cx, y1 + 0.035, title_txt, ha="center", va="bottom",
            fontsize=7.9, fontweight="bold", color=PALETTE["ink"], linespacing=1.12, zorder=9)


def build_fig2():
    setup_publication_style(base_fontsize=9.3)

    # Load VERIFIED empirical datasets from the repository
    cache_dir = V4_DIR / "mechanism_small_20261113" / "cache"
    c_inst = load_json(cache_dir / "instruct.json")
    c_qwen = load_json(cache_dir / "neg_qwen2_0.5b.json")
    c_gpt2 = load_json(cache_dir / "neg_gpt2.json")

    mech2x2 = load_json(SOTA_DIR / "mechanism_2x2.json")
    meas = load_json(SOTA_DIR / "measured_fill.json")

    # Sanity assertion against verified JSON
    assert abs(mech2x2["truthfulqa_heterogeneous"]["cka_negatives"]["unrel_llama1_7b"] - 0.9701) < 1e-3

    fig = plt.figure(figsize=(11.8, 5.5), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.04], wspace=0.34)

    # =========================================================================
    # PANEL (a): WitnessOverlap-style Dual Geometry + Empirical Per-Prompt Strips
    # =========================================================================
    gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[0.98, 1.05], hspace=0.14)
    ax_geo = fig.add_subplot(gs_a[0])
    ax_geo.set_xlim(0.0, 2.12)
    ax_geo.set_ylim(-0.18, 1.18)
    ax_geo.axis("off")
    _draw_geometric_subbox(ax_geo, (0.02, 1.01), (0.08, 0.88), mode="derived")
    _draw_geometric_subbox(ax_geo, (1.10, 2.09), (0.08, 0.88), mode="broken")
    # Clean compact inline legend strip matching unified 2.5D subspace colors
    ax_geo.scatter([0.06], [-0.06], s=26, color="#1F4E79", zorder=4)
    ax_geo.text(0.12, -0.06, r"Victim $\mathbf{Y}_\ell$", ha="left", va="center", fontsize=6.8, color=PALETTE["ink"])
    ax_geo.scatter([0.62], [-0.06], s=24, marker="^", color="#0E7C61", zorder=4)
    ax_geo.text(0.68, -0.06, "Aligned", ha="left", va="center", fontsize=6.8, color=PALETTE["ink"])
    ax_geo.scatter([1.10], [-0.06], s=24, marker="X", color="#B83A3A", zorder=4)
    ax_geo.text(1.16, -0.06, "Mismatched", ha="left", va="center", fontsize=6.8, color=PALETTE["ink"])
    ax_geo.plot([1.63, 1.71], [-0.06, -0.06], color="#B83A3A", ls=":", lw=1.35, zorder=4)
    ax_geo.text(1.74, -0.06, r"$1-R_\ell^2$ floor", ha="left", va="center", fontsize=6.8, color=PALETTE["ink"])
    ax_geo.set_title("(a) Mechanism 1: Paired Local Correspondence vs. Shuffle",
                     fontsize=10.5, fontweight="bold", pad=6, color=PALETTE["ink"])

    ax_emp = fig.add_subplot(gs_a[1])
    style_open_axes(ax_emp, grid_axis="y")
    rng = np.random.RandomState(42)
    groups = [
        ("Instruct\n(Clean)", np.array(c_inst["als"]).ravel(), PALETTE["ours"]),
        ("Instruct\n(Scale)", np.array(c_inst["als_scale"]).ravel(), PALETTE["ours_mid"]),
        ("Instruct\n(Shuffle)", np.array(c_inst["als_shuffle"]).ravel(), PALETTE["neg"]),
        ("Qwen2-0.5B\n(Indep.)", np.array(c_qwen["als"]).ravel(), "#7F8C8D"),
        ("GPT-2\n(Indep.)", np.array(c_gpt2["als"]).ravel(), "#95A5A6"),
    ]
    for xi, (lbl, vals, col) in enumerate(groups):
        jit = rng.uniform(-0.10, 0.10, size=len(vals))
        ax_emp.scatter(np.full_like(vals, xi) + jit, vals, s=10, alpha=0.35, color=col, edgecolors="none", zorder=3)
        mu, sd = float(vals.mean()), float(vals.std())
        ax_emp.errorbar(xi, mu, yerr=sd, fmt="D", color="#111827", ecolor="#111827",
                        markersize=4.8, elinewidth=1.4, capsize=3.5, zorder=6)
        # Put mean summary in clean header band above scatter clouds so zero text touches dots
        ax_emp.text(xi, 1.045, rf"$\mu={mu:.3f}$", ha="center", va="bottom", fontsize=7.4,
                    fontweight="bold", color=PALETTE["ink"] if xi != 2 else PALETTE["neg"], zorder=7)
    ax_emp.axhline(0.2375, color=PALETTE["neg"], ls="--", lw=1.1, alpha=0.85, zorder=2)
    ax_emp.text(4.42, 0.12, "Indep. floor (0.237)", ha="right", va="center",
                fontsize=6.9, color=PALETTE["neg"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec=PALETTE["neg_mid"], lw=0.6))
    ax_emp.annotate(
        "Breaking seed pairing collapses ALS\n(0.760 → 0.236, identical marginal cloud)",
        xy=(2.0, 0.43), xytext=(3.28, 0.80),
        ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["neg"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec=PALETTE["neg_mid"], lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["neg"], lw=1.2, connectionstyle="arc3,rad=0.15"),
        zorder=8
    )
    ax_emp.set_xticks(range(len(groups)))
    ax_emp.set_xticklabels([g[0] for g in groups], fontsize=7.5, fontweight="bold")
    ax_emp.set_xlim(-0.48, 4.62)
    ax_emp.set_ylim(0.0, 1.15)
    ax_emp.set_ylabel("Per-Prompt Sim (96 pts)", fontsize=8.8, fontweight="bold")
    add_panel_label(ax_emp, "Empirical Per-Prompt Similarity (Small Cache, N=96/model)", y_offset=-0.27, fontsize=8.2)

    # =========================================================================
    # PANEL (b): Why Perturbation Eliminates False Positives (7B Real Profile)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_open_axes(ax_b, grid_axis="x")

    ours_m = meas["table3_features"]["ours"]["per_model_mean"]
    reef_m = meas["table3_features"]["reef"]["per_model_mean"]
    models_b = [
        ("SparseGPT (Prune)", "baseA_prune_sparsegpt", True),
        ("Chat SFT (Derived)", "baseA_sft_chat", True),
        ("CodeLlama (CPT)", "baseA_dom_codellama", True),
        ("Llama-1-7B (Indep.)", "unrel_llama1_7b", False),
        ("OpenLLaMA-7B (Indep.)", "unrel_openllama_7b", False),
        ("Llama-3-8B (Indep.)", "baseB_victim", False),
        ("MPT-7B (Indep.)", "baseD_victim", False),
        ("Qwen2.5-7B (Indep.)", "unrel_qwen2_5_7b", False),
        ("Baichuan-7B (Indep.)", "unrel_baichuan_7b", False),
    ]
    y_pos = np.arange(len(models_b))[::-1]
    h = 0.34
    o_vals = [ours_m[k] for _, k, _ in models_b]
    r_vals = [reef_m[k] for _, k, _ in models_b]

    ax_b.axvspan(0.252, 0.2545, color=PALETTE["ours_light"], alpha=0.9, zorder=1)
    ax_b.axhspan(-0.5, 5.5, color="#FDF2F2", alpha=0.45, zorder=0)

    bars_r = ax_b.barh(y_pos + h / 2, r_vals, height=h, facecolor="#FFFFFF", edgecolor="#2CA02C",
                       lw=1.1, hatch="///", label="REEF (TruthfulQA CKA)", zorder=3)
    bars_o = ax_b.barh(y_pos - h / 2, o_vals, height=h, facecolor="#FFFFFF", edgecolor="#1F77B4",
                       lw=1.1, hatch="+++", label="Ours (Paired Perturb ALS)", zorder=3)

    # Highlight Llama-1 FP inversion in REEF vs tight floor in Ours
    ax_b.annotate(
        "REEF FP Inversion:\nLlama-1 (0.970) > Chat (0.968)!",
        xy=(0.970, 5 + h / 2), xytext=(0.48, 3.35),
        fontsize=7.3, fontweight="bold", color=PALETTE["neg"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=PALETTE["neg_mid"], lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["neg"], lw=1.15, connectionstyle="arc3,rad=0.15"),
        zorder=8
    )
    ax_b.annotate(
        "Ours locks ALL 6 hard\nnegatives in [0.2525, 0.2537]",
        xy=(0.254, -h / 2), xytext=(0.67, 0.05),
        ha="center", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["ours"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=PALETTE["ours_mid"], lw=0.85),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["ours"], lw=1.15, connectionstyle="arc3,rad=-0.10"),
        zorder=8
    )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for lbl, _, _ in models_b], fontsize=8.0, fontweight="bold")
    for tick, (_, _, is_pos) in zip(ax_b.get_yticklabels(), models_b):
        tick.set_color(PALETTE["ours"] if is_pos else PALETTE["neg"])
    ax_b.set_xlim(0.0, 1.08)
    ax_b.set_xlabel("Raw Similarity Score (Llama-2-7B Victim)", fontsize=9.0, fontweight="bold")
    ax_b.set_title("(b) Mechanism 2: Macro-Semantic FP vs. Perturb Floor",
                   fontsize=10.5, fontweight="bold", pad=8, color=PALETTE["ink"])
    ax_b.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=7.6, frameon=True)
    # Put legend cleanly at top below title if needed -> actually adjust ylim or use top margin
    ax_b.get_legend().remove()
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.7, frameon=True)

    fig.subplots_adjust(bottom=0.19, top=0.89, left=0.06, right=0.98)
    save_figure(fig, "fig2_principle_mechanism")


if __name__ == "__main__":
    build_fig2()

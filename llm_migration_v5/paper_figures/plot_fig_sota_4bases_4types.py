"""Figure SOTA: Lineage Identification Across 4 Foundation Bases x 4 Derivation Types."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from style_config import (
    SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)
from audit_figures import audit_figure


def build_fig_sota():
    setup_publication_style(base_fontsize=10.5)
    sm = load_json(SOTA_DIR / "summary_metrics.json")["per_base_role"]

    bases = [
        ("baseA", "Base A: Llama-2-7B"),
        ("baseB", "Base B: Llama-3-8B"),
        ("baseC", "Base C: Qwen3-8B"),
        ("baseD", "Base D: MPT-7B"),
    ]
    roles = [
        ("pruning", "Pruning"),
        ("quantization", "Quant."),
        ("finetune", "Fine-tune"),
        ("domain", "Domain\nCPT"),
    ]
    methods = [
        ("Ours",  dict(color="#1B4F72", ls="-",  marker="o", lw=2.3, ms=6.2, zorder=6)),
        ("REEF",  dict(color="#C0392B", ls="--", marker="^", lw=1.9, ms=5.8, zorder=5)),
        ("HuRef", dict(color="#E67E22", ls="-.", marker="s", lw=1.9, ms=6.6, fillstyle="none", mew=1.6, zorder=4)),
        ("AWM",   dict(color="#6C5B7B", ls=":",  marker="D", lw=1.9, ms=6.8, fillstyle="none", mew=1.6, zorder=3)),
    ]

    fig, axes = plt.subplots(
        2, 4, figsize=(9.0, 4.10), dpi=300,
        sharex=True, sharey="row",
        gridspec_kw={"wspace": 0.14, "hspace": 0.16},
    )
    x = np.arange(len(roles))
    halo = [pe.withStroke(linewidth=2.4, foreground="#FFFFFF", alpha=0.92)]

    for c_i, (b_key, b_title) in enumerate(bases):
        ax_top = axes[0, c_i]
        ax_bot = axes[1, c_i]
        for ax in (ax_top, ax_bot):
            style_open_axes(ax, grid_axis="y", boxed=False)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        for r_i, metric_key in enumerate(("auc", "tpr_at_5fpr")):
            ax = axes[r_i, c_i]
            for m_name, m_kw in methods:
                ys = [float(sm[b_key][rk][m_name][metric_key]) for rk, _ in roles]
                ax.plot(x, ys, label=m_name if (r_i == 0 and c_i == 0) else None, **m_kw)

            ours_ys = [float(sm[b_key][rk]["Ours"][metric_key]) for rk, _ in roles]
            reef_ys = [float(sm[b_key][rk]["REEF"][metric_key]) for rk, _ in roles]

            for xi, (ov, rv) in enumerate(zip(ours_ys, reef_ys)):
                if ov < 0.985:
                    y_pos = ov - 0.040 if r_i == 0 else ov - 0.065
                    t_o = ax.text(
                        xi - 0.12 if (r_i == 0 and c_i == 0 and xi == 3) else xi,
                        y_pos, f"{ov:.3f}", ha="center", va="top",
                        fontsize=10.0, fontweight="bold", color="#1B4F72", zorder=8,
                    )
                    t_o.set_path_effects(halo)

                if rv < 0.975:
                    if r_i == 0:
                        y_pos = rv - 0.055 if (c_i == 0 and xi == 3) else (rv - 0.042 if rv > 0.62 else rv + 0.048)
                        va_mode = "top" if (rv > 0.62 or (c_i == 0 and xi == 3)) else "bottom"
                    else:
                        y_pos = rv + 0.055 if rv < 0.12 else rv - 0.070
                        va_mode = "bottom" if rv < 0.12 else "top"
                    t_r = ax.text(
                        xi, y_pos, f"{rv:.2f}", ha="center", va=va_mode,
                        fontsize=10.0, fontweight="bold", color="#C0392B", zorder=8,
                    )
                    t_r.set_path_effects(halo)

        ax_top.set_title(b_title, fontsize=10.8, fontweight="bold", pad=8)
        ax_top.set_ylim(0.46, 1.07)
        ax_top.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax_top.tick_params(axis="y", labelsize=10.0)

        ax_bot.set_ylim(-0.08, 1.09)
        ax_bot.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_bot.tick_params(axis="y", labelsize=10.0)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([rl for _, rl in roles], fontsize=10.0, fontweight="bold")
        ax_bot.set_xlim(-0.34, 3.36)

    axes[0, 0].set_ylabel("ROC AUC", fontsize=10.8, fontweight="bold")
    axes[1, 0].set_ylabel("TPR@5%FPR", fontsize=10.8, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.975),
        ncol=4, fontsize=10.4, frameon=True, columnspacing=1.6, handlelength=2.2, borderpad=0.35,
    )
    fig.text(
        0.51, 1.025, "Lineage Identification across 4 Base Models × 4 Derivation Types",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color=PALETTE["ink"],
    )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.125)
    audit_figure(fig, "fig_sota_4bases_4types", print_width_in=6.44, min_eff_pt=6.8)
    save_figure(fig, "fig_sota_4bases_4types", tight_pad=0.06)


if __name__ == "__main__":
    build_fig_sota()

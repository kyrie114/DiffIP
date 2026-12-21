"""Figure (Geometric Subspace Principle): Clean, Instant-Clarity IEEE TIFS Style."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon, FancyArrowPatch, Patch, FancyBboxPatch
from matplotlib.lines import Line2D

from style_config import setup_publication_style, save_figure
from audit_figures import audit_figure

# Understated top-venue academic palette on pure white canvas
NAVY = "#1B4F72"
PLANE_FILL = "#EDF4FB"
GOLD = "#B4690E"
TEAL = "#137A63"
TEAL_BG = "#E8F6F1"
CRIMSON = "#B03030"
CRIMSON_FILL = "#FADDDD"
CRIMSON_BACK = "#FCEBEB"
CRIMSON_BG = "#FDF0F0"
SLATE = "#475569"

HALO_W = [pe.withStroke(linewidth=2.8, foreground="#FFFFFF")]


def proj(u, v, w):
    """Clean 2.5D orthographic projection where w = 0 is the Source subspace plane."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    w = np.asarray(w, dtype=float)
    px = 0.94 * u + 0.44 * v
    py = -0.18 * u + 0.42 * v + 0.96 * w
    return px, py


def plane_poly_uv(u0, u1, v0, v1, w_fn):
    corners_uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    pts = [proj(u, v, w_fn(u, v)) for u, v in corners_uv]
    return np.column_stack([[p[0] for p in pts], [p[1] for p in pts]])


def setup_clean_panel(ax, title: str):
    ax.set_xlim(-1.82, 1.82)
    ax.set_ylim(-1.42, 1.38)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F172A", pad=5)


def draw_verdict_badge(ax, text: str, bg: str, fg: str):
    """Crisp soft-tinted verdict pill at the bottom of each panel."""
    pill = FancyBboxPatch(
        (-1.46, -1.36), 2.92, 0.34,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=bg, edgecolor=fg, linewidth=0.95, zorder=12,
    )
    ax.add_patch(pill)
    ax.text(0.0, -1.19, text, fontsize=9.8, fontweight="bold", color=fg,
            ha="center", va="center", zorder=13)


def draw_source_plane_and_probes(ax, u_pts, v_pts, zorder_plane=2, zorder_pts=9):
    """Clean Source subspace plane (w = 0) with 4 well-spaced constellation probes."""
    u0, u1, v0, v1 = -1.26, 1.26, -0.96, 0.96
    vp = plane_poly_uv(u0, u1, v0, v1, lambda u, v: 0.0)
    ax.add_patch(Polygon(vp, closed=True, facecolor=PLANE_FILL, edgecolor=NAVY,
                         alpha=0.86, linewidth=1.15, zorder=zorder_plane))

    # Subtle constellation outline so visual alignment vs. distortion pops instantly
    vx, vy = proj(u_pts, v_pts, np.zeros_like(u_pts))
    loop_x = np.append(vx, vx[0])
    loop_y = np.append(vy, vy[0])
    ax.plot(loop_x, loop_y, color=NAVY, lw=0.85, ls="--", alpha=0.30, zorder=zorder_plane + 1)

    ax.scatter(vx, vy, color=NAVY, s=62, edgecolors="#FFFFFF", linewidths=0.90, zorder=zorder_pts)
    return vx, vy


def build_fig2_subspace():
    setup_publication_style(base_fontsize=10.2)

    # 4 clean, unmistakable constellation points (ordered cyclically around plane)
    uv_pts = np.array([
        [-0.66,  0.34],   # 1 (top-left)
        [ 0.48,  0.46],   # 2 (top-right)
        [ 0.68, -0.32],   # 3 (bottom-right)
        [-0.46, -0.46],   # 4 (bottom-left)
    ]).T

    fig = plt.figure(figsize=(9.00, 3.35), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 3, left=0.008, right=0.992, top=0.90, bottom=0.14, wspace=0.03)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Subtle hairline panel dividers
    for frac in (0.336, 0.664):
        fig.add_artist(Line2D([frac, frac], [0.15, 0.90], transform=fig.transFigure,
                              color="#E2E8F0", lw=0.85, zorder=1))

    # =========================================================================
    # PANEL (a): Derived Model -> Aligns cleanly onto Source Subspace
    # =========================================================================
    setup_clean_panel(ax_a, r"(a) Derived $\hat{M}_{\mathrm{der}}$")

    # Faint tilted ghost plane before subspace reversion
    w_pre = lambda u, v: -0.24 * u + 0.34 * v + 0.08
    gp = plane_poly_uv(-1.02, 1.02, -0.78, 0.78, w_pre)
    ax_a.add_patch(Polygon(gp, closed=True, facecolor="#F1F5F9", edgecolor="#94A3B8",
                           alpha=0.45, linewidth=1.05, linestyle="--", zorder=1))

    vx_a, vy_a = draw_source_plane_and_probes(ax_a, uv_pts[0], uv_pts[1])

    # Aligned suspect probes (teal triangles landing right onto source probes)
    drv_u = uv_pts[0] + np.array([0.04, -0.04, -0.04, 0.04])
    drv_v = uv_pts[1] + np.array([-0.03, 0.03, 0.03, -0.03])
    dx_a, dy_a = proj(drv_u, drv_v, np.full(4, 0.02))
    ax_a.scatter(dx_a, dy_a, color=TEAL, marker="^", s=44,
                 edgecolors="#FFFFFF", linewidths=0.70, zorder=10)

    # Clean point indices 1..4
    for k, (ox, oy) in enumerate([(-0.20, 0.14), (0.20, 0.10), (0.20, -0.14), (-0.18, -0.16)]):
        ax_a.text(vx_a[k] + ox, vy_a[k] + oy, str(k + 1), fontsize=10.2,
                  fontweight="bold", color="#1E293B", ha="center", va="center", zorder=11)

    # Clear curved amber arrow sweeping from tilted ghost plane onto Source plane
    p_from = proj(0.68, 0.80, w_pre(0.68, 0.80))
    p_to = proj(1.16, 0.44, 0.04)
    ax_a.add_patch(FancyArrowPatch(
        p_from, p_to, connectionstyle="arc3,rad=-0.42",
        arrowstyle="-|>,head_length=5.2,head_width=2.9",
        color=GOLD, lw=1.75, mutation_scale=1.0, zorder=12,
    ))
    t_rev = ax_a.text(0.86, 0.86, "Subspace\nReversion", fontsize=9.8,
                      fontweight="bold", color=GOLD, ha="center", va="bottom",
                      linespacing=1.08, zorder=14)
    t_rev.set_path_effects(HALO_W)

    # Minimal label for tilted ghost plane (cleanly above dashed corner)
    p_ghost = proj(-0.88, 0.74, w_pre(-0.88, 0.74))
    t_pre = ax_a.text(-1.05, 0.98, "Rotated / scaled", fontsize=9.6,
                      color=SLATE, ha="center", va="bottom", zorder=13)
    t_pre.set_path_effects(HALO_W)
    ax_a.add_patch(FancyArrowPatch(
        (-0.96, 0.94), (p_ghost[0] - 0.02, p_ghost[1] + 0.03),
        arrowstyle="-|>,head_length=3.6,head_width=2.0",
        color="#94A3B8", lw=0.90, ls=":", zorder=12,
    ))

    draw_verdict_badge(ax_a, "Aligned: Low Residual  (Verified)", TEAL_BG, TEAL)

    # =========================================================================
    # PANEL (b): Independent Model -> Incompatible Plane & Large Off-Plane Gap
    # =========================================================================
    setup_clean_panel(ax_b, r"(b) Independent $\hat{M}_{\mathrm{ind}}$")

    w_ind = lambda u, v: -0.40 * u + 0.46 * v + 0.02
    u_rng = 0.84
    v_lo, v_hi = -0.66, 0.66
    v_int_l = (0.40 * (-u_rng) - 0.02) / 0.46
    v_int_r = (0.40 * (+u_rng) - 0.02) / 0.46

    # Back half of intersecting red plane (below Source plane)
    back_uv = [(-u_rng, v_lo), (u_rng, v_lo), (u_rng, v_int_r), (-u_rng, v_int_l)]
    back_xy = np.column_stack(proj(
        np.array([p[0] for p in back_uv]),
        np.array([p[1] for p in back_uv]),
        np.array([w_ind(p[0], p[1]) for p in back_uv]),
    ))
    ax_b.add_patch(Polygon(back_xy, closed=True, facecolor=CRIMSON_BACK, edgecolor=CRIMSON,
                           alpha=0.58, linewidth=1.05, zorder=1))

    vx_b, vy_b = draw_source_plane_and_probes(ax_b, uv_pts[0], uv_pts[1], zorder_plane=2, zorder_pts=9)

    # Intersection seam
    sx_line, sy_line = proj(np.array([-u_rng, u_rng]), np.array([v_int_l, v_int_r]), np.zeros(2))
    ax_b.plot(sx_line, sy_line, color="#7F1D1D", ls="-.", lw=0.95, alpha=0.80, zorder=6)

    # Front half of intersecting red plane (above Source plane)
    front_uv = [(-u_rng, v_int_l), (u_rng, v_int_r), (u_rng, v_hi), (-u_rng, v_hi)]
    front_xy = np.column_stack(proj(
        np.array([p[0] for p in front_uv]),
        np.array([p[1] for p in front_uv]),
        np.array([w_ind(p[0], p[1]) for p in front_uv]),
    ))
    ax_b.add_patch(Polygon(front_xy, closed=True, facecolor=CRIMSON_FILL, edgecolor=CRIMSON,
                           alpha=0.52, linewidth=1.10, zorder=7))

    # 4 off-plane independent probes with unmistakable vertical dotted residual gaps
    iu = np.array([-0.58, -0.10, 0.56, 0.24])
    iv = np.array([ 0.46,  0.52, -0.44, -0.56])
    iw = w_ind(iu, iv)
    ix_b, iy_b = proj(iu, iv, iw)
    fx_b, fy_b = proj(iu, iv, np.zeros_like(iw))

    for k in range(len(iu)):
        ax_b.plot([fx_b[k], ix_b[k]], [fy_b[k], iy_b[k]],
                  color=CRIMSON, ls=":", lw=1.65, zorder=10)
        ax_b.scatter([fx_b[k]], [fy_b[k]], color=CRIMSON, s=13, alpha=0.85, zorder=10)
    ax_b.scatter(ix_b, iy_b, color=CRIMSON, marker="X", s=50,
                 edgecolors="#FFFFFF", linewidths=0.65, zorder=12)

    # Two super-short, clean callouts (zero math formulas)
    p_plane_top = proj(0.64, 0.58, w_ind(0.64, 0.58))
    t_inc = ax_b.text(0.74, 0.92, "Incompatible\nsubspace", fontsize=9.8,
                      fontweight="bold", color=CRIMSON, ha="center", va="bottom",
                      linespacing=1.08, zorder=14)
    t_inc.set_path_effects(HALO_W)
    ax_b.add_patch(FancyArrowPatch(
        (0.72, 0.88), p_plane_top,
        arrowstyle="-|>,head_length=3.6,head_width=2.0",
        color=CRIMSON, lw=0.90, zorder=13,
    ))

    mid_y = 0.5 * (fy_b[0] + iy_b[0])
    t_gap = ax_b.text(-0.96, 0.92, "Off-plane\nresidual", fontsize=9.8,
                      fontweight="bold", color="#881337", ha="center", va="bottom",
                      linespacing=1.08, zorder=14)
    t_gap.set_path_effects(HALO_W)
    ax_b.add_patch(FancyArrowPatch(
        (-0.92, 0.88), (ix_b[0] - 0.05, mid_y + 0.02),
        arrowstyle="-|>,head_length=3.6,head_width=2.0",
        color="#881337", lw=0.90, ls="--", zorder=13,
    ))

    draw_verdict_badge(ax_b, "Misaligned: High Residual  (Rejected)", CRIMSON_BG, CRIMSON)

    # =========================================================================
    # PANEL (c): Scrambled Pairing -> Same Plane, Broken 1-to-1 Order Collapses
    # =========================================================================
    setup_clean_panel(ax_c, r"(c) Scrambled Pairing")

    vx_c, vy_c = draw_source_plane_and_probes(ax_c, uv_pts[0], uv_pts[1])
    for k, (ox, oy) in enumerate([(-0.20, 0.14), (0.20, 0.10), (0.20, -0.14), (-0.18, -0.16)]):
        ax_c.text(vx_c[k] + ox, vy_c[k] + oy, str(k + 1), fontsize=10.2,
                  fontweight="bold", color=NAVY, ha="center", va="center", zorder=11)

    # Collapsed crimson cluster near center (origin shrinkage under broken pairing)
    th = np.linspace(0, 2 * np.pi, 90)
    cx_e, cy_e = proj(0.36 * np.cos(th), 0.27 * np.sin(th), np.full_like(th, 0.02))
    ax_c.add_patch(Polygon(np.column_stack([cx_e, cy_e]), closed=True,
                           facecolor=CRIMSON_FILL, edgecolor=CRIMSON,
                           alpha=0.55, linewidth=1.05, ls=":", zorder=5))

    # 4 clearly separated collapsed probes inside the shrunken center ring (zero overlap blob)
    scr_u = np.array([ 0.19, -0.18, -0.16,  0.17])
    scr_v = np.array([-0.12, -0.13,  0.14,  0.12])
    sx_c, sy_c = proj(scr_u, scr_v, np.full(4, 0.03))

    for k in range(4):
        ax_c.plot([vx_c[k], sx_c[k]], [vy_c[k], sy_c[k]],
                  color=CRIMSON, lw=1.10, ls="--", alpha=0.80, zorder=8)
    ax_c.scatter(sx_c, sy_c, color=CRIMSON, marker="X", s=44,
                 edgecolors="#FFFFFF", linewidths=0.65, zorder=10)

    # Clean top explanation (zero matrix notation)
    t_scr = ax_c.text(0.0, 0.92, "Broken 1-to-1 pairing\n(collapses to center)",
                      fontsize=9.8, fontweight="bold", color="#991B1B",
                      ha="center", va="bottom", linespacing=1.10, zorder=14)
    t_scr.set_path_effects(HALO_W)

    draw_verdict_badge(ax_c, "Collapsed: High Residual  (Rejected)", CRIMSON_BG, CRIMSON)

    # Compact single-row legend (5 intuitive items, zero math jargon)
    legend_handles = [
        Patch(facecolor=PLANE_FILL, edgecolor=NAVY, lw=1.1, label="Source Subspace"),
        Patch(facecolor="#F1F5F9", edgecolor="#94A3B8", lw=1.0, ls="--", label="Pre-alignment"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NAVY, markersize=6.8, label="Source Probes"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=TEAL, markersize=7.0, label="Aligned Probes"),
        Line2D([0], [0], marker="X", color=CRIMSON, lw=1.3, ls=":", markerfacecolor=CRIMSON,
               markersize=6.6, label="Unmatched / Residual"),
    ]
    leg = fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.50, 0.015),
        ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=1.0,
        fontsize=9.6, columnspacing=1.10, handletextpad=0.45, borderpad=0.35,
    )
    leg.get_frame().set_linewidth(0.75)

    audit_figure(fig, "fig2_principle_subspace", print_width_in=6.44, min_eff_pt=6.8)
    save_figure(fig, "fig2_principle_subspace", tight_pad=0.05)


if __name__ == "__main__":
    build_fig2_subspace()

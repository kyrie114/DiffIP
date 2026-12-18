"""Conceptual Motivation Figure: Global LLM Output Manifold -> Local Tangent Plane
& Jacobian Probing (2-panel NeurIPS / IEEE TIFS style).

Panel (a): Global Output Manifold f(X) with prompt anchor E_p(x_0) and surface-flush zoom patch.
Panel (b): Zoomed Local Tangent Space T_{E_p}M & Jacobian J(E_p) showing tiny continuous
           embedding perturbations eps ~ N(0, sigma^2 I) (sigma = 2e-3) probing local
           slope and orientation on the tilted tangent slab.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon, FancyArrowPatch
from matplotlib.collections import PolyCollection

from style_config import setup_publication_style, save_figure
from audit_figures import audit_figure

# Clean understated IEEE TIFS / NeurIPS color palette
NAVY = "#1F4E79"
MANIFOLD_FILL = "#EBF2FA"
MANIFOLD_EDGE = "#6B8BB0"
CURVE_FILL = "#E3ECF7"
CURVE_EDGE = "#7E9CBF"

AMBER_EDGE = "#D97706"
AMBER_FILL = "#FDE68A"
AMBER_TEXT = "#8A4F07"

TEAL = "#0E7C61"
SLATE = "#334155"

HALO_WHITE = [pe.withStroke(linewidth=2.8, foreground="#FFFFFF")]


def make_camera(elev_deg: float = 33.0, azim_deg: float = -50.0):
    """Weak-perspective orthonormal 3D -> 2D projection returning (x2d, y2d, depth)."""
    el = np.deg2rad(elev_deg)
    az = np.deg2rad(azim_deg)
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(world_up, forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    up /= np.linalg.norm(up)

    def proj(pts):
        arr = np.asarray(pts, dtype=float)
        return arr @ right, arr @ up, arr @ forward

    return proj


def manifold_z(x, y):
    """Smooth undulating global output manifold f(X)."""
    return (
        0.52 * np.sin(1.22 * x) * np.cos(1.06 * y)
        + 0.24 * np.cos(0.92 * x + 0.85 * y)
        + 0.12 * x
        - 0.08 * y
    )


def draw_surface_mesh(
    ax, X, Y, Z, proj,
    facecolor=MANIFOLD_FILL, edgecolor=MANIFOLD_EDGE,
    alpha: float = 0.80, lw: float = 0.55, zorder: int = 3
):
    """Render gridded 3D surface using exact depth-sorted quad polygons."""
    nx, ny = X.shape
    quads = []
    depths = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            p3 = np.array([
                [X[i, j], Y[i, j], Z[i, j]],
                [X[i + 1, j], Y[i + 1, j], Z[i + 1, j]],
                [X[i + 1, j + 1], Y[i + 1, j + 1], Z[i + 1, j + 1]],
                [X[i, j + 1], Y[i, j + 1], Z[i, j + 1]],
            ])
            x2, y2, d = proj(p3)
            quads.append(np.column_stack([x2, y2]))
            depths.append(float(np.mean(d)))
    order = np.argsort(depths)
    pc = PolyCollection(
        [quads[idx] for idx in order],
        facecolors=facecolor,
        edgecolors=edgecolor,
        linewidths=lw,
        alpha=alpha,
        zorder=zorder,
        joinstyle="round",
    )
    ax.add_collection(pc)


def draw_3d_arrow(
    ax, p0, p1, proj,
    color: str = "#1E293B", lw: float = 1.05, head: float = 5.4,
    ls: str = "-", alpha: float = 1.0, zorder: int = 10
):
    x2, y2, _ = proj(np.vstack([p0, p1]))
    arr = FancyArrowPatch(
        (x2[0], y2[0]), (x2[1], y2[1]),
        arrowstyle=f"-|>,head_length={head},head_width={head * 0.52}",
        color=color, linewidth=lw, linestyle=ls, alpha=alpha,
        shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arr)
    return (x2[0], y2[0]), (x2[1], y2[1])


def draw_3d_line(ax, pts, proj, color=SLATE, lw: float = 1.0, ls: str = "-", alpha: float = 1.0, zorder: int = 8):
    x2, y2, _ = proj(pts)
    ax.plot(x2, y2, color=color, lw=lw, ls=ls, alpha=alpha, zorder=zorder)


def build_panel_a(ax):
    """(a) Global Output Manifold f(X) with prompt anchor E_p(x_0) and zoom patch."""
    proj = make_camera(elev_deg=33.0, azim_deg=-50.0)

    # Front-silhouette L-frame axes cleanly below surface
    o = np.array([-2.02, -2.02, -1.34])
    lx_axis, ly_axis, lz_axis = 3.85, 3.95, 2.45
    o_front = o + np.array([lx_axis, 0.0, 0.0])

    draw_3d_arrow(ax, o, o + np.array([0.0, 0.0, lz_axis]), proj, color="#1E293B", lw=1.05, head=5.4, zorder=1)
    # Use clean corner line along front-left edge and arrowhead along front-right tip
    draw_3d_line(ax, np.vstack([o, o_front]), proj, color="#1E293B", lw=1.05, zorder=1)
    draw_3d_arrow(ax, o_front, o_front + np.array([0.0, ly_axis, 0.0]), proj, color="#1E293B", lw=1.05, head=5.4, zorder=1)

    px, py, _ = proj(o + np.array([lx_axis * 0.50, -0.16, -0.14]))
    ax.text(px - 0.14, py - 0.12, r"$\mathcal{X}_1$", fontsize=10.6, color=SLATE, ha="right", va="top", zorder=14)
    px, py, _ = proj(o_front + np.array([0.14, ly_axis * 0.56, -0.10]))
    ax.text(px + 0.12, py - 0.12, r"$\mathcal{X}_2$", fontsize=10.6, color=SLATE, ha="left", va="top", zorder=14)

    tx, ty, _ = proj(np.array([-1.22, 0.72, manifold_z(-1.22, 0.72) + 0.92]))
    t_fx = ax.text(tx, ty, r"$f(\mathcal{X})$", fontsize=11.8, fontweight="bold",
                   color="#0F172A", ha="center", va="bottom", zorder=14)
    t_fx.set_path_effects(HALO_WHITE)

    u = np.linspace(-1.72, 1.72, 19)
    v = np.linspace(-1.72, 1.72, 19)
    X, Y = np.meshgrid(u, v)
    Z = manifold_z(X, Y)
    draw_surface_mesh(ax, X, Y, Z, proj, facecolor=MANIFOLD_FILL, edgecolor=MANIFOLD_EDGE,
                      alpha=0.82, lw=0.55, zorder=3)

    x0, y0 = 0.42, -0.26
    z0 = float(manifold_z(x0, y0))
    dx = 0.44

    n_seg = 12
    edge_t = np.vstack([
        np.column_stack([np.linspace(x0 - dx, x0 + dx, n_seg), np.full(n_seg, y0 + dx)]),
        np.column_stack([np.full(n_seg, x0 + dx), np.linspace(y0 + dx, y0 - dx, n_seg)]),
        np.column_stack([np.linspace(x0 + dx, x0 - dx, n_seg), np.full(n_seg, y0 - dx)]),
        np.column_stack([np.full(n_seg, x0 - dx), np.linspace(y0 - dx, y0 + dx, n_seg)]),
    ])
    sq_pts = np.column_stack([edge_t[:, 0], edge_t[:, 1], manifold_z(edge_t[:, 0], edge_t[:, 1]) + 0.03])
    draw_3d_line(ax, sq_pts, proj, color="#1E293B", lw=1.15, ls="--", zorder=11)

    ex, ey, _ = proj(np.array([x0, y0, z0 + 0.04]))
    ax.scatter([ex], [ey], s=38, color="#C0392B", edgecolors="#FFFFFF", linewidths=0.85, zorder=12)

    lx, ly, _ = proj(np.array([x0 - 0.54, y0 + 0.26, manifold_z(x0 - 0.54, y0 + 0.26) + 0.36]))
    ax.plot([lx + 0.10, ex - 0.04], [ly + 0.02, ey + 0.04], color=SLATE, lw=0.85, zorder=11)
    t_ep = ax.text(lx + 0.04, ly + 0.04, r"$\mathbf{E}_p\;(x_0)$", fontsize=10.6, fontweight="bold",
                   color="#111827", ha="right", va="bottom", zorder=13)
    t_ep.set_path_effects(HALO_WHITE)

    ax.set_xlim(-2.90, 3.20)
    ax.set_ylim(-2.45, 2.30)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()

    tr_x, tr_y, _ = proj(np.array([x0 + dx, y0 + dx, manifold_z(x0 + dx, y0 + dx) + 0.03]))
    br_x, br_y, _ = proj(np.array([x0 + dx, y0 - dx, manifold_z(x0 + dx, y0 - dx) + 0.03]))
    return (float(tr_x), float(tr_y)), (float(br_x), float(br_y))


def build_panel_b(ax):
    """(b) Local Tangent Plane T_{E_p}M & Gaussian Perturbation Jacobian J(E_p)."""
    proj = make_camera(elev_deg=36.0, azim_deg=-48.0)

    # Clean matching L-silhouette coordinate axes (unclipped within xlim, zoom rays land on Z-axis bracket)
    o = np.array([-1.82, -1.82, -1.38])
    lx_axis, ly_axis, lz_axis = 3.35, 3.45, 2.35
    o_front = o + np.array([lx_axis, 0.0, 0.0])
    draw_3d_arrow(ax, o, o + np.array([0.0, 0.0, lz_axis]), proj, color="#1E293B", lw=1.00, head=5.0, zorder=1)
    draw_3d_line(ax, np.vstack([o, o_front]), proj, color="#1E293B", lw=1.00, zorder=1)
    draw_3d_arrow(ax, o_front, o_front + np.array([0.0, ly_axis, 0.0]), proj, color="#1E293B", lw=1.00, head=5.0, zorder=1)

    # Curved manifold surface tangent to flat amber slab at (0, 0)
    u = np.linspace(-1.30, 1.30, 17)
    v = np.linspace(-1.30, 1.30, 17)
    X, Y = np.meshgrid(u, v)
    sx, sy = 0.22, -0.18
    z_off = 0.28
    Z_tan = sx * X + sy * Y + z_off
    Z_curv = Z_tan - 0.17 * (X ** 2 + 0.78 * Y ** 2) - 0.015

    # Input Gaussian embedding perturbation ring neatly below curved surface (pure open serif label, no overlap!)
    z_in = -1.24
    th = np.linspace(0, 2 * np.pi, 64)
    r_in = 0.45
    in_ring = np.column_stack([r_in * np.cos(th), r_in * np.sin(th), np.full_like(th, z_in)])
    draw_3d_line(ax, in_ring, proj, color=TEAL, lw=0.90, ls="--", alpha=0.78, zorder=2)

    rng = np.random.default_rng(7)
    eps_in = np.clip(rng.normal(0.0, 0.17, size=(34, 2)), -0.40, 0.40)
    in_pts = np.column_stack([eps_in[:, 0], eps_in[:, 1], np.full(len(eps_in), z_in)])
    ix, iy, _ = proj(in_pts)
    ax.scatter(ix, iy, s=8, color=TEAL, alpha=0.55, edgecolors="none", zorder=2)

    # Place eps label cleanly to the right of the dashed ring with subtle pointer (zero dot/ring overlap)
    edge_x, edge_y, _ = proj(np.array([r_in * 0.96, 0.05, z_in]))
    t_eps = ax.text(
        edge_x + 0.14, edge_y + 0.14,
        r"$\boldsymbol{\epsilon}_j \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$" + "\n"
        + r"($\sigma = 2 \times 10^{-3}$)",
        fontsize=10.5, color="#0B5345", ha="left", va="bottom", zorder=15, linespacing=1.18,
    )
    t_eps.set_path_effects(HALO_WHITE)
    ax.plot([edge_x + 0.02, edge_x + 0.13], [edge_y + 0.02, edge_y + 0.15], color=TEAL, lw=0.80, zorder=12)

    # Subtle upward dotted probe lift arrow from input perturbation neighborhood to E_p on tangent plane
    draw_3d_arrow(ax, np.array([0.0, 0.0, z_in + 0.04]), np.array([0.0, 0.0, z_off - 0.03]),
                  proj, color=TEAL, lw=0.95, head=4.6, ls=":", alpha=0.82, zorder=2)

    draw_surface_mesh(ax, X, Y, Z_curv, proj, facecolor=CURVE_FILL, edgecolor=CURVE_EDGE,
                      alpha=0.68, lw=0.45, zorder=4)

    # Tilted flat local tangent plane T_{E_p}M
    tp = 1.18
    plane_corners = np.array([
        [-tp, -tp, sx * (-tp) + sy * (-tp) + z_off],
        [ tp, -tp, sx * ( tp) + sy * (-tp) + z_off],
        [ tp,  tp, sx * ( tp) + sy * ( tp) + z_off],
        [-tp,  tp, sx * (-tp) + sy * ( tp) + z_off],
    ])
    px2, py2, _ = proj(plane_corners)
    ax.add_patch(Polygon(
        np.column_stack([px2, py2]), closed=True,
        facecolor=AMBER_FILL, edgecolor=AMBER_EDGE, linewidth=1.35, alpha=0.58, zorder=6
    ))

    # Label T_{E_p}M cleanly at top-left edge of tangent plane
    tmx, tmy, _ = proj(plane_corners[3])
    t_tm = ax.text(tmx + 0.22, tmy + 0.20, r"$T_{\mathbf{E}_p}\mathcal{M}$",
                   fontsize=11.2, fontweight="bold", color=AMBER_TEXT, ha="center", va="bottom", zorder=14)
    t_tm.set_path_effects(HALO_WHITE)
    ax.plot([tmx + 0.22, tmx + 0.30], [tmy + 0.16, tmy - 0.06], color=AMBER_TEXT, lw=0.80, zorder=11)

    # Linearized local perturbation cluster J(E_p) eps_j mapped onto tangent plane
    A = np.array([[1.22, 0.34], [-0.20, 0.86]])
    mapped_xy = eps_in @ A.T
    mapped_z = sx * mapped_xy[:, 0] + sy * mapped_xy[:, 1] + z_off + 0.012
    mx, my, _ = proj(np.column_stack([mapped_xy[:, 0], mapped_xy[:, 1], mapped_z]))
    ax.scatter(mx, my, s=16, color=TEAL, edgecolors="#FFFFFF", linewidths=0.40, alpha=0.95, zorder=10)

    el_xy = np.column_stack([r_in * np.cos(th), r_in * np.sin(th)]) @ A.T
    el_z = sx * el_xy[:, 0] + sy * el_xy[:, 1] + z_off + 0.006
    draw_3d_line(ax, np.column_stack([el_xy[:, 0], el_xy[:, 1], el_z]), proj,
                 color=TEAL, lw=0.95, ls="--", alpha=0.85, zorder=9)

    # Prompt anchor point E_p (cleanly offset down-left)
    cx0, cy0, _ = proj(np.array([0.0, 0.0, z_off + 0.015]))
    ax.scatter([cx0], [cy0], s=38, color="#C0392B", edgecolors="#FFFFFF", linewidths=0.8, zorder=13)
    ax.plot([cx0 - 0.05, cx0 - 0.22], [cy0 - 0.04, cy0 - 0.18], color="#991B1B", lw=0.80, zorder=12)
    t_ce = ax.text(cx0 - 0.24, cy0 - 0.20, r"$\mathbf{E}_p$", fontsize=10.6, fontweight="bold",
                   color="#991B1B", ha="right", va="top", zorder=14)
    t_ce.set_path_effects(HALO_WHITE)

    # Steepest slope Jacobian arrow J(E_p)
    j_end = np.array([0.92, -0.34, sx * 0.92 + sy * (-0.34) + z_off + 0.012])
    draw_3d_arrow(ax, np.array([0.0, 0.0, z_off + 0.015]), j_end, proj,
                  color="#D94A27", lw=2.1, head=5.8, zorder=12)
    jx, jy, _ = proj(j_end)
    t_j = ax.text(jx + 0.08, jy + 0.02, r"$\mathbf{J}(\mathbf{E}_p)$", fontsize=11.0,
                  fontweight="bold", color="#9A2B13", ha="left", va="center", zorder=14)
    t_j.set_path_effects(HALO_WHITE)

    # Representative displacement vector J(E_p) eps_j
    je_end = np.array([-0.14, 0.80, sx * (-0.14) + sy * 0.80 + z_off + 0.012])
    draw_3d_arrow(ax, np.array([0.0, 0.0, z_off + 0.015]), je_end, proj,
                  color=TEAL, lw=1.5, head=4.4, zorder=11)
    jex, jey, _ = proj(je_end)
    t_je = ax.text(jex + 0.06, jey + 0.07, r"$\mathbf{J}(\mathbf{E}_p)\boldsymbol{\epsilon}_j$",
                   fontsize=10.5, fontweight="bold", color=TEAL, ha="left", va="bottom", zorder=14)
    t_je.set_path_effects(HALO_WHITE)

    ax.set_xlim(-2.85, 3.60)
    ax.set_ylim(-2.45, 2.25)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()

    # Zoom rays terminate cleanly on Panel (b)'s vertical Z-axis top tip and origin corner (no crossing!)
    tl_x, tl_y, _ = proj(o + np.array([0.0, 0.0, lz_axis]))
    bl_x, bl_y, _ = proj(o)
    return (float(tl_x), float(tl_y)), (float(bl_x), float(bl_y))


def build_fig_manifold_jacobian():
    setup_publication_style(base_fontsize=10.6)
    fig = plt.figure(figsize=(5.00, 2.58), dpi=300, facecolor="#FFFFFF")

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=0)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.set_xticks([])
    ax_bg.set_yticks([])
    ax_bg.set_axis_off()
    ax_bg.set_facecolor("#FFFFFF")

    ax_a = fig.add_axes([0.01, 0.13, 0.45, 0.84], facecolor="none", zorder=4)
    ax_b = fig.add_axes([0.48, 0.13, 0.51, 0.84], facecolor="none", zorder=4)

    zoom_top_a, zoom_bot_a = build_panel_a(ax_a)
    zoom_top_b, zoom_bot_b = build_panel_b(ax_b)

    # Exact figure-space dashed zoom rays connecting zoomed patch corners cleanly
    for pt_a, pt_b in [(zoom_top_a, zoom_top_b), (zoom_bot_a, zoom_bot_b)]:
        pa = fig.transFigure.inverted().transform(ax_a.transData.transform(pt_a))
        pb = fig.transFigure.inverted().transform(ax_b.transData.transform(pt_b))
        ax_bg.plot([pa[0], pb[0]], [pa[1], pb[1]], color=SLATE, lw=0.90, ls=(0, (4.5, 3)), alpha=0.82, zorder=2)

    fig.text(0.245, 0.055, r"(a) Global Manifold $f(\mathcal{X})$",
             fontsize=10.6, fontweight="bold", ha="center", va="center", color="#0F172A")
    fig.text(0.745, 0.055, r"(b) Tangent Space & $\mathbf{J}(\mathbf{E}_p)$",
             fontsize=10.6, fontweight="bold", ha="center", va="center", color="#0F172A")

    audit_figure(fig, "fig_manifold_jacobian", print_width_in=3.50, min_eff_pt=6.8)
    save_figure(fig, "fig_manifold_jacobian", tight_pad=0.05)


if __name__ == "__main__":
    build_fig_manifold_jacobian()

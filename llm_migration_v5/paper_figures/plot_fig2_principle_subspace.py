"""Figure 5 (Geometric Subspace Principle): Top-Venue Pure-White Vector Manifold Style."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon, FancyArrowPatch, Patch
from matplotlib.lines import Line2D

from style_config import setup_publication_style, save_figure

# Refined top-venue muted academic palette on pure white canvas
NAVY = "#1B4F72"
PLANE_FILL = "#EDF4FB"
PLANE_GRID = "#C2D7EC"
GOLD = "#A8680B"
GOLD_FILL = "#FBF1DC"
TEAL = "#137A63"
TEAL_FILL = "#DFF3EC"
CRIMSON = "#B03030"
CRIMSON_FILL = "#FADDDD"
CRIMSON_BACK = "#FCEBEB"
SLATE = "#475569"

HALO_W = [pe.withStroke(linewidth=2.6, foreground="#FFFFFF")]
HALO_G = [pe.withStroke(linewidth=2.2, foreground=GOLD_FILL)]


def als_align(X: np.ndarray, Y: np.ndarray, max_iter: int = 80):
    """Exact closed-form ALS matching DiffIP-LLM: min_{Q in O(d), S=diag(lam)} ||Q S X - Y||_F^2."""
    Xc = X - X.mean(axis=1, keepdims=True)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    d = X.shape[0]
    lam = np.ones(d)
    Q = np.eye(d)
    for _ in range(max_iter):
        SX = lam[:, None] * Xc
        U, _, Vt = np.linalg.svd(Yc @ SX.T)
        Q = U @ Vt
        Q_T_Y = Q.T @ Yc
        denom = np.sum(Xc ** 2, axis=1) + 1e-12
        lam = np.sum(Xc * Q_T_Y, axis=1) / denom
    X_aligned = Q @ (lam[:, None] * Xc)
    res_frac = float(np.sum((X_aligned - Yc) ** 2) / (np.sum(Yc ** 2) + 1e-12))
    return X_aligned, Q, lam, res_frac


def proj(u, v, w):
    """2.5D orthographic projection where w = 0 is the Victim tangent plane."""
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


def draw_plane_mesh(ax, u0, u1, v0, v1, w_fn, color, lw=0.45, alpha=0.65, n_lines=5, zorder=2):
    """Delicate coordinate wireframe giving planes mathematical tangent-space depth."""
    for u_val in np.linspace(u0, u1, n_lines + 2)[1:-1]:
        us = np.array([u_val, u_val])
        vs = np.array([v0, v1])
        xs, ys = proj(us, vs, w_fn(us, vs))
        ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, zorder=zorder)
    for v_val in np.linspace(v0, v1, n_lines + 2)[1:-1]:
        us = np.array([u0, u1])
        vs = np.array([v_val, v_val])
        xs, ys = proj(us, vs, w_fn(us, vs))
        ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, zorder=zorder)


def draw_triad(ax, origin=(-1.44, -1.16, -0.78), length=0.35):
    """Minimal serif PCA basis triad (z_1, z_2, z_3)."""
    ox, oy, oz = origin
    p0 = proj(ox, oy, oz)
    items = [
        ((ox + length, oy, oz), r"$z_1$", (0.08, -0.02)),
        ((ox, oy + length * 1.12, oz), r"$z_2$", (0.08, 0.04)),
        ((ox, oy, oz + length * 1.05), r"$z_3$", (0.00, 0.08)),
    ]
    for tgt, lbl, (dx, dy) in items:
        pt = proj(*tgt)
        ax.add_patch(FancyArrowPatch(
            p0, pt, arrowstyle="-|>,head_length=3.6,head_width=2.0",
            color=SLATE, lw=0.85, mutation_scale=1.0, zorder=15
        ))
        ax.text(pt[0] + dx, pt[1] + dy, lbl, fontsize=8.0, color=SLATE,
                ha="center", va="center", zorder=16)


def setup_clean_panel(ax, title: str):
    ax.set_xlim(-1.85, 1.85)
    ax.set_ylim(-1.38, 1.38)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title, fontsize=10.0, fontweight="bold", color="#0F172A", pad=4)


def draw_victim_plane_and_points(ax, u_pts, v_pts, zorder_plane=2, zorder_oval=4, zorder_pts=9):
    """Victim reference tangent plane (w = 0) with wireframe, subtle gold key contour, and victim probes."""
    u0, u1, v0, v1 = -1.30, 1.30, -1.02, 1.02
    vp = plane_poly_uv(u0, u1, v0, v1, lambda u, v: 0.0)
    ax.add_patch(Polygon(vp, closed=True, facecolor=PLANE_FILL, edgecolor="none",
                         alpha=0.72, zorder=zorder_plane))
    draw_plane_mesh(ax, u0, u1, v0, v1, lambda u, v: np.zeros_like(u),
                    color=PLANE_GRID, lw=0.50, alpha=0.85, n_lines=4, zorder=zorder_plane + 0.5)
    ax.add_patch(Polygon(vp, closed=True, facecolor="none", edgecolor=NAVY,
                         linewidth=1.05, zorder=zorder_plane + 1))

    th = np.linspace(0, 2 * np.pi, 140)
    eu, ev = 0.94 * np.cos(th), 0.70 * np.sin(th)
    ex, ey = proj(eu, ev, np.zeros_like(th))
    ax.add_patch(Polygon(np.column_stack([ex, ey]), closed=True,
                         facecolor=GOLD_FILL, edgecolor=GOLD,
                         alpha=0.68, linewidth=1.15, zorder=zorder_oval))

    vx, vy = proj(u_pts, v_pts, np.zeros_like(u_pts))
    ax.scatter(vx, vy, color=NAVY, s=42, edgecolors="#FFFFFF", linewidths=0.75, zorder=zorder_pts)
    return vx, vy


def build_fig2_subspace():
    setup_publication_style(base_fontsize=9.2)

    uv_pts = np.array([
        [-0.62,  0.18],
        [-0.35, -0.40],
        [ 0.08,  0.39],
        [ 0.64,  0.04],
        [ 0.23, -0.33],
    ]).T
    uv_pts -= uv_pts.mean(axis=1, keepdims=True)

    # Authentic DiffIP-LLM d=8, N=128 closed-form ALS residual verification
    rng = np.random.default_rng(42)
    d_pca, n_probes = 8, 128
    Y_full = np.zeros((d_pca, n_probes))
    Y_full[:, :5] = np.vstack([uv_pts, 0.25 * rng.normal(size=(d_pca - 2, 5))])
    Y_full[:, 5:] = 0.40 * rng.normal(size=(d_pca, n_probes - 5))
    Y_full -= Y_full.mean(axis=1, keepdims=True)

    Q_0, _ = np.linalg.qr(rng.normal(size=(d_pca, d_pca)))
    S_0 = np.diag(np.array([0.70, 1.35, 0.85, 1.15, 0.92, 1.25, 0.78, 1.10]))
    X_drv_full = np.linalg.inv(S_0) @ Q_0.T @ (Y_full + rng.normal(0.0, 0.055, size=Y_full.shape))
    _, _, _, res_drv = als_align(X_drv_full, Y_full)

    drv_u = uv_pts[0] + np.array([0.032, -0.028, 0.030, -0.032, 0.028])
    drv_v = uv_pts[1] + np.array([0.026,  0.032, -0.028, 0.026, -0.028])

    X_ind_full = rng.normal(0.0, 0.40, size=(d_pca, n_probes))
    _, _, _, res_ind = als_align(X_ind_full, Y_full)

    perm_full = rng.permutation(n_probes)
    X_scr_full = Y_full[:, perm_full] + rng.normal(0.0, 0.02, size=Y_full.shape)
    _, _, _, res_scr = als_align(X_scr_full, Y_full)

    perm5 = np.array([2, 0, 4, 1, 3])
    scr_u = uv_pts[0, perm5] * 0.34 + np.array([0.02, -0.02, 0.03, -0.02, -0.01])
    scr_v = uv_pts[1, perm5] * 0.34 + np.array([0.04, 0.02, -0.02, -0.03, -0.01])

    fig = plt.figure(figsize=(14.4, 4.95), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 3, left=0.012, right=0.988, top=0.91, bottom=0.22, wspace=0.04)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # Ultra-subtle vertical hairline panel dividers (no boxy containers)
    for frac in (0.338, 0.662):
        fig.add_artist(Line2D([frac, frac], [0.20, 0.92], transform=fig.transFigure,
                              color="#E2E8F0", lw=0.85, zorder=1))

    # =========================================================================
    # PANEL (a): Derived Model (Aligned via ALS)
    # =========================================================================
    setup_clean_panel(ax_a, r"(a) Derived Model $\hat{M}_{\mathrm{der}}$ (Aligned via ALS)")

    w_pre = lambda u, v: -0.23 * u + 0.35 * v + 0.06
    gp = plane_poly_uv(-1.00, 1.00, -0.76, 0.76, w_pre)
    ax_a.add_patch(Polygon(gp, closed=True, facecolor="#F1F5F9", edgecolor="#94A3B8",
                           alpha=0.35, linewidth=0.95, linestyle="--", zorder=1))

    vx_a, vy_a = draw_victim_plane_and_points(ax_a, uv_pts[0], uv_pts[1])

    dp = plane_poly_uv(-1.12, 1.12, -0.86, 0.86, lambda u, v: 0.015)
    ax_a.add_patch(Polygon(dp, closed=True, facecolor=TEAL_FILL, edgecolor=TEAL,
                           alpha=0.30, linewidth=0.95, linestyle="-", zorder=5))

    dx_a, dy_a = proj(drv_u, drv_v, np.full(5, 0.03))
    for k in range(5):
        ax_a.plot([vx_a[k], dx_a[k]], [vy_a[k], dy_a[k]], color=TEAL, lw=1.3, zorder=8)
    ax_a.scatter(dx_a, dy_a, color=TEAL, marker="^", s=48, edgecolors="#FFFFFF", linewidths=0.65, zorder=10)

    for k, (ox, oy) in enumerate([(-0.04, 0.13), (0.0, -0.14), (-0.12, 0.11), (0.08, -0.13), (-0.11, -0.10)]):
        ax_a.text(vx_a[k] + ox, vy_a[k] + oy, str(k + 1), fontsize=7.6,
                  fontweight="bold", color="#1E293B", ha="center", va="center", zorder=11)

    p_from = proj(1.00, 0.76, w_pre(1.00, 0.76))
    p_to = proj(1.20, 0.54, 0.02)
    ax_a.add_patch(FancyArrowPatch(
        p_from, p_to, connectionstyle="arc3,rad=-0.34",
        arrowstyle="-|>,head_length=4.6,head_width=2.6",
        color=GOLD, lw=1.35, mutation_scale=1.0, zorder=12
    ))
    t_als = ax_a.text(p_from[0] + 0.12, p_from[1] + 0.13, r"ALS $(\mathbf{Q}_\ell, \mathbf{S}_\ell)$",
                      fontsize=8.3, fontweight="bold", color=GOLD, ha="center", va="bottom", zorder=14)
    t_als.set_path_effects(HALO_W)

    p_gl = proj(-0.96, 0.62, w_pre(-0.96, 0.62))
    t_pre = ax_a.text(-1.26, 0.90, r"Pre-ALS $\hat{M}_{\mathrm{der}}$" + "\n(rotated / scaled)",
                      fontsize=7.8, color=SLATE, ha="center", va="bottom", zorder=13)
    t_pre.set_path_effects(HALO_W)
    ax_a.add_patch(FancyArrowPatch(
        (-1.04, 0.87), (p_gl[0] - 0.02, p_gl[1] - 0.02),
        arrowstyle="-|>,head_length=3.6,head_width=2.0", color="#94A3B8", lw=0.85, ls=":", zorder=12
    ))

    t_pair = ax_a.text(-0.08, 0.90, "1-to-1 paired match\n" + r"$(\mathbf{y}_j \leftrightarrow \mathbf{Q}_\ell\mathbf{S}_\ell\mathbf{x}_j)$",
                       fontsize=7.9, fontweight="bold", color=TEAL, ha="center", va="bottom", zorder=14)
    t_pair.set_path_effects(HALO_W)
    ax_a.add_patch(FancyArrowPatch(
        (-0.04, 0.87), (dx_a[2], dy_a[2] + 0.06),
        arrowstyle="-|>,head_length=3.8,head_width=2.1", color=TEAL, lw=0.95, zorder=13
    ))

    ax_a.text(0.0, -1.24,
              rf"Matched Subspace: $1 - R_\ell^2 = {res_drv:.2f} \ll 1,\;\; \Delta_p \geq \tau_0$",
              fontsize=8.2, fontweight="bold", color=TEAL, ha="center", va="center", zorder=13)
    draw_triad(ax_a)

    # =========================================================================
    # PANEL (b): Independent Model (Seam-Split Incompatible Plane)
    # =========================================================================
    setup_clean_panel(ax_b, r"(b) Independent Model $\hat{M}_{\mathrm{ind}}$ (Incompatible Plane)")

    w_ind = lambda u, v: -0.38 * u + 0.44 * v + 0.03
    u_rng = 0.86
    v_lo, v_hi = -0.66, 0.66
    v_int_l = (0.38 * (-u_rng) - 0.03) / 0.44
    v_int_r = (0.38 * (+u_rng) - 0.03) / 0.44

    back_uv = [(-u_rng, v_lo), (u_rng, v_lo), (u_rng, v_int_r), (-u_rng, v_int_l)]
    back_xy = np.column_stack(proj(
        np.array([p[0] for p in back_uv]),
        np.array([p[1] for p in back_uv]),
        np.array([w_ind(p[0], p[1]) for p in back_uv]),
    ))
    ax_b.add_patch(Polygon(back_xy, closed=True, facecolor=CRIMSON_BACK, edgecolor=CRIMSON,
                           alpha=0.55, linewidth=1.0, zorder=1))

    vx_b, vy_b = draw_victim_plane_and_points(ax_b, uv_pts[0], uv_pts[1], zorder_plane=2, zorder_oval=4, zorder_pts=9)
    for k, (ox, oy) in enumerate([(-0.13, -0.02), (-0.12, -0.14), (0.04, 0.14), (0.14, -0.13), (-0.13, -0.11)]):
        ax_b.text(vx_b[k] + ox, vy_b[k] + oy, str(k + 1), fontsize=7.5,
                  fontweight="bold", color=NAVY, ha="center", va="center", zorder=11)

    sx_line, sy_line = proj(np.array([-u_rng, u_rng]), np.array([v_int_l, v_int_r]), np.zeros(2))
    ax_b.plot(sx_line, sy_line, color="#7F1D1D", ls="-.", lw=0.95, alpha=0.85, zorder=6)

    front_uv = [(-u_rng, v_int_l), (u_rng, v_int_r), (u_rng, v_hi), (-u_rng, v_hi)]
    front_xy = np.column_stack(proj(
        np.array([p[0] for p in front_uv]),
        np.array([p[1] for p in front_uv]),
        np.array([w_ind(p[0], p[1]) for p in front_uv]),
    ))
    ax_b.add_patch(Polygon(front_xy, closed=True, facecolor=CRIMSON_FILL, edgecolor=CRIMSON,
                           alpha=0.50, linewidth=1.1, zorder=7))

    iu = np.array([-0.66, 0.62, -0.32, 0.32, -0.02])
    iv = np.array([0.43, -0.43, 0.53, 0.47, -0.25])
    iw = w_ind(iu, iv)
    ix_b, iy_b = proj(iu, iv, iw)
    fx_b, fy_b = proj(iu, iv, np.zeros_like(iw))

    for k in range(len(iu)):
        ax_b.plot([fx_b[k], ix_b[k]], [fy_b[k], iy_b[k]], color=CRIMSON, ls=":", lw=1.35, zorder=10)
        # Small orthogonal projection foot tick on Victim plane
        ax_b.scatter([fx_b[k]], [fy_b[k]], color=CRIMSON, s=11, alpha=0.80, zorder=10)
    ax_b.scatter(ix_b, iy_b, color=CRIMSON, marker="X", s=54, edgecolors="#FFFFFF", linewidths=0.6, zorder=12)

    for k, (ox, oy) in enumerate([(-0.13, 0.11), (0.15, -0.09), (-0.13, 0.13), (-0.13, 0.11), (0.14, 0.05)]):
        ax_b.text(ix_b[k] + ox, iy_b[k] + oy, f"{k + 1}'", fontsize=7.4,
                  fontweight="bold", color="#991B1B", ha="center", va="center", zorder=13)

    p_ind_top = proj(0.68, 0.60, w_ind(0.68, 0.60))
    t_ind = ax_b.text(0.88, 0.90, "Incompatible subspace\n" + r"$T_{\mathbf{E}_p}\mathcal{M}_{\mathrm{ind}}\;(\mathbf{J}_V \nsim \mathbf{J}_{\hat{M}})$",
                      fontsize=7.9, fontweight="bold", color=CRIMSON, ha="center", va="bottom", zorder=14)
    t_ind.set_path_effects(HALO_W)
    ax_b.add_patch(FancyArrowPatch(
        (0.86, 0.87), p_ind_top, arrowstyle="-|>,head_length=3.6,head_width=2.0",
        color=CRIMSON, lw=0.85, zorder=13
    ))

    mid_y = 0.5 * (fy_b[0] + iy_b[0])
    t_res = ax_b.text(-1.25, 0.90, "Orthogonal residual\ndrop to $T_{\\mathbf{E}_p}\\mathcal{M}_V$",
                      fontsize=7.8, fontweight="bold", color="#881337", ha="center", va="bottom", zorder=14)
    t_res.set_path_effects(HALO_W)
    ax_b.add_patch(FancyArrowPatch(
        (-1.10, 0.87), (ix_b[0] - 0.04, mid_y + 0.02),
        arrowstyle="-|>,head_length=3.6,head_width=2.0", color="#881337", lw=0.85, ls="--", zorder=13
    ))

    ax_b.text(0.0, -1.24,
              rf"Large Orthogonal Residual: $1 - R_\ell^2 = {res_ind:.2f},\;\; \Delta_p < \tau_0$",
              fontsize=8.2, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=13)
    draw_triad(ax_b)

    # =========================================================================
    # PANEL (c): Scrambled Pairing (Broken 1-to-1 Correspondence)
    # =========================================================================
    setup_clean_panel(ax_c, r"(c) Scrambled Pairing ($\pi(j)\neq j$)")

    vx_c, vy_c = draw_victim_plane_and_points(ax_c, uv_pts[0], uv_pts[1])
    for k, (ox, oy) in enumerate([(-0.13, 0.04), (-0.04, -0.14), (0.04, 0.14), (0.14, -0.02), (0.06, -0.14)]):
        ax_c.text(vx_c[k] + ox, vy_c[k] + oy, str(k + 1), fontsize=7.6,
                  fontweight="bold", color=NAVY, ha="center", va="center", zorder=11)

    th = np.linspace(0, 2 * np.pi, 100)
    cu, cv = 0.35 * np.cos(th), 0.26 * np.sin(th)
    cx_e, cy_e = proj(cu, cv, np.full_like(th, 0.025))
    ax_c.add_patch(Polygon(np.column_stack([cx_e, cy_e]), closed=True,
                           facecolor=CRIMSON_FILL, edgecolor=CRIMSON,
                           alpha=0.50, linewidth=1.0, ls=":", zorder=5))

    sx_c, sy_c = proj(scr_u, scr_v, np.full(5, 0.035))
    for k in range(5):
        ax_c.plot([vx_c[k], sx_c[k]], [vy_c[k], sy_c[k]], color=CRIMSON, ls="--", lw=1.05, alpha=0.85, zorder=7)
    ax_c.scatter(sx_c, sy_c, color=CRIMSON, marker="X", s=46, edgecolors="#FFFFFF", linewidths=0.55, zorder=10)

    for k, (ox, oy) in enumerate([(0.02, 0.13), (-0.15, 0.04), (0.02, -0.13), (-0.12, -0.11), (0.15, 0.02)]):
        t_pi = ax_c.text(sx_c[k] + ox, sy_c[k] + oy, rf"$\pi({k + 1})$", fontsize=7.2,
                         fontweight="bold", color="#991B1B", ha="center", va="center", zorder=12)
        t_pi.set_path_effects(HALO_G)

    t_scr = ax_c.text(0.0, 0.90,
                      "Same marginal cloud, shuffled seed:\n" + r"$\pi(j) \neq j \;\Rightarrow\; \mathbb{E}[\mathbf{X}_{\ell,\pi}\mathbf{Y}_\ell^\top]\!\approx\!\mathbf{0}$",
                      fontsize=7.9, fontweight="bold", color="#991B1B", ha="center", va="bottom", zorder=14)
    t_scr.set_path_effects(HALO_W)

    ax_c.text(0.0, -1.24,
              rf"ALS Shrinkage Collapse: $1 - R_\ell^2 = {res_scr:.2f},\;\; \Delta_p < \tau_0$",
              fontsize=8.2, fontweight="bold", color=CRIMSON, ha="center", va="center", zorder=13)
    draw_triad(ax_c)

    # Clean single bottom legend with hairline frame
    legend_handles = [
        Patch(facecolor=GOLD_FILL, edgecolor=GOLD, lw=1.05, label=r"Victim Key Subspace ($T_{\mathbf{E}_p}\mathcal{M}_V$)"),
        Patch(facecolor="none", edgecolor="#94A3B8", lw=1.0, ls="--", label=r"Pre-ALS Rotated / Scaled Plane"),
        Patch(facecolor=TEAL_FILL, edgecolor=TEAL, lw=1.0, label=r"Post-ALS Derived Subspace ($\mathbf{Q}_\ell,\mathbf{S}_\ell$)"),
        Patch(facecolor=CRIMSON_FILL, edgecolor=CRIMSON, lw=1.0, label=r"Incompatible / Collapsed Subspace"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NAVY, markersize=7.0, label=r"Victim Paired Probes ($\mathbf{y}_j$)"),
        Line2D([0], [0], marker="^", color=TEAL, lw=1.2, markerfacecolor=TEAL, markersize=6.8, label=r"Aligned Derived ($\mathbf{Q}_\ell\mathbf{S}_\ell\mathbf{x}_j$, $j\!\leftrightarrow\!j$)"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=CRIMSON, markersize=7.0, label=r"Independent / Unpaired ($\mathbf{x}'_j,\mathbf{x}_{\pi(j)}$)"),
        Line2D([0], [0], color=CRIMSON, lw=1.3, ls=":", label=r"Orthogonal / Mismatched Residual ($1-R_\ell^2$)"),
    ]
    leg = fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.50, 0.015),
        ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=1.0,
        fontsize=8.1, columnspacing=1.25, handletextpad=0.50, borderpad=0.40,
    )
    leg.get_frame().set_linewidth(0.75)

    save_figure(fig, "fig2_principle_subspace", tight_pad=0.05)


if __name__ == "__main__":
    build_fig2_subspace()

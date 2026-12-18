"""DiffIP-LLM method flow, in the five-panel layout of a differential-fingerprint overview.

Panels follow Algorithm 1 and Section III of paper_overleaf/main.tex:
  1. Paired embedding probes (1 clean + 127 noise, shared seed k, sigma = 2e-3)
  2. Gray-box forward on inputs_embeds, token mean-pool, even4 hooks
  3. Local response: h^{(j)} - h^{(0)} approximates J eps
  4. Shared truncated SVD, d = 8, store Z only (32 KB / prompt in float64)
  5. Closed-form ALS (Q, s) and same-prompt margin against anchor R

Schematic heatmaps and spectra illustrate the objects. They are not measurements.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT_DIR = Path(__file__).resolve().parent
FW, FH = 13.84, 7.68

P1 = (0.16, 4.12, 2.76, 3.38)
P2 = (3.08, 4.12, 2.98, 3.38)
P3 = (6.24, 4.12, 7.42, 3.38)
P5 = (0.16, 0.14, 5.70, 3.76)
P4 = (6.24, 0.14, 7.42, 3.76)

INK = "#1F2937"
MUTED = "#5C6B7A"
NAVY = "#1E4E79"
CORAL = "#D4654A"
TEAL = "#0F7A5A"

# fill, edge, title, badge
PAL = {
    1: ("#FFF8E4", "#E0BE62", "#C4962A", "#E6A322"),
    2: ("#E7F7EC", "#8FCF98", "#2E9A48", "#3CB35A"),
    3: ("#E5F3FC", "#8EC3EA", "#2B7FBE", "#2E93D1"),
    4: ("#F6EEFC", "#CDB0E4", "#8A55B5", "#9B62C4"),
    5: ("#FDECEF", "#F0B4BA", "#D4536A", "#E36B7A"),
}


def setup():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "dejavuserif",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def panel(ax, rect, key):
    x, y, w, h = rect
    fc, ec, _, _ = PAL[key]
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.07",
        facecolor=fc, edgecolor=ec, linewidth=1.15,
        linestyle=(0, (3.6, 2.2)), zorder=1,
    ))


def heading(ax, rect, number, text):
    x, y, w, h = rect
    _, _, title_c, badge_c = PAL[number]
    cx, cy = x + 0.26, y + h - 0.01
    ax.add_patch(Circle((cx, cy), 0.168, fc=badge_c, ec="white", lw=1.15, zorder=9, clip_on=False))
    ax.text(cx, cy, str(number), ha="center", va="center", fontsize=10,
            color="white", fontweight="bold", zorder=10, clip_on=False)
    ax.text(x + 0.50, y + h - 0.30, text, ha="left", va="center",
            fontsize=12, color=title_c, fontweight="bold", zorder=8)


def rrect(ax, x, y, w, h, fc, ec, lw=0.8, radius=0.05, z=2, ls="-"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    ))


def arrow(ax, p, q, color=INK, lw=1.25, ms=10, rad=0.0, z=5):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle="-|>", mutation_scale=ms, linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0,
        clip_on=False,
    ))


def txt(ax, x, y, s, size=7.5, color=INK, weight="normal", ha="center", va="center", z=7, style="normal", family=None):
    kwargs = dict(fontsize=size, color=color, fontweight=weight, fontstyle=style,
                  ha=ha, va=va, zorder=z, clip_on=False)
    if family:
        kwargs["fontfamily"] = family
    ax.text(x, y, s, **kwargs)


def matrix(ax, x, y, w, h, data, cmap, vmin=None, vmax=None, ec="#64748B"):
    ax.imshow(
        data, extent=(x, x + w, y, y + h), origin="upper", cmap=cmap,
        vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto", zorder=3,
    )
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=ec, lw=0.7, zorder=4))


def response_field(n=36, m=24, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 1, m)
    ys = np.linspace(0, 1, n)
    X, Y = np.meshgrid(xs, ys)
    field = (
        0.45
        + 0.28 * np.sin(2 * np.pi * (1.3 * X + 0.15 * Y))
        + 0.18 * np.cos(2 * np.pi * (0.7 * Y + 0.2))
        + 0.22 * np.exp(-((X - 0.78) ** 2) / 0.012)
    )
    field += 0.04 * rng.normal(size=field.shape)
    return field


def displacement_field(n=32, m=22, seed=1):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 1, m)
    ys = np.linspace(0, 1, n)
    X, Y = np.meshgrid(xs, ys)
    field = np.sin(2 * np.pi * (1.6 * X + 0.35 * Y)) * np.exp(-((Y - 0.42) ** 2) / 0.16)
    field += 0.45 * np.cos(2 * np.pi * 2.4 * X) * (Y - 0.5)
    field += 0.06 * rng.normal(size=field.shape)
    return field


def finger(n=20, m=12, seed=3, phase=0.0):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 1, m)
    ys = np.linspace(0, 1, n)
    X, Y = np.meshgrid(xs, ys)
    field = 0.55 + 0.35 * np.sin(np.pi * (3.0 * X + phase)) * np.cos(np.pi * (3.2 * Y + 0.4 * phase))
    field += 0.05 * rng.random(field.shape)
    return np.clip(field, 0, 1)


def token_row(ax, x, y, n, w, h, gap, fc, ec, jitter=None):
    for i in range(n):
        jx, jy = (0.0, 0.0) if jitter is None else jitter[i]
        rrect(ax, x + i * (w + gap) + jx, y + jy, w, h, fc, ec, lw=0.6, radius=0.03, z=4)


def draw_p1(ax):
    panel(ax, P1, 1)
    heading(ax, P1, 1, "Probe pairs")
    x, y, w, h = P1
    clean = (x + 0.18, y + 2.12, 2.40, 0.80)
    pert = (x + 0.18, y + 0.70, 2.40, 0.80)

    def card(box, header, header_c, sentence_c, chip_fc, chip_ec, jitter):
        rrect(ax, *box, "white", "#D5D8DE", lw=0.8, radius=0.06, z=2)
        cx, cy, cw, ch = box
        txt(ax, cx + 0.10, cy + ch - 0.15, header, size=8, color=header_c, weight="bold", ha="left")
        txt(ax, cx + cw / 2, cy + 0.40, "The sum of two odds is even.", size=7.2, color=sentence_c)
        token_row(ax, cx + 0.16, cy + 0.08, 7, 0.22, 0.15, 0.07, chip_fc, chip_ec, jitter)

    card(clean, "Clean  " + r"$E$", NAVY, INK, "#D6E6F5", NAVY, None)
    jitter = [(0.012, 0.018), (-0.01, 0.02), (0.016, -0.012), (0.0, 0.016),
              (-0.014, -0.01), (0.012, 0.008), (-0.008, 0.02)]
    card(pert, "Perturbed  " + r"$\tilde{E}_j$", CORAL, INK, "#FDE4D8", CORAL, jitter)

    mid_x = x + 0.55
    gap_y = (clean[1] + pert[1] + pert[3]) / 2
    arrow(ax, (mid_x, clean[1] - 0.03), (mid_x, pert[1] + pert[3] + 0.03), color=CORAL, lw=1.15, ms=9)
    txt(ax, mid_x + 0.16, gap_y + 0.07, r"$\varepsilon_j \sim \mathcal{N}(0,\sigma^{2}I)$",
        size=6.7, color=CORAL, ha="left")
    txt(ax, mid_x + 0.16, gap_y - 0.11, r"$\sigma = 2\times 10^{-3}$",
        size=6.7, color=MUTED, ha="left")

    txt(ax, x + w / 2, y + 0.40, r"$N=128$ matched samples", size=6.6, color=MUTED)
    txt(ax, x + w / 2, y + 0.22, r"1 clean + 127 noise, shared seed $k$", size=6.6, color=MUTED)

    return {
        "clean_r": (clean[0] + clean[2], clean[1] + 0.62),
        "pert_r": (pert[0] + pert[2], pert[1] + 0.62),
    }


def draw_p2(ax):
    panel(ax, P2, 2)
    heading(ax, P2, 2, "LLM forward")
    x, y, w, h = P2
    top = y + h
    iw, ih = 1.78, 0.34
    ix = x + 0.78
    iy = top - 0.88
    rrect(ax, ix, iy, iw, ih, "white", NAVY, lw=0.9, radius=0.05, z=3)
    txt(ax, ix + iw / 2, iy + ih / 2, "inputs_embeds", size=7.2, color=NAVY, weight="bold",
        family="DejaVu Sans Mono")

    dw, dh = 1.92, 1.55
    dx, dy = x + 0.70, iy - 0.10 - dh
    rrect(ax, dx, dy, dw, dh, "white", "#B7D7C0", lw=0.9, radius=0.06, z=2)
    labels = ["RMSNorm", "Attention", "RMSNorm", "FFN"]
    bh, gap = 0.28, 0.06
    block_h = 4 * bh + 3 * gap
    by0 = dy + (dh - block_h) / 2
    for i, lab in enumerate(labels):
        by = by0 + (3 - i) * (bh + gap)
        rrect(ax, dx + 0.16, by, dw - 0.32, bh, "#F4FBF6", "#7EAF88", lw=0.7, radius=0.04, z=3)
        txt(ax, dx + dw / 2, by + bh / 2, lab, size=7.6, color=INK)

    txt(ax, dx + dw / 2, dy - 0.16, r"one decoder block  $\times\ L$ layers", size=7, color=MUTED)
    txt(ax, dx + dw / 2, dy - 0.34, r"mean-pool to $h_\ell$, hook even4", size=6.4, color=TEAL)
    txt(ax, dx + dw / 2, dy - 0.50, "no weight read", size=6.4, color=TEAL)

    hook = (dx + dw, dy + dh * 0.55)
    ax.add_patch(Circle(hook, 0.055, fc="#2B7FBE", ec="white", lw=0.6, zorder=6))
    return {"in_l": (ix, iy + ih / 2), "in_top": (ix + iw / 2, iy + ih), "hook": hook}


def draw_p3(ax):
    panel(ax, P3, 3)
    heading(ax, P3, 3, "Differential response")
    x, y, w, h = P3

    cloud = (x + 0.22, y + 0.95, 1.72, 1.58)
    diff = (x + 2.55, y + 1.05, 1.52, 1.42)
    frame = (x + 4.55, y + 0.78, 2.05, 1.85)

    txt(ax, cloud[0] + cloud[2] / 2, cloud[1] + cloud[3] + 0.16, "Response cloud", size=7.5, color="#2B7FBE", weight="bold")
    txt(ax, diff[0] + diff[2] / 2, diff[1] + diff[3] + 0.16, r"Perturbed $-$ clean", size=7.5, color=CORAL, weight="bold")

    matrix(ax, *cloud, response_field(), "GnBu", ec="#3D7A9A")
    matrix(ax, *diff, displacement_field(), "RdBu_r", vmin=-1.15, vmax=1.15, ec="#8C5A68")

    arrow(ax, (cloud[0] + cloud[2] + 0.06, cloud[1] + cloud[3] / 2),
          (diff[0] - 0.06, diff[1] + diff[3] / 2), color=INK, lw=1.15, ms=9)
    txt(ax, (cloud[0] + cloud[2] + diff[0]) / 2, cloud[1] + cloud[3] / 2 + 0.16, r"$-\,h^{(0)}$", size=7, color=INK)

    txt(ax, cloud[0] + cloud[2] / 2, cloud[1] - 0.16, r"$H_\ell \in \mathbb{R}^{N \times m}$", size=7.2)
    txt(ax, diff[0] + diff[2] / 2, diff[1] - 0.16, r"$\Delta H_\ell$", size=7.2, color=CORAL)

    fx, fy, fw, fh = frame
    rrect(ax, fx, fy, fw, fh, "white", "#C5D7E6", lw=0.8, radius=0.05, z=2)
    _jacobian_inset(ax, fx, fy, fw, fh)
    txt(ax, fx + fw / 2, fy + fh - 0.14, r"$h^{(j)}-h^{(0)} \approx J_{x,\ell}\,\varepsilon_j$", size=6.8, color=INK)
    txt(ax, fx + fw / 2, fy + 0.14, "local input-hidden map", size=6.4, color=MUTED)

    cbar_x, cbar_y, cbar_h = fx + fw + 0.12, fy + 0.28, fh - 0.50
    grad = np.linspace(1, -1, 200).reshape(-1, 1)
    ax.imshow(grad, extent=(cbar_x, cbar_x + 0.12, cbar_y, cbar_y + cbar_h),
              origin="upper", cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", zorder=4)
    ax.add_patch(Rectangle((cbar_x, cbar_y), 0.12, cbar_h, fill=False, ec="#64748B", lw=0.5, zorder=5))
    txt(ax, cbar_x + 0.06, cbar_y + cbar_h + 0.12, "+", size=8, color=CORAL)
    txt(ax, cbar_x + 0.06, cbar_y - 0.12, "−", size=8, color="#2E5A8C")

    txt(ax, x + 3.15, y + 0.28,
        r"even4,  $K=4$ layers    ·    $L=32$ example  $\ell\in\{0,10,21,31\}$    ·    all $M$ prompts, same $\varepsilon_j$",
        size=6.7, color=MUTED)

    return {"in": (cloud[0], cloud[1] + cloud[3] * 0.72), "down": (x + w - 0.28, y + 0.55)}


def _jacobian_inset(ax, fx, fy, fw, fh):
    rng = np.random.default_rng(2)
    theta = rng.normal(size=36)
    raw = np.stack([theta, 0.22 * theta + 0.07 * rng.normal(size=36)], 1)
    ang = np.deg2rad(32)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    pts = raw @ rot.T
    cx, cy = fx + fw * 0.50, fy + fh * 0.46
    sx, sy = fw * 0.34, fh * 0.30
    scale = np.max(np.abs(pts)) + 1e-6
    pts = pts / scale
    ax.plot([cx - sx, cx + sx], [cy, cy], color="#E2E8F0", lw=0.6, zorder=3)
    ax.plot([cx, cx], [cy - sy, cy + sy], color="#E2E8F0", lw=0.6, zorder=3)
    t = np.linspace(0, 2 * np.pi, 90)
    ell = np.stack([np.cos(t), 0.28 * np.sin(t)], 1) @ rot.T
    ax.plot(cx + ell[:, 0] * sx * 0.92, cy + ell[:, 1] * sy * 0.92,
            color="#7AA2C4", lw=0.7, ls=(0, (2, 1.4)), zorder=4)
    cols = plt.cm.coolwarm(0.5 + 0.5 * pts[:, 0] / (np.max(np.abs(pts[:, 0])) + 1e-6))
    ax.scatter(cx + pts[:, 0] * sx, cy + pts[:, 1] * sy, s=11, c=cols, zorder=5, linewidths=0)
    for i in (2, 11, 19, 27):
        ax.annotate(
            "", xy=(cx + pts[i, 0] * sx, cy + pts[i, 1] * sy), xytext=(cx, cy),
            arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=0.6), zorder=4,
        )
    ax.scatter([cx], [cy], s=22, c="white", edgecolors=INK, linewidths=0.7, zorder=6)
    txt(ax, cx - 0.16, cy + 0.16, r"$h^{(0)}$", size=6.5, color=INK, ha="right")


def draw_p4(ax):
    panel(ax, P4, 4)
    heading(ax, P4, 4, "Spectral fingerprint")
    x, y, w, h = P4

    sw, sh = 1.08, 1.00
    sx, sy = x + 0.36, y + 1.38
    dx, dy = 0.055, 0.062
    for i in range(3, -1, -1):
        data = finger(18, 12, seed=8 + i, phase=0.4 * i)
        matrix(ax, sx + i * dx, sy + i * dy, sw, sh, data, "Purples", vmin=0, vmax=1, ec="#6D28D9")
    stack_cx = sx + sw / 2 + 1.5 * dx
    txt(ax, stack_cx, sy - 0.16, "Stack M prompts", size=7.0, color="#6D28D9", weight="bold")
    txt(ax, stack_cx, sy - 0.34, r"store $Z$ only, $4\times128\times 8$", size=6.3, color=MUTED)

    layers = [0, 10, 21, 31]
    lw_, lh_ = 1.78, 0.26
    lx = x + 2.55
    top_strip = y + h - 1.08
    txt(ax, lx + lw_ / 2, top_strip + lh_ + 0.16, r"Layer descriptors, shared $V$",
        size=7.2, color="#6D28D9", weight="bold")
    for i, ell in enumerate(layers):
        ly = top_strip - i * 0.40
        data = finger(8, 16, seed=20 + i, phase=0.25 * i)
        matrix(ax, lx, ly, lw_, lh_, data, "Purples", vmin=0, vmax=1, ec="#7C3AED")
        txt(ax, lx - 0.08, ly + lh_ / 2, rf"$\ell={ell}$", size=6.5, color=MUTED, ha="right")
    z_y = top_strip - 3 * 0.40 - 0.20
    txt(ax, lx + lw_ / 2, z_y, r"$Z_\ell \in \mathbb{R}^{N \times 8}$", size=7.0)
    txt(ax, lx + lw_ / 2, z_y - 0.22, r"$Z_\ell=(H_\ell-\mathbf{1}\bar{h}^{\top})\,V$", size=6.8)

    vx, vy, vw, vh = x + 5.55, y + 2.05, 1.12, 0.92
    matrix(ax, vx, vy, vw, vh, finger(14, 12, seed=4, phase=0.2), "BuPu", vmin=0, vmax=1, ec="#5B2A86")
    ax.add_patch(Rectangle((vx + 0.06, vy + vh - 0.34), vw - 0.12, 0.26,
                           fill=False, ec=CORAL, lw=1.15, zorder=6))
    txt(ax, vx + vw / 2, vy - 0.15, "SVD", size=8, color="#5B2A86", weight="bold")

    vals = np.array([1.0, 0.78, 0.62, 0.49, 0.38, 0.29, 0.21, 0.15, 0.07, 0.045, 0.03, 0.02])
    bx, by, bw, bh = x + 5.42, y + 0.42, 1.48, 0.95
    gap = bw / len(vals)
    bar_w = gap * 0.68
    for i, v in enumerate(vals):
        color = "#7C3AED" if i < 8 else "#D6D3D1"
        ax.add_patch(Rectangle((bx + i * gap, by), bar_w, bh * v, fc=color, ec="none", zorder=4))
    ax.plot([bx, bx + 8 * gap - (gap - bar_w)], [by + bh + 0.05, by + bh + 0.05], color="#7C3AED", lw=0.8, zorder=5)
    txt(ax, bx + 3.6 * gap, by + bh + 0.16, r"keep $d=8$", size=6.5, color="#6D28D9")
    txt(ax, bx + bw / 2, by - 0.14, "singular values", size=6.3, color=MUTED)

    return {"svd_top": (vx + vw / 2, vy + vh)}


def draw_p5(ax):
    panel(ax, P5, 5)
    heading(ax, P5, 5, "Model comparison")
    x, y, w, h = P5
    txt(ax, x + w / 2, y + h - 0.56, r"same probes, separate PCA, $m$ may differ",
        size=7.0, color=MUTED, style="italic")

    def model_col(cx, name, color, data, cap):
        txt(ax, cx, y + 2.62, name, size=7.6, color=color, weight="bold")
        matrix(ax, cx - 0.58, y + 1.88, 1.16, 0.60, data, "Purples", vmin=0, vmax=1, ec=color)
        txt(ax, cx, y + 1.72, cap, size=6.5, color=MUTED)

    model_col(x + 1.35, r"Source $M$", NAVY, finger(12, 10, seed=5), r"$Z_\ell \in \mathbb{R}^{N\times 8}$")
    model_col(x + 4.20, r"Suspect $\widehat{M}$", CORAL, finger(12, 10, seed=6, phase=0.8), r"$Z'_\ell \in \mathbb{R}^{N\times 8}$")

    def cloud_box(cx, cy, ww, hh, ang_deg, color, label):
        rrect(ax, cx, cy, ww, hh, "white", "#E5E7EB", lw=0.7, radius=0.04, z=2)
        rng = np.random.default_rng(int(ang_deg) + 3)
        theta = rng.normal(size=22)
        raw = np.stack([theta, 0.24 * theta + 0.06 * rng.normal(size=22)], 1)
        ang = np.deg2rad(ang_deg)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        pts = raw @ rot.T
        pts = pts / (np.max(np.abs(pts)) + 1e-6)
        mx, my = cx + ww / 2, cy + hh * 0.58
        ax.scatter(mx + pts[:, 0] * ww * 0.32, my + pts[:, 1] * hh * 0.26,
                   s=8, c=color, zorder=4, linewidths=0)
        txt(ax, cx + ww / 2, cy + 0.10, label, size=6.2, color=MUTED)

    cloud_box(x + 0.28, y + 1.02, 1.38, 0.58, 28, NAVY, r"centered $Y_\ell$")
    cloud_box(x + 4.02, y + 1.02, 1.38, 0.58, 68, CORAL, r"centered $X_\ell$")
    ax_box = (x + 2.02, y + 1.08, 1.64, 0.48)
    rrect(ax, *ax_box, "#F8E2B0", "#C48A12", lw=0.9, radius=0.05, z=3)
    txt(ax, ax_box[0] + ax_box[2] / 2, ax_box[1] + 0.31, "ALS", size=8, color="#8A5A00", weight="bold")
    txt(ax, ax_box[0] + ax_box[2] / 2, ax_box[1] + 0.13, r"$Q_\ell \in O(8),\; s_\ell$", size=6.4, color="#8A5A00")
    arrow(ax, (x + 1.68, y + 1.32), (ax_box[0] - 0.02, y + 1.32), color=NAVY, lw=1.05, ms=8)
    arrow(ax, (x + 4.00, y + 1.32), (ax_box[0] + ax_box[2] + 0.02, y + 1.32), color=CORAL, lw=1.05, ms=8)

    txt(ax, x + 2.15, y + 0.84, r"$S=\exp(-\mathrm{mean}_{\ell}(1-R_{\ell}^{2}))$", size=6.8)
    txt(ax, x + 2.15, y + 0.66, r"$\Delta_{x,k}=S(\widehat{M},M)-S(R,M)$", size=6.8)

    pill_x, pill_y, pill_w, pill_h = x + 0.28, y + 0.20, 3.30, 0.34
    rrect(ax, pill_x, pill_y, pill_w / 2, pill_h, "#F8D5D8", "#E7A8AE", lw=0.6, radius=0.04, z=3)
    rrect(ax, pill_x + pill_w / 2, pill_y, pill_w / 2, pill_h, "#D5F0E2", "#9FCBB4", lw=0.6, radius=0.04, z=3)
    ax.plot([pill_x + pill_w / 2, pill_x + pill_w / 2], [pill_y, pill_y + pill_h],
            color=INK, lw=0.8, ls=(0, (2, 1.3)), zorder=5)
    txt(ax, pill_x + pill_w / 4, pill_y + pill_h / 2, "Independent", size=6.8, color="#A33B48", weight="bold")
    txt(ax, pill_x + 3 * pill_w / 4, pill_y + pill_h / 2, "Derived", size=6.8, color=TEAL, weight="bold")
    txt(ax, x + w - 0.16, pill_y + pill_h / 2 + 0.08, r"$\Delta \geq \tau$", size=6.6, color=INK, ha="right", weight="bold")
    txt(ax, x + w - 0.16, pill_y + pill_h / 2 - 0.10, r"$\tau$ from held-out calibrator", size=5.8, color=MUTED, ha="right")


def connectors(ax, a1, a2, a3, a4):
    # Paired wires into inputs_embeds.
    entry = a2["in_l"]
    arrow(ax, a1["clean_r"], (entry[0] - 0.02, entry[1] + 0.08), color=NAVY, lw=1.25, ms=9)
    arrow(ax, a1["pert_r"], (entry[0] - 0.02, entry[1] - 0.08), color=CORAL, lw=1.25, ms=9)

    # Hidden state into the response cloud.
    hook = a2["hook"]
    dest = a3["in"]
    arrow(ax, (hook[0] + 0.08, hook[1]), (dest[0] - 0.04, dest[1]), color="#2B7FBE", lw=1.3, ms=10)

    svd = a4["svd_top"]
    start = (svd[0], P3[1] + 0.10)
    arrow(ax, start, (svd[0], svd[1] + 0.03), color="#5B2A86", lw=1.3, ms=10)
    txt(ax, svd[0] - 0.12, (start[1] + svd[1]) / 2, r"$H$", size=7.4, color="#5B2A86", ha="right")

    gutter_y = P4[1] + P4[3] * 0.55
    arrow(ax, (P4[0] - 0.02, gutter_y), (P5[0] + P5[2] + 0.02, gutter_y), color="#64748B", lw=1.7, ms=14)


def render():
    setup()
    fig = plt.figure(figsize=(FW, FH), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH)
    ax.set_axis_off()
    ax.set_aspect("equal")

    a1 = draw_p1(ax)
    a2 = draw_p2(ax)
    a3 = draw_p3(ax)
    a4 = draw_p4(ax)
    draw_p5(ax)
    connectors(ax, a1, a2, a3, a4)

    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH)
    ax.set_aspect("equal")

    png = OUT_DIR / "fig_diffip_method_flow.png"
    pdf = OUT_DIR / "fig_diffip_method_flow.pdf"
    fig.savefig(png, dpi=200, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    print(png)
    print(pdf)


if __name__ == "__main__":
    render()

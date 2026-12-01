"""Shared top-venue styling, colorblind-safe palette, geometry helpers, and verified data loaders."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Circle

ROOT = Path(__file__).resolve().parents[2]
V5_DIR = ROOT / "llm_migration_v5"
V4_DIR = ROOT / "llm_migration_v4"
V4_RES = V4_DIR / "results"
SOTA_DIR = V5_DIR / "sota_scores"
OUT_DIR = Path(__file__).resolve().parent

PDFLATEX = Path(r"D:\software\tools\CTEX\MiKTeX\miktex\bin\x64\miktex-pdflatex.exe")
PDFTOPPM = Path(r"D:\software\tools\CTEX\MiKTeX\miktex\bin\x64\pdftoppm.exe")
SCRATCH_BUILD = Path(r"C:\Users\Admin\.gemini\antigravity\brain\b7614fe7-cea6-4f8f-9eb0-164600b78ac4\scratch\tikz_build")

# Colorblind-safe top-venue academic palette (IEEE TIFS / NeurIPS / ICLR / AAAI)
PALETTE = {
    "ours": "#1B4F72",        # Deep Navy (Ours / Derived)
    "ours_mid": "#2E86AB",    # Steel Blue
    "ours_light": "#D6EAF8",  # Soft Ice Blue
    "ours_bg": "#F2F7FC",     # Container Pastel Blue

    "reef": "#1E847F",        # Deep Teal (REEF / Perturb-CKA)
    "reef_mid": "#2A9D8F",
    "reef_light": "#D1F2EB",
    "reef_bg": "#F1FAF7",

    "huref": "#D97706",       # Warm Amber (HuRef)
    "huref_light": "#FDEBD0",
    "huref_bg": "#FEF8F0",

    "awm": "#6C5B7B",         # Muted Indigo/Purple (AWM)
    "awm_light": "#EBDEF0",
    "awm_bg": "#F6F3FA",

    "neg": "#C0392B",         # Crimson / Unrelated Negative / Fail / Attack
    "neg_mid": "#E06D70",
    "neg_light": "#FADBD8",
    "neg_bg": "#FDF2F2",

    "beige": "#F5EFE6",       # Advisor TIFS GMFIP warm cream card
    "beige_edge": "#D5CBB8",

    # Advisor IEEE TIFS (GMFIP) signature schematic & plot palette
    "adv_navy": "#1B436E",
    "adv_gray": "#F3F4F6",
    "adv_cream": "#FCF0C8",
    "adv_crimson": "#C23B2B",
    "adv_blue_dot": "#3B62B5",
    "adv_pink_dot": "#F08A96",
    "adv_coral": "#E7948E",
    "adv_peach": "#F7CBAE",
    "adv_sky": "#8ABCE5",
    "adv_sage": "#A9D695",

    "ink": "#1A202C",         # Dark charcoal text
    "muted": "#4A5568",       # Secondary text / spines
    "grid": "#E2E8F0",        # Light subtle gridlines
    "pass": "#1E7E34",        # Gate pass emerald
}


def setup_publication_style(base_fontsize: float = 9.5):
    """Configure crisp serif publication rcParams with Type-42 editable PDF fonts."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Times"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize + 1.5,
        "axes.titleweight": "bold",
        "axes.labelsize": base_fontsize + 0.3,
        "axes.labelweight": "bold",
        "axes.edgecolor": PALETTE["muted"],
        "axes.linewidth": 0.9,
        "xtick.labelsize": base_fontsize - 0.8,
        "ytick.labelsize": base_fontsize - 0.8,
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "legend.fontsize": base_fontsize - 1.2,
        "legend.framealpha": 0.96,
        "legend.edgecolor": "#CBD5E1",
        "hatch.linewidth": 1.05,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def style_open_axes(ax, grid_axis: str = "y", boxed: bool = True):
    """Apply crisp IEEE TIFS / top-venue axes styling with subtle gridlines."""
    if boxed:
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("#334155")
            ax.spines[side].set_linewidth(0.75)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(PALETTE["muted"])
        ax.spines["bottom"].set_color(PALETTE["muted"])
        ax.spines["left"].set_linewidth(0.95)
        ax.spines["bottom"].set_linewidth(0.95)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.55, color="#CBD5E1", alpha=0.75, zorder=0)
    ax.set_axisbelow(True)


def compile_tikz_figure(stem: str, dpi: int = 300):
    """Compile `<stem>.tex` in OUT_DIR via miktex-pdflatex into vector PDF + crisp PNG."""
    tex_src = OUT_DIR / f"{stem}.tex"
    SCRATCH_BUILD.mkdir(parents=True, exist_ok=True)
    tex_tmp = SCRATCH_BUILD / f"{stem}.tex"
    shutil.copyfile(tex_src, tex_tmp)
    subprocess.run(
        [str(PDFLATEX), "-interaction=nonstopmode", "-halt-on-error", tex_tmp.name],
        cwd=str(SCRATCH_BUILD),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    out_pdf = OUT_DIR / f"{stem}.pdf"
    shutil.copyfile(SCRATCH_BUILD / f"{stem}.pdf", out_pdf)

    png_prefix = SCRATCH_BUILD / f"{stem}_render"
    subprocess.run(
        [str(PDFTOPPM), "-png", "-r", str(dpi), "-singlefile", str(out_pdf), str(png_prefix)],
        cwd=str(SCRATCH_BUILD),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    out_png = OUT_DIR / f"{stem}.png"
    shutil.copyfile(png_prefix.with_suffix(".png"), out_png)
    print(f"[Saved] {out_png.name} & {out_pdf.name} (from TikZ)")


def add_panel_label(ax, label: str, y_offset: float = -0.18, fontsize: float = 10.5):
    """Place centered bold panel tag e.g. '(a)' cleanly below x-axis."""
    ax.text(
        0.5, y_offset, label, transform=ax.transAxes,
        ha="center", va="top", fontsize=fontsize, fontweight="bold", color=PALETTE["ink"]
    )


def save_figure(fig: plt.Figure, stem: str, tight_pad: float = 0.08) -> tuple[Path, Path]:
    """Save figure as editable vector PDF and 300-DPI PNG inside paper_figures/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight", pad_inches=tight_pad)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=tight_pad)
    plt.close(fig)
    print(f"[Saved] {png_path.name} & {pdf_path.name}")
    return pdf_path, png_path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def draw_dashed_box(ax, x, y, w, h, facecolor, edgecolor, title="", title_pad=0.38,
                    title_size=11.0, rounding=0.35, lw=1.45, dashed=True, zorder=1):
    """Draw rounded container box inspired by GhostSpec Fig. 1 and WIFS'26 Fig. 1."""
    ls = (0, (5, 3)) if dashed else "-"
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(box)
    if title:
        ax.text(
            x + w / 2.0, y + h - title_pad, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=PALETTE["ink"], zorder=zorder + 8
        )
    return box


def draw_solid_pill(ax, cx, cy, w, h, text, facecolor="#FFFFFF", edgecolor="#2874A6",
                    textcolor="#1A202C", fontsize=8.8, fontweight="bold", rounding=0.18, lw=1.15, zorder=9):
    """Draw compact rounded pill or math card."""
    box = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize,
            fontweight=fontweight, color=textcolor, zorder=zorder + 1)
    return box


def draw_isometric_slab(ax, cx, cy, dx_l, dy_l, dx_r, dy_r, h,
                        c_top, c_left, c_right, edgecolor="#1F2937", lw=0.75, zorder=4):
    """Draw a 3D isometric slab for Transformer layer stacks (GhostSpec Fig. 1 idiom)."""
    bf = (cx, cy)
    bl = (cx - dx_l, cy + dy_l)
    br = (cx + dx_r, cy + dy_r)
    tf = (cx, cy + h)
    tl = (cx - dx_l, cy + dy_l + h)
    tr = (cx + dx_r, cy + dy_r + h)
    tb = (cx - dx_l + dx_r, cy + dy_l + dy_r + h)
    for pts, fc, dz in [
        ([bl, bf, tf, tl], c_left, 0.0),
        ([bf, br, tr, tf], c_right, 0.0),
        ([tl, tf, tr, tb], c_top, 0.1),
    ]:
        ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=edgecolor,
                             linewidth=lw, joinstyle="round", zorder=zorder + dz))


def draw_matrix_grid(ax, x0, y0, rows, cols, cell_w, cell_h, cmap_colors, seed=0,
                     outer_color="#2C3E50", lw=0.85, zorder=5):
    """Draw crisp pixelated matrix representation (GhostSpec QK^T / HuRef invariant idiom)."""
    import numpy as np
    rng = np.random.RandomState(seed)
    for r in range(rows):
        for c in range(cols):
            fc = cmap_colors[rng.randint(0, len(cmap_colors))]
            rect = plt.Rectangle(
                (x0 + c * cell_w, y0 + (rows - 1 - r) * cell_h),
                cell_w, cell_h, facecolor=fc, edgecolor="#FFFFFF", linewidth=0.35, zorder=zorder
            )
            ax.add_patch(rect)
    border = plt.Rectangle(
        (x0, y0), cols * cell_w, rows * cell_h,
        facecolor="none", edgecolor=outer_color, linewidth=lw, zorder=zorder + 0.5
    )
    ax.add_patch(border)


def draw_arrow(ax, p1, p2, color="#1B4F72", lw=1.6, ms=13, rad=0.0, ls="-", zorder=7):
    """Draw crisp vector arrow between coordinates."""
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={ms * 0.48},head_width={ms * 0.28}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)
    return arr

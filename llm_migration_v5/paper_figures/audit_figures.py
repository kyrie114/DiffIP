"""Automated IEEEtran print-scale font, overlap, and clipping auditor for Matplotlib figures."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.transforms import Bbox


@dataclass
class AuditIssue:
    kind: str
    detail: str


def _iter_visible_texts(fig: plt.Figure) -> Iterable[tuple[str, Text]]:
    """Yield (container_tag, Text) for every non-empty visible Text artist."""
    for i, t in enumerate(fig.texts):
        if t.get_visible() and t.get_text().strip():
            yield f"fig_text[{i}]", t
    for a_i, ax in enumerate(fig.axes):
        title = ax.get_title().strip()
        tag = f"ax{a_i}({title[:18]})" if title else f"ax{a_i}"
        # Collect visible children + axis titles/labels/tick labels
        seen = set()
        candidates: list[Text] = []
        for obj in (
            [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
            + list(ax.get_xticklabels())
            + list(ax.get_yticklabels())
            + list(ax.texts)
        ):
            if obj is not None and id(obj) not in seen:
                seen.add(id(obj))
                candidates.append(obj)
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for lt in leg.get_texts():
                if id(lt) not in seen:
                    seen.add(id(lt))
                    candidates.append(lt)
        for obj in candidates:
            if obj.get_visible() and obj.get_text().strip():
                yield tag, obj
    for l_i, leg in enumerate(fig.legends):
        if leg.get_visible():
            for lt in leg.get_texts():
                if lt.get_visible() and lt.get_text().strip():
                    yield f"fig_legend[{l_i}]", lt


def _bbox_overlap_area(a: Bbox, b: Bbox, pad: float = 0.0) -> float:
    ax0, ay0, ax1, ay1 = a.x0 - pad, a.y0 - pad, a.x1 + pad, a.y1 + pad
    bx0, by0, bx1, by1 = b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad
    iw = min(ax1, bx1) - max(ax0, bx0)
    ih = min(ay1, by1) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih


def audit_figure(
    fig: plt.Figure,
    name: str,
    print_width_in: float,
    min_eff_pt: float = 6.8,
    save_kw: dict | None = None,
) -> dict:
    """Audit effective printed font size, clipping, and text overlaps."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(renderer)

    # Measure tight bbox when available to reflect actual saved PDF/PNG width
    dpi = float(fig.dpi)
    tight_bbox = fig.get_tightbbox(renderer)
    pad_in = float((save_kw or {}).get("pad_inches", 0.06))
    tight_w_in = tight_bbox.width + 2.0 * pad_in if tight_bbox is not None else fig_bbox.width / dpi
    scale = print_width_in / max(tight_w_in, 1e-6)

    issues: list[AuditIssue] = []
    min_pt_seen = float("inf")
    min_pt_label = ""
    items: list[tuple[str, str, Bbox, float]] = []

    canvas_bbox = Bbox.from_extents(
        tight_bbox.x0 * dpi - 2.0,
        tight_bbox.y0 * dpi - 2.0,
        tight_bbox.x1 * dpi + 2.0,
        tight_bbox.y1 * dpi + 2.0,
    ) if tight_bbox is not None else fig_bbox

    for tag, t in _iter_visible_texts(fig):
        try:
            bb = t.get_window_extent(renderer)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        txt = t.get_text().strip().replace("\n", " ")
        eff_pt = float(t.get_fontsize()) * scale
        if eff_pt < min_pt_seen:
            min_pt_seen = eff_pt
            min_pt_label = f"{tag}: '{txt[:28]}'"
        if eff_pt < min_eff_pt:
            issues.append(AuditIssue(
                "SMALL_FONT",
                f"{tag} '{txt[:24]}' font={t.get_fontsize():.1f}pt -> eff={eff_pt:.2f}pt (<{min_eff_pt:.1f}pt)",
            ))
        # Clipping check against canvas_bbox
        if bb.x0 < canvas_bbox.x0 - 3 or bb.x1 > canvas_bbox.x1 + 3 or bb.y0 < canvas_bbox.y0 - 3 or bb.y1 > canvas_bbox.y1 + 3:
            issues.append(AuditIssue("CLIPPED", f"{tag} '{txt[:24]}' extends outside tight bbox"))
        items.append((tag, txt, bb, eff_pt))

    # Pairwise overlap check (ignore tiny sub-pixel touching; shrink boxes slightly by 1.5 px)
    for i in range(len(items)):
        tag_i, txt_i, bb_i, _ = items[i]
        for j in range(i + 1, len(items)):
            tag_j, txt_j, bb_j, _ = items[j]
            area = _bbox_overlap_area(bb_i, bb_j, pad=-1.8)
            min_area = min(bb_i.width * bb_i.height, bb_j.width * bb_j.height)
            if area > 0 and min_area > 0 and (area / min_area) > 0.08:
                issues.append(AuditIssue(
                    "OVERLAP",
                    f"[{tag_i}] '{txt_i[:20]}' overlaps [{tag_j}] '{txt_j[:20]}' ({100*area/min_area:.0f}%)",
                ))

    status = "PASS" if not issues else "WARN"
    print(
        f"[Audit:{status}] {name}: fig_w={tight_w_in:.2f}in -> print={print_width_in:.2f}in "
        f"(scale={scale:.3f}x), min_eff={min_pt_seen:.2f}pt ({min_pt_label}), issues={len(issues)}"
    )
    for iss in issues[:12]:
        print(f"   - {iss.kind}: {iss.detail}")
    return {
        "name": name,
        "fig_w_in": tight_w_in,
        "scale": scale,
        "min_eff_pt": min_pt_seen,
        "issues": issues,
        "passed": len(issues) == 0,
    }

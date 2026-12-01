"""Figure 1: End-to-End Architecture Overview compiled natively from TikZ/LaTeX source."""
from __future__ import annotations

from style_config import compile_tikz_figure


def build_fig1():
    compile_tikz_figure("fig1_method_overview", dpi=300)


if __name__ == "__main__":
    build_fig1()

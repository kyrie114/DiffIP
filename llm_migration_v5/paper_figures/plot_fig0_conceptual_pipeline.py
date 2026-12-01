"""Figure 0: Two-tier Conceptual Pipeline (IEEE TIFS GMFIP Fig. 1 aesthetic)."""
from __future__ import annotations

from style_config import compile_tikz_figure


def build_fig0():
    compile_tikz_figure("fig0_conceptual_pipeline", dpi=300)


if __name__ == "__main__":
    build_fig0()

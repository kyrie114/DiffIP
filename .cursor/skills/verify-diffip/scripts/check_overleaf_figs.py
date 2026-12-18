#!/usr/bin/env python3
"""Prove every \\includegraphics in paper_overleaf/main.tex resolves on disk.

graphicx uses \\graphicspath{{figures/}}, so each brace target is resolved under
paper_overleaf/figures/. Prints `overleaf_imgs_ok: N` and exits 1 if any file
is missing.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
TEX = REPO_ROOT / "paper_overleaf" / "main.tex"
FIG_DIR = REPO_ROOT / "paper_overleaf" / "figures"
PATTERN = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def main() -> int:
    if not TEX.is_file():
        print(f"FAIL missing {TEX}", file=sys.stderr)
        return 1
    names = PATTERN.findall(TEX.read_text(encoding="utf-8"))
    missing = [name for name in names if not (FIG_DIR / name).is_file()]
    if not names or missing:
        print(f"FAIL imgs={names} missing={missing}", file=sys.stderr)
        return 1
    print(f"overleaf_imgs_ok: {len(names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

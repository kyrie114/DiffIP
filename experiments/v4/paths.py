"""Unified path resolution for models, datasets, and cached features.

Priority order for models:
  1. DIFFIP_MODELS_DIR env var
  2. V4_MODELS env var (legacy compatibility)
  3. <repo>/data/models (if it exists)
  4. /data/lushunxin_data/models (if it exists)
  5. /data/luo_lixuan/llms (legacy shared server fallback)

Priority order for heavy data/cache dir:
  1. DIFFIP_DATA_DIR env var
  2. <repo>/data (if it exists, e.g. symlink to /data/lushunxin_data/outputs/diffip)
  3. /data/lushunxin_data/outputs/diffip (if it exists)
  4. None (fall back to legacy in-tree dirs)
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_DIR = Path(__file__).resolve().parent
PRIVATE_ROOT = Path("/data/lushunxin_data")
LEGACY_MODELS = Path("/data/luo_lixuan/llms")


def model_roots() -> list[Path]:
    """Every directory that may hold a checkpoint.

    New downloads live on the lushunxin data disk. Checkpoints already stored
    under luo_lixuan stay there. A name is resolved from the first root that
    actually contains it, so the two disks are used together.
    """
    roots: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        key = str(path)
        if key in seen or not path.exists():
            return
        roots.append(path)
        seen.add(key)

    add(PRIVATE_ROOT / "models")
    for var in ("DIFFIP_MODELS_DIR", "V4_MODELS"):
        val = os.environ.get(var, "").strip()
        if val:
            add(Path(val))
    add(ROOT / "data" / "models")
    add(LEGACY_MODELS)
    return roots


def find_model(name: str) -> Path:
    """Return the checkpoint directory for ``name`` on either data disk."""
    for root in model_roots():
        cand = root / name
        if cand.exists():
            return cand
    home = PRIVATE_ROOT / "models"
    home.mkdir(parents=True, exist_ok=True)
    return home / name


def resolve_models_dir() -> Path:
    """Preferred root for new checkpoints: the lushunxin data disk.

    Lookups of an existing name still search every root via ``find_model``.
    """
    home = PRIVATE_ROOT / "models"
    if home.exists():
        return home
    roots = model_roots()
    return roots[0] if roots else LEGACY_MODELS


def resolve_data_dir() -> Path | None:
    val = os.environ.get("DIFFIP_DATA_DIR", "").strip()
    if val:
        return Path(val)
    for cand in (ROOT / "data", PRIVATE_ROOT / "outputs" / "diffip"):
        if cand.exists():
            return cand
    return None


def resolve_tqa_csv() -> Path:
    data_dir = resolve_data_dir()
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.append(data_dir / "datasets" / "TruthfulQA.csv")
    candidates.extend([
        PRIVATE_ROOT / "datasets" / "TruthfulQA.csv",
        V4_DIR / "datasets" / "TruthfulQA.csv",
        ROOT / "dataset" / "TruthfulQA.csv",
    ])
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[-1]


def extra_feat_dirs(kind: str) -> list[Path]:
    """Return prioritized feature directories under data_dir for `kind` (e.g. 'v5', 'v4', 'v6')."""
    data_dir = resolve_data_dir()
    if data_dir is None:
        return []
    return [data_dir / f"feats_{kind}", data_dir / f"feats_{kind}_all"]

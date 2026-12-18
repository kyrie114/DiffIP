"""Extract missing probe features through the frozen v6 pipeline (no scoring, no report writes).

Runs ``llm_migration_v6.pilot_gl_equiv.extract_model_variants`` for the requested
keys only, so ``results/pilot_summary.json`` and ``pilot_report.md`` snapshots
stay untouched.  Use the CUDA-enabled env, e.g.:

  /home/lushunxin/miniconda3/envs/comfy/bin/python extract_missing.py
  /home/lushunxin/miniconda3/envs/comfy/bin/python extract_missing.py --keys M7_llama3_8b
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

H = Path(__file__).resolve().parent
ROOT = H.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/v6"))
sys.path.insert(0, str(ROOT / "experiments/v4"))

import torch  # noqa: E402

from pilot_gl_equiv import (  # noqa: E402
    DEFAULT_VARIANTS,
    FEATS_DIR,
    PILOT_SPECS,
    extract_model_variants,
)

DEFAULT_KEYS = ["M7_llama3_8b", "M8_mpt_7b", "M9_internlm2_7b"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract missing v6 probe features")
    ap.add_argument("--keys", nargs="+", default=DEFAULT_KEYS, choices=sorted(PILOT_SPECS))
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk", type=int, default=64)
    args = ap.parse_args()

    device = torch.device(args.device)
    print(f"[extract] device={device} feats_dir={FEATS_DIR}", flush=True)
    for key in args.keys:
        pending = [
            v
            for v in args.variants
            if not (FEATS_DIR / v / f"{key}.npz").exists()
        ]
        print(f"[extract] {key}: pending {pending}", flush=True)
        extract_model_variants(key, args.variants, device, args.chunk)
    print("[extract] all done", flush=True)


if __name__ == "__main__":
    main()

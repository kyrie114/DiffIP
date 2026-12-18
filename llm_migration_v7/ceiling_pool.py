"""Pool-composition check for the close-ceiling test.

Two rules, same block residuals, no similarity cutoff:

- ceiling: suspect FVU is smaller than Llama-1 on both views (the decision rule)
- far-only: suspect FVU is smaller than the best of the other far models

far-only is the pool that leaves Llama-1 out. It is scored here so the report
can say when that pool calls Llama-1 derived.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))

from ceiling_test import (  # noqa: E402
    ALPHA,
    CEILING,
    FAR,
    POS,
    VIEWS,
    block_fvu,
    compare_tighter,
    view_pass,
)

VARIANTS = ["tok_raw_0.05", "brd_raw_0.05"]
KEYS = POS + [CEILING] + FAR


def quantiles(values: np.ndarray) -> dict:
    flat = np.asarray(values, dtype=np.float64).ravel()
    qs = np.quantile(flat, [0.0, 0.5, 1.0])
    return {"min": float(qs[0]), "median": float(qs[1]), "max": float(qs[2])}


def main() -> None:
    payload = {"alpha": ALPHA, "variants": {}}
    for variant in VARIANTS:
        print(f"[pool] {variant}", flush=True)
        fvu = {view: {key: block_fvu(variant, key, view) for key in KEYS} for view in VIEWS}
        rows = []
        for key in KEYS:
            far_alts = [k for k in FAR if k != key]
            views = {}
            for view in VIEWS:
                best_far = np.min(np.stack([fvu[view][k] for k in far_alts], axis=0), axis=0)
                far_only = compare_tighter(fvu[view][key], best_far)
                ceiling = None
                if key != CEILING:
                    ceiling = compare_tighter(fvu[view][key], fvu[view][CEILING])
                views[view] = {
                    "fvu": quantiles(fvu[view][key]),
                    "far_only": far_only,
                    "versus_ceiling": ceiling,
                }
            if key == CEILING:
                far_call = (
                    "derived"
                    if all(view_pass(views[v]["far_only"]) for v in VIEWS)
                    else "not_derived"
                )
                ceiling_call = "is_ceiling"
            else:
                far_call = (
                    "derived"
                    if all(view_pass(views[v]["far_only"]) for v in VIEWS)
                    else "not_derived"
                )
                ceiling_call = (
                    "derived"
                    if all(view_pass(views[v]["versus_ceiling"]) for v in VIEWS)
                    else "not_derived"
                )
            rows.append({
                "suspect": key,
                "far_only_verdict": far_call,
                "ceiling_verdict": ceiling_call,
                "views": views,
            })
            std = views["std"]["fvu"]
            print(
                f"  {key:18} fvu={std['min']:.3f}/{std['median']:.3f}/{std['max']:.3f} "
                f"far_only={far_call:12} ceiling={ceiling_call}",
                flush=True,
            )
        payload["variants"][variant] = {"pairs": rows}
    out = H / "results" / "ceiling_pool.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[pool] wrote {out}", flush=True)


if __name__ == "__main__":
    main()

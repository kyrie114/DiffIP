"""New decision on the cached 0-1 scores. Does not refit features.

S = exp(-mean layer FVU) from the existing projection cache. The jury rule
is ``jury_view_call`` / ``jury_verdict``. Detection is not rerun.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent.parent / "src"))
sys.path.insert(0, str(H))

from ceiling_test import VIEWS, block_fvu  # noqa: E402
from llmip.stats.eapt import jury_verdict, jury_view_call  # noqa: E402

CLOSE = "M5_llama1_7b"
FAR = ("M6_qwen2_5_7b", "M7_llama3_8b", "M8_mpt_7b")
ORDER = (
    "M1_chat",
    "M2_chinese",
    "M3_codellama",
    "M4_sheared_2_7b",
    CLOSE,
    *FAR,
)
SEEDS = {"std": 2026, "corr": 2027}
VARIANTS = (
    "brd_raw_0.02",
    "brd_raw_0.05",
    "brd_raw_0.10",
    "brd_white_0.05",
    "tok_raw_0.05",
)


def attending(suspect: str, present: set[str]) -> tuple[tuple[str, ...], bool]:
    names: list[str] = []
    close_present = suspect != CLOSE and CLOSE in present
    if close_present:
        names.append(CLOSE)
    for name in FAR:
        if name != suspect and name in present:
            names.append(name)
    return tuple(names), close_present


def scores_for(variant: str) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for view in VIEWS:
        out[view] = {}
        for key in ORDER:
            fvu = block_fvu(variant, key, view)
            out[view][key] = np.exp(-fvu).ravel()
    return out


def main() -> None:
    payload = {"rule": "jury label permutation on cached S", "variants": {}}
    for variant in VARIANTS:
        print(f"[jury] {variant}", flush=True)
        cached = scores_for(variant)
        present = set(ORDER)
        rows = []
        for suspect in ORDER:
            jury, close_present = attending(suspect, present)
            views = []
            for view in VIEWS:
                matrix = np.vstack(
                    [cached[view][suspect], *[cached[view][name] for name in jury]]
                )
                views.append(
                    jury_view_call(
                        matrix,
                        close_present=close_present,
                        rng_seed=SEEDS[view],
                        jury=jury,
                    )
                )
            decision = jury_verdict(tuple(views))
            mean_s = float(cached["std"][suspect].mean())
            rows.append(
                {
                    "suspect": suspect,
                    "mean_s_std": mean_s,
                    "jury": list(jury),
                    "close_present": close_present,
                    "t_std": views[0].t,
                    "p_std": views[0].p,
                    "t_corr": views[1].t,
                    "p_corr": views[1].p,
                    "verdict": decision.verdict,
                }
            )
            print(
                f"  {suspect:18} S={mean_s:.3f} "
                f"T={views[0].t:+.3f}/{views[1].t:+.3f} "
                f"p={views[0].p:.3g}/{views[1].p:.3g} {decision.verdict}",
                flush=True,
            )
        payload["variants"][variant] = rows
    dest = H / "results" / "jury_cached_s.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[jury] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prompt-budget ablation for open-set FPR.

Uses frozen 32 x 3 raw-S grids. For each |D| in {4, 8, 16, 24, 32}:
  - take the first |D| prompts (nested prefix of the registered 32-prompt corpus)
  - recalibrate max1 tau on seed 0
  - evaluate held-out FPR on seeds 1 and 2

Reports both the 20-direction core pool and the 15-family 210-direction pool.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent.parent
ROOT = H.parent.parent
sys.path.insert(0, str(H / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/v4"))
sys.path.insert(0, str(ROOT / "experiments/v4/scripts"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import exp_usable_pool as U  # noqa: E402

OUT = H / "sota_scores" / "exp_prompt_budget_result.json"
BUDGETS = (4, 8, 16, 24, 32)


def load_grids() -> dict[str, np.ndarray]:
    grids: dict[str, np.ndarray] = {}
    for name, path in {**U.STORED_UNREL, **U.STRONG, **U.SFT}.items():
        grids[name] = U._from_rows(path)
    grids["derivative_cn"] = U._from_rows(U.REPORT["derivative_cn"][1])
    for name in ["neg_openllama_7b", *U.NEW_UNREL, *U.REPORT]:
        cached = U._load_sim(name)
        if cached is not None:
            grids[name] = cached
    missing = [k for k in [*U.STORED_UNREL, "neg_openllama_7b", *U.NEW_UNREL, *U.STRONG, *U.SFT] if k not in grids]
    if missing:
        U._ensure_scored(grids)
        missing = [k for k in [*U.STORED_UNREL, "neg_openllama_7b", *U.NEW_UNREL, *U.STRONG, *U.SFT] if k not in grids]
        if missing:
            raise SystemExit(f"missing similarity grids: {missing}")
    return grids


def eval_pool(grids, unrelated, n_prompt: int) -> dict:
    fprs = []
    n_pass = 0
    n_dir = 0
    failed = []
    for anchor in unrelated:
        for test in unrelated:
            if anchor == test:
                continue
            n_dir += 1
            cal = grids[test][:n_prompt, 0] - grids[anchor][:n_prompt, 0]
            tau = float(cal.max())
            held = []
            ok = True
            for seed in (1, 2):
                strong = np.concatenate(
                    [grids[name][:n_prompt, seed] - grids[anchor][:n_prompt, seed] for name in U.STRONG]
                )
                sft = np.concatenate(
                    [grids[name][:n_prompt, seed] - grids[anchor][:n_prompt, seed] for name in U.SFT]
                )
                neg = grids[test][:n_prompt, seed] - grids[anchor][:n_prompt, seed]
                row = {
                    "strong_tpr": float((strong >= tau).mean()),
                    "sft_tpr": float((sft >= tau).mean()),
                    "fpr": float((neg >= tau).mean()),
                }
                held.append(row)
                fprs.append(row["fpr"])
                if not (
                    row["strong_tpr"] >= U.TPR_MIN
                    and row["sft_tpr"] >= U.TPR_MIN
                    and row["fpr"] <= U.FPR_MAX
                ):
                    ok = False
            if ok:
                n_pass += 1
            else:
                failed.append(f"{anchor}->{test}")
    return {
        "n_prompt": n_prompt,
        "n_directions": n_dir,
        "n_pass": n_pass,
        "n_failed": n_dir - n_pass,
        "mean_held_fpr": float(np.mean(fprs)),
        "failed": failed,
    }


def main() -> None:
    grids = load_grids()
    core = [k for k in U.STORED_UNREL]
    full = [k for k in [*U.STORED_UNREL, "neg_openllama_7b", *U.NEW_UNREL] if k in grids]
    result = {
        "rule": "max1",
        "score": "raw_S",
        "prompt_selection": "prefix of the registered 32-prompt corpus",
        "core_unrelated": core,
        "full_unrelated": full,
        "core_20": [eval_pool(grids, core, d) for d in BUDGETS],
        "full_210": [eval_pool(grids, full, d) for d in BUDGETS],
    }
    # 90 ordered pairs among the 10 models that remain after dropping the 5 core negatives
    extra = [k for k in full if k not in core]
    if len(extra) == 10:
        result["extra_90"] = [eval_pool(grids, extra, d) for d in BUDGETS]
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    for key in ("core_20", "full_210", "extra_90"):
        if key not in result:
            continue
        print(key)
        for row in result[key]:
            print(
                f"  |D|={row['n_prompt']:2d}  pass {row['n_pass']}/{row['n_directions']}  "
                f"mean FPR {row['mean_held_fpr']:.4f}"
            )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

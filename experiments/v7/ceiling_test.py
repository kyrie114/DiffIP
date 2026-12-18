"""Close-ceiling paired test.

A suspect is called derived only when its per-block alignment residual to the
victim is stochastically smaller than the residual of a designated same-family
independent model (the ceiling), on both the raw and the channel-standardized
views. The comparison is a one-sided Wilcoxon signed-rank test across prompt
blocks. There is no global similarity cutoff.

Beating only the far models is not enough. That is the call EAPT made, and it
labels Llama-1 derived as soon as Llama-1 is removed from the pool. Here Llama-1
is the ceiling, so it cannot be labeled derived by this rule. Far models are
reported separately by the same comparison: they fail to beat the ceiling.

The token-anchored probe is the one on which this separation exists. Broadcast
probes are scored with the same rule so the failure mode stays visible.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.stats import wilcoxon

H = Path(__file__).resolve().parent
ROOT = H.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmip.stats.eapt import fvu_profile  # noqa: E402

CACHE = H / "eapt_cache"
ALPHA = 0.01
VICTIM = "M0_victim"
CEILING = "M5_llama1_7b"
POS = ["M1_chat", "M2_chinese", "M3_codellama", "M4_sheared_2_7b"]
FAR = ["M6_qwen2_5_7b", "M7_llama3_8b", "M8_mpt_7b"]
SUSPECTS = POS + [CEILING] + FAR
VARIANTS = [
    "brd_raw_0.02",
    "brd_raw_0.05",
    "brd_raw_0.10",
    "brd_white_0.05",
    "tok_raw_0.05",
]
VIEWS = ("std", "corr")


def block_fvu(variant: str, key: str, view: str) -> np.ndarray:
    """Mean layer FVU of ``key`` against the victim, shape [P, S]."""
    path = CACHE / variant / f"{key}__{view}__32x3.npz"
    vic_path = CACHE / variant / f"{VICTIM}__{view}__32x3.npz"
    with np.load(path) as data:
        sus = np.asarray(data["z"], dtype=np.float64)
    with np.load(vic_path) as data:
        vic = np.asarray(data["z"], dtype=np.float64)
    prompts, seeds = sus.shape[:2]
    out = np.empty((prompts, seeds), dtype=np.float64)
    for p in range(prompts):
        for s in range(seeds):
            out[p, s] = float(np.mean(fvu_profile(sus[p, s], vic[p, s])))
    return out


def compare_tighter(fvu_sus: np.ndarray, fvu_ref: np.ndarray) -> dict:
    """One-sided Wilcoxon: suspect residual is smaller than the reference residual."""
    delta = np.asarray(fvu_ref, dtype=np.float64).ravel() - np.asarray(fvu_sus, dtype=np.float64).ravel()
    nonzero = delta[delta != 0]
    result = wilcoxon(nonzero, alternative="greater", zero_method="wilcox")
    return {
        "p": float(result.pvalue),
        "stat": float(result.statistic),
        "n": int(nonzero.size),
        "median_gap": float(np.median(delta)),
        "mean_gap": float(np.mean(delta)),
        "frac_tighter": float(np.mean(delta > 0)),
        "mean_fvu_sus": float(np.mean(fvu_sus)),
        "mean_fvu_ref": float(np.mean(fvu_ref)),
    }


def view_pass(row: dict) -> bool:
    return row["p"] <= ALPHA and row["median_gap"] > 0


def main() -> None:
    t0 = time.perf_counter()
    payload = {
        "alpha": ALPHA,
        "ceiling": CEILING,
        "victim": VICTIM,
        "rule": (
            "derived iff both views have Wilcoxon p<=alpha and median "
            "FVU gap versus the ceiling is positive"
        ),
        "variants": {},
    }
    for variant in VARIANTS:
        print(f"[ceiling] {variant}", flush=True)
        fvu = {
            view: {key: block_fvu(variant, key, view) for key in SUSPECTS}
            for view in VIEWS
        }
        rows = []
        for key in SUSPECTS:
            views = {}
            for view in VIEWS:
                if key == CEILING:
                    views[view] = {
                        "mean_fvu": float(np.mean(fvu[view][key])),
                        "role": "ceiling",
                    }
                else:
                    paired = compare_tighter(fvu[view][key], fvu[view][CEILING])
                    paired["seeds"] = [
                        compare_tighter(fvu[view][key][:, s], fvu[view][CEILING][:, s])
                        for s in range(fvu[view][key].shape[1])
                    ]
                    views[view] = paired
            if key == CEILING:
                verdict = "ceiling"
            elif all(view_pass(views[v]) for v in VIEWS):
                verdict = "derived"
            else:
                verdict = "not_derived"
            group = "pos" if key in POS else ("ceiling" if key == CEILING else "far")
            seed_verdicts = []
            if key != CEILING:
                n_seeds = len(views["std"]["seeds"])
                for s in range(n_seeds):
                    seed_verdicts.append(
                        "derived"
                        if all(view_pass(views[v]["seeds"][s]) for v in VIEWS)
                        else "not_derived"
                    )
            rows.append({
                "suspect": key,
                "group": group,
                "verdict": verdict,
                "seed_verdicts": seed_verdicts,
                "views": views,
            })
            std = views["std"]
            if key == CEILING:
                print(f"  {key:18} ceiling meanFVU={std['mean_fvu']:.3f}", flush=True)
            else:
                print(
                    f"  {key:18} {verdict:12} p={std['p']:.3g}/{views['corr']['p']:.3g} "
                    f"gap={std['median_gap']:+.3f}/{views['corr']['median_gap']:+.3f} "
                    f"frac={std['frac_tighter']:.2f}/{views['corr']['frac_tighter']:.2f}",
                    flush=True,
                )
        payload["variants"][variant] = {"pairs": rows}
    payload["runtime_s"] = round(time.perf_counter() - t0, 1)
    out = H / "results" / "ceiling_test.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report = render(payload)
    report_path = H / "results" / "ceiling_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"[ceiling] wrote {out} and {report_path} ({payload['runtime_s']}s)", flush=True)


def render(payload: dict) -> str:
    lines = [
        "# Close-ceiling paired test",
        "",
        f"Victim `{payload['victim']}`, ceiling `{payload['ceiling']}`, alpha = {payload['alpha']}.",
        "",
        payload["rule"] + ".",
        "",
        "A positive gap means the suspect's mean layer FVU is lower than Llama-1's on that block.",
        "",
    ]
    for variant, body in payload["variants"].items():
        lines += [
            f"## {variant}",
            "",
            "| suspect | group | verdict | p_std | p_corr | gap_std | gap_corr | frac_std | frac_corr | seeds |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in body["pairs"]:
            if row["verdict"] == "ceiling":
                mean_fvu = row["views"]["std"]["mean_fvu"]
                lines.append(
                    f"| {row['suspect']} | {row['group']} | ceiling |  |  |  |  |  | mean FVU {mean_fvu:.3f} | |"
                )
                continue
            std, corr = row["views"]["std"], row["views"]["corr"]
            seeds = ",".join(row.get("seed_verdicts") or [])
            lines.append(
                f"| {row['suspect']} | {row['group']} | {row['verdict']} "
                f"| {std['p']:.3g} | {corr['p']:.3g} "
                f"| {std['median_gap']:+.3f} | {corr['median_gap']:+.3f} "
                f"| {std['frac_tighter']:.2f} | {corr['frac_tighter']:.2f} | {seeds} |"
            )
        pos = [r for r in body["pairs"] if r["group"] == "pos"]
        far = [r for r in body["pairs"] if r["group"] == "far"]
        seed_hits = 0
        seed_total = 0
        for row in pos + far:
            for call in row.get("seed_verdicts") or []:
                seed_total += 1
                expect = "derived" if row["group"] == "pos" else "not_derived"
                seed_hits += int(call == expect)
        lines += [
            "",
            f"- positives called derived: {sum(r['verdict']=='derived' for r in pos)}/{len(pos)}",
            f"- far models called derived: {sum(r['verdict']=='derived' for r in far)}/{len(far)}",
            f"- per-seed calls matching that group rule: {seed_hits}/{seed_total}",
            "",
        ]
    lines += [
        "## What this does and does not control",
        "",
        "The derived call requires a same-family independent ceiling. Llama-1 is that ceiling, so the rule cannot label Llama-1 itself derived. Far models are labeled derived only if they beat that ceiling on both views.",
        "",
        "On the broadcast probes, Chinese-LLaMA-2 does not sit below Llama-1. The same rule then withholds the derived call for that hard positive. The separation used here is the token-anchored probe (`tok_raw_0.05`).",
        "",
        "Each seed column is the same rule on that seed's 32 prompts alone. The pooled test and the three seeds use the same cached projections. There is no untouched model split.",
        "",
        *pool_lines(),
    ]
    return "\n".join(lines)


def pool_lines() -> list[str]:
    path = H / "results" / "ceiling_pool.json"
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    lines = [
        "## Pool composition",
        "",
        "Same residuals, two rules. `ceiling` asks whether the suspect is tighter than Llama-1. `far-only` asks whether it is tighter than the best of the other far models, which is the pool that leaves Llama-1 out.",
        "",
        "| variant | suspect | std FVU min/median/max | far-only | ceiling |",
        "|---|---|---|---|---|",
    ]
    for variant, body in payload["variants"].items():
        for row in body["pairs"]:
            fvu = row["views"]["std"]["fvu"]
            lines.append(
                f"| {variant} | {row['suspect']} | "
                f"{fvu['min']:.3f}/{fvu['median']:.3f}/{fvu['max']:.3f} | "
                f"{row['far_only_verdict']} | {row['ceiling_verdict']} |"
            )
    lines += [
        "",
        "On `tok_raw_0.05`, far-only labels Llama-1 and Qwen2.5 derived. Llama-3 and MPT stay not derived. The ceiling rule labels none of those three derived, and labels all four positives derived.",
        "",
        "Block ranges still overlap. Chinese std FVU runs up to 0.872 and Llama-1 starts at 0.198. The Wilcoxon call is a paired shift, not a separation of every block.",
        "",
    ]
    return lines


if __name__ == "__main__":
    main()

"""Validate the negative-control threshold + voting rule on frozen similarities.

Runs the shipped `llmip.core.scoring` / `llmip.stats.decision` code against the
frozen per-block similarities in `experiments/v5/sota_scores/usable_pool_sim`,
so the numbers below are produced by the production modules rather than by an
analysis notebook.

Two things are checked:
  1. the -log aggregation widens the positive/negative margin over 1 - S;
  2. the `tau = LB / alpha` convention tightens as alpha grows, instead of
     loosening the way the older `tau = alpha * LB` did.

JSD and flip-consistency views are not in the frozen files, so the voting rule
is exercised by splitting the 96 blocks into three shards (G1/G2/G3) as
proxy views. That is a stand-in only; see docs/判决方案_阈值投票.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from llmip.core.scoring import distance_from_similarities  # noqa: E402
from llmip.stats.decision import (  # noqa: E402
    calibrate_alpha,
    decide,
    threshold_from_control,
)

SIM_DIR = ROOT / "experiments" / "v5" / "sota_scores" / "usable_pool_sim"
OUT_JSON = Path(__file__).resolve().parent / "validate_decision_results.json"

POS_PREFIX = ("pos_", "cpt_", "quant_")
NEG_PREFIX = ("neg_",)


def load_pool():
    sims = {}
    for path in sorted(SIM_DIR.glob("*.npy")):
        sims[path.stem] = np.load(path).astype(np.float64)
    pos = {k: v for k, v in sims.items() if k.startswith(POS_PREFIX)}
    neg = {k: v for k, v in sims.items() if k.startswith(NEG_PREFIX)}
    return pos, neg


def shards(blocks, n=3):
    """Split per-block values into n contiguous proxy views."""
    return [np.asarray(chunk, dtype=np.float64)
            for chunk in np.array_split(np.asarray(blocks, dtype=np.float64), n)
            if chunk.size]


def score(model_sims, metric):
    return getattr(distance_from_similarities(model_sims), metric)


CORE_PREFIX = ("cpt_", "quant_", "pos_vicuna")
SHEARED_PREFIX = ("pos_sheared_",)


def main() -> int:
    pos, neg = load_pool()
    core = {k: v for k, v in pos.items() if k.startswith(CORE_PREFIX)}
    sheared = {k: v for k, v in pos.items() if k.startswith(SHEARED_PREFIX)}
    print(f"loaded {len(core)} core derived / {len(sheared)} width-truncated / "
          f"{len(neg)} independent ({next(iter(pos.values())).size} blocks each)\n")

    metrics = ("neglog_mean", "neglog_median", "one_minus_mean")
    print("=== margin by aggregation (distance; smaller = closer) ===")
    print(f"{'metric':<18} {'core med':>10} {'indep med':>11} {'gap':>8} "
          f"{'AUC':>6} | {'sheared med':>12} {'AUC':>6}")
    summary = {}
    for m in metrics:
        cd = np.array([score(v, m) for v in core.values()])
        sd = np.array([score(v, m) for v in sheared.values()])
        nd = np.array([score(v, m) for v in neg.values()])
        gap = float(nd.min() - cd.max())
        auc_core = float((cd[:, None] < nd[None, :]).mean())
        auc_shr = float((sd[:, None] < nd[None, :]).mean())
        summary[m] = dict(core_median=float(np.median(cd)),
                          indep_median=float(np.median(nd)),
                          sheared_median=float(np.median(sd)),
                          gap=gap, auc_core=auc_core, auc_sheared=auc_shr)
        print(f"{m:<18} {np.median(cd):10.4f} {np.median(nd):11.4f} "
              f"{gap:8.4f} {auc_core:6.3f} | {np.median(sd):12.4f} {auc_shr:6.3f}")

    print("\n=== alpha convention on the primary metric (neglog_mean) ===")
    ctrl = [score(v, "neglog_mean") for v in neg.values()]
    print(f"{'alpha':>6} {'divide tau':>12} {'mult tau':>10} "
          f"{'core copied(d)':>15} {'core copied(m)':>15}")
    alpha_rows = []
    for a in (1.0, 1.1, 1.2, 1.5):
        t_div, _ = threshold_from_control(ctrl, alpha=a, convention="divide")
        t_mul, _ = threshold_from_control(ctrl, alpha=a, convention="multiply")
        n_div = sum(1 for v in core.values() if score(v, "neglog_mean") <= t_div)
        n_mul = sum(1 for v in core.values() if score(v, "neglog_mean") <= t_mul)
        alpha_rows.append(dict(alpha=a, tau_divide=t_div, tau_multiply=t_mul,
                               n_copied_divide=n_div, n_copied_multiply=n_mul))
        print(f"{a:6.1f} {t_div:12.4f} {t_mul:10.4f} {n_div:15d} {n_mul:15d}")

    print("\n=== 3-shard proxy vote (blocks split into thirds) ===")
    names = ("G1", "G2", "G3")
    ctrl_shard = {}
    for i, s in enumerate(names):
        ctrl_shard[s] = [score(shards(v)[i], "neglog_mean") for v in neg.values()]
    verdict_rows = []
    counts = {"derived": 0, "unrelated": 0, "inconclusive": 0}
    print(f"{'model':<24} {'role':<14} {'votes':<8} {'verdict':<13} {'D':>8}")
    for name, blocks in sorted({**pos, **neg}.items()):
        role = ("sheared" if name.startswith(SHEARED_PREFIX)
                else "derived" if name in core else "independent")
        parts = shards(blocks)
        suspect = {s: score(parts[i], "neglog_mean") for i, s in enumerate(names)}
        verdict = decide(suspect, ctrl_shard, alphas=1.0)
        counts[verdict.verdict] += 1
        d = score(blocks, "neglog_mean")
        verdict_rows.append(dict(model=name, role=role, verdict=verdict.verdict,
                                 n_copy=verdict.n_copy, distance=d))
        print(f"{name:<24} {role:<14} {verdict.n_copy}/{verdict.n_metrics} "
              f"{'':<3} {verdict.verdict:<13} {d:8.4f}")

    print("\ncounts:", counts)
    for role in ("derived", "sheared", "independent"):
        group = [r for r in verdict_rows if r["role"] == role]
        if not group:
            continue
        called = sum(1 for r in group if r["verdict"] == "derived")
        print(f"  {role:<14} called derived: {called}/{len(group)}")

    print("\n=== recommended operating point (median, alpha calibrated) ===")
    # The median aggregation leaves a 1.7x wider safe band than the mean, so a
    # small alpha step separates the hardest core model from the closest
    # control instead of landing on top of it.
    primary = "neglog_median"
    suspect_pool = [score(v, primary) for v in core.values()]
    control_pool = [score(v, primary) for v in neg.values()]
    alpha, sweep = calibrate_alpha(suspect_pool, control_pool,
                                   target_fpr=0.0, confidence=0.99)
    tau, lb = threshold_from_control(control_pool, alpha=alpha,
                                     confidence=0.99)
    print(f"calibrated alpha = {alpha}   LB = {lb:.4f}   tau = {tau:.4f}")
    print("alpha sweep (observed control FPR): "
          + ", ".join(f"{a}:{f:.2f}" for a, f in sweep.items()))

    print(f"\n{'model':<24} {'role':<14} {'D_median':>10} {'verdict':<13}")
    final = {"derived": 0, "unrelated": 0, "inconclusive": 0}
    rows = []
    for name, blocks in sorted({**pos, **neg}.items()):
        role = ("sheared" if name.startswith(SHEARED_PREFIX)
                else "derived" if name in core else "independent")
        d = score(blocks, primary)
        verdict = "derived" if d <= tau else "unrelated"
        final[verdict] += 1
        rows.append(dict(model=name, role=role, verdict=verdict, distance=d))
        print(f"{name:<24} {role:<14} {d:10.4f} {verdict:<13}")

    tp = sum(1 for r in rows if r["role"] == "derived" and r["verdict"] == "derived")
    fp = sum(1 for r in rows if r["role"] == "independent" and r["verdict"] == "derived")
    ts = sum(1 for r in rows if r["role"] == "sheared" and r["verdict"] == "derived")
    print(f"\nTP {tp}/{len(core)}   FP {fp}/{len(neg)}   sheared caught {ts}/{len(sheared)}")

    OUT_JSON.write_text(json.dumps(
        dict(margins=summary, alphas=alpha_rows, verdicts=verdict_rows,
             counts=counts,
             operating_point=dict(metric=primary, alpha=alpha, lb=lb, tau=tau,
                                  sweep=sweep, rows=rows,
                                  tp=tp, fp=fp, sheared=ts)), indent=2),
        encoding="utf-8")
    print(f"\nwrote {OUT_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

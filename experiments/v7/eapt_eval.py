"""EAPT Stage-A experiment driver: label-exchangeability verdicts on cached features.

For every (suspect, victim) pair the driver scores the suspect against the
victim and against a reference pool of unrelated models, then runs the
label-exchangeability permutation test (H0: the suspect is just another member
of the pool).  The legacy tau-rule verdict is reported alongside as a baseline
column, and a small row-correspondence permutation run serves as the
probe-validity diagnostic (null mean should sit at the Causal_shuffle floor).

Usage:
  python eapt_eval.py --variant brd_raw_0.05 --B 999
  python eapt_eval.py --variant brd_raw_0.05 --B 199 --prompts 4 --seeds 2   # smoke
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from llmip.stats.eapt import (  # noqa: E402
    channel_standardize,
    evidence_tensor,
    fvu_profile,
    iut_verdict,
    pca_project_full,
    per_anchor_label_perm_test,
    perm_test_block,
)

VICTIM = "M0_victim"
POS_KEYS = ["M1_chat", "M2_chinese", "M3_codellama", "M4_sheared_2_7b"]
NEG_KEYS = [
    "M5_llama1_7b",
    "M6_qwen2_5_7b",
    "M7_llama3_8b",
    "M8_mpt_7b",
    # M9_internlm2_7b excluded: custom modeling diverges to NaN in bf16 under
    # transformers 5.20 / torch 2.14 (deterministic from ~L19), features unusable.
]
D = 8
TAU_PASS_FRACTION = 0.90
FLOOR_SCORE = 0.374  # Causal_shuffle floor from v6, sanity anchor for row-perm null
ROW_DIAG_BLOCKS = 4
ROW_DIAG_B = 199


def default_feats_dir() -> Path:
    try:
        sys.path.insert(0, str(ROOT / "experiments/v4"))
        from paths import resolve_data_dir  # noqa: E402

        return resolve_data_dir() / "feats_v6"
    except Exception:
        return ROOT / "experiments/v6" / "feats_pilot"


def load_feats(feats_dir: Path, variant: str, key: str) -> np.ndarray:
    path = feats_dir / variant / f"{key}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        return np.asarray(data["pert"], dtype=np.float64)


# Stage-A only. A REEF roster clears this so absent models are not invented.
EXTRA_NEG_PAIRS = [("M5_llama1_7b", "M6_qwen2_5_7b")]


def apply_roster(name: str) -> None:
    """Point the suspect and unrelated lists at a local roster file."""
    global VICTIM, POS_KEYS, NEG_KEYS, EXTRA_NEG_PAIRS
    if name in ("stage-a", "default"):
        return
    if name != "reef-local":
        raise SystemExit(f"unknown roster {name}")
    roster = json.loads((H / "reef_local_roster.json").read_text(encoding="utf-8"))
    VICTIM = roster["victim"][0]["key"]
    POS_KEYS = [row["key"] for row in roster["suspects"]]
    NEG_KEYS = [row["key"] for row in (*roster["unrelated"], *roster["special"])]
    EXTRA_NEG_PAIRS = []


def pair_specs() -> list[tuple[str, str, str]]:
    """(suspect, victim, label) matrix for Stage A."""
    pairs = [(k, VICTIM, "pos") for k in POS_KEYS]
    pairs += [(k, VICTIM, "neg") for k in NEG_KEYS]
    pairs += [(sus, vic, "neg") for sus, vic in EXTRA_NEG_PAIRS]
    return pairs


def ref_keys_for(sus_key: str, vic_key: str) -> list[str]:
    """Reference pool: known-unrelated models, excluding the suspect and victim."""
    return [k for k in (*NEG_KEYS, VICTIM) if k not in (sus_key, vic_key)]


def load_cached_projection(cache: Path, prompts_n: int, seeds_n: int) -> np.ndarray | None:
    """Return a cached ``[P, S, K, N, d]`` projection when it matches this grid."""
    if not cache.exists():
        return None
    with np.load(cache) as data:
        z = np.asarray(data["z"], dtype=np.float64)
    if z.ndim == 5 and z.shape[0] == prompts_n and z.shape[1] == seeds_n and z.shape[-1] == D:
        return z
    return None


def project_key(feats: np.ndarray, view: str, cache: Path | None) -> np.ndarray:
    """Project ``[P, S, K, N, m]`` features to ``[P, S, K, N, d]`` per block."""
    prompts, seeds, layers, samples, _ = feats.shape
    if cache is not None and cache.exists():
        with np.load(cache) as data:
            z = np.asarray(data["z"], dtype=np.float64)
        if z.shape == (prompts, seeds, layers, samples, D):
            return z
    z = np.empty((prompts, seeds, layers, samples, D), dtype=np.float64)
    for p in range(prompts):
        for s in range(seeds):
            hidden = feats[p, s]
            if view == "corr":
                hidden = channel_standardize(hidden)
            z[p, s] = pca_project_full(hidden, d=D)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, z=z)
    return z


def fvu_tensor(z_sus: np.ndarray, z_vic: np.ndarray) -> np.ndarray:
    """Per-block, per-layer FVU: [P, S, K]."""
    prompts, seeds = z_sus.shape[:2]
    out = np.empty((prompts, seeds, z_sus.shape[2]), dtype=np.float64)
    for p in range(prompts):
        for s in range(seeds):
            out[p, s] = fvu_profile(z_sus[p, s], z_vic[p, s])
    return out


def scores_from_fvu(fvu: np.ndarray) -> np.ndarray:
    """exp(-mean FVU) per block, flattened: [P*S]."""
    return np.exp(-fvu.reshape(-1, fvu.shape[-1]).mean(axis=1))


def row_perm_diagnostic(
    z_sus: np.ndarray, z_vic: np.ndarray, *, base_seed: int
) -> dict:
    """Probe-validity check: shuffled-pairing null mean must sit at the floor."""
    prompts, seeds = z_sus.shape[:2]
    blocks = [
        (p, s)
        for p in range(min(prompts, ROW_DIAG_BLOCKS))
        for s in range(min(seeds, 1))
    ]
    obs, perms = [], []
    for p, s in blocks:
        res = perm_test_block(
            z_sus[p, s],
            z_vic[p, s],
            b_permutations=ROW_DIAG_B,
            rng_seed=base_seed + p * 100 + s,
        )
        obs.append(res.quality_obs)
        perms.append(float(np.mean(res.quality_perm)))
    return {
        "n_blocks": len(blocks),
        "score_obs": float(np.mean(obs)),
        "score_perm": float(np.mean(perms)),
        "score_perm_vs_floor": float(np.mean(perms)) - FLOOR_SCORE,
    }


def run_pair_view(
    z_sus: np.ndarray,
    z_vic: np.ndarray,
    z_refs: list[np.ndarray],
    *,
    b_perm: int,
    base_seed: int,
) -> dict:
    fvu_sus = fvu_tensor(z_sus, z_vic)
    fvu_refs = np.stack([fvu_tensor(zr, z_vic) for zr in z_refs])  # [R, P, S, K]
    qualities = np.stack(
        [scores_from_fvu(fvu_sus)]
        + [scores_from_fvu(fvu_refs[i]) for i in range(fvu_refs.shape[0])]
    )  # [M, P*S]
    res = per_anchor_label_perm_test(
        qualities, b_permutations=b_perm, rng_seed=base_seed
    )
    delta = fvu_refs.mean(axis=0) - fvu_sus  # [P, S, K] positive = suspect tighter
    max_pool = res.max_pool
    return {
        # primary: conservative max-pool label permutation
        "p": max_pool.p,
        "z": max_pool.z,
        # robustness: per-anchor Fisher combination
        "p_anchor": res.p if res.valid else None,
        "z_anchor": res.z if res.valid else None,
        "anchor_p": res.anchor_p.tolist(),
        "anchor_effect": res.anchor_effect.tolist(),
        "effect_mean": max_pool.effect_mean,
        "effect_std": max_pool.effect_std,
        "score_obs_mean": float(qualities[0].mean()),
        "score_pool_mean": float(qualities[1:].mean()),
        "delta_layer": delta,
        "row_diag": row_perm_diagnostic(z_sus, z_vic, base_seed=base_seed + 7),
    }


def tau_rule_verdict(
    score_sus: np.ndarray,
    score_ref: np.ndarray,
    score_cal: np.ndarray,
    *,
    pass_fraction: float = TAU_PASS_FRACTION,
) -> dict:
    """score_* are [P, S] similarities to the victim (seed 0 = calibration)."""
    tau = float((score_cal[:, 0] - score_ref[:, 0]).max())
    margins = score_sus[:, 1:] - score_ref[:, 1:]
    frac = float((margins >= tau).mean()) if margins.size else 0.0
    return {
        "tau": tau,
        "held_margin_mean": float(margins.mean()) if margins.size else None,
        "fraction_ge_tau": frac,
        "verdict": "derived" if frac >= pass_fraction else "unrelated",
    }


def evaluate(args: argparse.Namespace) -> dict:
    feats_dir = Path(args.feats_dir)
    cache_dir = H / "eapt_cache" / args.variant
    prompts_n, seeds_n = args.prompts, args.seeds

    specs = pair_specs()
    if args.pairs:
        wanted = set(args.pairs)
        specs = [s for s in specs if s[0] in wanted or f"{s[0]}__{s[1]}" in wanted]

    needed = sorted({k for pair in specs for k in pair[:2]} | {*NEG_KEYS, VICTIM})
    grid = f"{prompts_n}x{seeds_n}"
    z_by_key: dict[str, dict[str, np.ndarray]] = {}
    missing: list[str] = []
    t0 = time.perf_counter()
    for key in needed:
        cached = {
            view: load_cached_projection(
                cache_dir / f"{key}__{view}__{grid}.npz", prompts_n, seeds_n
            )
            for view in ("std", "corr")
        }
        if all(z is not None for z in cached.values()):
            z_by_key[key] = cached  # type: ignore[assignment]
        else:
            missing.append(key)
    if missing:
        for key in missing:
            arr = load_feats(feats_dir, args.variant, key)[:prompts_n, :seeds_n]
            z_by_key[key] = {}
            for view in ("std", "corr"):
                hit = load_cached_projection(
                    cache_dir / f"{key}__{view}__{grid}.npz", prompts_n, seeds_n
                )
                z_by_key[key][view] = (
                    hit
                    if hit is not None
                    else project_key(arr, view, cache_dir / f"{key}__{view}__{grid}.npz")
                )
    print(
        f"[eapt] projections ready in {time.perf_counter() - t0:.1f}s "
        f"(cache {len(needed) - len(missing)}/{len(needed)}, loaded {missing or 'none'})",
        flush=True,
    )

    results = []
    for sus_key, vic_key, label in specs:
        refs = ref_keys_for(sus_key, vic_key)
        pair_out = {
            "suspect": sus_key,
            "victim": vic_key,
            "label": label,
            "ref_keys": refs,
            "views": {},
        }
        p_by_view = {}
        p_anchor_by_view = {}
        delta_by_view = {}
        for view in ("std", "corr"):
            t1 = time.perf_counter()
            res = run_pair_view(
                z_by_key[sus_key][view],
                z_by_key[vic_key][view],
                [z_by_key[r][view] for r in refs],
                b_perm=args.B,
                base_seed=args.seed + zlib.crc32(f"{sus_key}|{vic_key}|{view}".encode()) % 10000,
            )
            delta_by_view[view] = res.pop("delta_layer")
            p_by_view[view] = res["p"]
            p_anchor_by_view[view] = res["p_anchor"]
            res["runtime_s"] = round(time.perf_counter() - t1, 2)
            pair_out["views"][view] = res
            p_str = f"{res['p']:.4g}" if res["p"] is not None else "n/a"
            pa_str = f"{res['p_anchor']:.4g}" if res["p_anchor"] is not None else "n/a"
            print(
                f"[eapt] {sus_key} vs {vic_key} [{view}] refs={refs} "
                f"p_strict={p_str} p_anchor={pa_str} effect={res['effect_mean']:+.4f} "
                f"({res['runtime_s']}s)",
                flush=True,
            )

        if len(refs) < 2:
            # Per-anchor Fisher needs at least two reference models; without
            # them the exchangeable set collapses and no fair verdict exists.
            pair_out["eapt_verdict"] = "n/a"
            pair_out["eapt_verdict_anchor"] = "n/a"
        else:
            # Primary rule: statistically elevated vs the pool (IUT on both
            # views) AND above the pool max (effect sign) — the ownership claim.
            iut_strict = (
                iut_verdict(p_by_view["std"], p_by_view["corr"], alpha=args.alpha)
                if all(p is not None for p in p_by_view.values())
                else "n/a"
            )
            effects = [
                pair_out["views"][v]["effect_mean"] for v in ("std", "corr")
            ]
            if iut_strict == "derived" and all(e > 0 for e in effects):
                pair_out["eapt_verdict"] = "derived"
            elif iut_strict == "unrelated":
                pair_out["eapt_verdict"] = "unrelated"
            else:
                pair_out["eapt_verdict"] = "inconclusive"
            pair_out["eapt_verdict_anchor"] = (
                iut_verdict(
                    p_anchor_by_view["std"],
                    p_anchor_by_view["corr"],
                    alpha=args.alpha,
                )
                if all(p is not None for p in p_anchor_by_view.values())
                else "n/a"
            )

        if vic_key == VICTIM and len(NEG_KEYS) >= 2:
            score_cache: dict[str, np.ndarray] = {}

            def score_vs(key: str) -> np.ndarray:
                if key not in score_cache:
                    score_cache[key] = scores_from_fvu(
                        fvu_tensor(z_by_key[key]["std"], z_by_key[VICTIM]["std"])
                    ).reshape(prompts_n, seeds_n)
                return score_cache[key]

            score_sus = score_vs(sus_key)
            tau_votes = []
            for ref in NEG_KEYS:
                for cal in NEG_KEYS:
                    if ref == cal or sus_key in (ref, cal):
                        continue
                    vote = tau_rule_verdict(score_sus, score_vs(ref), score_vs(cal))
                    vote["direction"] = f"R={ref},C={cal}"
                    tau_votes.append(vote)
            flagged = sum(v["verdict"] == "derived" for v in tau_votes)
            n_dirs = len(tau_votes)
            pair_out["tau_rule"] = {
                "n_directions": n_dirs,
                "flagged_fraction": (flagged / n_dirs) if n_dirs else None,
                "verdict_any": "derived" if flagged > 0 else "unrelated",
                "verdict_all": "derived" if flagged == n_dirs else "unrelated",
                "verdict_majority": (
                    "derived" if flagged * 2 >= n_dirs else "unrelated"
                ),
                "directions": tau_votes,
            }
        else:
            pair_out["tau_rule"] = None

        if args.save_blocks:
            out_dir = H / "results" / "blocks" / args.variant
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_dir / f"{sus_key}__{vic_key}.npz",
                evidence=evidence_tensor(delta_by_view),
                **{f"delta_{v}": delta_by_view[v] for v in delta_by_view},
            )
        results.append(pair_out)

    return {
        "spec": {
            "variant": args.variant,
            "B": args.B,
            "alpha": args.alpha,
            "d": D,
            "prompts": prompts_n,
            "seeds": seeds_n,
            "feats_dir": str(feats_dir),
            "pool": list(NEG_KEYS),
        },
        "pairs": results,
        "summary": summarize(results, args.alpha),
    }


def summarize(results: list[dict], alpha: float) -> dict:
    pos = [r for r in results if r["label"] == "pos"]
    neg = [r for r in results if r["label"] == "neg"]

    def verdicts(rows: list[dict]) -> dict:
        out = {"derived": 0, "inconclusive": 0, "unrelated": 0, "n/a": 0}
        for r in rows:
            out[r["eapt_verdict"]] = out.get(r["eapt_verdict"], 0) + 1
        return out

    row_perms = [
        r["views"][v]["row_diag"]["score_perm"]
        for r in results
        for v in ("std", "corr")
    ]
    comparable = [
        r
        for r in results
        if r["tau_rule"] is not None and r["eapt_verdict"] != "n/a"
    ]
    tau_agree = sum(
        r["tau_rule"]["verdict_majority"] == r["eapt_verdict"] for r in comparable
    )
    tau_total = len(comparable)
    pos_testable = [r for r in pos if r["eapt_verdict"] != "n/a"]
    neg_testable = [r for r in neg if r["eapt_verdict"] != "n/a"]
    return {
        "alpha": alpha,
        "pos_verdicts": verdicts(pos),
        "neg_verdicts": verdicts(neg),
        "tpr": (
            sum(r["eapt_verdict"] == "derived" for r in pos_testable) / len(pos_testable)
            if pos_testable
            else None
        ),
        "fpr": (
            sum(r["eapt_verdict"] == "derived" for r in neg_testable) / len(neg_testable)
            if neg_testable
            else None
        ),
        "pos_p_values": [
            r["views"][v]["p"]
            for r in pos
            for v in ("std", "corr")
            if r["views"][v]["p"] is not None and r["eapt_verdict"] != "n/a"
        ],
        "neg_p_values": [
            r["views"][v]["p"]
            for r in neg
            for v in ("std", "corr")
            if r["views"][v]["p"] is not None and r["eapt_verdict"] != "n/a"
        ],
        "rowperm_score_mean": float(np.mean(row_perms)) if row_perms else None,
        "rowperm_vs_floor": (
            float(np.mean(row_perms)) - FLOOR_SCORE if row_perms else None
        ),
        "tau_agreement": f"{tau_agree}/{tau_total}",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EAPT Stage-A evaluation")
    ap.add_argument("--roster", default="stage-a", choices=("stage-a", "reef-local"))
    ap.add_argument("--variant", default="brd_raw_0.05")
    ap.add_argument("--B", type=int, default=999, help="label permutations per test")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--feats-dir", default=str(default_feats_dir()))
    ap.add_argument("--pairs", nargs="*", default=None, help="restrict suspect keys")
    ap.add_argument("--save-blocks", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    apply_roster(args.roster)

    t0 = time.perf_counter()
    payload = evaluate(args)
    payload["runtime_s"] = round(time.perf_counter() - t0, 1)
    out = Path(args.out) if args.out else H / "results" / f"eapt_{args.variant}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[eapt] wrote {out} ({payload['runtime_s']}s)", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

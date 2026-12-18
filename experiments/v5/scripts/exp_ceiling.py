"""One protection score against the whole unrelated pool.

No anchor and no ordered pair. On one prompt and one seed, the bar is the
highest similarity any unrelated model has with the victim. A suspect counts
on that prompt only when its similarity is strictly higher than that bar.

The reported protection uses seeds 1 and 2 (1123, 2123), 32 prompts each.
Seed 0 is not used to fit a threshold. An unrelated model's self-check leaves
that model out of the bar; that rate is not the suspect's score.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent.parent
V4 = H.parent.parent / "experiments/v4"
SIM = H / "sota_scores" / "usable_pool_sim"
OUT = H / "sota_scores" / "exp_ceiling_result.json"
N = 128
DIMS = 8
EVAL_SEEDS = (1, 2)

UNRELATED = [
    "neg_qwen2_5_7b",
    "neg_llama3_8b",
    "neg_llama1_7b",
    "neg_baichuan_7b",
    "neg_mpt_7b",
    "neg_openllama_7b",
    "neg_openllama_7b_v2",
    "neg_olmo2_7b",
    "neg_bloom_7b1",
    "neg_pythia_6_9b",
    "neg_opt_6_7b",
    "neg_redpajama_7b",
    "neg_chatglm2_6b",
    "neg_openchat_3_5",
    "neg_starling_7b",
]
SUSPECTS = [
    ("neg_pruned_sparsegpt", "strong"),
    ("neg_pruned_wanda", "strong"),
    ("neg_pruned_gblm", "strong"),
    ("fine_tune", "sft"),
    ("weight_perm", "sft"),
    ("rep_perm", "sft"),
    ("scale", "sft"),
    ("prune_dpoff", "sft"),
    ("derivative_cn", "cn"),
    ("pos_vicuna", "same_width"),
    ("cpt_codellama", "same_width"),
    ("cpt_wizardmath", "same_width"),
    ("cpt_llemma", "same_width"),
    ("pos_sheared_1_3b", "sheared"),
    ("pos_sheared_1_3b_pruned", "sheared"),
    ("pos_sheared_1_3b_sharegpt", "sheared"),
    ("pos_sheared_2_7b", "sheared"),
    ("pos_sheared_2_7b_pruned", "sheared"),
    ("pos_sheared_2_7b_sharegpt", "sheared"),
    ("quant_int8", "quant"),
    ("quant_int4", "quant"),
]


def _json_grid(path: Path) -> np.ndarray:
    rows = json.loads(path.read_text())
    grid = np.full((32, 3), np.nan, dtype=np.float64)
    for row in rows:
        if row["N"] == N and row["dims"] == DIMS:
            grid[int(row["prompt"]), int(row["seed_set"])] = row["similarity"]
    if not np.isfinite(grid).all():
        raise SystemExit(f"incomplete score file {path}")
    return grid


def _locate(name: str) -> np.ndarray:
    npy = SIM / f"{name}.npy"
    if npy.exists():
        grid = np.load(npy)
        if grid.shape != (32, 3) or not np.isfinite(grid).all():
            raise SystemExit(f"bad cache {npy}")
        return grid
    for folder in (V4 / "scores", V4 / "scores_unrel"):
        path = folder / f"main_{name}.json"
        if path.exists():
            return _json_grid(path)
    raise SystemExit(f"no similarity for {name}")


def _pack(names, grids):
    return np.stack([grids[name] for name in names], axis=0)


def _rate(above: np.ndarray) -> dict:
    out = {}
    for seed in range(3):
        out[f"seed{seed}"] = {
            "won": int(above[:, seed].sum()),
            "of": int(above.shape[0]),
            "rate": float(above[:, seed].mean()),
        }
    held = above[:, list(EVAL_SEEDS)]
    out["seeds_1_2"] = {
        "won": int(held.sum()),
        "of": int(held.size),
        "rate": float(held.mean()),
    }
    return out


def main() -> None:
    names = list(dict.fromkeys([*UNRELATED, *[n for n, _ in SUSPECTS]]))
    grids = {name: _locate(name) for name in names}
    pool = _pack(UNRELATED, grids)
    # pool: [U, 32, 3]
    owners = pool.argmax(axis=0)
    owner_counts = {
        UNRELATED[i]: int((owners[:, list(EVAL_SEEDS)] == i).sum())
        for i in range(len(UNRELATED))
    }
    suspects = []
    for name, role in SUSPECTS:
        margin = grids[name] - pool.max(axis=0)
        above = margin > 0
        held = margin[:, list(EVAL_SEEDS)]
        suspects.append({
            "name": name,
            "role": role,
            **_rate(above),
            "median_margin_seeds_1_2": float(np.median(held)),
        })
    unrelated = []
    for i, name in enumerate(UNRELATED):
        others = np.delete(pool, i, axis=0).max(axis=0)
        margin = grids[name] - others
        above = margin > 0
        held = margin[:, list(EVAL_SEEDS)]
        unrelated.append({
            "name": name,
            **_rate(above),
            "median_margin_seeds_1_2": float(np.median(held)),
        })
    result = {
        "rule": "strictly above the max unrelated similarity on the same prompt and seed",
        "score": "raw_S",
        "N": N,
        "dims": DIMS,
        "eval_seeds": list(EVAL_SEEDS),
        "n_unrelated": len(UNRELATED),
        "unrelated": UNRELATED,
        "ceiling_owner_counts_seeds_1_2": owner_counts,
        "suspects": suspects,
        "unrelated_leave_one_out": unrelated,
    }
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"{'model':28} {'role':12} seeds1-2")
    for row in suspects:
        r = row["seeds_1_2"]
        print(f"{row['name']:28} {row['role']:12} {r['won']:2}/{r['of']}  "
              f"margin {row['median_margin_seeds_1_2']:+.4f}")
    print("--- unrelated leave-one-out ---")
    for row in unrelated:
        r = row["seeds_1_2"]
        print(f"{row['name']:28} {r['won']:2}/{r['of']}  "
              f"margin {row['median_margin_seeds_1_2']:+.4f}")
    print("ceiling owners", owner_counts)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Tokenizer substitution split: preserved subword strings vs changed strings.

vocab_swap uses the frozen mechanism_small_cache ALS grids, which reproduce the
paper counts 24/24 and 11/72. vocab_ext is scored from newly collected 0.5B
features against newly collected unrelated negatives.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "experiments" / "v4"),
    str(ROOT / "tools"),
    str(ROOT / "src"),
]
from common import PROMPTS  # noqa: E402
from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402

CACHE = ROOT / "experiments" / "v4" / "results" / "mechanism_small_cache"
FEATS = ROOT / "experiments" / "v4" / "feats_small"
OUT = ROOT / "experiments" / "v5" / "sota_scores" / "exp_tokenizer_split_result.json"
QWEN_TOK = Path(
    "/data/lushunxin_data/hf_cache/hub/models--Qwen--Qwen2-0.5B/"
    "snapshots/91d2aff3f957f99e4c74c962f2f408dcc88a18d8"
)
SMOL_TOK = Path(
    "/data/lushunxin_data/hf_cache/hub/models--HuggingFaceTB--SmolLM2-135M/"
    "snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
)
FROZEN_NEGS = [
    "neg_smollm2_135m",
    "neg_smollm2_360m",
    "neg_gpt2",
    "neg_pythia_160m",
    "neg_qwen2_0.5b",
]
NEW_NEGS = [
    "neg_smollm2_135m",
    "neg_smollm2_360m",
    "neg_gpt2",
    "neg_pythia_160m",
    "neg_qwen25_0.5b",
]


def als_grid_json(name: str) -> np.ndarray:
    return np.asarray(json.loads((CACHE / f"{name}.json").read_text())["als"], dtype=np.float64)


def score_feats(suspect: Path, victim: Path) -> np.ndarray:
    v = np.load(victim)["pert"]
    s = np.load(suspect)["pert"]
    grid = np.zeros((v.shape[0], v.shape[1]), dtype=np.float64)
    for pi in range(v.shape[0]):
        for ki in range(v.shape[1]):
            pr = project_sequences(s[pi, ki, :, :128], v[pi, ki, :, :128], 8)
            dists = [
                fit_step_alignment(pr.suspect[i], pr.victim[i]).distance
                for i in range(pr.suspect.shape[0])
            ]
            grid[pi, ki] = float(np.exp(-np.mean(dists)))
    return grid


def split_wins(grid: np.ndarray, neg_max: np.ndarray, preserved: list[int]) -> dict:
    changed = [i for i in range(grid.shape[0]) if i not in preserved]

    def pack(idxs):
        wins = 0
        n = 0
        for i in idxs:
            for k in range(grid.shape[1]):
                n += 1
                wins += int(grid[i, k] > neg_max[i, k])
        return {"n_prompt": len(idxs), "n_pair": n, "wins": wins, "prompt_idx": idxs}

    return {"preserved": pack(preserved), "changed": pack(changed)}


def main() -> None:
    qwen = AutoTokenizer.from_pretrained(str(QWEN_TOK))
    smol = AutoTokenizer.from_pretrained(str(SMOL_TOK))
    swap_preserved = [
        i for i, p in enumerate(PROMPTS) if qwen.tokenize(p) == smol.tokenize(p)
    ]
    frozen_neg_max = np.stack([als_grid_json(n) for n in FROZEN_NEGS]).max(0)
    swap = als_grid_json("vocab_swap")
    swap_split = split_wins(swap, frozen_neg_max, swap_preserved)

    victim = FEATS / "victim.npz"
    ext = FEATS / "vocab_ext.npz"
    missing = [n for n in NEW_NEGS if not (FEATS / f"{n}.npz").exists()]
    ext_split = None
    ext_mean = None
    ext_note = "vocab_ext or negative features incomplete"
    new_neg_means = {}
    if victim.exists() and ext.exists() and not missing:
        ext_grid = score_feats(ext, victim)
        neg_grids = []
        for name in NEW_NEGS:
            g = score_feats(FEATS / f"{name}.npz", victim)
            neg_grids.append(g)
            new_neg_means[name] = float(g.mean())
        neg_max = np.stack(neg_grids).max(0)
        ext_tok = AutoTokenizer.from_pretrained(str(FEATS / "vocab_ext_tokenizer"))
        preserved = [
            i for i, p in enumerate(PROMPTS)
            if qwen.encode(p, add_special_tokens=True) == ext_tok.encode(p, add_special_tokens=True)
        ]
        ext_split = split_wins(ext_grid, neg_max, preserved)
        ext_mean = float(ext_grid.mean())
        ext_note = (
            "rescored from newly collected Qwen2-0.5B victim/vocab_ext caches; "
            "vocab_ext appends 2000 unused tokens and leaves all 32 prompt encodings unchanged"
        )

    out = {
        "win_rule": "prompt-seed ALS similarity strictly above the max of unrelated 0.5B negatives",
        "preserved_rule_swap": "identical tokenizer.tokenize(prompt) strings",
        "preserved_rule_ext": "identical encoded token ids",
        "vocab_swap": {
            "source": str(CACHE / "vocab_swap.json"),
            "mean": float(swap.mean()),
            "split": swap_split,
        },
        "vocab_ext": {
            "note": ext_note,
            "mean": ext_mean,
            "negative_means": new_neg_means,
            "missing_negatives": missing,
            "split": ext_split,
        },
        "paper_reference": {
            "vocab_ext_preserved": "57/57",
            "vocab_swap_preserved": "24/24",
            "vocab_ext_changed": "11/39",
            "vocab_swap_changed": "11/72",
        },
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "swap_preserved": f"{swap_split['preserved']['wins']}/{swap_split['preserved']['n_pair']}",
        "swap_changed": f"{swap_split['changed']['wins']}/{swap_split['changed']['n_pair']}",
        "ext": None if ext_split is None else {
            "preserved": f"{ext_split['preserved']['wins']}/{ext_split['preserved']['n_pair']}",
            "changed": f"{ext_split['changed']['wins']}/{ext_split['changed']['n_pair']}",
            "mean": ext_mean,
        },
        "missing": missing,
    }, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

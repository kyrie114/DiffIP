"""Jury label-permutation decision on existing N=128, d=8 similarities.

Reads ``similarity`` cells only. Does not call ALS and does not write ``scores/``.
Llama-1, MPT, and CodeLlama are not in ``scores/``; their cells already live in
``scores_unrel/`` and ``scores_panel/`` under the same JSON schema.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
V4 = H.parent
ROOT = V4.parent
sys.path.insert(0, str(ROOT / "src"))

from llmip.stats.eapt import jury_verdict, jury_view_call  # noqa: E402

N = 128
DIMS = 8
PROMPTS = range(32)
SEEDS = (0, 1, 2)
CLOSE = "neg_llama1_7b"
FAR = ("neg_qwen2_5_7b", "neg_llama3_8b", "neg_mpt_7b")

# stem -> existing file. scores/ is the even4 corpus. The three stems the
# corpus does not contain are read from the sibling files that already store
# the same cells.
FILES = {
    "fine_tune": V4 / "scores" / "main_fine_tune.json",
    "derivative_cn": V4 / "scores" / "main_derivative_cn.json",
    "cpt_codellama": V4 / "scores_panel" / "main_cpt_codellama.json",
    "neg_pruned_sparsegpt": V4 / "scores" / "main_neg_pruned_sparsegpt.json",
    "neg_pruned_wanda": V4 / "scores" / "main_neg_pruned_wanda.json",
    "neg_pruned_gblm": V4 / "scores" / "main_neg_pruned_gblm.json",
    "neg_qwen2_5_7b": V4 / "scores" / "main_neg_qwen2_5_7b.json",
    "neg_llama3_8b": V4 / "scores" / "main_neg_llama3_8b.json",
    "neg_llama1_7b": V4 / "scores_unrel" / "main_neg_llama1_7b.json",
    "neg_mpt_7b": V4 / "scores_unrel" / "main_neg_mpt_7b.json",
}
EXPECTED = {
    "fine_tune": "derived",
    "cpt_codellama": "derived",
    "neg_pruned_sparsegpt": "derived",
    "neg_pruned_wanda": "derived",
    "neg_pruned_gblm": "derived",
    "derivative_cn": "inconclusive",
    "neg_qwen2_5_7b": "unrelated",
    "neg_llama3_8b": "unrelated",
    "neg_mpt_7b": "unrelated",
    "neg_llama1_7b": "not_derived",
}
ORDER = list(EXPECTED)


def load_blocks(path: Path, stem: str) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cells: dict[tuple[int, int], float] = {}
    for row in payload:
        if int(row["N"]) != N or int(row["dims"]) != DIMS:
            continue
        if row.get("pair") != stem:
            raise SystemExit(f"{path.name} pair is {row.get('pair')!r}")
        key = (int(row["prompt"]), int(row["seed_set"]))
        if key in cells:
            raise SystemExit(f"duplicate {stem} {key}")
        value = float(row["similarity"])
        if not np.isfinite(value):
            raise SystemExit(f"non-finite {stem} {key}")
        cells[key] = value
    out = np.empty(len(PROMPTS) * len(SEEDS), dtype=np.float64)
    i = 0
    for prompt in PROMPTS:
        for seed in SEEDS:
            if (prompt, seed) not in cells:
                raise SystemExit(f"{stem} missing prompt={prompt} seed={seed} N={N} d={DIMS}")
            out[i] = cells[(prompt, seed)]
            i += 1
    return out


def attending(suspect: str, present: set[str]) -> tuple[tuple[str, ...], bool]:
    names: list[str] = []
    close_present = suspect != CLOSE and CLOSE in present
    if close_present:
        names.append(CLOSE)
    for name in FAR:
        if name != suspect and name in present:
            names.append(name)
    return tuple(names), close_present


def main() -> None:
    scores = {stem: load_blocks(path, stem) for stem, path in FILES.items()}
    present = set(scores)
    rows = []
    mismatches = []
    for suspect in ORDER:
        jury, close_present = attending(suspect, present)
        if len(jury) < 1:
            raise SystemExit(f"{suspect} has an empty jury")
        matrix = np.vstack([scores[suspect], *[scores[name] for name in jury]])
        view = jury_view_call(
            matrix, close_present=close_present, rng_seed=2026, jury=jury
        )
        decision = jury_verdict((view,))
        expect = EXPECTED[suspect]
        ok = (
            decision.verdict != "derived"
            if expect == "not_derived"
            else decision.verdict == expect
        )
        if not ok:
            mismatches.append(suspect)
        rows.append(
            {
                "suspect": suspect,
                "jury": list(jury),
                "close_present": close_present,
                "t": view.t,
                "p": view.p,
                "verdict": decision.verdict,
                "expected": expect,
                "match": ok,
            }
        )
        print(
            f"{suspect:24} jury={','.join(jury)} T={view.t:+.4f} "
            f"p={view.p:.4g} {decision.verdict:12} expected={expect} "
            f"{'ok' if ok else 'MISMATCH'}",
            flush=True,
        )
    out = {
        "n": N,
        "dims": DIMS,
        "alpha": 0.01,
        "b": 999,
        "rng_seed": 2026,
        "rows": rows,
        "mismatches": mismatches,
    }
    dest = ROOT / "experiments/v7" / "results" / "jury_decision.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {dest}", flush=True)
    if mismatches:
        print("mismatches: " + ", ".join(mismatches), flush=True)


if __name__ == "__main__":
    main()

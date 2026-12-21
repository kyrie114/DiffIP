"""Counterfactual-prompt probes (AttnDiff-style semantic-conflict prompts).

Question
--------
LLMIP's probe base points are 32 clean prompts (common.PROMPTS). AttnDiff's
dataset pairs each factual statement with a minimally flipped counterfactual
("will never intersect" -> "will always intersect"). This experiment swaps the
probe prompt set from clean to counterfactual and measures how the
perturbation-geometry separation between derived and unrelated models changes.

Arms (32 prompts each, see datasets/prompts_attndiff_pairs.json):
  clean : the frozen handcrafted set (common.PROMPTS) — historical protocol
  orig  : AttnDiff "original" statements (factual)
  cf    : AttnDiff "corrupted" statements (counterfactual)

Protocol otherwise unchanged: SCALE 2e-3, SEED_SETS [123, 1123, 2123],
N_MAX=128, even4 layers, per-layer PCA(d) + ALS Procrustes, S = exp(-mean FVU).
Noise is drawn on CPU with the frozen generator and the batch is moved to GPU
for the forward (v7/collect_missing.py pattern), so the perturbation cloud is
bit-identical to the CPU protocol.

Outputs (new paths only; nothing under feats*/scores* is touched):
  /data/lushunxin_data/outputs/diffip/feats_v4_cfexp/<arm>/main_<name>.npz
  experiments/v4/results/exp_cf_prompts_result.json

Usage
-----
  python exp_cf_prompts.py collect <arm> <name>...   # arm: clean|orig|cf
  python exp_cf_prompts.py score
  python exp_cf_prompts.py report
"""
from __future__ import annotations

import gc
import collections
import itertools
import json
import math
import os
import sys
import time

# Before numpy/BLAS init: PCA svd_solver="full" fans out BLAS threads per
# scoring worker; with a Pool that multiplies into load-500 contention and
# slows every job to minutes. Single-threaded workers are ~50x faster here.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from multiprocessing import Pool
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
H = SCRIPTS.parent
REPO = H.parent.parent
# tools/ must be added here: common.py only inserts it when H is not already
# on sys.path, and the insert above would otherwise suppress that.
for _p in (str(SCRIPTS), str(H), str(REPO / "src"), str(REPO / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import (  # noqa: E402
    N_LAYERS,
    N_MAX,
    PROMPTS as CLEAN_PROMPTS,
    SEED_SETS,
    even_layers,
    load,
    model_path,
    perturb_batch,
)

PAIRS_JSON = H / "datasets" / "prompts_attndiff_pairs.json"
FEAT_ROOT = Path("/data/lushunxin_data/outputs/diffip/feats_v4_cfexp")
RESULT = H / "results" / "exp_cf_prompts_result.json"
ARMS = ("clean", "orig", "cf")
# victim is the anchor; the rest are scored against it.
PANEL = [
    "victim",
    "fine_tune",
    "derivative_cn",
    "neg_qwen2_5_7b",
    "neg_llama3_8b",
    "neg_llama1_7b",
]
POS = ["fine_tune", "derivative_cn"]
NEG = ["neg_qwen2_5_7b", "neg_llama3_8b", "neg_llama1_7b"]
N_EVAL = (20, 128)
D_EVAL = (8, 20)


def arm_prompts(arm: str) -> list[str]:
    if arm == "clean":
        return list(CLEAN_PROMPTS)
    pairs = json.loads(PAIRS_JSON.read_text())["pairs"]
    key = {"orig": "original", "cf": "corrupted"}[arm]
    out = [p[key] for p in pairs]
    assert len(out) == 32
    return out


def n_decoder_layers(model) -> int:
    if hasattr(model, "layers"):
        return len(model.layers)
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return len(inner.layers)
    tr = getattr(model, "transformer", None)
    if tr is not None and hasattr(tr, "blocks"):
        return len(tr.blocks)
    raise RuntimeError(f"no decoder stack on {type(model).__name__}")


def pooled(model, embeds, layers) -> np.ndarray:
    """[n, T, D] -> [len(layers), n, D]; mean over tokens (v7 GPU pattern)."""
    import torch

    with torch.no_grad():
        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
        out = model(
            inputs_embeds=embeds,
            attention_mask=mask,
            use_cache=False,
            output_hidden_states=True,
        )
        picked = torch.stack([out.hidden_states[i + 1] for i in layers], 0)
        return picked.mean(dim=2).to(torch.float32).cpu().numpy()


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------

def collect(arm: str, names: list[str]) -> None:
    import torch

    prompts = arm_prompts(arm)
    out_dir = FEAT_ROOT / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        dest = out_dir / f"main_{name}.npz"
        if dest.exists():
            print(f"skip {arm}/{name}", flush=True)
            continue
        t0 = time.time()
        model, tok = load(model_path(name))
        model = model.cuda().eval()
        total = n_decoder_layers(model)
        layers = even_layers(total, N_LAYERS)
        embed = model.get_input_embeddings()
        width = embed.weight.shape[1]
        feats = np.zeros(
            (len(prompts), len(SEED_SETS), len(layers), N_MAX, width),
            dtype=np.float32,
        )
        for p, prompt in enumerate(prompts):
            ids = tok(prompt, return_tensors="pt").input_ids.to(embed.weight.device)
            base = embed(ids).detach().cpu()
            for k, seed in enumerate(SEED_SETS):
                batch = perturb_batch(base, N_MAX, seed).cuda()
                feats[p, k] = pooled(model, batch, layers)
                if not np.isfinite(feats[p, k]).all():
                    raise RuntimeError(f"{arm}/{name} prompt {p} seed {k} non-finite")
            print(f"  {arm}/{name} prompt {p + 1}/{len(prompts)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        tmp = dest.with_suffix(".writing.npz")
        np.savez(tmp, pert=feats, layers4=np.array(layers), total=np.int64(total))
        os.replace(tmp, dest)
        print(f"saved {dest} layers={layers} D={width} "
              f"{time.time() - t0:.0f}s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# score  (same numerics as scripts/score.py: PCA + ALS, S = exp(-mean FVU))
# ---------------------------------------------------------------------------

_F = FEAT_ROOT
# Each pert array is ~0.8GB (32×3×4×128×D float32); an uncapped cache would
# keep every (arm, name) a worker touches — worst case ~14GB/worker here, far
# more on bigger panels. Evict LRU like score.py's _ld_cached.
_CACHE: "collections.OrderedDict[tuple[str, str], np.ndarray]" = collections.OrderedDict()
_CACHE_MAX = 3


def ld(arm: str, name: str) -> np.ndarray:
    key = (arm, name)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    _CACHE[key] = np.load(_F / arm / f"main_{name}.npz")["pert"]
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return _CACHE[key]


def _job(a):
    from llmip.core.preprocessing import project_sequences
    from llmip.core.reversion import fit_step_alignment

    arm, name, pi, ki, n, d = a
    sus = ld(arm, name)
    vic = ld(arm, "victim")
    s_, v_ = sus[pi, ki, :, :n], vic[pi, ki, :, :n]
    pr = project_sequences(s_, v_, d)
    dl = [fit_step_alignment(pr.suspect[i], pr.victim[i]).distance
          for i in range(sus.shape[2])]
    return dict(arm=arm, pair=name, prompt=pi, seed_set=ki, N=n, dims=d,
                similarity=math.exp(-sum(dl) / len(dl)))


def score() -> None:
    names = [n for n in PANEL if n != "victim"]
    jobs = list(itertools.product(ARMS, names, range(32), range(len(SEED_SETS)),
                                  N_EVAL, D_EVAL))
    print(f"{len(jobs)} jobs", flush=True)
    rows = []
    t0 = time.time()
    with Pool(int(os.environ.get("V4_SCORE_WORKERS", "8"))) as pool:
        for i, row in enumerate(pool.imap_unordered(_job, jobs, chunksize=8)):
            rows.append(row)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)

    out = {"meta": _meta(), "rows": rows, "by_arm": aggregate(rows)}
    out["baseline_historic"] = historic_baseline()
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {RESULT} ({time.time() - t0:.0f}s)", flush=True)


def aggregate(rows):
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for n in N_EVAL:
            for d in D_EVAL:
                cell = {"victim": {"seed_means": [1.0, 1.0, 1.0],
                                   "mean": 1.0, "std": 0.0}}
                for name in PANEL:
                    if name == "victim":
                        continue
                    per_seed = []
                    for k in range(len(SEED_SETS)):
                        sims = [r["similarity"] for r in rows
                                if r["arm"] == arm and r["pair"] == name
                                and r["seed_set"] == k and r["N"] == n
                                and r["dims"] == d]
                        if sims:
                            per_seed.append(float(np.mean(sims)))
                    if per_seed:
                        cell[name] = {
                            "seed_means": [round(x, 5) for x in per_seed],
                            "mean": round(float(np.mean(per_seed)), 5),
                            "std": round(float(np.std(per_seed)), 5),
                        }
                out[arm][f"N{n}_d{d}"] = cell
    return out


def _meta():
    return {
        "arms": {a: {"source": (
            "common.PROMPTS (frozen clean set)" if a == "clean"
            else f"{PAIRS_JSON.name} [{a}]")} for a in ARMS},
        "panel": PANEL,
        "positives": POS,
        "negatives": NEG,
        "protocol": {
            "SCALE": 2e-3, "SEED_SETS": list(SEED_SETS), "N_MAX": N_MAX,
            "layers": f"even4 ({N_LAYERS})", "N_eval": list(N_EVAL),
            "d_eval": list(D_EVAL),
            "device": "GPU forward, CPU-drawn noise (frozen generator)",
        },
    }


def historic_baseline():
    """Clean-prompt CPU-collected reference (read-only) at N=128 d=8."""
    def seed_means(path, name):
        rows = json.loads(path.read_text())
        by = {}
        for r in rows:
            if r["N"] == 128 and r["dims"] == 8:
                by.setdefault(r["seed_set"], []).append(r["similarity"])
        return [round(float(np.mean(v)), 5) for _, v in sorted(by.items())]

    base = H / "scores"
    unrel = H / "scores_unrel"
    out = {"source": "experiments/v4/scores{,_unrel} (clean prompts, CPU collect)"}
    for name in PANEL:
        for root in (base, unrel):
            f = root / f"main_{name}.json"
            if f.exists():
                out[name] = seed_means(f, name)
                break
    return out


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def report() -> None:
    data = json.loads(RESULT.read_text())
    by = data["by_arm"]
    for cfg in (f"N{n}_d{d}" for n in N_EVAL for d in D_EVAL):
        print(f"\n== {cfg} : similarity mean±std over 3 seeds "
              f"(mean over 32 prompts) ==")
        print(f"{'model':<20}" + "".join(f"{a:>16}" for a in ARMS))
        for name in PANEL:
            line = f"{name:<20}"
            for a in ARMS:
                c = by[a].get(cfg, {}).get(name)
                line += f"{c['mean']:>10.4f}±{c['std']:<4.3f}" if c else f"{'--':>16}"
            print(line)
        print(f"{'margin pos-neg':<20}" + "".join(
            f"{_margin(by[a].get(cfg, {})):>16}" for a in ARMS))

    hist = data.get("baseline_historic", {})
    print("\n== historic clean baseline (scores/, CPU collect) N=128 d=8 ==")
    for name in PANEL:
        if name in hist:
            v = hist[name]
            print(f"  {name:<20} {np.mean(v):.4f} ± {np.std(v):.4f}  {v}")
    if all(n in hist for n in POS + NEG):
        m = min(np.mean(hist[n]) for n in POS) - max(np.mean(hist[n]) for n in NEG)
        print(f"  {'margin pos-neg':<20} {m:>16.4f}")


def _margin(cell: dict) -> str:
    if not all(n in cell for n in POS + NEG):
        return "--"
    m = (min(cell[n]["mean"] for n in POS)
         - max(cell[n]["mean"] for n in NEG))
    return f"{m:.4f}"


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "collect":
        collect(sys.argv[2], sys.argv[3:])
    elif cmd == "score":
        score()
    elif cmd == "report":
        report()
    else:
        raise SystemExit(f"unknown command {cmd!r}")

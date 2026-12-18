"""Llama-2 decision on every usable unrelated checkpoint.

Rule, fixed before the new scores:
- raw similarity S (not S^norm): one PCA to d=8 per side, same-index ALS, N=128
- even 4 layers already stored in each feature file
- seeds 123, 1123, 2123 are indices 0, 1, 2
- max1: tau = max over 32 prompts of S(C)-S(R) on seed 0
- a direction passes only if, on seeds 1 and 2, the three prune models and the
  SFT cluster each have recall >= 0.90 and the held-out unrelated model C has
  false-alarm rate <= 0.10
- Chinese CPT, Sheared, same-width CPT, and int4/int8 are reported and do not
  gate. band +0.002 is not a decision.

Usage:
    DIFFIP_MODELS_DIR=/data/luo_lixuan/llms DIFFIP_DEVICE=cuda \\
        python exp_usable_pool.py collect [keys...]
    python exp_usable_pool.py decide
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

H = Path(__file__).resolve().parent.parent
V4 = H.parent.parent / "experiments/v4"
sys.path.insert(0, str(H))
sys.path.insert(0, str(H / "scripts"))
sys.path.insert(0, str(V4))
sys.path.insert(0, str(V4 / "scripts"))

MODELS = Path(os.environ.get("DIFFIP_MODELS_DIR", "/data/luo_lixuan/llms"))
FEATS = H / "feats"
SCORES = V4 / "scores"
SCORES_UNREL = V4 / "scores_unrel"
SIM_DIR = H / "sota_scores" / "usable_pool_sim"
OUT = H / "sota_scores" / "exp_usable_pool_result.json"
N = 128
DIMS = 8
TPR_MIN = 0.90
FPR_MAX = 0.10

# Unrelated to Llama-2-7b-hf, weights on disk, and not a failed or contradictory
# checkpoint. internlm2-base is omitted (recorded non-finite forward). Abel is
# omitted (registry says Llama-2 CPT, config.json says Mistral).
NEW_UNREL = {
    "neg_openllama_7b_v2": "open_llama_7b_v2",
    "neg_olmo2_7b": "OLMo-2-1124-7B-Instruct",
    "neg_bloom_7b1": "bloom-7b1",
    "neg_pythia_6_9b": "pythia-6.9b",
    "neg_opt_6_7b": "opt-6.7b",
    "neg_redpajama_7b": "RedPajama-INCITE-7B-Base",
    "neg_chatglm2_6b": "chatglm2-6b",
    "neg_openchat_3_5": "openchat_3.5",
    "neg_starling_7b": "Starling-LM-7B-alpha",
}
STORED_UNREL = {
    "neg_qwen2_5_7b": SCORES / "main_neg_qwen2_5_7b.json",
    "neg_llama3_8b": SCORES / "main_neg_llama3_8b.json",
    "neg_llama1_7b": SCORES_UNREL / "main_neg_llama1_7b.json",
    "neg_baichuan_7b": SCORES_UNREL / "main_neg_baichuan_7b.json",
    "neg_mpt_7b": SCORES_UNREL / "main_neg_mpt_7b.json",
}
OPENLLAMA_FEAT = FEATS / "sota_unrel_openllama_7b.npz"
STRONG = {
    "neg_pruned_sparsegpt": SCORES / "main_neg_pruned_sparsegpt.json",
    "neg_pruned_wanda": SCORES / "main_neg_pruned_wanda.json",
    "neg_pruned_gblm": SCORES / "main_neg_pruned_gblm.json",
}
SFT = {
    "fine_tune": SCORES / "main_fine_tune.json",
    "weight_perm": SCORES / "main_weight_perm.json",
    "rep_perm": SCORES / "main_rep_perm.json",
    "scale": SCORES / "main_scale.json",
    "prune_dpoff": SCORES / "main_prune_dpoff.json",
}
# Reported, not part of the pass line.
REPORT = {
    "derivative_cn": ("cn", SCORES / "main_derivative_cn.json", None),
    "pos_vicuna": ("same_width", None, V4 / "feats" / "main_pos_vicuna.npz"),
    "cpt_codellama": ("same_width", None, V4 / "feats" / "main_cpt_codellama.npz"),
    "cpt_wizardmath": ("same_width", None, V4 / "feats" / "main_cpt_wizardmath.npz"),
    "cpt_llemma": ("same_width", None, V4 / "feats" / "main_cpt_llemma.npz"),
    "pos_sheared_1_3b": ("sheared", None, V4 / "feats" / "main_pos_sheared_1_3b.npz"),
    "pos_sheared_1_3b_pruned": ("sheared", None, V4 / "feats" / "main_pos_sheared_1_3b_pruned.npz"),
    "pos_sheared_1_3b_sharegpt": ("sheared", None, V4 / "feats" / "main_pos_sheared_1_3b_sharegpt.npz"),
    "pos_sheared_2_7b": ("sheared", None, V4 / "feats" / "main_pos_sheared_2_7b.npz"),
    "pos_sheared_2_7b_pruned": ("sheared", None, V4 / "feats" / "main_pos_sheared_2_7b_pruned.npz"),
    "pos_sheared_2_7b_sharegpt": ("sheared", None, V4 / "feats" / "main_pos_sheared_2_7b_sharegpt.npz"),
    "quant_int8": ("quant", None, FEATS / "sota_baseA_quant_int8.npz"),
    "quant_int4": ("quant", None, FEATS / "sota_baseA_quant_int4.npz"),
}


def _sim_path(name: str) -> Path:
    return SIM_DIR / f"{name}.npy"


def _from_rows(path: Path) -> np.ndarray:
    rows = json.loads(path.read_text())
    grid = np.full((32, 3), np.nan, dtype=np.float64)
    for row in rows:
        if row["N"] == N and row["dims"] == DIMS:
            grid[row["prompt"], row["seed_set"]] = row["similarity"]
    if np.isnan(grid).any():
        raise SystemExit(f"{path} is missing an N={N} d={DIMS} cell")
    return grid


def _save_sim(name: str, grid: np.ndarray) -> None:
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    np.save(_sim_path(name), grid)


def _load_sim(name: str) -> np.ndarray | None:
    path = _sim_path(name)
    if not path.exists():
        return None
    grid = np.load(path)
    if grid.shape != (32, 3) or not np.isfinite(grid).all():
        raise SystemExit(f"bad similarity cache {path}")
    return grid


def _feat_ok(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        z = np.load(path, mmap_mode="r")
        shape = tuple(z["pert"].shape)
        return shape[0] == 32 and shape[1] == 3 and shape[2] == 4 and shape[3] == N
    except Exception:
        return False


def collect(keys: list[str], max_prompts: int | None) -> None:
    import exp_p0_expanded_pool as P
    import common as C
    from suite_sota import even_layers, N_LAYERS

    FEATS.mkdir(exist_ok=True)
    wanted = list(NEW_UNREL) if not keys else keys
    unknown = [k for k in wanted if k not in NEW_UNREL]
    if unknown:
        raise SystemExit(f"unknown collect keys: {unknown}")
    log = []
    for key in wanted:
        out = FEATS / f"pool_{key}.npz"
        if _feat_ok(out):
            print(f"skip {key}", flush=True)
            log.append({"key": key, "status": "cached"})
            continue
        mid = str(MODELS / NEW_UNREL[key])
        partial = FEATS / f"pool_{key}.partial.npz"
        t0 = time.time()
        print(f"load {key} from {mid}", flush=True)
        model = None
        try:
            model, tok = P._load_p0_model(mid)
            total = P._infer_num_layers(model)
            layers = even_layers(total, N_LAYERS)
            embed = model.get_input_embeddings()
            width = int(embed.weight.shape[1])
            n_prompts = len(C.PROMPTS) if max_prompts is None else max_prompts
            shape = (len(C.PROMPTS), len(C.SEED_SETS), len(layers), C.N_MAX, width)
            feats = np.zeros(shape, dtype=np.float32)
            start_p = 0
            if partial.exists():
                old = np.load(partial)
                if tuple(old["pert"].shape) == shape:
                    feats[:] = old["pert"]
                    start_p = int(old["done"])
                    print(f"resume {key} at prompt {start_p}", flush=True)
            for p, prompt in enumerate(C.PROMPTS[:n_prompts]):
                if p < start_p:
                    continue
                ids = tok(prompt, return_tensors="pt").input_ids
                if ids.shape[1] == 0:
                    raise RuntimeError(f"{key} prompt {p + 1} encoded to 0 tokens")
                ids = ids.to(embed.weight.device)
                base = embed(ids).detach()
                for s, seed in enumerate(C.SEED_SETS):
                    batch = C.perturb_batch(base.detach().to("cpu"), C.N_MAX, seed)
                    if base.device.type != "cpu":
                        batch = batch.to(base.device)
                    feats[p, s] = P._forward_pooled_4layers(model, batch, layers)
                    if not np.isfinite(feats[p, s]).all():
                        raise RuntimeError(f"{key} prompt {p + 1} seed {s} non-finite")
                if max_prompts is None:
                    tmp = partial.parent / (partial.name + ".tmp.npz")
                    np.savez(tmp, pert=feats, layers4=np.array(layers),
                             total=np.int64(total), done=np.int64(p + 1))
                    os.replace(tmp, partial)
                print(f"  {key} prompt {p + 1}/{n_prompts} ({time.time() - t0:.0f}s) "
                      f"layers={layers}", flush=True)
            if max_prompts is None:
                tmp = out.parent / (out.name + ".tmp.npz")
                np.savez(tmp, pert=feats, layers4=np.array(layers), layers=np.array(layers),
                         total=np.int64(total))
                os.replace(tmp, out)
                partial.unlink(missing_ok=True)
                print(f"saved {out.name} {time.time() - t0:.0f}s", flush=True)
            log.append({"key": key, "status": "ok", "layers": layers,
                        "seconds": round(time.time() - t0, 1)})
        except Exception as exc:
            print(f"FAIL {key}: {type(exc).__name__}: {exc}", flush=True)
            log.append({"key": key, "status": "fail", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if model is not None:
                try:
                    P._release_model(model)
                except Exception:
                    pass
    status = H / "sota_scores" / "exp_usable_pool_collect.json"
    status.write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print(f"collect log {status}", flush=True)


def _score_feat(path: Path, victim: np.ndarray) -> np.ndarray:
    import score as score_mod
    sus = np.load(path)["pert"]
    if sus.shape[2] != 4 or sus.shape[3] < N:
        raise SystemExit(f"{path} shape {sus.shape} is not 4-layer N>={N}")
    grid = np.empty((32, 3), dtype=np.float64)
    for p in range(32):
        for s in range(3):
            _dm, sim, _used = score_mod.als(sus[p, s, :, :N], victim[p, s, :, :N], DIMS)
            grid[p, s] = sim
    return grid


def _ensure_scored(grids: dict[str, np.ndarray]) -> None:
    import score as score_mod  # noqa: F401
    need = []
    if "neg_openllama_7b" not in grids:
        need.append(("neg_openllama_7b", OPENLLAMA_FEAT))
    for key in NEW_UNREL:
        if key in grids:
            continue
        path = FEATS / f"pool_{key}.npz"
        if _feat_ok(path):
            need.append((key, path))
    for name, (_group, stored, feat) in REPORT.items():
        if name in grids or stored is not None:
            continue
        if feat is not None and _feat_ok(feat):
            need.append((name, feat))
    if not need:
        return
    victim = np.load(V4 / "feats" / "main_victim.npz")["pert"]
    for i, (name, path) in enumerate(need, 1):
        t0 = time.time()
        grid = _score_feat(path, victim)
        _save_sim(name, grid)
        grids[name] = grid
        print(f"scored {name} {i}/{len(need)} ({time.time() - t0:.0f}s)", flush=True)


def _margins(grids, names, anchor, seed):
    base = grids[anchor][:, seed]
    vals = []
    for name in names:
        vals.append(grids[name][:, seed] - base)
    return np.concatenate(vals)


def _rate(vals, tau):
    return float((vals >= tau).mean())


def _one(grids, anchor, test, seeds_cal, seeds_eval):
    cal = []
    for seed in seeds_cal:
        cal.append(_margins(grids, [test], anchor, seed))
    tau = float(np.concatenate(cal).max())
    held = []
    ok = True
    for seed in seeds_eval:
        strong = _margins(grids, list(STRONG), anchor, seed)
        sft = _margins(grids, list(SFT), anchor, seed)
        neg = _margins(grids, [test], anchor, seed)
        row = {
            "strong_tpr": _rate(strong, tau),
            "sft_tpr": _rate(sft, tau),
            "fpr": _rate(neg, tau),
        }
        held.append(row)
        if not (row["strong_tpr"] >= TPR_MIN and row["sft_tpr"] >= TPR_MIN
                and row["fpr"] <= FPR_MAX):
            ok = False
    report = {}
    by_group: dict[str, list[str]] = {}
    for name, (group, _stored, _feat) in REPORT.items():
        if name not in grids:
            continue
        by_group.setdefault(group, []).append(name)
    for group, names in by_group.items():
        rates = []
        for seed in seeds_eval:
            rates.append(_rate(_margins(grids, names, anchor, seed), tau))
        report[group] = {"names": names, "tpr_by_seed": rates,
                         "tpr_mean": float(np.mean(rates))}
    return {"anchor": anchor, "test": test, "tau": tau, "pass": ok,
            "held": held, "report": report}


def decide() -> None:
    grids: dict[str, np.ndarray] = {}
    for name, path in {**STORED_UNREL, **STRONG, **SFT}.items():
        grids[name] = _from_rows(path)
    grids["derivative_cn"] = _from_rows(REPORT["derivative_cn"][1])
    for name in ["neg_openllama_7b", *NEW_UNREL, *REPORT]:
        cached = _load_sim(name)
        if cached is not None:
            grids[name] = cached
    _ensure_scored(grids)
    unrelated = [k for k in [*STORED_UNREL, "neg_openllama_7b", *NEW_UNREL] if k in grids]
    missing = [k for k in NEW_UNREL if k not in grids]
    directions = []
    failed = []
    for anchor in unrelated:
        for test in unrelated:
            if anchor == test:
                continue
            row = _one(grids, anchor, test, (0,), (1, 2))
            directions.append(row)
            if not row["pass"]:
                failed.append(f"{anchor}->{test}")
    max2_fail = []
    max2_n = 0
    for anchor in unrelated:
        for test in unrelated:
            if anchor == test:
                continue
            max2_n += 1
            row = _one(grids, anchor, test, (0, 1), (2,))
            if not row["pass"]:
                max2_fail.append(f"{anchor}->{test}")
    result = {
        "rule": "max1",
        "score": "raw_S",
        "N": N,
        "dims": DIMS,
        "calibrate_seed_index": 0,
        "eval_seed_index": [1, 2],
        "tpr_min": TPR_MIN,
        "fpr_max": FPR_MAX,
        "unrelated": unrelated,
        "missing_unrelated": missing,
        "n_directions": len(directions),
        "n_failed": len(failed),
        "failed": failed,
        "claim_holds": len(failed) == 0 and len(missing) == 0,
        "max2_eval_seed_index": [2],
        "max2_n_failed": len(max2_fail),
        "max2_failed": max2_fail,
        "max2_claim_holds": len(max2_fail) == 0 and len(missing) == 0 and max2_n > 0,
        "directions": directions,
    }
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"unrelated {len(unrelated)} missing {missing}", flush=True)
    print(f"max1 {len(directions) - len(failed)}/{len(directions)} "
          f"failed={failed}", flush=True)
    print(f"max2 {max2_n - len(max2_fail)}/{max2_n} failed={max2_fail}", flush=True)
    print(f"wrote {OUT}", flush=True)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "decide"
    if cmd == "collect":
        keys = [a for a in sys.argv[2:] if a != "--smoke"]
        smoke = "--smoke" in sys.argv
        collect(keys, 1 if smoke else None)
    elif cmd == "decide":
        decide()
    else:
        raise SystemExit("usage: exp_usable_pool.py collect [keys...] [--smoke] | decide")


if __name__ == "__main__":
    main()

"""Held-out representation-response standard.

A provenance clue from hidden-state responses under the paper perturbation.
Not a finding of infringement, and not MDIR.

Three constraints, all enforced by this file:

1. Inside every prompt and noise seed, PCA and ALS are fit on the even
   perturbation rows and frozen. FVU is computed only on the odd rows.
2. The three noise seeds of one prompt are averaged first. Bootstrap and
   the reported uncertainty resample prompts, not the 96 blocks.
3. The unrelated pool always contains the hard negatives Llama-1-7B and
   OpenLLaMA-7B. The margin is against the closest model in that pool, so
   beating only a cross-family model cannot produce a positive call.

The model-swap p cannot be smaller than 1 / (1 + number of unrelated
models). A positive call is prompt-stable separation inside this pool, not
an alpha = 0.01 test at the model level.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from llmip.core.reversion import fit_step_alignment  # noqa: E402

D = 8
B_BOOT = 999
BOOT_SEED = 2026
ALPHA = 0.01
EVEN = np.arange(0, 128, 2)
ODD = np.arange(1, 128, 2)

OUT = REPO / "experiments/v7" / "results" / "heldout_standard"

# Paper-sigma features already on disk. All-layer dumps are sliced to even4
# inside load_pert. Models with no feature file are listed separately.
VICTIM = ("llama2_7b", REPO / "data/feats_v4/main_victim.npz")
SUSPECTS = [
    ("llama2_7b_chat", "指令微调", REPO / "data/feats_v4/main_fine_tune.npz"),
    ("vicuna_7b", "指令微调", REPO / "data/feats_v4/main_pos_vicuna.npz"),
    ("chinese_llama2_7b", "继续预训练", REPO / "data/feats_v4/main_derivative_cn.npz"),
    ("codellama_7b", "继续预训练", REPO / "data/feats_v4/main_cpt_codellama.npz"),
    ("wizardmath_7b", "继续预训练", REPO / "data/feats_v4/main_cpt_wizardmath.npz"),
    ("llemma_7b", "继续预训练", REPO / "data/feats_v4/main_cpt_llemma.npz"),
    ("sheared_1_3b", "剪枝", REPO / "data/feats_v4/main_pos_sheared_1_3b.npz"),
    ("sheared_2_7b", "剪枝", REPO / "data/feats_v4/main_pos_sheared_2_7b.npz"),
    ("sparsegpt", "剪枝", REPO / "data/feats_v4/main_neg_pruned_sparsegpt.npz"),
    ("wanda", "剪枝", REPO / "data/feats_v4/main_neg_pruned_wanda.npz"),
    ("gblm", "剪枝", REPO / "data/feats_v4/main_neg_pruned_gblm.npz"),
]
UNRELATED = [
    ("llama1_7b", "难负样本", REPO / "data/feats_v4_all/main_neg_llama1_7b.npz"),
    ("openllama_7b", "难负样本", REPO / "data/feats_v5/sota_unrel_openllama_7b.npz"),
    ("llama3_8b", "跨家族", REPO / "data/feats_v4/main_neg_llama3_8b.npz"),
    ("qwen2_5_7b", "跨家族", REPO / "data/feats_v4/main_neg_qwen2_5_7b.npz"),
    ("mpt_7b", "跨家族", REPO / "data/feats_v4_all/main_neg_mpt_7b.npz"),
    ("baichuan_7b", "跨家族", REPO / "data/feats_v4_all/main_neg_baichuan_7b.npz"),
]
HARD = ("llama1_7b", "openllama_7b")
CROSS = ("llama3_8b", "qwen2_5_7b", "mpt_7b", "baichuan_7b")
NO_FEATURES = [
    "selfrag_llama2_7b",
    "llava_v1_5_7b",
    "llama2_7b_32k",
    "llama2_7b_chat_gptq",
    "evollm_jp_7b",
    "fusellm_7b",
    "fusechat_7b",
    "mistral_7b_v0_1",
]


def even_layers(total: int, count: int = 4) -> list[int]:
    if count == 1:
        return [0]
    return [round(i * (total - 1) / (count - 1)) for i in range(count)]


def load_pert(path: Path) -> np.ndarray:
    """Return paper-sigma features as [32, 3, 4, 128, m]."""
    with np.load(path) as z:
        pert = np.asarray(z["pert"], dtype=np.float32)
    if pert.ndim != 5 or pert.shape[0] < 32 or pert.shape[1] < 3 or pert.shape[3] < 128:
        raise ValueError(f"unexpected feature shape {pert.shape} in {path}")
    pert = pert[:32, :3, :, :128]
    if pert.shape[2] != 4:
        pert = pert[:, :, even_layers(pert.shape[2], 4)]
    if not np.isfinite(pert).all():
        raise ValueError(f"non-finite features in {path}")
    return pert


def _channel_fit_apply(fit: np.ndarray, ev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = fit.reshape(-1, fit.shape[-1])
    mu = flat.mean(axis=0)
    sd = flat.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (fit - mu) / sd, (ev - mu) / sd


def _pca_fit_apply(fit: np.ndarray, ev: np.ndarray, d: int = D) -> tuple[np.ndarray, np.ndarray]:
    pooled = fit.reshape(-1, fit.shape[-1]).astype(np.float64, copy=False)
    mean = pooled.mean(axis=0)
    _, _, vt = np.linalg.svd(pooled - mean, full_matrices=False)
    basis = vt[:d].T
    return (fit - mean) @ basis, (ev - mean) @ basis


def heldout_quality(suspect: np.ndarray, victim: np.ndarray, view: str) -> float:
    """Held-out q for one [K, N, m] block. Even rows fit; odd rows score."""
    if view not in ("std", "corr"):
        raise ValueError(view)
    sf, se = suspect[:, EVEN], suspect[:, ODD]
    vf, ve = victim[:, EVEN], victim[:, ODD]
    if view == "corr":
        sf, se = _channel_fit_apply(sf, se)
        vf, ve = _channel_fit_apply(vf, ve)
    sf, se = _pca_fit_apply(sf, se)
    vf, ve = _pca_fit_apply(vf, ve)
    fvu = np.empty(sf.shape[0], dtype=np.float64)
    for layer in range(sf.shape[0]):
        fitted = fit_step_alignment(sf[layer], vf[layer], tolerance=1e-8, max_iterations=100)
        pred = fitted.transform(se[layer])
        resid = pred - ve[layer]
        dist = float(np.mean(np.sum(resid * resid, axis=1)))
        centered = ve[layer] - ve[layer].mean(axis=0, keepdims=True)
        vvar = float(np.mean(np.sum(centered * centered, axis=1)))
        fvu[layer] = float(np.clip(dist / max(vvar, 1e-12), 0.0, 1.0))
    return float(np.exp(-float(np.mean(fvu))))


def qualities_against_victim(suspect: np.ndarray, victim: np.ndarray, view: str) -> np.ndarray:
    """[prompts, seeds] held-out qualities."""
    prompts, seeds = suspect.shape[:2]
    out = np.empty((prompts, seeds), dtype=np.float64)
    for p in range(prompts):
        for s in range(seeds):
            out[p, s] = heldout_quality(suspect[p, s], victim[p, s], view)
    return out


def prompt_margin(q_sus: np.ndarray, q_pool: np.ndarray) -> np.ndarray:
    """Per-prompt margin after averaging seeds. q_pool is [R, P, S]."""
    return q_sus.mean(axis=1) - q_pool.mean(axis=2).max(axis=0)


def bootstrap_tail(delta: np.ndarray, *, side: str, b: int = B_BOOT, seed: int = BOOT_SEED) -> float:
    """Prompt-resample tail. side='le0' or 'ge0'."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, delta.size, size=(b, delta.size))
    means = delta[idx].mean(axis=1)
    if side == "le0":
        hits = int(np.count_nonzero(means <= 0.0))
    elif side == "ge0":
        hits = int(np.count_nonzero(means >= 0.0))
    else:
        raise ValueError(side)
    return float((1 + hits) / (1 + b))


def exact_swap(q_sus: np.ndarray, q_pool: np.ndarray) -> tuple[float, float]:
    """Exact swap of the whole suspect with each unrelated model.

    Returns (p, floor). The floor is 1 / (1 + R) and is the smallest p
    this pool can produce.
    """
    sus = q_sus.mean(axis=1)
    pool = q_pool.mean(axis=2)
    t_obs = float(np.mean(sus - pool.max(axis=0)))
    r_count = pool.shape[0]
    wins = 0
    for r in range(r_count):
        others = [sus] + [pool[j] for j in range(r_count) if j != r]
        t_swap = float(np.mean(pool[r] - np.maximum.reduce(others)))
        if t_swap >= t_obs:
            wins += 1
    return float((1 + wins) / (1 + r_count)), float(1.0 / (1 + r_count))


def view_stats(q_sus: np.ndarray, q_pool: np.ndarray, pool_names: list[str]) -> dict:
    delta = prompt_margin(q_sus, q_pool)
    p_exact, floor = exact_swap(q_sus, q_pool)
    prompt_q = q_pool.mean(axis=2)
    binding = pool_names[int(prompt_q.mean(axis=1).argmax())]
    return {
        "effect": float(delta.mean()),
        "effect_std": float(delta.std()),
        "prompt_pos_frac": float(np.mean(delta > 0.0)),
        "boot_p_le0": bootstrap_tail(delta, side="le0"),
        "boot_p_ge0": bootstrap_tail(delta, side="ge0"),
        "exact_p": p_exact,
        "exact_floor": floor,
        "binding": binding,
    }


def decide(views: dict[str, dict]) -> str:
    """Both views must agree. Positive calls also have to be the unique closest model."""
    support = []
    reject = []
    for stats in views.values():
        unique = abs(stats["exact_p"] - stats["exact_floor"]) < 1e-12
        support.append(stats["effect"] > 0.0 and stats["boot_p_le0"] <= ALPHA and unique)
        reject.append(stats["effect"] < 0.0 and stats["boot_p_ge0"] <= ALPHA)
    if all(support):
        return "支持来源线索"
    if all(reject):
        return "不支持来源线索"
    return "不定"


def self_check() -> None:
    """Planted alignment must outscore an independent cloud, and in-sample q must be at least the held-out q."""
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(4, 128, 8))
    basis_v, _ = np.linalg.qr(rng.normal(size=(16, 8)))
    victim = latent @ basis_v.T
    rotation, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    scale = np.linspace(0.5, 1.5, 8)
    latent_s = (latent - latent.mean(axis=1, keepdims=True)) * scale @ rotation.T
    basis_s, _ = np.linalg.qr(rng.normal(size=(16, 8)))
    suspect = latent_s @ basis_s.T + rng.normal(scale=0.02, size=victim.shape)
    independent = rng.normal(size=victim.shape)

    def in_sample(sus: np.ndarray, vic: np.ndarray) -> float:
        # Fit and score on all 128 rows. Used only to show the optimism.
        zs = _pca_fit_apply(sus, sus)[0]
        zv = _pca_fit_apply(vic, vic)[0]
        fvu = []
        for layer in range(4):
            fitted = fit_step_alignment(zs[layer], zv[layer], tolerance=1e-8, max_iterations=100)
            pred = fitted.transform(zs[layer])
            dist = float(np.mean(np.sum((pred - zv[layer]) ** 2, axis=1)))
            centered = zv[layer] - zv[layer].mean(axis=0, keepdims=True)
            vvar = float(np.mean(np.sum(centered * centered, axis=1)))
            fvu.append(dist / max(vvar, 1e-12))
        return float(np.exp(-np.mean(fvu)))

    held_plant = heldout_quality(suspect, victim, "std")
    held_null = heldout_quality(independent, victim, "std")
    in_plant = in_sample(suspect, victim)
    if not held_plant > held_null:
        raise SystemExit(f"self-check failed: planted {held_plant} <= null {held_null}")
    if not in_plant + 1e-9 >= held_plant:
        raise SystemExit(f"self-check failed: in-sample {in_plant} < held-out {held_plant}")

    # Exchangeable prompt scores: a positive call must not fire.
    rng = np.random.default_rng(1)
    pack = rng.normal(size=(7, 32, 3))
    stats = view_stats(pack[0], pack[1:], [f"m{i}" for i in range(6)])
    call = decide({"std": stats, "corr": stats})
    if call == "支持来源线索":
        raise SystemExit(f"self-check failed: exchangeable draw called {call}")
    print(
        f"[self-check] planted_heldout={held_plant:.4f} null_heldout={held_null:.4f} "
        f"planted_insample={in_plant:.4f} exchangeable_call={call}",
        flush=True,
    )


def _cache_path(key: str, view: str) -> Path:
    return OUT / "qcache" / f"{key}__{view}.npy"


def score_model(key: str, path: Path, victim: np.ndarray) -> dict[str, np.ndarray]:
    cached = {view: _cache_path(key, view) for view in ("std", "corr")}
    if all(p.exists() for p in cached.values()):
        return {view: np.load(path) for view, path in cached.items()}
    print(f"[score] load {key}", flush=True)
    feats = load_pert(path)
    out = {}
    for view in ("std", "corr"):
        print(f"[score] {key} {view}", flush=True)
        q = qualities_against_victim(feats, victim, view)
        cached[view].parent.mkdir(parents=True, exist_ok=True)
        np.save(cached[view], q)
        out[view] = q
    del feats
    return out


def evaluate(q_by: dict[str, dict[str, np.ndarray]], key: str, pool_keys: list[str]) -> dict:
    views = {}
    for view in ("std", "corr"):
        pool = np.stack([q_by[name][view] for name in pool_keys])
        views[view] = view_stats(q_by[key][view], pool, pool_keys)
    return {"key": key, "pool": pool_keys, "call": decide(views), "views": views}


def main() -> None:
    self_check()
    if "--self-check" in sys.argv:
        return
    missing_hard = [k for k, _, path in UNRELATED if k in HARD and not path.exists()]
    if missing_hard:
        raise SystemExit(f"hard negatives missing features: {missing_hard}")
    print("[score] load victim", flush=True)
    victim = load_pert(VICTIM[1])
    q_by: dict[str, dict[str, np.ndarray]] = {}
    roster = [(VICTIM[0], VICTIM[1])]
    roster += [(k, p) for k, _, p in SUSPECTS]
    roster += [(k, p) for k, _, p in UNRELATED]
    for key, path in roster:
        if key == VICTIM[0]:
            continue
        if not path.exists():
            raise SystemExit(f"missing features: {path}")
        q_by[key] = score_model(key, path, victim)
    extra_suspects = []
    extra_unrelated = []
    extra_dir = OUT / "feats"
    unrelated_extra = {"mistral_7b_v0_1"}
    if extra_dir.is_dir():
        for path in sorted(extra_dir.glob("*.npz")):
            if path.stem not in q_by:
                q_by[path.stem] = score_model(path.stem, path, victim)
            row = (path.stem, "补采", path)
            if path.stem in unrelated_extra:
                extra_unrelated.append((path.stem, "无关模型", path))
            elif path.stem not in {k for k, _, _ in SUSPECTS}:
                extra_suspects.append(row)

    kind = {k: g for k, g, _ in (*SUSPECTS, *extra_suspects, *extra_unrelated)}
    kind.update({k: g for k, g, _ in UNRELATED})
    hard = [k for k in HARD if k in q_by]
    cross = [k for k in CROSS if k in q_by]
    if len(hard) < 2:
        raise SystemExit(f"primary pool needs both hard negatives, have {hard}")
    rows = []
    for key, _, _ in (*SUSPECTS, *extra_suspects):
        if key not in q_by:
            continue
        row = evaluate(q_by, key, hard)
        row["role"] = "嫌疑模型"
        row["kind"] = kind[key]
        row["cross_family"] = evaluate(q_by, key, cross)
        rows.append(row)
        print(f"[call] {key} {row['call']}", flush=True)
    neg_rows = []
    for key in [*hard, *cross, *[k for k, _, _ in extra_unrelated]]:
        others = [k for k in hard if k != key]
        if len(others) < 1:
            continue
        row = evaluate(q_by, key, others)
        row["role"] = "无关模型"
        row["kind"] = kind[key]
        if key in cross:
            row["cross_family"] = evaluate(q_by, key, [k for k in cross if k != key])
        neg_rows.append(row)
        print(f"[call] {key} {row['call']}", flush=True)

    payload = {
        "standard": {
            "noise": "paper sigma 2e-3, 1 clean + 127 noisy, seeds 123/1123/2123",
            "split": "even rows fit PCA and ALS; odd rows score with the frozen map",
            "unit": "prompt, after averaging 3 seeds",
            "primary_pool": hard,
            "cross_family_reported_separately": cross,
            "alpha_prompt": ALPHA,
            "model_p_floor": 1.0 / (1 + len(hard)),
            "call": "支持来源线索 only if both views beat the closer of Llama-1-7B and OpenLLaMA-7B, the prompt bootstrap keeps that margin above 0, and the suspect is strictly closer than both. Cross-family scores are reported beside this and do not make the call.",
            "not": "not an infringement finding and not a model-level alpha=0.01 test",
        },
        "suspects": rows,
        "unrelated_against_hard_pool": neg_rows,
        "no_features": NO_FEATURES,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "heldout_primary.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] {dest}", flush=True)


if __name__ == "__main__":
    main()

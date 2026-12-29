#!/usr/bin/env python3
"""4-base verification of sigma = 2e-3 vs sigma = 1e-2 in bf16.

Reuses the exact extraction, prompt set, even4 layers, PCA-8 + ALS scoring,
S_norm / Raw S formulas, and CUDA cleanup protocol from sigma_bf16_sweep.py,
plus exact MPT legacy shims from common.py / collect_panel.py.

Supports per-model disk caching under /tmp/sigma_4base_cache so runs are
fully resumable and can be sharded across GPUs.

Read-only with respect to main.tex and all frozen v5/v8 JSONs.
Writes ONLY to experiments/v8/proto_audit/sigma_4base_check.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "experiments" / "v4"))

import common  # noqa: E402
from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

OUT_JSON = Path(__file__).resolve().parent / "sigma_4base_check.json"
CACHE_DIR = Path("/tmp/sigma_4base_cache")
REF_SWEEP_JSON = Path(__file__).resolve().parent / "sigma_bf16_sweep.json"
REF_PANEL_JSON = REPO / "experiments" / "v8" / "results" / "panel_verdicts.json"
REF_FEATS_DIR = Path("/data/lushunxin_data/outputs/diffip/feats_v8_panel")

SIGMAS = [2e-3, 1e-2]
N_MAX = 128
SEED = 123
PCA_DIMS = 8
N_LAYERS = 4
N_WORKERS = 16
CHUNK = 128

UNIQUE_MODELS = {
    # Base-A: Llama-2-7B
    "Llama-2-7b-hf": "/data/luo_lixuan/llms/Llama-2-7b-hf",
    "Llama-2-7b-chat-hf": "/data/luo_lixuan/llms/Llama-2-7b-chat-hf",
    "LLaMA-2-7B-32K": "/data/lushunxin_data/models/LLaMA-2-7B-32K",
    "llama-7b-hf": "/data/lushunxin_data/models/llama-7b-hf",
    # Base-B: Meta-Llama-3-8B
    "Meta-Llama-3-8B": "/data/luo_lixuan/llms/Meta-Llama-3-8B",
    "Meta-Llama-3-8B-Instruct": "/data/luo_lixuan/llms/Meta-Llama-3-8B-Instruct",
    "Llama-3-DARE-v3-8B": "/data/lushunxin_data/models/Llama-3-DARE-v3-8B",
    "llama-3-Korean-Bllossom-8B": "/data/luo_lixuan/llms/llama-3-Korean-Bllossom-8B",
    # Base-C: Qwen3-8B-Base
    "Qwen3-8B-Base": "/data/luo_lixuan/llms/Qwen3-8B-Base",
    "Qwen3-8B": "/data/luo_lixuan/llms/Qwen3-8B",
    "Qwen3-8B-SparseGPT-50": "/data/lushunxin_data/models/Qwen3-8B-SparseGPT-50",
    "DeepSeek-R1-0528-Qwen3-8B": "/data/luo_lixuan/llms/DeepSeek-R1-0528-Qwen3-8B",
    # Base-D: mpt-7b
    "mpt-7b": "/data/luo_lixuan/llms/mpt-7b",
    "mpt-7b-chat": "/data/luo_lixuan/llms/mpt-7b-chat",
    "mpt-7b-instruct": "/data/luo_lixuan/llms/mpt-7b-instruct",
}

BASES_SPEC = [
    {
        "base": "Llama-2-7B",
        "victim": "Llama-2-7b-hf",
        "pairs": [
            {"role": "pos_sft", "key": "Llama-2-7b-chat-hf"},
            {"role": "pos_miss", "key": "LLaMA-2-7B-32K"},
            {"role": "neg_cross", "key": "Meta-Llama-3-8B"},
            {"role": "neg_hard", "key": "llama-7b-hf"},
        ],
        "primary_pos": ["Llama-2-7b-chat-hf"],
        "miss_models": ["LLaMA-2-7B-32K"],
        "neg_ref": "Meta-Llama-3-8B",
        "neg_hard": "llama-7b-hf",
    },
    {
        "base": "Meta-Llama-3-8B",
        "victim": "Meta-Llama-3-8B",
        "pairs": [
            {"role": "pos_sft", "key": "Meta-Llama-3-8B-Instruct"},
            {"role": "pos_miss", "key": "Llama-3-DARE-v3-8B"},
            {"role": "pos_hard", "key": "llama-3-Korean-Bllossom-8B"},
            {"role": "neg_cross", "key": "Llama-2-7b-hf"},
        ],
        "primary_pos": ["Meta-Llama-3-8B-Instruct", "llama-3-Korean-Bllossom-8B"],
        "miss_models": ["Llama-3-DARE-v3-8B"],
        "neg_ref": "Llama-2-7b-hf",
        "neg_hard": None,
    },
    {
        "base": "Qwen3-8B-Base",
        "victim": "Qwen3-8B-Base",
        "pairs": [
            {"role": "pos_sft", "key": "Qwen3-8B"},
            {"role": "pos_prune", "key": "Qwen3-8B-SparseGPT-50"},
            {"role": "pos_ft_r1", "key": "DeepSeek-R1-0528-Qwen3-8B"},
            {"role": "neg_cross", "key": "Meta-Llama-3-8B"},
        ],
        "primary_pos": ["Qwen3-8B", "Qwen3-8B-SparseGPT-50", "DeepSeek-R1-0528-Qwen3-8B"],
        "miss_models": [],
        "neg_ref": "Meta-Llama-3-8B",
        "neg_hard": None,
    },
    {
        "base": "MPT-7B",
        "victim": "mpt-7b",
        "pairs": [
            {"role": "pos_chat", "key": "mpt-7b-chat"},
            {"role": "pos_instruct", "key": "mpt-7b-instruct"},
            {"role": "neg_cross", "key": "Llama-2-7b-hf"},
        ],
        "primary_pos": ["mpt-7b-chat", "mpt-7b-instruct"],
        "miss_models": [],
        "neg_ref": "Llama-2-7b-hf",
        "neg_hard": None,
    },
]


def _shim_expand_mask() -> None:
    """Old MPT remote code imports _expand_mask, removed from bloom/opt in transformers 5."""
    import transformers.models.bloom.modeling_bloom as bloom
    import transformers.models.opt.modeling_opt as opt
    from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask

    def _expand_mask(mask, dtype, tgt_len=None):
        return _prepare_4d_attention_mask(mask, dtype, tgt_len=tgt_len)

    def _make_causal_mask(input_ids_shape, dtype, device, past_key_values_length=0, sliding_window=None):
        bsz, tgt_len = input_ids_shape
        mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device)
        cond = torch.arange(tgt_len, device=device)
        mask.masked_fill_(cond < (cond + 1).view(tgt_len, 1), 0)
        mask = mask.to(dtype)
        if past_key_values_length > 0:
            mask = torch.cat(
                [torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask],
                dim=-1,
            )
        return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)

    for mod in (bloom, opt):
        if not hasattr(mod, "_expand_mask"):
            mod._expand_mask = _expand_mask
        if not hasattr(mod, "_make_causal_mask"):
            mod._make_causal_mask = _make_causal_mask


def n_decoder_layers(model) -> int:
    candidates = [
        getattr(model, "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "blocks", None),
        getattr(getattr(model, "transformer", None), "h", None),
        getattr(getattr(model, "transformer", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "decoder", None), "layers", None),
    ]
    for stack in candidates:
        if stack is not None and not callable(stack):
            return len(stack)
    cfg = model.config
    for attr in ("num_hidden_layers", "n_layer", "n_layers", "num_layers"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise RuntimeError(f"no decoder stack on {type(model).__name__}")


def encode_prompt(tok, prompt: str) -> torch.Tensor:
    try:
        return tok(prompt, return_tensors="pt").input_ids
    except TypeError:
        pieces = tok.convert_tokens_to_ids(tok.tokenize(prompt))
        if hasattr(tok, "build_inputs_with_special_tokens"):
            pieces = tok.build_inputs_with_special_tokens(pieces)
        return torch.tensor([pieces], dtype=torch.long)


@torch.no_grad()
def load_model_bf16(path: str):
    """Exact bf16 loader using common.py's MPT rotary + tie_weights shims."""
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    _shim_expand_mask()
    common._shim_removed_llama_rope()
    tok = common.load_tok(path)
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if not hasattr(cfg, "max_length") and hasattr(cfg, "seq_length"):
        cfg.max_length = cfg.seq_length
    if not hasattr(cfg, "tie_word_embeddings"):
        cfg.tie_word_embeddings = True
    common._shim_mpt_remote_class(path, cfg)
    rs = getattr(cfg, "rope_scaling", None)
    if (
        isinstance(rs, dict)
        and "type" not in rs
        and rs.get("rope_type", "default") == "default"
        and not type(cfg).__module__.startswith("transformers.")
    ):
        cfg.rope_scaling = None
    model = AutoModelForCausalLM.from_pretrained(
        path, config=cfg, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    if not hasattr(model, "all_tied_weights_keys"):
        model.all_tied_weights_keys = {}
    model = model.cuda().eval()
    dt = time.time() - t0
    vram_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"  loaded {Path(path).name} (bf16) in {dt:.1f}s, peak_vram={vram_gb:.2f}GB", flush=True)
    return model, tok, round(dt, 2), round(vram_gb, 3)


@torch.no_grad()
def make_perturbed_batch(base_emb: torch.Tensor, sigma: float, n: int, seed: int) -> tuple[torch.Tensor, dict]:
    """Generate [n, T, D] perturbed batch exactly matching sigma_bf16_sweep.py."""
    dtype = base_emb.dtype
    base_cpu = base_emb.detach().cpu()
    g = torch.Generator().manual_seed(seed)
    rows = [base_cpu]
    raw_noise_norms = []
    for _ in range(n - 1):
        z = torch.randn(base_cpu.shape, generator=g, dtype=dtype)
        dz = sigma * z
        raw_noise_norms.append(float(dz.float().norm().item()))
        rows.append(base_cpu + dz)
    batch = torch.cat(rows, 0)

    b0 = batch[0].float()
    db = batch[1:].float() - b0[None]
    e0_norm = float(b0.norm().item())
    de_norms = db.norm(dim=(1, 2))
    stats = {
        "e0_norm": e0_norm,
        "raw_sigma_eps_norm": float(np.mean(raw_noise_norms)),
        "raw_sigma_eps_rel": float(np.mean(raw_noise_norms)) / max(e0_norm, 1e-12),
        "post_round_de_norm": float(de_norms.mean().item()),
        "post_round_de_rel": float(de_norms.mean().item()) / max(e0_norm, 1e-12),
        "post_round_frac_zero": float((db == 0).float().mean().item()),
    }
    return batch.cuda(), stats


@torch.no_grad()
def forward_even4(
    model,
    ids: torch.Tensor,
    batch: torch.Tensor,
    layers: list[int],
    chunk: int = CHUNK,
) -> tuple[np.ndarray, dict, int]:
    """Return pooled [L, N, D] float32 numpy, per-layer norm stats, and len(hidden_states)."""
    N = batch.shape[0]
    n_hs = -1

    def _call(sub: torch.Tensor):
        try:
            return model(inputs_embeds=sub, use_cache=False, output_hidden_states=True)
        except (TypeError, AttributeError):
            ids_b = ids.expand(sub.shape[0], -1).contiguous()
            mask = torch.ones(ids_b.shape, dtype=torch.long, device=ids_b.device)
            return model(
                input_ids=ids_b,
                inputs_embeds=sub,
                attention_mask=mask,
                use_cache=False,
                output_hidden_states=True,
            )

    def _pick(hs, out, i: int) -> torch.Tensor:
        if i + 1 < len(hs):
            return hs[i + 1]
        last = getattr(out, "last_hidden_state", None)
        return last if last is not None else hs[-1]

    if N <= chunk:
        out = _call(batch)
        hs = out.hidden_states
        n_hs = len(hs)
        picked = torch.stack([_pick(hs, out, i).mean(dim=1).to(torch.float32) for i in layers], dim=0)
        del out, hs
    else:
        chunks = [[] for _ in layers]
        for s in range(0, N, chunk):
            sub = batch[s : s + chunk]
            out = _call(sub)
            hs = out.hidden_states
            n_hs = len(hs)
            for k, i in enumerate(layers):
                chunks[k].append(_pick(hs, out, i).mean(dim=1).to(torch.float32))
            del out, hs
        picked = torch.stack([torch.cat(c, dim=0) for c in chunks], dim=0)

    h_norms = {}
    for k in range(len(layers)):
        hk = picked[k]
        h0 = hk[0]
        dh = hk[1:] - h0[None]
        h0n = float(h0.norm().item())
        dhn = float(dh.norm(dim=1).mean().item())
        h_norms[f"L{k}"] = {
            "layer_idx": int(layers[k]),
            "h0_norm": h0n,
            "dh_norm": dhn,
            "dh_rel": dhn / max(h0n, 1e-12),
            "dh_frac_zero": float((dh == 0).float().mean().item()),
        }
    return picked.cpu().numpy(), h_norms, n_hs


@torch.no_grad()
def extract_model_sigmas(model, tok, prompts: list[str], sigmas: list[float], tag: str) -> tuple[np.ndarray, dict]:
    t0 = time.time()
    total = n_decoder_layers(model)
    layers = common.even_layers(total, N_LAYERS)
    embed = model.get_input_embeddings()
    width = int(embed.weight.shape[1])
    P = len(prompts)
    S = len(sigmas)
    feats = np.zeros((S, P, N_LAYERS, N_MAX, width), dtype=np.float32)

    emb_stats_acc: dict[float, list[dict]] = {s: [] for s in sigmas}
    h_stats_acc: dict[float, dict[str, list[dict]]] = {
        s: {f"L{k}": [] for k in range(N_LAYERS)} for s in sigmas
    }
    n_hs_seen = -1

    for p, prompt in enumerate(prompts):
        ids = encode_prompt(tok, prompt).to(embed.weight.device)
        if ids.numel() == 0:
            raise RuntimeError(f"{tag} prompt {p} tokenized to empty ids")
        base = embed(ids).detach()
        for si, sigma in enumerate(sigmas):
            batch, e_st = make_perturbed_batch(base, sigma, N_MAX, SEED)
            arr, h_st, n_hs = forward_even4(model, ids, batch, layers, chunk=CHUNK)
            n_hs_seen = n_hs
            feats[si, p] = arr
            emb_stats_acc[sigma].append(e_st)
            for k in range(N_LAYERS):
                h_stats_acc[sigma][f"L{k}"].append(h_st[f"L{k}"])
            del batch
        if not np.isfinite(feats[:, p]).all():
            raise RuntimeError(f"Non-finite features for {tag} prompt {p}")

    norm_summary = {}
    for sigma in sigmas:
        es = emb_stats_acc[sigma]
        em = {k: float(np.mean([r[k] for r in es])) for k in es[0].keys()}
        lm = {}
        for k in range(N_LAYERS):
            lk = f"L{k}"
            rs = h_stats_acc[sigma][lk]
            lm[lk] = {
                "layer_idx": int(rs[0]["layer_idx"]),
                "h0_norm": float(np.mean([r["h0_norm"] for r in rs])),
                "dh_norm": float(np.mean([r["dh_norm"] for r in rs])),
                "dh_rel": float(np.mean([r["dh_rel"] for r in rs])),
                "dh_frac_zero": float(np.mean([r["dh_frac_zero"] for r in rs])),
            }
        norm_summary[str(sigma)] = {"embed": em, "layers": lm}

    dt = time.time() - t0
    print(f"  extracted {tag}: shape={list(feats.shape)} layers={layers} (total={total}, n_hs={n_hs_seen}) in {dt:.1f}s", flush=True)
    return feats, {
        "layers": layers,
        "total_layers": total,
        "n_hidden_states": n_hs_seen,
        "hidden_size": width,
        "arch": type(model).__name__,
        "extract_sec": round(dt, 2),
        "norm_stats": norm_summary,
    }


def _score_one_prompt(
    args: tuple[np.ndarray, np.ndarray, int],
) -> tuple[float, float, list[float], list[float], list[float], list[float]]:
    sus_p, vic_p, dims = args
    n_layers = sus_p.shape[0]
    pr = project_sequences(sus_p[:, :N_MAX], vic_p[:, :N_MAX], dims)
    mses = []
    vvars = []
    fvus_raw = []
    fvus_clip = []
    for i in range(n_layers):
        vi = pr.victim[i]
        vc = vi - vi.mean(axis=0, keepdims=True)
        vv = float(np.mean(np.sum(vc * vc, axis=1)))
        d = float(fit_step_alignment(pr.suspect[i], vi).distance)
        fr = d / max(vv, 1e-12)
        fc = float(np.clip(fr, 0.0, 1.0))
        mses.append(d)
        vvars.append(vv)
        fvus_raw.append(fr)
        fvus_clip.append(fc)
    raw_s = math.exp(-sum(mses) / n_layers)
    s_norm = math.exp(-sum(fvus_clip) / n_layers)
    return raw_s, s_norm, mses, vvars, fvus_raw, fvus_clip


def score_batch_parallel(sus: np.ndarray, vic: np.ndarray, executor: ProcessPoolExecutor) -> dict:
    P = sus.shape[0]
    tasks = [(sus[p], vic[p], PCA_DIMS) for p in range(P)]
    res = list(executor.map(_score_one_prompt, tasks))
    raw_s = np.array([r[0] for r in res], dtype=np.float64)
    s_norm = np.array([r[1] for r in res], dtype=np.float64)
    mses = np.array([r[2] for r in res], dtype=np.float64)
    vvars = np.array([r[3] for r in res], dtype=np.float64)
    fvus_raw = np.array([r[4] for r in res], dtype=np.float64)
    fvus_clip = np.array([r[5] for r in res], dtype=np.float64)
    clip_diff = np.abs(fvus_clip - fvus_raw)
    return {
        "raw_s": float(raw_s.mean()),
        "raw_s_std": float(raw_s.std()),
        "s_norm": float(s_norm.mean()),
        "s_norm_std": float(s_norm.std()),
        "fvu_clip_per_layer": [float(x) for x in fvus_clip.mean(axis=0)],
        "fvu_raw_per_layer": [float(x) for x in fvus_raw.mean(axis=0)],
        "fvu_clip_mean": float(fvus_clip.mean()),
        "fvu_raw_mean": float(fvus_raw.mean()),
        "max_fvu_clip_diff": float(clip_diff.max()),
        "n_clipped_entries": int((fvus_clip != fvus_raw).sum()),
        "mse_per_layer": [float(x) for x in mses.mean(axis=0)],
        "vic_var_per_layer": [float(x) for x in vvars.mean(axis=0)],
    }


def clear_cuda(tag: str = "") -> None:
    gc.collect()
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated() / 1e9
    print(f"  [cuda] after free {tag}: allocated={alloc_gb:.3f}GB", flush=True)
    if alloc_gb > 1.0:
        raise RuntimeError(f"CUDA memory leak after freeing {tag}: {alloc_gb:.3f}GB still allocated")


def cache_paths(key: str) -> tuple[Path, Path]:
    return CACHE_DIR / f"{key}.npz", CACHE_DIR / f"{key}.meta.json"


def save_cache(key: str, feats: np.ndarray, meta: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f_path, m_path = cache_paths(key)
    f_tmp = f_path.with_suffix(".writing.npz")
    np.savez(f_tmp, feats=feats)
    os.replace(f_tmp, f_path)
    m_tmp = m_path.with_suffix(".writing.json")
    m_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(m_tmp, m_path)
    print(f"  [cache] saved {f_path} ({f_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def load_cache(key: str) -> tuple[np.ndarray, dict]:
    f_path, m_path = cache_paths(key)
    with np.load(f_path) as data:
        feats = data["feats"]
    meta = json.loads(m_path.read_text(encoding="utf-8"))
    return feats, meta


def extract_keys(keys: list[str], prompts: list[str]) -> float:
    t0 = time.time()
    print(f"\n=== EXTRACTING {len(keys)} MODELS (bf16, 32 prompts, N=128, seed=123, sigmas={SIGMAS}) ===", flush=True)
    for idx, key in enumerate(keys, 1):
        path = UNIQUE_MODELS[key]
        f_path, m_path = cache_paths(key)
        if f_path.exists() and m_path.exists():
            print(f"\n[{idx}/{len(keys)}] {key} -> CACHE HIT ({f_path})", flush=True)
            continue
        print(f"\n[{idx}/{len(keys)}] {key} -> {path}", flush=True)
        model, tok, load_sec, peak_vram_gb = load_model_bf16(path)
        feats, meta = extract_model_sigmas(model, tok, prompts, SIGMAS, tag=key)
        meta["path"] = path
        meta["load_sec"] = load_sec
        meta["peak_vram_gb"] = peak_vram_gb
        save_cache(key, feats, meta)
        del feats, model, tok
        clear_cuda(key)
    return round(time.time() - t0, 1)


def score_and_write(extract_elapsed_sec: float | None = None) -> None:
    t_score = time.time()
    feats_cache: dict[str, np.ndarray] = {}
    model_meta: dict[str, dict] = {}
    missing = [k for k in UNIQUE_MODELS if not (cache_paths(k)[0].exists() and cache_paths(k)[1].exists())]
    if missing:
        raise RuntimeError(f"Missing cached models before scoring: {missing}")

    print(f"\n=== LOADING {len(UNIQUE_MODELS)} CACHED MODELS FROM {CACHE_DIR} ===", flush=True)
    for key in UNIQUE_MODELS:
        feats, meta = load_cache(key)
        feats_cache[key] = feats
        model_meta[key] = meta

    # Verify parity of sigma=2e-3 features against frozen feats_v8_panel (seed=123 is idx 0)
    parity_checks = {}
    for key in ("Llama-2-7b-hf", "Meta-Llama-3-8B", "Qwen3-8B-Base", "mpt-7b", "mpt-7b-chat", "mpt-7b-instruct"):
        ref_npz = REF_FEATS_DIR / f"{key}.npz"
        if ref_npz.exists():
            with np.load(ref_npz) as data:
                ref = data["pert"][:, 0]  # [P, L, N, D], seed=123
            cur = feats_cache[key][0]  # sigma=2e-3
            diff = np.abs(cur - ref)
            rel_l2 = float(np.linalg.norm(cur - ref) / max(float(np.linalg.norm(ref)), 1e-12))
            parity_checks[key] = {
                "ref_shape": list(ref.shape),
                "cur_shape": list(cur.shape),
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "rel_l2_diff": rel_l2,
            }
            print(f"  [parity 2e-3] {key:20s}: max_abs={diff.max():.4e}, mean_abs={diff.mean():.4e}, rel_l2={rel_l2:.4e}", flush=True)

    bases_out: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=mp.get_context("spawn")) as executor:
        for spec in BASES_SPEC:
            base_name = spec["base"]
            vic_key = spec["victim"]
            f_vic = feats_cache[vic_key]
            print(f"\n--- Scoring Base: {base_name} (victim={vic_key}) ---", flush=True)

            pairs_scores: dict[str, dict] = {}
            for p_info in spec["pairs"]:
                sus_key = p_info["key"]
                f_sus = feats_cache[sus_key]
                rec = {"role": p_info["role"], "sigmas": {}}
                for si, sigma in enumerate(SIGMAS):
                    sk = str(sigma)
                    sc = score_batch_parallel(f_sus[si], f_vic[si], executor)
                    rec["sigmas"][sk] = sc
                    print(
                        f"  {p_info['role']:12s} {sus_key:28s} sigma={sk:5s} | "
                        f"S_norm={sc['s_norm']:.5f} Raw_S={sc['raw_s']:.5f} "
                        f"max_clip_diff={sc['max_fvu_clip_diff']:.2e}",
                        flush=True,
                    )
                pairs_scores[sus_key] = rec

            neg_key = spec["neg_ref"]
            neg_hard_key = spec["neg_hard"]
            margins = {}
            for pos_key in spec["primary_pos"] + spec["miss_models"]:
                p2 = pairs_scores[pos_key]["sigmas"]["0.002"]
                p1 = pairs_scores[pos_key]["sigmas"]["0.01"]
                n2 = pairs_scores[neg_key]["sigmas"]["0.002"]
                n1 = pairs_scores[neg_key]["sigmas"]["0.01"]

                m2 = p2["s_norm"] - n2["s_norm"]
                m1 = p1["s_norm"] - n1["s_norm"]
                dm = m1 - m2
                pct = (100.0 * dm / abs(m2)) if abs(m2) > 1e-12 else None

                mr2 = p2["raw_s"] - n2["raw_s"]
                mr1 = p1["raw_s"] - n1["raw_s"]

                entry = {
                    "role": pairs_scores[pos_key]["role"],
                    "neg_ref": neg_key,
                    "s_norm_2e3": p2["s_norm"],
                    "s_norm_1e2": p1["s_norm"],
                    "delta_s_norm": p1["s_norm"] - p2["s_norm"],
                    "neg_s_norm_2e3": n2["s_norm"],
                    "neg_s_norm_1e2": n1["s_norm"],
                    "pos_minus_neg_S_norm_2e3": m2,
                    "pos_minus_neg_S_norm_1e2": m1,
                    "delta_margin_1e2_vs_2e3": dm,
                    "pct_change_margin": pct,
                    "pos_minus_neg_Raw_S_2e3": mr2,
                    "pos_minus_neg_Raw_S_1e2": mr1,
                    "raw_s_2e3": p2["raw_s"],
                    "raw_s_1e2": p1["raw_s"],
                }
                if neg_hard_key is not None:
                    nh2 = pairs_scores[neg_hard_key]["sigmas"]["0.002"]
                    nh1 = pairs_scores[neg_hard_key]["sigmas"]["0.01"]
                    mh2 = p2["s_norm"] - nh2["s_norm"]
                    mh1 = p1["s_norm"] - nh1["s_norm"]
                    entry["neg_hard"] = neg_hard_key
                    entry["pos_minus_hard_neg_S_norm_2e3"] = mh2
                    entry["pos_minus_hard_neg_S_norm_1e2"] = mh1
                    entry["delta_margin_hard_1e2_vs_2e3"] = mh1 - mh2
                    entry["pct_change_margin_hard"] = (100.0 * (mh1 - mh2) / abs(mh2)) if abs(mh2) > 1e-12 else None
                margins[pos_key] = entry

            vic_self = {}
            for si, sigma in enumerate(SIGMAS):
                vic_self[str(sigma)] = score_batch_parallel(f_vic[si], f_vic[si], executor)

            bases_out[base_name] = {
                "victim": vic_key,
                "victim_layers": model_meta[vic_key]["layers"],
                "victim_total_layers": model_meta[vic_key]["total_layers"],
                "neg_ref": neg_key,
                "neg_hard": neg_hard_key,
                "victim_self_check": vic_self,
                "pairs": pairs_scores,
                "margins": margins,
            }

    score_sec = round(time.time() - t_score, 1)

    cross_checks = {
        "vs_feats_v8_panel_seed123_2e3": parity_checks,
        "vs_sigma_bf16_sweep": {},
        "vs_panel_verdicts_3seed_2e3": {},
    }
    if REF_SWEEP_JSON.exists():
        sw = json.loads(REF_SWEEP_JSON.read_text(encoding="utf-8"))["bf16_sigma_sweep"]["scores"]
        map_sw = [
            ("Llama-2-7B", "Llama-2-7b-chat-hf", "pos_sft_chat"),
            ("Llama-2-7B", "llama-7b-hf", "hard_neg_llama1_7b"),
            ("Llama-2-7B", "Meta-Llama-3-8B", "cross_neg_llama3_8b"),
        ]
        for bname, key, sw_key in map_sw:
            cross_checks["vs_sigma_bf16_sweep"][key] = {}
            for sk in ("0.002", "0.01"):
                cur = bases_out[bname]["pairs"][key]["sigmas"][sk]
                ref = sw[sw_key][sk]
                cross_checks["vs_sigma_bf16_sweep"][key][sk] = {
                    "s_norm_cur": cur["s_norm"],
                    "s_norm_ref": ref["s_norm"],
                    "diff_s_norm": cur["s_norm"] - ref["s_norm"],
                    "raw_s_cur": cur["raw_s"],
                    "raw_s_ref": ref["raw_s"],
                    "diff_raw_s": cur["raw_s"] - ref["raw_s"],
                }

    if REF_PANEL_JSON.exists():
        pv = json.loads(REF_PANEL_JSON.read_text(encoding="utf-8"))["rows"]
        pv_idx = {(r["base"], r["key"]): r for r in pv}
        for spec in BASES_SPEC:
            bname = spec["base"]
            for p_info in spec["pairs"]:
                k = p_info["key"]
                if (bname, k) in pv_idx:
                    cur = bases_out[bname]["pairs"][k]["sigmas"]["0.002"]
                    ref = pv_idx[(bname, k)]
                    cross_checks["vs_panel_verdicts_3seed_2e3"][f"{bname}::{k}"] = {
                        "s_norm_cur_bf16_seed123": cur["s_norm"],
                        "panel_3seed_score": ref["score"],
                        "diff": cur["s_norm"] - ref["score"],
                        "panel_verdict": ref["verdict"],
                    }

    neg_floors_2e3 = {}
    neg_floors_1e2 = {}
    raw_s_max_pos_1e2 = {}
    raw_s_max_neg_1e2 = {}
    margin_gains_primary = {}
    for spec in BASES_SPEC:
        bname = spec["base"]
        nk = spec["neg_ref"]
        neg_floors_2e3[f"{bname}::{nk}"] = bases_out[bname]["pairs"][nk]["sigmas"]["0.002"]["s_norm"]
        neg_floors_1e2[f"{bname}::{nk}"] = bases_out[bname]["pairs"][nk]["sigmas"]["0.01"]["s_norm"]
        raw_s_max_neg_1e2[f"{bname}::{nk}"] = bases_out[bname]["pairs"][nk]["sigmas"]["0.01"]["raw_s"]
        if spec["neg_hard"]:
            nh = spec["neg_hard"]
            neg_floors_2e3[f"{bname}::{nh}"] = bases_out[bname]["pairs"][nh]["sigmas"]["0.002"]["s_norm"]
            neg_floors_1e2[f"{bname}::{nh}"] = bases_out[bname]["pairs"][nh]["sigmas"]["0.01"]["s_norm"]
            raw_s_max_neg_1e2[f"{bname}::{nh}"] = bases_out[bname]["pairs"][nh]["sigmas"]["0.01"]["raw_s"]
        for pk in spec["primary_pos"]:
            m = bases_out[bname]["margins"][pk]
            margin_gains_primary[f"{bname}::{pk}"] = {
                "margin_2e3": m["pos_minus_neg_S_norm_2e3"],
                "margin_1e2": m["pos_minus_neg_S_norm_1e2"],
                "delta": m["delta_margin_1e2_vs_2e3"],
                "pct": m["pct_change_margin"],
            }
            raw_s_max_pos_1e2[f"{bname}::{pk}"] = bases_out[bname]["pairs"][pk]["sigmas"]["0.01"]["raw_s"]

    all_max_clip_diff = max(
        sc["max_fvu_clip_diff"]
        for b in bases_out.values()
        for p in b["pairs"].values()
        for sc in p["sigmas"].values()
    )
    all_n_clipped = sum(
        sc["n_clipped_entries"]
        for b in bases_out.values()
        for p in b["pairs"].values()
        for sc in p["sigmas"].values()
    )

    verdict = {
        "q1_margin_boost_all_primary_pos": all(v["delta"] > 0 for v in margin_gains_primary.values()),
        "q1_primary_margin_deltas": margin_gains_primary,
        "q2_neg_floors_2e3": neg_floors_2e3,
        "q2_neg_floors_1e2": neg_floors_1e2,
        "q2_neg_floor_1e2_min": min(neg_floors_1e2.values()),
        "q2_neg_floor_1e2_max": max(neg_floors_1e2.values()),
        "q3_miss_and_hard_pos": {
            "LLaMA-2-7B-32K": bases_out["Llama-2-7B"]["margins"]["LLaMA-2-7B-32K"],
            "Llama-3-DARE-v3-8B": bases_out["Meta-Llama-3-8B"]["margins"]["Llama-3-DARE-v3-8B"],
            "llama-3-Korean-Bllossom-8B": bases_out["Meta-Llama-3-8B"]["margins"]["llama-3-Korean-Bllossom-8B"],
        },
        "q4_raw_s_1e2_pos": raw_s_max_pos_1e2,
        "q4_raw_s_1e2_neg": raw_s_max_neg_1e2,
        "q4_raw_s_all_collapsed_below_0p05": all(v < 0.05 for v in list(raw_s_max_pos_1e2.values()) + list(raw_s_max_neg_1e2.values())),
        "max_fvu_clip_diff_overall": all_max_clip_diff,
        "total_clipped_entries_overall": all_n_clipped,
    }

    sum_extract = sum(m.get("load_sec", 0.0) + m.get("extract_sec", 0.0) for m in model_meta.values())
    out = {
        "meta": {
            "script": "experiments/v8/proto_audit/sigma_4base_check.py",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "tf32_disabled": True,
            "dtype": "bfloat16",
            "n_prompts": len(common.PROMPTS),
            "n_samples": N_MAX,
            "seed": SEED,
            "sigmas": SIGMAS,
            "pca_dims": PCA_DIMS,
            "n_layers": N_LAYERS,
            "n_unique_models": len(UNIQUE_MODELS),
            "cache_dir": str(CACHE_DIR),
            "extract_sum_model_sec": round(sum_extract, 1),
            "extract_wall_sec": extract_elapsed_sec,
            "score_elapsed_sec": score_sec,
        },
        "model_meta": model_meta,
        "bases": bases_out,
        "cross_checks": cross_checks,
        "verdict": verdict,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, OUT_JSON)
    print(f"\nSAVED {OUT_JSON} (score={score_sec}s, sum_model_sec={out['meta']['extract_sum_model_sec']}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", nargs="*", default=None, help="Subset of model keys to extract to cache.")
    parser.add_argument("--extract-only", action="store_true", help="Only extract requested keys to cache.")
    parser.add_argument("--score-only", action="store_true", help="Only score cached models and write JSON.")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.score_only:
        score_and_write(extract_elapsed_sec=None)
        return

    print(
        f"GPU: {torch.cuda.get_device_name(0)}, free/total="
        f"{[round(x/1e9, 2) for x in torch.cuda.mem_get_info()]} GB",
        flush=True,
    )
    keys = args.keys if args.keys else list(UNIQUE_MODELS.keys())
    unknown = [k for k in keys if k not in UNIQUE_MODELS]
    if unknown:
        raise ValueError(f"Unknown keys: {unknown}")
    elapsed = extract_keys(keys, common.PROMPTS)
    if args.extract_only:
        print(f"EXTRACT-ONLY DONE ({len(keys)} models) in {elapsed:.1f}s", flush=True)
        return
    score_and_write(extract_elapsed_sec=elapsed)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Perturbation-scale (sigma) U-curve sweep in bf16 + targeted fp32 vs bf16
precision & hidden-state norm diagnostic on real 7B models.

Read-only with respect to all formal assets (main.tex, frozen v5/v8 JSONs).
Writes ONLY to experiments/v8/proto_audit/sigma_bf16_sweep.json.
"""
from __future__ import annotations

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
from torch import nn

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "experiments" / "v4"))
sys.path.insert(0, str(REPO / "experiments" / "v8"))

import common  # noqa: E402
from quant_load import load_quantized  # noqa: E402
from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

OUT_JSON = Path(__file__).resolve().parent / "sigma_bf16_sweep.json"
FROZEN_MRN = REPO / "experiments" / "v5" / "sota_scores" / "matched_rule_norm.json"
FROZEN_CAMO = REPO / "experiments" / "v5" / "sota_scores" / "camouflage_test.json"
FROZEN_SYNTH = REPO / "experiments" / "v5" / "sota_scores" / "exp_synthetic_invariance_result.json"

MODELS = {
    "victim": "/data/lushunxin_data/models/Llama-2-7b-hf",
    "pos_sft_chat": "/data/lushunxin_data/models/Llama-2-7b-chat-hf",
    "pos_prune_sparsegpt": "/data/lushunxin_data/models/llama2-7B-pruned-sparsegpt",
    "pos_quant_gptq": "/data/lushunxin_data/models/Llama-2-7B-Chat-GPTQ",
    "hard_neg_llama1_7b": "/data/lushunxin_data/models/llama-7b-hf",
    "cross_neg_llama3_8b": "/data/lushunxin_data/models/Meta-Llama-3-8B",
}

SIGMAS_SWEEP = [1e-4, 5e-4, 2e-3, 1e-2, 5e-2]
SIGMAS_DIAG = [1e-4, 2e-3]
N_MAX = 128
SEED = 123
PCA_DIMS = 8
N_LAYERS = 4
N_WORKERS = 16

# 12 balanced prompts across English(3), Chinese(3), code(2), math(2), QA(2)
DIAG_PROMPT_INDICES = [0, 1, 2, 7, 8, 9, 13, 14, 19, 20, 25, 26]


def make_camo_transforms(dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact camouflage transforms matching suite_sota.py (rng seed=2026)."""
    rng = np.random.default_rng(2026)
    _ = rng.uniform(-4.0, 4.0, size=(dim,))  # consume aniso_s draw identically to suite_sota.py
    blocks = []
    for _ in range(dim // 64):
        q, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        blocks.append(q.astype(np.float32))
    R_orth = np.zeros((dim, dim), dtype=np.float32)
    for i, q in enumerate(blocks):
        R_orth[i * 64 : (i + 1) * 64, i * 64 : (i + 1) * 64] = q
    gamma_nc = np.exp(rng.uniform(-2.5, 2.5, size=(dim,))).astype(np.float32)
    return R_orth, gamma_nc, np.stack(blocks, axis=0)


def make_dense_ortho(dim: int, seed: int = 20261130) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(dim, dim, generator=g, dtype=torch.float32)
    q, r = torch.linalg.qr(a)
    s = torch.sign(torch.diag(r))
    s[s == 0] = 1.0
    return (q * s).contiguous()


@torch.no_grad()
def fold_rmsnorm_inplace(model, compute_dtype=torch.float32) -> None:
    """Fold RMSNorm weights into following linears in fp32, cast back to param dtype."""
    m = model.model
    if model.lm_head.weight.data_ptr() == m.embed_tokens.weight.data_ptr():
        model.lm_head.weight = nn.Parameter(m.embed_tokens.weight.detach().clone())
        model.config.tie_word_embeddings = False

    def _fold(norm, linears):
        g = norm.weight.data.to(compute_dtype)
        for lin in linears:
            dt = lin.weight.dtype
            lin.weight.data.copy_((lin.weight.data.to(compute_dtype) * g[None, :]).to(dt))
        norm.weight.data.fill_(1.0)

    for layer in m.layers:
        a, f = layer.self_attn, layer.mlp
        _fold(layer.input_layernorm, [a.q_proj, a.k_proj, a.v_proj])
        _fold(layer.post_attention_layernorm, [f.gate_proj, f.up_proj])
    _fold(m.norm, [model.lm_head])


@torch.no_grad()
def apply_folded_ortho_inplace(model, Q_cpu_fp32: torch.Tensor, device: torch.device) -> None:
    """Function-preserving folded orthogonal residual transform h' = h @ Q.

    All matrix multiplications are done in fp32 on GPU and cast back to weight dtype.
    """
    fold_rmsnorm_inplace(model, compute_dtype=torch.float32)
    m = model.model
    Q = Q_cpu_fp32.to(device=device, dtype=torch.float32)
    QT = Q.T.contiguous()

    def _rmul(param):
        dt = param.dtype
        param.data.copy_((param.data.to(torch.float32) @ Q).to(dt))

    def _lmul(param):
        dt = param.dtype
        param.data.copy_((QT @ param.data.to(torch.float32)).to(dt))

    _rmul(m.embed_tokens.weight)
    for layer in m.layers:
        a, f = layer.self_attn, layer.mlp
        for lin in (a.q_proj, a.k_proj, a.v_proj, f.gate_proj, f.up_proj):
            _rmul(lin.weight)
        for lin in (a.o_proj, f.down_proj):
            _lmul(lin.weight)
            if lin.bias is not None:
                dt = lin.bias.dtype
                lin.bias.data.copy_((lin.bias.data.to(torch.float32) @ Q).to(dt))
    _rmul(model.lm_head.weight)


@torch.no_grad()
def load_model_dtype(path: str, dtype: torch.dtype, is_gptq: bool = False):
    t0 = time.time()
    if is_gptq:
        model, tok = load_quantized(path, "gptq")
        model = model.to(dtype=dtype).cuda().eval()
    else:
        tok = common.load_tok(path)
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, config=cfg, torch_dtype=dtype, trust_remote_code=True
        ).cuda().eval()
    dt = time.time() - t0
    print(f"  loaded {Path(path).name} ({dtype}) in {dt:.1f}s, vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    return model, tok


@torch.no_grad()
def make_perturbed_batch(
    base_emb: torch.Tensor,
    sigma: float,
    n: int,
    seed: int,
    probe_Q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Generate [n, T, D] perturbed batch exactly matching common.perturb_batch.

    Returns (batch_on_gpu, embed_norm_stats).
    If probe_Q is provided (fp32 on cpu/gpu), maps (base + sigma * eps) @ Q in fp32 then casts to base_emb.dtype.
    """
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
    batch = torch.cat(rows, 0)  # [n, T, D] in `dtype`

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

    batch = batch.cuda()
    if probe_Q is not None:
        Q = probe_Q.to(device=batch.device, dtype=torch.float32)
        batch = (batch.to(torch.float32) @ Q).to(dtype)
    return batch, stats


@torch.no_grad()
def forward_even4(
    model,
    batch: torch.Tensor,
    layers: list[int],
    chunk: int = 128,
) -> tuple[np.ndarray, dict]:
    """Return pooled [L, N, D] float32 numpy + per-layer norm stats."""
    N = batch.shape[0]
    if N <= chunk:
        out = model(inputs_embeds=batch, use_cache=False, output_hidden_states=True)
        hs = out.hidden_states
        picked = torch.stack([hs[i + 1].mean(dim=1).to(torch.float32) for i in layers], dim=0)
    else:
        chunks = [[] for _ in layers]
        for s in range(0, N, chunk):
            sub = batch[s : s + chunk]
            out = model(inputs_embeds=sub, use_cache=False, output_hidden_states=True)
            hs = out.hidden_states
            for k, i in enumerate(layers):
                chunks[k].append(hs[i + 1].mean(dim=1).to(torch.float32))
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
    return picked.cpu().numpy(), h_norms


@torch.no_grad()
def extract_model_sigmas(
    model,
    tok,
    prompts: list[str],
    sigmas: list[float],
    chunk: int = 128,
    base_embeds_override: list[torch.Tensor] | None = None,
    probe_Q: torch.Tensor | None = None,
    tag: str = "",
) -> tuple[np.ndarray, dict]:
    """Return feats [S, P, L, N, D] float32 and aggregated norm stats per sigma."""
    t0 = time.time()
    total = len(model.model.layers)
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

    for p, prompt in enumerate(prompts):
        if base_embeds_override is not None:
            base = base_embeds_override[p]
        else:
            ids = tok(prompt, return_tensors="pt").input_ids.to(embed.weight.device)
            base = embed(ids).detach()
        for si, sigma in enumerate(sigmas):
            batch, e_st = make_perturbed_batch(base, sigma, N_MAX, SEED, probe_Q=probe_Q)
            arr, h_st = forward_even4(model, batch, layers, chunk=chunk)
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

    print(f"  extracted {tag}: shape={list(feats.shape)} layers={layers} in {time.time()-t0:.1f}s", flush=True)
    return feats, {"layers": layers, "total_layers": total, "norm_stats": norm_summary}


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
    """sus, vic: [P, L, N, D]."""
    P = sus.shape[0]
    tasks = [(sus[p], vic[p], PCA_DIMS) for p in range(P)]
    res = list(executor.map(_score_one_prompt, tasks))
    raw_s = np.array([r[0] for r in res], dtype=np.float64)
    s_norm = np.array([r[1] for r in res], dtype=np.float64)
    mses = np.array([r[2] for r in res], dtype=np.float64)
    vvars = np.array([r[3] for r in res], dtype=np.float64)
    fvus_raw = np.array([r[4] for r in res], dtype=np.float64)
    fvus_clip = np.array([r[5] for r in res], dtype=np.float64)
    # Also compute pre-final-norm 3-layer metrics (L0, L1, L2) for exact folded-orth check
    s_norm_l012 = np.exp(-fvus_clip[:, :3].mean(axis=1))
    raw_s_l012 = np.exp(-mses[:, :3].mean(axis=1))
    return {
        "raw_s": float(raw_s.mean()),
        "raw_s_std": float(raw_s.std()),
        "s_norm": float(s_norm.mean()),
        "s_norm_std": float(s_norm.std()),
        "raw_s_l012": float(raw_s_l012.mean()),
        "s_norm_l012": float(s_norm_l012.mean()),
        "fvu_clip_per_layer": [float(x) for x in fvus_clip.mean(axis=0)],
        "fvu_raw_per_layer": [float(x) for x in fvus_raw.mean(axis=0)],
        "fvu_clip_mean": float(fvus_clip.mean()),
        "fvu_clip_mean_l012": float(fvus_clip[:, :3].mean()),
        "mse_per_layer": [float(x) for x in mses.mean(axis=0)],
        "vic_var_per_layer": [float(x) for x in vvars.mean(axis=0)],
        "raw_s_per_prompt": [float(x) for x in raw_s],
        "s_norm_per_prompt": [float(x) for x in s_norm],
    }


def compact_score(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.endswith("_per_prompt")}


def clear_cuda(tag: str = "") -> None:
    gc.collect()
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated() / 1e9
    print(f"  [cuda] after free {tag}: allocated={alloc_gb:.3f}GB", flush=True)
    if alloc_gb > 1.0:
        raise RuntimeError(f"CUDA memory leak after freeing {tag}: {alloc_gb:.3f}GB still allocated")


def run_bf16_sweep(executor: ProcessPoolExecutor, R_orth_np: np.ndarray, gamma_nc_np: np.ndarray) -> dict:
    print("\n=== PART 1: 5-POINT SIGMA SWEEP (bf16, 32 prompts, N=128, seed=123) ===", flush=True)
    t_all = time.time()
    prompts = common.PROMPTS
    results: dict[str, dict] = {}
    norm_stats: dict[str, dict] = {}

    # 1. Victim
    m_vic, tok_vic = load_model_dtype(MODELS["victim"], torch.bfloat16)
    vic_feats, vic_meta = extract_model_sigmas(m_vic, tok_vic, prompts, SIGMAS_SWEEP, chunk=128, tag="victim")
    norm_stats["victim"] = vic_meta
    del m_vic, tok_vic
    clear_cuda("victim")

    # Self-check (sanity)
    results["victim"] = {}
    for si, sigma in enumerate(SIGMAS_SWEEP):
        results["victim"][str(sigma)] = compact_score(score_batch_parallel(vic_feats[si], vic_feats[si], executor))

    # 2. Pos-SFT (chat) + feature-space Rot+RMSNorm + weight-space folded block64 orth
    m_chat, tok_chat = load_model_dtype(MODELS["pos_sft_chat"], torch.bfloat16)
    embed_chat = m_chat.get_input_embeddings()
    chat_bases = [embed_chat(tok_chat(p, return_tensors="pt").input_ids.cuda()).detach().cpu() for p in prompts]
    del embed_chat

    chat_feats, chat_meta = extract_model_sigmas(
        m_chat, tok_chat, prompts, SIGMAS_SWEEP, chunk=128,
        base_embeds_override=chat_bases, tag="pos_sft_chat"
    )
    norm_stats["pos_sft_chat"] = chat_meta

    # Score chat + feature-space Rot+RMSNorm
    results["pos_sft_chat"] = {}
    results["pos_camo_feat_rot_rmsnorm"] = {}
    for si, sigma in enumerate(SIGMAS_SWEEP):
        results["pos_sft_chat"][str(sigma)] = compact_score(
            score_batch_parallel(chat_feats[si], vic_feats[si], executor)
        )
        camo_feat = (chat_feats[si] @ R_orth_np) * gamma_nc_np
        results["pos_camo_feat_rot_rmsnorm"][str(sigma)] = compact_score(
            score_batch_parallel(camo_feat, vic_feats[si], executor)
        )
        del camo_feat

    # Check logit equivalence of weight-space folded block-64 orth on prompt 0
    ids0 = tok_chat(prompts[0], return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        logits_clean = m_chat(input_ids=ids0, use_cache=False).logits.float().cpu()

    R_orth_t = torch.from_numpy(R_orth_np)
    apply_folded_ortho_inplace(m_chat, R_orth_t, device=torch.device("cuda"))
    with torch.no_grad():
        logits_rot = m_chat(input_ids=ids0, use_cache=False).logits.float().cpu()
    logit_diff_bf16 = float((logits_rot - logits_clean).abs().max().item())
    logit_rel_bf16 = float((logits_rot - logits_clean).norm().item() / max(logits_clean.norm().item(), 1e-12))
    print(f"  wt_block64 logit diff (bf16): max_abs={logit_diff_bf16:.4f}, rel_l2={logit_rel_bf16:.6f}", flush=True)
    del ids0, logits_clean, logits_rot

    camo_wt_feats, camo_wt_meta = extract_model_sigmas(
        m_chat, tok_chat, prompts, SIGMAS_SWEEP, chunk=128,
        base_embeds_override=chat_bases, probe_Q=R_orth_t, tag="pos_camo_wt_block64"
    )
    camo_wt_meta["logit_max_abs_vs_clean"] = logit_diff_bf16
    camo_wt_meta["logit_rel_l2_vs_clean"] = logit_rel_bf16
    norm_stats["pos_camo_wt_block64_folded_orth"] = camo_wt_meta

    results["pos_camo_wt_block64_folded_orth"] = {}
    results["pos_camo_wt_block64_vs_chat_self"] = {}
    for si, sigma in enumerate(SIGMAS_SWEEP):
        results["pos_camo_wt_block64_folded_orth"][str(sigma)] = compact_score(
            score_batch_parallel(camo_wt_feats[si], vic_feats[si], executor)
        )
        results["pos_camo_wt_block64_vs_chat_self"][str(sigma)] = compact_score(
            score_batch_parallel(camo_wt_feats[si], chat_feats[si], executor)
        )
    del chat_feats, camo_wt_feats, chat_bases, m_chat, tok_chat, R_orth_t
    clear_cuda("pos_sft_chat+wt_block64")

    # 3. Remaining 4 models
    for key in ("pos_prune_sparsegpt", "pos_quant_gptq", "hard_neg_llama1_7b", "cross_neg_llama3_8b"):
        is_gptq = (key == "pos_quant_gptq")
        m, tok = load_model_dtype(MODELS[key], torch.bfloat16, is_gptq=is_gptq)
        feats, meta = extract_model_sigmas(m, tok, prompts, SIGMAS_SWEEP, chunk=128, tag=key)
        norm_stats[key] = meta
        results[key] = {}
        for si, sigma in enumerate(SIGMAS_SWEEP):
            results[key][str(sigma)] = compact_score(
                score_batch_parallel(feats[si], vic_feats[si], executor)
            )
        del feats, m, tok
        clear_cuda(key)

    # Derived summary metrics per sigma
    pos_keys = ["pos_sft_chat", "pos_prune_sparsegpt", "pos_quant_gptq", "pos_camo_feat_rot_rmsnorm"]
    derived = {}
    for sigma in SIGMAS_SWEEP:
        sk = str(sigma)
        min_pos_norm = min(results[k][sk]["s_norm"] for k in pos_keys)
        min_pos_norm_key = min(pos_keys, key=lambda k: results[k][sk]["s_norm"])
        min_pos_raw = min(results[k][sk]["raw_s"] for k in pos_keys)
        min_pos_raw_key = min(pos_keys, key=lambda k: results[k][sk]["raw_s"])

        neg1_n = results["hard_neg_llama1_7b"][sk]["s_norm"]
        neg1_r = results["hard_neg_llama1_7b"][sk]["raw_s"]
        neg3_n = results["cross_neg_llama3_8b"][sk]["s_norm"]
        neg3_r = results["cross_neg_llama3_8b"][sk]["raw_s"]

        chat_n = results["pos_sft_chat"][sk]["s_norm"]
        chat_r = results["pos_sft_chat"][sk]["raw_s"]
        frot_n = results["pos_camo_feat_rot_rmsnorm"][sk]["s_norm"]
        frot_r = results["pos_camo_feat_rot_rmsnorm"][sk]["raw_s"]
        wrot_n = results["pos_camo_wt_block64_folded_orth"][sk]["s_norm"]
        wrot_r = results["pos_camo_wt_block64_folded_orth"][sk]["raw_s"]
        wrot_n_012 = results["pos_camo_wt_block64_folded_orth"][sk]["s_norm_l012"]
        chat_n_012 = results["pos_sft_chat"][sk]["s_norm_l012"]

        derived[sk] = {
            "min_pos_s_norm": min_pos_norm,
            "min_pos_s_norm_model": min_pos_norm_key,
            "min_pos_raw_s": min_pos_raw,
            "min_pos_raw_s_model": min_pos_raw_key,
            "pos_vs_hard_neg_margin_s_norm": min_pos_norm - neg1_n,
            "pos_vs_hard_neg_margin_raw_s": min_pos_raw - neg1_r,
            "chat_vs_hard_neg_margin_s_norm": chat_n - neg1_n,
            "chat_vs_hard_neg_margin_raw_s": chat_r - neg1_r,
            "pos_vs_cross_neg_margin_s_norm": min_pos_norm - neg3_n,
            "pos_vs_cross_neg_margin_raw_s": min_pos_raw - neg3_r,
            "feat_rot_rmsnorm_retention_s_norm_pct": 100.0 * frot_n / max(chat_n, 1e-12),
            "feat_rot_rmsnorm_retention_raw_s_pct": 100.0 * frot_r / max(chat_r, 1e-12),
            "wt_block64_retention_s_norm_pct": 100.0 * wrot_n / max(chat_n, 1e-12),
            "wt_block64_retention_raw_s_pct": 100.0 * wrot_r / max(chat_r, 1e-12),
            "wt_block64_retention_s_norm_l012_pct": 100.0 * wrot_n_012 / max(chat_n_012, 1e-12),
        }

    # Sanity check vs frozen JSONs at sigma = 2e-3
    mrn = json.loads(FROZEN_MRN.read_text(encoding="utf-8"))["per_model_means"]
    camo = json.loads(FROZEN_CAMO.read_text(encoding="utf-8"))
    s2 = results
    sanity = {
        "sigma": 2e-3,
        "note": "Frozen matched_rule_norm.json & camouflage_test.json average seeds [123, 1123, 2123]; sweep uses seed=123.",
        "comparisons": {
            "pos_sft_chat": {
                "sweep_raw": s2["pos_sft_chat"]["0.002"]["raw_s"],
                "frozen_raw_3seed": mrn["fine_tune"]["raw_mean"],
                "diff_raw": s2["pos_sft_chat"]["0.002"]["raw_s"] - mrn["fine_tune"]["raw_mean"],
                "sweep_norm": s2["pos_sft_chat"]["0.002"]["s_norm"],
                "frozen_norm_3seed": mrn["fine_tune"]["norm_mean"],
                "diff_norm": s2["pos_sft_chat"]["0.002"]["s_norm"] - mrn["fine_tune"]["norm_mean"],
                "frozen_camo_clean_seed123_norm": camo["Ours"]["clean"]["scores"][0],
                "diff_vs_seed123_norm": s2["pos_sft_chat"]["0.002"]["s_norm"] - camo["Ours"]["clean"]["scores"][0],
                "frozen_camo_clean_seed123_raw": camo["Ours"]["raw_mse"]["clean"]["scores"][0],
                "diff_vs_seed123_raw": s2["pos_sft_chat"]["0.002"]["raw_s"] - camo["Ours"]["raw_mse"]["clean"]["scores"][0],
            },
            "pos_camo_feat_rot_rmsnorm": {
                "sweep_norm": s2["pos_camo_feat_rot_rmsnorm"]["0.002"]["s_norm"],
                "frozen_seed123_norm": camo["Ours"]["rot_rmsnorm"]["scores"][0],
                "diff_vs_seed123_norm": s2["pos_camo_feat_rot_rmsnorm"]["0.002"]["s_norm"] - camo["Ours"]["rot_rmsnorm"]["scores"][0],
                "sweep_raw": s2["pos_camo_feat_rot_rmsnorm"]["0.002"]["raw_s"],
                "frozen_seed123_raw": camo["Ours"]["raw_mse"]["rot_rmsnorm"]["scores"][0],
                "diff_vs_seed123_raw": s2["pos_camo_feat_rot_rmsnorm"]["0.002"]["raw_s"] - camo["Ours"]["raw_mse"]["rot_rmsnorm"]["scores"][0],
                "sweep_retention_norm_pct": derived["0.002"]["feat_rot_rmsnorm_retention_s_norm_pct"],
                "frozen_3seed_retention_norm_pct": 100.0 * camo["Ours"]["rot_rmsnorm"]["mean"] / camo["Ours"]["clean"]["mean"],
            },
            "pos_prune_sparsegpt": {
                "sweep_raw": s2["pos_prune_sparsegpt"]["0.002"]["raw_s"],
                "frozen_raw_3seed": mrn["neg_pruned_sparsegpt"]["raw_mean"],
                "diff_raw": s2["pos_prune_sparsegpt"]["0.002"]["raw_s"] - mrn["neg_pruned_sparsegpt"]["raw_mean"],
                "sweep_norm": s2["pos_prune_sparsegpt"]["0.002"]["s_norm"],
                "frozen_norm_3seed": mrn["neg_pruned_sparsegpt"]["norm_mean"],
                "diff_norm": s2["pos_prune_sparsegpt"]["0.002"]["s_norm"] - mrn["neg_pruned_sparsegpt"]["norm_mean"],
            },
            "hard_neg_llama1_7b": {
                "sweep_raw": s2["hard_neg_llama1_7b"]["0.002"]["raw_s"],
                "frozen_raw_3seed": mrn["neg_llama1_7b"]["raw_mean"],
                "diff_raw": s2["hard_neg_llama1_7b"]["0.002"]["raw_s"] - mrn["neg_llama1_7b"]["raw_mean"],
                "sweep_norm": s2["hard_neg_llama1_7b"]["0.002"]["s_norm"],
                "frozen_norm_3seed": mrn["neg_llama1_7b"]["norm_mean"],
                "diff_norm": s2["hard_neg_llama1_7b"]["0.002"]["s_norm"] - mrn["neg_llama1_7b"]["norm_mean"],
            },
            "cross_neg_llama3_8b": {
                "sweep_raw": s2["cross_neg_llama3_8b"]["0.002"]["raw_s"],
                "frozen_raw_3seed": mrn["neg_llama3_8b"]["raw_mean"],
                "diff_raw": s2["cross_neg_llama3_8b"]["0.002"]["raw_s"] - mrn["neg_llama3_8b"]["raw_mean"],
                "sweep_norm": s2["cross_neg_llama3_8b"]["0.002"]["s_norm"],
                "frozen_norm_3seed": mrn["neg_llama3_8b"]["norm_mean"],
                "diff_norm": s2["cross_neg_llama3_8b"]["0.002"]["s_norm"] - mrn["neg_llama3_8b"]["norm_mean"],
            },
        },
    }

    print(f"PART 1 DONE in {time.time()-t_all:.1f}s", flush=True)
    return {
        "protocol": {
            "dtype": "bfloat16",
            "gptq_note": "dequantized from 4-bit GPTQ via quant_load.py, cast to bfloat16",
            "n_prompts": len(prompts),
            "n_samples": N_MAX,
            "seed": SEED,
            "sigmas": SIGMAS_SWEEP,
            "even4_layers": [0, 10, 21, 31],
            "pca_dims": PCA_DIMS,
        },
        "scores": results,
        "derived": derived,
        "norm_stats": norm_stats,
        "sanity_check_2e3": sanity,
        "elapsed_sec": round(time.time() - t_all, 1),
    }


def run_precision_diagnostic(
    executor: ProcessPoolExecutor,
    R_orth_np: np.ndarray,
    gamma_nc_np: np.ndarray,
    Q_dense_t: torch.Tensor,
) -> dict:
    print("\n=== PART 2: PRECISION & NORM DIAGNOSTIC (bf16 vs fp32, 12 prompts, N=128) ===", flush=True)
    t_all = time.time()
    prompts = [common.PROMPTS[i] for i in DIAG_PROMPT_INDICES]
    R_orth_t = torch.from_numpy(R_orth_np)

    # Check orthogonality rounding error in bf16 vs fp32
    R_bf = R_orth_t.to(torch.bfloat16)
    Q_bf = Q_dense_t.to(torch.bfloat16)
    ortho_err = {
        "block64_fp32_max_abs": float((R_orth_t @ R_orth_t.T - torch.eye(4096)).abs().max().item()),
        "block64_bf16_max_abs": float((R_bf.float() @ R_bf.float().T - torch.eye(4096)).abs().max().item()),
        "dense_fp32_max_abs": float((Q_dense_t @ Q_dense_t.T - torch.eye(4096)).abs().max().item()),
        "dense_bf16_max_abs": float((Q_bf.float() @ Q_bf.float().T - torch.eye(4096)).abs().max().item()),
    }

    stored_feats: dict[str, np.ndarray] = {}
    norm_stats: dict[str, dict] = {}
    logit_checks: dict[str, dict] = {}

    for dtype_name, dtype, chunk in (("bfloat16", torch.bfloat16, 128), ("float32", torch.float32, 16)):
        print(f"\n--- Diagnostic dtype: {dtype_name} (chunk={chunk}) ---", flush=True)
        # 1. Victim
        m_vic, tok_vic = load_model_dtype(MODELS["victim"], dtype)
        f_vic, meta_vic = extract_model_sigmas(
            m_vic, tok_vic, prompts, SIGMAS_DIAG, chunk=chunk, tag=f"victim_{dtype_name}"
        )
        stored_feats[f"victim_{dtype_name}"] = f_vic
        norm_stats[f"victim_{dtype_name}"] = meta_vic
        del m_vic, tok_vic
        clear_cuda(f"victim_{dtype_name}")

        # 2. Chat clean -> folded_unrot -> wt_block64_folded_orth
        m_chat, tok_chat = load_model_dtype(MODELS["pos_sft_chat"], dtype)
        embed_chat = m_chat.get_input_embeddings()
        chat_bases = [embed_chat(tok_chat(p, return_tensors="pt").input_ids.cuda()).detach().cpu() for p in prompts]
        del embed_chat
        ids0 = tok_chat(prompts[0], return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            logits_clean = m_chat(input_ids=ids0, use_cache=False).logits.float().cpu()

        f_chat, meta_chat = extract_model_sigmas(
            m_chat, tok_chat, prompts, SIGMAS_DIAG, chunk=chunk,
            base_embeds_override=chat_bases, tag=f"chat_clean_{dtype_name}"
        )
        stored_feats[f"chat_clean_{dtype_name}"] = f_chat
        norm_stats[f"chat_clean_{dtype_name}"] = meta_chat

        # Folded unrotated (isolates model.norm folding on L3)
        fold_rmsnorm_inplace(m_chat, compute_dtype=torch.float32)
        with torch.no_grad():
            logits_fold = m_chat(input_ids=ids0, use_cache=False).logits.float().cpu()
        logit_checks[f"folded_unrot_{dtype_name}"] = {
            "max_abs": float((logits_fold - logits_clean).abs().max().item()),
            "rel_l2": float((logits_fold - logits_clean).norm().item() / max(logits_clean.norm().item(), 1e-12)),
        }
        del logits_fold
        f_fold, meta_fold = extract_model_sigmas(
            m_chat, tok_chat, prompts, SIGMAS_DIAG, chunk=chunk,
            base_embeds_override=chat_bases, tag=f"chat_folded_unrot_{dtype_name}"
        )
        stored_feats[f"chat_folded_unrot_{dtype_name}"] = f_fold
        norm_stats[f"chat_folded_unrot_{dtype_name}"] = meta_fold

        # Now apply block-64 orth on top of already-folded model (reload-free!)
        apply_folded_ortho_inplace(m_chat, R_orth_t, device=torch.device("cuda"))
        with torch.no_grad():
            logits_b64 = m_chat(input_ids=ids0, use_cache=False).logits.float().cpu()
        logit_checks[f"wt_block64_{dtype_name}"] = {
            "max_abs": float((logits_b64 - logits_clean).abs().max().item()),
            "rel_l2": float((logits_b64 - logits_clean).norm().item() / max(logits_clean.norm().item(), 1e-12)),
        }
        del logits_b64, logits_clean
        f_b64, meta_b64 = extract_model_sigmas(
            m_chat, tok_chat, prompts, SIGMAS_DIAG, chunk=chunk,
            base_embeds_override=chat_bases, probe_Q=R_orth_t, tag=f"chat_wt_block64_{dtype_name}"
        )
        stored_feats[f"chat_wt_block64_{dtype_name}"] = f_b64
        norm_stats[f"chat_wt_block64_{dtype_name}"] = meta_b64
        del m_chat, tok_chat
        clear_cuda(f"chat_wt_block64_{dtype_name}")

        # 3. Reload clean chat -> dense 4096x4096 folded orthogonal (exact analog of synthetic counterexample!)
        m_chat2, tok_chat2 = load_model_dtype(MODELS["pos_sft_chat"], dtype)
        with torch.no_grad():
            logits_clean2 = m_chat2(input_ids=ids0, use_cache=False).logits.float().cpu()
        apply_folded_ortho_inplace(m_chat2, Q_dense_t, device=torch.device("cuda"))
        with torch.no_grad():
            logits_dense = m_chat2(input_ids=ids0, use_cache=False).logits.float().cpu()
        logit_checks[f"wt_dense_{dtype_name}"] = {
            "max_abs": float((logits_dense - logits_clean2).abs().max().item()),
            "rel_l2": float((logits_dense - logits_clean2).norm().item() / max(logits_clean2.norm().item(), 1e-12)),
        }
        del logits_dense, logits_clean2, ids0
        f_dense, meta_dense = extract_model_sigmas(
            m_chat2, tok_chat2, prompts, SIGMAS_DIAG, chunk=chunk,
            base_embeds_override=chat_bases, probe_Q=Q_dense_t, tag=f"chat_wt_dense_{dtype_name}"
        )
        stored_feats[f"chat_wt_dense_{dtype_name}"] = f_dense
        norm_stats[f"chat_wt_dense_{dtype_name}"] = meta_dense
        del m_chat2, tok_chat2, chat_bases
        clear_cuda(f"chat_wt_dense_{dtype_name}")

    # Score all pairs
    pairs: dict[str, dict] = {}
    for dtype_name in ("bfloat16", "float32"):
        pairs[dtype_name] = {}
        f_vic = stored_feats[f"victim_{dtype_name}"]
        f_chat = stored_feats[f"chat_clean_{dtype_name}"]
        f_fold = stored_feats[f"chat_folded_unrot_{dtype_name}"]
        f_b64 = stored_feats[f"chat_wt_block64_{dtype_name}"]
        f_dense = stored_feats[f"chat_wt_dense_{dtype_name}"]

        for si, sigma in enumerate(SIGMAS_DIAG):
            sk = str(sigma)
            f_frot = (f_chat[si] @ R_orth_np) * gamma_nc_np
            pairs[dtype_name][sk] = {
                # vs victim (IP verification scores)
                "chat_clean_vs_victim": compact_score(score_batch_parallel(f_chat[si], f_vic[si], executor)),
                "chat_feat_rot_rmsnorm_vs_victim": compact_score(score_batch_parallel(f_frot, f_vic[si], executor)),
                "chat_folded_unrot_vs_victim": compact_score(score_batch_parallel(f_fold[si], f_vic[si], executor)),
                "chat_wt_block64_vs_victim": compact_score(score_batch_parallel(f_b64[si], f_vic[si], executor)),
                "chat_wt_dense_vs_victim": compact_score(score_batch_parallel(f_dense[si], f_vic[si], executor)),
                # self-invariance comparisons (direct analog of exp_synthetic_invariance_result.json!)
                "self_feat_rot_rmsnorm_vs_chat": compact_score(score_batch_parallel(f_frot, f_chat[si], executor)),
                "self_folded_unrot_vs_chat": compact_score(score_batch_parallel(f_fold[si], f_chat[si], executor)),
                "self_wt_block64_vs_chat": compact_score(score_batch_parallel(f_b64[si], f_chat[si], executor)),
                "self_wt_block64_vs_folded_unrot": compact_score(score_batch_parallel(f_b64[si], f_fold[si], executor)),
                "self_wt_dense_vs_chat": compact_score(score_batch_parallel(f_dense[si], f_chat[si], executor)),
                "self_wt_dense_vs_folded_unrot": compact_score(score_batch_parallel(f_dense[si], f_fold[si], executor)),
            }

    # Cross-precision comparisons (bf16 vs fp32)
    cross_precision = {}
    for si, sigma in enumerate(SIGMAS_DIAG):
        sk = str(sigma)
        cross_precision[sk] = {
            "victim_bf16_vs_fp32": compact_score(
                score_batch_parallel(stored_feats["victim_bfloat16"][si], stored_feats["victim_float32"][si], executor)
            ),
            "chat_clean_bf16_vs_fp32": compact_score(
                score_batch_parallel(stored_feats["chat_clean_bfloat16"][si], stored_feats["chat_clean_float32"][si], executor)
            ),
            "chat_wt_block64_bf16_vs_fp32": compact_score(
                score_batch_parallel(stored_feats["chat_wt_block64_bfloat16"][si], stored_feats["chat_wt_block64_float32"][si], executor)
            ),
            "chat_wt_dense_bf16_vs_fp32": compact_score(
                score_batch_parallel(stored_feats["chat_wt_dense_bfloat16"][si], stored_feats["chat_wt_dense_float32"][si], executor)
            ),
        }

    # Load synthetic counterexample reference
    synth = json.loads(FROZEN_SYNTH.read_text(encoding="utf-8"))
    synth_ref = {
        r["case"]: r
        for r in synth["rows"]
        if r["case"] in (
            "self_comparison",
            "folded_orthogonal_probe_included",
            "folded_block_orthogonal_probe_included",
            "float32_folded_orthogonal",
            "bfloat16_folded_orthogonal",
        )
    }

    print(f"PART 2 DONE in {time.time()-t_all:.1f}s", flush=True)
    return {
        "protocol": {
            "n_prompts": len(prompts),
            "prompt_indices": DIAG_PROMPT_INDICES,
            "n_samples": N_MAX,
            "seed": SEED,
            "sigmas": SIGMAS_DIAG,
            "even4_layers": [0, 10, 21, 31],
            "pca_dims": PCA_DIMS,
            "weight_transform_note": "RMSNorm folding and orthogonal GEMMs performed in fp32 then cast to target dtype; probe (e + sigma*eps) @ Q applied in fp32 then cast to target dtype.",
            "l3_note": "LlamaForCausalLM hidden_states[32] is post-model.norm; folding model.norm into lm_head removes diag(g_f) from L3, so self_*_vs_folded_unrot and *_l012 isolate pure orthogonal invariance.",
        },
        "ortho_matrix_error": ortho_err,
        "logit_checks_prompt0": logit_checks,
        "pairs": pairs,
        "cross_precision_bf16_vs_fp32": cross_precision,
        "norm_stats": norm_stats,
        "synthetic_reference": synth_ref,
        "elapsed_sec": round(time.time() - t_all, 1),
    }


def main() -> None:
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    print(f"GPU: {torch.cuda.get_device_name(0)}, free/total="
          f"{[round(x/1e9, 2) for x in torch.cuda.mem_get_info()]} GB", flush=True)

    R_orth_np, gamma_nc_np, _ = make_camo_transforms(4096)
    Q_dense_t = make_dense_ortho(4096, seed=20261130)

    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=mp.get_context("spawn")) as executor:
        part1 = run_bf16_sweep(executor, R_orth_np, gamma_nc_np)
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT_JSON.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "meta": {
                        "script": "experiments/v8/proto_audit/sigma_bf16_sweep.py",
                        "gpu": torch.cuda.get_device_name(0),
                        "torch_version": torch.__version__,
                        "tf32_disabled": True,
                        "status": "part1_only_running_part2",
                    },
                    "bf16_sigma_sweep": part1,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, OUT_JSON)
        part2 = run_precision_diagnostic(executor, R_orth_np, gamma_nc_np, Q_dense_t)

    out = {
        "meta": {
            "script": "experiments/v8/proto_audit/sigma_bf16_sweep.py",
            "gpu": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "tf32_disabled": True,
            "total_elapsed_sec": round(time.time() - t0, 1),
        },
        "bf16_sigma_sweep": part1,
        "precision_and_norm_diagnostic": part2,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, OUT_JSON)
    print(f"\nSAVED {OUT_JSON} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

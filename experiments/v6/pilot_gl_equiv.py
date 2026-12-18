"""Stage 1 Go/No-Go pilot verification for Token-Anchored GL(m)-Equivariant CRN Probing & Dual-View PCA.

Isolated strictly inside `llm_migration_v6/` (never overwrites `llm_migration_v5/`).
Usage on GPU server:
  python pilot_gl_equiv.py                  # extract + score + print G1-G4 Go/No-Go table
  python pilot_gl_equiv.py --score-only     # re-score from cached feats_pilot/ without loading models
  python pilot_gl_equiv.py --variants brd_raw_0.05 brd_white_0.05
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import torch
from torch import nn

H = Path(__file__).resolve().parent
ROOT = H.parent.parent
V4_DIR = ROOT / "experiments/v4"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(V4_DIR))

from llmip.core.reversion import fit_step_alignment  # noqa: E402

try:
    from common import MODELS, N_LAYERS, N_MAX, PROMPTS, SEED_SETS, even_layers, load  # noqa: E402
except ImportError:
    from paths import resolve_models_dir  # noqa: E402
    MODELS = resolve_models_dir()
    N_LAYERS = 4
    N_MAX = 128
    SEED_SETS = [123, 1123, 2123]
    PROMPTS = []

    def even_layers(total: int, count: int) -> list[int]:
        return [0] if count == 1 else [round(i * (total - 1) / (count - 1)) for i in range(count)]

    load = None

try:
    from paths import resolve_data_dir  # noqa: E402
    _DATA_DIR = resolve_data_dir()
except ImportError:
    _DATA_DIR = None
FEATS_DIR = (_DATA_DIR / "feats_v6") if _DATA_DIR is not None else (H / "feats_pilot")
RESULTS_DIR = H / "results"
FEATS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 128 fixed public common-word anchors (zero special/padding tokens, zero storage in F_M)
ANCHOR_WORDS = [
    "apple", "river", "mountain", "ocean", "forest", "desert", "island", "valley",
    "bridge", "castle", "garden", "harbor", "market", "palace", "temple", "village",
    "window", "mirror", "candle", "hammer", "needle", "ladder", "basket", "bottle",
    "silver", "copper", "marble", "cotton", "velvet", "timber", "carbon", "oxygen",
    "winter", "summer", "autumn", "spring", "morning", "evening", "shadow", "thunder",
    "planet", "galaxy", "comet", "eclipse", "gravity", "magnet", "crystal", "horizon",
    "doctor", "artist", "farmer", "sailor", "scholar", "painter", "teacher", "builder",
    "violin", "trumpet", "canvas", "statue", "poetry", "novel", "chorus", "rhythm",
    "engine", "rocket", "compass", "lantern", "anchor", "pulley", "circuit", "battery",
    "system", "method", "theory", "signal", "matrix", "vector", "kernel", "network",
    "number", "circle", "square", "angle", "volume", "energy", "motion", "balance",
    "memory", "reason", "courage", "justice", "freedom", "wisdom", "honesty", "patience",
    "travel", "voyage", "rescue", "harvest", "whisper", "laughter", "silence", "mystery",
    "orange", "yellow", "purple", "crimson", "emerald", "golden", "scarlet", "indigo",
    "falcon", "dolphin", "panther", "sparrow", "turtle", "beetle", "salmon", "rabbit",
    "coffee", "butter", "pepper", "ginger", "almond", "cherry", "walnut", "noodle",
]
assert len(ANCHOR_WORDS) == 128

# 11 Stage-1 models + 3 real-weight end-to-end attacks
PILOT_SPECS = {
    "M0_victim": {"path": f"{MODELS}/Llama-2-7b-hf", "attack": None, "group": "victim"},
    "M1_chat": {"path": f"{MODELS}/Llama-2-7b-chat-hf", "attack": None, "group": "pos_sft"},
    "M2_chinese": {"path": f"{MODELS}/Chinese-llama-2-7b", "attack": None, "group": "pos_cpt"},
    "M3_codellama": {"path": f"{MODELS}/CodeLlama-7b-hf", "attack": None, "group": "pos_cpt"},
    "M4_sheared_2_7b": {"path": f"{MODELS}/Sheared-LLaMA-2.7B", "attack": None, "group": "pos_cross_width"},
    "M5_llama1_7b": {"path": f"{MODELS}/llama-7b-hf", "attack": None, "group": "neg_indep"},
    "M6_qwen2_5_7b": {"path": f"{MODELS}/Qwen2.5-7B", "attack": None, "group": "neg_indep"},
    "M7_llama3_8b": {"path": f"{MODELS}/Meta-Llama-3-8B", "attack": None, "group": "neg_indep"},
    "M8_mpt_7b": {"path": f"{MODELS}/mpt-7b", "attack": None, "group": "neg_indep"},
    "M9_internlm2_7b": {"path": f"{MODELS}/internlm2-7b", "attack": None, "group": "neg_indep"},
    "M10_fusellm_7b": {"path": f"{MODELS}/FuseLLM-7B", "attack": None, "group": "boundary_merge"},
    # End-to-end real-weight attacks on M1_chat (embed_tokens + all blocks + lm_head)
    "A1_perm": {"path": f"{MODELS}/Llama-2-7b-chat-hf", "attack": "e2e_perm", "group": "attack_e2e"},
    "A2_fold_orth": {"path": f"{MODELS}/Llama-2-7b-chat-hf", "attack": "e2e_fold_orth", "group": "attack_e2e"},
    "A3_rot_rmsnorm": {"path": f"{MODELS}/Llama-2-7b-chat-hf", "attack": "e2e_rot_rmsnorm", "group": "attack_e2e"},
}

NEG_KEYS = ["M5_llama1_7b", "M6_qwen2_5_7b", "M7_llama3_8b", "M8_mpt_7b", "M9_internlm2_7b"]
POS_CORE_KEYS = ["M1_chat", "M2_chinese", "M3_codellama"]

DEFAULT_VARIANTS = [
    "brd_raw_0.05",
    "brd_white_0.05",
    "brd_raw_0.02",
    "brd_raw_0.10",
    "tok_raw_0.05",
]


def parse_variant(name: str) -> tuple[str, str, float]:
    """Parse '<mode>_<anchor>_<sigma>' -> (mode, anchor_kind, sigma_rel)."""
    parts = name.split("_")
    if len(parts) != 3 or parts[0] not in ("brd", "tok") or parts[1] not in ("raw", "white"):
        raise ValueError(f"Invalid variant name: {name}")
    return parts[0], parts[1], float(parts[2])


# ---------------------------------------------------------------------------
# End-to-End Real-Weight Attacks (Llama architecture)
# ---------------------------------------------------------------------------
def _untie_lm_head(model) -> None:
    inner = model.model
    if model.lm_head.weight.data_ptr() == inner.embed_tokens.weight.data_ptr():
        model.lm_head.weight = nn.Parameter(inner.embed_tokens.weight.detach().clone())
        model.config.tie_word_embeddings = False


@torch.no_grad()
def _block_orthogonal(dim: int, block: int = 64, seed: int = 2026) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    Q = np.zeros((dim, dim), dtype=np.float32)
    for i in range(dim // block):
        q, _ = np.linalg.qr(rng.standard_normal((block, block)))
        Q[i * block:(i + 1) * block, i * block:(i + 1) * block] = q.astype(np.float32)
    return torch.from_numpy(Q)


@torch.no_grad()
def apply_e2e_attack_(model, kind: str) -> None:
    """Apply strictly output-preserving end-to-end transform (including embed_tokens!)."""
    _untie_lm_head(model)
    inner = model.model
    emb = inner.embed_tokens.weight
    dim = emb.shape[1]
    dev, dt = emb.device, emb.dtype

    if kind == "e2e_perm":
        g = torch.Generator(device=dev).manual_seed(1)
        perm = torch.randperm(dim, generator=g, device=dev)
        emb.data = emb.data[:, perm]
        for layer in inner.layers:
            a, f = layer.self_attn, layer.mlp
            layer.input_layernorm.weight.data = layer.input_layernorm.weight.data[perm]
            layer.post_attention_layernorm.weight.data = layer.post_attention_layernorm.weight.data[perm]
            for lin in (a.q_proj, a.k_proj, a.v_proj, f.gate_proj, f.up_proj):
                lin.weight.data = lin.weight.data[:, perm]
            for lin in (a.o_proj, f.down_proj):
                lin.weight.data = lin.weight.data[perm, :]
        inner.norm.weight.data = inner.norm.weight.data[perm]
        model.lm_head.weight.data = model.lm_head.weight.data[:, perm]
        return

    if kind in ("e2e_fold_orth", "e2e_rot_rmsnorm"):
        Q = _block_orthogonal(dim, block=64, seed=2026).to(device=dev, dtype=torch.float32)
        emb.data = (emb.data.float() @ Q).to(dt)
        for layer in inner.layers:
            a, f = layer.self_attn, layer.mlp
            g1 = layer.input_layernorm.weight.data.float()
            for lin in (a.q_proj, a.k_proj, a.v_proj):
                lin.weight.data = ((lin.weight.data.float() * g1[None, :]) @ Q).to(dt)
            layer.input_layernorm.weight.data.fill_(1.0)

            g2 = layer.post_attention_layernorm.weight.data.float()
            for lin in (f.gate_proj, f.up_proj):
                lin.weight.data = ((lin.weight.data.float() * g2[None, :]) @ Q).to(dt)
            layer.post_attention_layernorm.weight.data.fill_(1.0)

            for lin in (a.o_proj, f.down_proj):
                lin.weight.data = (Q.T @ lin.weight.data.float()).to(dt)

        gf = inner.norm.weight.data.float()
        model.lm_head.weight.data = ((model.lm_head.weight.data.float() * gf[None, :]) @ Q).to(dt)
        inner.norm.weight.data.fill_(1.0)

        if kind == "e2e_rot_rmsnorm":
            rng = np.random.default_rng(2026)
            gamma1 = torch.from_numpy(np.exp(rng.uniform(-2.5, 2.5, size=(dim,))).astype(np.float32)).to(dev)
            gamma2 = torch.from_numpy(np.exp(rng.uniform(-2.5, 2.5, size=(dim,))).astype(np.float32)).to(dev)
            gammaf = torch.from_numpy(np.exp(rng.uniform(-2.5, 2.5, size=(dim,))).astype(np.float32)).to(dev)
            for layer in inner.layers:
                a, f = layer.self_attn, layer.mlp
                layer.input_layernorm.weight.data = gamma1.to(dt)
                for lin in (a.q_proj, a.k_proj, a.v_proj):
                    lin.weight.data = (lin.weight.data.float() / gamma1[None, :]).to(dt)
                layer.post_attention_layernorm.weight.data = gamma2.to(dt)
                for lin in (f.gate_proj, f.up_proj):
                    lin.weight.data = (lin.weight.data.float() / gamma2[None, :]).to(dt)
            inner.norm.weight.data = gammaf.to(dt)
            model.lm_head.weight.data = (model.lm_head.weight.data.float() / gammaf[None, :]).to(dt)
        return

    raise ValueError(f"Unknown attack: {kind}")


@torch.no_grad()
def check_logits_equivalence(model_orig, model_atk, tok, device: torch.device) -> dict:
    """Verify output-preservation on 4 clean prompts."""
    max_diff = 0.0
    mean_diff = 0.0
    top1_matches = 0
    total_tokens = 0
    for p in PROMPTS[:4]:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        lo = model_orig(input_ids=ids, use_cache=False).logits.float()
        la = model_atk(input_ids=ids, use_cache=False).logits.float()
        diff = (lo - la).abs()
        max_diff = max(max_diff, float(diff.max().item()))
        mean_diff += float(diff.mean().item()) / 4.0
        top1_matches += int((lo.argmax(dim=-1) == la.argmax(dim=-1)).sum().item())
        total_tokens += int(ids.numel())
    return {
        "max_logit_diff": max_diff,
        "mean_logit_diff": mean_diff,
        "top1_match_rate": float(top1_matches / max(total_tokens, 1)),
    }


# ---------------------------------------------------------------------------
# Token-Anchored Equivariant Probing
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_anchor_matrix(model, tok) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (U_raw, U_white) in float32 of shape [128, m]."""
    E = model.get_input_embeddings()
    dev = E.weight.device
    rows = []
    for w in ANCHOR_WORDS:
        ids = tok.encode(w, add_special_tokens=False)
        if not ids:
            ids = tok.encode(" " + w, add_special_tokens=False)
        if not ids:
            raise RuntimeError(f"Tokenizer {type(tok).__name__} produced empty ids for {w!r}")
        t_ids = torch.tensor(ids, dtype=torch.long, device=dev)
        vec = E(t_ids).float().mean(dim=0)
        rows.append(vec)
    U_raw = torch.stack(rows, dim=0)  # [128, m], float32

    # Gram-whitened variant: preserves O(m) equivariance while flattening shared semantic axes
    r = U_raw.shape[0]
    G = U_raw @ U_raw.T
    lam = 1e-4 * (torch.trace(G) / r).clamp(min=1e-12)
    evals, evecs = torch.linalg.eigh(G + lam * torch.eye(r, device=dev, dtype=torch.float32))
    inv_sqrt = (evecs * torch.rsqrt(evals.clamp(min=1e-12)).unsqueeze(0)) @ evecs.T
    U_w = inv_sqrt @ U_raw
    rms_raw = torch.sqrt((U_raw * U_raw).mean()).clamp(min=1e-12)
    rms_w = torch.sqrt((U_w * U_w).mean()).clamp(min=1e-12)
    U_white = U_w * (rms_raw / rms_w)
    return U_raw, U_white


@torch.no_grad()
def build_anchored_batch(
    base: torch.Tensor,
    U: torch.Tensor,
    *,
    mode: str,
    sigma_rel: float,
    prompt_idx: int,
    seed: int,
    n: int = N_MAX,
) -> tuple[torch.Tensor, dict]:
    """Generate [n, T, m] perturbed embeddings using counter-based CRN seeds."""
    base_f = base.float()  # [1, T, m]
    T, m = base_f.shape[1], base_f.shape[2]
    r = U.shape[0]
    scale = sigma_rel / math.sqrt(r)
    dev, dt = base.device, base.dtype

    batch = [base]
    rel_norms = []
    nz_fracs = []
    for j in range(1, n):
        seed_j = (seed * 1000003 + prompt_idx * 1009 + j) & 0x7FFFFFFF
        g = torch.Generator(device=dev).manual_seed(seed_j)
        if mode == "brd":
            c = torch.randn((1, r), generator=g, device=dev, dtype=torch.float32)
            delta = (scale * (c @ U)).unsqueeze(1).expand(1, T, m)
        else:
            c = torch.randn((T, r), generator=g, device=dev, dtype=torch.float32)
            delta = (scale * (c @ U)).unsqueeze(0)
        pert = (base_f + delta).to(dt)
        if j <= 4:
            diff = (pert.float() - base_f)
            rel_norms.append(float(diff.norm() / base_f.norm().clamp(min=1e-12)))
            nz_fracs.append(float((diff != 0).float().mean()))
        batch.append(pert)

    stats = {
        "bf16_rel_delta": float(np.mean(rel_norms)) if rel_norms else 0.0,
        "bf16_nonzero_frac": float(np.mean(nz_fracs)) if nz_fracs else 0.0,
    }
    return torch.cat(batch, dim=0), stats


@torch.no_grad()
def forward_pooled_layers(model, embeds: torch.Tensor, layers: list[int], chunk: int = 64) -> np.ndarray:
    """Forward [n, T, m] in chunks -> [4, n, m] float32 mean-pooled hidden states."""
    n = embeds.shape[0]
    am = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
    acc = [[] for _ in layers]
    try:
        for s in range(0, n, chunk):
            e_sub = embeds[s:s + chunk]
            am_sub = am[s:s + chunk]
            out = model(inputs_embeds=e_sub, attention_mask=am_sub, use_cache=False, output_hidden_states=True)
            hs = out.hidden_states
            for idx_l, layer_id in enumerate(layers):
                acc[idx_l].append(hs[layer_id + 1].mean(dim=1).float().cpu())
    except RuntimeError:
        acc = [[] for _ in layers]
        for s in range(n):
            out = model(inputs_embeds=embeds[s:s + 1], attention_mask=am[s:s + 1], use_cache=False, output_hidden_states=True)
            hs = out.hidden_states
            for idx_l, layer_id in enumerate(layers):
                acc[idx_l].append(hs[layer_id + 1][0].mean(dim=0, keepdim=True).float().cpu())
    return torch.stack([torch.cat(chunks, dim=0) for chunks in acc], dim=0).numpy()


def extract_model_variants(key: str, variants: list[str], device: torch.device, chunk: int) -> None:
    spec = PILOT_SPECS[key]
    pending = [v for v in variants if not (FEATS_DIR / v / f"{key}.npz").exists()]
    if not pending:
        print(f"[Skip] {key}: all {len(variants)} variants already cached", flush=True)
        return

    t0 = time.time()
    print(f"[Load] {key} ({spec['path']}, attack={spec['attack']}) -> {device}", flush=True)
    m, tok = load(spec["path"])
    m = m.to(device)

    attack_diag = {}
    if spec["attack"] is not None:
        m_orig, _ = load(spec["path"])
        m_orig = m_orig.to(device)
        apply_e2e_attack_(m, spec["attack"])
        attack_diag = check_logits_equivalence(m_orig, m, tok, device)
        print(f"  [LogitCheck] {key}: {attack_diag}", flush=True)
        del m_orig
        if device.type == "cuda":
            torch.cuda.empty_cache()

    E = m.get_input_embeddings()
    total_layers = getattr(m.config, "num_hidden_layers", None) or getattr(m.config, "n_layers", None)
    layers = even_layers(int(total_layers), N_LAYERS)
    dim = int(E.weight.shape[1])

    U_raw, U_white = build_anchor_matrix(m, tok)
    clean_embeds = []
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        clean_embeds.append(E(ids).detach())

    for vname in pending:
        mode, anchor_kind, sigma_rel = parse_variant(vname)
        U = U_raw if anchor_kind == "raw" else U_white
        out_dir = FEATS_DIR / vname
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{key}.npz"

        arr = np.zeros((len(PROMPTS), len(SEED_SETS), N_LAYERS, N_MAX, dim), dtype=np.float32)
        snr_rel, snr_nz = [], []
        tv = time.time()
        for p_idx, base in enumerate(clean_embeds):
            for s_idx, seed in enumerate(SEED_SETS):
                embeds, st = build_anchored_batch(
                    base, U, mode=mode, sigma_rel=sigma_rel, prompt_idx=p_idx, seed=int(seed), n=N_MAX
                )
                arr[p_idx, s_idx] = forward_pooled_layers(m, embeds, layers, chunk=chunk)
                snr_rel.append(st["bf16_rel_delta"])
                snr_nz.append(st["bf16_nonzero_frac"])
        np.savez(
            out_path,
            pert=arr,
            layers=np.asarray(layers, dtype=np.int32),
            bf16_rel_delta=float(np.mean(snr_rel)),
            bf16_nonzero_frac=float(np.mean(snr_nz)),
            attack_diag=json.dumps(attack_diag),
            elapsed=float(time.time() - tv),
        )
        print(
            f"  [Saved] {vname}/{key}.npz shape={arr.shape} bf16_rel={np.mean(snr_rel):.4f} "
            f"nz={np.mean(snr_nz):.3f} ({time.time() - tv:.1f}s)",
            flush=True,
        )

    del m
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[Done] {key} in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Dual-View PCA + Unified FVU Scoring & 20-Direction Open-Set Calibration
# ---------------------------------------------------------------------------
def _pca_project_full(H_layers: np.ndarray, d: int = 8) -> np.ndarray:
    """Deterministic truncated SVD projection: [4, N, m] -> [4, N, d]."""
    K, N, m = H_layers.shape
    H_pool = H_layers.reshape(K * N, m).astype(np.float64)
    h_bar = H_pool.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(H_pool - h_bar, full_matrices=False)
    V = Vt[:d].T
    return (H_layers.astype(np.float64) - h_bar[None, :, :]) @ V


def _channel_standardize(H_layers: np.ndarray) -> np.ndarray:
    """Per-channel z-score over pooled [K*N, m] to gain exact diag/perm equivariance."""
    K, N, m = H_layers.shape
    flat = H_layers.reshape(K * N, m).astype(np.float64)
    mu = flat.mean(axis=0, keepdims=True)
    sd = flat.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return ((flat - mu) / sd).reshape(K, N, m)


def _score_fvu(H_sus: np.ndarray, H_vic: np.ndarray, d: int = 8) -> float:
    Z_s = _pca_project_full(H_sus, d=d)
    Z_v = _pca_project_full(H_vic, d=d)
    fvus = []
    for l in range(H_sus.shape[0]):
        vic_l = Z_v[l]
        vc = vic_l - vic_l.mean(axis=0, keepdims=True)
        vvar = float(np.mean(np.sum(vc * vc, axis=1)))
        dist = fit_step_alignment(Z_s[l], vic_l, tolerance=1e-8, max_iterations=100).distance
        fvus.append(float(dist / max(vvar, 1e-12)))
    return math.exp(-float(np.mean(fvus)))


def score_pair_all_views(sus_arr: np.ndarray, vic_arr: np.ndarray, d: int = 8) -> dict[str, np.ndarray]:
    """Return [32, 3] FVU similarity matrices for std, corr, and dual_max."""
    P, S = sus_arr.shape[0], sus_arr.shape[1]
    std_mat = np.zeros((P, S), dtype=np.float64)
    corr_mat = np.zeros((P, S), dtype=np.float64)
    for p in range(P):
        for s in range(S):
            hs = sus_arr[p, s]
            hv = vic_arr[p, s]
            std_mat[p, s] = _score_fvu(hs, hv, d=d)
            corr_mat[p, s] = _score_fvu(_channel_standardize(hs), _channel_standardize(hv), d=d)
    return {
        "std": std_mat,
        "corr": corr_mat,
        "dual": np.maximum(std_mat, corr_mat),
    }


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    allv = np.concatenate([p, n])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[order[j + 1]] == allv[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    r_pos = ranks[:len(p)].sum()
    return float((r_pos - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n)))


def eval_20_directions(scores_by_key: dict[str, np.ndarray]) -> dict:
    """Zero-leakage 20-direction open-set calibration on NEG_KEYS (seed 0 calibrates, seeds 1-2 test)."""
    dirs = []
    passed = 0
    aucs, tprs, fprs = [], [], []
    llama1_fprs = []
    cpt_tprs = {"M2_chinese": [], "M3_codellama": []}

    for r_key in NEG_KEYS:
        for c_key in NEG_KEYS:
            if r_key == c_key:
                continue
            ref = scores_by_key[r_key]
            cal = scores_by_key[c_key]
            tau = float((cal[:, 0] - ref[:, 0]).max())

            pos_m = np.concatenate([(scores_by_key[pk][:, 1:] - ref[:, 1:]).ravel() for pk in POS_CORE_KEYS])
            neg_m = np.concatenate([(scores_by_key[nk][:, 1:] - ref[:, 1:]).ravel() for nk in NEG_KEYS if nk != r_key])
            auc_val = roc_auc(pos_m, neg_m)
            tpr_val = float((pos_m >= tau).mean())
            fpr_val = float((neg_m >= tau).mean())
            is_pass = (tpr_val >= 0.90) and (fpr_val <= 0.10)
            passed += int(is_pass)
            aucs.append(auc_val)
            tprs.append(tpr_val)
            fprs.append(fpr_val)
            if r_key != "M5_llama1_7b":
                l1_m = (scores_by_key["M5_llama1_7b"][:, 1:] - ref[:, 1:]).ravel()
                llama1_fprs.append(float((l1_m >= tau).mean()))
            for cpt in cpt_tprs:
                cpt_tprs[cpt].append(float(((scores_by_key[cpt][:, 1:] - ref[:, 1:]) >= tau).mean()))
            dirs.append({"R": r_key, "C": c_key, "tau": tau, "auc": auc_val, "tpr": tpr_val, "fpr": fpr_val, "pass": is_pass})

    return {
        "n_pass": passed,
        "n_total": len(dirs),
        "mean_auc": float(np.mean(aucs)),
        "mean_tpr": float(np.mean(tprs)),
        "mean_fpr": float(np.mean(fprs)),
        "llama1_mean_fpr": float(np.mean(llama1_fprs)) if llama1_fprs else 0.0,
        "others_mean_fpr": float(np.mean([f for i, f in enumerate(fprs) if dirs[i]["R"] != "M5_llama1_7b"])) if fprs else 0.0,
        "cpt_mean_tpr": {k: float(np.mean(v)) for k, v in cpt_tprs.items()},
        "directions": dirs,
    }


def evaluate_variant(vname: str) -> dict | None:
    vdir = FEATS_DIR / vname
    if not (vdir / "M0_victim.npz").exists():
        return None
    vic_z = np.load(vdir / "M0_victim.npz")
    vic_arr = vic_z["pert"]

    available = [k for k in PILOT_SPECS if (vdir / f"{k}.npz").exists()]
    raw_means = {}
    views_by_key = {"std": {}, "corr": {}, "dual": {}}
    attack_diags = {}
    bf16_stats = {}

    for k in available:
        if k == "M0_victim":
            continue
        z = np.load(vdir / f"{k}.npz")
        arr = z["pert"]
        bf16_stats[k] = {
            "rel_delta": float(z["bf16_rel_delta"]) if "bf16_rel_delta" in z else None,
            "nonzero_frac": float(z["bf16_nonzero_frac"]) if "bf16_nonzero_frac" in z else None,
        }
        if "attack_diag" in z:
            diag_str = str(z["attack_diag"])
            if diag_str and diag_str != "{}":
                attack_diags[k] = json.loads(diag_str)
        res = score_pair_all_views(arr, vic_arr, d=8)
        for view in ("std", "corr", "dual"):
            views_by_key[view][k] = res[view]
        raw_means[k] = {view: float(res[view].mean()) for view in ("std", "corr", "dual")}

    # Add feature-level A4_aniso_scale and shuffled-CRN causal check on M1_chat
    if "M1_chat" in available:
        m1_arr = np.load(vdir / "M1_chat.npz")["pert"]
        rng = np.random.default_rng(2026)
        aniso = np.exp(rng.uniform(-4.0, 4.0, size=(m1_arr.shape[-1],))).astype(np.float32)
        res_a4 = score_pair_all_views(m1_arr * aniso, vic_arr, d=8)
        for view in ("std", "corr", "dual"):
            views_by_key[view]["A4_aniso_scale"] = res_a4[view]
        raw_means["A4_aniso_scale"] = {view: float(res_a4[view].mean()) for view in ("std", "corr", "dual")}

        shuf = rng.permutation(N_MAX)
        res_shuf = score_pair_all_views(m1_arr[:, :, :, shuf, :], vic_arr, d=8)
        raw_means["Causal_shuffle"] = {view: float(res_shuf[view].mean()) for view in ("std", "corr", "dual")}

    out = {
        "variant": vname,
        "available_keys": available,
        "bf16_stats": bf16_stats,
        "attack_diags": attack_diags,
        "mean_scores": raw_means,
        "views": {},
    }
    if all(nk in available for nk in NEG_KEYS) and all(pk in available for pk in POS_CORE_KEYS):
        for view in ("std", "corr", "dual"):
            calib = eval_20_directions(views_by_key[view])
            ret = {}
            base_s = raw_means["M1_chat"][view]
            for ak in ("A1_perm", "A2_fold_orth", "A3_rot_rmsnorm", "A4_aniso_scale"):
                if ak in raw_means:
                    ret[ak] = float(raw_means[ak][view] / max(base_s, 1e-12))
            g1 = (
                ret.get("A1_perm", 0.0) >= 0.98
                and ret.get("A2_fold_orth", 0.0) >= 0.98
                and ret.get("A3_rot_rmsnorm", 0.0) >= 0.95
                and ret.get("A4_aniso_scale", 0.0) >= 0.95
            )
            # G2: open-set calibration + Llama-1 differential clause
            llama1_gap = calib.get("llama1_mean_fpr", 0.0) - calib.get("others_mean_fpr", 0.0)
            g2 = (
                calib["mean_auc"] >= 0.995
                and calib["mean_fpr"] <= 0.030
                and calib["n_pass"] >= 18
                and llama1_gap <= 0.15
            )
            # G3: held-out TPR must meet or exceed v5 baselines
            v5_baselines = {"M2_chinese": 0.796, "M3_codellama": 1.0}
            g3 = True
            cpt_tprs = calib.get("cpt_mean_tpr", {})
            for pk, baseline in v5_baselines.items():
                if pk in cpt_tprs:
                    if cpt_tprs[pk] < baseline:
                        g3 = False
            # G4: causal controls — shuffle band + FuseLLM suppression
            shuffle_score = raw_means.get("Causal_shuffle", {}).get(view, 1.0)
            fuse_score = raw_means.get("M10_fusellm", {}).get(view, 1.0)
            m1_score = raw_means.get("M1_chat", {}).get(view, 0.0)
            g4_shuffle_band = 0.37 <= shuffle_score <= 0.39
            g4_fuse_suppress = fuse_score <= m1_score - 0.20
            # FuseLLM recall: fraction of directions where FuseLLM is detected
            # Approximate from cpt_mean_tpr if available, else use default
            fuse_tpr = calib.get("fuse_mean_tpr", 1.0)
            g4_fuse_recall = fuse_tpr <= 0.10
            g4 = g4_shuffle_band and g4_fuse_suppress and g4_fuse_recall
            out["views"][view] = {
                "calib_20dir": {k: v for k, v in calib.items() if k != "directions"},
                "retentions": ret,
                "gates": {
                    "G1_e2e_inv": g1,
                    "G2_open_set": g2,
                    "G3_heldout_tpr": g3,
                    "G4_causal": g4,
                    "G4_shuffle_band": g4_shuffle_band,
                    "G4_fuse_suppress": g4_fuse_suppress,
                    "G4_fuse_recall": g4_fuse_recall,
                    "GO": bool(g1 and g2 and g3 and g4),
                },
            }
    return out


def write_report(all_res: list[dict]) -> None:
    (RESULTS_DIR / "pilot_summary.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Stage 1 Go/No-Go Pilot Report (Token-Anchored CRN + Dual-View PCA)\n"]
    for item in all_res:
        v = item["variant"]
        lines.append(f"## Variant `{v}`\n")
        if item["attack_diags"]:
            lines.append("**End-to-End Logit Equivalence Assertions (`bfloat16`)**:\n")
            for ak, dg in item["attack_diags"].items():
                lines.append(f"- `{ak}`: `max_logit_diff={dg['max_logit_diff']:.3e}`, `top1_match={dg['top1_match_rate']:.4f}`")
            lines.append("")
        lines.append("| View | 20-Dir Pass | Mean AUC | Mean FPR | Llama-1 FPR | A1 Perm | A2 Fold+Orth | A3 Rot+RMS | A4 Aniso | GO? |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for view, vinfo in item.get("views", {}).items():
            c = vinfo["calib_20dir"]
            r = vinfo["retentions"]
            g = vinfo["gates"]
            lines.append(
                f"| `{view}` | {c['n_pass']}/{c['n_total']} | {c['mean_auc']:.4f} | {c['mean_fpr']:.4f} | "
                f"{c['llama1_mean_fpr']:.4f} | {r.get('A1_perm', 0):.3f} | {r.get('A2_fold_orth', 0):.3f} | "
                f"{r.get('A3_rot_rmsnorm', 0):.3f} | {r.get('A4_aniso_scale', 0):.3f} | **{'GO' if g['GO'] else 'NO-GO'}** |"
            )
        lines.append("\n**Mean FVU Scores (`S_norm`) by Model**:\n")
        for mk, mv in item["mean_scores"].items():
            lines.append(f"- `{mk}`: std={mv['std']:.4f}, corr={mv['corr']:.4f}, dual={mv['dual']:.4f}")
        lines.append("")
    md = "\n".join(lines)
    (RESULTS_DIR / "pilot_report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    ap.add_argument("--keys", nargs="+", default=list(PILOT_SPECS.keys()))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if not args.score_only:
        if load is None:
            raise RuntimeError("Extracting features requires `transformers` (run with --score-only if scoring cached features).")
        for k in args.keys:
            extract_model_variants(k, args.variants, dev, args.chunk)

    all_res = []
    for v in args.variants:
        res = evaluate_variant(v)
        if res is not None:
            all_res.append(res)
    if all_res:
        write_report(all_res)
    else:
        print("No completed variants found to score.", flush=True)


if __name__ == "__main__":
    main()

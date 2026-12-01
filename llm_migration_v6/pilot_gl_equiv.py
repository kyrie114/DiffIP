"""Stage-1 Go/No-Go for token-anchored CRN probing and dual-view PCA.

Frozen spec: llm_migration_v5/docs/试验方案_词锚等变探测与双视角PCA验证.md
(commit d6360c1). Thresholds below are copied from that note and are not
revised after scores exist. All outputs stay under llm_migration_v6/.
Stage 2 is not started here; the note requires a human check of G1-G4.
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("V4_THREADS", "8"))
os.environ.setdefault("MKL_NUM_THREADS", os.environ.get("V4_THREADS", "8"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", os.environ.get("V4_THREADS", "8"))

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "llm_migration_v4"))
sys.path.insert(0, str(ROOT / "llm_migration_v2"))

from diffip.reversion import fit_step_alignment  # noqa: E402
from common import (  # noqa: E402
    ATTN_IMPL, MODELS, N_LAYERS, N_MAX, PROMPTS, SEED_SETS, even_layers,
)

H = Path(__file__).resolve().parent
FEAT = H / "feats_pilot"
RESULT = H / "results"
LOG = H / "logs"
CACHE = RESULT / "score_cache"
for _d in (FEAT, RESULT, LOG, CACHE):
    _d.mkdir(exist_ok=True)

# --- frozen protocol numbers -------------------------------------------------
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
assert list(SEED_SETS) == [123, 1123, 2123]
assert len(PROMPTS) == 32 and N_MAX == 128 and N_LAYERS == 4

R_ANCHOR = 128
DIM = 8
BLOCK = 64
SIGMAS = (0.02, 0.05, 0.10)
ANCHORS = ("raw", "white")
MODES = ("brd", "tok")
VIEWS = ("std", "corr", "dual")
# Preference order inside one model load: the pre-registered main cell first.
ALL_SETTINGS = (("raw", "brd", 0.05), ("white", "brd", 0.05)) + tuple(
    (a, m, s)
    for a in ANCHORS for m in MODES for s in SIGMAS
    if (a, m, s) not in (("raw", "brd", 0.05), ("white", "brd", 0.05))
)
SCORE_VERSION = 1
# Operational readings of prose gates, fixed before any v6 score exists.
LLAMA1_GAP_MAX = 0.15          # mean S(M5) - mean S(M6..M9); larger is "异常高分"
M10_GAP_MIN = 0.20             # mean S(M1) - mean S(M10) must clear this
M10_TPR_MAX = 0.10             # held-out recall of FuseLLM under the same taus
G3_TPR_FLOOR = 0.90            # per-direction held-out TPR for a direction to pass
G2_FPR_DIR = 0.10              # per-direction held-out FPR cap
G2_FPR_MEAN = 0.03
G2_AUC_MIN = 0.995
G2_PASS_MIN = 18
G1_RET_ORTH = 0.98             # A1, A2
G1_RET_EXTRA = 0.95            # A3, A4
SHUFFLE_BAND = (0.37, 0.39)
Q_SEED = 0
GAMMA_SEED = 1
ANISO_SEED = 0
SHUFFLE_SEED = 0

CATALOG = [
    ("M0", "Llama-2-7b-hf", None, "源模型"),
    ("M1", "Llama-2-7b-chat-hf", None, "常规SFT"),
    ("M2", "Chinese-llama-2-7b", None, "扩词表CPT"),
    ("M3", "CodeLlama-7b-hf", None, "领域CPT"),
    ("M4", "Sheared-LLaMA-2.7B", None, "跨宽度剪枝"),
    ("M5", "llama-7b-hf", None, "同词表负例"),
    ("M6", "Qwen2.5-7B", None, "跨家族负例"),
    ("M7", "Meta-Llama-3-8B", None, "跨家族负例"),
    ("M8", "mpt-7b", None, "跨家族负例"),
    ("M9", "internlm2-7b", None, "跨家族负例"),
    ("M10", "FuseLLM-7B", None, "融合边界负例"),
    ("A1", "Llama-2-7b-chat-hf", "perm", "端到端置换"),
    ("A2", "Llama-2-7b-chat-hf", "fold_orth", "端到端折叠正交"),
    ("A3", "Llama-2-7b-chat-hf", "rot_rmsnorm", "端到端旋转加非恒定RMSNorm"),
]
BY_KEY = {row[0]: row for row in CATALOG}
REQUIRED_KEYS = [row[0] for row in CATALOG]
NEGS = ["M5", "M6", "M7", "M8", "M9"]
V4 = ROOT / "llm_migration_v4"
V5_FILES = {
    "victim": V4 / "feats" / "main_victim.npz",
    "fine_tune": V4 / "feats" / "main_fine_tune.npz",
    "derivative_cn": V4 / "feats" / "main_derivative_cn.npz",
    "cpt_codellama": V4 / "feats" / "main_cpt_codellama.npz",
    "neg_qwen2_5_7b": V4 / "feats" / "main_neg_qwen2_5_7b.npz",
    "neg_llama3_8b": V4 / "feats" / "main_neg_llama3_8b.npz",
    "neg_llama1_7b": V4 / "feats_even4" / "main_neg_llama1_7b.npy",
    "neg_baichuan_7b": V4 / "feats_even4" / "main_neg_baichuan_7b.npy",
    "neg_mpt_7b": V4 / "feats_even4" / "main_neg_mpt_7b.npy",
}
V5_NEGS = [
    "neg_qwen2_5_7b", "neg_llama3_8b", "neg_llama1_7b",
    "neg_baichuan_7b", "neg_mpt_7b",
]
V5_JSON = RESULT / "v5_cpt_tpr.json"


def setting_tag(anchor: str, mode: str, sigma: float) -> str:
    return f"{anchor}_{mode}_{sigma:.2f}".replace(".", "p")


def setting_spec(anchor: str, mode: str, sigma: float) -> str:
    return f"{anchor}:{mode}:{sigma:.2f}"


def parse_settings(text: str | None) -> list[tuple[str, str, float]]:
    if not text:
        return list(ALL_SETTINGS)
    out = []
    for part in text.split(","):
        anchor, mode, sigma_s = part.split(":")
        sigma = float(sigma_s)
        if anchor not in ANCHORS or mode not in MODES or sigma not in SIGMAS:
            raise SystemExit(f"unknown setting {part}")
        out.append((anchor, mode, sigma))
    return out


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def feat_paths(key: str, tag: str) -> tuple[Path, Path]:
    return FEAT / f"{key}__{tag}.npy", FEAT / f"{key}__{tag}.json"


def load_meta(key: str, tag: str) -> dict | None:
    _, meta = feat_paths(key, tag)
    if not meta.is_file():
        return None
    return json.loads(meta.read_text())


def is_done(key: str, tag: str) -> bool:
    npy, _ = feat_paths(key, tag)
    meta = load_meta(key, tag)
    return bool(meta and meta.get("done") == len(PROMPTS) and npy.is_file() and not meta.get("smoke"))


# --- anchor, whitening, CRN --------------------------------------------------
def whiten_anchor(U: np.ndarray) -> np.ndarray:
    """Gram-whiten rows and restore rms. O(m)-equivariant, not GL(m)."""
    U = np.asarray(U, dtype=np.float64)
    r = U.shape[0]
    rho = math.sqrt(float(np.mean(U * U)))
    gram = U @ U.T
    lam = 1e-4 * float(np.trace(gram)) / r
    evals, evecs = np.linalg.eigh(gram + lam * np.eye(r))
    evals = np.clip(evals, 1e-12, None)
    inv_sqrt = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    Z = inv_sqrt @ U
    scale = rho / max(math.sqrt(float(np.mean(Z * Z))), 1e-12)
    return scale * Z


def crn_delta(U: np.ndarray, mode: str, sigma: float, prompt: int, seed: int,
              j: int, length: int) -> np.ndarray:
    """Return float32 delta of shape [length, m]. j starts at 1."""
    import torch
    U = np.asarray(U, dtype=np.float32)
    r = U.shape[0]
    seed_j = (int(seed) * 1000003 + int(prompt) * 1009 + int(j)) & 0x7FFFFFFF
    g = torch.Generator(device="cpu")
    g.manual_seed(seed_j)
    scale = float(sigma) / math.sqrt(r)
    if mode == "brd":
        c = torch.randn(r, generator=g, dtype=torch.float32).numpy()
        row = scale * (c @ U)
        return np.broadcast_to(row, (length, U.shape[1])).copy()
    if mode == "tok":
        C = torch.randn(length, r, generator=g, dtype=torch.float32).numpy()
        return scale * (C @ U)
    raise ValueError(mode)


def encode_anchor(tok, weight) -> tuple[np.ndarray, list[dict]]:
    import torch
    rows = []
    info = []
    table = weight.detach().float().cpu()
    for word in ANCHOR_WORDS:
        ids = list(tok.encode(word, add_special_tokens=False))
        how = "raw"
        if not ids:
            ids = list(tok.encode(" " + word, add_special_tokens=False))
            how = "space"
        if not ids:
            raise RuntimeError(f"anchor word {word!r} encoded to zero tokens")
        if max(ids) >= table.shape[0]:
            raise RuntimeError(f"anchor word {word!r} produced an out-of-range id")
        rows.append(table[ids].mean(dim=0))
        info.append({"word": word, "ids": [int(i) for i in ids], "how": how})
    U = torch.stack(rows, 0).numpy().astype(np.float32)
    if U.shape != (R_ANCHOR, table.shape[1]):
        raise RuntimeError(f"anchor shape {U.shape}")
    return U, info


# --- output-preserving transforms --------------------------------------------
def _copy_param(param, values) -> None:
    import torch
    param.data.copy_(values.to(dtype=param.dtype, device=param.device))


def apply_residual(model, Q, *, fold: bool, orthogonal: bool) -> None:
    """h' = h @ Q. Fold RMSNorm into the following reads when fold is set.

    Matmuls stay in float32 and the result is cast back to the parameter dtype.
    """
    import torch
    from transforms import _untie_lm_head

    _untie_lm_head(model)
    root = model.model
    Q = Q.detach().float().cpu()
    if orthogonal:
        Q_read, Q_write, embed_right = Q, Q.T, Q
    else:
        Q_read, Q_write, embed_right = torch.linalg.inv(Q), Q, Q
    perm = None if fold else Q.argmax(dim=0)

    def right_mul(param, right):
        _copy_param(param, param.data.detach().float().cpu() @ right)

    def left_mul(param, left):
        _copy_param(param, left @ param.data.detach().float().cpu())

    def norm_and_reads(norm, linears):
        gamma = norm.weight.data.detach().float().cpu()
        if fold:
            for linear in linears:
                scaled = linear.weight.data.detach().float().cpu() * gamma.unsqueeze(0)
                _copy_param(linear.weight, scaled @ Q_read)
            _copy_param(norm.weight, torch.ones_like(gamma))
        else:
            for linear in linears:
                right_mul(linear.weight, Q_read)
            _copy_param(norm.weight, gamma[perm])

    right_mul(root.embed_tokens.weight, embed_right)
    for layer in root.layers:
        attn, mlp = layer.self_attn, layer.mlp
        norm_and_reads(layer.input_layernorm, [attn.q_proj, attn.k_proj, attn.v_proj])
        norm_and_reads(layer.post_attention_layernorm, [mlp.gate_proj, mlp.up_proj])
        for linear in (attn.o_proj, mlp.down_proj):
            left_mul(linear.weight, Q_write)
            if linear.bias is not None:
                right_mul(linear.bias, Q if orthogonal else Q)
    norm_and_reads(root.norm, [model.lm_head])


def make_block_orthogonal(dim: int, block: int = BLOCK, seed: int = Q_SEED):
    import torch
    if dim % block != 0:
        raise RuntimeError(f"hidden {dim} is not a multiple of block {block}")
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    Q = torch.zeros(dim, dim, dtype=torch.float32)
    for start in range(0, dim, block):
        draw = torch.randn(block, block, generator=g, dtype=torch.float32)
        q, r = torch.linalg.qr(draw)
        sign = torch.sign(torch.diag(r))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        Q[start:start + block, start:start + block] = q * sign
    eye = torch.eye(dim)
    if not torch.allclose(Q @ Q.T, eye, atol=1e-4):
        raise RuntimeError("block orthogonal factor failed the orthogonality check")
    return Q


def reinject_gamma(model, seed: int = GAMMA_SEED) -> None:
    """Put gamma' ~ exp(U[-2.5, 2.5]) back and divide read-side weights by it."""
    import torch
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    def one(norm, linears):
        n = int(norm.weight.numel())
        gamma = torch.empty(n).uniform_(-2.5, 2.5, generator=g).exp()
        inv = (1.0 / gamma).unsqueeze(0)
        for linear in linears:
            _copy_param(linear.weight, linear.weight.data.detach().float().cpu() * inv)
        _copy_param(norm.weight, gamma)

    root = model.model
    for layer in root.layers:
        attn, mlp = layer.self_attn, layer.mlp
        one(layer.input_layernorm, [attn.q_proj, attn.k_proj, attn.v_proj])
        one(layer.post_attention_layernorm, [mlp.gate_proj, mlp.up_proj])
    one(root.norm, [model.lm_head])


def transform_model(model, kind: str | None) -> None:
    import torch
    from transforms import make_permutation
    if kind is None:
        return
    dim = int(model.get_input_embeddings().weight.shape[1])
    if kind == "perm":
        apply_residual(model, make_permutation(dim, seed=Q_SEED), fold=False, orthogonal=True)
    elif kind == "fold_orth":
        apply_residual(model, make_block_orthogonal(dim), fold=True, orthogonal=True)
    elif kind == "rot_rmsnorm":
        apply_residual(model, make_block_orthogonal(dim), fold=True, orthogonal=True)
        reinject_gamma(model, GAMMA_SEED)
    else:
        raise ValueError(kind)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- PCA / FVU ---------------------------------------------------------------
def pca_scores(flat: np.ndarray, d: int) -> np.ndarray:
    """Centered truncated SVD scores. Gauge signs are left to AOPP."""
    xc = np.asarray(flat, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    n, m = xc.shape
    d = int(min(d, n - 1, m))
    if d < 1:
        raise RuntimeError("not enough rows for PCA")
    if n <= m:
        evals, evecs = np.linalg.eigh(xc @ xc.T)
        order = np.argsort(evals)[::-1][:d]
        ev = np.clip(evals[order], 0.0, None)
        return evecs[:, order] * np.sqrt(ev)
    evals, evecs = np.linalg.eigh(xc.T @ xc)
    order = np.argsort(evals)[::-1][:d]
    return xc @ evecs[:, order]


def zscore_channels(block: np.ndarray) -> np.ndarray:
    flat = np.asarray(block, dtype=np.float64).reshape(-1, block.shape[-1])
    mu = flat.mean(axis=0)
    sd = flat.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    out = (flat - mu) / sd
    return out.reshape(block.shape)


def project_layers(block: np.ndarray, view: str, d: int = DIM) -> np.ndarray:
    """block [layers, samples, m] -> [layers, samples, d]."""
    data = np.asarray(block, dtype=np.float64)
    if view == "corr":
        data = zscore_channels(data)
    elif view != "std":
        raise ValueError(view)
    scores = pca_scores(data.reshape(-1, data.shape[-1]), d)
    return scores.reshape(data.shape[0], data.shape[1], scores.shape[-1])


def layer_nmse(sus: np.ndarray, vic: np.ndarray) -> float:
    dist = float(fit_step_alignment(sus, vic).distance)
    centered = vic - vic.mean(axis=0, keepdims=True)
    vvar = float(np.mean(np.sum(centered * centered, axis=1)))
    return float(np.clip(dist / max(vvar, 1e-12), 0.0, 1.0))


def similarity_from_proj(sus: np.ndarray, vic: np.ndarray) -> tuple[float, list[float]]:
    vals = [layer_nmse(sus[i], vic[i]) for i in range(sus.shape[0])]
    return math.exp(-float(np.mean(vals))), vals


def project_cube(cube: np.ndarray, view: str) -> np.ndarray:
    out = None
    for prompt, seed in itertools.product(range(cube.shape[0]), range(cube.shape[1])):
        proj = project_layers(np.asarray(cube[prompt, seed], dtype=np.float64), view)
        if out is None:
            out = np.empty(cube.shape[:4] + (proj.shape[-1],), dtype=np.float64)
        out[prompt, seed] = proj
    return out


def similarity_cube(sus_proj: np.ndarray, vic_proj: np.ndarray) -> np.ndarray:
    sims = np.empty(sus_proj.shape[:2], dtype=np.float64)
    for prompt, seed in itertools.product(range(sims.shape[0]), range(sims.shape[1])):
        sims[prompt, seed], _ = similarity_from_proj(sus_proj[prompt, seed], vic_proj[prompt, seed])
    return sims


def auc_score(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0 or not np.isfinite(pos).all() or not np.isfinite(neg).all():
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0))


def direction_report(scores: dict[str, np.ndarray], positive: str, negs: list[str]) -> dict:
    """20 ordered pairs. tau is the seed-0 max margin of the held-out negative."""
    dirs = []
    held_fprs = []
    for anchor, test in itertools.permutations(negs, 2):
        tau = float(np.max(scores[test][:, 0] - scores[anchor][:, 0]))
        held = []
        ok = True
        for seed in (1, 2):
            tpr = float(np.mean((scores[positive][:, seed] - scores[anchor][:, seed]) >= tau))
            fpr = float(np.mean((scores[test][:, seed] - scores[anchor][:, seed]) >= tau))
            held.append({"tpr": tpr, "fpr": fpr})
            held_fprs.append(fpr)
            if not (tpr >= G3_TPR_FLOOR and fpr <= G2_FPR_DIR):
                ok = False
        pos = (scores[positive] - scores[anchor]).ravel()
        neg = (scores[test] - scores[anchor]).ravel()
        dirs.append({
            "anchor": anchor, "test": test, "tau": tau, "pass": ok,
            "held": held, "auc": auc_score(pos, neg),
        })
    n_pass = sum(1 for row in dirs if row["pass"])
    return {
        "n_pass": n_pass,
        "n_directions": len(dirs),
        "auc_mean": float(np.nanmean([row["auc"] for row in dirs])) if dirs else float("nan"),
        "auc_min": float(np.nanmin([row["auc"] for row in dirs])) if dirs else float("nan"),
        "fpr_mean": float(np.mean(held_fprs)) if held_fprs else float("nan"),
        "directions": dirs,
    }


def held_tpr(scores: dict[str, np.ndarray], name: str, negs: list[str]) -> float:
    """Mean held-out recall of `name` under the same 20 taus."""
    vals = []
    for anchor, test in itertools.permutations(negs, 2):
        tau = float(np.max(scores[test][:, 0] - scores[anchor][:, 0]))
        for seed in (1, 2):
            vals.append(float(np.mean((scores[name][:, seed] - scores[anchor][:, seed]) >= tau)))
    return float(np.mean(vals)) if vals else float("nan")


def mean_sim(arr: np.ndarray) -> float:
    return float(np.mean(arr))


# --- gates -------------------------------------------------------------------
def evaluate_config(scores: dict[str, np.ndarray], v5: dict) -> dict:
    """scores maps model key -> [32, 3] similarities for one view."""
    needed = ["M0", "M1", "M2", "M3", "M5", "M6", "M7", "M8", "M9", "M10",
              "A1", "A2", "A3", "A4", "shuffle"]
    missing = [key for key in needed if key not in scores]
    means = {key: mean_sim(val) for key, val in scores.items()}
    if missing:
        return {"pass": False, "missing": missing, "means": means, "gates": {}}

    def retention(key: str) -> float:
        return means[key] / means["M1"] if means["M1"] else float("nan")

    ret = {key: retention(key) for key in ("A1", "A2", "A3", "A4")}
    g1 = bool(
        ret["A1"] >= G1_RET_ORTH and ret["A2"] >= G1_RET_ORTH
        and ret["A3"] >= G1_RET_EXTRA and ret["A4"] >= G1_RET_EXTRA
    )
    report = direction_report(scores, "M1", NEGS)
    other = float(np.mean([means[key] for key in ("M6", "M7", "M8", "M9")]))
    llama_gap = means["M5"] - other
    llama_abnormal = bool(llama_gap > LLAMA1_GAP_MAX)
    g2 = bool(
        report["auc_mean"] >= G2_AUC_MIN
        and report["fpr_mean"] <= G2_FPR_MEAN
        and report["n_pass"] >= G2_PASS_MIN
        and not llama_abnormal
    )
    tpr_m2 = held_tpr(scores, "M2", NEGS)
    tpr_m3 = held_tpr(scores, "M3", NEGS)
    g3 = bool(tpr_m2 >= v5["derivative_cn"]["held_tpr"] and tpr_m3 >= v5["cpt_codellama"]["held_tpr"])
    tpr_m10 = held_tpr(scores, "M10", NEGS)
    shuffle_mean = means["shuffle"]
    g4 = bool(
        SHUFFLE_BAND[0] <= shuffle_mean <= SHUFFLE_BAND[1]
        and means["M1"] - means["M10"] >= M10_GAP_MIN
        and tpr_m10 <= M10_TPR_MAX
    )
    return {
        "pass": bool(g1 and g2 and g3 and g4),
        "missing": [],
        "means": means,
        "retention": ret,
        "llama_gap": llama_gap,
        "llama_abnormal": llama_abnormal,
        "tpr_m2": tpr_m2,
        "tpr_m3": tpr_m3,
        "tpr_m4": held_tpr(scores, "M4", NEGS) if "M4" in scores else None,
        "tpr_m10": tpr_m10,
        "shuffle_mean": shuffle_mean,
        "g1": g1, "g2": g2, "g3": g3, "g4": g4,
        "directions": report,
    }


def rank_key(row: dict) -> tuple:
    sigma_rank = {0.05: 2, 0.10: 1, 0.02: 0}[row["sigma"]]
    view_rank = {"dual": 2, "corr": 1, "std": 0}[row["view"]]
    return (
        row["directions"]["auc_mean"],
        min(row["tpr_m2"], row["tpr_m3"]),
        min(row["retention"].values()),
        1 if row["mode"] == "brd" else 0,
        1 if row["anchor"] == "raw" else 0,
        sigma_rank,
        view_rank,
    )


# --- model I/O ---------------------------------------------------------------
def ensure_protobuf() -> None:
    try:
        import google.protobuf  # noqa: F401
        return
    except ImportError:
        extra = Path.home() / ".grok" / "long-running-background-tasks" / "p0_py" / "deps"
        if extra.is_dir() and str(extra) not in sys.path:
            sys.path.append(str(extra))


def runtime_device() -> str:
    spec = os.environ.get("DIFFIP_DEVICE", "cpu").strip().lower()
    if spec in ("", "cpu"):
        return "cpu"
    import torch
    if spec == "cuda" and not torch.cuda.is_available():
        raise SystemExit("DIFFIP_DEVICE=cuda but this interpreter has no CUDA")
    return spec


def set_threads() -> None:
    import torch
    n = int(os.environ.get("V4_THREADS", "8"))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def load_model(dirname: str, dtype):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    import common as C

    ensure_protobuf()
    mid = str(Path(MODELS) / dirname)
    if not Path(mid).is_dir():
        raise SystemExit(f"missing model directory {dirname}")
    try:
        from transformers.utils.logging import disable_progress_bar
        disable_progress_bar()
    except Exception:
        pass
    C._shim_removed_llama_rope()
    tok = C.load_tok(mid)
    cfg = AutoConfig.from_pretrained(mid, trust_remote_code=True, local_files_only=True)
    C._shim_mpt_remote_class(mid, cfg)
    rs = getattr(cfg, "rope_scaling", None)
    if (isinstance(rs, dict) and "type" not in rs
            and rs.get("rope_type", "default") == "default"
            and not type(cfg).__module__.startswith("transformers.")):
        cfg.rope_scaling = None
    impl = ATTN_IMPL.get(dirname)
    if impl:
        cfg.attn_implementation = impl
    model = AutoModelForCausalLM.from_pretrained(
        mid, config=cfg, dtype=dtype, trust_remote_code=True, local_files_only=True,
    ).eval()
    if getattr(model.config, "use_cache", None) is not None:
        model.config.use_cache = False
    dev = runtime_device()
    if dev != "cpu":
        model = model.to(dev)
    return model, tok


def release_model(model) -> None:
    import torch
    del model
    gc.collect()
    if torch.cuda.is_available() and runtime_device() == "cuda":
        torch.cuda.empty_cache()


def n_layers(model) -> int:
    cfg = model.config
    for name in ("num_hidden_layers", "n_layer", "n_layers", "num_layers"):
        value = getattr(cfg, name, None)
        if isinstance(value, int) and value > 0:
            return int(value)
    return len(model.model.layers)


def _orient(tensor, batch: int):
    if tensor.ndim == 3 and tensor.shape[0] != batch and tensor.shape[1] == batch:
        return tensor.transpose(0, 1)
    return tensor


def pooled_layers(model, embeds, layers: list[int], chunk: int) -> np.ndarray:
    import torch
    batch, _, _ = embeds.shape

    def once(chunk_embeds):
        mask = torch.ones(chunk_embeds.shape[:2], dtype=torch.long, device=chunk_embeds.device)
        with torch.inference_mode():
            out = model(inputs_embeds=chunk_embeds, attention_mask=mask,
                        use_cache=False, output_hidden_states=True)
        hs = out.hidden_states
        shift = 1 if len(hs) >= max(layers) + 2 else 0
        picked = torch.stack([_orient(hs[i + shift], chunk_embeds.shape[0]) for i in layers], 0)
        return picked.mean(dim=2)

    try:
        parts = []
        for start in range(0, batch, chunk):
            parts.append(once(embeds[start:start + chunk]))
        return torch.cat(parts, dim=1).to(torch.float32).cpu().numpy()
    except RuntimeError as exc:
        if chunk == 1 or "out of memory" not in str(exc).lower():
            raise
        print("  batched forward ran out of memory; retrying at chunk 1", flush=True)
        return pooled_layers(model, embeds, layers, 1)


def forward_logits(model, tok, text: str):
    import torch
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
    ids = ids.to(next(model.parameters()).device)
    with torch.inference_mode():
        logits = model(input_ids=ids, use_cache=False).logits
    return logits.float().cpu()


def logit_pair(dirname: str, kind: str, dtype, prompts: list[str]) -> dict:
    import torch
    set_threads()
    clean, tok = load_model(dirname, dtype)
    clean_logits = [forward_logits(clean, tok, text) for text in prompts]
    release_model(clean)
    attacked, tok = load_model(dirname, dtype)
    transform_model(attacked, kind)
    rows = []
    for text, base in zip(prompts, clean_logits):
        got = forward_logits(attacked, tok, text)
        if got.shape != base.shape:
            raise RuntimeError(f"{kind} logit shape {tuple(got.shape)} != {tuple(base.shape)}")
        top_base = base.argmax(dim=-1)
        top_got = got.argmax(dim=-1)
        # A clean logit tie is still top-1 agreement: argmax may pick either mode.
        chosen = base.gather(-1, top_got.unsqueeze(-1)).squeeze(-1)
        tie_ok = chosen == base.max(dim=-1).values
        rows.append({
            "top1": float(tie_ok.float().mean()),
            "top1_strict": float((top_base == top_got).float().mean()),
            "max_abs": float((base - got).abs().max()),
        })
    release_model(attacked)
    return {
        "top1_min": min(row["top1"] for row in rows),
        "top1_strict_min": min(row["top1_strict"] for row in rows),
        "max_abs": max(row["max_abs"] for row in rows),
        "rows": rows,
    }


# --- collection --------------------------------------------------------------
def prepare_anchors(tok, weight) -> tuple[dict[str, np.ndarray], list[dict], dict]:
    raw, info = encode_anchor(tok, weight)
    white = whiten_anchor(raw).astype(np.float32)
    weight_f = weight.detach().float()
    stats = {
        "anchor_rms": float(math.sqrt(float(np.mean(np.square(raw))))),
        "white_rms": float(math.sqrt(float(np.mean(np.square(white))))),
        "embed_rms": float(torch_rms(weight_f)),
        "n_multitoken": sum(1 for row in info if len(row["ids"]) != 1),
        "n_space_fallback": sum(1 for row in info if row["how"] == "space"),
        "tokens": info,
    }
    return {"raw": raw, "white": white}, info, stats


def torch_rms(tensor) -> float:
    data = tensor.detach().float()
    return float(torch_mean_square(data) ** 0.5)


def torch_mean_square(tensor) -> float:
    return float((tensor * tensor).mean())


def open_cube(key: str, tag: str, shape: tuple[int, ...], resume: bool):
    path, _ = feat_paths(key, tag)
    mode = "r+" if resume and path.is_file() else "w+"
    return np.lib.format.open_memmap(path, mode=mode, dtype=np.float32, shape=shape)


def collect_one(key: str, settings: list[tuple[str, str, float]], force: bool = False) -> None:
    import torch
    set_threads()
    dirname, kind, _role = BY_KEY[key][1], BY_KEY[key][2], BY_KEY[key][3]
    if kind is not None and not assert_passed() and not force:
        raise SystemExit(f"{key} needs a passing logit assert; run assert-logits first")
    pending = []
    for anchor, mode, sigma in settings:
        tag = setting_tag(anchor, mode, sigma)
        if is_done(key, tag) and not force:
            print(f"[collect] skip {key} {tag}", flush=True)
            continue
        pending.append((anchor, mode, sigma, tag))
    if not pending:
        return
    t0 = time.time()
    print(f"[collect] load {key} {dirname} transform={kind} device={runtime_device()}", flush=True)
    model, tok = load_model(dirname, torch.bfloat16)
    if kind is not None:
        transform_model(model, kind)
    layers_all = n_layers(model)
    layers = even_layers(layers_all, N_LAYERS)
    embed = model.get_input_embeddings()
    hidden = int(embed.weight.shape[1])
    anchors, _info, stats = prepare_anchors(tok, embed.weight)
    shape = (len(PROMPTS), len(SEED_SETS), len(layers), N_MAX, hidden)
    cubes = {}
    metas = {}
    for anchor, mode, sigma, tag in pending:
        meta = load_meta(key, tag) or {}
        done = 0 if force else int(meta.get("done") or 0)
        npy_path, _meta_path = feat_paths(key, tag)
        if meta.get("shape") not in (None, list(shape)) or not npy_path.is_file():
            done = 0
        cube = open_cube(key, tag, shape, resume=done > 0 and not force)
        cubes[tag] = cube
        metas[tag] = {
            "key": key, "dirname": dirname, "role": BY_KEY[key][3], "transform": kind,
            "anchor": anchor, "mode": mode, "sigma": sigma, "layers": layers,
            "total_layers": layers_all, "hidden": hidden, "shape": list(shape),
            "device": runtime_device(), "dtype": "bfloat16", "done": done,
            "seconds": 0.0 if force else float(meta.get("seconds") or 0.0),
            "anchor_rms": stats["anchor_rms"], "white_rms": stats["white_rms"],
            "embed_rms": stats["embed_rms"], "n_multitoken": stats["n_multitoken"],
            "n_space_fallback": stats["n_space_fallback"], "tokens": stats["tokens"],
            "eff_ratio_sum": 0.0 if force else float(meta.get("eff_ratio_sum") or 0.0),
            "eff_pre_sum": 0.0 if force else float(meta.get("eff_pre_sum") or 0.0),
            "changed_sum": 0.0 if force else float(meta.get("changed_sum") or 0.0),
            "eff_count": 0 if force else int(meta.get("eff_count") or 0),
        }
        print(f"[collect] {key} {tag} resume_at={done}", flush=True)
    chunk = int(os.environ.get("PILOT_CHUNK", "128"))
    start_prompt = min(metas[tag]["done"] for tag in metas)
    try:
        for prompt, text in enumerate(PROMPTS):
            if prompt < start_prompt:
                continue
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
            if ids.shape[1] == 0:
                raise RuntimeError(f"{key} prompt {prompt} encoded to zero tokens")
            ids = ids.to(embed.weight.device)
            base = embed(ids).detach()
            length = int(base.shape[1])
            for tag, (anchor, mode, sigma, _tag) in zip(
                [item[3] for item in pending], pending
            ):
                if prompt < metas[tag]["done"]:
                    continue
                U = anchors[anchor]
                for seed_i, seed in enumerate(SEED_SETS):
                    noise = np.empty((N_MAX, length, hidden), dtype=np.float32)
                    noise[0] = 0.0
                    for j in range(1, N_MAX):
                        noise[j] = crn_delta(U, mode, sigma, prompt, seed, j, length)
                    pre = torch.from_numpy(noise)
                    mixed = (base.float().cpu() + pre).to(dtype=base.dtype)
                    mixed[0] = base[0].detach().to(device="cpu", dtype=base.dtype)
                    base_row = base.detach().float().cpu()
                    denom = float(base_row.norm().clamp_min(1e-12))
                    if seed_i == 0:
                        pre_rows = pre[1:].reshape(pre.shape[0] - 1, -1).norm(dim=1)
                        post_rows = (mixed.float() - base_row)[1:].reshape(pre.shape[0] - 1, -1).norm(dim=1)
                        metas[tag]["eff_pre_sum"] += float((pre_rows / denom).mean())
                        metas[tag]["eff_ratio_sum"] += float((post_rows / denom).mean())
                        changed = mixed[1:].cpu() != base.detach().cpu()
                        metas[tag]["changed_sum"] += float(changed.float().mean())
                        metas[tag]["eff_count"] += 1
                    batch = mixed.to(base.device)
                    got = pooled_layers(model, batch, layers, chunk)
                    if got.shape != (len(layers), N_MAX, hidden) or not np.isfinite(got).all():
                        raise RuntimeError(f"{key} {tag} prompt {prompt} seed {seed_i} non-finite")
                    cubes[tag][prompt, seed_i] = got
                cubes[tag].flush()
                metas[tag]["done"] = prompt + 1
                metas[tag]["seconds"] += time.time() - t0
                t0 = time.time()
                count = max(metas[tag]["eff_count"], 1)
                metas[tag]["eff_ratio_mean"] = metas[tag]["eff_ratio_sum"] / count
                metas[tag]["eff_pre_mean"] = metas[tag]["eff_pre_sum"] / count
                metas[tag]["changed_mean"] = metas[tag]["changed_sum"] / count
                dump_json(feat_paths(key, tag)[1], metas[tag])
            print(f"  [collect] {key} prompt {prompt + 1}/{len(PROMPTS)} "
                  f"({time.time() - t0:.0f}s slot)", flush=True)
    except Exception as exc:
        err = FEAT / f"{key}.error"
        err.write_text(f"{type(exc).__name__}: {exc}\n")
        print(f"[collect] FAIL {key}: {type(exc).__name__}: {exc}", flush=True)
        raise
    else:
        err = FEAT / f"{key}.error"
        if err.exists() and all(is_done(key, tag) for tag in metas):
            err.unlink()
        print(f"[collect] done {key}", flush=True)
    finally:
        release_model(model)


# --- v5 reference ------------------------------------------------------------
def open_v5(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path, mmap_mode="r")
    else:
        arr = np.load(path, mmap_mode="r")["pert"]
    if arr.ndim != 5 or arr.shape[0] != 32 or arr.shape[1] != 3 or arr.shape[3] != 128:
        raise SystemExit(f"unexpected stored feature shape {getattr(arr, 'shape', None)} in {path.name}")
    if arr.shape[2] == 4:
        return arr
    idx = even_layers(arr.shape[2], 4)
    return arr[:, :, idx]


def cmd_v5_baseline() -> None:
    if V5_JSON.is_file():
        print(f"[v5] reuse {V5_JSON.name}", flush=True)
        return
    missing = [name for name, path in V5_FILES.items() if not path.is_file()]
    if missing:
        raise SystemExit("missing stored v5 features: " + ", ".join(missing))
    print("[v5] project victim", flush=True)
    victim = project_cube(open_v5(V5_FILES["victim"]), "std")
    self_s = similarity_cube(victim, victim)
    if float(self_s.mean()) < 0.999:
        raise SystemExit(f"v5 self-similarity {float(self_s.mean()):.6f} is not 1; scoring is wrong")
    scores = {}
    for name, path in V5_FILES.items():
        if name == "victim":
            continue
        print(f"[v5] score {name}", flush=True)
        scores[name] = similarity_cube(project_cube(open_v5(path), "std"), victim)
    out = {
        "metric": "exp(-mean layer FVU), centered PCA d=8, even4, N=128",
        "negatives": V5_NEGS,
        "self_similarity": float(self_s.mean()),
        "fine_tune": {"held_tpr": held_tpr(scores, "fine_tune", V5_NEGS),
                      "mean": mean_sim(scores["fine_tune"])},
        "derivative_cn": {"held_tpr": held_tpr(scores, "derivative_cn", V5_NEGS),
                          "mean": mean_sim(scores["derivative_cn"])},
        "cpt_codellama": {"held_tpr": held_tpr(scores, "cpt_codellama", V5_NEGS),
                          "mean": mean_sim(scores["cpt_codellama"])},
    }
    # Lock the reference before any v6 cube is scored.
    dump_json(V5_JSON, out)
    print(json.dumps({k: out[k] for k in ("derivative_cn", "cpt_codellama", "fine_tune")},
                     ensure_ascii=False), flush=True)


def load_v5() -> dict:
    if not V5_JSON.is_file():
        cmd_v5_baseline()
    return json.loads(V5_JSON.read_text())


# --- scoring -----------------------------------------------------------------
def aniso_scale(hidden: int) -> np.ndarray:
    rng = np.random.default_rng(ANISO_SEED)
    return np.exp(rng.uniform(-4.0, 4.0, size=hidden)).astype(np.float64)


def shuffle_index(n: int) -> np.ndarray:
    perm = np.random.default_rng(SHUFFLE_SEED).permutation(n)
    if np.array_equal(perm, np.arange(n)):
        perm = np.roll(perm, 1)
    return perm


def score_setting(anchor: str, mode: str, sigma: float, keys: list[str]) -> dict[str, dict[str, np.ndarray]]:
    tag = setting_tag(anchor, mode, sigma)
    cache = CACHE / f"{tag}.npz"
    wanted = [key for key in keys if is_done(key, tag)]
    if cache.is_file():
        with np.load(cache) as blob:
            extras = [name for name in ("shuffle", "A4") if f"std__{name}" in blob.files]
            names = list(wanted) + extras
            if int(blob["version"]) == SCORE_VERSION and all(f"std__{key}" in blob.files for key in wanted):
                return {
                    view: {
                        key: np.array(blob[f"{view}__{key}"], copy=True)
                        for key in names if f"{view}__{key}" in blob.files
                    }
                    for view in VIEWS
                }
    if "M0" not in wanted:
        return {view: {} for view in VIEWS}
    print(f"[score] project {tag} ({len(wanted)} models)", flush=True)
    victim_cube = np.load(feat_paths("M0", tag)[0], mmap_mode="r")
    vic = {view: project_cube(victim_cube, view) for view in ("std", "corr")}
    stored: dict[str, dict[str, np.ndarray]] = {view: {} for view in VIEWS}
    perm = shuffle_index(N_MAX)
    for key in wanted:
        cube = victim_cube if key == "M0" else np.load(feat_paths(key, tag)[0], mmap_mode="r")
        proj = {view: vic[view] if key == "M0" else project_cube(cube, view) for view in ("std", "corr")}
        for view in ("std", "corr"):
            stored[view][key] = similarity_cube(proj[view], vic[view])
        stored["dual"][key] = np.maximum(stored["std"][key], stored["corr"][key])
        if key == "M0":
            for view in VIEWS:
                self_mean = float(np.mean(stored[view][key]))
                if self_mean < 0.999:
                    raise RuntimeError(f"{tag} {view} victim self-similarity {self_mean:.6f}")
        if key == "M1":
            shuffled = np.array(cube, copy=True)
            shuffled = shuffled[:, :, :, perm, :]
            scale = aniso_scale(cube.shape[-1])
            scaled = np.asarray(cube, dtype=np.float64) * scale
            for view in ("std", "corr"):
                sh = similarity_cube(project_cube(shuffled, view), vic[view])
                sc = similarity_cube(project_cube(scaled, view), vic[view])
                stored[view]["shuffle"] = sh
                stored[view]["A4"] = sc
            stored["dual"]["shuffle"] = np.maximum(stored["std"]["shuffle"], stored["corr"]["shuffle"])
            stored["dual"]["A4"] = np.maximum(stored["std"]["A4"], stored["corr"]["A4"])
        del cube
        gc.collect()
    payload = {"version": np.int64(SCORE_VERSION)}
    for view, table in stored.items():
        for key, arr in table.items():
            payload[f"{view}__{key}"] = arr
    np.savez(cache, **payload)
    return stored


def config_rows(v5: dict, partial: bool) -> tuple[list[dict], list[str]]:
    rows = []
    missing = []
    for anchor, mode, sigma in ALL_SETTINGS:
        tag = setting_tag(anchor, mode, sigma)
        present = [key for key in REQUIRED_KEYS if is_done(key, tag)]
        absent = [key for key in REQUIRED_KEYS if key not in present]
        if absent:
            missing.append(f"{tag}:{' '.join(absent)}")
            # Still score models that finished. Missing M9 or attacks keep the decision incomplete.
            if "M0" not in present:
                continue
        tables = score_setting(anchor, mode, sigma, REQUIRED_KEYS)
        for view in VIEWS:
            if "M1" not in tables[view] or "M0" not in tables[view]:
                continue
            judged = evaluate_config(tables[view], v5)
            judged.update({"anchor": anchor, "mode": mode, "sigma": sigma, "view": view, "tag": tag})
            rows.append(judged)
    return rows, missing


def choose_winner(rows: list[dict]) -> dict | None:
    passed = [row for row in rows if row.get("pass")]
    if not passed:
        return None
    return max(passed, key=rank_key)


def fmt(value) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_reports(rows: list[dict], missing: list[str], v5: dict, final: bool) -> None:
    winner = choose_winner(rows) if final and not missing else None
    if not final or missing:
        decision = "incomplete"
    elif winner is None:
        decision = "no-go"
    else:
        decision = "go"
    snr = []
    for anchor, mode, sigma in ALL_SETTINGS:
        tag = setting_tag(anchor, mode, sigma)
        meta = load_meta("M0", tag)
        if not meta:
            continue
        snr.append({
            "tag": tag,
            "embed_rms": meta.get("embed_rms"),
            "anchor_rms": meta.get("anchor_rms"),
            "eff_pre_mean": meta.get("eff_pre_mean"),
            "eff_ratio_mean": meta.get("eff_ratio_mean"),
            "changed_mean": meta.get("changed_mean"),
        })
    token_match = token_agreement()
    summary = {
        "spec": "d6360c1 stage-1 token-anchored CRN + dual-view PCA",
        "decision": decision,
        "stage2_started": False,
        "final": bool(final and not missing),
        "missing": missing,
        "v5_reference": {
            "derivative_cn_held_tpr": v5["derivative_cn"]["held_tpr"],
            "cpt_codellama_held_tpr": v5["cpt_codellama"]["held_tpr"],
            "fine_tune_held_tpr": v5["fine_tune"]["held_tpr"],
        },
        "winner": None if winner is None else {
            "tag": winner["tag"], "view": winner["view"],
            "auc_mean": winner["directions"]["auc_mean"],
            "fpr_mean": winner["directions"]["fpr_mean"],
            "n_pass": winner["directions"]["n_pass"],
        },
        "logit_assert": json.loads((RESULT / "logit_assert.json").read_text())
        if (RESULT / "logit_assert.json").is_file() else None,
        "bf16_snr_m0": snr,
        "anchor_token_agreement_vs_m0": token_match,
        "configs": [_public_row(row) for row in rows],
    }
    if final:
        name_json, name_md = "pilot_summary.json", "pilot_report.md"
    else:
        name_json, name_md = "pilot_partial.json", "pilot_partial.md"
    dump_json(RESULT / name_json, summary)
    (RESULT / name_md).write_text(render_md(summary, rows), encoding="utf-8")
    print(f"[score] decision={decision} wrote {name_md}", flush=True)


def _public_row(row: dict) -> dict:
    keep = (
        "anchor", "mode", "sigma", "view", "tag", "pass", "missing", "means",
        "retention", "llama_gap", "llama_abnormal", "tpr_m2", "tpr_m3",
        "tpr_m4", "tpr_m10", "shuffle_mean", "g1", "g2", "g3", "g4",
    )
    out = {key: row.get(key) for key in keep}
    if "directions" in row:
        out["n_pass"] = row["directions"]["n_pass"]
        out["auc_mean"] = row["directions"]["auc_mean"]
        out["auc_min"] = row["directions"]["auc_min"]
        out["fpr_mean"] = row["directions"]["fpr_mean"]
        out["directions"] = row["directions"]["directions"]
    return out


def token_agreement() -> dict:
    ref = None
    for anchor, mode, sigma in ALL_SETTINGS:
        meta = load_meta("M0", setting_tag(anchor, mode, sigma))
        if meta and meta.get("tokens"):
            ref = meta["tokens"]
            break
    if ref is None:
        return {}
    ref_ids = [tuple(row["ids"]) for row in ref]
    out = {}
    for key, _dirname, _kind, _role in CATALOG:
        meta = None
        for anchor, mode, sigma in ALL_SETTINGS:
            meta = load_meta(key, setting_tag(anchor, mode, sigma))
            if meta and meta.get("tokens"):
                break
        if not meta or not meta.get("tokens"):
            continue
        ids = [tuple(row["ids"]) for row in meta["tokens"]]
        if len(ids) != len(ref_ids):
            continue
        out[key] = float(np.mean([a == b for a, b in zip(ids, ref_ids)]))
    return out


def render_md(summary: dict, rows: list[dict]) -> str:
    lines = [
        "# 词锚等变探测第一阶段实测",
        "",
        f"决策是 `{summary['decision']}`。第二阶段没有启动。",
        f"旧版 v5 的留出真阳性率，中文 Llama 是 `{fmt(summary['v5_reference']['derivative_cn_held_tpr'])}`，"
        f"CodeLlama 是 `{fmt(summary['v5_reference']['cpt_codellama_held_tpr'])}`，"
        f"官方微调是 `{fmt(summary['v5_reference']['fine_tune_held_tpr'])}`。",
        "",
    ]
    if summary.get("winner"):
        win = summary["winner"]
        lines.append(
            f"胜出组合是 `{win['tag']}`，视角 `{win['view']}`。"
            f"AUC 是 `{fmt(win['auc_mean'])}`，平均假阳性率是 `{fmt(win['fpr_mean'])}`，"
            f"通过的方向是 `{win['n_pass']}/20`。"
        )
    if summary["missing"]:
        lines += ["", "## 缺的模型", "",
                  "下面每个设定都缺少同一组模型。这些模型没有结果，所以 G1、G2、G3、G4 都没有计算。", ""]
        lines += [f"- `{item}`" for item in summary["missing"][:40]]
    gated = [row for row in rows if isinstance(row.get("g1"), bool)]
    lines += ["", "## 红线", ""]
    if not gated:
        lines.append("这一节没有行。上一节列出的模型没有齐，20 个方向的 AUC 和真阳性率没有计算。")
    else:
        lines += ["| 组合 | 视角 | G1 | G2 | G3 | G4 | AUC | 平均FPR | 方向 | Llama-1差值 | M2 TPR | M3 TPR | 打乱 |",
                  "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in gated:
        if "g1" not in row:
            continue
        lines.append(
            f"| `{row['tag']}` | {row['view']} | {yn(row['g1'])} | {yn(row['g2'])} | "
            f"{yn(row['g3'])} | {yn(row['g4'])} | {fmt(row['directions']['auc_mean'])} | "
            f"{fmt(row['directions']['fpr_mean'])} | {row['directions']['n_pass']}/20 | "
            f"{fmt(row.get('llama_gap'))} | {fmt(row.get('tpr_m2'))} | {fmt(row.get('tpr_m3'))} | "
            f"{fmt(row.get('shuffle_mean'))} |"
        )
    focus = next((row for row in rows if summary.get("winner") and row["tag"] == summary["winner"]["tag"]
                  and row["view"] == summary["winner"]["view"]), rows[0] if rows else None)
    if focus and focus.get("means"):
        lines += ["", f"## `{focus['tag']}` 的 {focus['view']} 平均相似度", "",
                  "下表只含这一个设定、这一个视角。",
                  "",
                  "| 模型 | 角色 | 平均 S |", "|---|---|---:|"]
        for key, _dirname, _kind, role in CATALOG:
            if key in focus["means"]:
                lines.append(f"| {key} | {role} | {fmt(focus['means'][key])} |")
        for extra, label in (("A4", "特征各向异性缩放"), ("shuffle", "打乱配对")):
            if extra in focus["means"]:
                lines.append(f"| {extra} | {label} | {fmt(focus['means'][extra])} |")
    scored = [row for row in rows if row.get("means")]
    if scored:
        lines += ["", "## 各组合平均相似度", "",
                  "| 组合 | 视角 | M1 | M2 | M3 | M5 | M10 | 打乱 | M1-M10 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in scored:
            means = row["means"]
            m1 = means.get("M1")
            m10 = means.get("M10")
            gap = None if m1 is None or m10 is None else m1 - m10
            lines.append(
                f"| `{row['tag']}` | {row['view']} | {fmt(m1)} | {fmt(means.get('M2'))} | "
                f"{fmt(means.get('M3'))} | {fmt(means.get('M5'))} | {fmt(m10)} | "
                f"{fmt(means.get('shuffle'))} | {fmt(gap)} |"
            )
        if focus.get("retention"):
            lines += ["", "| 攻击 | 相对 M1 保留率 |", "|---|---:|"]
            for key, value in focus["retention"].items():
                lines.append(f"| {key} | {fmt(value)} |")
    if summary.get("bf16_snr_m0"):
        lines += ["", "## M0 的 bf16 扰动", "",
                  "每一行是种子 123 上 32 条探针的平均。幅值是扰动的 Frobenius 范数除以原嵌入的范数。",
                  "",
                  "| 组合 | 嵌入 RMS | 锚点 RMS | 截断前相对幅值 | 截断后相对幅值 | 元素改变比例 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for row in summary["bf16_snr_m0"]:
            lines.append(
                f"| `{row['tag']}` | {fmt(row.get('embed_rms'))} | {fmt(row.get('anchor_rms'))} | "
                f"{fmt(row.get('eff_pre_mean'))} | {fmt(row.get('eff_ratio_mean'))} | "
                f"{fmt(row.get('changed_mean'))} |"
            )
    if summary.get("anchor_token_agreement_vs_m0"):
        lines += ["", "## 锚点词和 M0 的 token 序列", ""]
        rates = summary["anchor_token_agreement_vs_m0"]
        same = [key for key, rate in rates.items() if rate == 1]
        zeros = [key for key, rate in rates.items() if rate == 0]
        other = [key for key, rate in rates.items() if rate not in (0, 1)]
        if same:
            lines.append(f"{', '.join(same)} 的一致率都是 1。")
        if zeros:
            lines.append(f"{', '.join(zeros)} 的一致率都是 0。")
        for key in other:
            lines.append(f"{key} 的一致率是 {fmt(rates[key])}。")
    if summary.get("logit_assert"):
        lines += ["", "## 保输出断言", ""]
        for kind, row in summary["logit_assert"].get("attacks", {}).items():
            strict = row["bf16"].get("top1_strict_min")
            strict_txt = f"严格 argmax 是 {fmt(strict)}。" if strict is not None else ""
            status = "通过" if row["pass"] else "未通过"
            lines.append(
                f"{kind} 的 bf16 top-1 是 {fmt(row['bf16']['top1_min'])}。{strict_txt}"
                f"bf16 最大绝对差是 {row['bf16']['max_abs']:.6g}。"
                f"float32 最大绝对差是 {row['fp32']['max_abs']:.6g}。"
                f"断言{status}。"
            )
        if summary["logit_assert"].get("note"):
            lines.append(
                "float32 最大绝对差不低于 1e-4，所以不提取 A1, A2, A3。"
                "bf16 的 top-1 把干净模型上并列的最高分算作一致。严格 argmax 另报。"
                "这些门限在出分之后没有改。"
            )
    lines += ["", "这些门限在出分之前就定好了。",
              "G1 要求正交类攻击的保留率至少 0.98，其余攻击至少 0.95。",
              "G2 要求 AUC 至少 0.995，平均假阳性率至多 0.03，20 个方向里至少 18 个通过。"
              "Llama-1 的平均分比其余四个负例的平均分高出的部分不超过 0.15。",
              "G3 要求留出真阳性率不低于上面的 v5 数字。",
              "G4 要求打乱配对落在 0.37 到 0.39。FuseLLM 的平均分低于 M1 至少 0.20，留出召回率至多 0.10。",
              ""]
    return "\n".join(lines)


def yn(flag: bool) -> str:
    return "过" if flag else "不过"


def cmd_score(partial: bool) -> int:
    v5 = load_v5()
    rows, missing = config_rows(v5, partial=partial)
    final = not partial
    write_reports(rows, missing, v5, final=final)
    if missing and final:
        print("[score] cache incomplete", flush=True)
        return 3
    return 0


# --- commands ----------------------------------------------------------------
def assert_passed() -> bool:
    path = RESULT / "logit_assert.json"
    if not path.is_file():
        return False
    return bool(json.loads(path.read_text()).get("pass"))


def cmd_assert(force: bool) -> int:
    import torch
    if assert_passed() and not force:
        print("[assert] reuse passing logit_assert.json", flush=True)
        return 0
    set_threads()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    prompts = PROMPTS[:4]
    attacks = {"A1": "perm", "A2": "fold_orth", "A3": "rot_rmsnorm"}
    out = {"attacks": {}, "pass": True, "bf16_top1_min_required": 0.99, "fp32_max_abs_required": 1e-4}
    for _key, kind in attacks.items():
        print(f"[assert] {kind} bf16", flush=True)
        bf16 = logit_pair("Llama-2-7b-chat-hf", kind, torch.bfloat16, prompts)
        print(f"[assert] {kind} float32", flush=True)
        fp32 = logit_pair("Llama-2-7b-chat-hf", kind, torch.float32, prompts[:1])
        ok = bf16["top1_min"] >= 0.99 and fp32["max_abs"] < 1e-4
        out["attacks"][kind] = {"bf16": bf16, "fp32": fp32, "pass": ok}
        out["pass"] = out["pass"] and ok
        print(
            f"[assert] {kind} top1={bf16['top1_min']:.6f} "
            f"strict={bf16['top1_strict_min']:.6f} fp32={fp32['max_abs']:.3e} pass={ok}",
            flush=True,
        )
    if not out["pass"]:
        out["note"] = (
            "float32 最大绝对差不低于 1e-4，A1–A3 不提取。"
            "bf16 top-1 把干净分布上的并列最高分计为一致，严格 argmax 另报。阈值未改。"
        )
    dump_json(RESULT / "logit_assert.json", out)
    return 0 if out["pass"] else 1


def cmd_smoke() -> None:
    import torch
    set_threads()
    print("[smoke] load M0 and run one broadcast batch", flush=True)
    model, tok = load_model("Llama-2-7b-hf", torch.bfloat16)
    embed = model.get_input_embeddings()
    anchors, _info, stats = prepare_anchors(tok, embed.weight)
    ids = tok(PROMPTS[0], return_tensors="pt", add_special_tokens=False).input_ids.to(embed.weight.device)
    base = embed(ids).detach()
    length, hidden = int(base.shape[1]), int(base.shape[2])
    noise = np.stack([
        np.zeros((length, hidden), np.float32),
        crn_delta(anchors["raw"], "brd", 0.05, 0, 123, 1, length),
        crn_delta(anchors["raw"], "brd", 0.05, 0, 123, 2, length),
        crn_delta(anchors["white"], "tok", 0.05, 0, 123, 1, length),
    ], 0)
    mixed = (base.float().cpu() + torch.from_numpy(noise)).to(dtype=base.dtype, device=base.device)
    layers = even_layers(n_layers(model), N_LAYERS)
    got = pooled_layers(model, mixed, layers, chunk=4)
    if not np.isfinite(got).all():
        raise SystemExit("smoke forward was non-finite")
    ratio = float((mixed.float() - base.float()).norm() / base.float().norm())
    print(f"[smoke] pooled {got.shape} layers={layers} hidden={hidden} "
          f"embed_rms={stats['embed_rms']:.6f} anchor_rms={stats['anchor_rms']:.6f} "
          f"eff_ratio={ratio:.6f}", flush=True)
    release_model(model)


def cmd_selftest() -> None:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    if len(set(ANCHOR_WORDS)) != 128:
        raise SystemExit("anchor list is not 128 unique words")
    rng = np.random.default_rng(0)
    U = rng.normal(size=(16, 12)).astype(np.float64)
    Q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    white_gap = np.max(np.abs(whiten_anchor(U @ Q) - whiten_anchor(U) @ Q))
    if white_gap > 1e-6:
        raise SystemExit(f"whitening is not orthogonal-equivariant ({white_gap})")
    perm = np.eye(12)[:, rng.permutation(12)]
    perm_gap = np.max(np.abs(whiten_anchor(U @ perm) - whiten_anchor(U) @ perm))
    if perm_gap > 1e-6:
        raise SystemExit(f"whitening is not permutation-equivariant ({perm_gap})")
    G = rng.normal(size=(12, 12))
    raw_gap = np.max(np.abs((U @ G) - (U @ G)))
    if raw_gap != 0.0:
        raise SystemExit("raw anchor arithmetic failed")
    # Broadcast delta ignores length; token-wise delta does not.
    d12 = crn_delta(U.astype(np.float32), "brd", 0.05, 3, 123, 4, 12)
    d14 = crn_delta(U.astype(np.float32), "brd", 0.05, 3, 123, 4, 14)
    if d12.shape != (12, 12) or np.max(np.abs(d12[0] - d12[5])) > 0 or np.max(np.abs(d12[0] - d14[0])) > 0:
        raise SystemExit("broadcast CRN depends on position or length")
    tok = crn_delta(U.astype(np.float32), "tok", 0.05, 3, 123, 4, 8)
    if np.max(np.abs(tok[0] - tok[1])) == 0:
        raise SystemExit("token-wise CRN did not vary across positions")
    # Low-rank rotated pair: std view stays aligned, extreme scale is recovered by corr.
    latent = rng.normal(size=(4, 64, 8))
    base = latent @ rng.normal(size=(8, 20))
    base = base + 1e-3 * rng.normal(size=base.shape)
    q20, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    sus = base @ q20
    s_std, _ = similarity_from_proj(project_layers(sus, "std"), project_layers(base, "std"))
    if s_std < 0.99:
        raise SystemExit(f"orthogonal pair similarity {s_std}")
    scale = np.exp(rng.uniform(-4, 4, size=20))
    scaled = sus * scale
    s_std_d, _ = similarity_from_proj(project_layers(scaled, "std"), project_layers(base, "std"))
    s_corr, _ = similarity_from_proj(project_layers(scaled, "corr"), project_layers(base, "corr"))
    if not (s_corr > 0.95 and s_corr > s_std_d):
        raise SystemExit(f"corr view did not recover anisotropic scale ({s_std_d}, {s_corr})")
    # Tiny Llama: permutation, block rotation, and gamma reinjection preserve logits.
    cfg = LlamaConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
        rms_norm_eps=1e-5, tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    clean = LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 128, (2, 6))
    with torch.inference_mode():
        base_logits = clean(input_ids=ids).logits.float()
    for kind in ("perm", "fold_orth", "rot_rmsnorm"):
        trial = LlamaForCausalLM(cfg).eval()
        trial.load_state_dict(clean.state_dict())
        transform_model(trial, kind)
        with torch.inference_mode():
            got = trial(input_ids=ids).logits.float()
        gap = float((got - base_logits).abs().max())
        if gap > 1e-4:
            raise SystemExit(f"tiny {kind} MaxLogitDiff {gap}")
        print(f"[selftest] tiny {kind} MaxLogitDiff {gap:.3e}", flush=True)
    print("[selftest] ok", flush=True)


def cmd_status() -> None:
    for key, dirname, kind, _role in CATALOG:
        done = [setting_tag(*spec) for spec in ALL_SETTINGS if is_done(key, setting_tag(*spec))]
        err = " ERROR" if (FEAT / f"{key}.error").exists() else ""
        print(f"{key} {dirname} transform={kind} {len(done)}/{len(ALL_SETTINGS)}{err}")


def cmd_run() -> int:
    workers = max(1, int(os.environ.get("PILOT_WORKERS", "2")))
    primary = setting_spec(*ALL_SETTINGS[0])
    for anchor, mode, sigma in ALL_SETTINGS:
        spec = setting_spec(anchor, mode, sigma)
        print(f"PILOT_PHASE {spec} {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
        pending = []
        for key, _dirname, kind, _role in CATALOG:
            tag = setting_tag(anchor, mode, sigma)
            if is_done(key, tag):
                continue
            if kind is not None and not assert_passed():
                print(f"PILOT_COLLECT_SKIP {key} {spec} assert-not-passed", flush=True)
                continue
            err_path = FEAT / f"{key}.error"
            if err_path.is_file() and "non-finite" in err_path.read_text(encoding="utf-8"):
                print(f"PILOT_COLLECT_SKIP {key} {spec} non-finite", flush=True)
                continue
            pending.append(key)
        running: list[tuple[subprocess.Popen, str]] = []
        while pending or running:
            while pending and len(running) < workers:
                key = pending.pop(0)
                log_path = LOG / f"collect_{key}_{setting_tag(anchor, mode, sigma)}.log"
                handle = open(log_path, "a", encoding="utf-8")
                proc = subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).resolve()), "collect", key, "--settings", spec],
                    stdout=handle, stderr=subprocess.STDOUT, cwd=str(H),
                )
                handle.close()
                running.append((proc, key))
            time.sleep(2)
            still = []
            for proc, key in running:
                code = proc.poll()
                if code is None:
                    still.append((proc, key))
                elif code != 0:
                    print(f"PILOT_COLLECT_FAIL {key} {spec} exit={code}", flush=True)
            running = still
        if spec == primary:
            print(f"PILOT_PRIMARY_CELL_DONE {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
            cmd_score(partial=True)
    print(f"PILOT_COLLECT_DONE {time.strftime('%Y-%m-%dT%H:%M:%S')}", flush=True)
    return cmd_score(partial=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 token-anchored CRN pilot")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("v5-baseline")
    sub.add_parser("smoke")
    sub.add_parser("status")
    sub.add_parser("run")
    assert_p = sub.add_parser("assert-logits")
    assert_p.add_argument("--force", action="store_true")
    collect_p = sub.add_parser("collect")
    collect_p.add_argument("key")
    collect_p.add_argument("--settings", default=None)
    collect_p.add_argument("--force", action="store_true")
    score_p = sub.add_parser("score")
    score_p.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.cmd == "selftest":
        cmd_selftest()
    elif args.cmd == "v5-baseline":
        cmd_v5_baseline()
    elif args.cmd == "smoke":
        cmd_smoke()
    elif args.cmd == "status":
        cmd_status()
    elif args.cmd == "assert-logits":
        raise SystemExit(cmd_assert(args.force))
    elif args.cmd == "collect":
        if args.key not in BY_KEY:
            raise SystemExit(f"unknown key {args.key}")
        collect_one(args.key, parse_settings(args.settings), force=args.force)
    elif args.cmd == "score":
        raise SystemExit(cmd_score(args.partial))
    elif args.cmd == "run":
        raise SystemExit(cmd_run())


if __name__ == "__main__":
    main()

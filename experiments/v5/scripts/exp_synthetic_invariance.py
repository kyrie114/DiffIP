#!/usr/bin/env python3
"""Two-block synthetic Transformer invariance premises and counterexamples.

Matches the protocol described in Section III notes: width 32, 4 heads, RoPE,
SiLU gate, RMSNorm eps 1e-6, 32 probes at 2e-3, four token sequences, PCA-8
full SVD, ALS reversion. Writes machine-readable FVU / S_norm for every row.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src")]

from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402

OUT = ROOT / "experiments" / "v5" / "sota_scores" / "exp_synthetic_invariance_result.json"

WIDTH = 32
HEADS = 4
HEAD_DIM = WIDTH // HEADS
N_PROBE = 32
SIGMA = 2e-3
N_SEQ = 4
SEQ_LEN = 8
DIMS = 8
SEED = 20261130


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * (x / rms)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.n1 = RMSNorm(dim)
        self.n2 = RMSNorm(dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim * 2, bias=False)
        self.up = nn.Linear(dim, dim * 2, bias=False)
        self.down = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.n1(x)
        q = self.wq(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        att = torch.softmax(att, dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.wo(y)
        h = self.n2(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(64, WIDTH)
        self.blocks = nn.ModuleList([Block(WIDTH, HEADS) for _ in range(2)])
        inv = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
        t = torch.arange(SEQ_LEN).float()
        freqs = torch.outer(t, inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos()[None, None, :, :])
        self.register_buffer("sin", emb.sin()[None, None, :, :])

    def hidden(self, embeds: torch.Tensor) -> list[torch.Tensor]:
        x = embeds
        outs = []
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
            outs.append(x)
        return outs


def clone_model(src: TinyLM) -> TinyLM:
    dst = TinyLM()
    dst.load_state_dict(src.state_dict())
    dst.eval()
    return dst


def fold_rmsnorm(model: TinyLM) -> None:
    with torch.no_grad():
        for block in model.blocks:
            g1 = block.n1.weight.data.clone()
            block.wq.weight.data *= g1
            block.wk.weight.data *= g1
            block.wv.weight.data *= g1
            block.n1.weight.data.fill_(1.0)
            g2 = block.n2.weight.data.clone()
            block.gate.weight.data *= g2
            block.up.weight.data *= g2
            block.n2.weight.data.fill_(1.0)


def apply_perm(model: TinyLM, perm: torch.Tensor, permute_embed: bool) -> None:
    with torch.no_grad():
        if permute_embed:
            model.embed.weight.data = model.embed.weight.data[:, perm]
        for block in model.blocks:
            block.n1.weight.data = block.n1.weight.data[perm]
            block.n2.weight.data = block.n2.weight.data[perm]
            for lin in (block.wq, block.wk, block.wv, block.gate, block.up):
                lin.weight.data = lin.weight.data[:, perm]
            # Writers into the residual stream only permute output channels.
            # Attention/MLP inputs are not the residual coordinates.
            block.wo.weight.data = block.wo.weight.data[perm, :]
            block.down.weight.data = block.down.weight.data[perm, :]


def apply_right_ortho(model: TinyLM, q: torch.Tensor, rotate_embed: bool) -> None:
    """Right-multiply residual stream by Q: W_in <- W_in Q, W_out <- Q^T W_out."""
    with torch.no_grad():
        if rotate_embed:
            model.embed.weight.data = model.embed.weight.data @ q
        for block in model.blocks:
            block.n1.weight.data = block.n1.weight.data  # already folded to 1 when required
            for lin in (block.wq, block.wk, block.wv, block.gate, block.up):
                lin.weight.data = lin.weight.data @ q
            block.wo.weight.data = q.T @ block.wo.weight.data
            block.down.weight.data = q.T @ block.down.weight.data


def apply_diag(model: TinyLM, scale: torch.Tensor, fold: bool) -> None:
    with torch.no_grad():
        if fold:
            fold_rmsnorm(model)
        model.embed.weight.data = model.embed.weight.data * scale
        for block in model.blocks:
            for lin in (block.wq, block.wk, block.wv, block.gate, block.up):
                lin.weight.data = lin.weight.data / scale
            block.wo.weight.data = block.wo.weight.data * scale[:, None]
            block.down.weight.data = block.down.weight.data * scale[:, None]


def random_ortho(dim: int, gen: torch.Generator) -> torch.Tensor:
    a = torch.randn(dim, dim, generator=gen)
    q, r = torch.linalg.qr(a)
    s = torch.sign(torch.diag(r))
    s[s == 0] = 1
    return q * s


def block_ortho(dim: int, heads: int, gen: torch.Generator) -> torch.Tensor:
    hd = dim // heads
    blocks = [random_ortho(hd, gen) for _ in range(heads)]
    return torch.block_diag(*blocks)


def collect_clouds(model: TinyLM, orig: TinyLM, token_ids: torch.Tensor, noise: torch.Tensor,
                   probe_map: torch.Tensor | None, dtype: torch.dtype,
                   rotate_clean_embed: bool = False) -> np.ndarray:
    """Return [n_seq, 2, n_probe, width] mean-pooled block outputs.

    Clean embeddings always come from the original table. Premise rows push
    (e + sigma eps) through probe_map. The probe-unrotated counterexample
    instead feeds EQ + sigma eps by rotating only the clean embedding.
    """
    model = model.to(dtype=dtype)
    orig = orig.to(dtype=dtype)
    clouds = []
    with torch.no_grad():
        for s in range(token_ids.shape[0]):
            clean = orig.embed(token_ids[s : s + 1]).to(dtype)
            seq = []
            for j in range(N_PROBE):
                eps = torch.zeros_like(clean) if j == 0 else (SIGMA * noise[s, j]).to(dtype)
                mapped = None if probe_map is None else probe_map.to(dtype)
                def apply_map(t):
                    if mapped is None:
                        return t
                    if mapped.ndim == 1:
                        return t * mapped
                    return t @ mapped
                if rotate_clean_embed and mapped is not None:
                    e = apply_map(clean) + eps
                else:
                    e = apply_map(clean + eps)
                hs = model.hidden(e)
                seq.append(torch.stack([h[0].mean(0).float() for h in hs], dim=0))
            clouds.append(torch.stack(seq, dim=1))
    return torch.stack(clouds, dim=0).cpu().numpy()


def score_pair(sus: np.ndarray, vic: np.ndarray) -> dict:
    """sus/vic: [n_seq, n_layer, n_probe, width]."""
    fvus = []
    snorms = []
    identities = []
    s_raw = []
    for s in range(sus.shape[0]):
        layer_fvu = []
        layer_d = []
        for ell in range(sus.shape[1]):
            pr = project_sequences(sus[s, ell][None, ...], vic[s, ell][None, ...], DIMS)
            dist = fit_step_alignment(pr.suspect[0], pr.victim[0]).distance
            vc = pr.victim[0] - pr.victim[0].mean(0, keepdims=True)
            vvar = float(np.mean(np.sum(vc * vc, axis=1)))
            fvu = float(np.clip(dist / max(vvar, 1e-30), 0.0, 1.0))
            layer_fvu.append(fvu)
            layer_d.append(dist)
            identities.append(float(np.max(np.abs(sus[s, ell] - vic[s, ell]))))
        fvus.append(layer_fvu)
        s_raw.append(math.exp(-float(np.mean(layer_d))))
        snorms.append(math.exp(-float(np.mean(layer_fvu))))
    fvu_arr = np.asarray(fvus)
    return {
        "identity_max": float(np.max(identities)),
        "max_fvu": float(fvu_arr.max()),
        "mean_fvu": float(fvu_arr.mean()),
        "min_s_norm": float(np.min(snorms)),
        "mean_s_norm": float(np.mean(snorms)),
        "mean_s": float(np.mean(s_raw)),
    }


def feature_map_score(vic: np.ndarray, mapped: np.ndarray) -> dict:
    return score_pair(mapped, vic)


def main() -> None:
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    base = TinyLM().double().eval()
    with torch.no_grad():
        for block in base.blocks:
            block.n1.weight.data = 0.5 + torch.rand(WIDTH, generator=gen, dtype=torch.float64)
            block.n2.weight.data = 0.5 + torch.rand(WIDTH, generator=gen, dtype=torch.float64)
    token_ids = torch.randint(0, 64, (N_SEQ, SEQ_LEN), generator=gen)
    noise = torch.randn(N_SEQ, N_PROBE, SEQ_LEN, WIDTH, generator=gen)
    perm = torch.randperm(WIDTH, generator=gen)
    q = random_ortho(WIDTH, gen)
    q_block = block_ortho(WIDTH, HEADS, gen)
    diag = torch.rand(WIDTH, generator=gen) * 3.75 + 0.25

    vic = collect_clouds(base, base, token_ids, noise, None, torch.float64)
    self_score = score_pair(vic, vic)

    rows = []

    def add(name: str, rec: dict, **extra):
        rec = {"case": name, **rec, **extra}
        rows.append(rec)
        print(
            f"{name}: identity={rec['identity_max']:.3e} "
            f"max_fvu={rec['max_fvu']:.3e} min_Snorm={rec['min_s_norm']:.4f}",
            flush=True,
        )

    add("self_comparison", self_score)

    # Premise rows
    m = clone_model(base)
    apply_perm(m, perm, permute_embed=True)
    pmap = torch.eye(WIDTH, dtype=torch.float64)[:, perm]
    add("permutation_embed_and_probe",
        score_pair(collect_clouds(m, base, token_ids, noise, pmap, torch.float64), vic))

    m = clone_model(base)
    fold_rmsnorm(m)
    apply_right_ortho(m, q, rotate_embed=True)
    add("folded_orthogonal_probe_included",
        score_pair(collect_clouds(m, base, token_ids, noise, q, torch.float64), vic))

    m = clone_model(base)
    fold_rmsnorm(m)
    apply_right_ortho(m, q_block, rotate_embed=True)
    add("folded_block_orthogonal_probe_included",
        score_pair(collect_clouds(m, base, token_ids, noise, q_block, torch.float64), vic))

    # Counterexamples
    m = clone_model(base)
    fold_rmsnorm(m)
    apply_right_ortho(m, q, rotate_embed=True)
    add("folded_orthogonal_probe_unrotated",
        score_pair(collect_clouds(m, base, token_ids, noise, q, torch.float64,
                                  rotate_clean_embed=True), vic))

    m = clone_model(base)
    apply_right_ortho(m, q, rotate_embed=True)
    add("orthogonal_gain_not_folded",
        score_pair(collect_clouds(m, base, token_ids, noise, q, torch.float64), vic))

    m = clone_model(base)
    fold_rmsnorm(m)
    apply_right_ortho(m, q, rotate_embed=False)
    add("folded_orthogonal_embed_fixed",
        score_pair(collect_clouds(m, base, token_ids, noise, None, torch.float64), vic))

    m = clone_model(base)
    apply_perm(m, perm, permute_embed=False)
    add("permutation_embed_fixed",
        score_pair(collect_clouds(m, base, token_ids, noise, None, torch.float64), vic))

    m = clone_model(base)
    apply_diag(m, diag, fold=True)
    add("folded_positive_diagonal_noise_scaled",
        score_pair(collect_clouds(m, base, token_ids, noise * diag, diag, torch.float64), vic))

    m = clone_model(base)
    apply_diag(m, diag, fold=True)
    add("folded_positive_diagonal_noise_unscaled",
        score_pair(collect_clouds(m, base, token_ids, noise, diag, torch.float64), vic))

    # Feature-space maps on the collected cloud
    add("feature_space_permutation",
        feature_map_score(vic, vic[..., perm.numpy()]))
    add("feature_space_orthogonal",
        feature_map_score(vic, vic @ q.numpy()))
    add("feature_space_diagonal",
        feature_map_score(vic, vic * diag.numpy()))
    add("feature_space_isotropic_0.3",
        feature_map_score(vic, vic * 0.3))
    add("feature_space_tanh",
        feature_map_score(vic, np.tanh(vic)))

    # Arithmetic premise
    m32 = clone_model(base).float()
    fold_rmsnorm(m32)
    apply_right_ortho(m32, q.float(), rotate_embed=True)
    vic32 = collect_clouds(base.float(), base.float(), token_ids, noise, None, torch.float32)
    sus32 = collect_clouds(m32, base.float(), token_ids, noise, q.float(), torch.float32)
    add("float32_folded_orthogonal", score_pair(sus32, vic32))

    mbf = clone_model(base).to(torch.bfloat16)
    fold_rmsnorm(mbf)
    apply_right_ortho(mbf, q.to(torch.bfloat16), rotate_embed=True)
    vic_bf = collect_clouds(base.to(torch.bfloat16), base.to(torch.bfloat16), token_ids, noise, None, torch.bfloat16)
    sus_bf = collect_clouds(mbf, base.to(torch.bfloat16), token_ids, noise, q.to(torch.bfloat16), torch.bfloat16)
    add("bfloat16_folded_orthogonal", score_pair(sus_bf, vic_bf))

    out = {
        "protocol": {
            "width": WIDTH,
            "heads": HEADS,
            "blocks": 2,
            "n_probe": N_PROBE,
            "sigma": SIGMA,
            "n_seq": N_SEQ,
            "seq_len": SEQ_LEN,
            "pca_dims": DIMS,
            "seed": SEED,
        },
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

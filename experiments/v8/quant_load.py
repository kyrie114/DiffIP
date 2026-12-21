"""Dequantize published GPTQ/AWQ checkpoints into a standard fp16/bf16 module.

The experiment env has no optimum/gptqmodel, so weights are unpacked on CPU
and copied into an empty transformers model. Forward then uses inputs_embeds
like every other panel model.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def _shard_map(path: Path) -> dict[str, Path]:
    index = path / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        return {k: path / v for k, v in weight_map.items()}
    single = path / "model.safetensors"
    if single.exists():
        with safe_open(single, framework="pt") as handle:
            return {k: single for k in handle.keys()}
    raise FileNotFoundError(f"no safetensors in {path}")


def _read(shards: dict[str, Path], key: str) -> torch.Tensor:
    with safe_open(shards[key], framework="pt") as handle:
        return handle.get_tensor(key)


def dequant_gptq(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor | None,
    bits: int = 4,
) -> torch.Tensor:
    """Return Linear weight [out, in] from GPTQ packed tensors."""
    wf = torch.arange(0, 32, bits, dtype=torch.int32)
    weight = torch.bitwise_right_shift(qweight.unsqueeze(1), wf.view(1, -1, 1))
    weight = torch.bitwise_and(weight, (1 << bits) - 1).reshape(-1, qweight.shape[1])
    zeros = torch.bitwise_right_shift(qzeros.unsqueeze(2), wf.view(1, 1, -1))
    zeros = torch.bitwise_and(zeros, (1 << bits) - 1).reshape(qzeros.shape[0], -1)
    if g_idx is None:
        group = weight.shape[0] // scales.shape[0]
        g_idx = torch.arange(weight.shape[0]) // group
    g_idx = g_idx.to(torch.long)
    # GPTQ stores zeros as value-1 for the common symmetric checkpoints.
    zeros = zeros + 1
    restored = scales.float()[g_idx] * (weight.float() - zeros.float()[g_idx])
    return restored.T.contiguous()


_AWQ_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def dequant_awq(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bits: int = 4,
) -> torch.Tensor:
    """Return Linear weight [out, in] from AWQ packed tensors."""
    shifts = torch.arange(0, 32, bits, dtype=torch.int32)
    weight = torch.bitwise_right_shift(qweight.unsqueeze(-1), shifts).reshape(qweight.shape[0], -1)
    weight = torch.bitwise_and(weight, (1 << bits) - 1)
    zeros = torch.bitwise_right_shift(qzeros.unsqueeze(-1), shifts).reshape(qzeros.shape[0], -1)
    zeros = torch.bitwise_and(zeros, (1 << bits) - 1)
    order = torch.tensor(_AWQ_ORDER, dtype=torch.long)
    weight = weight.view(weight.shape[0], -1, 8)[:, :, order].reshape(weight.shape[0], -1)
    zeros = zeros.view(zeros.shape[0], -1, 8)[:, :, order].reshape(zeros.shape[0], -1)
    group = weight.shape[0] // scales.shape[0]
    scales_f = scales.float().repeat_interleave(group, dim=0)
    zeros_f = zeros.float().repeat_interleave(group, dim=0)
    restored = (weight.float() - zeros_f) * scales_f
    return restored.T.contiguous()


def load_quantized(path: str, kind: str):
    root = Path(path)
    shards = _shard_map(root)
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    dtype = torch.bfloat16 if kind == "awq" else torch.float16
    model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    params = dict(model.named_parameters())
    for name, param in params.items():
        if name in shards:
            param.data.copy_(_read(shards, name).to(param.dtype))
    modules = dict(model.named_modules())
    qkeys = [k for k in shards if k.endswith(".qweight")]
    if not qkeys:
        raise RuntimeError(f"{path} has no qweight tensors")
    for qkey in qkeys:
        prefix = qkey[: -len(".qweight")]
        module = modules[prefix]
        qweight = _read(shards, qkey)
        qzeros = _read(shards, prefix + ".qzeros")
        scales = _read(shards, prefix + ".scales")
        if kind == "gptq":
            g_idx = _read(shards, prefix + ".g_idx") if prefix + ".g_idx" in shards else None
            weight = dequant_gptq(qweight, qzeros, scales, g_idx)
        elif kind == "awq":
            weight = dequant_awq(qweight, qzeros, scales)
        else:
            raise ValueError(kind)
        if tuple(weight.shape) != tuple(module.weight.shape):
            raise RuntimeError(
                f"{prefix} dequant shape {tuple(weight.shape)} != {tuple(module.weight.shape)}"
            )
        module.weight.data.copy_(weight.to(module.weight.dtype))
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return model, tok

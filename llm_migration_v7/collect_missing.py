"""Collect paper-sigma even4 features for roster models that have weights but no features.

Noise is drawn on CPU with the same generator as llm_migration_v4, then the
batch is moved to GPU for the forward. Existing feature files are not touched.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_migration_v4"))

from common import (  # noqa: E402
    N_LAYERS,
    N_MAX,
    PROMPTS,
    SEED_SETS,
    even_layers,
    load,
    perturb_batch,
)

OUT = REPO / "llm_migration_v7" / "results" / "heldout_standard" / "feats"
MODELS = [
    ("selfrag_llama2_7b", "/data/lushunxin_data/models/selfrag_llama2_7b"),
    ("llava_v1_5_7b", "/data/lushunxin_data/models/llava-v1.5-7b"),
    ("llama2_7b_32k", "/data/lushunxin_data/models/LLaMA-2-7B-32K"),
    ("llama2_7b_chat_gptq", "/data/lushunxin_data/models/Llama-2-7B-Chat-GPTQ"),
    ("evollm_jp_7b", "/data/luo_lixuan/llms/EvoLLM-JP-v1-7B"),
    ("fusellm_7b", "/data/luo_lixuan/llms/FuseLLM-7B"),
    ("fusechat_7b", "/data/luo_lixuan/llms/FuseChat-7B-v2.0"),
    ("mistral_7b_v0_1", "/data/lushunxin_data/models/Mistral-7B-v0.1"),
]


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


@torch.no_grad()
def pooled(model, embeds, layers) -> np.ndarray:
    mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
    out = model(
        inputs_embeds=embeds,
        attention_mask=mask,
        use_cache=False,
        output_hidden_states=True,
    )
    picked = torch.stack([out.hidden_states[i + 1] for i in layers], 0)
    return picked.mean(dim=2).to(torch.float32).cpu().numpy()


CHAT_DIR = Path("/data/luo_lixuan/llms/Llama-2-7b-chat-hf")
LLAMA_CFG = Path("/data/luo_lixuan/llms/Llama-2-7b-hf")


def _chat_qproj() -> torch.Tensor:
    from safetensors import safe_open

    index = json.loads((CHAT_DIR / "model.safetensors.index.json").read_text())
    key = "model.layers.0.self_attn.q_proj.weight"
    shard = CHAT_DIR / index["weight_map"][key]
    with safe_open(shard, framework="pt") as handle:
        return handle.get_tensor(key).float()


def _cosine(weight: torch.Tensor, ref: torch.Tensor) -> float:
    a = weight.detach().float().reshape(-1)
    b = ref.reshape(-1)
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def _empty_llama():
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(LLAMA_CFG)
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)


def _dequant_gptq(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """4-bit GPTQ, desc_act off, symmetric zeros stored as value-1."""
    bits = 4
    weight = torch.empty(qweight.shape[0] * 8, qweight.shape[1], dtype=torch.float32)
    zeros = torch.empty(qzeros.shape[0], qzeros.shape[1] * 8, dtype=torch.float32)
    for i in range(8):
        weight[i::8] = ((qweight >> (bits * i)) & 15).float()
        zeros[:, i::8] = ((qzeros >> (bits * i)) & 15).float() + 1
    groups = scales.shape[0]
    group = weight.shape[0] // groups
    restored = (weight.view(groups, group, -1) - zeros.unsqueeze(1)) * scales.float().unsqueeze(1)
    return restored.reshape(weight.shape[0], -1).T.contiguous()


def _load_llava_language(path: str):
    from transformers import AutoTokenizer

    model = _empty_llama()
    state = {}
    for shard in sorted(Path(path).glob("pytorch_model-*.bin")):
        state.update(torch.load(shard, map_location="cpu", weights_only=True))
    state = {
        k: v
        for k, v in state.items()
        if not k.endswith("rotary_emb.inv_freq") and "mm_projector" not in k
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"llava state dict missing={missing[:8]} unexpected={unexpected[:8]}"
        )
    cos = _cosine(model.model.layers[0].self_attn.q_proj.weight, _chat_qproj())
    print(f"llava q_proj cosine vs chat {cos:.4f}", flush=True)
    if cos < 0.5:
        raise RuntimeError(f"llava language weights do not match Llama-2, cosine {cos:.4f}")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return model, tok


def _load_gptq(path: str):
    from safetensors import safe_open
    from transformers import AutoTokenizer

    model = _empty_llama()
    with safe_open(path + "/model.safetensors", framework="pt") as handle:
        keys = set(handle.keys())
        for name, param in model.named_parameters():
            if name in keys:
                param.data.copy_(handle.get_tensor(name).to(param.dtype))
        for name, module in model.named_modules():
            qw = name + ".qweight"
            if qw not in keys:
                continue
            weight = _dequant_gptq(
                handle.get_tensor(qw),
                handle.get_tensor(name + ".qzeros"),
                handle.get_tensor(name + ".scales"),
            )
            module.weight.data.copy_(weight.to(module.weight.dtype))
    cos = _cosine(model.model.layers[0].self_attn.q_proj.weight, _chat_qproj())
    print(f"gptq q_proj cosine vs chat {cos:.4f}", flush=True)
    if cos < 0.8:
        raise RuntimeError(f"gptq dequant does not match Llama-2-Chat, cosine {cos:.4f}")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return model, tok


def load_runnable(path: str):
    name = Path(path).name
    if "GPTQ" in name or "gptq" in name:
        model, tok = _load_gptq(path)
        return model.cuda().eval(), tok
    if name.startswith("llava"):
        model, tok = _load_llava_language(path)
        return model.cuda().eval(), tok
    model, tok = load(path)
    return model.cuda().eval(), tok


def collect_one(key: str, path: str) -> None:
    dest = OUT / f"{key}.npz"
    if dest.exists():
        print(f"skip {key}", flush=True)
        return
    t0 = time.time()
    model, tok = load_runnable(path)
    total = n_decoder_layers(model)
    layers = even_layers(total, N_LAYERS)
    width = model.get_input_embeddings().weight.shape[1]
    feats = np.zeros((len(PROMPTS), len(SEED_SETS), len(layers), N_MAX, width), dtype=np.float32)
    embed = model.get_input_embeddings()
    for p, prompt in enumerate(PROMPTS):
        ids = tok(prompt, return_tensors="pt").input_ids.to(embed.weight.device)
        base = embed(ids).detach().cpu()
        for k, seed in enumerate(SEED_SETS):
            batch = perturb_batch(base, N_MAX, seed).cuda()
            feats[p, k] = pooled(model, batch, layers)
            if not np.isfinite(feats[p, k]).all():
                raise RuntimeError(f"{key} prompt {p} seed {k} non-finite")
        print(f"  {key} prompt {p + 1}/{len(PROMPTS)} ({time.time() - t0:.0f}s)", flush=True)
    tmp = dest.with_suffix(".writing.npz")
    np.savez(tmp, pert=feats, layers4=np.array(layers), total=np.int64(total))
    os.replace(tmp, dest)
    print(f"saved {dest} layers={layers} D={width} {time.time() - t0:.0f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    for key, path in MODELS:
        if only and key not in only:
            continue
        try:
            collect_one(key, path)
        except Exception as exc:
            print(f"FAIL {key}: {type(exc).__name__}: {exc}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

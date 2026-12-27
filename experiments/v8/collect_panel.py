"""Collect frozen-protocol features for the v8 published-model panel.

Writes only under /data/lushunxin_data/outputs/diffip/feats_v8_panel.
Existing v4/v5 feature files are not read or overwritten.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "experiments/v4"))
sys.path.insert(0, str(REPO / "experiments/v7"))

from common import (  # noqa: E402
    N_LAYERS,
    N_MAX,
    PROMPTS,
    SEED_SETS,
    even_layers,
    load,
    perturb_batch,
)
from collect_missing import _load_gptq, _load_llava_language, n_decoder_layers as _n_layers, pooled  # noqa: E402

ROSTER = Path(__file__).resolve().parent / "theft_roster.json"
OUT = Path("/data/lushunxin_data/outputs/diffip/feats_v8_panel")
STATUS = Path(__file__).resolve().parent / "results" / "collect_status.json"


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
        getattr(getattr(getattr(model, "gpt_neox", None), "layers", None), "__len__", None) and model.gpt_neox.layers,
        getattr(getattr(getattr(model, "model", None), "decoder", None), "layers", None),
        getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None),
    ]
    for stack in candidates:
        if stack is not None and not callable(stack):
            return len(stack)
    cfg = model.config
    for attr in ("num_hidden_layers", "n_layer", "n_layers", "num_layers"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    raise RuntimeError(f"no decoder stack on {type(model).__name__}")


def _shim_tied_keys(path: str) -> None:
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    auto_map = getattr(cfg, "auto_map", None) or {}
    target = auto_map.get("AutoModelForCausalLM") or auto_map.get("AutoModel")
    if not target:
        return
    cls = get_class_from_dynamic_module(target, path)
    if not hasattr(cls, "all_tied_weights_keys"):
        cls.all_tied_weights_keys = {}


def _patch_legacy_config() -> None:
    """Fill config fields that old remote checkpoints omit and transformers 5 no longer defaults."""
    import common

    if getattr(common.AutoConfig.from_pretrained, "_v8_patched", False):
        return
    orig = common.AutoConfig.from_pretrained

    def wrapped(*args, **kwargs):
        cfg = orig(*args, **kwargs)
        if not hasattr(cfg, "max_length") and hasattr(cfg, "seq_length"):
            cfg.max_length = cfg.seq_length
        if not hasattr(cfg, "tie_word_embeddings"):
            cfg.tie_word_embeddings = True
        return cfg

    wrapped._v8_patched = True
    common.AutoConfig.from_pretrained = wrapped


def load_mpt_gptq(path: str):
    """Dequantize the MPT GPTQ checkpoint into the checkpoint's own MPT class."""
    from quant_load import dequant_gptq
    from transformers import AutoConfig, AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    _shim_expand_mask()
    _patch_legacy_config()
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    if not hasattr(cfg, "tie_word_embeddings"):
        cfg.tie_word_embeddings = True
    cls = get_class_from_dynamic_module("modeling_mpt.MPTForCausalLM", path)
    if not hasattr(cls, "all_tied_weights_keys"):
        cls.all_tied_weights_keys = {}
    model = cls(cfg)
    model = model.half()
    state = torch.load(Path(path) / "gptq_model-4bit-128g.bin", map_location="cpu", weights_only=True)
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    for name, tensor in state.items():
        if name.endswith((".qweight", ".qzeros", ".scales", ".g_idx")):
            continue
        target = params.get(name, buffers.get(name))
        if target is None:
            continue
        target.data.copy_(tensor.to(dtype=target.dtype))
    modules = dict(model.named_modules())
    for name in [k for k in state if k.endswith(".qweight")]:
        prefix = name[: -len(".qweight")]
        module = modules[prefix]
        weight = dequant_gptq(
            state[name],
            state[prefix + ".qzeros"],
            state[prefix + ".scales"],
            state.get(prefix + ".g_idx"),
        )
        module.weight.data.copy_(weight.to(module.weight.dtype))
        del weight
    del state
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return model, tok


def load_model(path: str):
    name = Path(path).name
    if name == "Llama-2-7B-Chat-GPTQ":
        model, tok = _load_gptq(path)
        return model.cuda().eval(), tok
    if name == "Llama-3-8B-Instruct-GPTQ":
        from quant_load import load_quantized

        model, tok = load_quantized(path, "gptq")
        return model.cuda().eval(), tok
    if name == "Qwen3-8B-AWQ":
        from quant_load import load_quantized

        model, tok = load_quantized(path, "awq")
        return model.cuda().eval(), tok
    if name.startswith("llava"):
        model, tok = _load_llava_language(path)
        return model.cuda().eval(), tok
    if name == "mpt-7b-8k-chat-gptq":
        model, tok = load_mpt_gptq(path)
        return model.cuda().eval(), tok
    _shim_expand_mask()
    _patch_legacy_config()
    _shim_tied_keys(path)
    model, tok = load(path)
    if not hasattr(model, "all_tied_weights_keys"):
        model.all_tied_weights_keys = {}
    if name == "Baichuan-7B":
        _rebuild_baichuan_rotary(model)
    model = model.cuda().eval()
    if name.startswith("internlm2"):
        _rebuild_internlm_rope(model)
    return model, tok


def _rebuild_internlm_rope(model) -> None:
    """transformers 5 can leave InternLM2 non-persistent inv_freq uninitialized."""
    for layer in model.model.layers:
        rot = layer.attention.rotary_emb
        if torch.isfinite(rot.inv_freq).all():
            continue
        dim = int(rot.dim)
        base = float(rot.base)
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        rot.inv_freq = inv.to(device=rot.inv_freq.device, dtype=rot.inv_freq.dtype)


def _rebuild_baichuan_rotary(model) -> None:
    """transformers 5 leaves Baichuan's non-persistent cos/sin caches uninitialized."""
    for layer in model.model.layers:
        rot = layer.self_attn.rotary_emb
        seq = int(rot.max_seq_len_cached)
        t = torch.arange(seq, device=rot.inv_freq.device, dtype=rot.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, rot.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        rot.cos_cached = emb.cos()[None, None, :, :]
        rot.sin_cached = emb.sin()[None, None, :, :]


def encode_prompt(tok, prompt: str) -> torch.Tensor:
    try:
        return tok(prompt, return_tensors="pt").input_ids
    except TypeError:
        pieces = tok.convert_tokens_to_ids(tok.tokenize(prompt))
        if hasattr(tok, "build_inputs_with_special_tokens"):
            pieces = tok.build_inputs_with_special_tokens(pieces)
        return torch.tensor([pieces], dtype=torch.long)


@torch.no_grad()
def forward_pooled(model, ids, embeds, layers, n_samples: int) -> np.ndarray:
    """Pooled even-layer states. Falls back to an embedding hook if inputs_embeds is rejected."""
    try:
        return _pool_hidden(pooled_output(model, embeds), layers, n_samples)
    except (TypeError, AttributeError):
        pass
    ids_b = ids.expand(n_samples, -1).contiguous()
    mask = torch.ones(ids_b.shape, dtype=torch.long, device=ids_b.device)
    try:
        out = model(
            input_ids=ids_b,
            inputs_embeds=embeds,
            attention_mask=mask,
            use_cache=False,
            output_hidden_states=True,
        )
        return _pool_hidden(out, layers, n_samples)
    except (TypeError, AttributeError):
        pass
    holder = {}

    def hook(_module, _inp, out):
        holder["seen"] = True
        return embeds.to(device=out.device, dtype=out.dtype)

    handle = model.get_input_embeddings().register_forward_hook(hook)
    try:
        out = model(
            input_ids=ids_b,
            attention_mask=mask,
            use_cache=False,
            output_hidden_states=True,
        )
    finally:
        handle.remove()
    if not holder.get("seen"):
        raise RuntimeError("embedding hook did not run")
    return _pool_hidden(out, layers, n_samples)


def pooled_output(model, embeds):
    mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
    return model(
        inputs_embeds=embeds,
        attention_mask=mask,
        use_cache=False,
        output_hidden_states=True,
    )


def _pool_hidden(out, layers, n_samples: int) -> np.ndarray:
    hs = out.hidden_states
    if hs is None:
        raise RuntimeError("model returned no hidden_states")
    picked = []
    for i in layers:
        if i + 1 < len(hs):
            tensor = hs[i + 1]
        else:
            tensor = getattr(out, "last_hidden_state", None)
            if tensor is None:
                tensor = hs[-1]
        if tensor.ndim != 3:
            raise RuntimeError(f"unexpected hidden shape {tuple(tensor.shape)}")
        if tensor.shape[0] == n_samples:
            pooled = tensor.mean(dim=1)
        elif tensor.shape[1] == n_samples:
            pooled = tensor.mean(dim=0)
        else:
            raise RuntimeError(
                f"cannot find batch dim {n_samples} in hidden shape {tuple(tensor.shape)}"
            )
        picked.append(pooled)
    stacked = torch.stack(picked, 0)
    if stacked.shape[1] != n_samples:
        raise RuntimeError(f"pooled sample count {stacked.shape[1]} != {n_samples}")
    return stacked.to(torch.float32).cpu().numpy()


def collect_one(key: str, path: str) -> dict:
    dest = OUT / f"{key}.npz"
    if dest.exists():
        with np.load(dest) as data:
            shape = list(data["pert"].shape)
        return {"key": key, "status": "skip", "path": str(dest), "shape": shape}
    t0 = time.time()
    model, tok = load_model(path)
    total = n_decoder_layers(model)
    layers = even_layers(total, N_LAYERS)
    width = int(model.get_input_embeddings().weight.shape[1])
    feats = np.zeros(
        (len(PROMPTS), len(SEED_SETS), len(layers), N_MAX, width), dtype=np.float32
    )
    embed = model.get_input_embeddings()
    for p, prompt in enumerate(PROMPTS):
        ids = encode_prompt(tok, prompt).to(embed.weight.device)
        if ids.numel() == 0:
            raise RuntimeError(f"{key} prompt {p} tokenized to empty ids")
        base = embed(ids).detach().cpu()
        for k, seed in enumerate(SEED_SETS):
            batch = perturb_batch(base, N_MAX, seed).cuda()
            if type(model).__name__.startswith("ChatGLM"):
                # ChatGLM attention expects [seq, batch, hidden].
                batch = batch.transpose(0, 1).contiguous()
            feats[p, k] = forward_pooled(model, ids, batch, layers, N_MAX)
            if not np.isfinite(feats[p, k]).all():
                raise RuntimeError(f"{key} prompt {p} seed {k} non-finite")
        print(f"  {key} prompt {p + 1}/{len(PROMPTS)} ({time.time() - t0:.0f}s)", flush=True)
    tmp = dest.with_suffix(".writing.npz")
    np.savez(tmp, pert=feats, layers4=np.array(layers), total=np.int64(total))
    os.replace(tmp, dest)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "key": key,
        "status": "ok",
        "path": str(dest),
        "shape": list(feats.shape),
        "layers": layers,
        "seconds": round(time.time() - t0, 1),
    }


def status_path(shard: int, shards: int) -> Path:
    if shards == 1:
        return STATUS
    return STATUS.with_name(f"collect_status_shard{shard}.json")


def write_status(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", nargs="*", default=None)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    roster = json.loads(ROSTER.read_text())
    models = roster["collect"]
    if args.keys:
        wanted = set(args.keys)
        models = [m for m in models if m["key"] in wanted]
    models = [m for i, m in enumerate(models) if i % args.shards == args.shard]
    OUT.mkdir(parents=True, exist_ok=True)
    sp = status_path(args.shard, args.shards)
    rows = []
    if sp.exists():
        rows = json.loads(sp.read_text())
    done = {r["key"]: r for r in rows}
    for spec in models:
        key, path = spec["key"], spec["path"]
        print(f"COLLECT {key} {path}", flush=True)
        try:
            row = collect_one(key, path)
        except Exception as exc:
            row = {
                "key": key,
                "status": "fail",
                "path": path,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(limit=4),
            }
            print(f"FAIL {key}: {row['error']}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        done[key] = row
        write_status(sorted(done.values(), key=lambda r: r["key"]), sp)
        print(json.dumps({k: row[k] for k in row if k != "trace"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

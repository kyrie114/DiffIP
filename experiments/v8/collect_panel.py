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
from collect_missing import _load_gptq, n_decoder_layers, pooled  # noqa: E402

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
    _shim_expand_mask()
    model, tok = load(path)
    if Path(path).name == "Baichuan-7B":
        _rebuild_baichuan_rotary(model)
    return model.cuda().eval(), tok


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
        ids = tok(prompt, return_tensors="pt").input_ids.to(embed.weight.device)
        if ids.numel() == 0:
            raise RuntimeError(f"{key} prompt {p} tokenized to empty ids")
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

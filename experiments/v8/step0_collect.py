"""Collect Step 0 features that the frozen caches do not contain.

Writes only under /data/lushunxin_data/outputs/diffip/feats_v8_deepjudge/.
Does not touch feats_v4 / feats_v5.

  python experiments/v8/step0_collect.py feats Abel-7B-002 FuseLLM-7B
  python experiments/v8/step0_collect.py logits
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
V4 = ROOT / "experiments" / "v4"
sys.path[:0] = [str(V4), str(ROOT / "tools"), str(ROOT / "src")]

from common import N_MAX, PROMPTS, SEED_SETS, even_layers, load, perturb_batch  # noqa: E402

OUT = Path("/data/lushunxin_data/outputs/diffip/feats_v8_deepjudge")
MODELS = Path("/data/luo_lixuan/llms")

LOGIT_MODELS = [
    "Llama-2-7b-hf",
    "Llama-2-7b-chat-hf",
    "CodeLlama-7b-hf",
    "llemma_7b",
    "FuseLLM-7B",
    "Abel-7B-002",
    "Meta-Llama-3-8B",
    "llama-7b-hf",
    "mpt-7b",
    "Qwen2.5-7B",
]


def pool_even4(model, embeds, layers) -> np.ndarray:
    """[n, T, D] -> [4, n, D], mean over tokens. Stays off common.pooled_layers,
    which calls numpy() on a CUDA tensor under this torch build."""
    mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
    with torch.no_grad():
        out = model(inputs_embeds=embeds, attention_mask=mask,
                    use_cache=False, output_hidden_states=True)
    picked = torch.stack([out.hidden_states[i + 1] for i in layers], 0)
    return picked.mean(dim=2).to(torch.float32).cpu().numpy()


def collect_feats(name: str) -> None:
    out = OUT / f"feats_{name}.npz"
    if out.exists():
        print(f"skip feats {name}", flush=True)
        return
    mid = str(MODELS / name)
    t0 = time.time()
    model, tok = load(mid)
    model = model.cuda()
    total = int(model.config.num_hidden_layers)
    layers = even_layers(total, 4)
    embed = model.get_input_embeddings()
    dim = int(embed.weight.shape[1])
    feats = np.zeros((len(PROMPTS), len(SEED_SETS), 4, N_MAX, dim), dtype=np.float32)
    for p, prompt in enumerate(PROMPTS):
        ids = tok(prompt, return_tensors="pt").input_ids
        if ids.shape[1] == 0:
            raise RuntimeError(f"{name} prompt {p} encoded to 0 tokens")
        base = embed(ids.to(embed.weight.device)).detach()
        for k, seed in enumerate(SEED_SETS):
            batch = perturb_batch(base.detach().cpu(), N_MAX, seed).to(base.device)
            feats[p, k] = pool_even4(model, batch, layers)
            if not np.isfinite(feats[p, k]).all():
                raise RuntimeError(f"{name} prompt {p} seed {k} non-finite")
        print(f"  {name} prompt {p+1}/{len(PROMPTS)} ({time.time()-t0:.0f}s)", flush=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, pert=feats, layers4=np.asarray(layers), total=np.int64(total))
    os.replace(tmp, out)
    print(f"saved {out} in {time.time()-t0:.0f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def collect_logits(name: str) -> None:
    out = OUT / f"logits_{name}.npz"
    if out.exists():
        print(f"skip logits {name}", flush=True)
        return
    mid = str(MODELS / name)
    model, tok = load(mid)
    model = model.cuda()
    # Last-token log-probs, stored dense. Vocab differs across this panel, so
    # the scorer aligns distributions by token string rather than by id.
    rows = []
    token_strs = None
    for p, prompt in enumerate(PROMPTS):
        ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
        if ids.shape[1] == 0:
            raise RuntimeError(f"{name} prompt {p} encoded to 0 tokens")
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        logp = torch.log_softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
        rows.append(logp)
        if token_strs is None:
            vocab = tok.get_vocab()
            inv = [""] * (max(vocab.values()) + 1)
            for s, i in vocab.items():
                if i < len(inv):
                    inv[i] = s
            # log-prob length can exceed tokenizer vocab (lm head padding).
            if len(inv) < logp.shape[0]:
                inv.extend([f"<extra_{i}>" for i in range(len(inv), logp.shape[0])])
            token_strs = np.asarray(inv[: logp.shape[0]])
        print(f"  logits {name} prompt {p+1}/{len(PROMPTS)}", flush=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, logp=np.stack(rows, 0), tokens=token_strs)
    os.replace(tmp, out)
    print(f"saved {out}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("feats", "logits"))
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    if args.cmd == "feats":
        names = args.names or ["Abel-7B-002", "FuseLLM-7B"]
        for name in names:
            collect_feats(name)
    else:
        names = args.names or LOGIT_MODELS
        for name in names:
            collect_logits(name)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Collect 0.5B victim, vocab_ext, and unrelated-negative perturbation features.

Uses the paper CRN protocol: seed sets [123, 1123, 2123], N=128, sigma=2e-3,
even4 layers, attention-mask mean pooling.
"""
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "experiments" / "v4"), str(ROOT / "tools")]
from common import PROMPTS, SEED_SETS, N_MAX, SCALE  # noqa: E402

FEATS = ROOT / "experiments" / "v4" / "feats_small"
QWEN = Path(
    "/data/lushunxin_data/hf_cache/hub/models--Qwen--Qwen2-0.5B/"
    "snapshots/91d2aff3f957f99e4c74c962f2f408dcc88a18d8"
)
SMOL135 = Path(
    "/data/lushunxin_data/hf_cache/hub/models--HuggingFaceTB--SmolLM2-135M/"
    "snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
)
MODELS = {
    "victim": QWEN,
    "vocab_ext": QWEN,
    "neg_qwen25_0.5b": Path(
        "/data/lushunxin_data/hf_cache/hub/models--Qwen--Qwen2.5-0.5B/"
        "snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987"
    ),
    "neg_smollm2_135m": SMOL135,
    "neg_smollm2_360m": Path("/data/lushunxin_data/models/SmolLM2-360M"),
    "neg_gpt2": Path("/data/lushunxin_data/models/gpt2"),
    "neg_pythia_160m": Path("/data/lushunxin_data/models/pythia-160m"),
}
N_EXTRA = 2000


def even_layers(total: int, k: int = 4) -> list[int]:
    return [round(i * (total - 1) / (k - 1)) for i in range(k)]


def model_layers(model) -> int:
    cfg = model.config
    return int(getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer"))


@torch.no_grad()
def pooled_layers(model, embeds, layers):
    am = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
    out = model(inputs_embeds=embeds, attention_mask=am, use_cache=False, output_hidden_states=True)
    hs = out.hidden_states
    picked = torch.stack([hs[i + 1] for i in layers], 0)
    return picked.mean(dim=2).to(torch.float32).cpu().numpy()


def collect_one(name: str, model, tok, device: str) -> None:
    FEATS.mkdir(parents=True, exist_ok=True)
    fpath = FEATS / f"{name}.npz"
    if fpath.exists():
        print(f"skip {name}", flush=True)
        return
    model = model.to(device).eval()
    emb = model.get_input_embeddings()
    layers = even_layers(model_layers(model), 4)
    hidden = int(emb.weight.shape[1])
    pert = np.zeros((len(PROMPTS), len(SEED_SETS), 4, N_MAX, hidden), dtype=np.float32)
    for pi, prompt in enumerate(PROMPTS):
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        base = emb(ids).detach()
        for ki, seed in enumerate(SEED_SETS):
            g = torch.Generator(device=device).manual_seed(int(seed) + pi)
            noise = torch.randn((N_MAX - 1,) + tuple(base.shape[1:]), generator=g,
                                device=device, dtype=base.dtype)
            embeds = torch.cat([base, base + SCALE * noise], dim=0)
            pooled = pooled_layers(model, embeds, layers)
            pert[pi, ki] = pooled
        print(f"{name} prompt {pi+1}/{len(PROMPTS)} T={ids.shape[1]}", flush=True)
    np.savez_compressed(fpath, pert=pert, layers=np.array(layers), elapsed=0)
    print(f"saved {fpath}", flush=True)
    model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(path: Path):
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(path), torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    return model, tok


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = sys.argv[1:] or list(MODELS)
    for name in names:
        path = MODELS[name]
        if not path.exists():
            print(f"missing model dir for {name}: {path}", flush=True)
            continue
        print(f"=== {name} from {path} ===", flush=True)
        model, tok = load_model(path)
        if name == "vocab_ext":
            extra = [f"<llmip_extra_{i}>" for i in range(N_EXTRA)]
            n_added = tok.add_tokens(extra)
            model.resize_token_embeddings(len(tok))
            tok_dir = FEATS / "vocab_ext_tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)
            tok.save_pretrained(tok_dir)
            print(f"added {n_added} tokens; len={len(tok)}", flush=True)
        collect_one(name, model, tok, device)
        del model
        gc.collect()


if __name__ == "__main__":
    os.environ.setdefault("HF_HOME", "/data/lushunxin_data/hf_cache")
    main()

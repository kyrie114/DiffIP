"""Tiny corner-probe experiment.

Question
--------
If we push one neuron past a threshold by moving the seed embedding along
that neuron's activation gradient, does the resulting corner pattern separate
Llama-2 derivatives from unrelated models better than the clean seed?

Protocol (kept deliberately small)
----------------------------------
- One mid layer (16), mean-pooled over tokens.
- Two seed prompts, 8 neurons, at most 12 ascent steps.
- Threshold k_j = clean activation_j + one clean-layer std.
- Each model builds its own corner from its own tokenizer, so Llama-1 and
  Chinese-LLaMA are not forced into the Llama-2 embedding table.
- Neuron indices are chosen on the victim and reused by every model, so the
  comparison is the same neuron on both sides.
- Compare models neuron by neuron: Jaccard overlap of the crossed set, plus
  Pearson correlation of the pooled corner activations. Raw bit agreement is
  not used: almost every neuron stays below k, so two unrelated masks still
  agree on nearly every bit.
- Controls: clean pooled activations, and a random embedding step of the
  same RMS as the successful corner step.

This does not replace the LLMIP score. It only asks whether corner probing
widens the positive/negative gap on this panel.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

SCRIPTS = Path(__file__).resolve().parent
H = SCRIPTS.parent
REPO = H.parent.parent
for _p in (str(SCRIPTS), str(H), str(REPO / "src"), str(REPO / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import PROMPTS, load  # noqa: E402
from paths import find_model  # noqa: E402

LAYER = 16
N_NEURONS = 8
N_STEPS = 12
STEP_FRAC = 1.00          # step RMS / clean embedding RMS; 0.35 never crossed k
DISP_CAP_FRAC = 6.00      # stop if displacement RMS exceeds this * embed RMS
SEED = 0
PROMPTS_USED = [PROMPTS[0], PROMPTS[7]]  # one English, one Chinese
RESULT = H / "results" / "exp_corner_neuron_result.json"

PANEL = [
    ("victim", "Llama-2-7b-hf", "anchor"),
    ("fine_tune", "Llama-2-7b-chat-hf", "positive"),
    ("derivative_cn", "Chinese-llama-2-7b", "positive"),
    ("neg_llama1_7b", "llama-7b-hf", "negative"),
    ("neg_random", None, "negative"),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def pooled_layer(model, embeds, layer: int) -> torch.Tensor:
    out = model(inputs_embeds=embeds, use_cache=False, output_hidden_states=True)
    return out.hidden_states[layer + 1].float().mean(dim=1)[0]


def embed_prompt(model, tok, text: str) -> torch.Tensor:
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    return model.get_input_embeddings()(ids).detach()


def pick_neurons(clean: torch.Tensor, n: int, seed: int) -> list[int]:
    """Neurons near the median absolute activation, so they start off the corner."""
    order = torch.argsort(clean.abs())
    mid = order[len(order) // 4: 3 * len(order) // 4]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(mid), generator=g)[:n]
    return [int(mid[i]) for i in idx]


def ascend(model, base: torch.Tensor, layer: int, neuron: int, threshold: float,
           step_rms: float, cap_rms: float) -> dict:
    embeds = base.clone()
    crossed = False
    act = None
    steps_used = 0
    for step in range(N_STEPS):
        x = embeds.detach().clone().requires_grad_(True)
        pooled = pooled_layer(model, x, layer)
        act = float(pooled[neuron].detach())
        if act >= threshold:
            crossed = True
            break
        pooled[neuron].backward()
        grad = x.grad.detach().float()
        g_rms = grad.pow(2).mean().sqrt().clamp_min(1e-12)
        embeds = (embeds.float() + step_rms * grad / g_rms).to(dtype=base.dtype)
        steps_used = step + 1
        disp = (embeds.float() - base.float()).pow(2).mean().sqrt()
        if float(disp) > cap_rms:
            break
    with torch.no_grad():
        pooled = pooled_layer(model, embeds, layer)
    act = float(pooled[neuron])
    crossed = crossed or act >= threshold
    disp = float((embeds.float() - base.float()).pow(2).mean().sqrt())
    return {
        "crossed": bool(crossed),
        "act": act,
        "steps": steps_used,
        "disp_rms": disp,
        "pooled": pooled.detach().cpu(),
        "embeds": embeds.detach().cpu(),
    }


def random_move(model, base: torch.Tensor, layer: int, disp_rms: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(base.shape, generator=g, dtype=torch.float32)
    noise = noise / noise.pow(2).mean().sqrt().clamp_min(1e-12) * disp_rms
    moved = (base.float().cpu() + noise).to(device=base.device, dtype=base.dtype)
    with torch.no_grad():
        return pooled_layer(model, moved, layer).detach().cpu()


def load_random_llama2():
    cfg = AutoConfig.from_pretrained(str(find_model("Llama-2-7b-hf")))
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).eval().cuda()
    _, tok = load(str(find_model("Llama-2-7b-hf")))
    # Tokenizer only; the pretrained weights are discarded by the caller
    # before this function returns. Loading them just to get the tokenizer
    # would double peak memory, so the tokenizer is loaded separately below.
    del _
    return model, tok


def run_model(name: str, model, tok, neurons_per_prompt: list[list[int]] | None = None) -> dict:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    rows = []
    for pi, text in enumerate(PROMPTS_USED):
        base = embed_prompt(model, tok, text)
        embed_rms = float(base.float().pow(2).mean().sqrt())
        with torch.no_grad():
            clean = pooled_layer(model, base, LAYER).detach().cpu()
        margin = float(clean.std())
        neurons = (neurons_per_prompt[pi] if neurons_per_prompt is not None
                   else pick_neurons(clean, N_NEURONS, SEED + pi))
        probes = []
        for ni, neuron in enumerate(neurons):
            threshold = float(clean[neuron]) + margin
            corner = ascend(
                model, base, LAYER, neuron, threshold,
                step_rms=STEP_FRAC * embed_rms,
                cap_rms=DISP_CAP_FRAC * embed_rms,
            )
            rand_pooled = random_move(
                model, base, LAYER, corner["disp_rms"], SEED + 1000 * pi + ni,
            )
            k = clean + margin
            probes.append({
                "neuron": neuron,
                "threshold": threshold,
                "crossed": corner["crossed"],
                "act": corner["act"],
                "steps": corner["steps"],
                "disp_rms": corner["disp_rms"],
                "corner_mask": (corner["pooled"] >= k).numpy().astype(np.uint8),
                "random_mask": (rand_pooled >= k).numpy().astype(np.uint8),
                "corner_act": corner["pooled"].numpy().astype(np.float32),
                "random_act": rand_pooled.numpy().astype(np.float32),
                "corner_embeds": corner.get("embeds"),
            })
            log(
                f"  {name} p{pi} n{neuron} crossed={corner['crossed']} "
                f"act={corner['act']:.3f} k={threshold:.3f} "
                f"steps={corner['steps']} disp={corner['disp_rms']:.4f}"
            )
        rows.append({
            "prompt": text,
            "embed_rms": embed_rms,
            "margin": margin,
            "clean": clean.numpy().astype(np.float32),
            "probes": probes,
        })
    return {"name": name, "rows": rows}


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den < 1e-12:
        return 0.0
    return float(np.dot(a, b) / den)


def compare(victim: dict, other: dict) -> dict:
    clean_corr = []
    corner_jaccard, corner_corr = [], []
    random_jaccard, random_corr = [], []
    cross_v, cross_o = [], []
    crossed_v, crossed_o = [], []
    for rv, ro in zip(victim["rows"], other["rows"]):
        clean_corr.append(pearson(rv["clean"], ro["clean"]))
        for pv, po in zip(rv["probes"], ro["probes"]):
            if pv["neuron"] != po["neuron"]:
                raise RuntimeError("neuron index mismatch; comparison is not neuron-wise")
            corner_jaccard.append(jaccard(pv["corner_mask"], po["corner_mask"]))
            corner_corr.append(pearson(pv["corner_act"], po["corner_act"]))
            random_jaccard.append(jaccard(pv["random_mask"], po["random_mask"]))
            random_corr.append(pearson(pv["random_act"], po["random_act"]))
            cross_v.append(float(pv["crossed"]))
            cross_o.append(float(po["crossed"]))
            crossed_v.append(float(pv["corner_mask"].sum()))
            crossed_o.append(float(po["corner_mask"].sum()))
    def mean(xs):
        return float(np.mean(xs))
    return {
        "clean_corr": mean(clean_corr),
        "corner_jaccard": mean(corner_jaccard),
        "corner_corr": mean(corner_corr),
        "random_jaccard": mean(random_jaccard),
        "random_corr": mean(random_corr),
        "victim_cross_rate": mean(cross_v),
        "other_cross_rate": mean(cross_o),
        "victim_crossed_neurons": mean(crossed_v),
        "other_crossed_neurons": mean(crossed_o),
    }


def transfer_score(model, victim: dict, other_clean_rows: list) -> dict:
    """Feed the victim's corner embeddings to another model and compare neurons.

    Only meaningful when the other model can consume the victim embedding
    vectors: same width, and for this check the Llama-2 table itself.
    Thresholds stay on the receiving model: k_j = its own clean_j + its std.
    """
    hits, jacs, corrs, n_cross = [], [], [], []
    for rv, clean in zip(victim["rows"], other_clean_rows):
        k = clean + float(np.std(clean))
        for pv in rv["probes"]:
            embeds = pv["corner_embeds"].to(device=model.device, dtype=torch.bfloat16)
            with torch.no_grad():
                pooled = pooled_layer(model, embeds, LAYER).detach().cpu().numpy()
            mask = (pooled >= k).astype(np.uint8)
            hits.append(float(mask[pv["neuron"]] == 1))
            jacs.append(jaccard(pv["corner_mask"], mask))
            corrs.append(pearson(pv["corner_act"], pooled))
            n_cross.append(float(mask.sum()))
    return {
        "transfer_target_hit": float(np.mean(hits)),
        "transfer_jaccard": float(np.mean(jacs)),
        "transfer_corr": float(np.mean(corrs)),
        "transfer_crossed_neurons": float(np.mean(n_cross)),
    }


def summarize(scores: dict) -> dict:
    pos = [scores[n] for n, _, role in PANEL if role == "positive"]
    neg = [scores[n] for n, _, role in PANEL if role == "negative"]
    out = {}
    for key in ("clean_corr", "corner_jaccard", "corner_corr",
                "random_jaccard", "random_corr"):
        gap = min(s[key] for s in pos) - max(s[key] for s in neg)
        out[key] = {
            "min_positive": min(s[key] for s in pos),
            "max_negative": max(s[key] for s in neg),
            "gap": gap,
        }
    return out


def main() -> None:
    torch.cuda.set_device(0)
    t0 = time.time()
    collected = {}
    victim_tok = None
    transfer = {}
    for name, ckpt, _role in PANEL:
        log(f"=== load {name} ===")
        if name == "neg_random":
            cfg = AutoConfig.from_pretrained(str(find_model("Llama-2-7b-hf")))
            torch.manual_seed(SEED)
            model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).eval().cuda()
            tok = victim_tok
        else:
            model, tok = load(str(find_model(ckpt)))
            model = model.cuda()
            if name == "victim":
                victim_tok = tok
        fixed = None
        if name != "victim":
            fixed = [[p["neuron"] for p in row["probes"]] for row in collected["victim"]["rows"]]
        collected[name] = run_model(name, model, tok, fixed)
        if name in ("fine_tune", "neg_random"):
            clean_rows = [row["clean"] for row in collected[name]["rows"]]
            transfer[name] = transfer_score(model, collected["victim"], clean_rows)
            log(f"transfer {name}: {json.dumps(transfer[name], ensure_ascii=False)}")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    scores = {}
    for name, _ckpt, role in PANEL:
        if role == "anchor":
            continue
        scores[name] = compare(collected["victim"], collected[name])
        log(f"score {name}: {json.dumps(scores[name], ensure_ascii=False)}")

    summary = summarize(scores)
    payload = {
        "layer": LAYER,
        "n_neurons": N_NEURONS,
        "n_steps": N_STEPS,
        "step_frac": STEP_FRAC,
        "disp_cap_frac": DISP_CAP_FRAC,
        "prompts": PROMPTS_USED,
        "panel": [{"name": n, "ckpt": c, "role": r} for n, c, r in PANEL],
        "scores": scores,
        "transfer": transfer,
        "summary": summary,
        "seconds": time.time() - t0,
        "note": (
            "Neuron indices are chosen on the victim and reused. corner_jaccard "
            "is the overlap of neurons that crossed k after that shared index was "
            "pushed. gap = min(positive) - max(negative). A larger gap than "
            "clean_corr means corner probing separated this panel better."
        ),
    }
    # Masks and activations are large; keep only scalar probe logs in the JSON.
    slim = {}
    for name, blob in collected.items():
        slim[name] = []
        for row in blob["rows"]:
            slim[name].append({
                "prompt": row["prompt"],
                "embed_rms": row["embed_rms"],
                "margin": row["margin"],
                "probes": [
                    {k: p[k] for k in ("neuron", "threshold", "crossed", "act", "steps", "disp_rms")}
                    for p in row["probes"]
                ],
            })
    payload["probes"] = slim
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    log(f"wrote {RESULT}")
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

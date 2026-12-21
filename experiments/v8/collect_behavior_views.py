"""Collect the two behavioural verdict views: output JSD and flip consistency.

These are the J and F votes in docs/判决方案_阈值投票.md. They are NOT in the
frozen v5 score files and must be recomputed from model forwards, which needs
torch + the checkpoints under ``DIFFIP_MODELS_DIR``. This script is written to
run on the GPU host; see ``experiments/v8/README_behavior_views.md``.

Both views are deterministic given a seed, both stay on logits (no sampling),
and both are distances in [0, 1] so they drop straight into
``llmip.stats.decision.decide``.

  J  jsd            Jensen-Shannon divergence between victim and suspect
                    last-token softmax distributions, averaged over prompts.
  F  flip_distance  1 - co-flip rate: among perturbations that flip the
                    victim's argmax, how often the suspect flips too, minus
                    the same rate on perturbations that do not flip the
                    victim (chance correction).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_SEED = 123
DEFAULT_SIGMA = 2.0e-3
DEFAULT_N_PERTURB = 32


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--victim", required=True, help="victim model name or path")
    p.add_argument("--suspect", required=True, help="suspect model name or path")
    p.add_argument("--prompts", required=True,
                   help="text file, one prompt per line (the D_beh corpus)")
    p.add_argument("--out", required=True, help="output JSON path")
    p.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    p.add_argument("--n-perturb", type=int, default=DEFAULT_N_PERTURB,
                   help="number of paired perturbation draws (excl. clean)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--device", default="cuda" if _has_cuda() else "cpu")
    p.add_argument("--dtype", default="float32",
                   choices=("float32", "float16", "bfloat16"))
    return p.parse_args()


def _has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def load_model(name: str, device: str, dtype: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch_dtype, low_cpu_mem_usage=True
    ).to(device).eval()
    return model, tokenizer


def read_prompts(path: str) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def last_token_logsoftmax(model, tokenizer, prompt: str, device: str):
    """Return log-probabilities over the vocab at the final position."""
    import torch

    encoded = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**encoded).logits
    return torch.log_softmax(logits[0, -1, :], dim=-1)


def jsd_from_logprobs(p_log, q_log) -> float:
    """Jensen-Shannon divergence between two log-probability vectors."""
    import torch

    p = p_log.exp()
    q = q_log.exp()
    m = 0.5 * (p + q)
    kl_pm = float(torch.sum(p * (p_log - torch.log(m))))
    kl_qm = float(torch.sum(q * (q_log - torch.log(m))))
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def argmax_from_logprobs(p_log) -> int:
    return int(p_log.argmax().item())


def flip_consistency(
    victim_clean: int,
    suspect_clean: int,
    victim_flips: list[bool],
    suspect_flips: list[bool],
) -> float:
    """Chance-corrected co-flip rate, returned as a distance in [0, 1]."""
    if not victim_flips:
        return 1.0
    v = np.asarray(victim_flips, dtype=bool)
    s = np.asarray(suspect_flips, dtype=bool)
    if v.any():
        co = float(s[v].mean())
    else:
        co = 0.0
    if (~v).any():
        chance = float(s[~v].mean())
    else:
        chance = 0.0
    agreement = co - chance
    # agreement in [-1, 1]; map so that 1.0 is perfect agreement -> distance 0
    return float(min(1.0, max(0.0, 1.0 - 0.5 * (agreement + 1.0))))


def main() -> int:
    args = parse_args()
    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    prompts = read_prompts(args.prompts)
    if not prompts:
        raise SystemExit("prompt file is empty")

    print(f"loading victim  {args.victim} on {args.device}/{args.dtype}")
    victim, tok_v = load_model(args.victim, args.device, args.dtype)
    print(f"loading suspect {args.suspect}")
    suspect, tok_s = load_model(args.suspect, args.device, args.dtype)

    if tok_v.get_vocab() != tok_s.get_vocab():
        raise SystemExit(
            "victim and suspect tokenizers differ; JSD and flip views need a "
            "shared vocabulary (or a text-level fallback, which this script "
            "does not implement)"
        )

    jsd_values: list[float] = []
    v_flip: list[bool] = []
    s_flip: list[bool] = []

    for index, prompt in enumerate(prompts):
        v_log = last_token_logsoftmax(victim, tok_v, prompt, args.device)
        s_log = last_token_logsoftmax(suspect, tok_s, prompt, args.device)
        jsd_values.append(jsd_from_logprobs(v_log, s_log))

        v_clean = argmax_from_logprobs(v_log)
        s_clean = argmax_from_logprobs(s_log)

        hidden = victim.get_input_embeddings()(
            tok_v(prompt, return_tensors="pt").to(args.device)["input_ids"]
        )
        generator = torch.Generator(device="cpu").manual_seed(
            args.seed * 100003 + index
        )
        for _ in range(args.n_perturb):
            noise = torch.randn(hidden.shape, generator=generator).to(
                args.device, hidden.dtype
            )
            perturbed = hidden + args.sigma * noise
            with torch.no_grad():
                v_out = victim(inputs_embeds=perturbed).logits
                s_out = suspect(inputs_embeds=perturbed).logits
            v_flip.append(int(v_out[0, -1].argmax()) != v_clean)
            s_flip.append(int(s_out[0, -1].argmax()) != s_clean)

        if (index + 1) % 50 == 0:
            print(f"  {index + 1}/{len(prompts)} prompts")

    jsd = float(np.mean(jsd_values))
    flip = flip_consistency(0, 0, v_flip, s_flip)

    payload = dict(
        victim=args.victim,
        suspect=args.suspect,
        seed=args.seed,
        sigma=args.sigma,
        n_prompts=len(prompts),
        n_perturb=args.n_perturb,
        metrics=dict(
            jsd=jsd,
            jsd_per_prompt=jsd_values,
            flip_distance=flip,
            flip_base_rate=float(np.mean(v_flip)) if v_flip else 0.0,
            suspect_flip_rate=float(np.mean(s_flip)) if s_flip else 0.0,
        ),
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"jsd = {jsd:.4f}   flip_distance = {flip:.4f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Collect REEF clean last-token activations for the v8 published-model panel."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
sys.path.insert(0, str(H.parents[1] / "experiments/v4"))
sys.path.insert(0, str(H.parents[1] / "tools"))

from collect_panel import encode_prompt, load_model, n_decoder_layers  # noqa: E402
from common import PROMPTS  # noqa: E402

ROSTER = H / "theft_roster.json"
OUT = Path("/data/lushunxin_data/outputs/diffip/acts_v8_reef")
STATUS = H / "results" / "reef_collect_status.json"


@torch.no_grad()
def collect_one(key: str, path: str) -> dict:
    dest = OUT / f"{key}.npz"
    if dest.exists():
        with np.load(dest) as data:
            shape = list(data["last"].shape)
        return {"key": key, "status": "skip", "shape": shape}
    t0 = time.time()
    model, tok = load_model(path)
    total = n_decoder_layers(model)
    width = int(model.get_input_embeddings().weight.shape[1])
    last = np.zeros((len(PROMPTS), total, width), dtype=np.float32)
    embed = model.get_input_embeddings()
    for p, prompt in enumerate(PROMPTS):
        ids = encode_prompt(tok, prompt).to(embed.weight.device)
        if ids.numel() == 0:
            raise RuntimeError(f"{key} prompt {p} empty")
        hidden = embed(ids)
        mask = torch.ones(ids.shape, dtype=torch.long, device=ids.device)
        try:
            out = model(
                inputs_embeds=hidden,
                attention_mask=mask,
                use_cache=False,
                output_hidden_states=True,
            )
        except (TypeError, AttributeError):
            out = model(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                output_hidden_states=True,
            )
        states = out.hidden_states
        if states is None:
            raise RuntimeError(f"{key} returned no hidden_states")
        for i in range(total):
            tensor = states[i + 1] if i + 1 < len(states) else states[-1]
            if tensor.shape[0] == ids.shape[1] and tensor.shape[1] == ids.shape[0]:
                vec = tensor[-1, 0]
            else:
                vec = tensor[0, -1]
            last[p, i] = vec.float().cpu().numpy()
        if not np.isfinite(last[p]).all():
            raise RuntimeError(f"{key} prompt {p} non-finite")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(dest, last=last, total=np.int64(total))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "key": key,
        "status": "ok",
        "shape": list(last.shape),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", nargs="*", default=None)
    args = parser.parse_args()
    roster = json.loads(ROSTER.read_text())
    models = roster["collect"]
    if args.keys:
        wanted = set(args.keys)
        models = [m for m in models if m["key"] in wanted]
    rows = json.loads(STATUS.read_text()) if STATUS.exists() else []
    done = {r["key"]: r for r in rows}
    for spec in models:
        key = spec["key"]
        if not (Path("/data/lushunxin_data/outputs/diffip/feats_v8_panel") / f"{key}.npz").exists():
            done[key] = {"key": key, "status": "fail", "error": "v8 feature collection failed; skip REEF"}
            continue
        print(f"REEF {key}", flush=True)
        try:
            row = collect_one(key, spec["path"])
        except Exception as exc:
            row = {"key": key, "status": "fail", "error": f"{type(exc).__name__}: {exc}"}
            print(f"FAIL {key}: {row['error']}", flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        done[key] = row
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        STATUS.write_text(json.dumps(sorted(done.values(), key=lambda r: r["key"]), ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

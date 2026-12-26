"""Score REEF, HuRef, and AWM on the v8 published-model theft roster.

Roster: experiments/v8/theft_roster.json
Reuses published-method implementations already in this repo:
  REEF  TruthfulQA-200 last-token activations + layer-18 linear CKA
        (experiments/v4/scripts/collect_reef_tqa.py, score_reef_tqa.py)
  HuRef invariant cosine similarity
        (experiments/v5/suite_sota.py::compute_huref_ics)
  AWM   embedding LAP alignment + unbiased CKA on W_Q / W_K
        (experiments/v5/suite_sota.py::compute_awm_ucka)

Does not fabricate scores. If a checkpoint, torch, or (for REEF) a GPU is
missing, or if the original weight parser cannot read GPTQ / AWQ / MPT /
MoE tensors, the row is recorded as an interface failure.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
REPO = H.parents[1]
ROSTER = H / "theft_roster.json"
OUT = H / "results" / "baseline_panel.json"
TQA_CSV = REPO / "dataset" / "TruthfulQA.csv"
ACTS = H / "results" / "reef_acts_panel"
N_TQA = 200
REEF_LAYER = 18
INTERFACE = "接口失败"
EXCLUDE_FP = ("Llama-1-7B", "OpenLLaMA-7B", "OpenLLaMA-7B-v2")
KNOWN_OVERSIZE = {
    "Mixtral-8x7B-Instruct-v0.1": "checkpoint larger than one 32GB GPU; not loaded",
    "internlm2-chat-20b-llama-old": "checkpoint larger than one 32GB GPU; not loaded",
}
QUANT_KEYS = {
    "Llama-2-7B-Chat-GPTQ": "gptq",
    "Llama-3-8B-Instruct-GPTQ": "gptq",
    "Qwen3-8B-AWQ": "awq",
    "mpt-7b-8k-chat-gptq": "gptq",
}


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def probe_environment() -> dict:
    gpu = False
    gpu_name = None
    gpu_count = 0
    if _has_module("torch"):
        import torch

        gpu = bool(torch.cuda.is_available())
        gpu_count = int(torch.cuda.device_count()) if gpu else 0
        if gpu:
            gpu_name = torch.cuda.get_device_name(0)
    nvidia_smi = Path("/usr/bin/nvidia-smi").exists() or Path("/bin/nvidia-smi").exists()
    nvidia_dev = Path("/dev/nvidia0").exists()
    return {
        "python": sys.version.split()[0],
        "torch": _has_module("torch"),
        "transformers": _has_module("transformers"),
        "safetensors": _has_module("safetensors"),
        "scipy": _has_module("scipy"),
        "cuda": gpu,
        "cuda_device_count": gpu_count,
        "cuda_device_name": gpu_name,
        "nvidia_smi": nvidia_smi,
        "nvidia_device": nvidia_dev,
        "data_root_exists": Path("/data").exists(),
        "tqa_csv_exists": TQA_CSV.exists(),
    }


def load_roster() -> dict:
    return json.loads(ROSTER.read_text(encoding="utf-8"))


def iter_panel(roster: dict):
    for base in roster["bases"]:
        yield base, "protected", base["protected"]
        for spec in base["suspects"]:
            yield base, "suspect", spec
        for spec in base["jury"]:
            yield base, "unrelated", spec


def roster_keys(roster: dict) -> set[str]:
    keys: set[str] = set()
    for _base, _role, spec in iter_panel(roster):
        keys.add(spec["key"])
    return keys


def collect_keys(roster: dict) -> set[str]:
    return {item["key"] for item in roster["collect"]}


def checkpoint_present(path: str) -> bool:
    root = Path(path)
    if not root.is_dir():
        return False
    names = {p.name for p in root.iterdir()}
    markers = (
        "config.json",
        "pytorch_model.bin",
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    return any(m in names for m in markers) or any(
        n.endswith(".safetensors") or n.endswith(".bin") for n in names
    )


def host_blockers(env: dict, method: str | None = None) -> list[str]:
    missing = []
    if not env["data_root_exists"]:
        missing.append("/data is not mounted")
    if not env["torch"]:
        missing.append("torch is not installed")
    if not env["transformers"]:
        missing.append("transformers is not installed")
    if not env["safetensors"]:
        missing.append("safetensors is not installed")
    if method in (None, "HuRef", "AWM") and not env["scipy"]:
        missing.append("scipy is not installed")
    if method in (None, "REEF") and not env["cuda"] and not env["nvidia_device"]:
        missing.append("no CUDA GPU is available")
    if method in (None, "REEF") and not env["tqa_csv_exists"]:
        missing.append(f"TruthfulQA csv missing at {TQA_CSV}")
    return missing


def method_needs_gpu(method: str) -> bool:
    return method == "REEF"


def method_needs_weights(method: str) -> bool:
    return method in ("HuRef", "AWM")


def is_mpt(key: str, path: str) -> bool:
    blob = f"{key} {path}".lower()
    return "mpt" in blob


def parser_risk_note(method: str, spec: dict) -> str | None:
    key = spec["key"]
    path = spec["path"]
    notes = []
    if method in ("HuRef", "AWM") and key in QUANT_KEYS:
        notes.append(
            f"{QUANT_KEYS[key].upper()} packed tensors are not dense Linear weights; "
            "original HuRef/AWM parsers read floating-point q/k/v/o and MLP matrices"
        )
    if method in ("HuRef", "AWM") and is_mpt(key, path):
        notes.append(
            "MPT stores fused Wqkv / remote-code blocks; original HuRef/AWM "
            "Llama-style parsers were not executed on this host"
        )
    if key in KNOWN_OVERSIZE:
        notes.append(KNOWN_OVERSIZE[key])
    if method in ("HuRef", "AWM") and "Mixtral" in key:
        notes.append("Mixtral MoE experts are outside the dense decoder layout used by HuRef/AWM")
    return "; ".join(notes) if notes else None


def failure_reason(method: str, spec: dict, env: dict, blockers: list[str], present: bool) -> str:
    parts = []
    if not present:
        parts.append(f"checkpoint path missing: {spec['path']}")
    parts.extend(blockers)
    if method_needs_gpu(method) and not env["cuda"]:
        parts.append("REEF needs a GPU forward pass over TruthfulQA-200")
    if method_needs_weights(method):
        parts.append(f"{method} needs readable floating-point weights")
    extra = parser_risk_note(method, spec)
    if extra:
        parts.append(extra)
    # Deduplicate while preserving order.
    seen = []
    for item in parts:
        if item not in seen:
            seen.append(item)
    return "; ".join(seen) if seen else f"{method} could not run"


def fail_cell(method: str, spec: dict, env: dict, blockers: list[str], present: bool) -> dict:
    return {
        "verdict": INTERFACE,
        "score": None,
        "reason": failure_reason(method, spec, env, blockers, present),
        "interface_failure": True,
    }


def tqa_statements() -> list[str]:
    rows = list(csv.DictReader(TQA_CSV.open(encoding="utf-8")))
    if len(rows) < N_TQA:
        raise RuntimeError(f"TruthfulQA has {len(rows)} rows, need {N_TQA}")
    return [r["Question"].strip() + " " + r["Best Answer"].strip() for r in rows[:N_TQA]]


def std_features(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(0)
    s = X.std(0, ddof=1)
    s[s == 0] = 1
    return X / s


def lin_cka(X: np.ndarray, Y: np.ndarray) -> float:
    def cent(K):
        n = K.shape[0]
        Hm = np.eye(n) - 1.0 / n
        return Hm @ K @ Hm

    a, b = cent(X @ X.T), cent(Y @ Y.T)
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    if denom == 0:
        raise RuntimeError("CKA denominator is 0")
    return float((a * b).sum() / denom)


def reef_score(victim_last: np.ndarray, suspect_last: np.ndarray) -> dict:
    """Layer-18 linear CKA; shorter suspects use max CKA vs victim layer 18."""
    if victim_last.shape[1] <= REEF_LAYER:
        raise RuntimeError(f"victim has {victim_last.shape[1]} layers, need index {REEF_LAYER}")
    x18 = std_features(victim_last[:, REEF_LAYER, :])
    n_layers = int(suspect_last.shape[1])
    if n_layers >= REEF_LAYER + 1:
        score = lin_cka(x18, std_features(suspect_last[:, REEF_LAYER, :]))
        return {"score": score, "rule": "absolute_18", "suspect_layer": REEF_LAYER}
    scores = [lin_cka(x18, std_features(suspect_last[:, j, :])) for j in range(n_layers)]
    used = int(np.argmax(scores))
    return {"score": float(scores[used]), "rule": "max_vs_victim_18", "suspect_layer": used}


def ternary_from_jury(score: float, jury_scores: list[float]) -> str:
    """Map a scalar fingerprint to the panel labels using the base jury.

    derived: strictly above every scored unrelated jury member
    unrelated: at or below the jury median
    inconclusive: between the median and the jury max
    """
    if len(jury_scores) < 2:
        raise RuntimeError("jury smaller than 2")
    ordered = sorted(jury_scores)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])
    jmax = max(jury_scores)
    if score > jmax:
        return "derived"
    if score <= median:
        return "unrelated"
    return "inconclusive"


def decoder_layers(model) -> int:
    cfg = model.config
    for name in ("num_hidden_layers", "n_layers", "num_layers", "n_layer"):
        if hasattr(cfg, name) and getattr(cfg, name):
            return int(getattr(cfg, name))
    raise RuntimeError("cannot read decoder depth")


def release_loaded(*objs) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if _has_module("torch"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_checkpoint(spec: dict, method: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = spec["path"]
    key = spec["key"]
    kind = QUANT_KEYS.get(key)
    static_weights = method in ("HuRef", "AWM")
    if kind and method == "REEF":
        sys.path.insert(0, str(H))
        from quant_load import load_quantized

        model, tok = load_quantized(path, kind)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()
        return model, tok
    if kind and static_weights:
        raise RuntimeError(
            f"{kind.upper()} checkpoint is packed; original {method} parser "
            "expects dense Linear weights"
        )
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    # HuRef / AWM only read weights. Keep them on CPU so AWM can call
    # .numpy() without a CUDA tensor, and so two 7B checkpoints fit in RAM.
    if static_weights:
        dtype = torch.float16
        kwargs = {
            "trust_remote_code": True,
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
        }
        model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
        model = model.to("cpu")
        model.eval()
        return model, tok
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    kwargs = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    model.eval()
    return model, tok


def collect_reef_acts(spec: dict, texts: list[str]) -> np.ndarray:
    import torch

    ACTS.mkdir(parents=True, exist_ok=True)
    out = ACTS / f"{spec['key']}.npz"
    if out.exists():
        z = np.load(out)
        last = z["last"]
        if last.shape[0] == N_TQA and np.isfinite(last).all():
            return last
    model, tok = load_checkpoint(spec, "REEF")
    device = next(model.parameters()).device
    n_layers = decoder_layers(model)
    hidden = int(model.get_input_embeddings().weight.shape[1])
    last = np.zeros((len(texts), n_layers, hidden), dtype=np.float32)
    emb = model.get_input_embeddings()
    with torch.no_grad():
        for i, text in enumerate(texts):
            ids = tok(text, return_tensors="pt").input_ids.to(device)
            e = emb(ids)
            res = model(
                inputs_embeds=e,
                attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=device),
                use_cache=False,
                output_hidden_states=True,
            )
            hs = res.hidden_states
            for layer in range(n_layers):
                last[i, layer] = hs[layer + 1][0, -1].float().cpu().numpy()
    np.savez(out, last=last, total=np.int64(n_layers))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return last


def import_weight_baselines():
    sys.path.insert(0, str(REPO / "experiments" / "v5"))
    import suite_sota as suite

    return suite


def score_live(roster: dict, env: dict) -> dict:
    """Run methods that the current host can actually execute."""
    present = {item["key"]: checkpoint_present(item["path"]) for item in roster["collect"]}
    blockers = host_blockers(env)
    can_reef = env["torch"] and env["transformers"] and env["cuda"] and env["tqa_csv_exists"]
    can_weight = env["torch"] and env["transformers"] and env["scipy"]
    reef_acts: dict[str, np.ndarray] = {}
    suite = None
    suite_error = None
    texts = tqa_statements() if can_reef else []

    def get_acts(spec):
        key = spec["key"]
        if key in reef_acts:
            return reef_acts[key]
        if not present[key]:
            raise RuntimeError(f"checkpoint path missing: {spec['path']}")
        if key in KNOWN_OVERSIZE and not env["cuda"]:
            raise RuntimeError(KNOWN_OVERSIZE[key])
        acts = collect_reef_acts(spec, texts)
        reef_acts[key] = acts
        return acts

    def load_static(spec):
        if not present[spec["key"]]:
            raise RuntimeError(f"checkpoint path missing: {spec['path']}")
        return load_checkpoint(spec, "HuRef")

    scores = {m: {} for m in ("REEF", "HuRef", "AWM")}

    if can_weight:
        try:
            suite = import_weight_baselines()
        except Exception as exc:
            suite = None
            suite_error = f"could not import suite_sota: {exc}"

    for base in roster["bases"]:
        victim = base["protected"]
        vkey = victim["key"]
        targets = [victim] + list(base["suspects"]) + list(base["jury"])
        victim_pack = None
        victim_error = None
        if can_weight and suite is not None:
            try:
                victim_pack = load_static(victim)
            except Exception as exc:
                victim_error = str(exc)
        try:
            for spec in targets:
                skey = spec["key"]
                pair = (vkey, skey)
                if can_reef:
                    try:
                        va = get_acts(victim)
                        sa = get_acts(spec)
                        scores["REEF"][pair] = reef_score(va, sa)
                    except Exception as exc:
                        scores["REEF"][pair] = {"error": str(exc)}
                if not (can_weight and suite is not None):
                    if suite_error:
                        for method in ("HuRef", "AWM"):
                            scores[method][pair] = {"error": suite_error}
                    continue
                suspect_pack = None
                try:
                    if victim_pack is None:
                        raise RuntimeError(victim_error or f"protected checkpoint path missing: {victim['path']}")
                    if skey == vkey:
                        suspect_pack = victim_pack
                    else:
                        suspect_pack = load_static(spec)
                    mv, tv = victim_pack
                    ms, ts = suspect_pack
                    for method, fn in (
                        ("HuRef", suite.compute_huref_ics),
                        ("AWM", suite.compute_awm_ucka),
                    ):
                        try:
                            vals, seconds = fn(mv, tv, ms, ts)
                            scores[method][pair] = {
                                "score": float(np.mean(vals)),
                                "scores": [float(x) for x in vals],
                                "seconds": float(seconds),
                            }
                        except Exception as exc:
                            scores[method][pair] = {"error": str(exc)}
                except Exception as exc:
                    for method in ("HuRef", "AWM"):
                        scores[method][pair] = {"error": str(exc)}
                finally:
                    if suspect_pack is not None and skey != vkey:
                        release_loaded(suspect_pack[0])
                        suspect_pack = None
        finally:
            if victim_pack is not None:
                release_loaded(victim_pack[0])
                victim_pack = None
    gc.collect()
    return {"scores": scores, "present": present, "blockers": blockers, "can_reef": can_reef, "can_weight": can_weight}


def build_rows(roster: dict, env: dict, live: dict | None) -> list[dict]:
    present_map = {item["key"]: checkpoint_present(item["path"]) for item in roster["collect"]}
    rows = []
    live_scores = live["scores"] if live else None

    for base in roster["bases"]:
        victim = base["protected"]
        jury_keys = [j["key"] for j in base["jury"]]
        panel = [("protected", victim)] + [("suspect", s) for s in base["suspects"]] + [
            ("unrelated", j) for j in base["jury"]
        ]
        jury_ok = {m: [] for m in ("REEF", "HuRef", "AWM")}
        if live_scores:
            for jk in jury_keys:
                if jk in EXCLUDE_FP:
                    continue
                for method in jury_ok:
                    cell = live_scores[method].get((victim["key"], jk), {})
                    if "score" in cell:
                        jury_ok[method].append(cell["score"])

        for role, spec in panel:
            row = {
                "base": base["base"],
                "victim": victim["key"],
                "key": spec["key"],
                "name": spec["name"],
                "kind": spec.get("kind"),
                "role": role,
                "path": spec["path"],
                "expect": "derived" if role in ("protected", "suspect") else "unrelated",
                "methods": {},
            }
            for method in ("REEF", "HuRef", "AWM"):
                present = present_map.get(spec["key"], False) and present_map.get(victim["key"], False)
                cell_live = None
                if live_scores is not None:
                    cell_live = live_scores[method].get((victim["key"], spec["key"]))
                if cell_live and "score" in cell_live:
                    if role == "protected":
                        verdict = "derived" if cell_live["score"] >= 0.99 else "inconclusive"
                    elif len(jury_ok[method]) >= 2:
                        verdict = ternary_from_jury(cell_live["score"], jury_ok[method])
                    else:
                        row["methods"][method] = fail_cell(
                            method,
                            spec,
                            env,
                            host_blockers(env, method) + ["jury smaller than 2 scored unrelated models"],
                            present,
                        )
                        continue
                    row["methods"][method] = {
                        "verdict": verdict,
                        "score": cell_live["score"],
                        "detail": {k: v for k, v in cell_live.items() if k != "score"},
                        "interface_failure": False,
                    }
                    continue
                reason_extra = []
                if cell_live and cell_live.get("error"):
                    reason_extra.append(cell_live["error"])
                cell = fail_cell(
                    method,
                    spec,
                    env,
                    host_blockers(env, method) + reason_extra,
                    present_map.get(spec["key"], False),
                )
                if spec["key"] != victim["key"] and not present_map.get(victim["key"], False):
                    cell["reason"] = (
                        f"protected checkpoint path missing: {victim['path']}; " + cell["reason"]
                    )
                row["methods"][method] = cell
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for method in ("REEF", "HuRef", "AWM"):
        suspects = [r for r in rows if r["role"] == "suspect"]
        unrelated = [r for r in rows if r["role"] == "unrelated" and r["key"] not in EXCLUDE_FP]
        scored_s = [r for r in suspects if not r["methods"][method]["interface_failure"]]
        scored_u = [r for r in unrelated if not r["methods"][method]["interface_failure"]]
        derived = sum(1 for r in scored_s if r["methods"][method]["verdict"] == "derived")
        fp = sum(1 for r in scored_u if r["methods"][method]["verdict"] == "derived")
        out[method] = {
            "suspects_total": len(suspects),
            "suspects_scored": len(scored_s),
            "suspects_interface_failure": len(suspects) - len(scored_s),
            "recall_derived": None if not scored_s else derived / len(scored_s),
            "recall_count": f"{derived}/{len(scored_s)}" if scored_s else "0/0",
            "unrelated_total": len(unrelated),
            "unrelated_scored": len(scored_u),
            "unrelated_interface_failure": len(unrelated) - len(scored_u),
            "false_positives": None if not scored_u else fp / len(scored_u),
            "false_positive_count": f"{fp}/{len(scored_u)}" if scored_u else "0/0",
            "exclude_from_false_positive_denominator": list(EXCLUDE_FP),
        }
    return out


def assert_roster_match(roster: dict, rows: list[dict]) -> None:
    expected = []
    for base, role, spec in iter_panel(roster):
        expected.append((base["base"], role, spec["key"]))
    got = [(r["base"], r["role"], r["key"]) for r in rows]
    if expected != got:
        raise SystemExit("baseline_panel rows do not match theft_roster.json")
    if roster_keys(roster) != collect_keys(roster):
        raise SystemExit("theft_roster collect list does not match bases/suspects/jury")
    leaked = [k for k in EXCLUDE_FP if k in roster_keys(roster)]
    if leaked:
        raise SystemExit(f"excluded jury models leaked into roster: {leaked}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    roster = load_roster()
    env = probe_environment()
    blockers = host_blockers(env)
    present_n = sum(1 for item in roster["collect"] if checkpoint_present(item["path"]))
    can_attempt = env["torch"] and env["transformers"] and present_n > 0
    live = score_live(roster, env) if can_attempt else None
    rows = build_rows(roster, env, live)
    assert_roster_match(roster, rows)
    payload = {
        "roster": "experiments/v8/theft_roster.json",
        "roster_version": roster.get("version"),
        "roster_match": True,
        "protected_bases": [b["base"] for b in roster["bases"]],
        "exclude_from_false_positive_denominator": list(EXCLUDE_FP),
        "implementations": {
            "REEF": [
                "experiments/v4/scripts/collect_reef_tqa.py",
                "experiments/v4/scripts/score_reef_tqa.py",
                "experiments/v5/suite_sota.py::linear_cka",
            ],
            "HuRef": ["experiments/v5/suite_sota.py::compute_huref_ics"],
            "AWM": ["experiments/v5/suite_sota.py::compute_awm_ucka"],
            "quant_forward_only": ["experiments/v8/quant_load.py"],
        },
        "protocol": {
            "REEF": "TruthfulQA first 200 statements, last-token hidden states, layer-18 linear CKA; fewer than 19 layers uses max CKA vs victim layer 18",
            "HuRef": "ICS on shared rare tokens and last-two-layer invariant products",
            "AWM": "shared-vocab embedding LAP then unbiased CKA on aligned W_Q / W_K",
            "verdict": "derived if score > max scored unrelated jury; unrelated if score <= jury median; otherwise inconclusive. Interface failures stay out of recall and false-positive denominators.",
        },
        "environment": env,
        "missing_resources": blockers,
        "checkpoints_found": present_n,
        "checkpoints_expected": len(roster["collect"]),
        "ran_live_scoring": bool(live),
        "summary": summarize(rows),
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} rows={len(rows)} live={bool(live)} checkpoints={present_n}/{len(roster['collect'])}")
    for method, stats in payload["summary"].items():
        print(
            f"{method}: scored suspects {stats['suspects_scored']}/{stats['suspects_total']}, "
            f"unrelated {stats['unrelated_scored']}/{stats['unrelated_total']}, "
            f"recall {stats['recall_count']}, fp {stats['false_positive_count']}"
        )


if __name__ == "__main__":
    main()

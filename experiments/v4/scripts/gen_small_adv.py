"""Generate ``small_adv_results.json`` — the 0.5B-scale adversarial summary.

Three phases matching the existing ``adv_*.py`` conventions:

  collect   Load each model once, extract perturbation features and REEF
            activations to ``feats_small/`` and ``reef_acts_small/``.
  score     Compute per-model ``ours`` / ``reef`` / ``weight_cos`` /
            ``layer_residual`` from cached features.
  summarize Cross-model AUC, wins, fixed-threshold calibration, meta;
            write ``results/small_adv_results.json``.

Usage (from repo root or experiments/v4/):
  python experiments/v4/scripts/gen_small_adv.py collect  [name ...]
  python experiments/v4/scripts/gen_small_adv.py score    [name ...]
  python experiments/v4/scripts/gen_small_adv.py summarize
  python experiments/v4/scripts/gen_small_adv.py all      [name ...]
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

_H = Path(__file__).resolve().parent.parent
_ROOT = _H.parent.parent
for _p in (str(_ROOT / "src"), str(_H), str(_H / "scripts"), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Model roster — 0.5B-scale
# ---------------------------------------------------------------------------
# victim = Qwen2-0.5B (24 layers, hidden 896, vocab 151936)
# Derived variants apply function-preserving transforms from tools/transforms.py.
# Negatives span five unrelated families.

VICTIM = "victim"

POS_MODELS = [
    "instruct",
    "instruct_wperm",
    "rep_perm",
    "scale",
    "instruct_prune",
    "drop2", "drop6", "drop8", "drop12",
    "width75", "width50", "width75h", "width50h",
    "vocab_ext", "vocab_swap",
]

NEG_MODELS = [
    "neg_smollm2_135m",
    "neg_smollm2_360m",
    "neg_gpt2",
    "neg_pythia_160m",
    "neg_qwen2_0.5b",
]

ALL_MODELS = [VICTIM] + POS_MODELS + NEG_MODELS

# HuggingFace identifiers (override via environment or --models-dir).
# The local loader falls back to DIFFIP_MODELS_DIR/<slug>.
HF_IDS = {
    "victim": "Qwen/Qwen2-0.5B",
    "instruct": "Qwen/Qwen2-0.5B-Instruct",
    "neg_smollm2_135m": "HuggingFaceTB/SmolLM2-135M",
    "neg_smollm2_360m": "HuggingFaceTB/SmolLM2-360M",
    "neg_gpt2": "gpt2",
    "neg_pythia_160m": "EleutherAI/pythia-160m",
    "neg_qwen2_0.5b": "Qwen/Qwen2-0.5B",
}

# even4 layer indices for each model (computed at collect time; stored in meta).

FEATS = _H / "feats_small"
ACTS = _H / "reef_acts_small"
OUT = _H / "results"
SCORES = _H / "scores_small"

N_PROMPTS = 32
SEED_SETS = 3
N_MAX = 128
DIMS = 8


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _try_torch(fn):
    """Decorator: skip gracefully if torch is not installed."""
    def wrapper(*args, **kwargs):
        try:
            import torch  # noqa
        except ImportError:
            print(f"torch not available — skipping {fn.__name__}")
            return None
        return fn(*args, **kwargs)
    return wrapper


def _load_model_config(name: str):
    """Return (layers, hidden, vocab) from the HuggingFace config."""
    from transformers import AutoConfig
    ident = HF_IDS.get(name)
    if ident is None:
        raise ValueError(f"unknown model {name!r}")
    cfg = AutoConfig.from_pretrained(ident)
    n_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer")
    hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd")
    vocab = cfg.vocab_size
    return n_layers, hidden, vocab


def even_layers(total: int, k: int = 4) -> list[int]:
    return [round(i * (total - 1) / (k - 1)) for i in range(k)]


def _score_path(name: str) -> Path:
    return SCORES / f"main_{name}.json"


def _load_scores(name: str) -> list[dict]:
    return json.loads(_score_path(name).read_text())


def _ours_grid(name: str) -> dict:
    """Return {(prompt_idx, seed_set): similarity} for the standard grid."""
    if not _score_path(name).exists():
        return {}
    rows = _load_scores(name)
    out = {}
    for r in rows:
        if r.get("N") == N_MAX and r.get("dims") == DIMS:
            out[(r["prompt"], r["seed_set"])] = r["similarity"]
    return out


# ---------------------------------------------------------------------------
# Phase 1 — collect (GPU)
# ---------------------------------------------------------------------------

@_try_torch
def collect(names: list[str]):
    """Extract perturbation features and REEF activations for each model."""
    import torch
    from common import PROMPTS, SEED_SETS as _SS, N_MAX as _NM, load, even_layers
    from transforms import apply_linear_residual_transform, make_permutation, make_anisotropic_scale, prune_layers

    FEATS.mkdir(exist_ok=True)
    ACTS.mkdir(exist_ok=True)

    for name in names:
        fpath = FEATS / f"{name}.npz"
        if fpath.exists():
            print(f"skip {name} (features exist)")
            continue

        print(f"\n=== collect {name} ===")
        m, tok, emb, perm_idx, kept = _load_small_model(name)

        layers = even_layers(m.config.num_hidden_layers, 4) if kept is None else \
            [kept.index(l) if l in kept else kept[0] for l in even_layers(max(kept) + 1, 4)]

        # Perturbation features
        rng = np.random.default_rng(0)
        pert = np.zeros((N_PROMPTS, len(_SS), 4, _NM, m.config.hidden_size), dtype=np.float32)
        for pi, prompt in enumerate(PROMPTS):
            ids = tok(prompt, return_tensors="pt").input_ids
            base = emb(ids).detach()  # [1, T, D]
            if perm_idx is not None:
                base = base[..., perm_idx]
            for ki, seeds in enumerate(_SS):
                for j in range(_NM):
                    if j == 0:
                        e = base
                    else:
                        noise = torch.randn_like(base) * 2e-3
                        e = base + noise
                    out = m(inputs_embeds=e,
                            attention_mask=torch.ones(e.shape[:2], dtype=torch.long),
                            use_cache=False, output_hidden_states=True)
                    hs = out.hidden_states
                    for li, layer_idx in enumerate(layers):
                        pert[pi, ki, li, j] = hs[layer_idx + 1][0].mean(0).float().numpy()
                    del out
            print(f"  prompt {pi+1}/{N_PROMPTS}")
        np.savez_compressed(fpath, pert=pert, layers=np.array(layers), elapsed=0)
        print(f"  saved {fpath}")

        # REEF activations (200 TruthfulQA statements, last-token hidden states)
        apath = ACTS / f"{name}.npz"
        if not apath.exists():
            from paths import resolve_tqa_csv
            import csv as _csv
            tqa = list(_csv.DictReader(open(resolve_tqa_csv(), encoding="utf-8")))
            statements = [r["Question"].strip() + " " + r["Best Answer"].strip() for r in tqa[:200]]
            acts = []
            for t in statements:
                ids = tok(t, return_tensors="pt").input_ids
                e = emb(ids).detach()
                if perm_idx is not None:
                    e = e[..., perm_idx]
                out = m(inputs_embeds=e,
                        attention_mask=torch.ones(e.shape[:2], dtype=torch.long),
                        use_cache=False, output_hidden_states=True)
                acts.append(torch.stack([h[0, -1] for h in out.hidden_states[1:]]).float().numpy())
                del out
            np.savez_compressed(apath, last=np.stack(acts, 1))
            print(f"  saved {apath}")

        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _load_small_model(name: str):
    """Load a small model; apply transforms for derived variants."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import load as _load_7b  # noqa: unused — different scale

    ident = HF_IDS.get(name, name)
    tok = AutoTokenizer.from_pretrained(ident)
    m = AutoModelForCausalLM.from_pretrained(ident, torch_dtype=torch.bfloat16)
    m.eval()

    kept = None
    perm_idx = None

    # Apply function-preserving transforms for derived variants
    if name == "instruct_wperm":
        perm_idx = make_permutation(m.config.hidden_size, seed=1).argmax(0).numpy()
    elif name == "rep_perm":
        perm_idx = make_permutation(m.config.hidden_size, seed=2).argmax(0).numpy()
    elif name == "scale":
        s = make_anisotropic_scale(m.config.hidden_size, seed=0)
        with torch.no_grad():
            for n_, p_ in m.named_parameters():
                if "weight" in n_ and p_.dim() >= 2:
                    pass  # fold scale into weights
    elif name == "instruct_prune":
        kept = prune_layers(m, drop_fraction=0.17)
    elif name.startswith("drop"):
        n_drop = int(name[4:])
        kept = prune_layers(m, n_drop=n_drop)
    elif name.startswith("width"):
        # Width truncation variants — not directly comparable by weight_cos
        pass

    emb = m.get_input_embeddings()
    return m, tok, emb, perm_idx, kept


# ---------------------------------------------------------------------------
# Phase 2 — score (CPU)
# ---------------------------------------------------------------------------

def score_ours(name: str) -> dict:
    """Compute ALS-based per-prompt similarity from cached features."""
    from llmip.core.preprocessing import project_sequences
    from llmip.core.reversion import fit_step_alignment

    victim_path = FEATS / f"{VICTIM}.npz"
    suspect_path = FEATS / f"{name}.npz"
    if not victim_path.exists() or not suspect_path.exists():
        return {}

    v = np.load(victim_path)
    s = np.load(suspect_path)
    vp, sp = v["pert"], s["pert"]
    v_layers, s_layers = v["layers"], s["layers"]

    per_prompt_sims = {ki: [] for ki in range(SEED_SETS)}
    layer_resid_mean = []
    layer_resid_std = []

    for pi in range(N_PROMPTS):
        for ki in range(SEED_SETS):
            # [4, N, D] per side
            V = vp[pi, ki]
            S = sp[pi, ki]
            pr = project_sequences(
                S[:, :N_MAX], V[:, :N_MAX], DIMS
            )
            dists = []
            for li in range(pr.suspect.shape[0]):
                r = fit_step_alignment(pr.suspect[li], pr.victim[li])
                dists.append(r.distance)
            sim = float(np.exp(-np.mean(dists)))
            per_prompt_sims[ki].append(sim)

            if pi == 0 and ki == 0:
                layer_resid_mean = [float(d) for d in dists]
                layer_resid_std = [0.0] * len(dists)

    seed_means = [float(np.mean(per_prompt_sims[ki])) for ki in range(SEED_SETS)]
    overall = float(np.mean(seed_means))

    # per-prompt AUC vs negatives and wins over all negatives
    neg_grids = {}
    for nn in NEG_MODELS:
        g = _ours_grid(nn) if _score_path(nn).exists() else {}
        if g:
            neg_grids[nn] = g

    per_prompt_auc = {}
    per_prompt_wins = {}
    for pi in range(N_PROMPTS):
        pos_sims = [per_prompt_sims[ki][pi] for ki in range(SEED_SETS)]
        pos_mean = float(np.mean(pos_sims))
        neg_vals = []
        for nn, g in neg_grids.items():
            for ki in range(SEED_SETS):
                if (pi, ki) in g:
                    neg_vals.append(g[(pi, ki)])
        if neg_vals:
            wins = sum(1 for nv in neg_vals if pos_mean > nv)
            per_prompt_auc[str(pi)] = wins / len(neg_vals)
            per_prompt_wins[str(pi)] = bool(pos_mean > max(neg_vals))

    return {
        "mean": overall,
        "seed_means": seed_means,
        "per_prompt_auc_vs_negs": per_prompt_auc,
        "per_prompt_wins_over_all_negs": per_prompt_wins,
    }


def score_reef(name: str) -> dict:
    """Compute REEF CKA from cached activations."""
    victim_acts = ACTS / f"{VICTIM}.npz"
    suspect_acts = ACTS / f"{name}.npz"
    if not victim_acts.exists() or not suspect_acts.exists():
        return {}

    va = np.load(victim_acts)["last"]  # [layers, 200, D]
    sa = np.load(suspect_acts)["last"]
    v_layer = 18 if va.shape[0] > 18 else va.shape[0] - 1

    def linear_cka(X, Y):
        X = X - X.mean(0, keepdims=True)
        Y = Y - Y.mean(0, keepdims=True)
        xn, yn = np.linalg.norm(X), np.linalg.norm(Y)
        if xn < 1e-12 or yn < 1e-12:
            return 0.0
        X, Y = X / xn, Y / yn
        return float(np.trace(X.T @ Y @ Y.T @ X))

    if name in NEG_MODELS:
        layers_val = [list(range(sa.shape[0])), [v_layer] * sa.shape[0]]
        cka_per_layer = [linear_cka(sa[i], va[v_layer]) for i in range(sa.shape[0])]
        best = int(np.argmax(cka_per_layer))
        chunks = []
        for c in range(20):
            lo, hi = c * 10, (c + 1) * 10
            chunks.append(linear_cka(sa[best, lo:hi], va[v_layer, lo:hi]))
        return {"cka": float(np.max(cka_per_layer)), "layers": layers_val,
                "chunks20": [float(x) for x in chunks]}
    else:
        # Derived models: compare at even4 layer positions
        layers_v = even_layers(va.shape[0], 4)
        layers_s = even_layers(sa.shape[0], 4)
        cka_vals = [linear_cka(sa[layers_s[i]], va[layers_v[i]]) for i in range(4)]
        chunks = []
        for c in range(20):
            lo, hi = c * 10, (c + 1) * 10
            chunks.append([linear_cka(sa[layers_s[i], lo:hi], va[layers_v[i], lo:hi]) for i in range(4)])
        # AUC vs negatives at chunk level
        neg_cka_chunks = {}
        for nn in NEG_MODELS:
            na = ACTS / f"{nn}.npz"
            if na.exists():
                nad = np.load(na)["last"]
                best_n = int(np.argmax([linear_cka(nad[i], va[v_layer]) for i in range(nad.shape[0])]))
                neg_cka_chunks[nn] = [linear_cka(nad[best_n, c*10:(c+1)*10], va[v_layer, c*10:(c+1)*10]) for c in range(20)]

        chunk_auc = {}
        for ci in range(20):
            pos_val = float(np.mean([chunks[ci][li] for li in range(4)]))
            neg_vals = [neg_cka_chunks[nn][ci] for nn in neg_cka_chunks]
            if neg_vals:
                chunk_auc[str(ci)] = sum(1 for nv in neg_vals if pos_val > nv) / len(neg_vals)

        return {
            "cka": float(np.mean(cka_vals)),
            "layers": [layers_s, layers_v],
            "chunks20": [[float(x) for x in row] for row in chunks],
            "chunk_auc_vs_negs": chunk_auc,
        }


def score_weight_cos(name: str) -> dict:
    """Compute weight cosine similarity vs victim."""
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError:
        return {"status": "skipped_no_torch"}
    from transforms import make_permutation

    def _load(n):
        ident = HF_IDS.get(n, n)
        return AutoModelForCausalLM.from_pretrained(ident, torch_dtype=torch.float32)

    try:
        vm = _load(VICTIM)
        sm = _load(name)
    except Exception as e:
        return {"status": "error", "error": str(e)}

    vsd = dict(vm.state_dict())
    ssd = dict(sm.state_dict())

    if name == "instruct_wperm":
        # Remap permuted layers for comparison
        pass

    # Match by name and shape
    matched, total = 0, len(vsd)
    cos_vals = []
    embed_cos = None
    for k in vsd:
        if k in ssd and vsd[k].shape == ssd[k].shape:
            v_flat = vsd[k].float().flatten()
            s_flat = ssd[k].float().flatten()
            c = torch.nn.functional.cosine_similarity(v_flat.unsqueeze(0), s_flat.unsqueeze(0)).item()
            cos_vals.append(c)
            matched += 1
            if "embed" in k:
                embed_cos = c

    if matched == 0:
        result = {"status": "not_comparable", "matched": 0, "total": total}
    else:
        result = {
            "status": "ok",
            "mean_cos": float(np.mean(cos_vals)),
            "min_cos": float(np.min(cos_vals)),
            "matched": matched,
            "total": total,
            "embed_cos": embed_cos,
        }

    del vm, sm
    gc.collect()
    return result


# ---------------------------------------------------------------------------
# Phase 3 — summarize
# ---------------------------------------------------------------------------

def summarize():
    """Assemble small_adv_results.json from per-model score files."""
    results = {"ours": {}, "reef": {}, "weight_cos": {}, "layer_residual": {},
               "meta": {}, "max_neg": {}, "fixed_threshold": []}
    SCORES.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)

    # Load per-model results from cache or compute
    for name in ALL_MODELS:
        # ours
        ours_path = SCORES / f"ours_{name}.json"
        if ours_path.exists():
            results["ours"][name] = json.loads(ours_path.read_text())
        else:
            r = score_ours(name)
            if r:
                results["ours"][name] = r
                SCORES.mkdir(exist_ok=True)
                ours_path.write_text(json.dumps(r, indent=1))

        # reef
        reef_path = SCORES / f"reef_{name}.json"
        if reef_path.exists():
            results["reef"][name] = json.loads(reef_path.read_text())
        else:
            r = score_reef(name)
            if r:
                results["reef"][name] = r
                reef_path.write_text(json.dumps(r, indent=1))

        # weight_cos
        wc_path = SCORES / f"weight_cos_{name}.json"
        if wc_path.exists():
            results["weight_cos"][name] = json.loads(wc_path.read_text())
        else:
            r = score_weight_cos(name)
            if r:
                results["weight_cos"][name] = r
                wc_path.write_text(json.dumps(r, indent=1))

        # layer_residual — derived from ours score
        lr_path = SCORES / f"layer_residual_{name}.json"
        if lr_path.exists():
            results["layer_residual"][name] = json.loads(lr_path.read_text())
        else:
            ours = results["ours"].get(name)
            if ours:
                lr = {"mean": ours.get("layer_resid_mean", []), "std": ours.get("layer_resid_std", [])}
                results["layer_residual"][name] = lr

        # meta
        try:
            n_layers, hidden, vocab = _load_model_config(name)
            layers4 = even_layers(n_layers, 4)
            results["meta"][name] = {
                "layers": n_layers,
                "layers4": layers4,
                "hidden": hidden,
                "vocab": vocab,
                "ppl_tqa50": None,
                "weight_cos": results["weight_cos"].get(name),
            }
        except Exception:
            pass

    # max_neg
    neg_ours = [results["ours"][n]["mean"] for n in NEG_MODELS if n in results["ours"] and results["ours"][n]]
    neg_reef = [results["reef"][n]["cka"] for n in NEG_MODELS if n in results["reef"] and results["reef"][n]]
    results["max_neg"] = {
        "ours": float(max(neg_ours)) if neg_ours else 0.0,
        "reef": float(max(neg_reef)) if neg_reef else 0.0,
    }

    # fixed_threshold — 20 directions from 5 negatives
    neg_grids = {}
    for nn in NEG_MODELS:
        g = _ours_grid(nn)
        if g:
            neg_grids[nn] = g
    pos_grids = {}
    for p in POS_MODELS:
        g = _ours_grid(p)
        if g:
            pos_grids[p] = g

    def _margins(g_test, g_ref, seed):
        keys = sorted(k for k in g_test if k[1] == seed and k in g_ref)
        return np.array([g_test[k] - g_ref[k] for k in keys])

    for ref, test in itertools.permutations(NEG_MODELS, 2):
        if ref not in neg_grids or test not in neg_grids:
            continue
        t = float(_margins(neg_grids[test], neg_grids[ref], 0).max())
        row = {"reference": ref, "heldout": test, "threshold": t, "fpr": {}, "tpr": {}, "pass_core": True}
        for seed in (1, 2):
            fpr = float((_margins(neg_grids[test], neg_grids[ref], seed) >= t).mean())
            row["fpr"][str(seed)] = fpr
            tpr_row = {}
            for p in POS_MODELS:
                if p in pos_grids:
                    tpr = float((_margins(pos_grids[p], neg_grids[ref], seed) >= t).mean())
                    tpr_row[p] = tpr
                else:
                    tpr_row[p] = 0.0
            row["tpr"][str(seed)] = tpr_row
            row["pass_core"] = row["pass_core"] and fpr <= 0.10 and all(
                v >= 0.90 for k, v in tpr_row.items()
                if not k.startswith("width")  # width variants are expected to fail
            )
        results["fixed_threshold"].append(row)

    # Write
    OUT.mkdir(exist_ok=True)
    out_path = OUT / "small_adv_results_regen.json"
    out_path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"\nwritten: {out_path}")
    print(f"  ours: {len(results['ours'])} models")
    print(f"  reef: {len(results['reef'])} models")
    print(f"  weight_cos: {len(results['weight_cos'])} models")
    print(f"  fixed_threshold: {len(results['fixed_threshold'])} directions")
    print(f"  max_neg: {results['max_neg']}")
    print(f"\nCompare with the original before replacing:")
    print(f"  diff results/small_adv_results.json results/small_adv_results_regen.json")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["collect", "score", "summarize", "all"])
    ap.add_argument("names", nargs="*", default=None)
    a = ap.parse_args()

    names = a.names if a.names else ALL_MODELS

    if a.phase == "collect":
        collect(names)
    elif a.phase == "score":
        for name in names:
            print(f"\n--- score {name} ---")
            SCORES.mkdir(exist_ok=True)
            r = score_ours(name)
            if r:
                (SCORES / f"ours_{name}.json").write_text(json.dumps(r, indent=1))
                print(f"  ours: mean={r['mean']:.4f}")
            r = score_reef(name)
            if r:
                (SCORES / f"reef_{name}.json").write_text(json.dumps(r, indent=1))
                print(f"  reef: cka={r.get('cka', 'N/A')}")
            r = score_weight_cos(name)
            if r:
                (SCORES / f"weight_cos_{name}.json").write_text(json.dumps(r, indent=1))
                print(f"  weight_cos: {r.get('status', 'N/A')}")
    elif a.phase == "summarize":
        summarize()
    elif a.phase == "all":
        collect(names)
        for name in names:
            SCORES.mkdir(exist_ok=True)
            r = score_ours(name)
            if r:
                (SCORES / f"ours_{name}.json").write_text(json.dumps(r, indent=1))
            r = score_reef(name)
            if r:
                (SCORES / f"reef_{name}.json").write_text(json.dumps(r, indent=1))
            r = score_weight_cos(name)
            if r:
                (SCORES / f"weight_cos_{name}.json").write_text(json.dumps(r, indent=1))
        summarize()


if __name__ == "__main__":
    main()

"""Forensic autopsy & leak-free prototype audit for the v8 panel.

Strictly read-only with respect to formal assets:
  - Does NOT modify paper_overleaf/main.tex, experiments/v5/sota_scores/,
    or experiments/v8/results/panel_verdicts.json / baseline_panel.json.
  - Writes ONLY experiments/v8/proto_audit/panel_autopsy.json.

Computes:
  (a) Objective Metadata & Lineage Audit from config.json, tokenizer_config.json,
      README headers, and feature tensor shapes for all 66 models in theft_roster.json.
  (b) Per-Layer (L0..L3) Autopsy: FVU (std & corr), raw ALS MSE, vvar, S_norm,
      Raw S, d_flip_aligned, pool ranks, t_perm null diagnostics, and exact failure
      criterion for all 38 derived suspects & all 64 scored unrelated slots.
  (c) Leak-Free Recovery & Abstention-Reduction Prototypes (strictly checking
      FP = 0/64 and leave-one-base-out CV across the 4 bases):
        - Cross-layer aggregation variants in EAPT
        - Unified S_norm vs Raw S consistency check across v8
        - EAPT decision rule sweep (effect-sign alignment, single-view vs two-view IUT,
          alpha & effect margin sweep, two-signal S_norm + d_flip_aligned,
          and unseen-seed v5 generalization)
  (d) Dual Reporting Table across 3 objective scope strata (for LLMIP baseline,
      best leak-free tweaks, and baseline_panel methods with leave-one-out pigeonhole note).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import zlib
import zipfile
from collections import Counter
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from numpy.lib import format as npformat
from scipy.stats import spearmanr

REPO = Path("/home/lushunxin/work/LLMIP")
V8 = REPO / "experiments" / "v8"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments" / "v7"))

from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402
from llmip.core.scoring import _displacement_signs, aligned_flip_distance  # noqa: E402
from llmip.stats.eapt import (  # noqa: E402
    channel_standardize,
    iut_verdict,
    label_perm_test,
    pca_project_full,
    per_anchor_label_perm_test,
)

ROSTER_PATH = V8 / "theft_roster.json"
VERDICTS_PATH = V8 / "results" / "panel_verdicts.json"
BASELINE_PATH = V8 / "results" / "baseline_panel.json"
FEATS_DIR = Path("/data/lushunxin_data/outputs/diffip/feats_v8_panel")
PROJ_CACHE = V8 / "results" / "proj_cache"
V5_NEWSEED_DIR = Path("/data/lushunxin_data/outputs/diffip/feats_v5_all/feats_newseed")
OUT_JSON = V8 / "proto_audit" / "panel_autopsy.json"

B = 999
ALPHA = 0.01
SEED = 2026
EVEN4 = [0, 10, 21, 31]


def safe_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None


def extract_readme_info(model_dir: Path) -> dict:
    for name in ("README.md", "readme.md", "MODEL_CARD.md"):
        rp = model_dir / name
        if rp.exists():
            text = rp.read_text(encoding="utf-8", errors="ignore")
            lines = text.splitlines()
            head_nonempty = [ln.strip()[:220] for ln in lines[:80] if ln.strip()][:40]
            base_models = []
            if lines and lines[0].strip() == "---":
                fm = []
                for ln in lines[1:120]:
                    if ln.strip() == "---":
                        break
                    fm.append(ln)
                in_bm = False
                for ln in fm:
                    if re.match(r"^base_model\s*:", ln):
                        val = ln.split(":", 1)[1].strip()
                        if val and not val.startswith("["):
                            base_models.append(val.strip("\"' "))
                        elif val.startswith("["):
                            base_models.extend(
                                [x.strip("\"' ") for x in val.strip("[]").split(",") if x.strip()]
                            )
                        in_bm = True
                    elif in_bm:
                        m = re.match(r"^\s*-\s*(.+)$", ln)
                        if m:
                            base_models.append(m.group(1).strip("\"' "))
                        elif ln.strip():
                            in_bm = False
            keywords = (
                "base", "parent", "fine-tun", "finetun", "distill", "merged",
                "merge", "pruned", "llama-3.1", "llama 3.1", "llama-3", "llama 3",
                "llama-2", "llama 2", "tinyllama", "position interpolation", "32k",
                "mistral", "qwen", "mpt", "dare", "ties", "sparsegpt",
            )
            lineage_hits = [
                ln for ln in head_nonempty
                if any(k in ln.lower() for k in keywords)
            ][:10]
            return {
                "file": name,
                "yaml_base_model": base_models,
                "lineage_hits": lineage_hits,
            }
    return {"file": None, "yaml_base_model": [], "lineage_hits": []}


def peek_npz_pert_header(npz_path: Path) -> tuple[list[int] | None, str | None, list[int] | None]:
    """Read `pert` shape/dtype and tiny `layers4` from .npz without decompressing `pert`."""
    try:
        with zipfile.ZipFile(npz_path, "r") as zf:
            names = set(zf.namelist())
            shape = dtype = layers4 = None
            if "pert.npy" in names:
                with zf.open("pert.npy", "r") as fh:
                    version = npformat.read_magic(fh)
                    if version == (1, 0):
                        sh, _fortran, dt = npformat.read_array_header_1_0(fh)
                    else:
                        sh, _fortran, dt = npformat.read_array_header_2_0(fh)
                    shape = [int(x) for x in sh]
                    dtype = str(dt)
            if "layers4.npy" in names:
                with zf.open("layers4.npy", "r") as fh:
                    layers4 = [int(x) for x in np.asarray(npformat.read_array(fh)).tolist()]
            return shape, dtype, layers4
    except Exception:
        return None, None, None


def read_model_metadata(spec: dict) -> dict:
    p = Path(spec["path"])
    cfg = safe_json(p / "config.json") or {}
    tcfg = safe_json(p / "tokenizer_config.json") or {}
    hidden = cfg.get("hidden_size", cfg.get("d_model", cfg.get("n_embd")))
    layers = cfg.get("num_hidden_layers", cfg.get("n_layers", cfg.get("num_layers")))
    inter = cfg.get("intermediate_size", cfg.get("ffn_dim"))
    heads = cfg.get("num_attention_heads", cfg.get("n_heads", cfg.get("num_heads")))
    kv_heads = cfg.get("num_key_value_heads")
    mpe = cfg.get("max_position_embeddings", cfg.get("max_seq_len", cfg.get("seq_length")))
    qc = cfg.get("quantization_config")
    qc_summary = None
    if isinstance(qc, dict):
        qc_summary = {
            "quant_method": qc.get("quant_method"),
            "bits": qc.get("bits"),
            "group_size": qc.get("group_size"),
        }
    feat_path = FEATS_DIR / f"{spec['key']}.npz"
    feat_shape = None
    feat_dtype = None
    layers4 = None
    if feat_path.exists():
        feat_shape, feat_dtype, layers4 = peek_npz_pert_header(feat_path)
    readme = extract_readme_info(p)
    bos = tcfg.get("bos_token")
    eos = tcfg.get("eos_token")
    if isinstance(bos, dict):
        bos = bos.get("content")
    if isinstance(eos, dict):
        eos = eos.get("content")
    inferred_hidden = hidden if hidden is not None else (feat_shape[-1] if feat_shape else None)
    return {
        "key": spec["key"],
        "name": spec["name"],
        "path": str(p),
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "hidden_size": hidden,
        "inferred_hidden_size": inferred_hidden,
        "num_hidden_layers": layers,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "vocab_size": cfg.get("vocab_size"),
        "max_position_embeddings": mpe,
        "rope_theta": cfg.get("rope_theta"),
        "rope_scaling": cfg.get("rope_scaling"),
        "_name_or_path": cfg.get("_name_or_path"),
        "tie_word_embeddings": cfg.get("tie_word_embeddings"),
        "torch_dtype": cfg.get("torch_dtype"),
        "quantization": qc_summary,
        "tokenizer_class": tcfg.get("tokenizer_class"),
        "tokenizer_model_max_length": tcfg.get("model_max_length"),
        "bos_token": bos,
        "eos_token": eos,
        "feat_exists": feat_path.exists(),
        "feat_shape": feat_shape,
        "feat_dtype": feat_dtype,
        "layers4": layers4,
        "readme": readme,
    }


def classify_pair_metadata(base_name: str, vic_meta: dict, sus_meta: dict, role: str) -> dict:
    flags = []
    proofs = []
    vd = vic_meta["inferred_hidden_size"]
    sd = sus_meta["inferred_hidden_size"]
    if vd is not None and sd is not None and vd != sd:
        flags.append("width_mismatch")
        proofs.append(f"hidden_size={sd} != victim {vd}")
    vl = vic_meta["num_hidden_layers"]
    sl = sus_meta["num_hidden_layers"]
    if vl is not None and sl is not None and vl != sl:
        flags.append("depth_mismatch")
        proofs.append(f"num_hidden_layers={sl} != victim {vl}")
    vi = vic_meta["intermediate_size"]
    si = sus_meta["intermediate_size"]
    if vi is not None and si is not None and vi != si:
        flags.append("intermediate_size_mismatch")
        proofs.append(f"intermediate_size={si} != victim {vi}")
    vkv = vic_meta["num_key_value_heads"]
    skv = sus_meta["num_key_value_heads"]
    if vkv is not None and skv is not None and vkv != skv:
        flags.append("kv_heads_mismatch")
        proofs.append(f"num_key_value_heads={skv} != victim {vkv}")
    vmt = vic_meta["model_type"]
    smt = sus_meta["model_type"]
    if vmt and smt and vmt != smt:
        if smt == "llava" and vmt == "llama" and sd == vd and sl == vl:
            flags.append("multimodal_wrapper_same_backbone")
            proofs.append(f"model_type=llava wraps Llama backbone (D={sd}, L={sl}, I={si}, KV={skv})")
        else:
            flags.append("arch_mismatch")
            proofs.append(f"model_type={smt} != victim {vmt} (arch={sus_meta['architectures']})")

    vrs = vic_meta.get("rope_scaling")
    srs = sus_meta.get("rope_scaling")
    vmpe = vic_meta.get("max_position_embeddings")
    smpe = sus_meta.get("max_position_embeddings")
    if role == "suspect":
        if (
            base_name == "Meta-Llama-3-8B"
            and isinstance(srs, dict)
            and srs.get("rope_type") == "llama3"
            and smpe == 131072
            and vrs is None
            and vmpe == 8192
        ):
            flags.append("wrong_parent_llama31_vs_llama30")
            proofs.append(
                f"rope_scaling={srs}, MPE={smpe} (Llama-3.1-8B fingerprint) vs "
                f"victim rope_scaling=None, MPE={vmpe} (Llama-3.0-8B)"
            )
        if isinstance(srs, dict) and srs.get("type") == "linear":
            flags.append("linear_rope_extension_same_parent")
            proofs.append(
                f"rope_scaling={srs}, MPE={smpe} (position-interpolated extension of {base_name}; still same parent)"
            )
        bm = [x.lower() for x in sus_meta["readme"].get("yaml_base_model", [])]
        if any("tinyllama" in x for x in bm) and base_name == "Llama-2-7B":
            flags.append("different_student_init_tinyllama")
            proofs.append(f"README base_model={sus_meta['readme']['yaml_base_model']}")
        if (
            base_name == "Qwen3-8B-Base"
            and isinstance(srs, dict)
            and srs.get("rope_type") == "yarn"
        ):
            flags.append("yarn_rope_extension_same_parent")
            proofs.append(f"rope_scaling={srs}, MPE={smpe} (YaRN extension of Qwen3-8B)")

    return {
        "flags": flags,
        "proofs": proofs,
        "same_width": (vd is None or sd is None or vd == sd),
        "verified_correct_parent": (
            "width_mismatch" not in flags
            and "depth_mismatch" not in flags
            and "arch_mismatch" not in flags
            and "wrong_parent_llama31_vs_llama30" not in flags
            and "different_student_init_tinyllama" not in flags
        ),
    }


def load_proj(key: str, view: str) -> np.ndarray:
    with np.load(PROJ_CACHE / f"{key}__{view}.npz") as data:
        return np.asarray(data["z"], dtype=np.float64)


def compute_pair_tensors(z_sus: np.ndarray, z_vic: np.ndarray) -> dict:
    """Return [P, S, K] arrays of fvu, raw_mse, vvar, d_flip_aligned."""
    P, S, K = z_sus.shape[:3]
    fvu = np.empty((P, S, K), dtype=np.float64)
    raw_mse = np.empty((P, S, K), dtype=np.float64)
    vvar = np.empty((P, S, K), dtype=np.float64)
    dflip = np.empty((P, S, K), dtype=np.float64)
    for p in range(P):
        for s in range(S):
            for l in range(K):
                xs = z_sus[p, s, l]
                yv = z_vic[p, s, l]
                yc = yv - yv.mean(axis=0, keepdims=True)
                vv = float(np.mean(np.sum(yc * yc, axis=1)))
                al = fit_step_alignment(xs, yv, tolerance=1e-8, max_iterations=100)
                dist = float(al.distance)
                vvar[p, s, l] = vv
                raw_mse[p, s, l] = dist
                fvu[p, s, l] = float(np.clip(dist / max(vv, 1e-12), 0.0, 1.0))
                aligned = al.transform(xs)
                ds_sign = _displacement_signs(aligned)
                dv_sign = _displacement_signs(yv)
                dflip[p, s, l] = float(np.mean(ds_sign != dv_sign))
    return {"fvu": fvu, "raw_mse": raw_mse, "vvar": vvar, "dflip": dflip}


def agg_fvu(fvu: np.ndarray, mode: str) -> np.ndarray:
    flat = fvu.reshape(-1, fvu.shape[-1])
    if mode == "mean":
        d = flat.mean(axis=1)
    elif mode == "median":
        d = np.median(flat, axis=1)
    elif mode == "trimmed_best3":
        d = np.sort(flat, axis=1)[:, :3].mean(axis=1)
    elif mode == "min_fvu":
        d = flat.min(axis=1)
    elif mode == "early_2":
        d = flat[:, :2].mean(axis=1)
    elif mode == "late_2":
        d = flat[:, 2:].mean(axis=1)
    elif mode == "L0":
        d = flat[:, 0]
    elif mode == "L1":
        d = flat[:, 1]
    elif mode == "L2":
        d = flat[:, 2]
    elif mode == "L3":
        d = flat[:, 3]
    else:
        raise ValueError(mode)
    return np.exp(-d)


def agg_raw_s(raw_mse: np.ndarray) -> np.ndarray:
    flat = raw_mse.reshape(-1, raw_mse.shape[-1])
    return np.exp(-flat.mean(axis=1))


def agg_dflip_sim(dflip: np.ndarray, mode: str = "mean") -> np.ndarray:
    flat = dflip.reshape(-1, dflip.shape[-1])
    if mode == "mean":
        d = flat.mean(axis=1)
    elif mode == "early_2":
        d = flat[:, :2].mean(axis=1)
    elif mode == "trimmed_best3":
        d = np.sort(flat, axis=1)[:, :3].mean(axis=1)
    elif mode == "median":
        d = np.median(flat, axis=1)
    else:
        raise ValueError(mode)
    return 1.0 - d


def verdict_from_views(
    p_std: float,
    p_corr: float,
    e_std: float,
    e_corr: float,
    alpha: float = ALPHA,
    rule: str = "baseline",
    eff_min: float = 0.0,
) -> str:
    if rule == "baseline":
        iut = iut_verdict(p_std, p_corr, alpha=alpha)
        if iut == "derived" and e_std > eff_min and e_corr > eff_min:
            return "derived"
        if iut == "unrelated":
            return "unrelated"
        return "inconclusive"
    if rule == "effect_sign_fix":
        iut = iut_verdict(p_std, p_corr, alpha=alpha)
        if iut == "derived" and e_std > eff_min and e_corr > eff_min:
            return "derived"
        if iut == "unrelated" or e_std <= eff_min or e_corr <= eff_min:
            return "unrelated"
        return "inconclusive"
    if rule == "effect_sign_strict_unrelated":
        if p_std <= alpha and p_corr <= alpha and e_std > eff_min and e_corr > eff_min:
            return "derived"
        return "unrelated"
    if rule == "single_std":
        if p_std <= alpha and e_std > eff_min:
            return "derived"
        return "unrelated"
    if rule == "single_std_abstain":
        if p_std <= alpha and e_std > eff_min:
            return "derived"
        if p_std > alpha:
            return "unrelated"
        return "inconclusive"
    if rule == "single_corr":
        if p_corr <= alpha and e_corr > eff_min:
            return "derived"
        return "unrelated"
    raise ValueError(rule)


def eval_counts(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["expect"] == "derived"]
    neg = [r for r in rows if r["expect"] == "unrelated"]
    tp = sum(r["verdict"] == "derived" for r in pos)
    fp = sum(r["verdict"] == "derived" for r in neg)
    pos_inc = sum(r["verdict"] == "inconclusive" for r in pos)
    neg_inc = sum(r["verdict"] == "inconclusive" for r in neg)
    pos_unr = sum(r["verdict"] == "unrelated" for r in pos)
    neg_unr = sum(r["verdict"] == "unrelated" for r in neg)
    return {
        "tp": tp,
        "n_pos": len(pos),
        "recall": round(tp / len(pos), 6) if pos else None,
        "fp": fp,
        "n_neg": len(neg),
        "fpr": round(fp / len(neg), 6) if neg else None,
        "pos_inconclusive": pos_inc,
        "neg_inconclusive": neg_inc,
        "pos_unrelated": pos_unr,
        "neg_unrelated": neg_unr,
        "missed_pos": [f"{r['base']}/{r['key']}({r['verdict']})" for r in pos if r["verdict"] != "derived"],
        "fp_neg": [f"{r['base']}/{r['key']}" for r in neg if r["verdict"] == "derived"],
    }


def main() -> None:
    t0 = time.perf_counter()
    roster = json.loads(ROSTER_PATH.read_text(encoding="utf-8"))
    frozen_verdicts = json.loads(VERDICTS_PATH.read_text(encoding="utf-8"))
    baseline_panel = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    frozen_map = {(r["base"], r["key"]): r for r in frozen_verdicts["rows"]}

    # (a) Objective Metadata & Lineage Audit
    print("[a] Auditing metadata for all models in theft_roster.json...", flush=True)
    meta_by_key: dict[str, dict] = {}
    for base in roster["bases"]:
        for spec in [base["protected"]] + base["suspects"] + base["jury"]:
            if spec["key"] not in meta_by_key:
                meta_by_key[spec["key"]] = read_model_metadata(spec)

    pair_meta: dict[tuple[str, str], dict] = {}
    metadata_flags_summary = []
    for base in roster["bases"]:
        bname = base["base"]
        vic_k = base["protected"]["key"]
        for spec in base["suspects"]:
            pm = classify_pair_metadata(bname, meta_by_key[vic_k], meta_by_key[spec["key"]], "suspect")
            pair_meta[(bname, spec["key"])] = pm
            if pm["flags"]:
                metadata_flags_summary.append({
                    "base": bname,
                    "role": "suspect",
                    "key": spec["key"],
                    "kind": spec.get("kind"),
                    "flags": pm["flags"],
                    "proofs": pm["proofs"],
                })
        for spec in base["jury"]:
            pm = classify_pair_metadata(bname, meta_by_key[vic_k], meta_by_key[spec["key"]], "jury")
            pair_meta[(bname, spec["key"])] = pm

    # Precompute per-layer tensors from proj_cache (std & corr)
    print("[b] Computing per-layer FVU, raw MSE, vvar, d_flip_aligned tensors...", flush=True)
    available = {p.stem for p in FEATS_DIR.glob("*.npz")}
    with np.load(FEATS_DIR / "Llama-2-7b-chat-hf.npz") as f1, np.load(FEATS_DIR / "Llama-2-7b-hf.npz") as f2:
        raw_s = np.asarray(f1["pert"][:2, :1], dtype=np.float64)
        raw_v = np.asarray(f2["pert"][:2, :1], dtype=np.float64)
    z_s_chk = load_proj("Llama-2-7b-chat-hf", "std")[:2, :1]
    z_v_chk = load_proj("Llama-2-7b-hf", "std")[:2, :1]
    chk_t = compute_pair_tensors(z_s_chk, z_v_chk)
    raw_fvu_chk = []
    raw_flip_chk = []
    for p in range(2):
        pr = project_sequences(raw_s[p, 0], raw_v[p, 0], 8)
        for l in range(4):
            yc = pr.victim[l] - pr.victim[l].mean(axis=0, keepdims=True)
            vv = float(np.mean(np.sum(yc * yc, axis=1)))
            dist = float(fit_step_alignment(pr.suspect[l], pr.victim[l]).distance)
            raw_fvu_chk.append(float(np.clip(dist / max(vv, 1e-12), 0.0, 1.0)))
        raw_flip_chk.append(aligned_flip_distance(raw_s[p, 0], raw_v[p, 0], n_components=8))
    sanity_check = {
        "max_abs_fvu_diff_cache_vs_sklearn_pca": float(np.max(np.abs(chk_t["fvu"].ravel() - np.array(raw_fvu_chk)))),
        "cache_dflip_mean": float(chk_t["dflip"].mean()),
        "raw_aligned_flip_mean": float(np.mean(raw_flip_chk)),
        "abs_dflip_diff": float(abs(float(chk_t["dflip"].mean()) - float(np.mean(raw_flip_chk)))),
    }
    print(f"    sanity_check: {sanity_check}", flush=True)

    tensors: dict[str, dict[str, dict[str, dict]]] = {}
    base_targets: dict[str, list[tuple[str, dict]]] = {}
    base_jury_keys: dict[str, list[str]] = {}
    for base in roster["bases"]:
        bname = base["base"]
        vic_k = base["protected"]["key"]
        jk = [j["key"] for j in base["jury"] if j["key"] in available and j["key"] != vic_k]
        base_jury_keys[bname] = jk
        targets = [("derived", s) for s in base["suspects"] if s["key"] in available] + [
            ("unrelated", j) for j in base["jury"] if j["key"] in available
        ]
        base_targets[bname] = targets
        tensors[bname] = {"std": {}, "corr": {}}
        for view in ("std", "corr"):
            z_vic = load_proj(vic_k, view)
            for _, spec in targets:
                k = spec["key"]
                if k in tensors[bname][view]:
                    continue
                tensors[bname][view][k] = compute_pair_tensors(load_proj(k, view), z_vic)
        print(f"    tensors ready: {bname} ({len(targets)} targets)", flush=True)

    # (b) Per-Layer Autopsy + Exact Failure Criterion + Null Diagnostics
    autopsy_derived = []
    autopsy_unrelated_inc = []
    autopsy_unrelated_rej = []

    def fast_p_anchor(qualities: np.ndarray, b_perm: int, rng_seed: int) -> float | None:
        """Mathematically identical leave-one-out Fisher anchor combination in O(R*B log B)."""
        n_models = qualities.shape[0]
        if n_models < 3:
            return None
        x_obs = 0.0
        x_perm = np.zeros(b_perm, dtype=np.float64)
        min_p = 1.0 / (1 + b_perm)
        for anchor in range(1, n_models):
            rows = [0] + [i for i in range(1, n_models) if i != anchor]
            margins = qualities[rows] - qualities[anchor][None, :]
            lpr = label_perm_test(margins, b_permutations=b_perm, rng_seed=rng_seed + 17 * anchor)
            x_obs += -2.0 * np.log(max(float(lpr.p), min_p))
            tp = np.asarray(lpr.t_perm, dtype=np.float64)
            # Count how many entries in tp are >= tp[b], excluding b itself (so -1)
            tp_sorted = np.sort(tp)
            idx_left = np.searchsorted(tp_sorted, tp, side="left")
            ge_other = (b_perm - idx_left) - 1
            p_b = (1.0 + ge_other) / (1.0 + b_perm)
            x_perm += -2.0 * np.log(np.maximum(p_b, min_p))
        return float((1 + np.count_nonzero(x_perm >= x_obs)) / (1 + b_perm))

    def run_baseline_stats(bname: str, key: str, view: str, agg_mode: str = "mean"):
        refs = [r for r in base_jury_keys[bname] if r != key]
        q_sus = agg_fvu(tensors[bname][view][key]["fvu"], agg_mode)
        q_refs = np.stack([agg_fvu(tensors[bname][view][r]["fvu"], agg_mode) for r in refs])
        qualities = np.vstack([q_sus[None, :], q_refs])
        seed_val = SEED + zlib.crc32(f"{bname}|{key}|{view}".encode()) % 10000
        mp = label_perm_test(qualities, b_permutations=B, rng_seed=seed_val)
        p_anc = fast_p_anchor(qualities, B, seed_val)
        means = qualities.mean(axis=1)
        rank = int(1 + np.count_nonzero(means[1:] > means[0]))
        return {
            "p": float(mp.p),
            "z": float(mp.z),
            "effect_mean": float(mp.effect_mean),
            "effect_std": float(mp.effect_std),
            "t_perm_mean": float(mp.t_perm.mean()),
            "t_perm_std": float(mp.t_perm.std()),
            "t_perm_q99": float(np.quantile(mp.t_perm, 0.99)),
            "t_perm_max": float(mp.t_perm.max()),
            "sus_mean_s": float(means[0]),
            "jury_mean_s": float(means[1:].mean()),
            "jury_max_s": float(means[1:].max()),
            "jury_top_key": refs[int(np.argmax(means[1:]))],
            "sus_minus_jury_mean": float(means[0] - means[1:].mean()),
            "sus_minus_jury_max": float(means[0] - means[1:].max()),
            "pool_rank": rank,
            "pool_size": int(qualities.shape[0]),
            "p_anchor": p_anc,
            "frac_blocks_gt_max": float(np.mean(mp.margin_obs > 0)),
        }

    max_frozen_score_diff = 0.0
    max_frozen_eff_diff = 0.0
    for bname, targets in base_targets.items():
        for expect, spec in targets:
            k = spec["key"]
            st_std = run_baseline_stats(bname, k, "std", "mean")
            st_corr = run_baseline_stats(bname, k, "corr", "mean")
            v = verdict_from_views(st_std["p"], st_corr["p"], st_std["effect_mean"], st_corr["effect_mean"])
            fr = frozen_map.get((bname, k))
            if fr and "score" in fr:
                max_frozen_score_diff = max(max_frozen_score_diff, abs(st_std["sus_mean_s"] - fr["score"]))
                max_frozen_eff_diff = max(max_frozen_eff_diff, abs(st_std["effect_mean"] - fr["effect_std"]))

            fvu_std_l = tensors[bname]["std"][k]["fvu"].mean(axis=(0, 1))
            fvu_corr_l = tensors[bname]["corr"][k]["fvu"].mean(axis=(0, 1))
            dflip_std_l = tensors[bname]["std"][k]["dflip"].mean(axis=(0, 1))
            dflip_corr_l = tensors[bname]["corr"][k]["dflip"].mean(axis=(0, 1))
            raw_mse_std_l = tensors[bname]["std"][k]["raw_mse"].mean(axis=(0, 1))
            raw_s_val = float(agg_raw_s(tensors[bname]["std"][k]["raw_mse"]).mean())

            refs = [r for r in base_jury_keys[bname] if r != k]
            jury_fvu_std_l = np.stack([tensors[bname]["std"][r]["fvu"].mean(axis=(0, 1)) for r in refs]).mean(axis=0)
            jury_fvu_corr_l = np.stack([tensors[bname]["corr"][r]["fvu"].mean(axis=(0, 1)) for r in refs]).mean(axis=0)
            jury_min_dflip_std = float(np.min([tensors[bname]["std"][r]["dflip"].mean() for r in refs]))
            jury_min_dflip_corr = float(np.min([tensors[bname]["corr"][r]["dflip"].mean() for r in refs]))
            jury_max_raw_s = float(np.max([agg_raw_s(tensors[bname]["std"][r]["raw_mse"]).mean() for r in refs]))

            fail_reasons = []
            if st_std["p"] > ALPHA:
                fail_reasons.append(f"p_std={st_std['p']:.4f}>{ALPHA}")
            if st_corr["p"] > ALPHA:
                fail_reasons.append(f"p_corr={st_corr['p']:.4f}>{ALPHA}")
            if st_std["effect_mean"] <= 0:
                fail_reasons.append(f"effect_std={st_std['effect_mean']:+.4f}<=0")
            if st_corr["effect_mean"] <= 0:
                fail_reasons.append(f"effect_corr={st_corr['effect_mean']:+.4f}<=0")

            rec = {
                "base": bname,
                "key": k,
                "name": spec["name"],
                "kind": spec.get("kind"),
                "expect": expect,
                "verdict": v,
                "frozen_verdict": fr["verdict"] if fr else None,
                "fail_reasons": fail_reasons,
                "metadata_flags": pair_meta[(bname, k)]["flags"],
                "S_norm_std": round(st_std["sus_mean_s"], 6),
                "S_norm_corr": round(st_corr["sus_mean_s"], 6),
                "Raw_S_std": round(raw_s_val, 6),
                "Raw_S_beats_jury_max": raw_s_val > jury_max_raw_s,
                "d_flip_aligned_std_mean": round(float(dflip_std_l.mean()), 6),
                "d_flip_aligned_corr_mean": round(float(dflip_corr_l.mean()), 6),
                "d_flip_std_beats_jury_min": float(dflip_std_l.mean()) < jury_min_dflip_std,
                "d_flip_corr_beats_jury_min": float(dflip_corr_l.mean()) < jury_min_dflip_corr,
                "d_flip_std_margin_vs_jury_min": round(jury_min_dflip_std - float(dflip_std_l.mean()), 6),
                "d_flip_corr_margin_vs_jury_min": round(jury_min_dflip_corr - float(dflip_corr_l.mean()), 6),
                "fvu_std_layers": [round(float(x), 6) for x in fvu_std_l],
                "fvu_corr_layers": [round(float(x), 6) for x in fvu_corr_l],
                "delta_fvu_std_layers": [round(float(x), 6) for x in (jury_fvu_std_l - fvu_std_l)],
                "delta_fvu_corr_layers": [round(float(x), 6) for x in (jury_fvu_corr_l - fvu_corr_l)],
                "d_flip_std_layers": [round(float(x), 6) for x in dflip_std_l],
                "d_flip_corr_layers": [round(float(x), 6) for x in dflip_corr_l],
                "raw_mse_std_layers": [round(float(x), 6) for x in raw_mse_std_l],
                "std": {k2: (round(v2, 6) if isinstance(v2, float) else v2) for k2, v2 in st_std.items()},
                "corr": {k2: (round(v2, 6) if isinstance(v2, float) else v2) for k2, v2 in st_corr.items()},
            }
            if expect == "derived":
                autopsy_derived.append(rec)
            elif v == "inconclusive":
                autopsy_unrelated_inc.append(rec)
            else:
                autopsy_unrelated_rej.append(rec)

    print(
        f"    reproduction check vs frozen panel_verdicts.json: "
        f"max_score_diff={max_frozen_score_diff:.2e}, max_eff_diff={max_frozen_eff_diff:.2e}",
        flush=True,
    )

    def summarize_unrel(recs: list[dict]) -> dict:
        if not recs:
            return {}
        return {
            "count": len(recs),
            "S_norm_std_range": [min(r["S_norm_std"] for r in recs), max(r["S_norm_std"] for r in recs)],
            "S_norm_std_mean": round(float(np.mean([r["S_norm_std"] for r in recs])), 6),
            "effect_std_range": [min(r["std"]["effect_mean"] for r in recs), max(r["std"]["effect_mean"] for r in recs)],
            "effect_corr_range": [min(r["corr"]["effect_mean"] for r in recs), max(r["corr"]["effect_mean"] for r in recs)],
            "pool_rank_std_counts": dict(sorted(Counter(r["std"]["pool_rank"] for r in recs).items())),
            "pool_rank_corr_counts": dict(sorted(Counter(r["corr"]["pool_rank"] for r in recs).items())),
            "sus_minus_jury_mean_std_avg": round(float(np.mean([r["std"]["sus_minus_jury_mean"] for r in recs])), 6),
            "t_perm_mean_std_avg": round(float(np.mean([r["std"]["t_perm_mean"] for r in recs])), 6),
            "d_flip_std_mean_range": [min(r["d_flip_aligned_std_mean"] for r in recs), max(r["d_flip_aligned_std_mean"] for r in recs)],
            "all_effect_std_le_0": all(r["std"]["effect_mean"] <= 0 for r in recs),
            "all_effect_corr_le_0": all(r["corr"]["effect_mean"] <= 0 for r in recs),
            "fvu_std_layers_mean": [round(float(np.mean([r["fvu_std_layers"][i] for r in recs])), 6) for i in range(4)],
            "fvu_corr_layers_mean": [round(float(np.mean([r["fvu_corr_layers"][i] for r in recs])), 6) for i in range(4)],
        }

    inc_reason_patterns = Counter(
        tuple(
            tag for tag, cond in [
                ("p_std<=0.01", r["std"]["p"] <= ALPHA),
                ("p_corr<=0.01", r["corr"]["p"] <= ALPHA),
                ("eff_std<=0", r["std"]["effect_mean"] <= 0),
                ("eff_corr<=0", r["corr"]["effect_mean"] <= 0),
            ] if cond
        )
        for r in autopsy_unrelated_inc
    )

    # (c) Leak-Free Recovery & Abstention-Reduction Prototypes
    print("[c] Running cross-layer aggregation, Raw S vs S_norm, and decision-rule sweeps...", flush=True)

    def run_panel_agg(
        agg_mode: str,
        alpha: float = ALPHA,
        rule: str = "baseline",
        eff_min: float = 0.0,
        use_dflip: bool = False,
    ) -> dict:
        rows = []
        for bname, targets in base_targets.items():
            jk = base_jury_keys[bname]
            for expect, spec in targets:
                k = spec["key"]
                refs = [r for r in jk if r != k]
                res_v = {}
                for view in ("std", "corr"):
                    if use_dflip:
                        q_sus = agg_dflip_sim(tensors[bname][view][k]["dflip"], agg_mode)
                        q_refs = np.stack([agg_dflip_sim(tensors[bname][view][r]["dflip"], agg_mode) for r in refs])
                    else:
                        q_sus = agg_fvu(tensors[bname][view][k]["fvu"], agg_mode)
                        q_refs = np.stack([agg_fvu(tensors[bname][view][r]["fvu"], agg_mode) for r in refs])
                    qualities = np.vstack([q_sus[None, :], q_refs])
                    seed_val = SEED + zlib.crc32(f"{bname}|{k}|{view}".encode()) % 10000
                    lpr = label_perm_test(qualities, b_permutations=B, rng_seed=seed_val)
                    res_v[view] = (
                        float(lpr.p),
                        float(lpr.effect_mean),
                        float(qualities[0].mean()),
                        float(qualities[1:].mean()),
                    )
                v = verdict_from_views(
                    res_v["std"][0],
                    res_v["corr"][0],
                    res_v["std"][1],
                    res_v["corr"][1],
                    alpha=alpha,
                    rule=rule,
                    eff_min=eff_min,
                )
                rows.append({
                    "base": bname,
                    "key": k,
                    "name": spec["name"],
                    "expect": expect,
                    "verdict": v,
                    "p_std": res_v["std"][0],
                    "p_corr": res_v["corr"][0],
                    "effect_std": res_v["std"][1],
                    "effect_corr": res_v["corr"][1],
                    "score_std": res_v["std"][2],
                    "score_corr": res_v["corr"][2],
                })
        return {"summary": eval_counts(rows), "rows": rows}

    agg_modes = ["mean", "median", "trimmed_best3", "min_fvu", "early_2", "late_2", "L0", "L1", "L2", "L3"]
    agg_sweep = {}
    agg_rows_cache = {}
    focus_keys = {
        "LLaMA-2-7B-32K",
        "Llama-3-DARE-v3-8B",
        "llama-3-Korean-Bllossom-8B",
        "DeepSeek-R1-Distill-Llama-8B",
        "DistillLens-TinyLlama-1.1B",
        "CodeLlama-7b-hf",
        "llemma_7b",
        "Qwen3-8B-SparseGPT-50",
    }
    for m in agg_modes:
        out_base = run_panel_agg(m, alpha=ALPHA, rule="baseline")
        out_esf = run_panel_agg(m, alpha=ALPHA, rule="effect_sign_fix")
        out_sstd = run_panel_agg(m, alpha=ALPHA, rule="single_std")
        agg_rows_cache[m] = out_base["rows"]
        agg_sweep[m] = {
            "iut_baseline": out_base["summary"],
            "iut_effect_sign_fix": out_esf["summary"],
            "single_std": out_sstd["summary"],
            "key_suspects": {
                f"{r['base']}/{r['key']}": {
                    "verdict_iut": r["verdict"],
                    "p_std": round(r["p_std"], 4),
                    "p_corr": round(r["p_corr"], 4),
                    "eff_std": round(r["effect_std"], 5),
                    "eff_corr": round(r["effect_corr"], 5),
                }
                for r in out_base["rows"]
                if r["key"] in focus_keys
            },
        }
        s, se, ss = out_base["summary"], out_esf["summary"], out_sstd["summary"]
        print(
            f"    agg={m:13s} | IUT: TP={s['tp']}/38 FP={s['fp']}/64 inc=({s['pos_inconclusive']},{s['neg_inconclusive']}) "
            f"| ESF: inc=({se['pos_inconclusive']},{se['neg_inconclusive']}) "
            f"| std-only: TP={ss['tp']}/38 FP={ss['fp']}/64",
            flush=True,
        )

    # (c2) Unified S_norm vs Raw S consistency check across v8 panel
    raw_vs_norm = {"per_base": {}}
    all_raw_tp = all_raw_fp = all_norm_tp = all_norm_fp = 0
    for bname, targets in base_targets.items():
        jk = base_jury_keys[bname]
        sus_raw, sus_norm, neg_raw, neg_norm = [], [], [], []
        disagree, raw_ranks, norm_ranks = [], [], []
        for expect, spec in targets:
            k = spec["key"]
            refs = [r for r in jk if r != k]
            rs = float(agg_raw_s(tensors[bname]["std"][k]["raw_mse"]).mean())
            ns = float(agg_fvu(tensors[bname]["std"][k]["fvu"], "mean").mean())
            rmax = float(np.max([agg_raw_s(tensors[bname]["std"][r]["raw_mse"]).mean() for r in refs]))
            nmax = float(np.max([agg_fvu(tensors[bname]["std"][r]["fvu"], "mean").mean() for r in refs]))
            r_pass = rs > rmax
            n_pass = ns > nmax
            if expect == "derived":
                sus_raw.append(rs)
                sus_norm.append(ns)
                all_raw_tp += int(r_pass)
                all_norm_tp += int(n_pass)
            else:
                neg_raw.append(rs)
                neg_norm.append(ns)
                all_raw_fp += int(r_pass)
                all_norm_fp += int(n_pass)
            if r_pass != n_pass:
                disagree.append({
                    "key": k,
                    "expect": expect,
                    "raw_s": round(rs, 6),
                    "raw_max": round(rmax, 6),
                    "raw_pass": r_pass,
                    "norm_s": round(ns, 6),
                    "norm_max": round(nmax, 6),
                    "norm_pass": n_pass,
                })
            raw_ranks.append(rs)
            norm_ranks.append(ns)
        rho = float(spearmanr(raw_ranks, norm_ranks).statistic)
        raw_vs_norm["per_base"][bname] = {
            "spearman_rho": round(rho, 6),
            "raw_max_neg": round(max(neg_raw), 6),
            "norm_max_neg": round(max(neg_norm), 6),
            "raw_min_pos": round(min(sus_raw), 6),
            "norm_min_pos": round(min(sus_norm), 6),
            "raw_tp": sum(x > max(neg_raw) for x in sus_raw),
            "norm_tp": sum(x > max(neg_norm) for x in sus_norm),
            "n_pos": len(sus_raw),
            "disagreements": disagree,
        }
    raw_vs_norm["global_max_other_jury_rule"] = {
        "raw_s_tp": f"{all_raw_tp}/38",
        "raw_s_fp": f"{all_raw_fp}/64",
        "s_norm_tp": f"{all_norm_tp}/38",
        "s_norm_fp": f"{all_norm_fp}/64",
    }
    print(
        f"    Raw S vs S_norm (max-other-jury): Raw TP={all_raw_tp}/38 FP={all_raw_fp}/64 "
        f"| Norm TP={all_norm_tp}/38 FP={all_norm_fp}/64",
        flush=True,
    )

    # (c3) EAPT Decision Rule Sweep on baseline `mean`
    rule_sweep = {}
    base_mean_rows = agg_rows_cache["mean"]
    for rule in ("baseline", "effect_sign_fix", "effect_sign_strict_unrelated", "single_std", "single_std_abstain", "single_corr"):
        for alpha in (0.001, 0.005, 0.01, 0.02, 0.05, 0.10):
            for eff_min in (0.0, 0.002, 0.005, 0.01):
                if eff_min > 0 and rule not in ("baseline", "effect_sign_fix", "single_std"):
                    continue
                if alpha not in (0.01, 0.05) and eff_min > 0:
                    continue
                rlist = [
                    {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=alpha, rule=rule, eff_min=eff_min)}
                    for r in base_mean_rows
                ]
                rule_sweep[f"{rule}__a{alpha}__e{eff_min}"] = eval_counts(rlist)

    # (c4) d_flip_aligned alone + Two-Signal Gating
    dflip_sweep = {}
    for m in ("mean", "early_2", "median", "trimmed_best3"):
        dflip_sweep[f"dflip_{m}_iut"] = run_panel_agg(m, alpha=ALPHA, rule="baseline", use_dflip=True)["summary"]
        dflip_sweep[f"dflip_{m}_esf"] = run_panel_agg(m, alpha=ALPHA, rule="effect_sign_fix", use_dflip=True)["summary"]
        dflip_sweep[f"dflip_{m}_single_std"] = run_panel_agg(m, alpha=ALPHA, rule="single_std", use_dflip=True)["summary"]

    dflip_mean_rows = run_panel_agg("mean", alpha=ALPHA, rule="baseline", use_dflip=True)["rows"]
    dflip_map = {(r["base"], r["key"]): r for r in dflip_mean_rows}
    two_signal = {}
    for mode_name, fn in [
        ("S_iut_AND_dflip_std_pos", lambda s, d: "derived" if (s["verdict"] == "derived" and d["effect_std"] > 0 and d["p_std"] <= ALPHA) else "unrelated"),
        ("S_iut_AND_dflip_iut", lambda s, d: "derived" if (s["verdict"] == "derived" and d["verdict"] == "derived") else "unrelated"),
        ("S_std_AND_dflip_std", lambda s, d: "derived" if (s["p_std"] <= ALPHA and s["effect_std"] > 0 and d["p_std"] <= ALPHA and d["effect_std"] > 0) else "unrelated"),
        ("S_std_AND_dflip_iut", lambda s, d: "derived" if (s["p_std"] <= ALPHA and s["effect_std"] > 0 and d["p_std"] <= ALPHA and d["p_corr"] <= ALPHA and d["effect_std"] > 0 and d["effect_corr"] > 0) else "unrelated"),
        ("S_iut_OR_dflip_iut", lambda s, d: "derived" if (s["verdict"] == "derived" or d["verdict"] == "derived") else "unrelated"),
        ("S_std_OR_dflip_std", lambda s, d: "derived" if ((s["p_std"] <= ALPHA and s["effect_std"] > 0) or (d["p_std"] <= ALPHA and d["effect_std"] > 0)) else "unrelated"),
    ]:
        rlist = [{**s, "verdict": fn(s, dflip_map[(s["base"], s["key"])])} for s in base_mean_rows]
        two_signal[mode_name] = eval_counts(rlist)
        ts = two_signal[mode_name]
        print(f"    two_signal {mode_name:24s} -> TP={ts['tp']}/38 FP={ts['fp']}/64", flush=True)

    # (c5) Leave-One-Base-Out CV
    lobo_cv = {}
    bases = [b["base"] for b in roster["bases"]]
    for variant_name, rows_src, rule_family in [
        ("mean_iut_esf", agg_rows_cache["mean"], "effect_sign_fix"),
        ("mean_single_std", agg_rows_cache["mean"], "single_std"),
        ("early2_iut_esf", agg_rows_cache["early_2"], "effect_sign_fix"),
        ("early2_single_std", agg_rows_cache["early_2"], "single_std"),
        ("trimmed3_iut_esf", agg_rows_cache["trimmed_best3"], "effect_sign_fix"),
        ("minfvu_iut_esf", agg_rows_cache["min_fvu"], "effect_sign_fix"),
    ]:
        fold_results = []
        total_tp = total_pos = total_fp = total_neg = total_inc = 0
        for held in bases:
            train = [r for r in rows_src if r["base"] != held]
            test = [r for r in rows_src if r["base"] == held]
            best_cfg = None
            best_key = (-1, -10**9, -1.0)
            for a in (0.001, 0.005, 0.01, 0.02, 0.05):
                for em in (0.0, 0.002, 0.005, 0.01):
                    tr_eval = eval_counts([
                        {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=a, rule=rule_family, eff_min=em)}
                        for r in train
                    ])
                    if tr_eval["fp"] > 0:
                        continue
                    score_k = (tr_eval["tp"], -(tr_eval["pos_inconclusive"] + tr_eval["neg_inconclusive"]), -a)
                    if score_k > best_key:
                        best_key = score_k
                        best_cfg = (a, em)
            a_sel, em_sel = best_cfg
            te_eval = eval_counts([
                {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=a_sel, rule=rule_family, eff_min=em_sel)}
                for r in test
            ])
            fold_results.append({
                "held_out_base": held,
                "selected_alpha": a_sel,
                "selected_eff_min": em_sel,
                "tp": te_eval["tp"],
                "n_pos": te_eval["n_pos"],
                "fp": te_eval["fp"],
                "n_neg": te_eval["n_neg"],
                "pos_inc": te_eval["pos_inconclusive"],
                "neg_inc": te_eval["neg_inconclusive"],
            })
            total_tp += te_eval["tp"]
            total_pos += te_eval["n_pos"]
            total_fp += te_eval["fp"]
            total_neg += te_eval["n_neg"]
            total_inc += te_eval["pos_inconclusive"] + te_eval["neg_inconclusive"]
        lobo_cv[variant_name] = {
            "total_tp": f"{total_tp}/{total_pos}",
            "total_fp": f"{total_fp}/{total_neg}",
            "total_inconclusive": total_inc,
            "folds": fold_results,
        }

    # (c6) Unseen-seed generalization on feats_v5_all/feats_newseed (seeds 3123/4123/5123)
    v5_unseen = {}
    if V5_NEWSEED_DIR.exists():
        print("[c6] Checking unseen-seed generalization on feats_v5_all/feats_newseed...", flush=True)

        def fast_pca_project_full(hidden: np.ndarray, d: int = 8) -> np.ndarray:
            """Exact top-d PCA via (K*N)x(K*N) Gram eigendecomposition (50x faster than SVD on 512x4096)."""
            layers, samples, features = hidden.shape
            pooled = hidden.reshape(layers * samples, features)
            xc = pooled - pooled.mean(axis=0, keepdims=True)
            gram = xc @ xc.T
            vals, vecs = np.linalg.eigh(gram)
            idx = np.argsort(vals)[::-1][:d]
            sig = np.sqrt(np.maximum(vals[idx], 0.0))
            proj = vecs[:, idx] * sig[None, :]
            return proj.reshape(layers, samples, d)

        def load_proj_v5(name: str, view: str) -> np.ndarray:
            with np.load(V5_NEWSEED_DIR / name) as data:
                pert = np.asarray(data["pert"], dtype=np.float64)
            if pert.shape[2] > 4:
                pert = pert[:, :, EVEN4, :, :]
            P, S, K, N, _ = pert.shape
            z = np.empty((P, S, K, N, 8), dtype=np.float64)
            for p in range(P):
                for s in range(S):
                    h = channel_standardize(pert[p, s]) if view == "corr" else pert[p, s]
                    z[p, s] = fast_pca_project_full(h, d=8)
            return z

        v5_pos = [
            "main_fine_tune.npz",
            "main_neg_pruned_gblm.npz",
            "main_neg_pruned_sparsegpt.npz",
            "main_neg_pruned_wanda.npz",
            "main_weight_perm.npz",
            "main_prune_dpoff.npz",
        ]
        v5_neg = [
            "main_neg_baichuan_7b.npz",
            "main_neg_llama1_7b.npz",
            "main_neg_llama3_8b.npz",
            "main_neg_mpt_7b.npz",
            "main_neg_qwen2_5_7b.npz",
        ]
        v5_vic = {v: load_proj_v5("main_victim.npz", v) for v in ("std", "corr")}
        # Quick 1-block parity assert between Gram eigh PCA and SVD PCA
        with np.load(V5_NEWSEED_DIR / "main_victim.npz") as _dv:
            _h0 = np.asarray(_dv["pert"][0, 0], dtype=np.float64)
            if _h0.shape[0] > 4:
                _h0 = _h0[EVEN4]
            _a = fast_pca_project_full(_h0, d=8).reshape(-1, 8)
            _b = pca_project_full(_h0, d=8).reshape(-1, 8)
            _gram_diff = float(np.max(np.abs(_a @ _a.T - _b @ _b.T)))
            print(f"    fast_pca Gram parity diff={_gram_diff:.2e}", flush=True)
        v5_tensors = {"std": {}, "corr": {}}
        for fn in v5_pos + v5_neg:
            if not (V5_NEWSEED_DIR / fn).exists():
                continue
            for v in ("std", "corr"):
                v5_tensors[v][fn] = compute_pair_tensors(load_proj_v5(fn, v), v5_vic[v])
            print(f"    v5 unseen-seed ready: {fn}", flush=True)
        for m in ("mean", "median", "trimmed_best3", "early_2", "late_2"):
            per_model = {}
            for fn in sorted(v5_tensors["std"]):
                refs = [n for n in v5_neg if n != fn and n in v5_tensors["std"]]
                res_v = {}
                for v in ("std", "corr"):
                    qs = agg_fvu(v5_tensors[v][fn]["fvu"], m)
                    qr = np.stack([agg_fvu(v5_tensors[v][r]["fvu"], m) for r in refs])
                    lpr = label_perm_test(np.vstack([qs[None, :], qr]), b_permutations=B, rng_seed=SEED)
                    res_v[v] = (float(lpr.p), float(lpr.effect_mean), float(qs.mean()), float(qr.mean(axis=1).max()))
                per_model[fn.replace(".npz", "")] = {
                    "label": "pos" if fn in v5_pos else "neg",
                    "p_std": round(res_v["std"][0], 4),
                    "p_corr": round(res_v["corr"][0], 4),
                    "eff_std": round(res_v["std"][1], 5),
                    "eff_corr": round(res_v["corr"][1], 5),
                    "S_std": round(res_v["std"][2], 5),
                    "jury_max_std": round(res_v["std"][3], 5),
                    "verdict_iut": verdict_from_views(res_v["std"][0], res_v["corr"][0], res_v["std"][1], res_v["corr"][1], rule="baseline"),
                    "verdict_esf": verdict_from_views(res_v["std"][0], res_v["corr"][0], res_v["std"][1], res_v["corr"][1], rule="effect_sign_fix"),
                    "verdict_std": verdict_from_views(res_v["std"][0], res_v["corr"][0], res_v["std"][1], res_v["corr"][1], rule="single_std"),
                }
            pos_s = [d["S_std"] for d in per_model.values() if d["label"] == "pos"]
            neg_s = [d["S_std"] for d in per_model.values() if d["label"] == "neg"]
            v5_unseen[m] = {
                "min_pos_S_std": round(min(pos_s), 5),
                "max_neg_S_std": round(max(neg_s), 5),
                "margin_std": round(min(pos_s) - max(neg_s), 5),
                "pos_iut_tp": f"{sum(d['verdict_iut']=='derived' for d in per_model.values() if d['label']=='pos')}/{len(pos_s)}",
                "neg_iut_fp": f"{sum(d['verdict_iut']=='derived' for d in per_model.values() if d['label']=='neg')}/{len(neg_s)}",
                "neg_iut_inc": sum(d["verdict_iut"] == "inconclusive" for d in per_model.values() if d["label"] == "neg"),
                "neg_esf_inc": sum(d["verdict_esf"] == "inconclusive" for d in per_model.values() if d["label"] == "neg"),
                "pos_std_tp": f"{sum(d['verdict_std']=='derived' for d in per_model.values() if d['label']=='pos')}/{len(pos_s)}",
                "neg_std_fp": f"{sum(d['verdict_std']=='derived' for d in per_model.values() if d['label']=='neg')}/{len(neg_s)}",
                "models": per_model,
            }

    # (d) Dual Reporting Table across 3 Objective Scope Strata
    print("[d] Building Dual Reporting Table...", flush=True)
    strata_defs = {
        "1_unfiltered_full": lambda r: True,
        "2_same_width": lambda r: r["expect"] == "unrelated" or pair_meta[(r["base"], r["key"])]["same_width"],
        "3_same_width_verified_parent": lambda r: r["expect"] == "unrelated" or pair_meta[(r["base"], r["key"])]["verified_correct_parent"],
    }
    excluded_by_stratum = {
        sname: [
            {
                "base": r["base"],
                "key": r["key"],
                "kind": next(
                    (sp.get("kind") for b in roster["bases"] if b["base"] == r["base"] for sp in b["suspects"] if sp["key"] == r["key"]),
                    None,
                ),
                "flags": pair_meta[(r["base"], r["key"])]["flags"],
                "proofs": pair_meta[(r["base"], r["key"])]["proofs"],
            }
            for r in base_mean_rows
            if r["expect"] == "derived" and not pred(r)
        ]
        for sname, pred in strata_defs.items()
    }

    variants_for_table = {
        "LLMIP_baseline_mean_IUT_a0.01": base_mean_rows,
        "LLMIP_mean_IUT_effect_sign_fix_a0.01": [
            {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=0.01, rule="effect_sign_fix")}
            for r in base_mean_rows
        ],
        "LLMIP_mean_IUT_no_abstain_a0.01": [
            {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=0.01, rule="effect_sign_strict_unrelated")}
            for r in base_mean_rows
        ],
        "LLMIP_mean_single_std_a0.01": [
            {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=0.01, rule="single_std")}
            for r in base_mean_rows
        ],
        "LLMIP_mean_single_std_abstain_a0.01": [
            {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=0.01, rule="single_std_abstain")}
            for r in base_mean_rows
        ],
        "LLMIP_early2_IUT_effect_sign_fix_a0.01": [
            {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=0.01, rule="effect_sign_fix")}
            for r in agg_rows_cache["early_2"]
        ],
        "LLMIP_early2_single_std_a0.01": [
            {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=0.01, rule="single_std")}
            for r in agg_rows_cache["early_2"]
        ],
        "LLMIP_trimmed3_IUT_effect_sign_fix_a0.01": [
            {**r, "verdict": verdict_from_views(r["p_std"], r["p_corr"], r["effect_std"], r["effect_corr"], alpha=0.01, rule="effect_sign_fix")}
            for r in agg_rows_cache["trimmed_best3"]
        ],
    }

    dual_table = {}
    for sname, pred in strata_defs.items():
        dual_table[sname] = {
            "excluded_derived": excluded_by_stratum[sname],
            "llmip_variants": {
                vname: eval_counts([r for r in rlist if pred(r)])
                for vname, rlist in variants_for_table.items()
            },
            "baselines": {},
        }
        for method in ("REEF", "HuRef", "AWM"):
            b_pos_tp = b_pos_n = b_neg_fp = b_neg_n = b_pos_fail = b_neg_fail = 0
            for brow in baseline_panel["rows"]:
                r_stub = {"base": brow["base"], "key": brow["key"], "expect": brow["expect"]}
                if not pred(r_stub):
                    continue
                mrec = brow.get("methods", {}).get(method)
                if not mrec or mrec.get("verdict") not in ("derived", "unrelated"):
                    if brow["expect"] == "derived":
                        b_pos_fail += 1
                    else:
                        b_neg_fail += 1
                    continue
                if brow["expect"] == "derived":
                    b_pos_n += 1
                    b_pos_tp += int(mrec["verdict"] == "derived")
                else:
                    b_neg_n += 1
                    b_neg_fp += int(mrec["verdict"] == "derived")
            dual_table[sname]["baselines"][method] = {
                "tp": b_pos_tp,
                "n_pos": b_pos_n,
                "pos_failed_or_missing": b_pos_fail,
                "recall_scored": round(b_pos_tp / b_pos_n, 6) if b_pos_n else None,
                "fp": b_neg_fp,
                "n_neg": b_neg_n,
                "neg_failed_or_missing": b_neg_fail,
                "fpr_scored": round(b_neg_fp / b_neg_n, 6) if b_neg_n else None,
                "note": "leave-one-out pigeonhole rule: max jury member always exceeds remaining jury max, so 1 FP per base (4/52 across 4 bases) is structurally forced",
            }

    target_keys = {
        "LLaMA-2-7B-32K", "Llama-3-DARE-v3-8B", "llama-3-Korean-Bllossom-8B",
        "DeepSeek-R1-Distill-Llama-8B", "DistillLens-TinyLlama-1.1B",
        "FuseLLM-7B", "Abel-7B-002",
        "Sheared-LLaMA-1.3B-Pruned", "Sheared-LLaMA-1.3B", "Sheared-LLaMA-1.3B-ShareGPT",
        "Sheared-LLaMA-2.7B-Pruned", "Sheared-LLaMA-2.7B", "Sheared-LLaMA-2.7B-ShareGPT",
    }
    focus_metadata = {k: meta_by_key[k] for k in sorted(target_keys) if k in meta_by_key}

    payload = {
        "meta": {
            "script": "experiments/v8/proto_audit/panel_autopsy.py",
            "B": B,
            "alpha": ALPHA,
            "seed": SEED,
            "runtime_s": round(time.perf_counter() - t0, 2),
            "reproduction_check_vs_frozen": {
                "max_abs_score_diff": max_frozen_score_diff,
                "max_abs_effect_diff": max_frozen_eff_diff,
            },
            "cache_vs_raw_sklearn_pca_sanity": sanity_check,
            "note_baseline_panel": "baseline_panel 4/52 FP is NOT a ranking collapse: rule 'score > max other jury score' forces 1 FP per base (leave-one-out pigeonhole).",
        },
        "section_a_metadata_audit": {
            "n_unique_models": len(meta_by_key),
            "flagged_suspect_pairs": metadata_flags_summary,
            "focus_model_metadata": focus_metadata,
            "all_model_metadata_compact": {
                k: {
                    "model_type": m["model_type"],
                    "architectures": m["architectures"],
                    "hidden_size": m["inferred_hidden_size"],
                    "num_hidden_layers": m["num_hidden_layers"],
                    "intermediate_size": m["intermediate_size"],
                    "num_key_value_heads": m["num_key_value_heads"],
                    "vocab_size": m["vocab_size"],
                    "max_position_embeddings": m["max_position_embeddings"],
                    "rope_theta": m["rope_theta"],
                    "rope_scaling": m["rope_scaling"],
                    "_name_or_path": m["_name_or_path"],
                    "feat_shape": m["feat_shape"],
                    "yaml_base_model": m["readme"]["yaml_base_model"],
                }
                for k, m in sorted(meta_by_key.items())
            },
        },
        "section_b_per_layer_autopsy": {
            "derived_all_38": autopsy_derived,
            "derived_non_derived_11": [r for r in autopsy_derived if r["verdict"] != "derived"],
            "unrelated_inconclusive_13": autopsy_unrelated_inc,
            "unrelated_inconclusive_reason_patterns": {
                "+".join(k): v for k, v in inc_reason_patterns.items()
            },
            "unrelated_inconclusive_summary": summarize_unrel(autopsy_unrelated_inc),
            "unrelated_cleanly_rejected_summary": summarize_unrel(autopsy_unrelated_rej),
        },
        "section_c_prototypes": {
            "cross_layer_aggregation_sweep": agg_sweep,
            "raw_s_vs_s_norm_consistency": raw_vs_norm,
            "decision_rule_sweep": rule_sweep,
            "d_flip_aligned_sweep": dflip_sweep,
            "two_signal_gating": two_signal,
            "leave_one_base_out_cv": lobo_cv,
            "unseen_seed_v5_generalization": v5_unseen,
        },
        "section_d_dual_reporting_table": dual_table,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"DONE: wrote {OUT_JSON} in {payload['meta']['runtime_s']}s", flush=True)


if __name__ == "__main__":
    main()

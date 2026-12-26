"""Read-only diagnostic script for P0 anomalies on the Linux GPU server.

Checks two known anomalies without modifying any cache, checkpoint, or result JSON:
  1. FuseLLM-7B feature cache mismatch:
       feats_v5/p0_pos_fusellm_7b.npz (or experiments/v5/feats/p0_pos_fusellm_7b.npz)
       vs. feats_v8_deepjudge/feats_FuseLLM-7B.npz
     Reports file metadata, SHA256, array keys/shapes/dtypes/norms, displacement norms,
     finite checks, metadata fields (`layers4`, `layers`, `total`, `collect_seconds`),
     elementwise equality/diffs/cosine similarity (overall + per-layer), and resolved
     model directory / config / tokenizer hints.
  2. OpenChat 3.5 vs. Starling 7B duplicate check:
       reef_acts/p0_neg_openchat_3_5.npz vs. reef_acts/p0_neg_starling_7b.npz
     Plus corresponding Ours feature caches referenced in `exp_p0_expanded_pool.py`:
       p0_neg_openchat_3_5.npz vs. p0_neg_starling_7b.npz
     Computes SHA256, symlink/inode aliasing, `np.array_equal`, diffs, cosine similarity,
     and compares underlying model directory metadata (`config.json`, `tokenizer_config.json`).

Usage:
  python experiments/v5/scripts/diagnose_p0_anomalies.py --dry-run
  python experiments/v5/scripts/diagnose_p0_anomalies.py
  python experiments/v5/scripts/diagnose_p0_anomalies.py --v5-dir /path/to/feats_v5 --v8-dir /path/to/feats_v8_deepjudge
  python experiments/v5/scripts/diagnose_p0_anomalies.py --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
V5_DIR = REPO_ROOT / "experiments" / "v5"
DEFAULT_DATA_DIR = Path("/data/lushunxin_data/outputs/diffip")
DEFAULT_PRIVATE_MODELS = Path("/data/lushunxin_data/models")
DEFAULT_LEGACY_MODELS = Path("/data/luo_lixuan/llms")

DEFAULT_P0_JSON = V5_DIR / "sota_scores" / "p0_expanded_pool_result.json"

# Model directory names matching experiments/v5/scripts/exp_p0_expanded_pool.py
# and experiments/v8/step0_collect.py.
MODEL_NAMES = {
    "fusellm_7b": "FuseLLM-7B",
    "abel_7b_002": "Abel-7B-002",
    "openchat_3_5": "openchat_3.5",
    "starling_7b": "Starling-LM-7B-alpha",
    "llama2_7b_hf": "Llama-2-7b-hf",
}


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for p in paths:
        key = str(p)
        if key not in seen:
            out.append(p)
            seen.add(key)
    return out


def candidate_v5_dirs(args: argparse.Namespace) -> list[Path]:
    cands: list[Path] = []
    if args.v5_dir:
        cands.append(Path(args.v5_dir))
    if args.data_dir:
        cands.append(Path(args.data_dir) / "feats_v5")
    env_data = os.environ.get("DIFFIP_DATA_DIR", "").strip()
    if env_data:
        cands.append(Path(env_data) / "feats_v5")
    cands.extend([
        REPO_ROOT / "data" / "feats_v5",
        DEFAULT_DATA_DIR / "feats_v5",
        V5_DIR / "feats",
    ])
    return _dedupe_paths(cands)


def candidate_v8_dirs(args: argparse.Namespace) -> list[Path]:
    cands: list[Path] = []
    if args.v8_dir:
        cands.append(Path(args.v8_dir))
    if args.data_dir:
        cands.append(Path(args.data_dir) / "feats_v8_deepjudge")
    env_data = os.environ.get("DIFFIP_DATA_DIR", "").strip()
    if env_data:
        cands.append(Path(env_data) / "feats_v8_deepjudge")
    cands.extend([
        REPO_ROOT / "data" / "feats_v8_deepjudge",
        DEFAULT_DATA_DIR / "feats_v8_deepjudge",
    ])
    return _dedupe_paths(cands)


def candidate_v8_panel_dirs(args: argparse.Namespace) -> list[Path]:
    cands: list[Path] = []
    if args.data_dir:
        cands.append(Path(args.data_dir) / "feats_v8_panel")
    env_data = os.environ.get("DIFFIP_DATA_DIR", "").strip()
    if env_data:
        cands.append(Path(env_data) / "feats_v8_panel")
    cands.extend([
        REPO_ROOT / "data" / "feats_v8_panel",
        DEFAULT_DATA_DIR / "feats_v8_panel",
    ])
    return _dedupe_paths(cands)


def candidate_reef_dirs(args: argparse.Namespace) -> list[Path]:
    cands: list[Path] = []
    if args.reef_dir:
        cands.append(Path(args.reef_dir))
    cands.append(V5_DIR / "reef_acts")
    if args.data_dir:
        cands.append(Path(args.data_dir) / "feats_v5_reef" / "reef_acts")
        cands.append(Path(args.data_dir) / "reef_acts")
    env_data = os.environ.get("DIFFIP_DATA_DIR", "").strip()
    if env_data:
        cands.append(Path(env_data) / "feats_v5_reef" / "reef_acts")
        cands.append(Path(env_data) / "reef_acts")
    cands.extend([
        REPO_ROOT / "data" / "feats_v5_reef" / "reef_acts",
        DEFAULT_DATA_DIR / "feats_v5_reef" / "reef_acts",
        REPO_ROOT / "data" / "reef_acts",
        DEFAULT_DATA_DIR / "reef_acts",
    ])
    return _dedupe_paths(cands)


def candidate_model_roots(args: argparse.Namespace) -> list[Path]:
    cands: list[Path] = []
    if args.models_dir:
        cands.append(Path(args.models_dir))
    for var in ("DIFFIP_MODELS_DIR", "V4_MODELS"):
        val = os.environ.get(var, "").strip()
        if val:
            cands.append(Path(val))
    cands.extend([
        DEFAULT_PRIVATE_MODELS,
        REPO_ROOT / "data" / "models",
        DEFAULT_LEGACY_MODELS,
    ])
    return _dedupe_paths(cands)


def resolve_first_existing(
    dirs: list[Path], filenames: str | tuple[str, ...]
) -> tuple[Path | None, list[str]]:
    names = (filenames,) if isinstance(filenames, str) else filenames
    checked: list[str] = []
    found: Path | None = None
    for d in dirs:
        for filename in names:
            cand = d / filename
            checked.append(str(cand))
            if found is None and cand.is_file():
                found = cand
    return found, checked


def resolve_model_paths(roots: list[Path], name: str) -> list[Path]:
    return [r / name for r in roots if (r / name).exists()]


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(str(arr.shape).encode("ascii"))
    view = np.ascontiguousarray(arr)
    # Stream in slices so large arrays do not duplicate memory inside hashlib.
    flat = view.reshape(-1)
    step = 4 * 1024 * 1024
    for start in range(0, flat.size, step):
        h.update(flat[start:start + step].tobytes())
    return h.hexdigest()


def file_stat_info(path: Path, compute_sha256: bool = True) -> dict[str, Any]:
    st = path.lstat()
    resolved = Path(os.path.realpath(path))
    info: dict[str, Any] = {
        "path": str(path),
        "realpath": str(resolved),
        "is_symlink": path.is_symlink(),
        "size_bytes": int(st.st_size),
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        "st_dev": int(getattr(st, "st_dev", 0)),
        "st_ino": int(getattr(st, "st_ino", 0)),
        "st_nlink": int(getattr(st, "st_nlink", 0)),
    }
    if compute_sha256:
        info["sha256"] = sha256_file(path)
    return info


def summarize_array(arr: np.ndarray) -> dict[str, Any]:
    f = arr.astype(np.float64, copy=False)
    finite_mask = np.isfinite(f)
    n_total = int(f.size)
    n_finite = int(finite_mask.sum())
    n_nan = int(np.isnan(f).sum())
    n_inf = int(np.isinf(f).sum())
    vals = f[finite_mask] if n_finite > 0 else np.array([], dtype=np.float64)
    summary: dict[str, Any] = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "n_elements": n_total,
        "n_finite": n_finite,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "array_sha256": sha256_array(arr),
    }
    if vals.size > 0:
        summary["min"] = float(vals.min())
        summary["max"] = float(vals.max())
        summary["mean"] = float(vals.mean())
        summary["std"] = float(vals.std())
        summary["l2_norm"] = float(np.linalg.norm(vals))
    if arr.ndim == 5 and n_finite == n_total:
        # [P, S, L, N, D]
        layer_norms = [float(np.linalg.norm(f[:, :, li])) for li in range(arr.shape[2])]
        disp = f[:, :, :, 1:, :] - f[:, :, :, :1, :]
        disp_norms = [float(np.linalg.norm(disp[:, :, li])) for li in range(arr.shape[2])]
        summary["per_layer_l2_norm"] = layer_norms
        summary["per_layer_disp_l2_norm"] = disp_norms
        summary["clean_slot0_l2_norm"] = float(np.linalg.norm(f[:, :, :, 0, :]))
    elif arr.ndim == 3 and n_finite == n_total:
        # REEF [L, 200, D] or [200, L, D]
        l_axis = 1 if (arr.shape[0] == 200 and arr.shape[1] != 200) else 0
        summary["inferred_layer_axis"] = l_axis
        summary["mean_vec_l2_norm"] = float(np.linalg.norm(f, axis=-1).mean())
    return summary


def inspect_npz(path: Path, primary_keys: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {"file": file_stat_info(path, compute_sha256=True)}
    with np.load(path, allow_pickle=False) as z:
        keys = list(z.files)
        out["keys"] = keys
        meta: dict[str, Any] = {}
        primary_key = None
        for pk in primary_keys:
            if pk in keys:
                primary_key = pk
                break
        for k in keys:
            arr = z[k]
            if k == primary_key:
                out["primary_key"] = k
                out["primary"] = summarize_array(arr)
            elif arr.size <= 32:
                meta[k] = arr.tolist() if arr.ndim > 0 else arr.item()
            else:
                meta[k] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        out["metadata"] = meta
    return out


def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return None
    return float(np.dot(a.ravel(), b.ravel()) / (na * nb))


def compare_npz_pair(
    path_a: Path,
    path_b: Path,
    primary_keys: tuple[str, ...],
    label_a: str,
    label_b: str,
) -> dict[str, Any]:
    info_a = inspect_npz(path_a, primary_keys)
    info_b = inspect_npz(path_b, primary_keys)
    file_a = info_a["file"]
    file_b = info_b["file"]

    result: dict[str, Any] = {
        label_a: info_a,
        label_b: info_b,
        "same_realpath": file_a["realpath"] == file_b["realpath"],
        "same_inode": (
            file_a["st_ino"] != 0
            and file_a["st_dev"] == file_b["st_dev"]
            and file_a["st_ino"] == file_b["st_ino"]
        ),
        "file_sha256_equal": file_a["sha256"] == file_b["sha256"],
    }

    pk_a = info_a.get("primary_key")
    pk_b = info_b.get("primary_key")
    if pk_a is None or pk_b is None:
        result["comparison_error"] = f"Missing primary key: {label_a}={pk_a}, {label_b}={pk_b}"
        return result

    with np.load(path_a, allow_pickle=False) as za, np.load(path_b, allow_pickle=False) as zb:
        arr_a = za[pk_a]
        arr_b = zb[pk_b]
        result["shape_equal"] = list(arr_a.shape) == list(arr_b.shape)
        result["dtype_equal"] = str(arr_a.dtype) == str(arr_b.dtype)
        if not result["shape_equal"]:
            result["array_equal"] = False
            result["note"] = f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}"
            return result

        eq = bool(np.array_equal(arr_a, arr_b))
        fa = arr_a.astype(np.float64, copy=False)
        fb = arr_b.astype(np.float64, copy=False)
        diff = fa - fb
        abs_diff = np.abs(diff)
        denom = float(np.linalg.norm(fa))
        comp: dict[str, Any] = {
            "array_equal": eq,
            "allclose_1e-6": bool(np.allclose(fa, fb, rtol=1e-5, atol=1e-6)),
            "allclose_1e-4": bool(np.allclose(fa, fb, rtol=1e-4, atol=1e-4)),
            "allclose_1e-2": bool(np.allclose(fa, fb, rtol=1e-2, atol=1e-2)),
            "max_abs_diff": float(abs_diff.max()) if abs_diff.size else 0.0,
            "mean_abs_diff": float(abs_diff.mean()) if abs_diff.size else 0.0,
            "rel_fro_diff": float(np.linalg.norm(diff) / denom) if denom > 0 else None,
            "cosine_overall": _safe_cosine(fa, fb),
        }
        if arr_a.ndim == 5:
            comp["per_layer_cosine"] = [
                _safe_cosine(fa[:, :, li], fb[:, :, li]) for li in range(arr_a.shape[2])
            ]
            comp["per_layer_max_abs_diff"] = [
                float(abs_diff[:, :, li].max()) for li in range(arr_a.shape[2])
            ]
            comp["per_seed_cosine"] = [
                _safe_cosine(fa[:, si], fb[:, si]) for si in range(arr_a.shape[1])
            ]
            da = fa[:, :, :, 1:, :] - fa[:, :, :, :1, :]
            db = fb[:, :, :, 1:, :] - fb[:, :, :, :1, :]
            comp["displacement_cosine_overall"] = _safe_cosine(da, db)
            comp["displacement_per_layer_cosine"] = [
                _safe_cosine(da[:, :, li], db[:, :, li]) for li in range(arr_a.shape[2])
            ]
        elif arr_a.ndim == 3:
            l_axis = 1 if (arr_a.shape[0] == 200 and arr_a.shape[1] != 200) else 0
            n_layers = arr_a.shape[l_axis]
            layer_max_diffs = []
            layer_cos = []
            for li in range(n_layers):
                sa = np.take(fa, li, axis=l_axis)
                sb = np.take(fb, li, axis=l_axis)
                layer_max_diffs.append(float(np.abs(sa - sb).max()))
                layer_cos.append(_safe_cosine(sa, sb))
            comp["inferred_layer_axis"] = l_axis
            comp["layers_exact_equal"] = sum(1 for x in layer_max_diffs if x == 0.0)
            comp["n_layers"] = n_layers
            comp["layer18_max_abs_diff"] = layer_max_diffs[18] if n_layers > 18 else None
            comp["layer18_cosine"] = layer_cos[18] if n_layers > 18 else None
        result.update(comp)
    return result


def inspect_model_dir(model_dir: Path) -> dict[str, Any]:
    st = model_dir.lstat()
    info: dict[str, Any] = {
        "path": str(model_dir),
        "realpath": os.path.realpath(model_dir),
        "is_symlink": model_dir.is_symlink(),
        "st_dev": int(getattr(st, "st_dev", 0)),
        "st_ino": int(getattr(st, "st_ino", 0)),
    }
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
            keep = (
                "_name_or_path", "model_type", "architectures", "num_hidden_layers",
                "hidden_size", "vocab_size", "bos_token_id", "eos_token_id",
                "pad_token_id", "torch_dtype",
            )
            info["config"] = {k: cfg.get(k) for k in keep if k in cfg}
        except Exception as exc:
            info["config_error"] = str(exc)

    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        try:
            tcfg = json.loads(tok_cfg_path.read_text(encoding="utf-8", errors="replace"))
            keep = (
                "tokenizer_class", "bos_token", "eos_token", "pad_token", "unk_token",
                "add_bos_token", "add_eos_token", "legacy", "model_max_length",
                "padding_side", "truncation_side",
            )
            info["tokenizer_config"] = {k: tcfg.get(k) for k in keep if k in tcfg}
        except Exception as exc:
            info["tokenizer_config_error"] = str(exc)

    tok_files: dict[str, Any] = {}
    for name in ("tokenizer.json", "tokenizer.model", "vocab.json", "spiece.model"):
        fp = model_dir / name
        if fp.is_file():
            tok_files[name] = {
                "size_bytes": int(fp.stat().st_size),
                "sha256": sha256_file(fp),
            }
    if tok_files:
        info["tokenizer_files"] = tok_files

    weight_files = sorted(
        p.name for p in model_dir.iterdir()
        if p.is_file() and (p.suffix in (".safetensors", ".bin") or p.name.endswith(".index.json"))
    )
    info["weight_file_count"] = len(weight_files)
    info["weight_files_sample"] = weight_files[:6]
    for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        idx_path = model_dir / idx_name
        if idx_path.is_file():
            info["index_sha256"] = {idx_name: sha256_file(idx_path)}
            break
    return info


def read_stored_p0_summary(p0_json: Path) -> dict[str, Any] | None:
    if not p0_json.is_file():
        return None
    try:
        data = json.loads(p0_json.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": str(exc)}
    keys = ("pos_fusellm_7b", "neg_openchat_3_5", "neg_starling_7b")
    return {
        "path": str(p0_json),
        "ours": {
            k: {
                f: data.get("ours", {}).get(k, {}).get(f)
                for f in ("raw_mean", "norm_mean", "auc_raw_vs_expanded", "auc_norm_vs_expanded", "D")
            }
            for k in keys
            if k in data.get("ours", {})
        },
        "reef": {
            k: {
                f: data.get("reef", {}).get(k, {}).get(f)
                for f in ("layer", "cka_full200", "cka_even", "cka_odd")
            }
            for k in keys
            if k in data.get("reef", {})
        },
    }


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    v5_dirs = candidate_v5_dirs(args)
    v8_dirs = candidate_v8_dirs(args)
    v8_panel_dirs = candidate_v8_panel_dirs(args)
    reef_dirs = candidate_reef_dirs(args)
    model_roots = candidate_model_roots(args)

    fuse_v5, fuse_v5_checked = resolve_first_existing(
        v5_dirs, ("p0_pos_fusellm_7b.npz", "pool_pos_fusellm_7b.npz", "sota_pos_fusellm_7b.npz")
    )
    fuse_v8, fuse_v8_checked = resolve_first_existing(v8_dirs, "feats_FuseLLM-7B.npz")
    fuse_panel, fuse_panel_checked = resolve_first_existing(v8_panel_dirs, "FuseLLM-7B.npz")

    oc_reef, oc_reef_checked = resolve_first_existing(
        reef_dirs, ("p0_neg_openchat_3_5.npz", "pool_neg_openchat_3_5.npz", "sota_neg_openchat_3_5.npz")
    )
    st_reef, st_reef_checked = resolve_first_existing(
        reef_dirs, ("p0_neg_starling_7b.npz", "pool_neg_starling_7b.npz", "sota_neg_starling_7b.npz")
    )

    oc_ours, oc_ours_checked = resolve_first_existing(
        v5_dirs + v8_panel_dirs,
        ("p0_neg_openchat_3_5.npz", "pool_neg_openchat_3_5.npz", "sota_neg_openchat_3_5.npz", "openchat_3.5.npz"),
    )
    st_ours, st_ours_checked = resolve_first_existing(
        v5_dirs + v8_panel_dirs,
        ("p0_neg_starling_7b.npz", "pool_neg_starling_7b.npz", "sota_neg_starling_7b.npz", "Starling-LM-7B-alpha.npz"),
    )

    models_found = {
        alias: [str(p) for p in resolve_model_paths(model_roots, name)]
        for alias, name in MODEL_NAMES.items()
    }
    return {
        "mode": "dry-run" if args.dry_run else "diagnose",
        "read_only": True,
        "repo_root": str(REPO_ROOT),
        "candidate_dirs": {
            "v5_dirs": [str(p) for p in v5_dirs],
            "v8_dirs": [str(p) for p in v8_dirs],
            "v8_panel_dirs": [str(p) for p in v8_panel_dirs],
            "reef_dirs": [str(p) for p in reef_dirs],
            "model_roots": [str(p) for p in model_roots],
        },
        "resolved": {
            "fusellm_v5_cache": str(fuse_v5) if fuse_v5 else None,
            "fusellm_v8_cache": str(fuse_v8) if fuse_v8 else None,
            "fusellm_v8_panel_cache": str(fuse_panel) if fuse_panel else None,
            "openchat_reef_cache": str(oc_reef) if oc_reef else None,
            "starling_reef_cache": str(st_reef) if st_reef else None,
            "openchat_ours_cache": str(oc_ours) if oc_ours else None,
            "starling_ours_cache": str(st_ours) if st_ours else None,
            "models": models_found,
        },
        "checked_candidates": {
            "fusellm_v5_cache": fuse_v5_checked,
            "fusellm_v8_cache": fuse_v8_checked,
            "fusellm_v8_panel_cache": fuse_panel_checked,
            "openchat_reef_cache": oc_reef_checked,
            "starling_reef_cache": st_reef_checked,
            "openchat_ours_cache": oc_ours_checked,
            "starling_ours_cache": st_ours_checked,
        },
        "stored_p0_json": read_stored_p0_summary(Path(args.p0_json)),
    }


def _print_human(report: dict[str, Any]) -> None:
    print(f"=== P0 Anomaly Diagnostic ({report['mode']}, read_only={report['read_only']}) ===")
    print(f"repo_root: {report['repo_root']}")

    print("\n[Candidate Directories]")
    for k, vals in report["candidate_dirs"].items():
        print(f"  {k}:")
        for v in vals:
            print(f"    - {v}")

    print("\n[Resolved Caches]")
    res = report["resolved"]
    for k in (
        "fusellm_v5_cache",
        "fusellm_v8_cache",
        "fusellm_v8_panel_cache",
        "openchat_reef_cache",
        "starling_reef_cache",
        "openchat_ours_cache",
        "starling_ours_cache",
    ):
        print(f"  {k}: {res[k] or 'NOT FOUND'}")

    print("\n[Resolved Model Dirs]")
    for alias, paths in res["models"].items():
        print(f"  {alias} ({MODEL_NAMES[alias]}): {paths if paths else 'NOT FOUND'}")

    p0 = report.get("stored_p0_json")
    if p0 and "error" not in p0:
        print(f"\n[Stored P0 JSON: {p0['path']}]")
        for k, v in p0.get("ours", {}).items():
            print(f"  Ours {k}: raw={v.get('raw_mean')} norm={v.get('norm_mean')} auc_raw={v.get('auc_raw_vs_expanded')}")
        for k, v in p0.get("reef", {}).items():
            print(f"  REEF {k}: L{v.get('layer')} cka_full200={v.get('cka_full200')}")

    if report["mode"] == "dry-run":
        print("\n[Dry-run] No files read as arrays and no files modified.")
        return

    print("\n[1. FuseLLM-7B: v5 vs v8 (or v8_deepjudge vs v8_panel) cache comparison]")
    fc = report.get("fusellm_comparison", {})
    if "status" in fc:
        print(f"  {fc['status']}: {fc.get('detail', '')}")
    else:
        pair_labels = tuple(fc.get("labels", ("v5", "v8")))
        print(f"  compared         : {pair_labels[0]} vs {pair_labels[1]}")
        print(f"  file_sha256_equal: {fc['file_sha256_equal']}")
        print(f"  same_realpath    : {fc['same_realpath']} (same_inode={fc['same_inode']})")
        print(f"  shape_equal      : {fc['shape_equal']} (dtype_equal={fc['dtype_equal']})")
        if "array_equal" in fc:
            print(f"  array_equal      : {fc['array_equal']}")
        if "max_abs_diff" in fc:
            print(f"  max_abs_diff     : {fc['max_abs_diff']:.6g} (mean={fc['mean_abs_diff']:.6g})")
            print(f"  rel_fro_diff     : {fc['rel_fro_diff']}")
            print(f"  cosine_overall   : {fc['cosine_overall']}")
            if "per_layer_cosine" in fc:
                print(f"  per_layer_cosine : {fc['per_layer_cosine']}")
                print(f"  disp_cosine      : {fc['displacement_cosine_overall']}")
        for side in pair_labels:
            sd = fc.get(side, {})
            print(f"  [{side}] path={sd['file']['path']} sha256={sd['file']['sha256'][:16]}... "
                  f"size={sd['file']['size_bytes']} meta={sd.get('metadata')}")
            if "primary" in sd:
                pr = sd["primary"]
                print(f"       shape={pr['shape']} dtype={pr['dtype']} "
                      f"l2={pr.get('l2_norm')} finite={pr['n_finite']}/{pr['n_elements']}")

    print("\n[2. OpenChat 3.5 vs Starling 7B: REEF activations]")
    rc = report.get("openchat_starling_reef", {})
    if "status" in rc:
        print(f"  {rc['status']}: {rc.get('detail', '')}")
    else:
        print(f"  file_sha256_equal: {rc['file_sha256_equal']}")
        print(f"  same_realpath    : {rc['same_realpath']} (same_inode={rc['same_inode']})")
        print(f"  shape_equal      : {rc['shape_equal']} (array_equal={rc.get('array_equal')})")
        if "max_abs_diff" in rc:
            print(f"  max_abs_diff     : {rc['max_abs_diff']:.6g} (layer18_max_diff={rc.get('layer18_max_abs_diff')})")
            print(f"  layers_exact_eq  : {rc.get('layers_exact_equal')}/{rc.get('n_layers')}")
            print(f"  cosine_overall   : {rc.get('cosine_overall')} (layer18={rc.get('layer18_cosine')})")

    print("\n[3. OpenChat 3.5 vs Starling 7B: Ours feature caches]")
    oc = report.get("openchat_starling_ours", {})
    if "status" in oc:
        print(f"  {oc['status']}: {oc.get('detail', '')}")
    else:
        print(f"  file_sha256_equal: {oc['file_sha256_equal']}")
        print(f"  same_realpath    : {oc['same_realpath']} (same_inode={oc['same_inode']})")
        print(f"  shape_equal      : {oc['shape_equal']} (array_equal={oc.get('array_equal')})")
        if "max_abs_diff" in oc:
            print(f"  max_abs_diff     : {oc['max_abs_diff']:.6g} (cosine_overall={oc.get('cosine_overall')})")

    print("\n[4. Model directory hints (read-only)]")
    for alias, entries in report.get("model_hints", {}).items():
        if not entries:
            print(f"  {alias}: NOT FOUND")
            continue
        for ent in entries:
            cfg = ent.get("config", {})
            tcfg = ent.get("tokenizer_config", {})
            print(f"  {alias}: {ent['path']} -> realpath={ent['realpath']} symlink={ent['is_symlink']}")
            print(f"    config: model_type={cfg.get('model_type')} layers={cfg.get('num_hidden_layers')} "
                  f"hidden={cfg.get('hidden_size')} vocab={cfg.get('vocab_size')} "
                  f"bos={cfg.get('bos_token_id')} eos={cfg.get('eos_token_id')} pad={cfg.get('pad_token_id')}")
            print(f"    tok   : class={tcfg.get('tokenizer_class')} add_bos={tcfg.get('add_bos_token')} "
                  f"legacy={tcfg.get('legacy')} bos={tcfg.get('bos_token')} eos={tcfg.get('eos_token')} "
                  f"pad={tcfg.get('pad_token')}")
            if ent.get("tokenizer_files"):
                tf_str = ", ".join(
                    f"{k}:{v['sha256'][:12]}({v['size_bytes']}B)"
                    for k, v in ent["tokenizer_files"].items()
                )
                print(f"    tok_files: {tf_str}")
            print(f"    weights: count={ent.get('weight_file_count')} sample={ent.get('weight_files_sample')}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Read-only diagnostic for P0 FuseLLM-7B and OpenChat/Starling anomalies."
    )
    ap.add_argument("--v5-dir", default="", help="Override dir holding p0_pos_fusellm_7b.npz / p0_neg_*.npz")
    ap.add_argument("--v8-dir", default="", help="Override dir holding feats_FuseLLM-7B.npz")
    ap.add_argument("--reef-dir", default="", help="Override dir holding reef_acts/p0_neg_*.npz")
    ap.add_argument("--data-dir", default="", help="Override data root containing feats_v5 / feats_v8_deepjudge")
    ap.add_argument("--models-dir", default="", help="Override model checkpoint root directory")
    ap.add_argument("--p0-json", default=str(DEFAULT_P0_JSON), help="Path to p0_expanded_pool_result.json")
    ap.add_argument("--dry-run", action="store_true", help="Only print resolved candidate paths without reading .npz arrays")
    ap.add_argument("--json", action="store_true", help="Emit full JSON report to stdout")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    report = build_plan(args)

    if not args.dry_run:
        res = report["resolved"]
        # 1. FuseLLM-7B v5 vs v8 (fallback: v8_deepjudge vs v8_panel)
        if res["fusellm_v5_cache"] and res["fusellm_v8_cache"]:
            comp = compare_npz_pair(
                Path(res["fusellm_v5_cache"]),
                Path(res["fusellm_v8_cache"]),
                ("pert",),
                "v5",
                "v8",
            )
            comp["labels"] = ["v5", "v8"]
            report["fusellm_comparison"] = comp
        elif res["fusellm_v8_cache"] and res["fusellm_v8_panel_cache"]:
            comp = compare_npz_pair(
                Path(res["fusellm_v8_cache"]),
                Path(res["fusellm_v8_panel_cache"]),
                ("pert",),
                "v8_deepjudge",
                "v8_panel",
            )
            comp["labels"] = ["v8_deepjudge", "v8_panel"]
            report["fusellm_comparison"] = comp
        else:
            report["fusellm_comparison"] = {
                "status": "MISSING_CACHE",
                "detail": (
                    f"v5={res['fusellm_v5_cache']} v8={res['fusellm_v8_cache']} "
                    f"v8_panel={res['fusellm_v8_panel_cache']}"
                ),
            }

        # 2. OpenChat vs Starling REEF activations
        if res["openchat_reef_cache"] and res["starling_reef_cache"]:
            report["openchat_starling_reef"] = compare_npz_pair(
                Path(res["openchat_reef_cache"]),
                Path(res["starling_reef_cache"]),
                ("last",),
                "openchat_3_5",
                "starling_7b",
            )
        else:
            report["openchat_starling_reef"] = {
                "status": "MISSING_CACHE",
                "detail": f"openchat={res['openchat_reef_cache']} starling={res['starling_reef_cache']}",
            }

        # 3. OpenChat vs Starling Ours feature caches
        if res["openchat_ours_cache"] and res["starling_ours_cache"]:
            report["openchat_starling_ours"] = compare_npz_pair(
                Path(res["openchat_ours_cache"]),
                Path(res["starling_ours_cache"]),
                ("pert",),
                "openchat_3_5",
                "starling_7b",
            )
        else:
            report["openchat_starling_ours"] = {
                "status": "MISSING_CACHE",
                "detail": f"openchat={res['openchat_ours_cache']} starling={res['starling_ours_cache']}",
            }

        # 4. Model directory hints (strictly read-only metadata)
        model_hints: dict[str, list[dict[str, Any]]] = {}
        for alias, paths in res["models"].items():
            model_hints[alias] = [inspect_model_dir(Path(p)) for p in paths]
        report["model_hints"] = model_hints

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_human(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

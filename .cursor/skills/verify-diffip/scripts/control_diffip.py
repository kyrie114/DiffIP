#!/usr/bin/env python3
"""Unified CLI harness for verifying DiffIP locally or on the GPU server.

Subcommands:
  doctor          Read-only health check (git, python, packages, paths, frozen assets).
  setup-worktree  Create isolated scratch git worktree + disposable data/evidence dirs.
  seed-stage0     Create synthetic Stage 0 .npz scaffolding in an isolated data dir.
  seed-stage1     Create synthetic Stage 1 .npz scaffolding in an isolated data dir.
  run             Execute a verification command and capture stdout/stderr/transcript/artifacts.
  cleanup         Remove disposable scratch/worktree for a run-id while preserving evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRATCH_BASE = REPO_ROOT / ".verify-scratch"
ARTIFACTS_BASE = REPO_ROOT / ".verify-artifacts"
WINDOWS_DEFAULT_PY = Path(r"D:\Dev\Miniconda3\envs\ai-eng\python.exe")
LINUX_DEFAULT_PY = Path.home() / "miniconda3" / "envs" / "diffip-llm" / "bin" / "python"


def resolve_python() -> str:
    """Prefer an explicit override, then the machine env that can import torch."""
    env_py = os.environ.get("DIFFIP_PYTHON", "").strip()
    if env_py:
        return env_py
    if os.name == "nt" and WINDOWS_DEFAULT_PY.exists():
        return str(WINDOWS_DEFAULT_PY)
    if LINUX_DEFAULT_PY.is_file():
        return str(LINUX_DEFAULT_PY)
    return sys.executable


def _git(args: list[str], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )


def cmd_doctor(args: argparse.Namespace) -> int:
    target_root = Path(args.worktree).resolve() if args.worktree else REPO_ROOT
    py_exe = resolve_python()

    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=target_root).stdout.strip()
    commit = _git(["rev-parse", "--short", "HEAD"], cwd=target_root).stdout.strip()
    dirty_lines = [
        ln for ln in _git(["status", "--short"], cwd=target_root).stdout.splitlines() if ln.strip()
    ]

    probe_code = """
import json, sys
from pathlib import Path
sys.path.insert(0, '.')
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments/v4')
sys.path.insert(0, 'tools')
pkgs = {}
for name in ('numpy', 'scipy', 'sklearn', 'matplotlib', 'torch', 'transformers'):
    try:
        mod = __import__(name)
        pkgs[name] = getattr(mod, '__version__', 'ok')
    except Exception as exc:
        pkgs[name] = f'MISSING ({exc.__class__.__name__})'
cuda = False
if not str(pkgs.get('torch', '')).startswith('MISSING'):
    import torch
    cuda = bool(torch.cuda.is_available())
import paths
tqa = paths.resolve_tqa_csv()
data_dir = paths.resolve_data_dir()
models_dir = paths.resolve_models_dir()
print(json.dumps({
    'python': sys.executable,
    'packages': pkgs,
    'cuda_available': cuda,
    'models_dir': str(models_dir),
    'models_dir_exists': models_dir.exists(),
    'data_dir': str(data_dir) if data_dir is not None else None,
    'data_dir_exists': data_dir.exists() if data_dir is not None else False,
    'tqa_csv': str(tqa),
    'tqa_csv_exists': tqa.exists(),
}))
"""
    probe = subprocess.run(
        [py_exe, "-c", probe_code],
        cwd=str(target_root),
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if probe.returncode != 0:
        report = {
            "healthy": False,
            "error": f"Python probe failed ({py_exe}): {probe.stderr.strip()}",
            "repo_root": str(target_root),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1

    env_info = json.loads(probe.stdout)
    required_files = [
        "src/llmip/__init__.py",
        "experiments/v4/paths.py",
        "tools/transforms.py",
        "experiments/v5/suite_sota.py",
        "experiments/v5/exp_clean_vs_residual.py",
        "experiments/v5/docs/实验章节.md",
        "experiments/v5/sota_scores/summary_metrics.json",
        "experiments/v6/pilot_gl_equiv.py",
        "paper_overleaf/main.tex",
    ]
    missing_files = [rel for rel in required_files if not (target_root / rel).exists()]
    missing_core_pkgs = [
        k for k in ("numpy", "scipy", "sklearn", "torch")
        if str(env_info["packages"].get(k, "")).startswith("MISSING")
    ]

    healthy = (
        len(missing_files) == 0
        and len(missing_core_pkgs) == 0
        and bool(env_info["tqa_csv_exists"])
    )
    report = {
        "healthy": healthy,
        "repo_root": str(target_root),
        "git": {"branch": branch, "commit": commit, "dirty_count": len(dirty_lines)},
        "env": env_info,
        "missing_required_files": missing_files,
        "missing_core_packages": missing_core_pkgs,
        "gpu_ready": bool(
            env_info["cuda_available"]
            and not str(env_info["packages"].get("transformers", "")).startswith("MISSING")
            and env_info["models_dir_exists"]
        ),
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        status_str = "HEALTHY (offline CLI ready)" if healthy else "UNHEALTHY"
        print(f"[doctor] {status_str}")
        print(f"  root      : {target_root} ({branch} @ {commit}, dirty={len(dirty_lines)})")
        print(f"  python    : {env_info['python']}")
        print(f"  packages  : {env_info['packages']}")
        print(f"  models_dir: {env_info['models_dir']} (exists={env_info['models_dir_exists']})")
        print(f"  data_dir  : {env_info['data_dir']} (exists={env_info['data_dir_exists']})")
        print(f"  tqa_csv   : {env_info['tqa_csv']} (exists={env_info['tqa_csv_exists']})")
        print(f"  gpu_ready : {report['gpu_ready']}")
        if missing_files:
            print(f"  MISSING FILES   : {missing_files}")
        if missing_core_pkgs:
            print(f"  MISSING PACKAGES: {missing_core_pkgs}")
    return 0 if healthy else 1


def cmd_setup_worktree(args: argparse.Namespace) -> int:
    run_id = args.run_id
    scratch_dir = SCRATCH_BASE / run_id
    worktree_dir = scratch_dir / "worktree"
    data_dir = scratch_dir / "data"
    evidence_dir = ARTIFACTS_BASE / run_id

    if scratch_dir.exists():
        raise SystemExit(
            f"Scratch dir already exists for run-id={run_id!r}: {scratch_dir}. "
            "Use a new --run-id or run cleanup first."
        )

    scratch_dir.mkdir(parents=True, exist_ok=False)
    data_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    res = _git(["worktree", "add", "--detach", str(worktree_dir), "HEAD"])
    if res.returncode != 0:
        shutil.rmtree(scratch_dir, ignore_errors=True)
        raise SystemExit(f"git worktree add failed: {res.stderr.strip()}")

    dirty = [ln for ln in _git(["status", "--short"]).stdout.splitlines() if ln.strip()]
    info = {
        "run_id": run_id,
        "scratch_dir": str(scratch_dir),
        "worktree": str(worktree_dir),
        "data_dir": str(data_dir),
        "evidence_dir": str(evidence_dir),
        "main_tree_dirty_warning": len(dirty) > 0,
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def cmd_seed_stage0(args: argparse.Namespace) -> int:
    import numpy as np

    data_dir = Path(args.data_dir).resolve()
    feats_dir = data_dir / "feats_v5"
    feats_dir.mkdir(parents=True, exist_ok=True)
    dim = int(args.dim)
    rng = np.random.default_rng(2026)

    # [32, 3, 4, 128, dim]: clean slot 0 + paired perturbations 1..127
    base_clean = rng.normal(0.0, 1.0, size=(32, 3, 4, 1, dim)).astype(np.float32)
    base_delta = rng.normal(0.0, 0.05, size=(32, 3, 4, 127, dim)).astype(np.float32)
    victim = np.concatenate([base_clean, base_clean + base_delta], axis=3)

    pos_keys = [
        "fine_tune", "prune_dpoff",
        "neg_pruned_sparsegpt", "neg_pruned_wanda", "neg_pruned_gblm", "weight_perm",
    ]
    neg_keys = [
        "neg_qwen2_5_7b", "neg_llama3_8b", "neg_llama1_7b", "neg_baichuan_7b", "neg_mpt_7b",
    ]
    np.savez(feats_dir / "main_victim.npz", pert=victim)
    for k in pos_keys:
        shift = rng.normal(0.0, 0.005, size=(32, 3, 4, 128, dim)).astype(np.float32)
        np.savez(feats_dir / f"main_{k}.npz", pert=(victim + shift).astype(np.float32))
    for k in neg_keys:
        indep = rng.normal(0.0, 1.0, size=(32, 3, 4, 128, dim)).astype(np.float32)
        np.savez(feats_dir / f"main_{k}.npz", pert=indep)

    manifest = {
        "scaffolding": True,
        "kind": "stage0_synthetic_npz",
        "dim": dim,
        "files_written": 1 + len(pos_keys) + len(neg_keys),
    }
    (data_dir / "SCAFFOLD_STAGE0_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"feats_dir": str(feats_dir), **manifest}, indent=2))
    return 0


def cmd_seed_stage1(args: argparse.Namespace) -> int:
    import numpy as np

    data_dir = Path(args.data_dir).resolve()
    vdir = data_dir / "feats_v6" / args.variant
    vdir.mkdir(parents=True, exist_ok=True)
    dim = int(args.dim)
    rng = np.random.default_rng(1234)

    def _save(key: str, arr: np.ndarray, diag: dict | None = None) -> None:
        np.savez(
            vdir / f"{key}.npz",
            pert=arr.astype(np.float32),
            layers=np.array([0, 10, 21, 31], dtype=np.int32),
            bf16_rel_delta=0.055,
            bf16_nonzero_frac=0.97,
            attack_diag=json.dumps(diag or {}),
            elapsed=0.1,
        )

    m0 = rng.normal(0.0, 1.0, size=(32, 3, 4, 128, dim)).astype(np.float32)
    _save("M0_victim", m0)
    m1 = (m0 + rng.normal(0.0, 0.04, size=m0.shape)).astype(np.float32)
    _save("M1_chat", m1)
    for pk in ("M2_chinese", "M3_codellama"):
        _save(pk, m0 + rng.normal(0.0, 0.08, size=m0.shape))
    # Cross-width M4 (24 dims instead of 32)
    proj = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, max(16, dim - 8))).astype(np.float32)
    _save("M4_sheared_2_7b", (m0 @ proj) + rng.normal(0.0, 0.05, size=(32, 3, 4, 128, proj.shape[1])))

    for nk in ("M5_llama1_7b", "M6_qwen2_5_7b", "M7_llama3_8b", "M8_mpt_7b", "M9_internlm2_7b", "M10_fusellm_7b"):
        _save(nk, rng.normal(0.0, 1.0, size=m0.shape))

    perm = rng.permutation(dim)
    _save("A1_perm", m1[..., perm], {"max_logit_diff": 1.8e-5, "mean_logit_diff": 1.0e-6, "top1_match_rate": 1.0})
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)).astype(np.float64))
    _save("A2_fold_orth", m1 @ q.astype(np.float32), {"max_logit_diff": 8.0e-5, "mean_logit_diff": 4.0e-6, "top1_match_rate": 1.0})
    _save("A3_rot_rmsnorm", m1 @ q.astype(np.float32), {"max_logit_diff": 9.0e-5, "mean_logit_diff": 5.0e-6, "top1_match_rate": 1.0})

    manifest = {
        "scaffolding": True,
        "kind": "stage1_synthetic_npz",
        "variant": args.variant,
        "dim": dim,
        "models_written": 14,
    }
    (data_dir / "SCAFFOLD_STAGE1_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"variant_dir": str(vdir), **manifest}, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("No command provided after --")

    py_exe = resolve_python()
    if cmd[0] in ("python", "python3"):
        cmd[0] = py_exe

    cwd = Path(args.cwd).resolve() if args.cwd else REPO_ROOT
    ev_dir = ARTIFACTS_BASE / args.run_id / args.feature
    ev_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    pp = [str(cwd), str(cwd / "src"), str(cwd / "experiments" / "v4"), str(cwd / "tools")]
    if env.get("PYTHONPATH"):
        pp.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pp)
    if args.data_dir:
        env["DIFFIP_DATA_DIR"] = str(Path(args.data_dir).resolve())
    if args.models_dir:
        env["DIFFIP_MODELS_DIR"] = str(Path(args.models_dir).resolve())

    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.time() - t0, 3)

    (ev_dir / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (ev_dir / "stderr.txt").write_text(proc.stderr, encoding="utf-8")

    copied: list[dict[str, str]] = []
    for spec in args.copy_out or []:
        if ":" in spec:
            src_rel, dst_name = spec.split(":", 1)
        else:
            src_rel, dst_name = spec, Path(spec).name
        src_path = Path(src_rel)
        if not src_path.is_absolute():
            src_path = cwd / src_path
        if src_path.exists():
            dst_path = ev_dir / dst_name
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
            copied.append({"src": str(src_path), "dst": str(dst_path)})

    transcript = {
        "run_id": args.run_id,
        "feature": args.feature,
        "command": cmd,
        "cwd": str(cwd),
        "diffip_data_dir": env.get("DIFFIP_DATA_DIR"),
        "diffip_models_dir": env.get("DIFFIP_MODELS_DIR"),
        "exit_code": proc.returncode,
        "elapsed_sec": elapsed,
        "copied_artifacts": copied,
    }
    (ev_dir / "transcript.json").write_text(
        json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(transcript, indent=2, ensure_ascii=False))
    if proc.stdout:
        print("--- STDOUT ---\n" + proc.stdout.rstrip())
    if proc.stderr:
        print("--- STDERR ---\n" + proc.stderr.rstrip())
    return proc.returncode


def cmd_cleanup(args: argparse.Namespace) -> int:
    run_id = args.run_id
    scratch_dir = SCRATCH_BASE / run_id
    worktree_dir = scratch_dir / "worktree"
    evidence_dir = ARTIFACTS_BASE / run_id

    if worktree_dir.exists():
        _git(["worktree", "remove", "--force", str(worktree_dir)])
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir, ignore_errors=False)

    surviving = (
        sorted(str(p.relative_to(REPO_ROOT)) for p in evidence_dir.rglob("*") if p.is_file())
        if evidence_dir.exists()
        else []
    )
    out = {
        "run_id": run_id,
        "scratch_removed": not scratch_dir.exists(),
        "evidence_dir": str(evidence_dir),
        "surviving_evidence_count": len(surviving),
        "surviving_evidence_files": surviving,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="DiffIP verification harness")
    sub = ap.add_subparsers(dest="sub", required=True)

    p_doc = sub.add_parser("doctor", help="Read-only environment and repo readiness check")
    p_doc.add_argument("--json", action="store_true")
    p_doc.add_argument("--worktree", default="")
    p_doc.set_defaults(func=cmd_doctor)

    p_sw = sub.add_parser("setup-worktree", help="Create isolated scratch worktree and data dir")
    p_sw.add_argument("--run-id", required=True)
    p_sw.set_defaults(func=cmd_setup_worktree)

    p_s0 = sub.add_parser("seed-stage0", help="Create synthetic Stage 0 .npz scaffolding")
    p_s0.add_argument("--data-dir", required=True)
    p_s0.add_argument("--dim", type=int, default=32)
    p_s0.set_defaults(func=cmd_seed_stage0)

    p_s1 = sub.add_parser("seed-stage1", help="Create synthetic Stage 1 .npz scaffolding")
    p_s1.add_argument("--data-dir", required=True)
    p_s1.add_argument("--variant", default="brd_raw_0.05")
    p_s1.add_argument("--dim", type=int, default=32)
    p_s1.set_defaults(func=cmd_seed_stage1)

    p_run = sub.add_parser("run", help="Execute a command and save evidence")
    p_run.add_argument("--run-id", required=True)
    p_run.add_argument("--feature", required=True)
    p_run.add_argument("--cwd", default="")
    p_run.add_argument("--data-dir", default="")
    p_run.add_argument("--models-dir", default="")
    p_run.add_argument("--copy-out", action="append", default=[])
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)
    p_run.set_defaults(func=cmd_run)

    p_cl = sub.add_parser("cleanup", help="Remove scratch/worktree for run-id (preserves evidence)")
    p_cl.add_argument("--run-id", required=True)
    p_cl.set_defaults(func=cmd_cleanup)

    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

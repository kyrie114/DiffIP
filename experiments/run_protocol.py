"""Run all four experiments from docs/EXPERIMENTAL_PROTOCOL.md on cached data.

Reads per-model similarity scores and pre-computed results from the repo's
frozen JSON artifacts and produces a consolidated protocol-compliance report.

Usage:
    python experiments/run_protocol.py               # run all experiments
    python experiments/run_protocol.py --exp 1       # run only experiment 1
    python experiments/run_protocol.py --out report.json

CPU-only. Missing cache files cause the corresponding experiment to be
skipped with a warning, not a crash.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

# ── Paths ───────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

V4 = _ROOT / "experiments" / "v4"
V5 = _ROOT / "experiments" / "v5"

# ── Protocol constants (must match EXPERIMENTAL_PROTOCOL.md) ─────────────────
SEEDS = [0, 1, 2]           # generator seed indices
CAL_SEED = 0                 # calibration seed (k0=123)
EVAL_SEEDS = [1, 2]          # evaluation seeds (1123, 2123)
N_PROMPTS = 32
N_DRAWS = 128
PCA_DIMS = 8
SIGMA = 2e-3

# Negative pool for 20-direction calibration
NEG_POOL = ["neg_llama1_7b", "neg_qwen2_5_7b", "neg_llama3_8b",
            "neg_baichuan_7b", "neg_mpt_7b"]

# Acceptance groups (from protocol)
GROUP_A = ["neg_pruned_sparsegpt", "neg_pruned_wanda", "neg_pruned_gblm"]  # 3 pruning
GROUP_B = ["fine_tune", "weight_perm", "rep_perm", "scale", "prune_dpoff"]  # SFT + disguises
# Chinese CPT (derivative_cn) is scored but NOT in either acceptance group

# Four-base families
FOUR_BASES = {"baseA": "Llama-2-7B", "baseB": "Meta-Llama-3-8B",
              "baseC": "Qwen3-8B-Base", "baseD": "MPT-7B"}

# Camouflage attacks
CAMOUFLAGE_ATTACKS = ["perm", "aniso_scale", "rot_rmsnorm"]


# ── Helpers ─────────────────────────────────────────────────────────────────

def load_scores(name: str) -> dict[tuple[int, int], float]:
    """Load {(prompt, seed): similarity} at N=128, d=8 from a score file."""
    path = V4 / "scores" / f"main_{name}.json"
    if not path.exists():
        return {}
    rows = json.loads(path.read_text())
    out = {}
    for r in rows:
        if r.get("N") == N_DRAWS and r.get("dims") == PCA_DIMS:
            out[(r["prompt"], r["seed_set"])] = r["similarity"]
    return out


def margins(suspect: dict, anchor: dict, seed: int) -> np.ndarray:
    """Per-prompt margin Δ = S(suspect) − S(anchor) on a given seed."""
    keys = sorted(k for k in suspect if k[1] == seed and k in anchor)
    return np.array([suspect[k] - anchor[k] for k in keys])


# ── Experiment 1: 20-Direction Open-Set Calibration ─────────────────────────

def run_exp1() -> dict | None:
    print("\n" + "=" * 60)
    print("Experiment 1: 20-Direction Open-Set Calibration (Llama-2-7B)")
    print("=" * 60)

    # Load all score grids
    grids = {}
    for name in NEG_POOL + GROUP_A + GROUP_B:
        g = load_scores(name)
        if g:
            grids[name] = g
    if len(grids) < len(NEG_POOL):
        print(f"  SKIP: need all {len(NEG_POOL)} negatives, got {len(grids)}")
        return None

    results = {"directions": [], "summary": {}}
    total_decisions = 0
    total_correct = 0
    total_fp = 0
    total_neg_eval = 0
    passing = 0

    for anchor, heldout in itertools.permutations(NEG_POOL, 2):
        if anchor not in grids or heldout not in grids:
            continue

        # Threshold: max margin of heldout on calibration seed
        heldout_margins_cal = margins(grids[heldout], grids[anchor], CAL_SEED)
        threshold = float(heldout_margins_cal.max())

        dir_result = {
            "anchor": anchor,
            "heldout": heldout,
            "threshold": threshold,
            "seeds": {},
            "pass": True,
        }

        for eval_seed in EVAL_SEEDS:
            # FPR: heldout margins on eval seed vs threshold
            heldout_margins = margins(grids[heldout], grids[anchor], eval_seed)
            fp = int((heldout_margins >= threshold).sum())
            fpr = fp / max(len(heldout_margins), 1)

            # Other negatives (excluding anchor and heldout) for pooled FPR
            other_negs = [n for n in NEG_POOL if n not in (anchor, heldout)]
            pooled_fp = 0
            pooled_total = 0
            for neg in other_negs:
                if neg in grids:
                    nm = margins(grids[neg], grids[anchor], eval_seed)
                    pooled_fp += int((nm >= threshold).sum())
                    pooled_total += len(nm)
            pooled_fpr = pooled_fp / max(pooled_total, 1)

            # Recall per acceptance group
            recall_a = _group_recall(GROUP_A, grids, anchor, threshold, eval_seed)
            recall_b = _group_recall(GROUP_B, grids, anchor, threshold, eval_seed)

            # Pass criteria
            seed_pass = recall_a >= 0.90 and recall_b >= 0.90 and pooled_fpr <= 0.10
            dir_result["pass"] = dir_result["pass"] and seed_pass
            dir_result["seeds"][str(eval_seed)] = {
                "fpr": fpr,
                "pooled_fpr": pooled_fpr,
                "recall_a": recall_a,
                "recall_b": recall_b,
                "pass": seed_pass,
            }

            # Aggregate stats
            total_decisions += len(heldout_margins)
            total_fp += fp
            total_neg_eval += len(heldout_margins)

        if dir_result["pass"]:
            passing += 1
        results["directions"].append(dir_result)

        print(f"  {anchor:>20} → {heldout:<20} τ={threshold:.4f} "
              f"pass={dir_result['pass']}")

    n_dir = len(results["directions"])
    accuracy = 1.0 - (total_fp / max(total_neg_eval, 1)) if total_neg_eval else 0
    results["summary"] = {
        "n_directions": n_dir,
        "passing": passing,
        "accuracy_proxy": accuracy,
        "total_eval_decisions": total_neg_eval,
    }
    print(f"\n  Results: {passing}/{n_dir} directions pass, "
          f"pooled FPR={total_fp}/{total_neg_eval}={1-accuracy:.4f}")
    return results


def _group_recall(group: list[str], grids: dict, anchor: str,
                   threshold: float, seed: int) -> float:
    hits = 0
    total = 0
    for name in group:
        if name not in grids:
            continue
        m = margins(grids[name], grids[anchor], seed)
        hits += int((m >= threshold).sum())
        total += len(m)
    return hits / max(total, 1)


# ── Experiment 2: Four-Base Normalized Main Table ───────────────────────────

def run_exp2() -> dict | None:
    print("\n" + "=" * 60)
    print("Experiment 2: Four-Base Normalized Main Table")
    print("=" * 60)

    path = V5 / "sota_scores" / "summary_metrics.json"
    if not path.exists():
        print("  SKIP: summary_metrics.json not found")
        return None

    d = json.loads(path.read_text())
    per_base = d.get("per_base_role", {})

    result = {"bases": {}, "aggregate": {}}
    all_aucs = []
    all_tprs = []

    for base_id, base_name in FOUR_BASES.items():
        if base_id not in per_base:
            continue
        base_data = per_base[base_id]
        base_aucs = []
        base_tprs = []

        for role in ["pruning", "quantization", "sft", "domain"]:
            if role not in base_data:
                continue
            ours = base_data[role].get("Ours", {})
            auc = ours.get("auc")
            tpr = ours.get("tpr_at_5fpr")
            if auc is not None:
                base_aucs.append(auc)
            if tpr is not None:
                base_tprs.append(tpr)

        if base_aucs:
            result["bases"][base_id] = {
                "name": base_name,
                "auc_mean": float(np.mean(base_aucs)),
                "auc_std": float(np.std(base_aucs)),
                "tpr_mean": float(np.mean(base_tprs)) if base_tprs else None,
                "tpr_std": float(np.std(base_tprs)) if base_tprs else None,
            }
            all_aucs.extend(base_aucs)
            all_tprs.extend(base_tprs)
            print(f"  {base_id} ({base_name}): AUC={np.mean(base_aucs):.4f}±{np.std(base_aucs):.4f} "
                  f"TPR@5%={np.mean(base_tprs):.4f}" if base_tprs else "")

    if all_aucs:
        result["aggregate"] = {
            "auc_mean": float(np.mean(all_aucs)),
            "auc_std": float(np.std(all_aucs)),
            "tpr_mean": float(np.mean(all_tprs)),
            "tpr_std": float(np.std(all_tprs)),
        }
        print(f"\n  Aggregate: AUC={np.mean(all_aucs):.4f}±{np.std(all_aucs):.4f}")

    return result


# ── Experiment 3: Camouflage/White-Box Robustness ───────────────────────────

def run_exp3() -> dict | None:
    print("\n" + "=" * 60)
    print("Experiment 3: Camouflage/White-Box Robustness")
    print("=" * 60)

    path = V5 / "sota_scores" / "camouflage_test.json"
    if not path.exists():
        print("  SKIP: camouflage_test.json not found")
        return None

    d = json.loads(path.read_text())
    result = {"methods": {}}

    for method in ["Ours", "REEF", "HuRef", "AWM"]:
        if method not in d:
            continue
        m_data = d[method]
        retention = {}
        clean_score = m_data.get("clean", {}).get("mean", 1.0)

        for attack_key in ["perm", "aniso_scale", "rot_rmsnorm", "weight_perm", "rep_perm", "scale"]:
            if attack_key in m_data:
                attack_score = m_data[attack_key].get("mean", 0)
                ratio = attack_score / max(clean_score, 1e-12)
                retention[attack_key] = {
                    "score": attack_score,
                    "retention": ratio,
                }

        result["methods"][method] = {
            "clean_mean": clean_score,
            "retention": retention,
        }
        for ak, av in retention.items():
            print(f"  {method:>6} {ak:>15}: {av['retention']:.3f}")

    return result


# ── Experiment 4: Ablation Studies ──────────────────────────────────────────

def run_exp4() -> dict | None:
    print("\n" + "=" * 60)
    print("Experiment 4: Ablation Studies")
    print("=" * 60)

    result = {}

    # Stage 0: clean vs residual
    stage0_path = V5 / "sota_scores" / "exp_clean_vs_residual_result.json"
    if stage0_path.exists():
        d = json.loads(stage0_path.read_text())
        result["stage0"] = d
        print("  Stage 0 (clean vs residual): loaded")
    else:
        print("  Stage 0: SKIP (not found)")

    # 2x2 mechanism decomposition
    mech_path = V5 / "sota_scores" / "mechanism_2x2.json"
    if mech_path.exists():
        d = json.loads(mech_path.read_text())
        result["mechanism_2x2"] = d
        print("  Mechanism 2×2: loaded")
    else:
        print("  Mechanism 2×2: SKIP (not found)")

    return result if result else None


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp", type=int, choices=[1, 2, 3, 4], default=None,
                    help="Run only one experiment")
    ap.add_argument("--out", type=str, default=None,
                    help="Output JSON path (default: printed only)")
    a = ap.parse_args()

    report = {"protocol": "PertGeo / LLMIP — EXPERIMENTAL_PROTOCOL.md",
              "params": {"N_prompts": N_PROMPTS, "seeds": SEEDS, "N_draws": N_DRAWS,
                          "pca_dims": PCA_DIMS, "sigma": SIGMA}}

    runners = {
        1: run_exp1,
        2: run_exp2,
        3: run_exp3,
        4: run_exp4,
    }

    targets = [a.exp] if a.exp else [1, 2, 3, 4]
    for exp_num in targets:
        fn = runners[exp_num]
        try:
            result = fn()
            report[f"exp{exp_num}"] = result if result else {"status": "skipped"}
        except Exception as e:
            report[f"exp{exp_num}"] = {"status": "error", "error": str(e)}
            print(f"  ERROR: {e}")

    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\nReport written to {a.out}")
    else:
        print("\n" + "=" * 60)
        print("Report (not saved — use --out to write):")
        print(json.dumps(report, indent=2, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()

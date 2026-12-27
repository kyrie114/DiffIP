#!/usr/bin/env python3
"""Verify key LLMIP paper metrics against frozen JSON artifacts in experiments/v5/sota_scores."""
import json
from pathlib import Path

base = Path(__file__).resolve().parent.parent / "experiments" / "v5" / "sota_scores"
sm = json.loads((base / "summary_metrics.json").read_text(encoding="utf-8"))

print("=== AUC by Role (4-base normalized S_norm) ===")
for role in ["pruning", "quantization", "finetune", "domain"]:
    d = sm["by_role_aggregated"][role]
    ours = d.get("Ours", {}).get("auc_mean", 0)
    reef = d.get("REEF", {}).get("auc_mean", 0)
    huref = d.get("HuRef", {}).get("auc_mean", 0)
    awm = d.get("AWM", {}).get("auc_mean", 0)
    print(f"{role:15s} Ours={ours:.4f}  REEF={reef:.4f}  HuRef={huref:.4f}  AWM={awm:.4f}")
    if max(reef, huref, awm) > ours:
        winner = "REEF" if reef > ours else ("HuRef" if huref > ours else "AWM")
        print(f"  ^^^ {winner} higher!")

print()
print("=== Camouflage Test (Table III) ===")
cam = sm["camouflage_test"]
for method in ["Ours", "REEF", "HuRef", "AWM"]:
    if method in cam:
        d = cam[method]
        vals = {k: d.get(k, {}).get("mean", 0) for k in ["clean", "perm", "aniso_scale", "rot_rmsnorm"]}
        print(f"{method:8s} clean={vals['clean']:.4f}  perm={vals['perm']:.4f}  aniso={vals['aniso_scale']:.4f}  rot={vals['rot_rmsnorm']:.4f}")

print()
print("=== matched_rule.json (20-direction raw S) ===")
mr = json.loads((base / "matched_rule.json").read_text(encoding="utf-8"))
for method in ["ours", "perturb_cka", "reef"]:
    d = mr[method]
    auc_mean = d.get("auc_mean", 0)
    n_dirs = d.get("n_directions", 20)
    n_pass = d.get("n_pass", n_dirs - len(d.get("failed", [])))
    acc = d.get("accuracy", 0)
    fpr = d.get("fpr", 0)
    print(f"{method:15s} acc={acc*100:.2f}%  fpr={fpr*100:.2f}%  auc_mean={auc_mean:.4f}  n_pass={n_pass}/{n_dirs}")

mrn_path = base / "matched_rule_norm.json"
if mrn_path.exists():
    print()
    print("=== matched_rule_norm.json (20-direction S_norm) ===")
    mrn = json.loads(mrn_path.read_text(encoding="utf-8"))
    d = mrn["ours_norm"]
    print(
        f"ours_norm       acc={d['accuracy']*100:.2f}% ({d['tp']+d['tn']}/{d['n']})  "
        f"rec={d['recall']*100:.2f}% ({d['tp']}/{d['tp']+d['fn']})  "
        f"fpr={d['fpr']*100:.2f}% ({d['fp']}/{d['fp']+d['tn']})  "
        f"auc_min/max={d['auc_min']:.4f}/{d['auc_max']:.4f}  "
        f"n_pass={d['n_pass']}/{d['n_directions']}  failed={d['failed']}"
    )

pcc_path = base / "perturb_cka_camouflage.json"
if pcc_path.exists():
    print()
    print("=== perturb_cka_camouflage.json ===")
    pcc = json.loads(pcc_path.read_text(encoding="utf-8"))
    for key in ["full_d_cka_centered", "full_d_cka_std", "pca8_cka_centered", "pca8_cka_std"]:
        if key in pcc:
            d = pcc[key]
            ret = d["retention_vs_clean"]
            print(
                f"{key:21s} clean={d['clean']['mean']:.4f}  "
                f"perm={d['perm']['mean']:.4f} ({ret['perm']*100:.1f}%)  "
                f"aniso={d['aniso_scale']['mean']:.4f} ({ret['aniso_scale']*100:.1f}%)  "
                f"rot={d['rot_rmsnorm']['mean']:.4f} ({ret['rot_rmsnorm']*100:.1f}%)"
            )

fuse_path = base / "exp_fusellm_rescore_result.json"
if fuse_path.exists():
    print()
    print("=== exp_fusellm_rescore_result.json ===")
    fuse = json.loads(fuse_path.read_text(encoding="utf-8"))
    print(f"frozen_v5: raw={fuse['frozen_v5_raw_mean']:.4f}  norm={fuse['frozen_v5_norm_mean']:.4f}")
    for row in fuse["rows"]:
        print(f"  {row['suspect']} vs {row['victim']}: raw={row['raw_mean']:.4f}  norm={row['norm_mean']:.4f}")

pb_path = base / "exp_prompt_budget_result.json"
if pb_path.exists():
    print()
    print("=== exp_prompt_budget_result.json (core_20) ===")
    pb = json.loads(pb_path.read_text(encoding="utf-8"))
    for row in pb["core_20"]:
        print(f"  P={row['n_prompt']:2d}: pass={row['n_pass']}/{row['n_directions']}  seed_drift_fpr={row['mean_held_fpr']*100:.2f}%")

ep_path = base / "p0_expanded_pool_result.json"
if ep_path.exists():
    print()
    print("=== p0_expanded_pool_result.json (deduplicated check) ===")
    ep = json.loads(ep_path.read_text(encoding="utf-8"))
    negs9 = [k for k in ep["ours"] if k.startswith("neg_")]
    negs8 = [k for k in negs9 if k != "neg_starling_7b"]
    m9 = sum(ep["ours"][k]["frozen20_mean_hit_rate"] for k in negs9) / len(negs9)
    m8 = sum(ep["ours"][k]["frozen20_mean_hit_rate"] for k in negs8) / len(negs8)
    print(f"9-neg mean FPR={m9*100:.2f}%  |  8-family (excl Starling-7B) mean FPR={m8*100:.2f}%")

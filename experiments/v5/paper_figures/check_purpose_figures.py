#!/usr/bin/env python3
"""Verify purpose-figure inputs against frozen headline numbers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SOTA = ROOT / "experiments/v5/sota_scores"
V4 = ROOT / "experiments/v4/results"
FIG = ROOT / "paper_overleaf/figures/by_purpose"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    mr = load(SOTA / "matched_rule.json")
    pool = load(SOTA / "exp_usable_pool_result.json")
    budget = load(SOTA / "exp_prompt_budget_result.json")
    camo = load(SOTA / "camouflage_test.json")
    sm = load(SOTA / "summary_metrics.json")
    stage0 = load(SOTA / "exp_clean_vs_residual_result.json")
    roc = load(V4 / "exp_b_roc_even4.json")
    tok = load(SOTA / "exp_tokenizer_split_result.json")
    synth = load(SOTA / "exp_synthetic_invariance_result.json")
    fuse = load(SOTA / "exp_fusellm_rescore_result.json")

    checks = []

    def ok(name, cond, detail):
        checks.append((name, bool(cond), detail))

    ok("20-dir acc", abs(mr["ours"]["accuracy"] - 0.9903645833333333) < 1e-12, mr["ours"]["accuracy"])
    ok("20-dir pass", mr["ours"]["n_pass"] == 18, mr["ours"]["n_pass"])
    ok("210 max1", pool["n_directions"] - pool["n_failed"] == 192, pool["n_failed"])
    ok("210 max2", pool["max2_n_failed"] == 0, pool["max2_n_failed"])
    fprs = [h["fpr"] for d in pool["directions"] for h in d["held"]]
    ok("210 fpr", abs(float(np.mean(fprs)) - 0.029538690476190475) < 1e-12, float(np.mean(fprs)))
    ok("budget 32 210", budget["full_210"][-1]["n_pass"] == 192, budget["full_210"][-1])
    ok("rot retention raw", abs(camo["Ours"]["raw_mse"]["rot_rmsnorm"]["mean"] / camo["Ours"]["raw_mse"]["clean"]["mean"] - 0.99765) < 2e-3,
       camo["Ours"]["raw_mse"]["rot_rmsnorm"]["mean"] / camo["Ours"]["raw_mse"]["clean"]["mean"])
    ok("prune auc", abs(sm["by_role_aggregated"]["pruning"]["Ours"]["auc_mean"] - 0.9995336784887566) < 1e-12,
       sm["by_role_aggregated"]["pruning"]["Ours"]["auc_mean"])
    gap = stage0["Q1"]["cka_std"]["gap_residual"] / stage0["Q1"]["cka_std"]["gap_c32"]
    ok("stage0 8.3x", abs(gap - 8.288) < 0.02, gap)
    ok("distill auc", abs(roc["cross_line_and_distill_misuse"]["distill_vs_control"]["auc"] - 0.4934895833333333) < 1e-12,
       roc["cross_line_and_distill_misuse"]["distill_vs_control"]["auc"])
    ok("swap preserved", tok["vocab_swap"]["split"]["preserved"]["wins"] == 24
       and tok["vocab_swap"]["split"]["preserved"]["n_pair"] == 24,
       tok["vocab_swap"]["split"]["preserved"])
    ok("swap changed", tok["vocab_swap"]["split"]["changed"]["wins"] == 11
       and tok["vocab_swap"]["split"]["changed"]["n_pair"] == 72,
       tok["vocab_swap"]["split"]["changed"])
    ok("ext preserved", tok["vocab_ext"]["split"]["preserved"]["wins"] == 96
       and tok["vocab_ext"]["mean"] == 1.0, tok["vocab_ext"]["split"]["preserved"])
    by_case = {r["case"]: r for r in synth["rows"]}
    ok("synth premise", by_case["folded_orthogonal_probe_included"]["min_s_norm"] > 0.999, 
       by_case["folded_orthogonal_probe_included"]["max_fvu"])
    ok("synth unrotated", by_case["folded_orthogonal_probe_unrotated"]["max_fvu"] > 0.3,
       by_case["folded_orthogonal_probe_unrotated"]["max_fvu"])
    cur = next(r for r in fuse["rows"] if r["suspect"] == "v8_panel_fusellm" and r["victim"] == "v8_panel_llama2")
    ok("fusellm current cache", abs(cur["norm_mean"] - 0.7646717944763498) < 1e-12, cur["norm_mean"])

    missing = []
    for folder, stem in [
        ("VA_benign_robustness", "fig_VA_overview"),
        ("VB_openset_fpr", "fig_VB_overview"),
        ("VC_camouflage", "fig_VC_overview"),
        ("VD_mechanism_ablation", "fig_VD_overview"),
        ("VE_efficiency", "fig_VE_overview"),
        ("VI_boundaries", "fig_VI_overview"),
    ]:
        for ext in (".pdf", ".png"):
            path = FIG / folder / f"{stem}{ext}"
            if not path.exists() or path.stat().st_size < 1000:
                missing.append(str(path))
    ok("figure files", not missing, missing)

    failed = [c for c in checks if not c[1]]
    for name, passed, detail in checks:
        print(("PASS" if passed else "FAIL"), name, detail)
    if failed:
        raise SystemExit(f"{len(failed)} checks failed")
    print("all checks passed")


if __name__ == "__main__":
    main()

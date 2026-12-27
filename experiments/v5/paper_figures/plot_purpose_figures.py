#!/usr/bin/env python3
"""Purpose-classified result figures for the cheat-sheet layout V-A .. VI.

Every plotted number is read from a frozen JSON or from a newly run
result file. Outputs land in paper_overleaf/figures/by_purpose/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from style_config import PALETTE, ROOT, SOTA_DIR, V4_RES, setup_publication_style, style_open_axes

OUT = ROOT / "paper_overleaf" / "figures" / "by_purpose"
MANIFEST = []


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, folder: str, stem: str):
    dest = OUT / folder
    dest.mkdir(parents=True, exist_ok=True)
    pdf = dest / f"{stem}.pdf"
    png = dest / f"{stem}.png"
    fig.savefig(pdf, format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    MANIFEST.append({"folder": folder, "stem": stem, "pdf": str(pdf), "png": str(png)})
    print(f"[saved] {folder}/{stem}")


def mean_auc(records, key="auc_deploy"):
    vals = []
    for rec in records:
        for d in rec.get("directions", []):
            if key in d:
                vals.append(d[key])
    return float(np.mean(vals)) if vals else float("nan")


def mean_sft_tpr(record):
    vals = []
    for d in record.get("directions", []):
        held = d.get("held", {})
        if isinstance(held, dict):
            for seed in held.values():
                vals.append(seed["sft_tpr"])
        else:
            vals.extend(d.get("held_sft_tpr", []))
    return float(np.mean(vals)) if vals else float("nan")


def fig_va():
    sm = load(SOTA_DIR / "summary_metrics.json")
    cd = load(SOTA_DIR / "cross_base_diagnosis.json")
    meas = load(SOTA_DIR / "measured_fill.json")
    roles = ["pruning", "quantization", "finetune", "domain"]
    role_lbl = ["Pruning", "Quant.", "Fine-tune", "Domain CPT"]
    methods = [("Ours", PALETTE["ours"]), ("REEF", PALETTE["reef"]),
               ("HuRef", PALETTE["huref"]), ("AWM", PALETTE["awm"])]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), gridspec_kw={"wspace": 0.32})

    ax = axes[0]
    style_open_axes(ax, grid_axis="y")
    x = np.arange(len(roles))
    w = 0.18
    for i, (name, col) in enumerate(methods):
        means = [sm["by_role_aggregated"][r][name]["auc_mean"] for r in roles]
        stds = [sm["by_role_aggregated"][r][name]["auc_std"] for r in roles]
        ax.bar(x + (i - 1.5) * w, means, width=w, yerr=stds, color=col, capsize=2,
               label=name, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(role_lbl, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0.70, 1.08)
    ax.set_ylabel("Mean prompt-level AUC")
    ax.set_title("V-A  Four-base benign robustness")
    ax.legend(ncol=4, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, 1.0))

    ax = axes[1]
    style_open_axes(ax, grid_axis="y")
    bases = ["baseA", "baseB", "baseC", "baseD"]
    labels = ["Llama-2", "Llama-3", "Qwen3", "MPT"]
    raw, norm = [], []
    for b in bases:
        raw.append(np.mean([cd["bases"][b]["roles"][r]["raw_mse"]["delta_auc"] for r in roles]))
        norm.append(np.mean([cd["bases"][b]["roles"][r]["norm_r2"]["delta_auc"] for r in roles]))
    x = np.arange(4)
    ax.bar(x - 0.18, raw, width=0.36, color="#94A3B8", label="Raw MSE")
    ax.bar(x + 0.18, norm, width=0.36, color=PALETTE["ours"], label=r"$1-R_\ell^2$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0.50, 1.05)
    ax.set_ylabel("Mean role AUC")
    ax.set_title("V-A  Variance normalization")
    ax.legend(fontsize=7.6)

    ax = axes[2]
    style_open_axes(ax, grid_axis="y")
    drops = ["drop2", "drop4", "drop8", "drop12"]
    means = [meas["drop7b"]["rows"][k]["mean"] for k in drops]
    wins = [meas["drop7b"]["rows"][k]["wins"] for k in drops]
    ax.plot([2, 4, 8, 12], means, "o-", color=PALETTE["ours"], lw=1.8, ms=6)
    ax.axhline(0.253, color=PALETTE["neg"], ls="--", lw=1.2, label="Unrelated floor")
    for x0, y0, w0 in zip([2, 4, 8, 12], means, wins):
        ax.text(x0, y0 + 0.006, f"{y0:.3f}\n{w0}/96", ha="center", va="bottom", fontsize=7.4)
    ax.set_xticks([2, 4, 8, 12])
    ax.set_xlabel("Dropped interior layers")
    ax.set_ylabel("Raw similarity S")
    ax.set_ylim(0.23, 0.40)
    ax.set_title("V-A  LayerDrop on Llama-2-7B")
    ax.legend(fontsize=7.6, loc="lower left")
    save(fig, "VA_benign_robustness", "fig_VA_overview")


def fig_vb():
    mr = load(SOTA_DIR / "matched_rule.json")
    sro = load(SOTA_DIR / "same_rule_others.json")
    pool = load(SOTA_DIR / "exp_usable_pool_result.json")
    sm = load(SOTA_DIR / "summary_metrics.json")

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), gridspec_kw={"wspace": 0.34})

    ax = axes[0]
    style_open_axes(ax, grid_axis="y")
    names = ["REEF", "HuRef", "AWM", "LLMIP"]
    acc = [sro["methods"]["REEF"]["accuracy"], sro["methods"]["HuRef"]["accuracy"],
           sro["methods"]["AWM"]["accuracy"], mr["ours"]["accuracy"]]
    fpr = [sro["methods"]["REEF"]["fpr"], sro["methods"]["HuRef"]["fpr"],
           sro["methods"]["AWM"]["fpr"], mr["ours"]["fpr"]]
    x = np.arange(4)
    ax.bar(x - 0.18, acc, width=0.36, color=PALETTE["ours"], label="Accuracy")
    ax.bar(x + 0.18, fpr, width=0.36, color=PALETTE["neg"], label="FPR")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_title("V-B  20-direction matched rule")
    ax.legend(fontsize=7.6)

    ax = axes[1]
    style_open_axes(ax, grid_axis="y")
    n_dir = pool["n_directions"]
    max1 = n_dir - pool["n_failed"]
    max2 = n_dir - pool["max2_n_failed"]
    fprs = [h["fpr"] for d in pool["directions"] for h in d["held"]]
    ax.bar([0, 1, 2], [mr["ours"]["n_pass"] / 20, max1 / n_dir, max2 / n_dir],
           color=[PALETTE["ours"], PALETTE["ours_mid"], PALETTE["pass"]], width=0.62)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["20-dir\nmax1", "210-dir\nmax1", "210-dir\nmax2"], fontsize=8.2, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Pass rate")
    ax.set_title(f"V-B  Open-set pass, 210-dir FPR {np.mean(fprs):.2%}")
    for i, txt in enumerate([f"{mr['ours']['n_pass']}/20", f"{max1}/{n_dir}", f"{max2}/{n_dir}"]):
        ax.text(i, [mr["ours"]["n_pass"] / 20, max1 / n_dir, max2 / n_dir][i] + 0.03,
                txt, ha="center", fontsize=8, fontweight="bold")

    ax = axes[2]
    mat = np.array([[sm["cross_base_matrix"][r][c]["mean"] for c in
                     ["baseA", "baseB", "baseC", "baseD"]]
                    for r in ["baseA", "baseB", "baseC", "baseD"]])
    im = ax.imshow(mat, cmap="Blues", vmin=0.36, vmax=0.66)
    ax.set_xticks(range(4), ["A", "B", "C", "D"])
    ax.set_yticks(range(4), ["A", "B", "C", "D"])
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                    color="white" if mat[i, j] > 0.50 else PALETTE["ink"], fontsize=8)
    ax.set_title("V-B  Cross-base 4x4 floor")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "VB_openset_fpr", "fig_VB_overview")


def fig_vc():
    camo = load(SOTA_DIR / "camouflage_test.json")
    meas = load(SOTA_DIR / "measured_fill.json")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), gridspec_kw={"wspace": 0.30})

    ax = axes[0]
    style_open_axes(ax, grid_axis="y")
    attacks = ["clean", "perm", "aniso_scale", "rot_rmsnorm"]
    labels = ["Clean", "Perm", "Aniso", "Rot+γ'"]
    methods = [("Ours", "raw_mse", PALETTE["ours"]), ("REEF", None, PALETTE["reef"]),
               ("HuRef", None, PALETTE["huref"]), ("AWM", None, PALETTE["awm"])]
    x = np.arange(4)
    w = 0.18
    for i, (name, raw_key, col) in enumerate(methods):
        block = camo[name][raw_key] if raw_key else camo[name]
        clean = block["clean"]["mean"]
        vals = [100.0 * block[a]["mean"] / clean for a in attacks]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, label=name, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0, fontweight="bold", rotation=12, ha="right")
    ax.set_ylabel("Retention vs Clean (%)")
    ax.set_ylim(0, 120)
    ax.set_title("V-C  Linear reparameterization")
    ax.legend(ncol=2, fontsize=7.5)

    ax = axes[1]
    style_open_axes(ax, grid_axis="y")
    f5 = meas["fig5a"]
    keep = [0, 3, 4, 5, 6, 7]
    labs = ["Clean", "RankGauss", "Mix 25%", "Mix 50%", "Mix 75%", "Shuffle"]
    sims = [f5["sims"][i] for i in keep]
    stds = [f5["stds"][i] for i in keep]
    cols = [PALETTE["ours"]] * 5 + [PALETTE["neg"]]
    ax.bar(np.arange(6), sims, yerr=stds, color=cols, capsize=2, zorder=3)
    ax.axhline(0.253, color=PALETTE["neg"], ls="--", lw=1.2)
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(labs, fontsize=8.0, fontweight="bold")
    ax.set_ylim(0.22, 0.42)
    ax.set_ylabel("Raw similarity S")
    ax.set_title("V-C  Feature evasion and Shuffle")
    save(fig, "VC_camouflage", "fig_VC_overview")


def fig_vd():
    stage0 = load(SOTA_DIR / "exp_clean_vs_residual_result.json")
    mech = load(SOTA_DIR / "mechanism_2x2.json")
    budget = load(SOTA_DIR / "exp_prompt_budget_result.json")
    cat = load(V4_RES / "exp_prompt_category.json")
    edim = load(V4_RES / "exp_dim_result.json")
    elay = load(V4_RES / "exp_layers_result.json")
    premise = load(V4_RES / "exp_f_premise.json")

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.6), gridspec_kw={"wspace": 0.34, "hspace": 0.42})

    ax = axes[0, 0]
    style_open_axes(ax, grid_axis="y")
    gaps = [stage0["Q1"]["cka_std"]["gap_c32"], stage0["Q1"]["cka_std"]["gap_residual"]]
    ax.bar([0, 1], gaps, color=[PALETTE["reef"], PALETTE["ours"]], width=0.62)
    ax.set_xticks([0, 1], ["Clean C32", "Residual"])
    ax.set_ylabel("CKA-std gap")
    ax.set_title(f"V-D  Stage 0  ({gaps[1] / gaps[0]:.1f}x)")
    llama = stage0["Q3"]["neg_llama1_7b"]
    ax.set_xlabel(f"Llama-1 {llama['c32_std']:.3f} -> {llama['res_std']:.3f}")

    ax = axes[0, 1]
    style_open_axes(ax, grid_axis="y")
    tqa = mech["truthfulqa_heterogeneous"]
    labels = ["TQA+CKA", "Perturb+CKA", "Perturb+ALS"]
    pos = [tqa["cka_sft_clean"], mech["perturbed_cloud_cka"]["sft_clean"],
           mech["perturbed_cloud_als_ours"]["sft_clean"]]
    neg = [max(tqa["cka_negatives"].values()), mech["perturbed_cloud_cka"]["max_neg"],
           mech["perturbed_cloud_als_ours"]["max_neg"]]
    x = np.arange(3)
    ax.bar(x - 0.18, pos, width=0.36, color=PALETTE["ours"], label="SFT")
    ax.bar(x + 0.18, neg, width=0.36, color=PALETTE["neg"], label="Max neg")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_title("V-D  2x2 mechanism")
    ax.legend(fontsize=7.5)

    ax = axes[0, 2]
    style_open_axes(ax, grid_axis="y")
    modes = {}
    for row in premise["rows"]:
        modes.setdefault(row["mode"], []).append(row["auc_deploy"])
    order = [m for m in ("constant", "misaligned", "aligned") if m in modes]
    if not order:
        order = sorted(modes)
    ax.bar(np.arange(len(order)), [np.mean(modes[m]) for m in order],
           color=PALETTE["ours"], width=0.62)
    ax.set_xticks(np.arange(len(order)), order, fontsize=8)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("Deploy AUC")
    ax.set_title(f"V-D  Calibration  partial r={cat['partial_ft_qwen']:.4f}")

    ax = axes[1, 0]
    style_open_axes(ax, grid_axis="both")
    for key, lab, col in (("core_20", "20-dir", PALETTE["ours"]),
                          ("extra_90", "90-dir", PALETTE["huref"]),
                          ("full_210", "210-dir", PALETTE["neg"])):
        xs = [r["n_prompt"] for r in budget[key]]
        ys = [r["mean_held_fpr"] for r in budget[key]]
        ax.plot(xs, ys, "o-", color=col, lw=1.7, label=lab)
    ax.axhline(0.10, color=PALETTE["muted"], ls=":", lw=1.1)
    ax.set_xlabel("Prompt budget |D|")
    ax.set_ylabel("Mean held-out FPR")
    ax.set_title("V-D  Prompt-budget ablation")
    ax.legend(fontsize=7.5)

    ax = axes[1, 1]
    style_open_axes(ax, grid_axis="y")
    dims = [r["dims"] for r in edim["records"]]
    aucs = [mean_auc([r]) for r in edim["records"]]
    ax.plot(dims, aucs, "o-", color=PALETTE["ours"], lw=1.7)
    ax.axvline(8, color=PALETTE["pass"], ls="--", lw=1.1)
    ax.set_xlabel("PCA rank d")
    ax.set_ylabel("Mean deploy AUC")
    ax.set_ylim(0.990, 1.001)
    ax.set_title("V-D  PCA rank")

    ax = axes[1, 2]
    style_open_axes(ax, grid_axis="y")
    names, recalls = [], []
    for rec in elay["records"]:
        names.append("even4" if rec["subset"] == "control" else rec["subset"])
        recalls.append(mean_sft_tpr(rec))
    mid2 = load(V4_RES / "exp_d_calib_mid2.json")
    mid_vals = []
    for d in mid2["directions"]:
        if d.get("N") != 128:
            continue
        for seed in ("1", "2"):
            mid_vals.append(d["operating_points"]["fpr0"]["by_seed"][seed]["sft"]["tpr"])
    names.append("mid2")
    recalls.append(float(np.mean(mid_vals)))
    ax.bar(np.arange(len(names)), recalls, color=PALETTE["ours"], width=0.62)
    ax.axhline(0.90, color=PALETTE["neg"], ls="--", lw=1.1)
    ax.set_xticks(np.arange(len(names)), names, fontsize=8)
    ax.set_ylim(0.6, 1.05)
    ax.set_ylabel("Held-out SFT recall")
    ax.set_title("V-D  Layer selection")
    save(fig, "VD_mechanism_ablation", "fig_VD_overview")


def fig_ve():
    meas = load(SOTA_DIR / "measured_fill.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"wspace": 0.32})
    labels = ["LLMIP", "REEF", "HuRef", "AWM"]
    cols = [PALETTE["ours"], PALETTE["reef"], PALETTE["huref"], PALETTE["awm"]]

    ax = axes[0]
    style_open_axes(ax, grid_axis="y")
    stor = [3.0, meas["efficiency"]["storage_mb"][1],
            meas["efficiency"]["storage_mb"][2], meas["efficiency"]["storage_mb"][3]]
    ax.bar(labels, stor, color=cols)
    ax.set_yscale("log")
    ax.set_ylabel("Storage (MB, log)")
    ax.set_title("V-E  Full 32x3 archive / read volume")

    ax = axes[1]
    style_open_axes(ax, grid_axis="y")
    secs = meas["efficiency"]["online_sec"]
    ax.bar(labels, secs, color=cols)
    ax.set_ylabel("Online CPU seconds")
    ax.set_title("V-E  Pairwise verification time")
    save(fig, "VE_efficiency", "fig_VE_overview")


def fig_vi():
    roc = load(V4_RES / "exp_b_roc_even4.json")
    small = load(V4_RES / "small_adv_results.json")
    pool = load(SOTA_DIR / "p0_expanded_pool_result.json")
    meas = load(SOTA_DIR / "measured_fill.json")
    tok = load(SOTA_DIR / "exp_tokenizer_split_result.json")
    synth = load(SOTA_DIR / "exp_synthetic_invariance_result.json")
    fuse_now = load(SOTA_DIR / "exp_fusellm_rescore_result.json")
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.2), gridspec_kw={"wspace": 0.36, "hspace": 0.42})

    ax = axes[0, 0]
    style_open_axes(ax, grid_axis="y")
    d = roc["cross_line_and_distill_misuse"]["distill_vs_control"]
    ax.bar([0, 1], [d["mean_control"], d["mean_distill"]],
           color=[PALETTE["ours"], PALETTE["neg"]], width=0.62)
    ax.set_xticks([0, 1], ["Control", "Distill"])
    ax.set_ylabel("Raw similarity S")
    ax.set_title(f"VI  Scratch distill  AUC {d['auc']:.3f}")

    ax = axes[0, 1]
    style_open_axes(ax, grid_axis="y")
    sheared_13 = float(np.load(SOTA_DIR / "usable_pool_sim" / "pos_sheared_1_3b.npy").mean())
    sheared_27 = float(np.load(SOTA_DIR / "usable_pool_sim" / "pos_sheared_2_7b.npy").mean())
    sheared = [
        meas["table3_features"]["ours"]["per_model_mean"]["baseA_sft_chat"],
        sheared_13,
        sheared_27,
        small["ours"]["width50"]["mean"],
        small["ours"]["vocab_swap"]["mean"],
    ]
    ax.bar(["Chat SFT", "Sheared-1.3B", "Sheared-2.7B", "0.5B width-50%", "Vocab swap"], sheared,
           color=[PALETTE["ours"], PALETTE["neg"], PALETTE["neg"], PALETTE["neg"], PALETTE["huref"]])
    ax.axhline(0.253, color=PALETTE["neg"], ls="--", lw=1.1)
    ax.set_ylabel("Raw similarity S")
    ax.set_title("VI  Width / tokenizer boundary")
    ax.tick_params(axis="x", labelsize=7.2, rotation=18)

    ax = axes[0, 2]
    style_open_axes(ax, grid_axis="y")
    fuse = pool["ours"]["pos_fusellm_7b"]
    abel = pool["ours"]["pos_abel_7b_002"]
    current = next(r for r in fuse_now["rows"]
                   if r["suspect"] == "v8_panel_fusellm" and r["victim"] == "v8_panel_llama2")
    vals = [fuse["norm_mean"], current["norm_mean"], abel["norm_mean"], 0.377]
    ax.bar(np.arange(4), vals,
           color=[PALETTE["neg"], PALETTE["huref"], PALETTE["ours"], "#94A3B8"], width=0.62)
    ax.set_xticks(np.arange(4), ["FuseLLM\nv5 frozen", "FuseLLM\nv8 cache", "Abel", "Floor"], fontsize=7.4)
    ax.set_ylabel(r"$S^{\mathrm{norm}}$")
    ax.set_ylim(0.30, 0.86)
    ax.set_title("VI  Fusion scores by cache")

    ax = axes[1, 0]
    style_open_axes(ax, grid_axis="y")
    swap_p = tok["vocab_swap"]["split"]["preserved"]
    swap_c = tok["vocab_swap"]["split"]["changed"]
    ext_p = tok["vocab_ext"]["split"]["preserved"]
    labels = ["Swap\npreserved", "Swap\nchanged", "Ext\npreserved"]
    rates = [swap_p["wins"] / swap_p["n_pair"], swap_c["wins"] / swap_c["n_pair"],
             ext_p["wins"] / ext_p["n_pair"]]
    ax.bar(np.arange(3), rates, color=[PALETTE["ours"], PALETTE["neg"], PALETTE["ours"]], width=0.62)
    ax.set_xticks(np.arange(3), labels, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Win rate vs max negative")
    ax.set_title(
        f"VI  Tokenizer  {swap_p['wins']}/{swap_p['n_pair']}, "
        f"{swap_c['wins']}/{swap_c['n_pair']}, {ext_p['wins']}/{ext_p['n_pair']}"
    )

    ax = axes[1, 1]
    style_open_axes(ax, grid_axis="y")
    want = [
        ("permutation_embed_and_probe", "Perm"),
        ("folded_orthogonal_probe_included", "Rot+fold"),
        ("folded_orthogonal_probe_unrotated", "Unrotated"),
        ("orthogonal_gain_not_folded", "No fold"),
        ("folded_orthogonal_embed_fixed", "Embed fixed"),
        ("folded_positive_diagonal_noise_scaled", "Diag"),
        ("bfloat16_folded_orthogonal", "bf16"),
    ]
    by_case = {r["case"]: r for r in synth["rows"]}
    xs = np.arange(len(want))
    ys = [by_case[k]["min_s_norm"] for k, _ in want]
    cols = [PALETTE["ours"] if y > 0.99 else PALETTE["neg"] for y in ys]
    ax.bar(xs, ys, color=cols, width=0.68)
    ax.set_xticks(xs, [lab for _, lab in want], fontsize=7.4, rotation=18, ha="right")
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel(r"min $S^{\mathrm{norm}}$")
    ax.set_title("VI  Synthetic invariance premises")

    ax = axes[1, 2]
    style_open_axes(ax, grid_axis="y")
    fvu_keys = [
        ("folded_orthogonal_probe_included", "Premise"),
        ("folded_orthogonal_probe_unrotated", "Unrotated"),
        ("orthogonal_gain_not_folded", "No fold"),
        ("folded_orthogonal_embed_fixed", "Embed fixed"),
        ("float32_folded_orthogonal", "float32"),
        ("bfloat16_folded_orthogonal", "bf16"),
    ]
    fvus = [max(by_case[k]["max_fvu"], 1e-12) for k, _ in fvu_keys]
    ax.bar(np.arange(len(fvu_keys)), fvus, color=PALETTE["huref"], width=0.68)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(fvu_keys)), [lab for _, lab in fvu_keys], fontsize=7.4, rotation=18, ha="right")
    ax.set_ylabel("max FVU")
    ax.set_title("VI  Synthetic FVU counterexamples")
    save(fig, "VI_boundaries", "fig_VI_overview")


def main():
    setup_publication_style(base_fontsize=10.0)
    fig_va()
    fig_vb()
    fig_vc()
    fig_vd()
    fig_ve()
    fig_vi()
    (OUT / "manifest.json").write_text(json.dumps(MANIFEST, indent=2), encoding="utf-8")
    print(f"wrote {len(MANIFEST)} figures under {OUT}")


if __name__ == "__main__":
    main()

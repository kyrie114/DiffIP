"""Clean, minimalist IEEE TIFS figures for the latest 5090 experiments
(matching the airy, zero-clutter style of fig_layerdrop_resilience & fig_efficiency_overhead):
1. fig_variant_panel_detection.{pdf,png}     -- 38 third-party variants & 0/64 zero-FP across 4 bases (IUT+ESF & std)
2. fig_pearson_procrustes_ablation.{pdf,png} -- Camouflage vs. Negative Floor & Probe-Level Collapse
3. fig_v8_aligned_flip_ablation.{pdf,png}    -- Legacy d_flip vs. d_flip_aligned & Safety Margin
4. fig_sigma_pareto_audit.{pdf,png}          -- Perturbation Scale Operating Window & Equal-Budget Readout Pareto
"""
from __future__ import annotations

import shutil
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from style_config import (
    ROOT, SOTA_DIR, PALETTE, setup_publication_style, style_open_axes,
    save_figure, load_json
)
from audit_figures import audit_figure

OVERLEAF_FIG_DIR = ROOT / "paper_overleaf" / "figures"
V8_RES = ROOT / "experiments" / "v8" / "results"


def _v8_json(rel_v8: str) -> Path:
    p_repo = V8_RES / rel_v8
    if not p_repo.exists():
        raise FileNotFoundError(f"Missing repo-local v8 result JSON: {p_repo}")
    return p_repo


def _parse_ratio(val: str) -> tuple[int, int, float]:
    """Parse '201/210' or '27/31 (87.1%)' -> (num, den, pct)."""
    frac = val.split()[0]
    num_s, den_s = frac.split("/")
    num, den = int(num_s), int(den_s)
    return num, den, 100.0 * num / den


# =============================================================================
# FIGURE 1: Clean 1x3 Third-Party Variant Panel + Baseline Head-to-Head
# =============================================================================
def build_fig_variant_panel():
    setup_publication_style(base_fontsize=9.6)
    pv = load_json(_v8_json("panel_verdicts.json"))
    bp = load_json(_v8_json("baseline_panel.json"))
    rows = pv["rows"]
    derived_rows = [r for r in rows if r["expect"] == "derived"]

    # Confirm zero inconclusive under both ESF and single_std
    inc_esf_all = sum(1 for r in rows if r["verdict"] == "inconclusive")
    inc_std_all = sum(1 for r in rows if r["verdict_single_std"] == "inconclusive")
    assert inc_esf_all == 0 and inc_std_all == 0, f"Expected 0 inc, got {inc_esf_all}/{inc_std_all}"

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(9.55, 3.45), dpi=300,
        gridspec_kw={"width_ratios": [1.20, 0.96, 1.18], "wspace": 0.28}
    )

    # ---- Panel (a): Horizontal Recall Bars by Variant Type ----
    style_open_axes(ax_a, grid_axis="x")

    cat_specs = [
        ("Quantization",       lambda r: r["kind"] == "量化"),
        ("Pruning (Same-W)",   lambda r: r["kind"] == "剪枝" and not r["name"].startswith("Sheared-")),
        ("Fine-Tuning / SFT",  lambda r: r["kind"] == "微调"),
        ("Model Merging",      lambda r: r["kind"] == "模型合并"),
        ("Distillation",       lambda r: r["kind"] == "蒸馏"),
        ("Sheared (Width↓)",   lambda r: r["kind"] == "剪枝" and r["name"].startswith("Sheared-")),
    ]

    labels, hits, hits_std, totals, pcts, pcts_std, cols = [], [], [], [], [], [], []
    for lbl, pred in cat_specs:
        sub = [r for r in derived_rows if pred(r)]
        h = sum(1 for r in sub if r["verdict"] == "derived")
        hs = sum(1 for r in sub if r["verdict_single_std"] == "derived")
        t = len(sub)
        p = 100.0 * h / t
        ps = 100.0 * hs / t
        labels.append(lbl)
        hits.append(h)
        hits_std.append(hs)
        totals.append(t)
        pcts.append(p)
        pcts_std.append(ps)
        cols.append(PALETTE["ours"] if p >= 75 else (PALETTE["huref"] if p > 0 else PALETTE["neg"]))

    y = np.arange(len(labels))[::-1].astype(float)
    bh = 0.56
    ax_a.barh(y, [100.0] * len(y), height=bh, color="#F1F5F9", edgecolor="none", zorder=1)
    # Subtle extension where single_std recalls an additional variant
    for yi, p, ps in zip(y, pcts, pcts_std):
        if ps > p:
            ax_a.barh([yi], [ps - p], left=[p], height=bh, color=PALETTE["ours_light"],
                      edgecolor=PALETTE["ours_mid"], lw=0.8, hatch="///", zorder=2)
    ax_a.barh(y, pcts, height=bh, color=cols, edgecolor="#FFFFFF", lw=0.6, zorder=3)

    for yi, h, hs, t, p, c in zip(y, hits, hits_std, totals, pcts, cols):
        lbl_txt = f"{h}/{t} ({p:.0f}%)" if hs == h else f"{h}/{t} ({hs}*)"
        ax_a.text(103.5, yi, lbl_txt,
                  ha="left", va="center", fontsize=9.1, fontweight="bold", color=c)

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax_a.set_xlim(0, 162)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9.0)
    ax_a.set_ylim(-0.6, len(labels) - 0.4)
    ax_a.set_xlabel("Detection Recall (%)", fontsize=9.4, fontweight="bold")
    ax_a.set_title("(a) Recall by Variant Type (n = 38)", fontsize=10.3, fontweight="bold", pad=8)

    # ---- Panel (b): 2-Bar Chart per Base (Same-Width Recall vs Unrelated FPR) ----
    style_open_axes(ax_b, grid_axis="y")

    bases = [
        ("Llama-2-7B",      "Llama-2"),
        ("Meta-Llama-3-8B", "Llama-3"),
        ("Qwen3-8B-Base",   "Qwen3"),
        ("MPT-7B",          "MPT"),
    ]
    sw_rec, sw_rec_std, fp_rate = [], [], []
    sw_lbls, fp_lbls = [], []
    tot_fp = tot_unr = tot_sw_hit = tot_sw_std = tot_sw_all = 0
    for b_key, _ in bases:
        b_der = [r for r in rows if r["base"] == b_key and r["expect"] == "derived"]
        b_sw = [r for r in b_der if (not r["name"].startswith("Sheared-")) and ("TinyLlama" not in r["name"])]
        b_unr = [r for r in rows if r["base"] == b_key and r["expect"] == "unrelated" and r["verdict"] != "接口失败"]
        sw_hit = sum(1 for r in b_sw if r["verdict"] == "derived")
        sw_std = sum(1 for r in b_sw if r["verdict_single_std"] == "derived")
        fp_n = sum(1 for r in b_unr if r["verdict"] == "derived")
        fp_std_n = sum(1 for r in b_unr if r["verdict_single_std"] == "derived")
        assert fp_n == fp_std_n
        tot_fp += fp_n
        tot_unr += len(b_unr)
        tot_sw_hit += sw_hit
        tot_sw_std += sw_std
        tot_sw_all += len(b_sw)

        sw_rec.append(100.0 * sw_hit / len(b_sw))
        sw_rec_std.append(100.0 * sw_std / len(b_sw))
        fp_rate.append(100.0 * fp_n / len(b_unr))
        sw_lbls.append(f"{sw_hit}/{len(b_sw)}" if sw_std == sw_hit else f"{sw_hit}/{len(b_sw)}\n({sw_std}*)")
        fp_lbls.append(f"{fp_n}/{len(b_unr)}")

    assert tot_fp == 0 and tot_unr == 64

    x = np.arange(len(bases))
    w = 0.29
    gap = 0.04
    for xi, v, vs in zip(x - w / 2 - gap, sw_rec, sw_rec_std):
        if vs > v:
            ax_b.bar([xi], [vs - v], bottom=[v], width=w, color=PALETTE["ours_light"],
                     edgecolor=PALETTE["ours_mid"], lw=0.8, hatch="///", zorder=2)
    ax_b.bar(x - w / 2 - gap, sw_rec, width=w, color=PALETTE["ours"], edgecolor="#FFFFFF", lw=0.6,
             label=f"ESF {tot_sw_hit}/{tot_sw_all} (*std {tot_sw_std}/{tot_sw_all})", zorder=3)
    ax_b.bar(x + w / 2 + gap, [2.2] * len(bases), width=w, color=PALETTE["pass"], edgecolor="#FFFFFF", lw=0.6,
             label=f"FPR {tot_fp}/{tot_unr} (0 inc)", zorder=3)

    halo = [pe.withStroke(linewidth=2.2, foreground="#FFFFFF", alpha=0.95)]
    for xi, v, vs, s in zip(x - w / 2 - gap, sw_rec, sw_rec_std, sw_lbls):
        ax_b.text(xi, max(v, vs) + 2.8, s, ha="center", va="bottom", fontsize=9.0,
                  fontweight="bold", color=PALETTE["ours"], linespacing=1.05).set_path_effects(halo)
    for xi, s in zip(x + w / 2 + gap, fp_lbls):
        ax_b.text(xi + 0.03, 4.8, s, ha="center", va="bottom", fontsize=9.0,
                  fontweight="bold", color=PALETTE["pass"]).set_path_effects(halo)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([b[1] for b in bases], fontsize=9.1, fontweight="bold")
    ax_b.set_xlim(-0.62, len(bases) - 0.36)
    ax_b.set_ylim(0, 146)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9.0)
    ax_b.set_ylabel("Rate (%)", fontsize=9.3, fontweight="bold")
    ax_b.set_title("(b) LLMIP per Base (0 inc)", fontsize=10.2, fontweight="bold", pad=8)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), fontsize=8.9,
                frameon=True, borderpad=0.22, handlelength=1.05)

    # ---- Panel (c): Head-to-Head vs. Baselines on Common Valid Pairs ----
    style_open_axes(ax_c, grid_axis="y")
    pv_map = {(r["base"], r["key"]): r["verdict"] for r in rows}
    pv_std_map = {(r["base"], r["key"]): r["verdict_single_std"] for r in rows}
    bp_rows = bp["rows"]
    sw_rows_bp = [
        r for r in bp_rows
        if r["expect"] == "derived"
        and not r["name"].startswith("Sheared-")
        and "TinyLlama" not in r["name"]
    ]
    common_unr = [
        r for r in bp_rows
        if r["expect"] == "unrelated"
        and pv_map[(r["base"], r["key"])] != "接口失败"
        and all(r["methods"][m]["verdict"] != "接口失败" for m in ("REEF", "HuRef", "AWM"))
    ]
    assert len(sw_rows_bp) == 31 and len(common_unr) == 52

    method_specs = [
        ("LLMIP\n(ESF)",  lambda r: pv_map[(r["base"], r["key"])],     PALETTE["ours"]),
        ("LLMIP\n(std*)", lambda r: pv_std_map[(r["base"], r["key"])], PALETTE["ours_mid"]),
        ("REEF†",         lambda r: r["methods"]["REEF"]["verdict"],   PALETTE["ours"]),
        ("HuRef†",        lambda r: r["methods"]["HuRef"]["verdict"],  PALETTE["ours"]),
        ("AWM†",          lambda r: r["methods"]["AWM"]["verdict"],    PALETTE["ours"]),
    ]
    m_labels, m_rec, m_fpr, m_rec_s, m_fpr_s, m_rcols = [], [], [], [], [], []
    for ml, get_v, rcol in method_specs:
        rh = sum(1 for r in sw_rows_bp if get_v(r) == "derived")
        fh = sum(1 for r in common_unr if get_v(r) == "derived")
        m_labels.append(ml)
        m_rec.append(100.0 * rh / len(sw_rows_bp))
        m_fpr.append(100.0 * fh / len(common_unr))
        m_rec_s.append(f"{rh}/{len(sw_rows_bp)}")
        m_fpr_s.append(f"{fh}/{len(common_unr)}")
        m_rcols.append(rcol)

    xc = np.arange(len(m_labels))
    wc = 0.34
    gapc = 0.03
    ax_c.bar(xc - wc / 2 - gapc, m_rec, width=wc, color=m_rcols, edgecolor="#FFFFFF", lw=0.6,
             label="Same-W Recall (n=31)", zorder=3)
    fpr_plot = [max(v, 2.2) for v in m_fpr]
    fpr_cols = [PALETTE["pass"] if v == 0 else PALETTE["neg"] for v in m_fpr]
    ax_c.bar(xc + wc / 2 + gapc, fpr_plot, width=wc, color=fpr_cols, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    # Proxy legend handles so FPR clearly displays red
    leg_c = [
        Patch(facecolor=PALETTE["ours"], edgecolor="#FFFFFF", label="Same-W Recall (n=31)"),
        Patch(facecolor=PALETTE["neg"], edgecolor="#FFFFFF", label="Unrel. FPR (n=52‡)"),
    ]

    for xi, v, s, rc in zip(xc - wc / 2 - gapc, m_rec, m_rec_s, m_rcols):
        ax_c.text(xi, v + 3.0, s, ha="center", va="bottom", fontsize=8.9,
                  fontweight="bold", color=rc).set_path_effects(halo)
    for xi, vp, vf, s in zip(xc + wc / 2 + gapc, fpr_plot, m_fpr, m_fpr_s):
        ax_c.text(xi + 0.01, vp + 3.2, s.split("/")[0], ha="center", va="bottom", fontsize=9.0,
                  fontweight="bold", color=PALETTE["pass"] if vf == 0 else PALETTE["neg"]).set_path_effects(halo)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(m_labels, fontsize=9.0, fontweight="bold")
    ax_c.set_xlim(-0.56, len(m_labels) - 0.42)
    ax_c.set_ylim(0, 146)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_yticklabels([])
    ax_c.set_xlabel("†> max jury; LLMIP: 0 inc perm.  ‡of 52 common", fontsize=8.9, color=PALETTE["muted"])
    ax_c.set_title("(c) Panel vs. Baselines (0 inc)", fontsize=10.2, fontweight="bold", pad=8)
    ax_c.legend(handles=leg_c, loc="upper center", bbox_to_anchor=(0.50, 0.99), fontsize=8.9,
                frameon=True, borderpad=0.22, handlelength=1.05)

    fig.subplots_adjust(left=0.165, right=0.988, top=0.89, bottom=0.19, wspace=0.26)
    pos_b = ax_b.get_position()
    pos_c = ax_c.get_position()
    ax_b.set_position([pos_b.x0 + 0.018, pos_b.y0, pos_b.width + 0.008, pos_b.height])
    ax_c.set_position([pos_c.x0 + 0.002, pos_c.y0, pos_c.width - 0.002, pos_c.height])
    res = audit_figure(fig, "fig_variant_panel_detection", print_width_in=7.16, min_eff_pt=6.8)
    pdf_p, _ = save_figure(fig, "fig_variant_panel_detection", tight_pad=0.05)
    shutil.copyfile(pdf_p, OVERLEAF_FIG_DIR / pdf_p.name)
    return res


# =============================================================================
# FIGURE 2: Clean 1x2 Pearson vs. Procrustes/ALS Ablation (2 Bars + 2 Lines!)
# =============================================================================
def build_fig_pearson_procrustes():
    setup_publication_style(base_fontsize=10.0)
    pp = load_json(_v8_json("pearson_procrustes/pearson_procrustes_result.json"))
    step0 = load_json(_v8_json("step0/step0_distances.json"))
    camo = load_json(SOTA_DIR / "camouflage_test.json")
    mr = load_json(SOTA_DIR / "matched_rule.json")

    by_name = {m["name"]: m for m in pp["models"]}
    negs_sw = ["llama3", "llama1", "mpt", "baichuan", "openllama"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(8.4, 3.45), dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.28}
    )

    # ---- Panel (a): Simple 2-Bar Chart: Rot+RMSNorm (Pos) vs. Max Unrelated Neg ----
    style_open_axes(ax_a, grid_axis="y")

    ops = ["Raw\nPearson", "Raw Ortho\n+ P", "PCA Ortho\n+ P", "PCA ALS\n+ P", "LLMIP\n(Ours)"]
    rot_vals = [
        by_name["rot_rmsnorm"]["pearson_mean"],
        by_name["rot_rmsnorm"]["raw_ortho_mean"],
        by_name["rot_rmsnorm"]["pca_ortho_mean"],
        by_name["rot_rmsnorm"]["pca_als_mean"],
        float(camo["Ours"]["rot_rmsnorm"]["mean"]),
    ]
    neg_vals = [
        max(by_name[n]["pearson_mean"] for n in negs_sw),
        max(by_name[n]["raw_ortho_mean"] for n in negs_sw),
        max(by_name[n]["pca_ortho_mean"] for n in negs_sw + ["qwen25"]),
        max(by_name[n]["pca_als_mean"] for n in negs_sw + ["qwen25"]),
        step0["negative_bands"]["S_norm"]["max"],
    ]

    x = np.arange(len(ops))
    w = 0.35
    ax_a.axhline(0.0, color="#64748B", lw=0.85, zorder=2)
    ax_a.bar(x - w / 2, rot_vals, width=w, color=PALETTE["ours"], edgecolor="#FFFFFF", lw=0.6,
             label="Rot+RMSNorm (Positive)", zorder=3)
    ax_a.bar(x + w / 2, neg_vals, width=w, color=PALETTE["neg"], edgecolor="#FFFFFF", lw=0.6,
             label="Max Unrelated Negative", zorder=3)

    for xi, rv, nv in zip(x, rot_vals, neg_vals):
        ry = rv - 0.035 if rv < 0 else rv + 0.025
        va_r = "top" if rv < 0 else "bottom"
        ax_a.text(xi - w / 2, ry, f"{rv:.2f}", ha="center", va=va_r,
                  fontsize=8.6, fontweight="bold", color=PALETTE["ours"])
        ax_a.text(xi + w / 2, nv + 0.025, f"{nv:.2f}", ha="center", va="bottom",
                  fontsize=8.6, fontweight="bold", color=PALETTE["neg"])

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(ops, fontsize=8.8, fontweight="bold")
    ax_a.set_ylim(-0.20, 1.32)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Similarity Score", fontsize=9.5, fontweight="bold")
    ax_a.set_title("(a) Camouflage vs. Negative Floor", fontsize=10.4, fontweight="bold", pad=8)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), fontsize=8.5,
                ncol=2, frameon=True, borderpad=0.24, columnspacing=0.8, handlelength=1.1)

    # ---- Panel (b): Simple 2-Line Plot (Just Like fig_layerdrop_resilience!) ----
    style_open_axes(ax_b, grid_axis="y")

    p_keys = ["raw_pearson", "raw_ortho", "pca_ortho_same_width", "pca_als_same_width"]
    p_lbls = ["Raw\nPearson", "Raw Ortho\n+ P", "PCA Ortho\n+ P", "PCA ALS\n+ P"]
    aucs = [pp[k]["probe_auc"] for k in p_keys]
    tprs = [pp[k]["probe_tpr_at_1pct_fpr"] for k in p_keys]

    xb = np.arange(len(p_keys))
    llmip_auc = float(mr["ours"]["auc_mean"])
    ax_b.axhline(llmip_auc, color=PALETTE["pass"], ls=":", lw=1.6,
                 label=f"LLMIP AUC ({llmip_auc:.4f})", zorder=2)
    ax_b.plot(xb, aucs, "o-", color=PALETTE["ours"], lw=2.1, ms=6.0, label="Pearson Probe AUC", zorder=4)
    ax_b.plot(xb, tprs, "s--", color=PALETTE["huref"], lw=2.1, ms=5.6, label="Pearson TPR@1%FPR", zorder=4)

    for xi, a, t in zip(xb, aucs, tprs):
        if xi == 0:
            ax_b.text(xi, a - 0.055, f"{a:.2f}", ha="center", va="top",
                      fontsize=8.8, fontweight="bold", color=PALETTE["ours"])
        else:
            ax_b.text(xi, a + 0.032, f"{a:.2f}", ha="center", va="bottom",
                      fontsize=8.8, fontweight="bold", color=PALETTE["ours"])
            ax_b.text(xi, t - 0.045, f"{t:.2f}", ha="center", va="top",
                      fontsize=8.8, fontweight="bold", color=PALETTE["huref"])

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(p_lbls, fontsize=8.8, fontweight="bold")
    ax_b.set_xlim(-0.35, 3.35)
    ax_b.set_ylim(0.0, 1.32)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_ylabel("Probe-Level Score", fontsize=9.5, fontweight="bold")
    ax_b.set_title("(b) Alignment + Pearson Collapse", fontsize=10.4, fontweight="bold", pad=8)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), fontsize=8.4,
                ncol=1, frameon=True, borderpad=0.22, handlelength=1.6)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.89, bottom=0.17, wspace=0.26)
    res = audit_figure(fig, "fig_pearson_procrustes_ablation", print_width_in=7.16, min_eff_pt=6.8)
    pdf_p, _ = save_figure(fig, "fig_pearson_procrustes_ablation", tight_pad=0.05)
    shutil.copyfile(pdf_p, OVERLEAF_FIG_DIR / pdf_p.name)
    return res


# =============================================================================
# FIGURE 3: Clean 1x2 v8 Aligned Flip Distance & Safety Margin (Zero Boxes!)
# =============================================================================
def build_fig_v8_aligned_flip():
    setup_publication_style(base_fontsize=10.0)
    step3 = load_json(V8_RES / "step3_rough" / "step3_rough.json")

    rows_legacy = {r["name"]: r for r in step3["decisions"]}
    rows_aligned = {r["name"]: r for r in step3["aligned_vote"]["decisions"]}

    order = [
        ("fusellm",     "FuseLLM-7B",          "pos"),
        ("fine_tune",   "Llama-2-7b-chat",     "pos"),
        ("rot_rmsnorm", "Rot + RMSNorm",       "cam"),
        ("llemma",      "Llemma-7B",           "pos"),
        ("codellama",   "CodeLlama-7B",        "pos"),
        ("abel",        "Abel-7B (Mistral)",   "mis"),
        ("qwen25",      "Qwen2.5-7B (3584d)",  "neg"),
        ("mpt",         "MPT-7B",              "neg"),
        ("llama3",      "Llama-3-8B",          "neg"),
        ("llama1",      "Llama-1-7B",          "neg"),
    ]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(8.4, 3.85), dpi=300,
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.42}
    )

    # ---- Panel (a): Ultra-Clean Paired Dot Plot with One Threshold Line ----
    style_open_axes(ax_a, grid_axis="x")
    y = np.arange(len(order))[::-1].astype(float)

    ax_a.axhline(3.50, color="#CBD5E1", ls="-", lw=1.0, zorder=1)
    tau_al = step3["aligned_vote"]["margins"]["d_flip_aligned"]["tau"]
    ax_a.axvline(tau_al, color=PALETTE["neg"], ls="--", lw=1.35, zorder=2)

    for yi, (key, lbl, tag) in zip(y, order):
        d_old = rows_legacy[key]["d_flip"]
        d_new = rows_aligned[key]["d_flip_aligned"]
        col = (PALETTE["huref"] if tag == "cam"
               else (PALETTE["ours"] if tag == "pos"
                     else (PALETTE["muted"] if tag == "mis" else PALETTE["neg"])))

        if d_old is not None:
            ax_a.plot([d_new, d_old], [yi, yi], color=col, lw=1.6 if tag == "cam" else 1.2,
                      alpha=0.85 if tag == "cam" else 0.50, zorder=3)
            ax_a.scatter([d_old], [yi], s=42, facecolor="#FFFFFF", edgecolor=col,
                         linewidths=1.3, marker="o", zorder=4)
        else:
            ax_a.text(0.58, yi, "Legacy: N/A", ha="left", va="center",
                      fontsize=8.4, fontstyle="italic", color=PALETTE["muted"])

        ax_a.scatter([d_new], [yi], s=56 if tag != "cam" else 74,
                     color=col, edgecolors="#FFFFFF", linewidths=0.7,
                     marker="D" if tag == "neg" else "o", zorder=5)
        ax_a.text(d_new - 0.016, yi, f"{d_new:.3f}", ha="right", va="center",
                  fontsize=8.6, fontweight="bold", color=col)

    ax_a.text(tau_al - 0.010, 9.55, r"$\tau = 0.456$", ha="right", va="bottom",
              fontsize=8.8, fontweight="bold", color=PALETTE["neg"])

    ax_a.set_yticks(y)
    ax_a.set_yticklabels([lbl for _, lbl, _ in order], fontsize=8.8, fontweight="bold")
    for tick, (_, _, tag) in zip(ax_a.get_yticklabels(), order):
        tick.set_color(PALETTE["huref"] if tag == "cam"
                       else (PALETTE["ours"] if tag == "pos"
                             else (PALETTE["muted"] if tag == "mis" else PALETTE["neg"])))

    ax_a.set_xlim(0.11, 0.72)
    ax_a.set_ylim(-0.6, 10.25)
    ax_a.set_xlabel("Flip Distance (Lower = Closer)", fontsize=9.4, fontweight="bold")
    ax_a.set_title("(a) Legacy vs. Aligned Flip Distance", fontsize=10.3, fontweight="bold", pad=8)

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF",
               markeredgecolor=PALETTE["muted"], markeredgewidth=1.3, ms=5.5, label="Legacy"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["ours"],
               markeredgecolor="#FFFFFF", ms=6.2, label="Aligned"),
    ]
    ax_a.legend(handles=leg_handles, loc="lower left", fontsize=8.5, frameon=True, borderpad=0.25)

    # ---- Panel (b): Pure Single-Metric Safety Margin Bars (No Text Box!) ----
    style_open_axes(ax_b, grid_axis="x")

    m_leg = step3["margins"]
    m_al = step3["aligned_vote"]["margins"]
    max_pos_l2 = max(rows_aligned[k]["d_flip_aligned"] for k, _, tag in order if tag in ("pos", "cam"))
    margin_same_arch = tau_al - max_pos_l2

    metrics_spec = [
        ("Aligned\n(Llama-2)", margin_same_arch,            PALETTE["pass"]),
        ("Aligned\n(All 6)",   m_al["d_flip_aligned"]["margin"], PALETTE["ours_mid"]),
        ("Legacy\n$d_{\\mathrm{flip}}$", m_leg["d_flip"]["margin"], PALETTE["neg_mid"]),
        ("Geo\n$d_{\\mathrm{geo}}$",     m_leg["d_geo"]["margin"],  PALETTE["neg_mid"]),
        ("Logit\n$d_{\\mathrm{JSD}}$",   m_leg["d_JSD"]["margin"],  PALETTE["neg"]),
    ]

    yb = np.arange(len(metrics_spec))[::-1].astype(float)
    vals_b = [m[1] for m in metrics_spec]
    cols_b = [m[2] for m in metrics_spec]

    ax_b.axvline(0.0, color=PALETTE["ink"], lw=1.0, zorder=3)
    ax_b.barh(yb, vals_b, height=0.54, color=cols_b, edgecolor="#FFFFFF", lw=0.6, zorder=3)

    for yi, v, col in zip(yb, vals_b, cols_b):
        if v >= 0:
            ax_b.text(v + 0.004, yi, f"+{v:.4f}", ha="left", va="center",
                      fontsize=8.8, fontweight="bold", color=col)
        else:
            ax_b.text(v - 0.004, yi, f"{v:.4f}", ha="right", va="center",
                      fontsize=8.8, fontweight="bold", color=col)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([m[0] for m in metrics_spec], fontsize=8.8, fontweight="bold")
    ax_b.set_xlim(-0.195, 0.115)
    ax_b.set_ylim(-0.65, 4.65)
    ax_b.set_xticks([-0.15, -0.10, -0.05, 0.0, 0.05, 0.10])
    ax_b.set_xlabel("Safety Margin ($\\min\\,\\mathrm{Neg} - \\max\\,\\mathrm{Pos}$)",
                    fontsize=9.3, fontweight="bold")
    ax_b.set_title("(b) Single-Metric Margin", fontsize=10.3, fontweight="bold", pad=8)

    fig.subplots_adjust(left=0.20, right=0.98, top=0.89, bottom=0.17, wspace=0.40)
    res = audit_figure(fig, "fig_v8_aligned_flip_ablation", print_width_in=7.16, min_eff_pt=6.8)
    pdf_p, _ = save_figure(fig, "fig_v8_aligned_flip_ablation", tight_pad=0.05)
    shutil.copyfile(pdf_p, OVERLEAF_FIG_DIR / pdf_p.name)
    return res


# =============================================================================
# FIGURE 4: Clean 1x2 Perturbation Scale Operating Window & Readout Pareto
# =============================================================================
def build_fig_sigma_pareto_audit():
    setup_publication_style(base_fontsize=9.6)
    sig_data = load_json(_v8_json("proto_audit/sigma_bf16_sweep.json"))
    par_data = load_json(_v8_json("proto_audit/pareto_als_vs_cka.json"))

    sweep = sig_data["bf16_sigma_sweep"]
    sigmas = [float(s) for s in sweep["protocol"]["sigmas"]]
    s_keys = [str(s) for s in sweep["protocol"]["sigmas"]]
    scores = sweep["scores"]

    # Confirm exact diagnostic numbers directly from JSON
    l1_zero_pct = (
        sig_data["precision_and_norm_diagnostic"]["norm_stats"]
        ["chat_wt_dense_bfloat16"]["norm_stats"]["0.0001"]["layers"]["L1"]["dh_frac_zero"] * 100.0
    )
    floor_breach = scores["hard_neg_llama1_7b"]["0.05"]["s_norm"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(8.85, 3.38), dpi=300,
        gridspec_kw={"width_ratios": [1.04, 1.12], "wspace": 0.25}
    )
    halo = [pe.withStroke(linewidth=2.2, foreground="#FFFFFF", alpha=0.95)]

    # ---- Panel (a): Perturbation Scale sigma Operating Window ----
    style_open_axes(ax_a, grid_axis="both")

    ax_a.axvspan(2e-3, 1e-2, color=PALETTE["ours_light"], alpha=0.45, zorder=1)
    ax_a.axvline(2e-3, color=PALETTE["ours"], ls=":", lw=1.25, zorder=2)
    ax_a.text(np.sqrt(2e-3 * 1e-2), 1.010, "Operating window",
              ha="center", va="bottom", fontsize=8.5, fontweight="bold",
              color=PALETTE["ours"], zorder=6).set_path_effects(halo)
    ax_a.text(2e-3 * 1.03, 0.285, "default $2{\\times}10^{-3}$",
              ha="left", va="bottom", fontsize=8.3, color=PALETTE["ours"],
              zorder=6).set_path_effects(halo)

    series_cfg = [
        ("pos_camo_wt_block64_vs_chat_self", "wt-orth self",    PALETTE["reef"],     "^", "-",  5.4),
        ("pos_prune_sparsegpt",              "SparseGPT",       PALETTE["ours"],     "o", "-",  5.2),
        ("pos_sft_chat",                     "Llama-2-chat",    PALETTE["ours_mid"], "s", "-",  4.8),
        ("pos_quant_gptq",                   "Chat-GPTQ",       PALETTE["huref"],    "D", "-",  4.6),
        ("hard_neg_llama1_7b",               "Llama-1-7B (neg)", PALETTE["neg"],     "v", "--", 5.0),
    ]
    for key, lbl, col, mk, ls, ms in series_cfg:
        ys = [scores[key][sk]["s_norm"] for sk in s_keys]
        ax_a.plot(sigmas, ys, color=col, linestyle=ls, marker=mk, markersize=ms,
                  linewidth=1.85, markeredgecolor="#FFFFFF", markeredgewidth=0.5,
                  label=lbl, zorder=4)

    # Crisp non-overlapping callouts
    ax_a.annotate(
        f"bf16 collapse:\n{l1_zero_pct:.0f}% L1 = 0",
        xy=(1.0e-4, scores["pos_sft_chat"]["0.0001"]["s_norm"] + 0.015),
        xytext=(1.05e-4, 0.565),
        fontsize=8.5, fontweight="bold", color=PALETTE["muted"], linespacing=1.08,
        ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=PALETTE["muted"], lw=1.0),
        zorder=7,
    )
    ax_a.annotate(
        f"floor breach:\n{floor_breach:.3f}",
        xy=(5.0e-2, floor_breach + 0.008),
        xytext=(1.55e-2, 0.535),
        fontsize=8.5, fontweight="bold", color=PALETTE["neg"], linespacing=1.08,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=PALETTE["neg_mid"], lw=0.75, alpha=0.95),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=PALETTE["neg"], lw=1.0),
        zorder=7,
    )

    ax_a.set_xscale("log")
    ax_a.set_xlim(7.2e-5, 6.8e-2)
    ax_a.set_xticks(sigmas)
    ax_a.set_xticklabels(["1e-4", "5e-4", "2e-3", "1e-2", "5e-2"], fontsize=8.8, fontweight="bold")
    ax_a.minorticks_off()
    ax_a.set_ylim(0.275, 1.085)
    ax_a.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.set_yticklabels(["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"], fontsize=8.8)
    ax_a.set_xlabel(r"Perturbation Scale $\sigma$ (log scale)", fontsize=9.3, fontweight="bold")
    ax_a.set_ylabel(r"Normalized Similarity $S_{\mathrm{norm}}$", fontsize=9.3, fontweight="bold")
    ax_a.set_title(r"(a) Perturbation Scale $\sigma$ Operating Window", fontsize=10.1, fontweight="bold", pad=8)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.985), fontsize=8.4,
                frameon=True, borderpad=0.24, handlelength=1.45, labelspacing=0.24)

    # ---- Panel (b): Equal-Budget Readout Pareto ----
    style_open_axes(ax_b, grid_axis="y")

    head_specs = [
        ("LLMIP S_norm",  "LLMIP $S_{\\mathrm{norm}}$\n(32 KB)"),
        ("pca8-cka-cen",  "pca8-cka-cen\n(32 KB)"),
        ("pca8-cka-std",  "pca8-cka-std\n(32 KB)"),
        ("fullD-cka-std", "fullD-cka-std\n(16 MB)"),
    ]
    pt_map = {r["method"]: r for r in par_data["pareto_table"]}

    tick_labels, aucs, d210s, sw31s, fps, widths = [], [], [], [], [], []
    for mkey, mlbl in head_specs:
        row = pt_map[mkey]
        _, _, d210_pct = _parse_ratio(row["open_set_210dir_pass"])
        _, _, sw31_pct = _parse_ratio(row["v8_samewidth31_recall"])
        fp_n, fp_d, _ = _parse_ratio(row["v8_unrelated_fp"])
        w_val = float(row["floor_width"])
        aucs.append(100.0 * float(row["v5_4base_mean_auc"]))
        d210s.append(d210_pct)
        sw31s.append(sw31_pct)
        fps.append(f"{fp_n}/{fp_d} FP")
        widths.append(w_val)
        tick_labels.append(f"{mlbl}\n$w$={w_val:.4f}")

    xb = np.arange(len(head_specs))
    wb = 0.245
    ax_b.bar(xb - wb, aucs,  width=wb, color=PALETTE["ours"],  edgecolor="#FFFFFF", lw=0.55,
             label="v5 4-Base AUC", zorder=3)
    ax_b.bar(xb,      d210s, width=wb, color=PALETTE["reef"],  edgecolor="#FFFFFF", lw=0.55,
             label="210-Dir Pass", zorder=3)
    ax_b.bar(xb + wb, sw31s, width=wb, color=PALETTE["huref"], edgecolor="#FFFFFF", lw=0.55,
             label="v8 Same-W31 Rec.", zorder=3)

    for xi, a, d, s in zip(xb, aucs, d210s, sw31s):
        ax_b.text(xi - wb, a + 1.5, f"{a:.1f}", ha="center", va="bottom",
                  fontsize=8.3, fontweight="bold", color=PALETTE["ours"], rotation=90).set_path_effects(halo)
        ax_b.text(xi,      d + 1.5, f"{d:.1f}", ha="center", va="bottom",
                  fontsize=8.3, fontweight="bold", color=PALETTE["reef"], rotation=90).set_path_effects(halo)
        ax_b.text(xi + wb, s + 1.5, f"{s:.1f}", ha="center", va="bottom",
                  fontsize=8.3, fontweight="bold", color=PALETTE["huref"], rotation=90).set_path_effects(halo)

    # Crisp FP tag centered above each group (generous clearance above rotated numbers)
    for xi, fp_txt in zip(xb, fps):
        is_fp = not fp_txt.startswith("0/")
        ax_b.text(xi, 124.5, fp_txt, ha="center", va="center",
                  fontsize=8.3, fontweight="bold",
                  color="#FFFFFF" if is_fp else PALETTE["pass"],
                  bbox=dict(
                      boxstyle="round,pad=0.19",
                      fc=PALETTE["neg"] if is_fp else "#ECFDF5",
                      ec=PALETTE["neg"] if is_fp else PALETTE["pass"],
                      lw=0.75,
                  ),
                  zorder=6)

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(tick_labels, fontsize=8.4, fontweight="bold", linespacing=1.12)
    ax_b.set_xlim(-0.56, len(head_specs) - 0.44)
    ax_b.set_ylim(0, 152)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.8)
    ax_b.set_ylabel("Score / Rate (%)", fontsize=9.3, fontweight="bold")
    ax_b.set_title("(b) Equal-Budget Readout Pareto", fontsize=10.1, fontweight="bold", pad=8)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=3, fontsize=8.3,
                frameon=True, borderpad=0.22, columnspacing=0.65, handlelength=0.95)

    fig.subplots_adjust(left=0.075, right=0.988, top=0.89, bottom=0.21, wspace=0.24)
    res = audit_figure(fig, "fig_sigma_pareto_audit", print_width_in=7.16, min_eff_pt=6.8)
    pdf_p, _ = save_figure(fig, "fig_sigma_pareto_audit", tight_pad=0.05)
    shutil.copyfile(pdf_p, OVERLEAF_FIG_DIR / pdf_p.name)
    return res


if __name__ == "__main__":
    r1 = build_fig_variant_panel()
    r2 = build_fig_pearson_procrustes()
    r3 = build_fig_v8_aligned_flip()
    r4 = build_fig_sigma_pareto_audit()
    print("ALL_V8_FIGURES_DONE", all(r["passed"] for r in (r1, r2, r3, r4)))

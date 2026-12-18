"""Render EAPT result JSONs into verification tables and p-value figures.

Usage:
  python report.py results/eapt_brd_raw_0.05.json [more.json ...]
Writes results/eapt_report.md and figs/eapt_p_hist.png (if matplotlib is present).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

H = Path(__file__).resolve().parent
FLOOR_SCORE = 0.374


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ascii_hist(values: list[float], bins: int = 10, width: int = 40) -> str:
    if not values:
        return "(no values)"
    counts, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    peak = max(counts.max(), 1)
    lines = []
    for count, lo, hi in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * int(round(width * count / peak))
        lines.append(f"  [{lo:.2f},{hi:.2f}) {count:4d} {bar}")
    return "\n".join(lines)


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _fmt_p(value: float | None) -> str:
    return f"{value:.4g}" if value is not None else "n/a"


def _fmt_z(value: float | None) -> str:
    return f"{value:.1f}" if value is not None else "n/a"


def pair_rows(payload: dict) -> list[str]:
    rows = []
    for pair in payload["pairs"]:
        std = pair["views"]["std"]
        corr = pair["views"]["corr"]
        tau = pair["tau_rule"]
        if tau:
            frac = tau.get("flagged_fraction")
            frac_str = f"{frac:.2f}" if frac is not None else "n/a"
            tau_verdict = (
                f"{tau['verdict_majority']} "
                f"({tau['n_directions']} dirs, flagged {frac_str})"
            )
        else:
            tau_verdict = "n/a"
        rows.append(
            f"| {pair['suspect']} | {pair['victim']} | {pair['label']} "
            f"| {_fmt_p(std['p'])} | {_fmt_z(std['z'])} | {std['effect_mean']:+.4f} "
            f"| {_fmt_p(corr['p'])} | {_fmt_z(corr['z'])} | {corr['effect_mean']:+.4f} "
            f"| {pair['eapt_verdict']} | {pair.get('eapt_verdict_anchor', 'n/a')} "
            f"| {tau_verdict} |"
        )
    return rows


def dual_view_agreement(payload: dict) -> tuple[int, int, int]:
    """Returns (both_reject, both_accept, single_view)."""
    both_reject = both_accept = single = 0
    alpha = payload["spec"]["alpha"]
    for pair in payload["pairs"]:
        ps = [pair["views"][v]["p"] for v in ("std", "corr")]
        if any(p is None for p in ps):
            continue
        rej = [p <= alpha for p in ps]
        if all(rej):
            both_reject += 1
        elif not any(rej):
            both_accept += 1
        else:
            single += 1
    return both_reject, both_accept, single


def layer_profile_lines(payload: dict) -> list[str]:
    """Mean per-layer FVU-margin profile from saved evidence tensors, if present."""
    variant = payload["spec"]["variant"]
    blocks_dir = H / "results" / "blocks" / variant
    if not blocks_dir.exists():
        return []
    lines = ["", "### Layer margin profile (mean FVU margin, positive = suspect tighter)", ""]
    for pair in payload["pairs"]:
        path = blocks_dir / f"{pair['suspect']}__{pair['victim']}.npz"
        if not path.exists():
            continue
        with np.load(path) as data:
            evidence = data["evidence"]  # [P, S, K, V]
        per_layer = evidence.mean(axis=(0, 1))  # [K, V]
        cells = ", ".join(
            f"L{l}=" + "/".join(f"{per_layer[l, v]:+.3f}" for v in range(per_layer.shape[1]))
            for l in range(per_layer.shape[0])
        )
        lines.append(f"- {pair['suspect']} vs {pair['victim']} ({pair['label']}): {cells}")
    return lines if len(lines) > 3 else []


def consensus_lines(payloads: list[tuple[Path, dict]]) -> list[str]:
    """One row per pair across variants. Effect is the std-view mean margin."""
    variants = [payload["spec"]["variant"] for _, payload in payloads]
    rows: dict[tuple[str, str], dict[str, tuple[str, float]]] = {}
    labels: dict[tuple[str, str], str] = {}
    for _, payload in payloads:
        variant = payload["spec"]["variant"]
        for pair in payload["pairs"]:
            key = (pair["suspect"], pair["victim"])
            labels[key] = pair["label"]
            rows.setdefault(key, {})[variant] = (
                pair["eapt_verdict"],
                float(pair["views"]["std"]["effect_mean"]),
            )
    lines = [
        "## Cross-variant consensus",
        "",
        "| pair | label | " + " | ".join(variants) + " | consensus |",
        "|---|---|" + "|".join("---" for _ in variants) + "|---|",
    ]
    for key in rows:
        cells = []
        verdicts = []
        for variant in variants:
            verdict, effect = rows[key].get(variant, ("missing", float("nan")))
            cells.append(f"{verdict} {effect:+.3f}")
            verdicts.append(verdict)
        counts = {v: verdicts.count(v) for v in ("derived", "inconclusive", "unrelated", "n/a")}
        top = max(counts, key=counts.get)
        lines.append(
            f"| {key[0]} vs {key[1]} | {labels[key]} | "
            + " | ".join(cells)
            + f" | {top} {counts[top]}/{len(variants)} |"
        )
    return lines


def render(payloads: list[tuple[Path, dict]]) -> str:
    lines = ["# EAPT Verification Report", ""]
    for path, payload in payloads:
        spec = payload["spec"]
        summary = payload["summary"]
        lines += [
            f"## {spec['variant']}",
            "",
            f"- B = {spec['B']}, alpha = {spec['alpha']}, "
            f"prompts = {spec['prompts']}, seeds = {spec['seeds']}, d = {spec['d']}",
            f"- runtime: {payload.get('runtime_s', '?')} s",
            "",
            "| suspect | victim | label | p_std | z_std | eff_std | p_corr | z_corr "
            "| eff_corr | EAPT(strict) | EAPT(anchor) | tau-rule |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
            *pair_rows(payload),
            "",
            f"- positive verdicts: {summary['pos_verdicts']}",
            f"- negative verdicts: {summary['neg_verdicts']}",
            f"- TPR (derived / testable positives) = {_fmt_rate(summary.get('tpr'))}",
            f"- FPR (derived / testable negatives) = {_fmt_rate(summary.get('fpr'))}",
            f"- EAPT vs tau-rule agreement: {summary['tau_agreement']}",
        ]

        neg_p = summary["neg_p_values"]
        pos_p = summary["pos_p_values"]
        if neg_p:
            ks = stats.kstest(neg_p, "uniform")
            lines += [
                "",
                "### Negative p-values vs U(0,1)",
                f"- KS statistic = {ks.statistic:.4f}, p_KS = {ks.pvalue:.4f} "
                f"({'PASS' if ks.pvalue > 0.05 else 'FAIL'} at 0.05)",
                "",
                "```",
                ascii_hist(neg_p),
                "```",
            ]
        if pos_p:
            lines += [
                "",
                "### Positive p-values",
                f"- min = {min(pos_p):.4g}, max = {max(pos_p):.4g}, "
                f"fraction at floor 1/(B+1) = "
                f"{np.mean([p <= 1.0 / (spec['B'] + 1) + 1e-12 for p in pos_p]):.2f}",
                "",
                "```",
                ascii_hist(pos_p),
                "```",
            ]

        perm_mean = summary.get("rowperm_score_mean")
        if perm_mean is not None:
            delta = summary.get("rowperm_vs_floor", perm_mean - FLOOR_SCORE)
            lines += [
                "",
                "### Row-perm diagnostic (probe validity)",
                f"- mean shuffled score = {perm_mean:.4f} "
                f"(Causal_shuffle floor {FLOOR_SCORE}, delta = {delta:+.4f}) "
                f"{'PASS' if abs(delta) <= 0.02 else 'CHECK'}",
            ]

        br, ba, sg = dual_view_agreement(payload)
        lines += [
            "",
            "### Dual-view IUT agreement",
            f"- both reject: {br}, both accept: {ba}, single-view (inconclusive): {sg}",
            *layer_profile_lines(payload),
            "",
        ]
    if len(payloads) > 1:
        lines += ["", *consensus_lines(payloads), ""]
    return "\n".join(lines)


def maybe_plot(payloads: list[tuple[Path, dict]], fig_dir: Path) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig_dir.mkdir(parents=True, exist_ok=True)
    for path, payload in payloads:
        neg_p = payload["summary"]["neg_p_values"]
        pos_p = payload["summary"]["pos_p_values"]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(neg_p, bins=20, range=(0, 1), alpha=0.7, label="negatives", density=True)
        ax.hist(pos_p, bins=20, range=(0, 1), alpha=0.7, label="positives", density=True)
        ax.axhline(1.0, color="k", ls="--", lw=0.8, label="U(0,1) density")
        ax.set_xlabel("EAPT global p-value")
        ax.set_ylabel("density")
        ax.set_title(f"EAPT p-values — {payload['spec']['variant']}")
        ax.legend()
        out = fig_dir / f"eapt_p_hist_{payload['spec']['variant']}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return str(fig_dir)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    payloads = [(Path(p), load(Path(p))) for p in sys.argv[1:]]
    report = render(payloads)
    out = H / "results" / "eapt_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\n[report] wrote {out}")
    fig = maybe_plot(payloads, H / "figs")
    print(f"[report] figure: {fig or 'matplotlib unavailable, ASCII histograms only'}")


if __name__ == "__main__":
    main()

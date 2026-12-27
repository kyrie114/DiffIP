"""Score the v8 panel with EAPT label-exchangeability verdicts.

Each protected base is judged against its own jury. A suspect is derived only
when both views have p <= 0.01 and both effect sizes are positive.
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

REPO = Path(__file__).resolve().parents[2]
H = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments/v7"))

from eapt_eval import project_key, run_pair_view  # noqa: E402
from llmip.stats.eapt import iut_verdict  # noqa: E402

ROSTER = H / "theft_roster.json"
FEATS = Path("/data/lushunxin_data/outputs/diffip/feats_v8_panel")
CACHE = H / "results" / "proj_cache"
OUT = H / "results" / "panel_verdicts.json"
B = 999
ALPHA = 0.01
SEED = 2026


def load_pert(key: str) -> np.ndarray:
    path = FEATS / f"{key}.npz"
    with np.load(path) as data:
        return np.asarray(data["pert"], dtype=np.float64)


def project(key: str, view: str) -> np.ndarray:
    cache = CACHE / f"{key}__{view}.npz"
    if cache.exists():
        with np.load(cache) as data:
            z = np.asarray(data["z"], dtype=np.float64)
        if z.ndim == 5 and z.shape[-1] == 8:
            return z
    feats = load_pert(key)
    return project_key(feats, view, cache)


def verdict_of(views: dict) -> str:
    p_std, p_corr = views["std"]["p"], views["corr"]["p"]
    iut = iut_verdict(p_std, p_corr, alpha=ALPHA)
    effects = [views[v]["effect_mean"] for v in ("std", "corr")]
    if iut == "derived" and all(e > 0 for e in effects):
        return "derived"
    if iut == "unrelated":
        return "unrelated"
    return "inconclusive"


def main() -> None:
    roster = json.loads(ROSTER.read_text())
    status_path = H / "results" / "collect_status.json"
    status = {}
    if status_path.exists():
        status = {r["key"]: r for r in json.loads(status_path.read_text())}

    needed = set()
    for base in roster["bases"]:
        needed.add(base["protected"]["key"])
        needed.update(s["key"] for s in base["suspects"])
        needed.update(j["key"] for j in base["jury"])
    available = []
    missing = []
    for key in sorted(needed):
        if (FEATS / f"{key}.npz").exists():
            available.append(key)
        else:
            missing.append(key)
    z = {}
    for key in available:
        z[key] = {view: project(key, view) for view in ("std", "corr")}
        print(f"projected {key}", flush=True)

    rows = []
    for base in roster["bases"]:
        vic = base["protected"]["key"]
        jury_keys = [j["key"] for j in base["jury"] if j["key"] in z and j["key"] != vic]
        targets = [("suspect", s) for s in base["suspects"]] + [
            ("unrelated", j) for j in base["jury"]
        ]
        for expect, spec in targets:
            key = spec["key"]
            row = {
                "base": base["base"],
                "victim": vic,
                "key": key,
                "name": spec["name"],
                "kind": spec.get("kind"),
                "expect": "derived" if expect == "suspect" else "unrelated",
            }
            if vic not in z or key not in z:
                row["verdict"] = "接口失败"
                row["reason"] = (
                    status.get(key, {}).get("error")
                    or status.get(vic, {}).get("error")
                    or "missing features"
                )
                rows.append(row)
                continue
            refs = [r for r in jury_keys if r != key]
            if len(refs) < 2:
                row["verdict"] = "接口失败"
                row["reason"] = "jury smaller than 2"
                rows.append(row)
                continue
            views = {}
            for view in ("std", "corr"):
                views[view] = run_pair_view(
                    z[key][view],
                    z[vic][view],
                    [z[r][view] for r in refs],
                    b_perm=B,
                    base_seed=SEED + zlib.crc32(f"{base['base']}|{key}|{view}".encode()) % 10000,
                )
                views[view].pop("delta_layer", None)
            row["jury"] = refs
            row["p_std"] = views["std"]["p"]
            row["p_corr"] = views["corr"]["p"]
            row["effect_std"] = views["std"]["effect_mean"]
            row["effect_corr"] = views["corr"]["effect_mean"]
            row["score"] = views["std"]["score_obs_mean"]
            row["verdict"] = verdict_of(views)
            rows.append(row)
            print(
                f"{base['base']} {spec['name']} expect={row['expect']} -> {row['verdict']}",
                flush=True,
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "B": B,
        "alpha": ALPHA,
        "missing_features": missing,
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {OUT} rows={len(rows)} missing={len(missing)}", flush=True)


if __name__ == "__main__":
    main()

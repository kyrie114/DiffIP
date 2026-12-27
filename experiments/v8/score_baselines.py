"""Score REEF, HuRef, and AWM on the v8 published-model panel.

Single-scalar baselines cannot reach a 0.01 permutation p-value with a jury of
about 16 models. A model is derived only when its score exceeds every other
jury score against the same protected base.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(ROOT / "experiments/v5"))
sys.path.insert(0, str(ROOT / "experiments/v4"))
sys.path.insert(0, str(ROOT / "tools"))

from collect_panel import load_model  # noqa: E402
from suite_sota import compute_awm_ucka, compute_huref_ics  # noqa: E402

ROSTER = H / "theft_roster.json"
ACTS = Path("/data/lushunxin_data/outputs/diffip/acts_v8_reef")
OUT = H / "results" / "baseline_panel.json"
HEADLINE = 18


def std(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(0)
    s = x.std(0, ddof=1)
    s[s == 0] = 1
    return x / s


def lin_cka(x: np.ndarray, y: np.ndarray) -> float:
    def center(k):
        n = k.shape[0]
        h = np.eye(n) - 1.0 / n
        return h @ k @ h

    a, b = center(x @ x.T), center(y @ y.T)
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    if denom == 0:
        raise RuntimeError("CKA denominator is 0")
    return float((a * b).sum() / denom)


def load_acts(key: str) -> np.ndarray:
    with np.load(ACTS / f"{key}.npz") as data:
        return np.asarray(data["last"], dtype=np.float64)


def reef_score(victim: np.ndarray, suspect: np.ndarray) -> dict:
    v_layers = victim.shape[1]
    s_layers = suspect.shape[1]
    v_idx = HEADLINE if v_layers > HEADLINE else v_layers - 1
    xv = std(victim[:, v_idx, :])
    if s_layers > HEADLINE and suspect.shape[2] == victim.shape[2]:
        score = lin_cka(xv, std(suspect[:, HEADLINE, :]))
        used = HEADLINE
        rule = "absolute_18"
    elif suspect.shape[2] == victim.shape[2]:
        scores = [lin_cka(xv, std(suspect[:, j, :])) for j in range(s_layers)]
        used = int(np.argmax(scores))
        score = float(scores[used])
        rule = "max_vs_victim_layer"
    else:
        # Different width: compare Gram matrices after independent standardization.
        scores = [lin_cka(xv, std(suspect[:, j, :])) for j in range(s_layers)]
        used = int(np.argmax(scores))
        score = float(scores[used])
        rule = "max_vs_victim_layer_diff_width"
    return {"score": score, "layer": used, "rule": rule}


def verdict_against_jury(score: float, jury_scores: list[float]) -> str:
    if not jury_scores:
        return "接口失败"
    if score > max(jury_scores):
        return "derived"
    return "unrelated"


def main() -> None:
    roster = json.loads(ROSTER.read_text())
    rows = []
    for base in roster["bases"]:
        vic = base["protected"]
        try:
            victim_model, victim_tok = load_model(vic["path"])
            victim_model = victim_model.cpu()
            victim_err = None
        except Exception as exc:
            victim_model, victim_tok = None, None
            victim_err = f"{type(exc).__name__}: {exc}"
        jury = [j for j in base["jury"] if (ACTS / f"{j['key']}.npz").exists()]
        targets = [("suspect", s) for s in base["suspects"]] + [("unrelated", j) for j in base["jury"]]
        reef_scores = {}
        if (ACTS / f"{vic['key']}.npz").exists():
            victim_acts = load_acts(vic["key"])
            for spec in [vic, *base["suspects"], *base["jury"]]:
                if (ACTS / f"{spec['key']}.npz").exists():
                    reef_scores[spec["key"]] = reef_score(victim_acts, load_acts(spec["key"]))
        for expect, spec in targets:
            row = {
                "base": base["base"],
                "key": spec["key"],
                "name": spec["name"],
                "kind": spec.get("kind"),
                "expect": "derived" if expect == "suspect" else "unrelated",
                "methods": {},
            }
            # REEF
            if spec["key"] not in reef_scores:
                row["methods"]["REEF"] = {"verdict": "接口失败", "reason": "missing REEF activations"}
            else:
                others = [
                    reef_scores[j["key"]]["score"]
                    for j in jury
                    if j["key"] != spec["key"] and j["key"] in reef_scores
                ]
                info = reef_scores[spec["key"]]
                row["methods"]["REEF"] = {
                    **info,
                    "verdict": verdict_against_jury(info["score"], others),
                    "jury_max": max(others) if others else None,
                }
            # HuRef / AWM need both checkpoints. Load the suspect once.
            if victim_model is None:
                for method in ("HuRef", "AWM"):
                    row["methods"][method] = {"verdict": "接口失败", "reason": victim_err}
            else:
                suspect_model = None
                try:
                    suspect_model, suspect_tok = load_model(spec["path"])
                    suspect_model = suspect_model.cpu()
                    for method, fn in (("HuRef", compute_huref_ics), ("AWM", compute_awm_ucka)):
                        try:
                            t0 = time.time()
                            scores, _ = fn(victim_model, victim_tok, suspect_model, suspect_tok)
                            row["methods"][method] = {
                                "score": float(np.mean(scores)),
                                "scores": scores,
                                "seconds": round(time.time() - t0, 2),
                            }
                        except Exception as exc:
                            row["methods"][method] = {
                                "verdict": "接口失败",
                                "reason": f"{type(exc).__name__}: {exc}",
                            }
                except Exception as exc:
                    for method in ("HuRef", "AWM"):
                        row["methods"][method] = {
                            "verdict": "接口失败",
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                finally:
                    del suspect_model
                    torch.cuda.empty_cache()
            rows.append(row)
            print(base["base"], spec["name"], {m: row["methods"][m].get("verdict") or row["methods"][m].get("score") for m in row["methods"]}, flush=True)
        # Second pass fills weight-method verdicts once all scores for this base exist.
        scored = [r for r in rows if r["base"] == base["base"]]
        for method in ("HuRef", "AWM"):
            jury_scores = {
                r["key"]: r["methods"][method]["score"]
                for r in scored
                if r["expect"] == "unrelated" and "score" in r["methods"].get(method, {})
            }
            for r in scored:
                info = r["methods"].get(method, {})
                if "score" not in info:
                    continue
                others = [v for k, v in jury_scores.items() if k != r["key"]]
                info["jury_max"] = max(others) if others else None
                info["verdict"] = verdict_against_jury(info["score"], others)
        del victim_model
        torch.cuda.empty_cache()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rule": "derived iff score > max other jury score", "rows": rows}, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {OUT} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()

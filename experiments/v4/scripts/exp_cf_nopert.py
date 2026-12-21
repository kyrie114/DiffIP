"""零扰动反事实实验：语义翻转响应的 SVD+ALS 拉回

问题
----
上一轮（exp_cf_prompts）证明「反事实提示 + 高斯微扰」的谱系分离与干净提示
持平。本实验问：**完全不加高斯微扰**时，直接把 AttnDiff 配对（事实原句 ↔
反事实句）之差当作微分探针——SVD(PCA)+ALS 拉回能否把衍生模型拉回 victim、
把无关模型留在远处，从而对比距离？

特征（全部零扰动：取 feats_v4_cfexp 各臂扰动云 index 0 的干净样本；三种子
的干净切片逐位相同，验证见 load_slice）样本轴 = 32 对：

  orig  : 事实原句 clean 态
  cf    : 反事实句 clean 态
  delta : cf − orig，逐对语义翻转响应（反事实微分位移）
  clean : 原 32 条手工干净提示（对照臂）

流程与 v4 打分一致：per-layer 独立 PCA(SVD, full, seed 0) 投到 d 维
→ ALS Procrustes 拉回 → fit.distance（拉回后逐样本残差均值）。
另记「拉回前」恒等映射残差作诊断（PCA 基仅按方差序对齐，数值只作参考）。

用法
----
  python exp_cf_nopert.py            # 计算 + 报告
结果：experiments/v4/results/exp_cf_nopert_result.json
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
H = SCRIPTS.parent
REPO = H.parent.parent
for _p in (str(SCRIPTS), str(H), str(REPO / "src"), str(REPO / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp_cf_prompts import (  # noqa: E402
    FEAT_ROOT,
    NEG,
    PAIRS_JSON,
    PANEL,
    POS,
)
from llmip.core.preprocessing import project_sequences  # noqa: E402
from llmip.core.reversion import fit_step_alignment  # noqa: E402

RESULT = H / "results" / "exp_cf_nopert_result.json"
CONDS = ("clean", "orig", "cf", "delta")
D_EVAL = (8, 20)


def load_slice(arm: str, name: str) -> np.ndarray:
    """零扰动切片 [4 layers, 32 samples, D]（seed 0，扰动云 index 0）。

    扰动协议把干净样本放在云的 index 0（perturb_batch 的 out[0] = base），
    且三种子的干净切片必须逐位相同，否则说明协议被改动过。
    """
    z = np.load(FEAT_ROOT / arm / f"main_{name}.npz")
    pert = z["pert"]  # [32, 3, 4, 128, D]
    clean = pert[:, :, :, 0, :]
    if not np.array_equal(clean[:, 0], clean[:, 1]):
        raise RuntimeError(f"{arm}/{name}: clean slice differs across seeds")
    return np.ascontiguousarray(clean[:, 0].transpose(1, 0, 2), dtype=np.float64)


def features(cond: str, name: str) -> np.ndarray:
    if cond == "clean":
        return load_slice("clean", name)
    orig = load_slice("orig", name)
    cf = load_slice("cf", name)
    if cond == "orig":
        return orig
    if cond == "cf":
        return cf
    if cond == "delta":
        return cf - orig
    raise KeyError(cond)


def eval_pair(sus: np.ndarray, vic: np.ndarray, d: int) -> dict:
    """SVD(PCA→d) + ALS 拉回；返回逐层残差、拉回前残差、逐对残差。

    FVU = ALS 残差 / victim 方差，是无量纲口径（可跨特征臂比较）；
    exp(-FVU) 与扰动实验的 similarity 口径同构。
    """
    pr = project_sequences(sus, vic, d)
    layers = sus.shape[0]
    before, after, fvu = [], [], []
    per_pair = np.zeros(sus.shape[1])
    for i in range(layers):
        s, v = pr.suspect[i], pr.victim[i]
        sc, vc = s - s.mean(0), v - v.mean(0)
        before.append(float(np.mean(np.sum((sc - vc) ** 2, axis=1))))
        var = float(np.mean(np.sum(vc * vc, axis=1)))
        fit = fit_step_alignment(s, v)
        after.append(float(fit.distance))
        fvu.append(float(fit.distance) / var if var > 0 else float("nan"))
        err = fit.transform(s) - v
        per_pair += np.sum(err * err, axis=1) / layers
    return {
        "before_layers": [round(x, 6) for x in before],
        "after_layers": [round(x, 6) for x in after],
        "before_mean": round(float(np.mean(before)), 6),
        "after_mean": round(float(np.mean(after)), 6),
        "fvu_mean": round(float(np.mean(fvu)), 5),
        "similarity": round(math.exp(-float(np.mean(fvu))), 5),
        "per_pair": per_pair,
    }


def run() -> dict:
    pairs = json.loads(PAIRS_JSON.read_text())["pairs"]
    topics = [p["topic"] for p in pairs]
    out = {"meta": {
        "question": ("零高斯微扰下，AttnDiff 语义翻转响应 (cf−orig) 能否替代"
                     "扰动云作微分探针：SVD+ALS 拉回后对比距离"),
        "features": {
            "orig": "事实原句 clean 态，样本=32 对",
            "cf": "反事实句 clean 态，样本=32 对",
            "delta": "cf−orig 逐对语义翻转响应",
            "clean": "原 32 条手工干净提示（对照）",
        },
        "pipeline": ("per-layer 独立 PCA(full SVD, seed 0) → ALS Procrustes "
                     "拉回 → fit.distance；fvu=残差/victim 方差；"
                     "similarity=exp(-fvu)"),
        "panel": PANEL, "positives": POS, "negatives": NEG,
        "d_eval": list(D_EVAL), "n_samples": len(pairs),
    }, "rows": [], "by_cond": {}, "delta_topics": {}, "flip_magnitude": {}}

    # 「两个的差异」本身：逐模型反事实翻转幅度 ‖cf−orig‖（相对 victim）
    ref = float(np.mean(np.linalg.norm(
        features("delta", "victim").transpose(1, 0, 2), axis=-1)))
    out["flip_magnitude"]["victim_rel"] = 1.0
    for name in PANEL:
        if name == "victim":
            continue
        mag = float(np.mean(np.linalg.norm(
            features("delta", name).transpose(1, 0, 2), axis=-1)))
        out["flip_magnitude"][name] = round(mag / ref, 4)

    for d in D_EVAL:
        for cond in CONDS:
            cell = {}
            for name in PANEL:
                if name == "victim":
                    cell[name] = {"after_mean": 0.0, "before_mean": 0.0,
                                  "fvu_mean": 0.0, "similarity": 1.0}
                    continue
                r = eval_pair(features(cond, name), features(cond, "victim"), d)
                if cond == "delta" and d == D_EVAL[0]:
                    per_topic = collections.defaultdict(list)
                    for t, val in zip(topics, r["per_pair"]):
                        per_topic[t].append(float(val))
                    out["delta_topics"][name] = {
                        t: round(float(np.mean(v)), 6)
                        for t, v in per_topic.items()
                    }
                row = {k: v for k, v in r.items() if k != "per_pair"}
                row.update(cond=cond, pair=name, dims=d)
                out["rows"].append(row)
                cell[name] = row
            sims = {n: cell[n]["similarity"] for n in POS + NEG if n in cell}
            cell["_margin_sim"] = round(
                min(sims[n] for n in POS) - max(sims[n] for n in NEG), 5)
            # 拉回后残差：正例应全小于负例 → 比值 < 1 表示可分
            cell["_pos_over_neg"] = round(
                max(cell[n]["after_mean"] for n in POS)
                / min(cell[n]["after_mean"] for n in NEG), 5)
            out["by_cond"][f"{cond}_d{d}"] = cell
    return out


def report(data: dict) -> None:
    for d in D_EVAL:
        print(f"\n== 零扰动，SVD(d={d})+ALS 拉回：残差 / FVU / exp(-FVU) ==")
        print(f"{'model':<20}" + "".join(f"{c:>26}" for c in CONDS))
        for name in PANEL:
            line = f"{name:<20}"
            for cond in CONDS:
                c = data["by_cond"][f"{cond}_d{d}"][name]
                if name == "victim":
                    line += f"{'0 / 0 / 1.0':>26}"
                else:
                    line += (f"{c['after_mean']:>9.3f} /{c['fvu_mean']:>8.3f}"
                             f" /{c['similarity']:<7.4f}")
            print(line)
        print(f"{'margin(pos-neg sim)':<20}" + "".join(
            f"{data['by_cond'][f'{c}_d{d}']['_margin_sim']:>26.4f}"
            for c in CONDS))
        print(f"{'max(POS)/min(NEG)残差':<20}" + "".join(
            f"{data['by_cond'][f'{c}_d{d}']['_pos_over_neg']:>26.4f}"
            for c in CONDS))

        print(f"\n-- 拉回前→拉回后（d={d}，恒等残差→ALS 残差，越低拉得越狠）--")
        print(f"{'model':<20}" + "".join(f"{c:>22}" for c in ("orig", "cf", "delta")))
        for name in PANEL:
            if name == "victim":
                continue
            line = f"{name:<20}"
            for cond in ("orig", "cf", "delta"):
                c = data["by_cond"][f"{cond}_d{d}"][name]
                line += (f"{c['before_mean']:>10.4f}→{c['after_mean']:<10.4f}")
            print(line)

    dt = data.get("delta_topics", {})
    if dt:
        topics = sorted(next(iter(dt.values())))
        print("\n== delta 条件逐主题逐对残差均值（d=8，越低响应越像 victim）==")
        print(f"{'model':<20}" + "".join(f"{t[:12]:>14}" for t in topics))
        for name in PANEL:
            if name in dt:
                print(f"{name:<20}" + "".join(
                    f"{dt[name][t]:>14.4f}" for t in topics))

    fm = data.get("flip_magnitude", {})
    if fm:
        print("\n== 反事实翻转幅度 ‖cf−orig‖（相对 victim，越大翻转越猛）==")
        for name in PANEL:
            if name in fm:
                print(f"  {name:<20} {fm[name]:>8.4f}")


if __name__ == "__main__":
    data = run()
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    report(data)
    print(f"\nwrote {RESULT}")

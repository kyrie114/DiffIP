# v8 · 阈值投票判决器落地

本目录把 `docs/判决方案_阈值投票.md` 变成可运行代码。

| 文件 | 作用 | 本地状态 |
|---|---|---|
| `validate_decision.py` | 用冻结数据验证 −log 口径与 α 修正 | ✅ 已跑 |
| `validate_decision_results.json` | 上者的机器可读输出 | ✅ 已生成 |
| `collect_behavior_views.py` | 采集 JSD / 翻转两票（J、F） | ⛔ **本地跑不了**，见下 |
| `behavior_views/` | 采集输出落点 | 待跑 |

## 生产代码（已合入 `src/`）

- `llmip.core.scoring.BlockDistanceScore` — 跨块聚合距离
  - `neglog_mean` = `−log(S̄)` ← **主口径**
  - `neglog_median` = `median(−log S)` ← 鲁棒检查（免疫尘埃块）
  - `one_minus_mean` = `1 − S̄` ← 仅留作与旧表对照
- `llmip.stats.decision.decide` — 负对照 LB + `τ = LB/α` + 多数投票
  - **`alpha` 越大越严**（`convention="divide"`，默认）
  - `convention="multiply"` 保留旧式 `τ = α·LB`，只用于复现旧结果

测试：`python -m unittest tests.test_scoring_decision`（16 项，全过）。

## `validate_decision.py` 已跑结果

冻结池 12 个衍生 / 10 个独立（各 96 块）：

| 聚合口径 | 衍生中位 | 独立中位 | 间距 | AUC | Sheared AUC |
|---|---|---|---|---|---|
| `neglog_mean` | 1.0851 | 1.3739 | **0.0336** | **1.000** | 0.400 |
| `neglog_median` | 1.2246 | 1.6508 | **0.0576** | **1.000** | 0.600 |
| `one_minus_mean` | 0.6618 | 0.7469 | 0.0087 | 1.000 | 0.400 |

`−log` 间距是 `1−S` 的 **3.9×**，中位口径 **6.6×** —— 与 W1 诊断一致。

α 方向验证（主口径）：

| α | divide τ | multiply τ | core 命中(divide) | core 命中(multiply) |
|---|---|---|---|---|
| 1.0 | 1.3710 | 1.3710 | 6/6 | 6/6 |
| 1.1 | 1.2463 | 1.5081 | 4/6 | 6/6 |
| 1.2 | 1.1425 | 1.6452 | 4/6 | 6/6 |
| 1.5 | 0.9140 | 2.0564 | 0/6 | 6/6 |

`divide` 随 α 收紧 ✓；`multiply` 阈值一路抬到 2.06（高于所有观测距离），把负例也全放行 —— 这就是必须改成 `LB/α` 的数值证据。

3 分片代理投票（用 96 块切三份顶替 G/J/F）：**core 6/6 命中，独立 9/10 正确拒绝**，误报 1 个（`neg_olmo2_7b`，距离 1.3683 vs 阈值 1.3710，压线）；Sheared 0/6（已知缺口）。

## ⛔ `collect_behavior_views.py` 为什么本地跑不了

需要三样本机都没有的东西：

1. **torch / transformers** — 仓库 `.venv` 是 Python 3.13 但未装，`MIMO_PYTHON` 也没有
2. **模型权重** — `experiments/v4/paths.py` 指向 Linux 挂载 `/data/lushunxin_data/models`、`/data/luo_lixuan/llms`，本机（Windows）无 `/data/`
3. **GPU** — 未检出

### 在 GPU 主机上跑

```bash
export DIFFIP_MODELS_DIR=/data/lushunxin_data/models   # 或实际权重目录
cd /path/to/Diffip

# 1) 出行为探针语料 D_beh：1024 条提示，一行一条
#    （建议新编，不要混进 REEF 用的 TruthfulQA-200）

# 2) 对每个待测模型采两票
python experiments/v8/collect_behavior_views.py \
    --victim  Llama-2-7b-hf \
    --suspect <suspect-checkpoint> \
    --prompts data/prompts/D_beh.txt \
    --out     experiments/v8/behavior_views/<suspect>.json \
    --n-perturb 32 --seed 123

# 3) 三票联跑（G 用 neglog_mean，J/F 用上面产物）
```

### 硬前提

- **victim 与 suspect 词表必须一致**，JSD 与翻转两票才算得出来（脚本会直接报错退出）。Llama 系互相可以；换 tokenizer 的场景要另写文本级 fallback。
- 建议同时采 `FuseLLM-7B` 与 `Abel-7B-002`（几何抓不到的两个）和 5 个核心负例，这样三票才有对照可标定。

## 复现

```bash
python -m unittest tests.test_scoring_decision     # 16 项
python experiments/v8/validate_decision.py        # 冻结数据验证
```

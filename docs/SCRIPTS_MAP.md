# DiffIP 现役脚本一页地图

> 本地图只索引清理后保留下来的现役脚本。所有核心实验的计算公式、随机种子与阈值逻辑均保持冻结原状。

---

## 1. 核心算法库：`diffip/`（7 个文件）

| 文件 | 用途 |
|---|---|
| [`diffip/metric.py`](../diffip/metric.py) | `DiffIPMetric` 总入口：串联 PCA 降维与逐层对齐打分。 |
| [`diffip/preprocessing.py`](../diffip/preprocessing.py) | `project_sequences`：对嫌疑/受害模型隐状态云各自做独立 PCA（`d=8`）。 |
| [`diffip/reversion.py`](../diffip/reversion.py) | `fit_step_alignment`：ALS 交替最小二乘求解正交矩阵 $Q$ 与对角缩放 $S$，计算对齐残差。 |
| [`diffip/dynamic.py`](../diffip/dynamic.py) | `align_local_distances`：动态规划跨层对齐（当前等长 4 层 `even4` 下通常关闭）。 |
| [`diffip/types.py`](../diffip/types.py) / [`diffip/_validation.py`](../diffip/_validation.py) / [`diffip/__init__.py`](../diffip/__init__.py) | 结果类型定义、输入检查与包导出。 |

---

## 2. 最新阶段验证：`Stage 0` 与 `Stage 1`

| 阶段 | 脚本 | 用途、输入与输出 |
|---|---|---|
| **Stage 0**（零 GPU，~30s） | [`llm_migration_v5/exp_clean_vs_residual.py`](../llm_migration_v5/exp_clean_vs_residual.py) | 只读已有 `pert` 特征对比 `C32` vs `Residual` vs `Full`（Q1–Q4），产出 [`sota_scores/exp_clean_vs_residual_result.json`](../llm_migration_v5/sota_scores/exp_clean_vs_residual_result.json) 与 [`Stage0_干净输入与局部响应间隔_20261130.md`](../llm_migration_v5/docs/Stage0_干净输入与局部响应间隔_20261130.md)（Q1、Q2 均已通过）。 |
| **Stage 1**（正式入口） | [`llm_migration_v6/pilot_gl_equiv.py`](../llm_migration_v6/pilot_gl_equiv.py) | 验证“词锚广播等变探测 + 双视角 PCA（统一 FVU 单标尺）”在 11 个 7B/8B 模型 + 3 种真权重端到端攻击上的 G1–G4 Go/No-Go 红线。支持 `--score-only`。摘要结果见 [`results/pilot_report.md`](../llm_migration_v6/results/pilot_report.md) 与 [`results/Stage1_停在M6_20261201.md`](../llm_migration_v6/results/Stage1_停在M6_20261201.md)。 |

---

## 3. `llm_migration_v5/` 论文证据与出图脚本

- **顶层主入口（2 个）**：
  - [`suite_sota.py`](../llm_migration_v5/suite_sota.py)：4 基座 × 4 衍生 SOTA 总控脚本（采集 Ours/REEF、跑 HuRef/AWM 静态基线、机理 2×2、制表与画 `figs_sota/`）。
  - [`exp_clean_vs_residual.py`](../llm_migration_v5/exp_clean_vs_residual.py)：Stage 0 零前向控制对照。
- **次级与补测脚本：`llm_migration_v5/scripts/`（16 个）**：
  - P0 扩池与边界：`exp_p0_expanded_pool.py`、`exp_p0_boundary.py`、`score_weight_camouflage.py`、`prep_sota_reuse.py`、`run_p0_expanded.sh`、`run_sota_suite.sh`。
  - 早期缺口补全（结果已落盘至 `sota_scores/`）：`collect_reef.py`、`exp_gap_cka.py`、`exp_gap_reef.py`、`exp_gap_seeds.py`、`exp_gap_qwen3.py`、`exp_gap_accuracy.py`。
  - 文本回填与自检：`fill_measured.py`、`write_paper_chapter.py`、`check_paper_chapter.py`、`test_boundary_scores.py`。
- **论文绘图源码：`llm_migration_v5/paper_figures/`**：生成 [`paper_overleaf/figures/`](../paper_overleaf/figures/) 各主图的独立 Python/TeX 绘图源码（总入口 `generate_all.py`）。

---

## 4. `llm_migration_v4/` 7B 基准底座与公共工具

- **顶层公共依赖（4 个，供 `v4`/`v5`/`v6` 共享）**：
  - [`paths.py`](../llm_migration_v4/paths.py)：统一解析模型权重（`DIFFIP_MODELS_DIR` > `V4_MODELS` > `data/models` > `/data/lushunxin_data/models` > `/data/luo_lixuan/llms`）、私有重数据目录（`DIFFIP_DATA_DIR` > `data/` > `/data/lushunxin_data/outputs/diffip`）与 `TruthfulQA.csv`。
  - [`transforms.py`](../llm_migration_v4/transforms.py)：保函数残差流置换、各向异性缩放与删层变换（原从 `v2` 迁入）。
  - [`common.py`](../llm_migration_v4/common.py)：32 条固定探针 `PROMPTS`、3 组种子、均匀 4 层 `even_layers` 及离线模型加载 `load()`。
  - [`exp_d_prompt_calib.py`](../llm_migration_v4/exp_d_prompt_calib.py)：实验 D 零泄漏同题相对校准 `one_direction()`。
- **历史 7B 采集、评分与消融脚本：`llm_migration_v4/scripts/`（27 个）**，结果集中存于 `llm_migration_v4/results/`（包含已冻结的 `exp_*.json`、`adv_scores/`、`small_adv_results.json` 与 `mechanism_small_cache/`）。

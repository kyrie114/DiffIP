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
| **Stage 0**（零 GPU，~30s） | [`llm_migration_v5/exp_clean_vs_residual.py`](../llm_migration_v5/exp_clean_vs_residual.py) | 只读已有 `pert` 特征对比 `C32` vs `Residual` vs `Full`（Q1–Q4），产出 [`exp_clean_vs_residual_result.json`](../llm_migration_v5/exp_clean_vs_residual_result.json) 与 [`Stage0_干净输入与局部响应间隔_20261130.md`](../llm_migration_v5/docs/Stage0_干净输入与局部响应间隔_20261130.md)（Q1、Q2 均已通过）。 |
| **Stage 1**（正式入口） | [`llm_migration_v6/pilot_gl_equiv.py`](../llm_migration_v6/pilot_gl_equiv.py) | 验证“词锚广播等变探测 + 双视角 PCA（统一 FVU 单标尺）”在 11 个 7B/8B 模型 + 3 种真权重端到端攻击上的 G1–G4 Go/No-Go 红线。支持 `--score-only`。 |
| **Stage 1**（服务器停在 M6/不完全跑记录） | [`llm_migration_v6/pilot_gl_equiv_incomplete_run.py`](../llm_migration_v6/pilot_gl_equiv_incomplete_run.py) | 服务器实测时重命名保留的 1480 行脚本，对应 [`results/pilot_report.md`](../llm_migration_v6/results/pilot_report.md)（`incomplete` 记录）与 [`run_pilot.sh`](../llm_migration_v6/run_pilot.sh)。 |

---

## 3. `llm_migration_v5/` 论文证据与出图脚本

- **主套件与 P0 边界（5 个）**：
  - [`suite_sota.py`](../llm_migration_v5/suite_sota.py)：4 基座 × 4 衍生 SOTA 总控脚本（采集 Ours/REEF、跑 HuRef/AWM 静态基线、机理 2×2、制表与画 `figs_sota/`）。
  - [`exp_p0_expanded_pool.py`](../llm_migration_v5/exp_p0_expanded_pool.py) / [`exp_p0_boundary.py`](../llm_migration_v5/exp_p0_boundary.py)：16+ 扩池负例与 `FuseLLM-7B`/`Abel-7B-002` 边界验证。
  - [`score_weight_camouflage.py`](../llm_migration_v5/score_weight_camouflage.py)：HuRef 与 AWM 在真权重伪装攻击下的对比得分。
  - [`prep_sota_reuse.py`](../llm_migration_v5/prep_sota_reuse.py)：4 基座重跑前特征与 REEF 激活的幂等复用搬运。
- **缺口补全（6 个，结果已落盘）**：
  - [`collect_reef.py`](../llm_migration_v5/collect_reef.py)、[`exp_gap_cka.py`](../llm_migration_v5/exp_gap_cka.py)、[`exp_gap_reef.py`](../llm_migration_v5/exp_gap_reef.py)、[`exp_gap_seeds.py`](../llm_migration_v5/exp_gap_seeds.py)、[`exp_gap_qwen3.py`](../llm_migration_v5/exp_gap_qwen3.py)、[`exp_gap_accuracy.py`](../llm_migration_v5/exp_gap_accuracy.py)。
- **文本回填、一致性校验与论文绘图（5 个 + `paper_figures/`）**：
  - [`fill_measured.py`](../llm_migration_v5/fill_measured.py)、[`write_paper_chapter.py`](../llm_migration_v5/write_paper_chapter.py)、[`check_paper_chapter.py`](../llm_migration_v5/check_paper_chapter.py)、[`test_boundary_scores.py`](../llm_migration_v5/test_boundary_scores.py)。
  - [`llm_migration_v5/paper_figures/`](../llm_migration_v5/paper_figures/)：生成 [`paper_overleaf/figures/`](../paper_overleaf/figures/) 各主图的独立 Python/TeX 绘图源码（总入口 `generate_all.py`）。

---

## 4. `llm_migration_v4/` 7B 基准底座与公共工具

- **公共依赖与路径配置（4 个，供 `v4`/`v5`/`v6` 共享）**：
  - [`paths.py`](../llm_migration_v4/paths.py)：统一解析模型权重（`DIFFIP_MODELS_DIR` > `V4_MODELS` > `data/models` > `/data/lushunxin_data/models` > `/data/luo_lixuan/llms`）、私有重数据目录（`DIFFIP_DATA_DIR` > `data/` > `/data/lushunxin_data/outputs/diffip`）与 `TruthfulQA.csv`。
  - [`transforms.py`](../llm_migration_v4/transforms.py)：保函数残差流置换、各向异性缩放与删层变换（原从 `v2` 迁入）。
  - [`common.py`](../llm_migration_v4/common.py)：32 条固定探针 `PROMPTS`、3 组种子、均匀 4 层 `even_layers` 及离线模型加载 `load()`。
  - [`exp_d_prompt_calib.py`](../llm_migration_v4/exp_d_prompt_calib.py)：实验 D 零泄漏同题相对校准 `one_direction()`。
- **7B 主线采集、评分与谱系判定**：[`collect.py`](../llm_migration_v4/collect.py)、[`score.py`](../llm_migration_v4/score.py)、[`collect_reef_tqa.py`](../llm_migration_v4/collect_reef_tqa.py)、[`score_reef_tqa.py`](../llm_migration_v4/score_reef_tqa.py)、[`lineage.py`](../llm_migration_v4/lineage.py)、[`test_lineage.py`](../llm_migration_v4/test_lineage.py)、[`analysis.py`](../llm_migration_v4/analysis.py)、[`figures.py`](../llm_migration_v4/figures.py)。
- **A–G 机理消融与 1B/3B 蒸馏线**：`exp_b_roc.py`、`exp_c_nonlinear.py`、`exp_e_break.py`、`exp_f_premise.py`、`exp_g_equal_rms.py`、`exp_dim.py`、`exp_layers.py`、`exp_unrel.py`、`exp_prompt_category.py`、`exp_validity_tables.py`、`exp_adv_report.py`、`adv_*.py`、`gen_teacher.py`、`train_student.py`、`smoke_test.py`。（注：`exp_b_roc.py` 及历史 0.5B 子目录 `small_adv/`、`mechanism_small_20261113/` 中的旧版基线比较项原依赖 `v3` 静态缓存，其已跑完结果仍保留在同目录 JSON 中。）

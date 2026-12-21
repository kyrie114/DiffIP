# 实验可视化复现日志

> 记录每张图的生成方法、数据来源、计算逻辑，确保可复现。
> 原图保留于 `docs/figures/`，新版图保存于 `docs/figures_v2/`。

## 环境

- **Python**: `D:\Dev\Miniconda3\envs\ai-eng\python.exe`
- **matplotlib**: 3.11.2
- **生成日期**: 2026-12-18

## 图清单

### 第一批：可解释性图（docs/figures/）

| 图 | 脚本 | 数据来源 | 计算方法 |
|---|---|---|---|
| fig_stage0_clean_vs_residual.png | `generate_explainability_figs.py` | `exp_clean_vs_residual_result.json` → `Q1` | 直接读取 `gap_c32` 和 `gap_residual` |
| fig_false_positive_drop.png | 同上 | 同上 → `Q3` | 读取 `c32_std` 和 `res_std` |
| fig_q2_als_comparison.png | 同上 | 同上 → `Q2` | 读取 `auc_deploy` |
| fig_20direction_pass.png | 同上 | `exp_gap_seeds_result.json` | 统计 `directions[].pass` |
| fig_method_comparison.png | 同上 | `summary_metrics.json` | 读取 `by_role_aggregated` 和 `camouflage_test` |

### 第二批：优势对比图（docs/figures/）

| 图 | 脚本 | 数据来源 | 计算方法 |
|---|---|---|---|
| fig_camouflage_retention.png | `generate_favorable_comparison.py` | `summary_metrics.json` → `camouflage_test` | **保留率 = attack_score / clean_score × 100%** |
| fig_20direction_strict.png | 同上 | `exp_gap_seeds_result.json` | 统计 `max1/band_rule/max2` 的 `pass` 数 |
| fig_storage_efficiency.png | 同上 | `measured_fill.json` → `efficiency` | 直接读取 `storage_mb` |
| fig_radar_comparison.png | 同上 | 综合多个 JSON | **归一化到 0-100 分制**（见下方评分标准） |
| fig_fair_auc.png | 同上 | `matched_rule.json` | 读取 `ours/reef/perturb_cka.auc_mean` |

**雷达图评分标准**（归一化到 0-100）：
- Camouflage Robustness: 保留率百分比
- Open-Set Detection: 20 方向通过率 × 5
- Storage Efficiency: log 反比
- Pruning Detection: AUC × 100
- Cross-arch Invariance: 手动评分（基于消融实验）
- Speed: 在线时间反比

### 第三批：补充结果图（docs/figures/）

| 图 | 脚本 | 数据来源 | 计算方法 |
|---|---|---|---|
| fig_cross_base_matrix.png | `generate_additional_figs.py` | `summary_metrics.json` → `cross_base_matrix` | 直接读取 `mean` |
| fig_q3_negative_scores.png | 同上 | `exp_clean_vs_residual_result.json` → `Q3` | 读取 `c32_center/res_center/c32_std/res_std` |
| fig_margin_distribution.png | 同上 | `exp_gap_seeds_result.json` | 统计 `held[].strong_tpr - held[].fpr` |
| fig_mechanism_2x2.png | 同上 | `summary_metrics.json` → `mechanism_2x2` | 直接读取 |
| fig_identity_check.png | 同上 | `exp_clean_vs_residual_result.json` → `identity_check` | 直接读取 |

### 第四批：条形网格图（docs/figures_v2/）

| 图 | 脚本 | 数据来源 | 计算方法 |
|---|---|---|---|
| fig_efficiency_grid.png | swarm worker | `measured_fill.json`, `summary_metrics.json` | 直接读取效率数据 |
| fig_hyperparam_grid.png | swarm worker | `exp_dim_result.json`, `exp_layers_result.json` | 直接读取敏感性数据 |
| fig_p0_boundary_grid.png | swarm worker | `p0_expanded_pool_result.json`, `p0_boundary_result.json` | 直接读取边界测试数据 |

## 关键计算公式

### 伪装保留率（Camouflage Retention Rate）
```
retention = attack_score / clean_score × 100%
```
例如：LLMIP aniso_scale = 0.6025 / 0.6349 = 95.0%

### 20 方向通过率
```
n_pass = sum(1 for d in directions if d['pass'])
```
通过条件：TPR ≥ 0.90 AND FPR ≤ 0.10（每个评估种子）

### Stage 0 分离间隔
```
gap = pos_mean - neg_mean  # 正负类均值之差
improvement = gap_residual / gap_c32  # 残差化提升倍数
```

## 数据完整性校验

所有数据来自 `experiments/v5/sota_scores/` 下的 JSON 文件，未做任何修改。
如需重新生成：
```bash
D:\Dev\Miniconda3\envs\ai-eng\python.exe docs\generate_explainability_figs.py
D:\Dev\Miniconda3\envs\ai-eng\python.exe docs\generate_favorable_comparison.py
D:\Dev\Miniconda3\envs\ai-eng\python.exe docs\generate_additional_figs.py
```

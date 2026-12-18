# DiffIP（现名 PertGeo）: Representation Fingerprinting for Diffusion Models & LLMs

本项目研究将 DiffIP（现名 **PertGeo**，*Paired Perturbation Geometry*，表示对齐与几何回退指纹）迁移到大语言模型（LLM）的白盒谱系溯源与版权检测。论文正文统一用 **PertGeo**；仓库、代码与环境命名（`diffip/`、`DiffIPMetric`、`diffip-llm`、`DIFFIP_*`）保留 DiffIP 原名。

---

## 一、仓库结构总览

| 目录 / 文档 | 定位 | 说明 |
|---|---|---|
| [`diffip/`](diffip/) | 核心算法库 | 独立 PCA 降维、ALS 交替最小二乘回退对齐、DP 时序对齐与 `DiffIPMetric`；`eapt.py` 提供 EAPT 判定的统计原语（标签置换检验、IUT 判决）。 |
| [`llm_migration_v4/`](llm_migration_v4/) | 7B 基准底座 | 顶层仅留 4 个公共模块（`paths.py`、`transforms.py`、`common.py`、`exp_d_prompt_calib.py`）；历史脚本收拢在 `scripts/`，冻结数据收拢在 `results/`，评测集在 `datasets/`。 |
| [`llm_migration_v5/`](llm_migration_v5/) | 论文冻结证据与 Stage 0 | 顶层仅留 2 个主入口（[`suite_sota.py`](llm_migration_v5/suite_sota.py) 与 [`exp_clean_vs_residual.py`](llm_migration_v5/exp_clean_vs_residual.py)）；次级脚本在 `scripts/`，全部 JSON/表在 `sota_scores/`，绘图源码在 `paper_figures/`，核心方案/备注在 `docs/`。 |
| [`llm_migration_v6/`](llm_migration_v6/) | 在研实验沙盒（Stage 1/2） | 仅留 formal 入口 [`pilot_gl_equiv.py`](llm_migration_v6/pilot_gl_equiv.py) 与摘要目录 `results/`。 |
| [`llm_migration_v7/`](llm_migration_v7/) | EAPT 判定与留出集验证 | 驱动脚本 [`eapt_eval.py`](llm_migration_v7/eapt_eval.py)、[`report.py`](llm_migration_v7/report.py)、[`heldout_standard.py`](llm_migration_v7/heldout_standard.py) 等 10 个；结果 JSON/报告在 `results/`，方案总说明见 [`docs/EAPT检测方案与验证说明.md`](docs/EAPT检测方案与验证说明.md)。 |
| [`paper_overleaf/`](paper_overleaf/) | 论文唯一真本 | LaTeX 主稿 [`main.tex`](paper_overleaf/main.tex)、[`references.bib`](paper_overleaf/references.bib)、双语草稿与 12 张最终主图 [`figures/`](paper_overleaf/figures/)。 |
| [`docs/`](docs/) | 精简导航文档 | [`WORKLOG.md`](docs/WORKLOG.md)（实验工作日志）、[`EAPT检测方案与验证说明.md`](docs/EAPT检测方案与验证说明.md)、[`HISTORY.md`](docs/HISTORY.md)（历史摘要与 Tag 找回）、[`SCRIPTS_MAP.md`](docs/SCRIPTS_MAP.md)（现役脚本地图）、图提示词备忘。 |

> 已退役的早期 0.5B 目录（`llm_transfer/`、`llm_migration/`、`llm_migration_v2/`、`llm_migration_v3/`）及全部 PPT/中间碎片均已在本地归档标签 `archive-pre-cleanup-20261201` 中完整保留。

---

## 二、服务器存储与同步规范（`/data/lushunxin_data/`）

**Git 仓库只存代码、少量核心文档与轻量结果（JSON / 表 / 最终图）；大模型权重与 `.npz` 特征缓存一律放在服务器私人数据盘，绝不入库。**

```bash
# 1. 创建私人重数据目录（模型权重放 models/，特征缓存放 outputs/diffip/）
mkdir -p /data/lushunxin_data/outputs/diffip/{feats_v4,feats_v5,feats_v6}

# 2. 在服务器 Diffip 仓库根目录下建立软链接（已在 .gitignore 中忽略）
ln -s /data/lushunxin_data/outputs/diffip data

# 3. 运行时显式指定权重目录（未设置时自动按 data/models -> /data/lushunxin_data/models -> /data/luo_lixuan/llms 回退）
export DIFFIP_MODELS_DIR=/data/lushunxin_data/models   # 或只读公用 /data/luo_lixuan/llms
export DIFFIP_DATA_DIR=/data/lushunxin_data/outputs/diffip
export HF_HUB_OFFLINE=1
```

---

## 三、关键实验入口

```bash
# 1. 校验论文数字与代码一致性（本机/离线即可运行）
python llm_migration_v5/scripts/check_paper_chapter.py
python llm_migration_v5/scripts/test_boundary_scores.py

# 2. Stage 0：干净输入 vs 局部位移（零 GPU 前向，只读缓存 pert）
cd llm_migration_v5 && python exp_clean_vs_residual.py

# 3. Stage 1：词锚等变探测 + 双视角 PCA Go/No-Go
cd ../llm_migration_v6 && python pilot_gl_equiv.py

# 4. EAPT 判定（CPU 离线可跑，读已有特征缓存）与验证报告
python llm_migration_v7/eapt_eval.py --variant brd_raw_0.05 --B 999 --save-blocks
python llm_migration_v7/report.py llm_migration_v7/results/eapt_*.json
```

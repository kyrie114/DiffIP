# DiffIP: Representation Fingerprinting for Diffusion Models & LLMs

本项目研究将 DiffIP（表示对齐与几何回退指纹）迁移到大语言模型（LLM）的白盒谱系溯源与版权检测。

---

## 一、仓库结构总览

| 目录 / 文档 | 定位 | 说明 |
|---|---|---|
| [`diffip/`](diffip/) | 核心算法库 | 独立 PCA 降维、ALS 交替最小二乘回退对齐、DP 时序对齐与 `DiffIPMetric`。 |
| [`llm_migration_v4/`](llm_migration_v4/) | 7B 基准协议与公共底座 | 7B 主线采集/评分、A–G 机理消融、1B/3B 蒸馏对照，以及跨版本共享的 [`paths.py`](llm_migration_v4/paths.py)、[`transforms.py`](llm_migration_v4/transforms.py)、[`common.py`](llm_migration_v4/common.py)。 |
| [`llm_migration_v5/`](llm_migration_v5/) | 论文冻结证据与 Stage 0 | 4 基座×4 衍生 SOTA 套件（[`suite_sota.py`](llm_migration_v5/suite_sota.py)）、P0 扩池、论文绘图源码（[`paper_figures/`](llm_migration_v5/paper_figures/)）与 Stage 0（[`exp_clean_vs_residual.py`](llm_migration_v5/exp_clean_vs_residual.py)）。 |
| [`llm_migration_v6/`](llm_migration_v6/) | 在研实验沙盒（Stage 1/2） | 词锚广播等变探测 + 双视角 PCA 验证（[`pilot_gl_equiv.py`](llm_migration_v6/pilot_gl_equiv.py)）与实测日志/报告。 |
| [`paper_overleaf/`](paper_overleaf/) | 论文唯一真本 | LaTeX 主稿 [`main.tex`](paper_overleaf/main.tex)、[`references.bib`](paper_overleaf/references.bib)、双语草稿与 12 张最终主图 [`figures/`](paper_overleaf/figures/)。 |
| [`docs/`](docs/) | 精简导航文档 | [`HISTORY.md`](docs/HISTORY.md)（历史代际摘要与 Tag 找回方法）、[`SCRIPTS_MAP.md`](docs/SCRIPTS_MAP.md)（现役脚本地图）、图提示词备忘。 |

> 已退役的早期 0.5B 实验目录（`llm_transfer/`、`llm_migration/`、`llm_migration_v2/`、`llm_migration_v3/`）已通过本地归档标签 `archive-pre-cleanup-20261201` 完整保留在 Git 历史中。

---

## 二、服务器存储与同步规范（`/data/lushunxin_data/`）

**Git 仓库只存代码、少量核心文档与轻量结果（JSON / 表 / 最终图）；大模型权重与 `.npz` 特征缓存一律放在服务器私人数据盘，绝不入库。**

### 服务器一次性目录挂载建议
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

### 日常三端协作流
1. **改代码 / 改论文**：本机修改 → `git push` → 服务器 `git pull`。
2. **跑实验**：服务器拉取代码后执行 → 仅提交轻量结果（`.json` / `.md` / 图）→ `git push` → 本机 `git pull`。

---

## 三、关键实验入口

```bash
# 1. 校验论文数字与代码一致性（本机/离线即可运行）
python llm_migration_v5/check_paper_chapter.py
python llm_migration_v5/test_boundary_scores.py

# 2. Stage 0：干净输入 vs 局部位移（零 GPU 前向，只读缓存 pert）
cd llm_migration_v5 && python exp_clean_vs_residual.py

# 3. Stage 1：词锚等变探测 + 双视角 PCA Go/No-Go
cd ../llm_migration_v6 && python pilot_gl_equiv.py
```

详细脚本说明见 [`docs/SCRIPTS_MAP.md`](docs/SCRIPTS_MAP.md)，当前 Stage 0/1 方案与实测记录见 [`llm_migration_v5/docs/试验方案_词锚等变探测与双视角PCA验证.md`](llm_migration_v5/docs/试验方案_词锚等变探测与双视角PCA验证.md) 与 [`llm_migration_v5/docs/Stage0_干净输入与局部响应间隔_20261130.md`](llm_migration_v5/docs/Stage0_干净输入与局部响应间隔_20261130.md)。

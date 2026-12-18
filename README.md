<div align="center">

# LLMIP

### Protecting Large Language Model Intellectual Property via Paired Perturbation Geometry

**IEEE TIFS 在投**

[![License](https://img.shields.io/badge/License-MIT-216557)](LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

**Shunxin Lu**<sup>1</sup> · **Anli Yan**<sup>1,†</sup> · **Co-Authors**

<sup>1</sup> School of Computer Science and Artificial Intelligence

<sup>†</sup> Corresponding author

**Trace model provenance through paired perturbation geometry.**

<a href="paper_overleaf/figures/fig_manifold_jacobian.png"><img src="paper_overleaf/figures/fig_manifold_jacobian.png" width="100%" alt="LLMIP traces model provenance by comparing local perturbation-response geometry rather than static weights or clean-text activations."></a>

<sub>Left: independently trained LLMs converge on similar clean-text manifolds. Right: local micro-perturbations trace lineage-specific tangent spaces.</sub>

[Overview](#overview) · [Method](#method) · [Quick Start](#quick-start) · [Results](#results) · [Model Zoo](#models) · [Repository](#repository) · [Citation](#citation)

</div>

<a id="overview"></a>

## 🔎 Overview

LLMIP 是一个 **training-free、weight-free** 的 LLM 白盒谱系溯源框架。它向 prompt 嵌入注入配对连续微扰，追踪由此产生的**局部隐藏态位移**，经 PCA 压缩与 ALS Procrustes 回退对齐后，用**统计检验**给出"衍生 / 存疑 / 无关"三值判决。

- **Intrinsic fingerprints:** 不嵌水印、不训练、不改参数——仅通过前向激活 hook 提取指纹。
- **Compact probes:** 32 条多语言/代码/数学提示 × 3 组种子，每探针仅 **32 KB**（float64，8 维 PCA 子空间）。
- **Robust to camouflage:** 闭式 ALS Procrustes 回退精确吸收正交旋转、通道缩放、RMSNorm(γ′) 补偿等保持功能的重参数化攻击。
- **Statistical verdict:** EAPT 陪审团标签置换检验（B=999）+ 双视角 IUT 门控，输出带 p 值、Z 分数和效应量的三值判决，**无人工阈值**。

<a id="method"></a>

## 🧬 Method

<a href="paper_overleaf/figures/fig1_method_overview.svg"><img src="paper_overleaf/figures/fig1_method_overview.svg" width="100%" alt="LLMIP 五步流程：配对扰动探针、稀疏层采集、PCA 投影与 ALS 回退、方差归一化打分、EAPT 统计判决。"></a>

1. **构造配对扰动探针。** 对 prompt 嵌入注入 σ = 2×10⁻³ 的高斯微扰，形成 1 条 clean + 127 条 perturbed（共 N = 128）的配对扰动云，跨模型共享随机数（CRN）保证噪声严格配对。
2. **稀疏层采集。** 在 4 个均匀间隔解码层（`even4`）上对 token 取均值池化，捕获隐藏态轨迹。
3. **紧凑投影 + ALS 回退。** 各模型独立 PCA 到 d = 8 维子空间；闭式交替最小二乘拟合正交旋转 ∘ 通道缩放映射，吸收重参数化对称性——这正是静态权重指纹（HuRef / AWM）崩溃之处。
4. **方差归一化打分。** 逐层计算 FVU 残差比，聚合为 q = exp(−mean FVU) ∈ [0,1]；同 prompt 锚点边际 Δ 消除提示难度混淆，方差归一化消除跨家族量级差异。
5. **统计判决。** 以已知无关模型为陪审团池，做标签可交换性置换检验（B = 999）；std/corr 双视角 IUT 门控（α = 0.01）且效应为正 → `derived`，否则 `inconclusive` / `unrelated`。

> **前提与边界。** 本方法要求前向隐藏态访问（白盒设定），纯文本 API 不适用。坐标匹配的嵌入扰动假设兼容的 tokenizer 与嵌入维度；对任意词表替换、极端宽度截断、未对齐的输入嵌入旋转不声明不变性。scratch 蒸馏、宽度截断、分布融合存在明确的经验边界（详见论文）。

<a id="quick-start"></a>

## 🚀 Quick Start

### Install

```bash
git clone https://github.com/kyrie114/DiffIP.git
cd LLMIP
pip install -r requirements.txt
```

`requirements.txt` 包含 numpy / scipy / scikit-learn / matplotlib。GPU 提取阶段额外需要 `torch` 与 `transformers`。

### 环境变量

```bash
export DIFFIP_MODELS_DIR=/path/to/models        # 模型权重目录
export DIFFIP_DATA_DIR=/path/to/outputs/diffip  # 特征缓存目录
export HF_HUB_OFFLINE=1                         # 离线模式
```

未设置时按 `data/models` → `/data/lushunxin_data/models` → `/data/luo_lixuan/llms` 自动回退（见 [`experiments/v4/paths.py`](experiments/v4/paths.py)）。

### 跑通示例（零 GPU）

```bash
# EAPT 统计原语自检（CPU，秒级）
python experiments/v7/eapt_selftest.py

# EAPT 判定（CPU，读已有特征缓存）
python experiments/v7/eapt_eval.py --variant brd_raw_0.05 --B 999 --save-blocks

# 生成验证报告
python experiments/v7/report.py experiments/v7/results/eapt_*.json
```

### 提取指纹（GPU）

```bash
# Stage 0：干净输入 vs 局部位移（零 GPU 前向，只读缓存）
cd experiments/v5 && python exp_clean_vs_residual.py

# Stage 1：词锚等变探测 + 双视角 PCA Go/No-Go
cd ../v6 && python pilot_gl_equiv.py

# 论文主实验套件（4 基座 × 4 衍生类型 vs SOTA）
cd ../v5 && python suite_sota.py evaluate
```

特征缓存格式：`pert [32 prompts, 3 seeds, 4 layers, N=128, hidden_dim]`，float32 `.npz`。

### 关键参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `σ` | 2 × 10⁻³ | 高斯微扰幅度 |
| `N` | 128 | 扰动云大小（1 clean + 127 perturbed） |
| `d` | 8 | PCA 投影秩（每探针 ~32 KB float64） |
| 层选择 | `even4` | 4 个均匀间隔解码层 |
| seeds | {123, 1123, 2123} | 验证用未见种子 {3123, 4123, 5123} |
| `B` | 999 | 置换检验次数 |
| `α` | 0.01 | IUT 双视角显著性水平 |

<a id="results"></a>

## 📊 Results

以下为**论文报告结果**，非 quick-start 示例的输出。

| 评测 | 报告结果 |
| --- | --- |
| 20 方向开集校准（Llama-2-7B） | **99.04%** 准确率 / **0.9998** AUC / **18/20** 通过 @ 2.58% FPR |
| 归一化 S^norm（四基座 prompt 级 AUC） | **1.000 / 1.000 / 1.000 / 0.976** |
| Rot+RMSNorm(γ′) 伪装规避 | 保持 **99.8%** raw（**97.7%** 归一化）相似度，16.42 s CPU |
| clean vs residual 消融 | 标准化 CKA 间隔扩大 **8.3×**（0.0462 → 0.3831） |
| 单标量基线 FPR（对照） | **50.00%** |

scratch 蒸馏、宽度截断、分布融合、tokenizer 替换存在明确的经验边界，详见论文。AUC 为排序指标，非准确率百分比。

<a id="models"></a>

## 🗂️ Model Zoo

**4 基座 · 6 衍生类别 · 6 难负例**

评测分为两个互补模型池：(i) 23 模型 **Llama-2-7B 扩展深度池**（1 源 + 16 衍生 + 6 难负例），用于 20 方向校准、消融与伪装审计；(ii) 36 模型 **四基座跨架构套件**，覆盖 4 种基础架构 × 4 种衍生机制。

<table>
<tr>
<td width="33%" valign="top">
<h4>🏗️ 基座模型</h4>
<p><b>4 个</b><br><sub>Llama-2 · Llama-3 · Qwen3 · MPT</sub></p>
<a href="#models-base">查看 ↓</a>
</td>
<td width="33%" valign="top">
<h4>💬 SFT / Chat</h4>
<p><b>5 个</b><br><sub>Chat · Vicuna · Instruct</sub></p>
<a href="#models-sft">查看 ↓</a>
</td>
<td width="33%" valign="top">
<h4>⚡ 量化</h4>
<p><b>INT8 / INT4</b><br><sub>RTN group-wise</sub></p>
<a href="#models-quant">查看 ↓</a>
</td>
</tr>
<tr>
<td width="33%" valign="top">
<h4>✂️ 剪枝 / 层丢弃</h4>
<p><b>10+ 个</b><br><sub>SparseGPT · Wanda · GBLM · LayerDrop · Sheared</sub></p>
<a href="#models-prune">查看 ↓</a>
</td>
<td width="33%" valign="top">
<h4>📚 领域 CPT</h4>
<p><b>7 个</b><br><sub>Math · Code · Chinese · Korean · Reasoning</sub></p>
<a href="#models-cpt">查看 ↓</a>
</td>
<td width="33%" valign="top">
<h4>🔬 难负例</h4>
<p><b>6 个</b><br><sub>Llama-1 · OpenLLaMA · Baichuan 等</sub></p>
<a href="#models-neg">查看 ↓</a>
</td>
</tr>
</table>

<a id="models-base"></a>

<details open>
<summary><b>🏗️ 基座模型（Source）· 4 个</b></summary>

| 基座 | 架构 | 说明 |
| :--- | :--- | :--- |
| Llama-2-7b-hf | 32 层, MHA, m=4096 | Base A（主实验） |
| Meta-Llama-3-8B | 32 层, GQA, 128K vocab | Base B |
| Qwen3-8B-Base | 36 层 | Base C |
| mpt-7b | 32 层, ALiBi bias | Base D |

</details>

<a id="models-sft"></a>

<details>
<summary><b>💬 SFT / Chat · 5 个</b></summary>

| 模型 | 基座 |
| :--- | :--- |
| Llama-2-7b-chat-hf | Base A |
| vicuna-7b-v1.5 | Base A |
| Llama-3-8B-Instruct | Base B |
| Qwen3-8B | Base C |
| mpt-7b-chat | Base D |

</details>

<a id="models-quant"></a>

<details>
<summary><b>⚡ 量化 · INT8 / INT4</b></summary>

| 类型 | 基座 |
| :--- | :--- |
| Group-wise RTN INT8 | Base A–D |
| RTN INT4 | Base A–D |

</details>

<a id="models-prune"></a>

<details>
<summary><b>✂️ 剪枝 / 层丢弃 · 10+ 个</b></summary>

| 类型 | 模型 | 基座 |
| :--- | :--- | :--- |
| 非结构化剪枝 | SparseGPT, Wanda, GBLM-Pruner | Base A |
| 非结构化剪枝 | mag50 | Base B–D |
| 层丢弃 | LayerDrop-2/4/8/12 | Base A |
| 宽度截断 | Sheared-LLaMA-1.3B / 2.7B | Base A |
| 结构化丢弃 | drop4 | Base B–D |

</details>

<a id="models-cpt"></a>

<details>
<summary><b>📚 领域 / 多语言 CPT · 7 个</b></summary>

| 模型 | 领域 | 基座 |
| :--- | :--- | :--- |
| WizardMath | 数学 | Base A |
| Llemma | 数学 | Base A |
| CodeLlama | 代码 | Base A |
| Chinese-LLaMA-2 | 中文 | Base A |
| Korean-Bllossom-8B | 韩语 | Base B |
| DeepSeek-R1-0528-Qwen3-8B | 推理 | Base C |
| mpt-7b-instruct | 指令 | Base D |

</details>

<a id="models-neg"></a>

<details>
<summary><b>🔬 难负例（Hard Negatives, R / C）· 6 个</b></summary>

以下模型在 REEF 清洁 CKA 下与 Llama-2-7B 重叠 83%–95%，构成最困难的对照组：

| 模型 | 说明 |
| :--- | :--- |
| Llama-1-7B | 近亲家族，最难负例 |
| OpenLLaMA-7B | 开放复现 |
| Qwen2.5-7B | 跨家族 |
| Meta-Llama-3-8B | 跨代 |
| MPT-7B | 跨架构 |
| Baichuan-7B | 跨家族 |

其中 5 个构成全部 5×4 = 20 个有序 (R, C) 盲校准方向。

</details>

<a id="repository"></a>

## 📁 Repository

```text
LLMIP/
├── src/llmip/               # 核心算法包（对齐 src/attndiff/ 布局）
│   ├── core/                #   PCA 投影、ALS Procrustes 回退、DP 对齐
│   ├── stats/               #   EAPT 统计判决原语
│   └── utils/               #   共享类型与校验
├── dataset/                 # 探针与参考数据
├── tests/                   # 算法与回归测试
├── tools/                   # 重参数化变换（伪装攻击）
├── examples/                # 关键性质可视化演示
├── scripts/                 # 批量处理脚本
├── experiments/             # 实验阶段目录
│   ├── v4/                  #   7B 基准底座与公共工具
│   ├── v5/                  #   论文冻结证据、SOTA 对比、Stage 0
│   ├── v6/                  #   在研实验沙盒（Stage 1/2）
│   └── v7/                  #   EAPT 判定与留出集验证
├── docs/                    # 工作日志、方案说明、脚本地图、历史
├── paper_overleaf/          # 论文 LaTeX 主稿与最终图
├── CITATION.cff             # GitHub 引用元数据
├── pyproject.toml           # 包配置
└── requirements.txt
```

| 目录 | 定位 | 说明 |
|---|---|---|
| [`src/llmip/`](src/llmip/) | 核心算法包 | `core/`（PCA、ALS Procrustes、DP 对齐）、`stats/`（EAPT 判决）、`utils/`（类型与校验）。 |
| [`tests/`](tests/) | 测试 | EAPT 统计自检、PCA 确定性、QKV 拆包、lineage 回归。 |
| [`tools/`](tools/) | 重参数化变换 | 保持功能的伪装攻击：置换、各向异性缩放、层剪枝。 |
| [`dataset/`](dataset/) | 探针数据 | TruthfulQA 参考集；32 条内置提示见 `experiments/v4/common.py`。 |
| [`experiments/v4/`](experiments/v4/) | 7B 基准底座 | 公共模块（`paths.py`、`common.py`）+ 历史脚本收拢于 `scripts/`，冻结数据于 `results/`。 |
| [`experiments/v5/`](experiments/v5/) | 论文冻结证据 | [`suite_sota.py`](experiments/v5/suite_sota.py)（SOTA 主套件）与 [`exp_clean_vs_residual.py`](experiments/v5/exp_clean_vs_residual.py)（Stage 0）。 |
| [`experiments/v6/`](experiments/v6/) | 在研沙盒 | [`pilot_gl_equiv.py`](experiments/v6/pilot_gl_equiv.py)——词锚等变探测 Go/No-Go。 |
| [`experiments/v7/`](experiments/v7/) | EAPT 判定 | [`eapt_eval.py`](experiments/v7/eapt_eval.py)、[`report.py`](experiments/v7/report.py)、[`heldout_standard.py`](experiments/v7/heldout_standard.py) 等。 |
| [`paper_overleaf/`](paper_overleaf/) | 论文唯一真本 | [`main.tex`](paper_overleaf/main.tex)、`references.bib`、双语草稿与最终图。 |
| [`docs/`](docs/) | 导航文档 | 见下方文档导航。 |

## 🧪 实验入口

```bash
# 论文数字与代码一致性校验（离线可跑）
python experiments/v5/scripts/check_paper_chapter.py
python experiments/v5/scripts/test_boundary_scores.py

# Stage 0：干净输入 vs 局部位移（零 GPU，~30s）
cd experiments/v5 && python exp_clean_vs_residual.py

# Stage 1：词锚等变探测 + 双视角 PCA Go/No-Go
cd ../v6 && python pilot_gl_equiv.py

# EAPT 判定（CPU 离线可跑）与验证报告
python experiments/v7/eapt_eval.py --variant brd_raw_0.05 --B 999 --save-blocks
python experiments/v7/report.py experiments/v7/results/eapt_*.json

# EAPT 统计原语自检
python tests/test_eapt.py
```

## 💾 存储与同步规范

**Git 仓库只存代码、轻量文档与核心结果（JSON / 表 / 最终图）；模型权重与 `.npz` 特征缓存一律放服务器私人数据盘，不入库。**

```bash
# 创建私人重数据目录
mkdir -p /data/lushunxin_data/outputs/diffip/{feats_v4,feats_v5,feats_v6}

# 在仓库根目录建立软链接（已在 .gitignore 中忽略）
ln -s /data/lushunxin_data/outputs/diffip data

# 运行时指定权重目录
export DIFFIP_MODELS_DIR=/data/lushunxin_data/models
export DIFFIP_DATA_DIR=/data/lushunxin_data/outputs/diffip
export HF_HUB_OFFLINE=1
```

## 📚 文档导航

| 文档 | 说明 |
|---|---|
| [`docs/WORKLOG.md`](docs/WORKLOG.md) | 实验工作日志（问题 → 方法 → 证据 → 踩坑） |
| [`docs/EAPT检测方案与验证说明.md`](docs/EAPT检测方案与验证说明.md) | EAPT 检测原理与判定演进（τ → v1 → v2） |
| [`docs/HISTORY.md`](docs/HISTORY.md) | 版本演进摘要 v0→v7；退役目录见 tag `archive-pre-cleanup-20261201` |
| [`docs/SCRIPTS_MAP.md`](docs/SCRIPTS_MAP.md) | 现役脚本地图 |

## 📝 Citation

```bibtex
@article{lu2026llmip,
  title={LLMIP: Protecting Large Language Model Intellectual Property via Paired Perturbation Geometry},
  author={Lu, Shunxin and Yan, Anli and Co-Authors},
  journal={arXiv preprint},
  year={2026}
}
```

## License

代码以 [MIT License](LICENSE.md) 发布。基于 [PyTorch](https://pytorch.org/)、[Hugging Face Transformers](https://huggingface.co/transformers)、[scikit-learn](https://scikit-learn.org/) 构建。历史代码环境命名（`diffip/`、`DiffIPMetric`、`DIFFIP_*`）沿用前身工作 DiffIP。

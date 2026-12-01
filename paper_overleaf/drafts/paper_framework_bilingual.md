# DiffIP-LLM 论文重写整体框架与英汉双语写作蓝图（Bilingual Paper Rewriting Framework & Figure Placement Map）

> **目标期刊 / Target Venue**：*IEEE Transactions on Information Forensics and Security (IEEE TIFS)*（`IEEEtran` 双栏期刊格式，目标成稿 **14 页**）  
> **工程主目录 / Workspace Root**：`d:/study/Diffip`｜**LaTeX 主目录**：`d:/study/Diffip/paper_overleaf/`｜**文献库**：`d:/study/Diffip/paper_overleaf/references.bib`（33 篇已核验条目）  
> **文档定位 / Purpose**：本文档仅用于确定全篇“**哪里到哪里**”的章节起止边界、段落逻辑链、**全套图表（Fig. 1–Fig. 11，Table I–Table IX，Algorithm 1）的精确插入位置**与**符号统一规范**；在确认本框架前，不改动 `main.tex` 与 `overleaf_upload/`。

---

## Part 0：整体架构、14 页篇幅规划与全篇符号统一（Architecture, Page Budget & Notation Sync）

### 0.1 全篇起止边界与篇幅分配总览（Where Starts & Where Ends）

| 章节 / Section | 英文起止范围（Where to Where — EN） | 中文起止边界（从哪里写到哪里 — ZH） | 预计篇幅 | 挂载图表 / 算法 |
| :--- | :--- | :--- | :---: | :--- |
| **Title & Abstract** | Starts from frontier LLM IP threat & baseline flaws $\rightarrow$ ends at quantitative gains & explicit scope boundaries | 从基础大模型 IP 盗用威胁与现有指纹缺陷写起 $\rightarrow$ 收束于核心实证指标、跨基座表现与诚实能力边界声明 | ~0.4 页 | — |
| **Sec. I: Introduction** | Starts from LLM pre-training investment & derivation threats $\rightarrow$ ends at 3 contributions & paper roadmap | 从预训练算力资产价值与衍生隐匿动机写起 $\rightarrow$ 经水印/权重/表征指纹瓶颈转入配对扰动视角与实证图 $\rightarrow$ 收束于 3 条贡献与结构导航 | ~1.6 页 | **Fig. 1** |
| **Sec. II: Background** | Starts from post-hoc provenance formulation $\rightarrow$ ends at 3 practical decoupling guarantees | 从免训练事后验证定义与角色符号（源/嫌疑/负锚点）写起 $\rightarrow$ 经两阶段解耦形式化 $(\mathcal{E}, \mathcal{V})$ $\rightarrow$ 收束于无侵入审计三项保障 | ~0.8 页 | **Fig. 2** |
| **Sec. III: Methodology** | Starts from local differential Jacobian hypothesis (Sec. III-A) $\rightarrow$ ends at 4 adaptive evasion robustness analyses (Sec. III-D) | 从“局部输入—隐状态微分响应”假设与整体流程写起 $\rightarrow$ 经连续嵌入微扰与 `even4` 采集、共享 PCA-8 与 ALS 逆变换、`1 - R²` 归一化与同 prompt 相对校准 $\rightarrow$ 收束于四类自适应攻击鲁棒性分析 | ~2.7 页 | **Fig. 3, Fig. 4, Fig. 5, Alg. 1** |
| **Sec. IV: Experimental Design** | Starts from RQ1–RQ5 research questions $\rightarrow$ ends at CPU runtime & archival profiling setup | 从 5 个核心研究问题（RQ1–RQ5）写起 $\rightarrow$ 经威胁模型与灰盒接口限定、36 模型/17 模型池、32 条探针数据集与评测指标 $\rightarrow$ 收束于单/三种子规则与 CPU 测试配置 | ~1.5 页 | **Table I** |
| **Sec. V: Empirical Results** | Starts from Base-A 20-direction calibration (V-A) $\rightarrow$ ends at distillation/width/tokenizer boundaries (V-E) | 从 Llama-2-7B 20 方向开集校准与 17 模型全谱对比（V-A）写起 $\rightarrow$ 经 4 基座×4 衍生诊断（V-B）、白盒与特征规避抗攻击测试（V-C）、2×2 机理与校准消融（V-D） $\rightarrow$ 收束于效率、维数/层数消融、删层压力与三项能力边界（V-E） | ~4.8 页 | **Fig. 6–11**, **Table II–VIII** |
| **Sec. VI: Related Work** | Starts from active model watermarking $\rightarrow$ ends at qualitative positioning matrix (`Table IX`) | 从参数正则与后门触发式 LLM 水印局限写起 $\rightarrow$ 经权重不变/干净表征/行为探测指纹分类梳理 $\rightarrow$ 收束于全维度对比定位表与核心差异总结 | ~0.9 页 | **Table IX** |
| **Sec. VII: Conclusion & Refs** | Starts from method & findings synthesis $\rightarrow$ ends at 4 future directions + 33 bibliography entries | 从核心框架与实证结论收束写起 $\rightarrow$ 经四项开放局限与未来方向（统一 $1-R^2$ 重校准、跨词表探测、黑盒 API 近似、蒸馏协同） $\rightarrow$ 收束于双栏齐平参考文献 | ~1.3 页 | Refs `[1]–[33]` |

---

### 0.2 全篇数学符号统一规范（Unified Notation Reconciliation Table）

在把新绘高质量矢量图（`llm_migration_v5/paper_figures/`）接入重写正文前，需要统一处理 **已有 `main.tex`** 与 **新版配图（`fig0`–`fig7`）** 之间存在的几处微小符号差异：

| 概念（Concept） | 旧版 `main.tex` 记号 | 新版 `paper_figures/` 图内记号 | 统一重写建议（Recommendation） |
| :--- | :--- | :--- | :--- |
| **源/受害者模型** (Source / Victim LLM) | $M_s$ | $V$（部分图题亦作 Victim $V$） | **建议统一采用 $M_s$**（与 TIFS 论文惯例一致）；若直接复用 `fig1_method_overview.pdf` / `fig2_principle_subspace.pdf`，要么同步修改画图脚本中的 `V -> M_s`（推荐，工作量极小），要么在 Sec. II 注明 Victim source model $M_s$（图内简记 $V$） |
| **嫌疑模型 / 负锚点 / 留出负模型** | $\hat{M}$, $R_{\mathrm{neg}}$, $M_{\mathrm{hold}}$ | $\hat{M}$, $R_{\mathrm{neg}}$（一致） | **全部保持 $\hat{M}, R_{\mathrm{neg}}, M_{\mathrm{hold}}$** |
| **ALS 正交矩阵与对角缩放矩阵** | $\mathbf{R} \in O(d)$, $\diag(\boldsymbol{\lambda})$ | $\mathbf{Q}_\ell \in O(d)$, $\mathbf{S}_\ell$ | **强烈建议统一为 $\mathbf{Q}_\ell \in O(d)$ 与 $\mathbf{S}_\ell = \diag(\boldsymbol{\lambda}_\ell)$**（既避开正交矩阵 $\mathbf{R}$ 与相关系数 $r$ / 未解释方差 $R_\ell^2$ 的字母视觉冲突，又直接与 `fig1_method_overview.pdf`、`fig2_principle_subspace.pdf`、`fig2_principle_mechanism.pdf` 保持 100% 一致） |
| **层样本残差与方差归一化残差** | $\delta_{p,\ell}$, $\tilde{\delta}_{p,\ell}$ | $d_\ell$（`fig7` 原始距离），$1 - R_\ell^2$（概念图） | **正文公式双标**：写明层样本残差 $\delta_{p,\ell} = \mathcal{J}^\star/N$，归一化未解释方差分数 $\tilde{\delta}_{p,\ell} = \clip(\delta_{p,\ell}/\max(V_\ell^{(M_s)},\varepsilon),0,1)$ 即代表局部响应流形的 $1 - R_\ell^2$ 残差 |
| **模型对相似度分数** | $\mathrm{sim}_{p,s}(\hat{M}, M_s)$ / $\mathrm{sim}_{p,s}^{\mathrm{norm}}$ | $S_p(\cdot, V)$（`fig1`）/ $S$（`fig4, fig6`） | **建议正文统一用 $S_{p,s}(\hat{M}, M_s)$ 与 $S_{p,s}^{\mathrm{norm}}(\hat{M}, M_s)$**（下标保留样本/种子索引，与所有实验图坐标轴 `Trajectory Similarity S`、`S_p` 完全对齐） |
| **输入噪声样本张量** | $\boldsymbol{\Xi}_{p,s}^{(j)}$ | $\boldsymbol{\varepsilon}_j$（`fig_manifold_jacobian.pdf`） | **统一**：令整句扰动矩阵为 $\boldsymbol{\Xi}_{p,s}^{(j)} \in \mathbb{R}^{T_p \times D}$，在局部切空间示意与一阶 Taylor 展开中记单样本嵌入位移为 $\boldsymbol{\varepsilon}_j$（与 Fig. 4 一致） |

---

## Part 1：全篇图表位置与素材映射总表（Master Figure, Algorithm & Table Placement Map）

> **图片资产来源说明**：  
> - `paper_overleaf/figures/`：当前编译版使用的 8 张图（其中 `fig1_intro_motivation.pdf` 已按你批注完成“去括号、去图面文字框”精修）。  
> - `llm_migration_v5/paper_figures/`：新版成体系的顶刊风格矢量组图（含 TikZ 概念图 `fig0`、方法总览 `fig1`、局部 Jacobian 流形图 `fig_manifold_jacobian`、2.5D 子空间图 `fig2_principle_subspace`、组合图 `fig3–fig7` 及 18 张单实验拆分子图 `exp_standalone/exp01..exp18.pdf`）。  
> **设计原则**：每个视觉元素均标明 **首选图（Primary Asset）**、**备选/拆分方案（Alt / Standalone）**、**精确插入位置（Exact Anchor）** 及 **去冗优化备注（Polish Notes）**。

### 1.1 全文插图与算法总表（Fig. 1 – Fig. 11 & Algorithm 1）

| 编号 | 英文/中文图题要点 | 首选矢量 PDF 路径 | 备选 / 拆分子图路径 | 版式宽度 | 精确插入位置（插在哪里） | 叙事功能与视觉修饰建议 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Fig. 1** | **EN**: Empirical Motivation on `Llama-2-7B` (Clean CKA Inversion vs. Paired Perturbation & Evasion Resilience)<br>**ZH**: `Llama-2-7B` 实证动机图（干净激活误报倒挂 vs. 配对扰动分布及白盒规避保真度） | `paper_overleaf/figures/fig1_intro_motivation.pdf` | —（已精修完成） | `figure*`（双栏 `0.90\textwidth`） | **Sec. I (Introduction)**，紧接第 3 段（P3）实证转折句之后 | 仿 REEF 开篇实证冲击；**已完成去图例括号与去图面气泡文字框**，直接可用 |
| **Fig. 2** | **EN**: Conceptual Two-Stage Framework of Paired Perturbation-Geometry IP Protection ($\mathcal{E}$ & $\mathcal{V}$)<br>**ZH**: 两阶段解耦概念框架图（参考指纹提取 $\mathcal{E}$ 与对称不变审计校准 $\mathcal{V}$） | `llm_migration_v5/paper_figures/fig0_conceptual_pipeline.pdf` | `paper_overleaf/main.tex` 原内联 TikZ（L117–166） | `figure`（单栏 `\columnwidth`） | **Sec. II (Background)**，紧接 $(\mathcal{E}, \mathcal{V})$ 两阶段形式化列表之后 | 以干净矢量框图替代原 `main.tex` 内联 TikZ；建议重写时微调图内 `(+ Anchor)` 为简洁标签（去括号） |
| **Fig. 3** | **EN**: End-to-End Architecture & Four-Stage Implementation Pipeline of DiffIP-LLM<br>**ZH**: `DiffIP-LLM` 四阶段端到端实现总览图（探测 $\rightarrow$ 子空间 $\rightarrow$ ALS $\rightarrow$ 校准） | `llm_migration_v5/paper_figures/fig1_method_overview.pdf` | `paper_overleaf/figures/fig2_architecture_overview.pdf` | `figure*`（双栏 `0.92\textwidth`） | **Sec. III (Methodology)** 开篇第 1–2 段后（**III-A 之前**） | 鸟瞰方法全局四阶段与关键张量流转；若采用 `fig1_method_overview.pdf`，需按 Part 0.2 统一符号 $V / \mathbf{Q}_\ell / \mathbf{S}_\ell$ |
| **Fig. 4** | **EN**: Global Linguistic Output Manifold vs. Zoomed Local Tangent Space $T_{\mathbf{E}_p}\mathcal{M}$ and Input–Hidden Jacobian $\mathbf{J}(\mathbf{E}_p)$<br>**ZH**: 全局语言流形与局域切空间微扰探测原理示意图 | `llm_migration_v5/paper_figures/fig_manifold_jacobian.pdf` | —（新增机理概念图） | `figure*`（双栏 `0.86\textwidth`） | **Sec. III-A**，紧接公式 (1)–(2)（嵌入微扰批 $\tilde{\mathbf{E}}_{p,s}$ 与 token 均值池化）之后 | 直观解释为何连续嵌入 $\sigma=2\times 10^{-3}$ 微扰能绕过干净语义收敛、追踪遗传局部 Jacobian |
| **Fig. 5** | **EN**: 2.5D Geometric Subspace Alignment Mechanism (Derived vs. Independent vs. Scrambled Pairing)<br>**ZH**: 2.5D 几何子空间逆变换对照图（衍生对齐、独立不相容子空间、打乱配对塌缩） | `llm_migration_v5/paper_figures/fig2_principle_subspace.pdf` | `paper_overleaf/figures/fig3_manifold_geometry.pdf`（含 prompt 协变实证柱图）；`llm_migration_v5/paper_figures/fig2_principle_mechanism.pdf`（小模型实证+机理二合一） | `figure*`（双栏 `0.92\textwidth`） | **Sec. III-B**，紧接公式 (7)–(8)（ALS 目标与 $1-R_\ell^2$ 归一化残差）之后 | 视觉闭环解释 III-B 正交+对角逆变换为何能吸收白盒重构同时拒绝独立模型与无配对混杂；其中 (c) 的 Prompt 协变由 Sec. V-D Fig. 10 深入展开 |
| **Alg. 1** | **EN**: DiffIP-LLM Fingerprint Extraction and Verification Algorithm<br>**ZH**: `DiffIP-LLM` 指纹提取与校准验证完整算法伪代码 | 内联 `algorithm` 环境（`main.tex` L329–356） | — | `algorithm`（单栏） | **Sec. III-C 末尾**（公式 $\Delta_{p,s}$ 与阈值 $\tau_0$ 定义之后、III-D 之前） | 给足工程可复现细节（1 clean + 127 noise、shared SVD、ALS `T=100, tol=1e-8`、held-out decision）；同步符号 $\mathbf{Q}_\ell, \boldsymbol{\lambda}$ |
| **Fig. 6** | **EN**: Base-A Checkpoint Similarity Spectrum, 20-Direction Open-Set Calibration, and Per-Anchor Generalization<br>**ZH**: `Llama-2-7B` 17 模型谱分布、20 方向配对规则门控及 5 个参考锚点泛化表现 | `llm_migration_v5/paper_figures/fig3_main_lineage_eval.pdf` | `exp_standalone/` 拆分子图：`exp03_checkpoint_spectrum.pdf`, `exp01_openset_sota_comparison.pdf`, `exp04_per_anchor_generalization.pdf` | `figure*`（双栏 `0.94\textwidth`） | **Sec. V-A**，插在 **Table II 与 Table III 分析段之间**（先出 20 方向门控，再用 Fig. 6 把 10 正 vs. 6 负全局拉开展示） | 一图囊括谱系拉开宽度（`10/10 > Max Neg`）+ `18/20`（`max2` 实证 `20/20`）+ 跨 5 锚点 FPR $\le 0.055$；**精修建议**：参照 Fig. 1 去掉图内方框说明与图例多余括号 |
| **Fig. 7** | **EN**: 16-Subplot Multi-Metric Comparison Across 4 Foundation Bases $\times$ 4 Derivation Mechanisms<br>**ZH**: 四基座 × 四衍生机制 16 宫格全维度指标对比图 | `paper_overleaf/figures/fig_sota_4bases_4types.pdf` | —（须保留 `trim=0pt 24pt 0pt 22pt,clip` 裁剪图底残留副标题） | `figure*`（双栏 `0.84\textwidth`） | **Sec. V-B**，紧接 **Table IV** 之后 | 直观呈现在全部 16 个 Base×Role 格子里，归一化 `DiffIP-LLM` 的蓝色 AUC、绿色 `TPR@5%FPR` 与橙色分离分值相对基线的整体优势 |
| **Fig. 8** | **EN**: Cross-Base $4\times 4$ Discrimination Matrix, Base-C Mid-Layer Energy Explosion Diagnosis, and Normalized AUC Gain<br>**ZH**: 跨基座 4×4 判别矩阵、Qwen3-8B 中层方差爆炸诊断与归一化前后 AUC 跃升 | `llm_migration_v5/paper_figures/fig7_cross_base_diagnosis.pdf` | `exp_standalone/`: `exp16_cross_base_matrix.pdf`, `exp17_midlayer_energy_diagnosis.pdf`, `exp18_multibase_auc_comparison.pdf`；或 `paper_overleaf/figures/fig_cross_base_heatmap.pdf` | `figure*`（双栏 `0.92\textwidth`） | **Sec. V-B**，紧接 **Table V** 与交叉对角诊断解析段之后 | 揭示“为何需要 $1-R_\ell^2$ 归一化”的核心因果图：把 `Qwen3-8B` L12/L23 距离暴涨至 $210/189$（AUC `0.587 -> 0.999`）与 `MPT-7B` 压缩（`0.835 -> 1.000`）一网打尽 |
| **Fig. 9** | **EN**: Robustness Against White-Box Reparameterizations, 9 Nonlinear Activation Warps, RankGauss & Equal-RMS Mixing<br>**ZH**: 白盒重参数化、9 种非线性变换、RankGauss 边缘归一化与跨族权重混合鲁棒性 | `llm_migration_v5/paper_figures/fig4_camouflage_robustness.pdf` | `exp_standalone/`: `exp02_camouflage_robustness.pdf`, `exp05_nonlinear_transforms.pdf`, `exp06_marginal_and_mixing.pdf` | `figure*`（双栏 `0.92\textwidth`） | **Sec. V-C**，紧接 **Table VI** 之后、非线性变换列表之前或之中 | 用柱图与误差棒可视化 **Exp C / E / G**：8 种光滑变换全 `32/32` 胜、RankGauss `32/32`、`50%` 异构混合仍保 `29/32` 胜，打破配对即坠入红线底端 |
| **Fig. 10** | **EN**: $2\times 2$ Mechanism Dissection, Calibration Ablation ($r=0.9556$) & Unseen-Seed Generalization (`3123–5123`)<br>**ZH**: 2×2 机理对照、校准消融（$r=0.9556$）与未见随机种子泛化稳定图 | `llm_migration_v5/paper_figures/fig5_mechanism_calibration.pdf` | `exp_standalone/`: `exp07_mechanism_2x2.pdf`, `exp08_calibration_ablation.pdf`, `exp09_multiseed_generalization.pdf`；或 `paper_overleaf/figures/fig_mechanism_calibration.pdf` | `figure*`（双栏 `0.92\textwidth`） | **Sec. V-D**，与 **Table VII** 配对放置于 2×2 机理分析段首 | 为 RQ3 提供完整实证支点：配对扰动驱动信号、ALS 保障缩放不变性、同 prompt $\Delta_p$ 解决 `AUC=0.702 -> 0.9998`，未见种子 `max2` 达 `20/20` |
| **Fig. 11** | **EN**: Archival Storage, CPU Latency, Sample Budget Convergence ($N$), PCA/Layer Ablations, LayerDrop Stress & Scope Boundaries<br>**ZH**: 存储与 CPU 时延效率、样本数收敛、PCA/层数消融、删层抗性与三项能力边界综合图 | `llm_migration_v5/paper_figures/fig6_efficiency_and_ablations.pdf` | `exp_standalone/exp10..exp15.pdf`；或双图替代：`paper_overleaf/figures/fig_ablation_pca_layers.pdf` + `paper_overleaf/figures/fig_efficiency.pdf` | `figure*`（双栏 `0.94\textwidth`） | **Sec. V-E**（效率与消融/边界节），置于 V-E1 与 **Table VIII** 旁，跨越 V-E1/V-E2/V-E3 串联引用 | 建议若排版字号紧凑度允许，优先用 `fig6_efficiency_and_ablations.pdf`（补足老版缺失的 $N \in \{8..128\}$ 收敛曲线与 `7B vs 0.5B` 删层断崖曲线）；若需极高单图字号清晰度，可从 `exp10..exp15` 拼组为两组两栏图 |

> **图面洁净度提示（依据用户在 Fig. 1 上的批注习惯）**：重写排版后期如需统一图像风格，建议对 `fig3`、`fig5`、`fig6`、`fig7` 执行一次与 `fig1_intro_motivation.pdf` 同标准的轻量精修——即清除图内大块矩形解释文字框与冗余图例括号，将文字说明收敛至正文与图注中。

---

### 1.2 全文表格总表（Table I – Table IX）

| 编号 | 英文/中文表题要点 | 版式 | 精确插入位置 | 关键核验指标摘要 |
| :--- | :--- | :---: | :--- | :--- |
| **Table I** | **EN**: Summary of Source, Derived Positive, and Hard Independent Negative Models<br>**ZH**: 源基座、衍生正例与难独立负模型评测全集汇总表 | `table`（单栏） | **Sec. IV-B**（Model Description 枚举列表后） | Base A (`Llama-2-7B`) 17+ 衍生品（含 `LayerDrop-2/4/8/12`、`Sheared-1.3B/2.7B`、4 领域 CPT、14 伪装）、Base B/C/D、7 独立负模型 |
| **Table II** | **EN**: Matched-Rule 20-Direction Cross-Negative Verification on `Llama-2-7B`<br>**ZH**: 相同校准规则下 `Llama-2-7B` 20 方向交叉验证对比表 | `table`（单栏 + 表注） | **Sec. V-A1**（开篇即给出核心定量对比） | `DiffIP-LLM`: `n=11,520`, Acc `99.04%`, Prec `99.68%`, Rec `99.24%`, F1 `0.9946`, `18/20` (`2.58%` FPR)；明确标注单标量基线 `n=240`、`50.00%` FPR（`HuRef/AWM` AUC 仍为 `1.000`）口径差异 |
| **Table III** | **EN**: Raw Similarity Breakdown on Extended 17-Model `Llama-2-7B` Pool & Hard Negatives<br>**ZH**: `Llama-2-7B` 扩展 17 模型池原始相似度与基线失效明细表 | `table*`（双栏） | **Sec. V-A2**（17 模型扩展池分析首段后） | Prune `0.528–0.559`、INT4/8 `0.383/0.366`、Chat/Vicuna `0.363/0.324`、LayerDrop-2/4/8/12 `0.3604–0.3425`（`96/96` wins）、CPT `0.263–0.353`、6 负例 `0.2525–0.2537`；`REEF even4 neg_max=0.9720 (AUC 0.8704)`；`Sheared` width boundary `0.253` |
| **Table IV** | **EN**: Main Comparison Across 4 Foundation Bases $\times$ 4 Derivation Roles & Camouflage (`Test`)<br>**ZH**: 四基座 × 四衍生机制主对比与自适应攻击鲁棒性总表 | `table*`（双栏） | **Sec. V-B**（多基座综述段后，紧接 Fig. 7） | `DiffIP-LLM`（无权重读取）：Prune `1.000`, Quant `1.000`, FT `1.000`, Domain `0.976`（3-seed 16/16 均 `1.000`）；`REEF` `0.799/0.915/0.982/0.964`；`HuRef/AWM` 未伪装读取权重达 `1.000`，但在 `Test` 缩放/旋转列崩溃 |
| **Table V** | **EN**: Cross-Base $4\times 4$ Discrimination Matrix Using $\exp(-\overline{1 - R_\ell^2})$<br>**ZH**: 归一化相似度跨基座 4×4 混淆判别矩阵表 | `table`（单栏） | **Sec. V-B**（与 Fig. 8 邻近排布） | 对角线 `0.632±0.092` (Base A)、`0.602±0.096` (B)、`0.425±0.008` (C)、`0.447±0.007` (D)；全非对角稳定锁定 `0.376–0.379`（$\mathrm{std}\le 0.0005$） |
| **Table VI** | **EN**: Robustness Against White-Box Function-Preserving Reparameterization on `Llama-2-7b-chat-hf`<br>**ZH**: `Llama-2-7b-chat-hf` 白盒等价重参数化规避测试对比表 | `table`（单栏） | **Sec. V-C**（白盒规避小节开头） | `DiffIP-LLM` Raw `0.3634 -> 0.3626 (99.8% retained)` / Norm `0.6349 -> 0.6025 (94.9%) -> 0.6201 (97.7%)`；`HuRef` 跌至 `0.3153/0.5248`，`AWM` 跌至 `0.2184/0.0362`，`REEF` 跌破自身负例上限 `0.9701` |
| **Table VII** | **EN**: Factorial Mechanism Dissection ($2\times 2$) and Calibration Ablations on `Llama-2-7B`<br>**ZH**: 2×2 因果机理拆解与同 prompt 校准方式对比表 | `table*`（双栏） | **Sec. V-D**（机理拆解分析首段后，紧接 Fig. 10） | `TQA+CKA` (`0.9676 vs 0.9701`), `TQA+ALS` (`~1e-87`), `Perturbed+CKA` (`0.5437 vs 0.1395`), `Perturbed+ALS Raw/Norm`, `Shuffle` 归零；全局/均值/错位校准 `AUC=0.644–0.702` vs. 同 prompt $\Delta_p$ `0.9998`；跨尺度 `0.5B->7B` 仅 `15.4%` 召回 |
| **Table VIII** | **EN**: CPU Online Comparison Latency, Offline Forward Budget & Archival Storage Footprint<br>**ZH**: CPU 在线验证耗时、离线前向次数与指纹归档存储开销表 | `table`（单栏） | **Sec. V-E1**（计算与存储效率分析段） | 在线 CPU 耗时 `16.42 s`（`4.4 s` 单评估，`5.6×` 快于 `HuRef 91.73 s`，`16.4×` 快于 `AWM 268.71 s`），单探针 `0.03125 MB`（`32 KB` f64 / `16 KB` f32）与全量 `32×3` 归档 `3.0 / 1.5 MB`（对 `REEF 100 MB` 压缩 `33–67×`）；明确披露一次性离线 `4,096` 次批次前向 vs. `REEF 200` 次 |
| **Table IX** | **EN**: Qualitative Comparison Between `DiffIP-LLM` and Existing LLM IP Protection Methods<br>**ZH**: `DiffIP-LLM` 与现有主流 LLM IP 保护方案多维特性定位对比表 | `table`（单栏） | **Sec. VI-B**（Related Work 末尾收束段） | 从 Training-Free、No Suspect Weights、Rot+Scale ($\gamma'$)、Layer-Drop（至多 12 层）、Prompt Calib. ($\Delta_p$)、Storage/Model 六维横向对比 `IF`, `LLMmap`, `HuRef`, `AWM`, `REEF`, `DiffIP`, `DiffIP-LLM` |

---

## Part 2：分章节逐段英汉细纲（Section-by-Section & Paragraph-by-Paragraph Blueprint）

> 本部分精确规定每一章、每一小节及每一自然段的**起点与终点（哪里到哪里）**、**核心论点**、**必须锚定的真实数据**，并用 `[>>> INSERT ... <<<]` 显式标出每张图与每张表的落点。

---

### 标题与摘要（Title & Abstract）

- **Scope Boundary（起止边界）**：
  - **EN**: Starts from high pre-training investment and vulnerability of weight/clean-activation LLM fingerprints $\rightarrow$ introduces paired embedding-perturbation + ALS + $\Delta_p$ + $1 - R_\ell^2$ $\rightarrow$ ends at empirical gains and honest boundaries (distillation, width truncation, tokenizer change).
  - **ZH**: 从基础大模型高额研发投入与现有静态权重/干净表征指纹的脆弱性写起 $\rightarrow$ 引出 `DiffIP-LLM`（连续嵌入配对微扰 + 共享 PCA-8 + 闭式 ALS 逆变换 + 同 prompt 校准 + $1-R_\ell^2$ 归一化） $\rightarrow$ 以 20 方向基准（`99.04%`、`0.9998` AUC）、白盒规避保持度（`99.8%` 原始 / `97.7%` 归一化）、四基座 16 单元结果及三项明确能力边界收束。

---

### Section I: Introduction（引言）

- **Scope Boundary（起止边界）**：
  - **EN**: Starts from foundation LLM value & derivative misappropriation incentives (`P1`) $\rightarrow$ critiques watermarking & existing post-hoc baselines (`P2`) $\rightarrow$ introduces paired local perturbation geometry + empirical visual comparison (`P3` + **Fig. 1**) $\rightarrow$ diagnoses two transfer calibration blockers (`P4`) $\rightarrow$ summarizes framework (`P5`), 3 core contributions, and paper roadmap.
  - **ZH**: 从前沿 LLM 知识产权资产价值与未授权衍生痛点出发（`P1`）$\rightarrow$ 对比剖析主动水印、静态权重指纹与单次前向表征指纹的双重失效机制（`P2`）$\rightarrow$ 仿 REEF 引言写法，先提出“配对局部扰动几何”视角并引用表示收敛理论，再用 **Fig. 1** 直观展示干净激活误报倒挂与白盒规避崩溃反转（`P3`）$\rightarrow$ 揭示迁移到自回归 Transformer 的两大新障碍（跨提示协变与 5 个数量级方差失配）（`P4`）$\rightarrow$ 给出 `DiffIP-LLM` 技术概览（`P5`）、三大贡献点与全文结构导览。

- **Paragraph Plan（逐段细纲）**：
  1. **P1 (Threat & Value Motivation / 资产价值与衍生盗用威胁)**: Llama-2/3、Qwen2.5/3 预训练成本；开源与商业条款下的五类窃取隐匿手段（SFT、领域 CPT、量化、非结构化/结构化剪枝、参数混淆）。
  2. **P2 (Bottlenecks of Prior Defenses / 现有方案瓶颈)**: Active Watermarking (`IF`, `TRAP`) 伤效用且怕 `MEraser` 擦除、无法追溯旧模型；Post-hoc Fingerprinting 分两枝：`HuRef`/`AWM` 怕各向异性缩放与 `Rot+RMSNorm γ'` 且在领域 CPT 下大幅衰减；`REEF` 因独立模型在干净文本上学到趋同语义流形导致严重假阳性。
  3. **P3 (Core Perspective Transition — REEF Style / 核心视角切入与实证反差)**: 引用表示收敛文献 (`Kornblith2019CKA`, `Zou2023RepE`, `Huh2024Platonic`) 说明干净表征反映共有语义；对比微扰连续输入嵌入捕捉的输入—隐状态 Jacobian (`Yan2025TIFS`, `Li2025DiffIP`)。点明 **Fig. 1(a)**：`REEF` 将无关 `Llama-1-7B` (`0.970`) 排在衍生 `Llama-2-chat` (`0.968`) 之前；`DiffIP-LLM` 将 6 个独立大模型锁在 `0.2525–0.2537` 底线之下而稳拉全部衍生品。点明 **Fig. 1(b)**：`Aniso-Scale` 与 `Rot+RMSNorm γ'` 下 `HuRef` (`0.32/0.52`)、`AWM` (`0.22/0.04`) 崩溃，`REEF` 跌破自身负例线 (`0.970`)，本文保持 `97.7%` 归一化（`99.8%` 原始）且远离 `0.379` 底线。

  > **[>>> INSERT Fig. 1 (`fig1_intro_motivation.pdf`, `figure*`) HERE <<<]**  
  > - **EN Rationale**: Placed immediately after P3 to anchor the visual contrast before presenting methodological challenges, matching REEF's empirical-first hook.  
  > - **ZH 放置理由**：紧跟 P3 实证分析段，用双栏大图在第一时间给审稿人形成“干净激活误报倒挂 vs. 扰动几何抗规避”的强视觉冲击。

  4. **P4 (Two Migration Calibration Challenges / 跨模态迁移的两大新障碍)**: 第一，`DiffIP` 思想直接套用到文本提示会产生 $r = 0.9556$ 跨提示协变，致固定全局阈值失败（`AUC = 0.702`）；第二，跨架构中层激活方差横跨 5 个数量级（`Qwen3-8B` 暴涨、`MPT-7B` 压缩），导致未归一化指数 MSE 塌缩或饱和。
  5. **P5 (Proposed Framework Summary / 方法一句话总览)**: `DiffIP-LLM` 免训练、免读嫌疑权重；$\sigma = 2\times 10^{-3}$、`even4` 均值池化、共享 PCA-8（`32 KB` f64 / `16 KB` f32 每探针）、闭式 ALS 正交+对角逆变换、同 prompt 相对锚点校准 $\Delta_p$ 与 $1-R_\ell^2$ 归一化。
  6. **P6–P7 (Contributions & Roadmap / 核心贡献三条与文章导览)**: 三条贡献（几何+ALS 免读权重；$\Delta_p$+$1-R_\ell^2$ 诊断并解决两大统计失配；Base-A/4 基座/白盒抗性/边界全量实证）+ Sec. II–VII Roadmap。

---

### Section II: Background（背景与形式化问题定义）

- **Scope Boundary（起止边界）**：
  - **EN**: Starts from post-hoc LLM IP verification setting & actor definitions ($M_s, \hat{M}, R_{\mathrm{neg}}$) $\rightarrow$ defines the decoupled $(\mathcal{E}, \mathcal{V})$ interface $\rightarrow$ ends at three audit guarantees (**Fig. 2**).
  - **ZH**: 从事后指纹对比主动水印的定位切入，界定源模型 $M_s$、嫌疑模型 $\hat{M}$ 与公开无关负锚点 $R_{\mathrm{neg}}$ 的角色 $\rightarrow$ 形式化指纹提取器 $\mathcal{E}$ 与校准验证器 $\mathcal{V}$ 的两阶段解耦协议 $\rightarrow$ 收束于零训练侵入、轻量存档与跨变更鲁棒三项核心保障。

- **Paragraph Plan（逐段细纲）**：
  1. **P1 + Formal Protocol Bullets**: 阐述 post-hoc 验证目标，并列定义两阶段算子：
     - $\mathcal{E}(M; \mathcal{P}, \mathcal{L}, \sigma) \rightarrow \mathcal{F}^{(M)}$（仅通过灰盒前向 hook 采集，不读参数权重、不求梯度）。
     - $\mathcal{V}(\mathcal{F}^{(M_s)}, \mathcal{F}^{(\hat{M})}, \mathcal{F}^{(R_{\mathrm{neg}})}; \tau_0) \rightarrow \{0,1\}$（对称逆变换对齐 + 相对锚点校准 $\Delta_{p,s}$ + 门控阈值 $\tau_0$ 判定）。

  > **[>>> INSERT Fig. 2 (`fig0_conceptual_pipeline.pdf`, `figure` 单栏) HERE <<<]**  
  > - **EN Rationale**: Placed right after the $(\mathcal{E}, \mathcal{V})$ bullets so readers visualize Stage 1 (offline archival extraction) vs. Stage 2 (online symmetry-invariant verification) before diving into equations.  
  > - **ZH 放置理由**：紧跟形式化两阶段列表后插入概念框图，让读者先形成“离线一次建库 + 在线对称比对”的宏观心智模型，再进入第 III 节数学推导。

  2. **P2 (Three Practical Guarantees / 三项工程保证)**: (1) 不干扰 $M_s$ 预训练或对齐效果；(2) $32\text{ KB}$ 探针（$3.0\text{ MB}$ 全档）极低归档存储；(3) 对结构化剪层、量化、领域续训及隐藏流可逆重参数化保持验证有效性。

---

### Section III: Methodology（方法论）

- **Scope Boundary（起止边界）**：
  - **EN**: Starts from local Jacobian hypothesis & 4-stage pipeline overview (`P1–P2` + **Fig. 3**) $\rightarrow$ covers continuous probing (III-A + **Fig. 4**), shared PCA-8 + ALS reversion + $1-R_\ell^2$ normalization (III-B + **Fig. 5**), same-prompt calibration + **Alg. 1** (III-C) $\rightarrow$ ends at theoretical robustness analysis against 4 adaptive evasion threats (III-D).
  - **ZH**: 从“局部微分响应（输入—隐状态 Jacobian）具有谱系特异性”核心假设与四阶段流程导引写起 $\rightarrow$ 经连续嵌入微扰与 `even4` 采集（III-A）、跨层共享 PCA-8 与 ALS 闭式正交+对角逆变换及方差归一化（III-B）、同 prompt 相对校准与阈值门控（III-C + 算法 1） $\rightarrow$ 收束于面向四类自适应规避策略的理论机制分析（III-D）。

- **Subsections & Paragraph Plan（分小节与逐段细纲）**：
  - **Sec. III Opening (Hypothesis & Overview / 假设提出与四阶段架构总览)**:
    - **P1**: 论证干净激活反映宏观共性语义，而围绕 $\mathbf{E}_p$ 施以小幅各向同性位移追踪输入—隐状态 Jacobian，衍生品仅微扰该局部子空间。
    - **P2**: 引出端到端四阶段实现管线（Perturbation Probing, Subspace Acquisition, Reversion Alignment, Copyright Verification）。

    > **[>>> INSERT Fig. 3 (`fig1_method_overview.pdf`, `figure*`；备选 `fig2_architecture_overview.pdf`) HERE <<<]**  
    > - **EN Rationale**: Anchors the entire Sec. III by displaying the 4 operational modules and exact tensor shapes ($N=128$, `even4`, $\mathbf{Z}_{p,\ell}\in\mathbb{R}^{128\times 8}$, ALS, $\Delta_p$) before subsection details.  
    > - **ZH 放置理由**：放在 Sec. III-A 之前，先给全章方法铺好四阶段全局路线图与张量维度锚点。

  - **Sec. III-A: Paired Embedding-Perturbation Probing and Sparse Layer Acquisition（配对嵌入微扰探测与稀疏采样）**:
    - **P1 + Eq. (1)**: 解释文本离散性迫使微扰转向连续 Token Embedding，构造配对批 $\tilde{\mathbf{E}}_{p,s}^{(0)} = \mathbf{E}_p,\; \tilde{\mathbf{E}}_{p,s}^{(j)} = \mathbf{E}_p + \boldsymbol{\Xi}_{p,s}^{(j)}$（$\sigma = 2\times 10^{-3}$, $N=128$）；强调跨模型使用相同确定性种子 $s$ 实现样本点 $j$ 的一一对应。
    - **P2 + Eqs. (2)–(3)**: 通过 `inputs_embeds` 前向抽取，对 $T_p$ 个 token 做均值池化（$\mathbf{h}_{p,\ell}^{(j)} \in \mathbb{R}^D$），并在动态适应删层深度 $L$ 的 4 个均匀间隔层 $\mathcal{L}_{\mathrm{even4}}$ 收集响应云 $\mathbf{H}_{p,\ell}^{(M)} \in \mathbb{R}^{N\times D}$（32 层为 `{0,10,21,31}`，28 层为 `{0,9,18,27}`）。说明 `even4` 避开末层词表投影噪声累积。

    > **[>>> INSERT Fig. 4 (`fig_manifold_jacobian.pdf`, `figure*`) HERE <<<]**  
    > - **EN Rationale**: Placed at the end of III-A right after Eq. (3) to link abstract tensor equations back to the geometry of zooming from global manifold $f(\mathcal{X})$ into the tangent space $T_{\mathbf{E}_p}\mathcal{M}$ and Jacobian $\mathbf{J}(\mathbf{E}_p)$.  
    > - **ZH 放置理由**：紧接局部微扰与切空间样本收集公式之后，直观图示如何从全局输出流形放大到局部切平面，用配对微小噪声探出遗传 Jacobian 特征。

  - **Sec. III-B: Compact PCA Projection, Closed-Form ALS Reversion & Variance Normalization（紧凑 PCA 投影、闭式 ALS 逆变换与方差归一化）**:
    - **P1 + Eq. (4)**: 解决 $N=128 \ll D$ 病态性与存储膨胀：将 $K=4$ 层云纵向堆叠为 $\mathbb{R}^{KN \times D}$，去均值后做截断 SVD 拟合单个共享基 $\mathbf{V}_p^{(M)} \in \mathbb{R}^{D\times d}$（$d=8$，满足秩上限 $d \le KN-1=511$），投影得 $\mathbf{Z}_{p,\ell}^{(M)} \in \mathbb{R}^{N\times d}$（每探针仅 `32 KB` f64 / `16 KB` f32），且基矩阵相互独立可比不同隐藏宽度。
    - **P2 + Eqs. (5)–(7)**: 定义去中心化点云矩阵 $\mathbf{X}_\ell, \mathbf{Y}_\ell \in \mathbb{R}^{d\times N}$，建立联合“正交旋转 + 对角缩放”ALS 目标函数 $\min_{\mathbf{Q}_\ell^\top \mathbf{Q}_\ell = \mathbf{I}_d, \boldsymbol{\lambda}_\ell} \|\mathbf{Q}_\ell\diag(\boldsymbol{\lambda}_\ell)\mathbf{X}_\ell - \mathbf{Y}_\ell\|_F^2$（解释为何纯正交对各向异性缩放无效，而无约束回归又过拟合无关负模型）；给出闭式 Procrustes SVD 步与对角闭式缩放步，停机准则 $|\mathcal{J}^{(t-1)}-\mathcal{J}^{(t)}| \le 10^{-8}$ 或 $T_{\max}=100$。
    - **P3 + Eqs. (8)–(9)**: 说明在 `even4` 下关闭跨层动态规划（DP）以免伪匹配；给出原始聚合相似度 $S_{p,s}$ 与**跨基座方差归一化未解释方差公式 ($1 - R_\ell^2$)** $\tilde{\delta}_{p,\ell} = \clip(\delta_{p,\ell}/\max(V_\ell^{(M_s)},\varepsilon),0,1)$ 与 $S_{p,s}^{\mathrm{norm}} = \exp(-\frac{1}{K}\sum_\ell \tilde{\delta}_{p,\ell}) \in [\exp(-1), 1] \approx [0.3679, 1]$。

    > **[>>> INSERT Fig. 5 (`fig2_principle_subspace.pdf`, `figure*`；备选 `fig3_manifold_geometry.pdf`) HERE <<<]**  
    > - **EN Rationale**: Placed at the end of III-B after normalized residual $1 - R_\ell^2$ is formulated, directly comparing the 3 subspace regimes (`1-to-1 Paired Aligned` $1-R_\ell^2 \ll 1$, `Incompatible Plane` $1-R_\ell^2 \approx 0.96$, and `Scrambled Pairing` ALS shrinkage collapse).  
    > - **ZH 放置理由**：紧接 ALS 对齐与 $1-R_\ell^2$ 归一化残差推导末尾，用三联 2.5D 子空间透视图将数学公式视觉闭环（特别是“打乱配对令 ALS 向中心塌缩”的机制）。

  - **Sec. III-C: Same-Prompt Relative Calibration and Ownership Decision（同 prompt 相对校准与归属判决）**:
    - **P1–P2 + Eq. (10)**: 揭露“不同提示难度导致的 $r=0.9556$ 跨模型协变”混杂现象（固定全局阈值仅得 `AUC = 0.702`）；定义同 prompt 相对差值 $\Delta_{p,s}(\hat{M}; M_s, R_{\mathrm{neg}}) = S_{p,s}(\hat{M}, M_s) - S_{p,s}(R_{\mathrm{neg}}, M_s)$；说明种子 $s_0$ 独立留出负例校准零误报阈值 $\tau_0 = \max_p \Delta_{p,s_0}(M_{\mathrm{hold}})$（以及 `+0.002` 安全带或双种子 `max2` 变体），验证阶段仅在未见种子 $s \neq s_0$ 上盲测判别。

    > **[>>> INSERT Algorithm 1 (`\begin{algorithm}[!t]...\end{algorithm}`) HERE <<<]**  
    > - **EN Rationale**: Summarizes Stages 1 & 2 right after all equations (1)–(10) are defined, immediately preceding Sec. III-D robustness proofs.  
    > - **ZH 放置理由**：在全套算法公式收束后紧接给出伪代码算法 1，汇总双阶段流程与全部默认超参。

  - **Sec. III-D: Robustness Analysis Against Adaptive Adversaries（面向自适应对抗者的鲁棒性解析）**:
    - **4 Bullets**: (1) 置换与复合正交旋转 + RMSNorm $\gamma'$ 补偿（精确落入 $O(d)$ 优化空间内完全吸收）；(2) 各向异性通道缩放（非对称缩放虽不严格与 PCA 交换，但对角因子 $\mathbf{S}_\ell$ 吸收主轴方差主导变化）；(3) 光滑非线性激活扭曲与 RankGauss（一阶雅可比近似等价于对角缩放的切空间线性映射）；(4) 扰动配对打乱测试与实用性权衡（一旦注入足够掩盖 Jacobian 的大隐状态噪声必然损坏生成困惑度与可用性）。

---

### Section IV: Experimental Design and Implementation（实验设计与协议实现）

- **Scope Boundary（起止边界）**：
  - **EN**: Starts from five structured Research Questions (`RQ1–RQ5`) $\rightarrow$ details Threat Model (IV-A), Model Taxonomy (IV-B + **Table I**), Probe Corpus (IV-C), Verification Metrics (IV-D) $\rightarrow$ ends at CPU runtime/protocol Setup (IV-E).
  - **ZH**: 从串联全文实证的五个研究问题（RQ1–RQ5）出发 $\rightarrow$ 经自适应威胁模型与灰盒接口限定（IV-A）、Base-A 17 模型池与 4 基座 36 模型家族及硬负例清单（IV-B + **Table I**）、32 条五域探针集与 REEF 200 条 TruthfulQA 口径对照（IV-C）、离散分类与 20 方向门控指标（IV-D） $\rightarrow$ 收束于统一特征抽取、校准、基线规则与 CPU 测试环境（IV-E）。

- **Subsections & Placement**:
  - **P0**: RQ1（谱系检出与低误报）、RQ2（压缩与自适应白盒规避）、RQ3（机理归因与校准必要性）、RQ4（维数/层数敏感度与效率存储）、RQ5（蒸馏、剪宽与换词表能力边界）。
  - **Sec. IV-A Threat Model**: 商业擅自部署与开源隐匿再分发两类动机；两级攻击者（后训练衍生 vs. 主动白盒重构/混合）；明确 **DiffIP-LLM 仅依赖 `inputs_embeds` + 隐状态前向 hook，不读嫌疑权重参数**。
  - **Sec. IV-B Model Description** + **`[>>> INSERT Table I (tab:models, table) HERE <<<]`**: 完整列出 4 个源基座（Base A `Llama-2-7B`, B `Llama-3-8B`, C `Qwen3-8B`, D `MPT-7B`）、6/7 个独立强负模型（含 `Llama-1-7B`, `OpenLLaMA-7B`, `Qwen2.5-7B`, `Baichuan/Baichuan2-7B` 等）及 Base-A 衍生池明细（含 `LayerDrop-2/4/8/12`、`Sheared-LLaMA-1.3B/2.7B`、9 种非线性变换、Equal-RMS 混合、白盒旋转与缩放）。
  - **Sec. IV-C Dataset Description**: 阐明本方法使用无需微调的固定 **32 条多域探针**（7 EN / 6 ZH / 6 Code / 6 Math / 7 QA），同时严格交代 `REEF` 基线采样自 817 条 `TruthfulQA` 中的 **200 条**Clean 文本。
  - **Sec. IV-D Metrics** + Eqs. (11)–(14): Accuracy, Precision, Recall, F-Measure, FPR, ROC AUC, TPR@5%FPR，以及 **20 方向开集门控规则**（留出未见种子同时满足 $\text{Recall}\ge 0.90$ 且 $\text{FPR}\le 0.10$ 记为通过）。
  - **Sec. IV-E Experiment Setup**: (1) 默认参数 $\sigma=2\times 10^{-3}, N=128, d=8$, `even4`, 种子 `{123,1123,2123}` 与未见检验种子 `{3123,4123,5123}`；(2) 单种子 `s0` 校准设置；(3) 基线对比公平口径（明确 `HuRef`/`AWM`/`REEF` 单标量无 prompt 轴 `n=240` vs. 本方法 `n=11,520`，且白盒规避专设测试中我方依旧只调前向 hook）；(4) CPU 8 线程 `float64` 测试基准。

---

### Section V: Empirical Results（实证结果与深度诊断）

- **Scope Boundary（起止边界）**：
  - **EN**: Starts from Base-A 20-direction & 17-model lineage verification (V-A, answering **RQ1**) $\rightarrow$ scales across 4 foundation families with cross-base variance diagnosis (V-B, **RQ1**) $\rightarrow$ evaluates white-box & nonlinear camouflage resilience (V-C, **RQ2**) $\rightarrow$ dissects causal mechanisms & calibration premise (V-D, **RQ3**) $\rightarrow$ ends at efficiency/ablations/stress & honest boundaries (V-E, **RQ4–RQ5**).
  - **ZH**: 从 Base-A 20 方向配对校准与 17 模型延伸谱分布验证起笔（V-A，回应 RQ1）$\rightarrow$ 推进至 4 基座×4 衍生机制全局审计与方差归一化诊断（V-B）$\rightarrow$ 评测白盒重参数化、9 种非线性变换、RankGauss 与异构权重混合防线（V-C，回应 RQ2）$\rightarrow$ 拆解 2×2 机理、同 prompt 校准因果与未见种子稳健性（V-D，回应 RQ3）$\rightarrow$ 收束于存储耗时效率、$N/d/\text{Layer}$ 消融、12 层删减压力测试与三项真实边界（V-E，回应 RQ4–RQ5）。

- **Subsections & Exact Visual Anchors（子节结构与图表精确挂载）**：
  - **Sec. V-A: Lineage Detection Performance and SOTA Comparison (Base-A)**
    - **V-A1 Matched-Rule 20-Direction Calibration**: 先报告 `DiffIP-LLM` `99.04%` Acc / `99.68%` Prec / `99.24%` Rec / `0.9946` F1 / `0.9998` AUC / `18/20`（`2.58%` FPR；仅 `MPT-7B` 作为测试负例配 `Qwen2.5` 或 `Llama-3` 失败，未见种子中 `+0.002` 安全带提至 `19/20`，`max2` 达 **`20/20`**）。紧接剖析单标量基线为何在同 rule 下触发 `50.00%` FPR（`HuRef` `7/20`、`AWM` `9/20`，虽二者的无阈值 ROC AUC 均为 `1.000`；`REEF` `2/20`、`AUC 0.874`）。
      > **[>>> INSERT Table II (`tab:matched_rule`, `table`) HERE <<<]**  
      > **[>>> INSERT Fig. 6 (`fig3_main_lineage_eval.pdf`, `figure*`) HERE (or right before V-A2) <<<]**
    - **V-A2 Extended 17-Model Pool Effectiveness**: 展开剪枝（`0.528–0.559`）、INT4/8（`0.383/0.366`）、SFT（`0.363/0.324`）、`LayerDrop-2/4/8/12`（`0.3604–0.3425`, `96/96` wins vs. 5 negatives）、领域 CPT（`WizardMath 0.353` ~ `Llemma 0.263`），对照 `REEF even4 neg_max=0.9720 (AUC=0.8704)`、`HuRef/AWM` 在 CPT 上衰减，并指出 `Sheared-LLaMA-1.3B/2.7B` 宽剪枝边界（`0.253`）。
      > **[>>> INSERT Table III (`tab:extended_pool`, `table*`) HERE <<<]**

  - **Sec. V-B: Multi-Base Evaluation and Cross-Architecture Variance Diagnosis (RQ1)**
    - 汇报 36 模型（4 基座 × 4 衍生机制）全局性能：`DiffIP-LLM` 提示级平均 ROC AUC 达 `1.000`（Prune）、`1.000`（Quant）、`1.000`（FT）、`0.976`（Domain CPT），3 种子模型级 16/16 单元格全部 **`1.000` AUC & `1.000` TPR@5%FPR**，在各衍生类全面优于免权重基线 `REEF`（`0.799/0.915/0.982/0.964`），并与读权重的 `HuRef`/`AWM`（`1.000` 未伪装）打平且不读权重、不怕自适应伪装。
    - 深度诊断预归一化失效根因：`Qwen3-8B` 中层 PCA-8 能量 `V_l` 跃升至 `36,639.3 / 36,647.2`（L12/L23 原始残差达 `210 / 189`、原始 `AUC = 0.587 -> 0.999`）；`MPT-7B` 能量压缩至 `0.075–0.149`（`AUC = 0.835 -> 1.000`）。同时验证跨家族 4×4 非对角线统一锁死在 **`0.376–0.379`（$\mathrm{std} \le 0.0005$）** 理论底线。
      > **[>>> INSERT Table IV (`tab:main_comparison`, `table*`) HERE <<<]**  
      > **[>>> INSERT Fig. 7 (`fig_sota_4bases_4types.pdf`, `figure*`, `trim=0pt 24pt 0pt 22pt,clip`) HERE <<<]**  
      > **[>>> INSERT Table V (`tab:cross_base`, `table`) HERE <<<]**  
      > **[>>> INSERT Fig. 8 (`fig7_cross_base_diagnosis.pdf`, `figure*`) HERE <<<]**

  - **Sec. V-C: Robustness Against White-Box Reparameterization and Feature Evasion (RQ2)**
    - 展示 `Llama-2-7b-chat-hf` 白盒抗性：`Perm`（全员不变）$\rightarrow$ `Aniso-Scale`（`HuRef` 崩至 `0.3153`、`AWM` 崩至 `0.2184`、本文保持 `94.9%` norm / `93.9%` raw）$\rightarrow$ `Rot+RMSNorm γ'`（`HuRef 0.5248`、`AWM 0.0362`、`REEF 0.9410 < 0.9701` 负例上限，本文保持 **`97.7%` 归一化 (`0.6201`) / `99.8%` 原始 (`0.3626`)**）。
    - 跟进三组高阶特征空间压测：9 种非线性变换（8 种光滑变换 `0.353–0.373` 全 `32/32` 胜，仅 `pow2` `0.344` `31/32`）、RankGauss（`0.3476±0.008`, `32/32` 胜）、Equal-RMS 权重混合（25%/50%/75% 分别 `0.3373 [32/32]`、`0.3116 [29/32]`、`0.2586 [27/32]`）。
      > **[>>> INSERT Table VI (`tab:camouflage`, `table`) HERE <<<]**  
      > **[>>> INSERT Fig. 9 (`fig4_camouflage_robustness.pdf`, `figure*`) HERE <<<]**

  - **Sec. V-D: Mechanism Dissection and Prompt Calibration Analysis (RQ3)**
    - 解析 `2×2` 因子拆解：揭示信号首先由“配对微扰探测”激活（`TQA+ALS ≈ 1e-87`，而 `Perturbed+CKA` 与 `Perturbed+ALS` 均拉出清晰间隔），同时 ALS 在缩放攻击下不可或缺；验证打乱样本索引 (`Shuffle`) 精准回归负基线（Raw `0.2528` / Norm `0.3772`）。
    - 解析同 prompt 相对校准与未见种子稳健性：消融表明不校准或常量均值相减 `AUC=0.702`、错位提示 `AUC=0.644`、跨参数量级 `0.5B->7B` 仅接受 `15.4%` 正例；而在未见种子 `{3123,4123,5123}` 下，`max1` (`18/20`) $\rightarrow$ `band +0.002` (`19/20`) $\rightarrow$ `max2` (`20/20`, `0.9998` AUC, `0.973` 召回, `0.005` FPR) 稳健收口。
      > **[>>> INSERT Table VII (`tab:mechanism`, `table*`) HERE <<<]**  
      > **[>>> INSERT Fig. 10 (`fig5_mechanism_calibration.pdf`, `figure*`) HERE <<<]**

  - **Sec. V-E: Efficiency, Hyperparameter Ablations, Stress & Scope Boundaries (RQ4 & RQ5)**
    - **V-E1 Computational Efficiency & Storage Footprint**: 对照一次性离线前向预算（我方 `32×128 = 4,096` 次批次前向 vs. `REEF 200` 次，均可归档复用）、在线 CPU 验证时延（`16.42 s` 全评价 / `4.4 s` 单评估 vs. `HuRef 91.73 s` / `AWM 268.71 s`；指出 `REEF 0.277 s` 不含前向传播），以及单探针 `0.03125 MB`（`32 KB` f64 / `16 KB` f32）与全 `32×3` 归档 `3.0 / 1.5 MB`（相对 `REEF 100 MB` 省 `3,200×` 单探针 / `33–67×` 全档案）。
      > **[>>> INSERT Table VIII (`tab:efficiency`, `table`) HERE <<<]**  
      > **[>>> INSERT Fig. 11 (`fig6_efficiency_and_ablations.pdf`, `figure*`) HERE <<<]**
    - **V-E2 Sample Budget ($N$), PCA Dimension ($d$), Layer Policy & Layer-Drop Stress**: 样本预算 $N \in \{8..128\}$ 收敛出 `+0.109` 间隔；PCA 维数 $d \in [8, 40]$（均满足 $d \le KN-1=511$）全数通过且 AUC `0.9997–1.0000`；层选对比解释清楚 `even4` (`0.0919`, `0.987` 均召回) 优胜而 `mid2` 虽在 Exp A seed 1 达 `0.934` 却在 seed 2 跌至 `0.788–0.800`（双种子跨方向均值 `0.864`）并被门控淘汰，`all32` (`0.826`)、`last4` (`0.708`) 亦失败；7B `LayerDrop-12` 维持 `0.342` (`96/96` wins) 而 `0.5B` 小模型在极端删层后出现预期结构退化。
    - **V-E3 Empirical Scope Boundaries (RQ5)**: 客观报告三大真实适用边界：(1) 纯输出黑盒序列蒸馏（独立初始化 `3B -> 1B`：`0.620 vs. 0.623` 对照，$\mathrm{AUC} = 0.493$）；(2) 极端隐藏宽度裁剪（`0.5B` 宽剪 `0.235–0.237`, $\mathrm{AUC}=0.50$；呼应 `Sheared-LLaMA 0.253`）；(3) 词表重组与替换（未重分词提示保 `57/57` 与 `24/24`，分词变化提示降至 `11/39` 与 `11/72`）。

---

### Section VI: Related Work（相关工作）

- **Scope Boundary（起止边界）**：
  - **EN**: Starts from active LLM watermarking (`Uchida`, `Adi`, `IF`, `TRAP`, `MEraser`) $\rightarrow$ reviews 3 branches of passive model fingerprinting $\rightarrow$ ends at 6-dimension qualitative comparison (**Table IX**).
  - **ZH**: 从神经网络早期水印及 LLM 指令/对抗后缀水印与 `MEraser` 擦除风险写起（VI-A）$\rightarrow$ 按权重不变量（`HuRef`, `AWM`）、内部激活表征（`REEF`, `GhostSpec`）与黑盒行为统计（`LLMmap`, `Independence Tests`）及扩散指纹 `DiffIP` 三条主线梳理（VI-B）$\rightarrow$ 以 **Table IX** 横向六维矩阵定位本文独特价值。

> **[>>> INSERT Table IX (`tab:related_cmp`, `table`) HERE <<<]**

---

### Section VII: Conclusion, Limitations & References（结论、局限与参考文献）

- **Scope Boundary（起止边界）**：
  - **EN**: Starts from concise summary of DiffIP-LLM findings $\rightarrow$ states 4 concrete limitations & future directions $\rightarrow$ ends at balanced bibliography (`[1]–[33]`).
  - **ZH**: 总结配对局部嵌入微扰、闭式 ALS、同 prompt 校准与方差归一化 $1-R_\ell^2$ 的核心贡献与指标 $\rightarrow$ 坦诚列出 4 项后续课题：(1) 扩展 17 模型池与 20 方向在归一化评分下的统一重校准及重 CPT 边际增强；(2) 词表无关的跨步/语义等价区段扰动映射；(3) 纯闭源 logits/生成文本黑盒接口代理推广；(4) 与统计独立性检验混合防御无权重继承的纯知识蒸馏 $\rightarrow$ 双栏齐平列出全部 33 条文献。

---

## Part 3：分阶段重写执行计划与核查清单（Rewrite Execution Plan & Audit Checklist）

### 3.1 六步分阶段重写路线（Step-by-Step Execution Schedule）

1. **阶段 1（Intro + Background 定稿与插图同步）**：敲定 Part 0.2 符号规范，重写 Sec. I（对齐 REEF 风格 + 最新干净版 `Fig. 1`）与 Sec. II（替换为 `fig0_conceptual_pipeline.pdf` 作为 `Fig. 2`）。
2. **阶段 2（Methodology 全数学重排）**：按统一符号 ($\mathbf{Q}_\ell, \mathbf{S}_\ell, S_{p,s}, 1-R_\ell^2$) 重写 Sec. III 与 `Alg. 1`，嵌入 `Fig. 3`、`Fig. 4`、`Fig. 5`。
3. **阶段 3（Experimental Design 对齐）**：检查 `Table I` 模型覆盖全集、RQ1–RQ5 映射编号与章节标题严格一致，核实 32 探针 vs. 200 TruthfulQA 描述口径。
4. **阶段 4（Empirical Results V-A / V-B / V-C 重写）**：逐句对照 `matched_rule.json`、`summary_metrics.json`、`cross_base_diagnosis.json`、`camouflage_test.json`，同步更新 `Table II–VI` 与 `Fig. 6–9`。
5. **阶段 5（Empirical Results V-D / V-E + Related Work + Conclusion）**：对齐 `exp_gap_seeds_result.json`、`exp_dim_result.json`、`exp_layers_result.json` 与 `Table VII–IX`、`Fig. 10–11`。
6. **阶段 6（图面风格统一与 `pdflatex` 终审编译）**：对新选 `fig3–fig7` 做可选“去括号/去浮动文本框”精修并同步复制至 `paper_overleaf/figures/` 与 `overleaf_upload/figures/`，编译验证恰好 14 页、0 Error、0 Warning、0 Overfull。

### 3.2 提交前核查清单（Pre-Submission Audit Checklist）

- [ ] **路径核验**：`main.tex` 引用的全部图文件名均真实存在于 `paper_overleaf/figures/` 与 `overleaf_upload/figures/`。
- [ ] **符号一致**：全文与图内统一采用 $(M_s \text{ 或 } V)$ 与 $(\mathbf{Q}_\ell, \mathbf{S}_\ell \text{ 或 } \mathbf{R}, \diag(\boldsymbol{\lambda}))$，无正文中写 $\mathbf{R}$ 图里写 $\mathbf{Q}_\ell$ 的混用。
- [ ] **数字诚实度**：每条统计数字均带样本数/种子数与统计范围（如 `n=240` 单标量 vs `n=11,520`；离线 `4,096` 次前向 vs `REEF 200` 次；`Mid-2` seed-1 `0.934` vs 双种子 `0.864` / seed-2 `0.788–0.800`）。
- [ ] **图面美观度**：全篇组图无重叠文字、无裁剪溢出、图例不带冗长括号。
- [ ] **编译洁净度**：`pdflatex + bibtex + pdflatex × 2` 输出 14 页，0 Error、0 Warning、0 Undefined、0 Overfull。

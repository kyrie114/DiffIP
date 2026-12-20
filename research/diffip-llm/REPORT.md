# DiffIP-LLM 草稿审阅：整理、毛病与改造方案

> Generated 2026-12-20 · depth: standard（4 个并行审查角度，58 条发现）· workspace: `research/diffip-llm/`
> 审查对象：用户贴出的 LaTeX 草稿（已存 `research/diffip-llm/pasted_draft.tex`，509 行）
> 对照基准：`paper_overleaf/main.tex`（现行 **LLMIP** 正式稿）、`docs/PAPER_POSITIONING.md`（定位规范）、`experiments/v5/sota_scores/*.json`（冻结实验数据）

---

## 摘要

这份草稿的**方法内核与主要实验数字是扎实的**：ALS 两条闭式更新公式经解析与数值双重验证正确，99.04% / 0.9998 AUC / 2.58% FPR 等头条数字与冻结产物 `matched_rule.json` 完全对得上。但它目前**不能编译、不能投稿**，而且有三处会直接被审稿人抓住的诚信口径问题。

1. **三个编译级硬伤**：摘要与关键词全空；全文 **0 条 `\cite`**（唯一引用是占位符 `[X]`）；7 张图指向不存在的 `figures/实验图/` 目录 [1][11]。
2. **命名与自家规范冲突**：方法名写成 `DiffIP-LLM`，而 `PAPER_POSITIONING.md` 明文"禁止在正文中保留 `DiffIP-LLM` 命名——统一替换为 **`LLMIP`**"；此外 `EXPERIMENTAL_PROTOCOL.md` 里还叫 **`PertGeo`**。仓库里同时存在三个方法名 [3][7]。
3. **不变性声明缺前提**：正文称旋转伪装被 Procrustes"精确吸收"，却删掉了现行稿的三条前提（尤其"探针必须随旋转同步变换 $(e+\sigma\varepsilon)Q$"）。这是定位规范的红线 5，也是最容易被攻击的一句 [2][3][13]。
4. **FPR 口径未披露分母**：2.58% FPR 的分母其实是"校准负模型 $C$ 在未见种子上的 1,280 次重测"，即**校准器种子漂移率**，而不是对无关模型的误控率；扩展负例池 2.82% 均值背后，最差方向 0.094–0.188（9 个新负例里只有 1 个满足 ≤0.10 门槛）被平均数掩盖了 [5][8][14]。
5. **验证算法有一处真缺口**：判定规则 $\Delta_{x,k}$ 需要 $S_{x,k}(R,M)$，但 Algorithm 第 17 行只对 $\widehat{M}$ 取数，从未在测试种子 $k$ 上探测锚点 $R$ ——按伪代码无法算出判决 [13]。
6. **改造路线建议**：以 `main.tex` 为底座回填本稿的结构优点（四阶段分节），比把本稿补齐到 `main.tex` 水位省力得多。本稿相对 `main.tex` 的实质增量只有"四阶段小节划分"和几处措辞，而缺口（引用、前提、诚实披露、Stage 0 数据、动机图）都是 `main.tex` 已经写好的。

---

## 一、论文整理（这篇稿子在讲什么）

### 1.1 问题与主张

LLM 预训练成本极高（Llama-2 全家 3.31M A100 时、Llama-3-405B $3.8\times10^{25}$ FLOPs），模型成为需要保护的知识产权资产。现有两条指纹路线各有盲区：**权重/谱不变量**（HuRef、AWM、GhostSpec）要读 GB 级权重、且被各向异性缩放与折叠 $\gamma'$ 的正交旋转击穿；**干净激活/行为查询**（REEF、LLMmap）受"Platonic 表示趋同"影响，在无关模型上假阳性拥挤。

草稿的主张：**不去看干净激活的静态几何，而去探测连续词嵌入周围的局部一阶响应（Jacobian 方向）**。衍生模型为了保住语言能力，局部线性映射会被平滑扰动；无关模型的局部切空间则互不兼容。

### 1.2 方法四阶段（也是本稿的小节结构）

| 阶段 | 做什么 | 关键量 |
|---|---|---|
| 1. Perturbation Probing | 对 $E_B(x)$ 加 $\sigma\varepsilon_{k,j}$（$\sigma=2\times10^{-3}$，$N=128$：1 干净 + 127 噪声），`inputs_embeds` 前向，逐 token 均值池化 | $h^{(j)}_{B,\ell}\in\mathbb{R}^m$；一阶近似 $h_j-h_0\approx J\bar\varepsilon_j$ |
| 2. Subspace Acquisition | `even4` 取 $K=4$ 层（32 层取 {0,10,21,31}），$KN=512$ 个池化向量堆叠，独立拟合 top-$d{=}8$ 的 SVD 基并投影，随即丢弃基 | $Z_\ell\in\mathbb{R}^{128\times 8}$；每探针 **32 KB**（f64） |
| 3. Subspace Reversion | 逐层样本中心化后，解 AOPP：$\min\|Q_\ell\mathrm{diag}(s_\ell)X_\ell-Y_\ell\|_F^2$，ALS 两步闭式（Procrustes SVD + 对角缩放） | 残差 $d_\ell$；$S=\exp(-\bar d)$；跨架构用 $1-R_\ell^2$ 归一化 $S^{\mathrm{norm}}$ |
| 4. Copyright Detection | 同 prompt 锚点差分 $\Delta_{x,k}(A;R,M)=S(A,M)-S(R,M)$，阈值 $\tau=\max_x\Delta_{x,k_0}(C;R,M)$ 只用留出负模型 $C$ 校准；未见种子判定 | $\mathrm{Verify}=1[\Delta\ge\tau]$ |

### 1.3 核心数字（与冻结数据一致）

- **20 方向开集（Base A / raw $S$）**：$n=11{,}520$，TP 10,162 / FN 78 / FP 33 / TN 1,247 → 99.04% Acc、99.68% Prec、99.24% Rec、0.9946 F1、2.58% FPR、0.9998 AUC，18/20 方向通过 [1][5]。
- **四基座 × 四衍生（$S^{\mathrm{norm}}$）**：AUC 1.000±0.001 / 1.000 / 1.000 / 0.976±0.024（剪枝/量化/微调/领域 CPT）[1]。
- **白盒伪装**：`Rot+RMSNorm(γ')` 下保留 99.8% raw（0.3626/0.3634）、97.7% norm（0.6201/0.6349）；`Aniso-Scale` 0.3412/0.6025 [1]。
- **效率**：每探针 0.03125 MB，$32\times3$ 全档案 3.0/1.5 MB（f64/f32）；在线 CPU 成对比对 16.42 s（HuRef 91.73 s、AWM 268.71 s）[1]。

### 1.4 与仓库现状的关系（重要）

本稿**不是**仓库现行稿。`paper_overleaf/main.tex` 已是更完整的 **LLMIP** 版本（有摘要、关键词、74 处 `\cite`、三条不变性前提、ALS 触顶披露、Stage 0 消融数据、引言动机图、Roadmap、RQ 框架）。本稿相对它的**增量**只有：把方法拆成四个以阶段命名的小节、引言里的 McKinsey 句、若干措辞；而**缺口**正是 `main.tex` 已经补上的部分 [2][3]。

---

## 二、毛病清单

严重度：**P0** = 不修不能编译/不能投；**P1** = 正确性或诚信口径问题，审稿人必抓；**P2** = 排版与表达。

### 2.1 P0 · 编译与硬伤

| # | 问题 | 位置 | 修法 |
|---|---|---|---|
| P0-1 | `\begin{abstract}` / `\begin{IEEEkeywords}` 全空 | L33–37 | 从 `main.tex` L42/L45–46 回填（见 §3.4 已拟好） |
| P0-2 | **全文 0 条 `\cite`**，`\bibliography{references}` 会生成空参考文献；`references.bib` 已有 34 条所需条目 | 全文 | 按 `main.tex` L51–53/L515 逐处补；`[X]` → `\cite{Huh2024Platonic}`（Huh et al., *Position: The Platonic Representation Hypothesis*, ICML 2024, PMLR 235:20617–20642）|
| P0-3 | 7 张图路径指向 **不存在的** `figures/实验图/` | L81, 156, 336, 372, 404, 417, 448 | 改为裸文件名（`\graphicspath{{figures/}}` 已设），文件在 `paper_overleaf/figures/` 下与基名完全一致 |
| P0-4 | `\author{Shunxin Lu, Anli Yan, **}` 残留 `**`，缺 `\IEEEmembership`/`\thanks` | L26 | 换 `main.tex` L30–34 完整作者块 |
| P0-5 | 8 处未清除的 `{\color{blue}}`/`{\color{red}}` 修订标记会直接印成彩字 | L45/46/49/61，L469/473/496/500 | 去掉颜色开关、保留正文 |

### 2.2 P1 · 定位、叙事与宣称

| # | 问题 | 说明 | 修法 |
|---|---|---|---|
| P1-1 | **方法名冲突**：全文 `DiffIP-LLM` | `PAPER_POSITIONING.md` L78 明文禁止；`EXPERIMENTAL_PROTOCOL.md` 又叫 `PertGeo`；`main.tex` 叫 `LLMIP` | 先统一命名（建议按规范用 **LLMIP**），再全量替换标题/正文/表/图/算法（约 40 处） |
| P1-2 | **不变性声明缺前提** | 说旋转"absorbed exactly"，却删掉现行稿三条前提：①通道置换须同步置换增益；②一般正交旋转须先折叠非均匀 RMSNorm 增益 $\gamma'$；③**探针必须随旋转同步变换 $(e+\sigma\varepsilon)Q$ 而非 $EQ+\sigma\varepsilon$** | 恢复 `main.tex` sec:invariance 三条，并把"精确吸收"改成"在上述前提下吸收" |
| P1-3 | 各向异性缩放宣称过度 | "tracked by eq:diag_scale" 隐含 $GL(d)$ 仿射不变（红线 4 禁止）；且把 `Aniso-Scale` 塞进"output-preserving"句，与自家威胁模型分类（应力变换）矛盾 | 改为"追踪主要逐模态缩放，不宣称一般 $GL(d)$ 仿射不变"；把 Aniso-Scale 移出 output-preserving 从句 |
| P1-4 | 非线性扭曲的稳健性结论缺免责 | 8 种平滑扭曲看似全胜，但 $\sigma=2\times10^{-3}$ 下坐标级 $\tanh$ 近恒等（红线 9） | 补一句"不宣称平滑坐标扭曲能抵御自适应 Jacobian 平滑攻击" |
| P1-5 | "Jacobian 为保语言能力而保持对齐"与自身边界实验矛盾 | 蒸馏保能力却断指纹 | 把前提限定到"平滑的参数级后训练"，明确剔除函数空间重训（蒸馏） |
| P1-6 | 自适应段落把"打乱配对"当成攻击者手段 | 配对由验证者自己的 CRN 保证 | 改成验证者侧机制对照；种子新颖性说法改为"仅阻断逐种子预计算" |
| P1-7 | 引言两分法分类（behavior / parameter）盖不住表征类方法 | REF 无处安放，三段后又冒出未命名的"静态表示相似度"，Related Work 却改成三分法 | 与 Related Work 统一为三分法（权重不变量 / 内部表征 / 行为统计） |
| P1-8 | GhostSpec 被归入"内部表征谱签名" | 规范与 `main.tex` 都把它放在静态权重/谱不变量（查 $W_qW_k^\top$、$W_vW_o^\top$ 的奇异谱） | 移到第 (1) 类并写明其机制 |
| P1-9 | 记号三重漂移 | $M_s/M'$（Background）vs $M/\widehat M$（Methodology）vs 图内 $V$；$V$ 还同时表示 PCA 基 $V^{(B)}$ 与层能量 $V_\ell^{(M)}$；$J$ 同时表示 ALS 目标 $\mathcal J$ 与 Jacobian | 全文统一 $M/\widehat M/R/C$；能量改记 $E_\ell$；复杂度里的迭代数写 $T_{\max}$ |
| P1-10 | 贡献点 3 混口径 | 把 raw-$S$ 的 99.04% 与 $S^{\mathrm{norm}}$ 的 97.7% 保留并列不标尺；还漏了第四条边界（多教师概率融合） | 分别标注 $S$ / $S^{\mathrm{norm}}$，补上 `FuseLLM-7B` 边界 |
| P1-11 | 缺 Stage 0 受控消融亮点 | 规范要求引言写"CKA-std 分离间隔扩大 8.3×（0.0462→0.3831），Llama-1-7B 虚高分 0.9355→0.2487" | 补一句（`main.tex` L42/L61 已有） |
| P1-12 | 四项诚实披露缺失 | ①`svd_solver="auto"` vs `full` 漂移 ≤4.7e-4、0/11520 判决改变；②**1,727/4,992 个 ALS 块触 $T_{\max}=100$ 未达 $10^{-8}$**；③不使用跨层动态规划；④无 split-conformal 有限样本 FPR 保证 | 按 `main.tex` L154/L229/L546 原句回填 |

### 2.3 P1 · 方法学与算法

| # | 问题 | 说明 | 修法 |
|---|---|---|---|
| P1-13 | **验证规则在未见种子上不可计算**（真缺口） | $\Delta_{x,k}(\widehat M;R,M)=S(\widehat M,M)-S(R,M)$ 需要 $S_{x,k}(R,M)$，但 Algorithm 第 17 行只对 $\widehat M$ 取数；$\mathcal K$ 里归档的锚点分数只覆盖 $k_0$ | Algorithm 第 17 行补 `Extract(R,x,k)` + `Score(F_R,F_M)`；并写明 $\mathcal K$ 只存配置与 $\tau$，不含任意种子的锚点分数 |
| P1-14 | **CRN"相同噪声"在自家评测对上不成立** | $\varepsilon\in\mathbb R^{T_x\times m}$ 随模型形状不同（Qwen2.5-7B $m{=}3584$ vs Llama-2 $m{=}4096$），且"在 $B$ 的原生精度下采样"破坏跨 dtype 位一致；实测相对 Llama-2 的分词长度 27–32/32 条提示不一致 | 把配对定义在**样本序号 $j\leftrightarrow j$**上，写明 $(T_x,m,\mathrm{dtype})$ 全同时才是张量级 CRN；跨族只是分布配对，而 `Shuffle` 对照正是以此为前提 |
| P1-15 | $1-R_\ell^2$ 归一化是同样本内拟合 | 每层拟合 36 个自由度（$O(8)$ 28 + 8 个尺度）又在同 $N{=}128$ 上算残差，比值乐观偏置 | 加一句"这是样本内比值"，或报自由度修正版 |
| P1-16 | 停止准则论文与代码不一致 | 论文写绝对判据 $|\Delta\mathcal J|\le10^{-8}$，`reversion.py` 写相对判据 $|\Delta\mathcal J|\le\delta\max(1,|\mathcal J|)$ | 统一其一；"converged residual"改为"终止残差" |
| P1-17 | `eq:diag_scale` 无退化分母保护 | $[X_\ell X_\ell^\top]_{ii}\to0$ 时除零；代码里是 `rcond` 阈值清零 | 公式补 $\varepsilon'$ 保护，与 `reversion.py` 对齐 |
| P1-18 | 叠加 PCA 等变性还需"$K$ 层共享同一个 $Q$" | 逐层不同旋转会破坏 $H^\top H$ 的共轭关系，top-$d$ 子空间不再等变 | 补前提：输出保持的旋转是作用于全部 `even4` 层的**单一** $Q\in O(m)$ |
| P1-19 | AOPP / ALS 零引用 | "Anisotropic Orthogonal Procrustes Problem" 是既有名称（Bennani Dosse & Ten Berge, *J. Classification* 2010），非凸问题 ALS 只保证块驻点 | 补引用 + "单调下降至块驻点，不保证全局最优" |
| P1-20 | 一阶 Taylor 论证里混入 $N$ | "sufficiently small amplitude (default $\sigma=2\times10^{-3}$ with $N=128$)" —— 只有 $\sigma$ 控制展开 | 删掉 $N$；补 bf16 实现校验（`main.tex`：嵌入 RMS $1.69\times10^{-2}$ 下 98.7% 元素有效、实测扰动 RMS $2.004\times10^{-3}$）|

### 2.4 P1 · 实验口径与数字

| # | 问题 | 说明 | 修法 |
|---|---|---|---|
| P1-21 | **2.58% FPR 未披露分母**（最关键） | $n=11{,}520=10{,}240$ 正 $+1{,}280$ 负；负例**只有**每方向的校准器 $C$ 32 提示 × 2 种子 = 64 次，共 $20\times64=1{,}280$。锚点 $R$ 被差分掉，不产生负例。所以 2.58% 是**校准器种子漂移率**，不是对无关模型的误控率 | 正文明确负例总体；把扩展池上对真正无关模型的 FPR 提到同一句 |
| P1-22 | 扩展池 2.82% 均值掩盖最差方向 | 最差方向 0.094–0.188（MPT-7B 留出），9 个新负例里只有 1 个满足 ≤0.10 门槛 | 补"最差方向 FPR 0.094–0.188；1/9 满足门槛" |
| P1-23 | 通过门槛定义与实现不符 | 文中写"Recall ≥ 0.90 且 FPR ≤ 0.10 同时成立"；实现是**逐种子**：3 剪枝组召回 ≥0.90 **且** 5 模型组召回 ≥0.90 **且** FPR ≤0.10，中文 CPT 不进组 | 按实现重述；并注明按文面汇总读法会得 19/20 而非 18/20 |
| P1-24 | "只差 +0.0004/+0.0018"张冠李戴 | 这是 $\tau$ 空间的裕度缺口；真正的门线突破是 seed-2 FPR 0.125（4/32）与 0.188（6/32） | 两者分开写，并印出逐种子 FPR 对 |
| P1-25 | "三个完全未见种子"表述不准 | max2 消耗其中 2 个种子定阈值、只测 1 个（冻结产物里每方向只有一条 held）；`band +0.002` 的 19/20 在产物里 `band_confirmed: false` | 改为"max1（1 校准 + 2 测）18/20；max2（2 校准 + 1 测）20/20；band 变体未确认" |
| P1-26 | 20 方向句子里混入扩展负例 | "8 positives … and the 9 expanded negative families" 与表注 $1{,}280$ 负例自相矛盾 | 删掉扩展负例（它们属于冻结门限扩展池测试） |
| P1-27 | 表 I 加粗"最优"不等价 | 基线是 5 个未名正例 $n{=}240$，本文是 8 正例 $n{=}11{,}520$；50% FPR 是"零裕度锚点相减"规则伪影（HuRef/AWM 的 ROC AUC 仍是 1.000） | 点名 5 个正例；并列各基线自带校准工作点；取消跨集加粗 |
| P1-28 | 存储倍率混单位 | 3,200×/73,728× 是"每探针 ÷ 每模型语料"；同口径应是 33–67×（vs REEF）、768–1,536×（vs AWM）；AWM 的 2,304 MB 是权重读取量不是指纹存档 | 头条改用档案对档案；AWM 那列改标签 |
| P1-29 | 时延叙述回避 REEF | 表里 REEF 0.277 s，比本文 16.42 s 快 59×；且排除项不对称（本文排除 4,096 次前向/种子，REEF 只排除 200） | 逐行定义计时负载；正面写 REEF 数字；说明提取阶段才是主开销 |
| P1-30 | REEF 伪装对照基线口径不一 | 说"跌破自身 0.9701"，但表里 REEF Clean/Perm 本来就是 0.9676，且 0.9701 是 TruthfulQA-Bootstrap 口径 | 同语料重算基线，或改写为"REEF 从未与 Llama-1-7B 分开（0.9676 vs 0.9701）" |
| P1-31 | OpenChat-3.5 / Starling-7B 三位有效数字完全相同 | REEF 0.953086 逐位相同、HuRef 0.2776、AWM 0.0286 —— 疑似别名/重复缓存，却被算作两条独立证据 | 哈希核验两个检查点；若重复则重跑或从统计里剔除一个并声明 |
| P1-32 | Base-C 层配置仓库内自相矛盾 | `EXPERIMENTAL_PROTOCOL.md` 记 32 层/{0,10,21,31}/宽 3584；两份论文稿都写 36 层/{0,12,23,35}，跨基座图标注 L12/L23 也对应 36 层 | 以真实检查点为准改协议（Qwen3-8B 为 36 层） |

### 2.5 P2 · 排版与表达

- **P2-1** 非线性扭曲计数不一致：正文"八种平滑扭曲"，威胁模型/模型表/设置/图注都写"九种"。
- **P2-2** 扩展池计数不一致："17-model pool"、图注"10 derived vs 6 negatives"、正文却列出 15 个衍生；`main.tex` 用 23=1 源 + 16 衍生 + 6 负。
- **P2-3** McKinsey 句无引用且 `$2.6 trillion to $4.4 trillion$` 的 `$` 会打断数学模式；`main.tex` 用已引用的 Llama/Qwen 训练成本替代。
- **P2-4** Algorithm 的 `// Stage N` 注释占用编号行，且缺 $\ell$ 层循环；建议换 `algorithmicx` 的 `\Comment{}`，并把 ALS 包进 `\FOR{$\ell=1$ to $K$}`。
- **P2-5** 二级段落用 `\emph{1) ...}` 而非 `\subsubsection`，不合 IEEE 大纲（`main.tex` 用 `\subsubsection`）。
- **P2-6** 两处图用 `.jpg/.png`，同名 `.pdf` 矢量版已存在（`fig_whitebox_framework`、`fig_manifold_jacobian`）。
- **P2-7** `multirow`/`array` 未使用，`cite` 宏包缺失（补引用前要加，否则引用不会压缩成 `[1]–[5]`）。
- **P2-8** 六张表全用 `\resizebox`，会把字号压到 IEEE 规范以下（`main.tex` 也有此问题，属项目级）。
- **P2-9** 引言"32 KB per prompt"单位不准：32 KB 是**每 prompt–seed 探针**；每 prompt（3 种子）是 96 KB。
- **P2-10** 草稿自身不独立可编译：`\bibliography{references}` 与图路径都假定 `paper_overleaf/` 树。

---

## 三、改造方案

### 3.0 先做一个决定：命名

仓库里同时漂着三个名字。这必须先定，否则后面所有替换都白做。

| 名字 | 出处 | 状态 |
|---|---|---|
| `DiffIP-LLM` | 本草稿、`drafts/main_prev_backup.tex` | **定位规范明令禁止**（会读成"把扩散模型的 DiffIP 迁移到 LLM"） |
| `LLMIP` | `paper_overleaf/main.tex`、`PAPER_POSITIONING.md` | 规范钦定名（*LLM Intellectual Property*） |
| `PertGeo` | `docs/EXPERIMENTAL_PROTOCOL.md` | 实验协议里的旧名，应同步改 |

**建议**：采用 **LLMIP**（规范 + 现行稿一致）。若你有意改回 `DiffIP-LLM`，则需要同步改 `PAPER_POSITIONING.md` 的红线，否则文档自相矛盾。

### 3.1 P0 修复（半小时内可做完）

```latex
% ① 图路径：删掉 实验图/ 前缀（7 处），改用裸文件名以配合 \graphicspath{{figures/}}
\includegraphics[width=0.92\textwidth]{fig1_method_overview.pdf}
% ② 另两处换矢量版
\includegraphics[width=\columnwidth]{fig_whitebox_framework.pdf}
\includegraphics[width=\columnwidth]{fig_manifold_jacobian.pdf}
% ③ 占位引用
Huh et al.~\cite{Huh2024Platonic} proposed the Platonic Representation Hypothesis
% ④ 去掉全部 {\color{blue} ...} / {\color{red} ...} 包裹（保留正文）
% ⑤ 作者块换成 main.tex L30-34 的 \IEEEmembership + \thanks 结构
```

引用回填清单（`references.bib` 已备好，照 `main.tex` 逐处插）：
`Touvron2023Llama2, Dubey2024Llama3, Qwen2024Qwen25, Qwen2025Qwen3, Cao2021IPGuard, Lukas2021Conferrable, Yan2025TIFS, Uchida2017Embedding, Adi2018Turning, Xu2024IF, Gubri2024TRAP, Zhang2025MEraser, Zheng2023Vicuna, Frantar2023SparseGPT, Sun2024Wanda, Das2024GBLM, Zeng2024HuRef, Zeng2026AWM, Wang2026GhostSpec, Pasquini2025LLMmap, Zhu2025Independence, Zhang2025REEF, Huh2024Platonic, Kornblith2019CKA, Zou2023RepE, Li2025DiffIP, Schonemann1966Procrustes, Lin2022TruthfulQA, Xia2024Sheared, Luo2023WizardMath, Azerbayev2024Llemma, Roziere2023CodeLlama, Cui2023ChineseLlama`

### 3.2 P1 修复（必须做，涉及正确性与诚信）

**A. 恢复不变性前提（替换自适应段落的核心句）**

> ~~rotations with folded RMSNorm gains ($\gamma'$) rotate independent PCA subspaces isometrically and are absorbed exactly by the Procrustes step~~
>
> Under three stated premises — (i) channel permutations carry their RMSNorm gains with them; (ii) general orthogonal rotations fold non-constant gains $\gamma'$ into downstream read matrices before applying $WQ$ and $Q^\top W$; (iii) input embeddings and perturbation probes both transform as $(e+\sigma\varepsilon)Q$, i.e.\ the probe is co-rotated rather than the embedding table being rotated alone — every decoder output transforms as $h'=hQ$ over a **single** $Q$ shared by all $K$ probed layers, per-model PCA is equivariant up to $O(d)$, and the Procrustes step absorbs the orthogonal factor. Step 2 additionally tracks dominant per-mode scaling; we do **not** claim general $GL(d)$ affine invariance, nor robustness against adaptive Jacobian-smoothing defenses (coordinate-wise $\tanh$ is nearly identity at $\sigma=2\times10^{-3}$).

**B. 修正验证算法（补锚点探测）**

```latex
\STATE On $k \neq k_0$: run $\mathrm{Extract}(\widehat{M}, x, k)$ \emph{and} $\mathrm{Extract}(R, x, k)$,
\STATE compute $\Delta_{x,k}(\widehat{M}; R, M)$ via~\eqref{eq:rel_margin}, and return $\operatorname{Verify}$ by~\eqref{eq:verify_rule}.
```
并把 $\mathcal K$ 的定义改为"归档探测配置与 $\tau$；锚点分数仅在探测时刻现算，不预存任意种子"。

**C. 修正 FPR 口径（替换 20 方向结果段的关键句）**

> The negative population of every FPR below is the held-out calibrator $C$ alone: per direction, $32$ prompts $\times\,2$ unseen seeds $=64$ trials ($20\times64=1{,}280$ negative decisions in total), because the anchor $R$ is subtracted inside $\Delta$ and yields trivial zero margins. The headline $2.58\%$ FPR is therefore a **calibrator seed-drift rate**, not a false-accusation rate over unrelated models; the latter is measured by the frozen-gate expanded pool, where the mean FPR is $2.82\%$ but the worst direction reaches $0.094$–$0.188$ on \texttt{MPT-7B} holdouts (only $1$ of $9$ new negatives stays $\le 0.10$).

并把"miss the gate by $+0.0004$/$+0.0018$"改为：

> The two failing directions breach the gate on seed 2 with FPR $0.125$ ($4/32$) and $0.188$ ($6/32$); the $+0.0004$/$+0.0018$ figures are $\tau$-space margin deficits from single-seed extreme-value variance, not the gate-miss magnitudes.

**D. CRN 前提改写**

> Noise draws are paired by sample index $j\leftrightarrow j$ under seed $k$. Bit-identical tensors — true common random numbers — hold only when $(T_x, m, \mathrm{dtype})$ all match. Across our cross-family negatives the token length differs on $27$–$32$ of $32$ prompts and widths differ ($3584$ vs $4096$), so those pairs are distribution-paired only; the \texttt{Shuffle} control collapses cross-covariance under exactly this pairing convention.

**E. 诚实披露回填**（照 `main.tex` 原句）：ALS 触顶率 1,727/4,992；`svd_solver` 漂移 ≤4.7e-4 且 0/11520 判决改变；不使用跨层 DP；无 split-conformal 保证。

**F. 分类与记号**：三分法统一；GhostSpec 归入权重/谱不变量；$M/\widehat M/R/C$ 全文统一；能量改记 $E_\ell$；复杂度写 $O(T_{\max}Kd^2N)$。

### 3.3 P2 修复

统一扭曲计数（8 平滑 + 1 平方 + RankGauss）、统一扩展池计数、删或引 McKinsey 句、Algorithm 改 `algorithmicx` 并加 $\ell$ 循环、`\emph{N)}` 换 `\subsubsection`、换矢量图、加 `\usepackage{cite}`、（可选）去掉 `\resizebox`。

### 3.4 已拟好的摘要与关键词（填 P0-1）

```latex
\begin{abstract}
Training foundation large language models demands prohibitive compute and data, so
unauthorized redistribution and illicit fine-tuning are pressing intellectual-property
threats. Post-hoc fingerprinting defenses have complementary blind spots: static
weight and spectral invariants require parsing GB-scale parameter tensors and collapse
under functionality-preserving anisotropic channel scaling or RMSNorm-compensated
orthogonal rotations, whereas clean-text representation similarities suffer from
semantic convergence across independently pre-trained families. We present
\textbf{LLMIP}, a training-free fingerprinting framework grounded in \emph{paired
local perturbation geometry}. Without reading suspect weight tensors or modifying
training, LLMIP injects matched continuous micro-perturbations ($\sigma=2\times
10^{-3}$) into prompt embeddings, pools hidden trajectories over four evenly spaced
decoder layers into an $8$-dimensional subspace ($32$~KB per probe), resolves aligned
rotation and channel-scale symmetries through closed-form Alternating Least Squares
Procrustes reversion, and cancels prompt-difficulty covariance and five-order
cross-architecture variance gaps via same-prompt anchor margins and bounded $1-R_\ell^2$
normalization. Under $20$-direction open-set calibration on \texttt{Llama-2-7B} we
reach $99.04\%$ accuracy ($0.9998$ AUC) with $2.58\%$ calibrator seed-drift rate, and
across four foundation bases we obtain normalized prompt-level AUCs of
$1.000/1.000/1.000/0.976$ for pruning, quantization, fine-tuning and domain CPT.
Under composite rotation evasion LLMIP retains $97.7\%$ normalized similarity where
weight fingerprints collapse. We characterize boundaries under scratch distillation,
width truncation, tokenizer substitution and multi-teacher fusion.
\end{abstract}

\begin{IEEEkeywords}
Large language models, intellectual property protection, model fingerprinting,
representation geometry, Procrustes reversion, robustness.
\end{IEEEkeywords}
```

（注意：这段已按 P1-21 把 FPR 改称 *calibrator seed-drift rate*，并补上 P1-10 缺的第四条边界。）

### 3.5 路线选择

| 路线 | 做法 | 工作量 | 适用 |
|---|---|---|---|
| **A（推荐）** | 以 `main.tex` 为底座，回填本稿的四阶段小节划分与个别措辞 | 小（改结构 + 重命名小节） | 想尽快投出 |
| **B** | 以本稿为底座，按 §3.1–3.4 补齐 | 大（引用、前提、披露、Stage 0、动机图、Roadmap 全要补） | 坚持四阶段小节结构且不想要 `main.tex` 的其他内容 |

无论哪条，§3.0 的命名决定都是前置条件。

---

## 开放问题

1. **命名最终取哪个**（LLMIP / DiffIP-LLM / PertGeo）？这决定 §3.1 的替换方向，也决定 `PAPER_POSITIONING.md` 是否要改。
2. **OpenChat-3.5 与 Starling-7B 是否同一检查点**？三位有效数字全部相同需要哈希核验；若是别名，扩展池统计要重算（P1-31）。
3. **`Rot+γ'` 的实现到底旋不旋嵌入表**？这决定"97.7% 保留"是否满足前提 ③，还是只是表示空间内的旋转（F3 遗留问题）。
4. **`EXPERIMENTAL_PROTOCOL.md` 的 Base-C 32 层记录**是笔误还是当时真实配置？需与运行日志对齐后改文档（P1-32）。
5. **REEF 复现是否在其论文工作区间内**？`判断策略_同源与无关模型.md` 记录 REEF 论文报的是衍生均值 0.9585 / 无关均值 0.2361，而本复现无关模型在 0.565–0.972；若属实，"Platonic 拥挤"结论需要重新锚定。
6. **20 个 (R,C) 方向具体是哪 5 个模型**？6 个核心负例里有一个（疑似 OpenLLaMA-7B）不进方向池，正文应点名（F4 遗留）。
7. 投稿目标是否要求 `\usepackage[review]{changes}` 做修订痕迹？这决定蓝/红块是删除还是转 tracked changes（P0-5 的另一种处理）。

---

## 来源

[1] 草稿全文 — `local file: research/diffip-llm/pasted_draft.tex`（accessed 2026-12-20）
[2] 现行 LLMIP 稿 — `local file: paper_overleaf/main.tex`（accessed 2026-12-20）
[3] 定位规范（含红线 1–10） — `local file: docs/PAPER_POSITIONING.md`（accessed 2026-12-20）
[4] 参考文献库（34 条） — `local file: paper_overleaf/references.bib`（accessed 2026-12-20）
[5] 冻结 20 方向结果 — `local file: experiments/v5/sota_scores/matched_rule.json`（accessed 2026-12-20）
[6] 冻结未见种子结果 — `local file: experiments/v5/sota_scores/exp_gap_seeds_result.json`（accessed 2026-12-20）
[7] 实验协议（含 Base-C 冲突记录） — `local file: docs/EXPERIMENTAL_PROTOCOL.md`（accessed 2026-12-20）
[8] 实验章节备注 — `local file: experiments/v5/docs/实验章节.md`（accessed 2026-12-20）
[9] 诚实版备注（逐种子门槛定义） — `local file: experiments/v5/docs/SectionIII_诚实版备注_20261130.md`（published 2026-11-30, accessed 2026-12-20）
[10] ALS 实现 — `local file: src/llmip/core/reversion.py`（accessed 2026-12-20）
[11] F1 机械审查（14 条） — `local file: research/diffip-llm/findings/F1.md`
[12] F2 写作与定位审查（15 条） — `local file: research/diffip-llm/findings/F2.md`
[13] F3 方法与数学审查（14 条） — `local file: research/diffip-llm/findings/F3.md`
[14] F4 实验与数字审查（15 条） — `local file: research/diffip-llm/findings/F4.md`
[15] Bennani Dosse & Ten Berge, *Anisotropic orthogonal Procrustes analysis*, J. Classification 2010 — `https://scholar.archive.org/search?q=%22anisotropic+orthogonal+Procrustes%22`（published 2010, accessed 2026-12-20）
[16] Huh, Cheung, Wang, Isola, *Position: The Platonic Representation Hypothesis*, ICML 2024, PMLR 235:20617–20642 — 条目见 [4] `Huh2024Platonic`（即草稿中的 `[X]`）

> 说明：本次四个审查角度均以仓库内证据为主。`mimo_search` 本会话返回 403 配额错误，故未做基线论文的外部核验；凡涉及外部事实（McKinsey 报告、AOPP 文献）仅标注到可核实的条目，不臆造 URL。

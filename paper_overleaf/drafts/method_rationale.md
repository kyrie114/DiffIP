# Rationale — LLMIP Method 章节 + 流程图结构决策

> Deliverables: `method.tex`（Method 章节）、`flow_diagram.tex`（TikZ 六步彩色分区流程图，已编译出 `flow_diagram.pdf` 并目检通过）。
> 约束来源：导师论文方法节骨架（Overview → A.组件1 → B.组件2 → C.组件3 → D.验证 → 鲁棒性）、AttnDiff 流程图风格（NeurIPS 2026，彩色分区 + 步骤编号 + 名称 + 箭头）、以及任务的五条硬性要求。

---

## 1. 最终结构

```
\section{Method}
├─ \subsection{Overview}                      ← 立论 + 记号 + 流程图指路 + 分节地图
├─ \subsection{Paired Perturbation Probing}   ← Step 1
├─ \subsection{Residual Extraction}           ← Step 2
├─ \subsection{PCA Projection}                ← Step 3
├─ \subsection{ALS Procrustes Alignment}      ← Step 4
├─ \subsection{Similarity Scoring}            ← Step 5
└─ \subsection{Open-Set Calibration}          ← Step 6
```

每个子节内部统一走 **Motivation → Design → Advantages** 三段式（`\paragraph` 分段），
与写作规范里 "module triad" 一致：先讲为什么需要这一步，再给公式与前向流程，最后给相对替代方案的技术优势。

流程图 `flow_diagram.tex` 为 6 个彩色分区面板的单排横向条带：
每面板 = 彩色圆角框 + 左上角实心数字徽章 + **与子节标题逐字一致的步骤名** + 一行关键公式；
面板之间用粗箭头串联；条带下方加一条 data ribbon 标注每步产出。

---

## 2. 结构上考虑过的替代方案

### 2.1 是否严格按导师骨架压成 4 块（组件1 / 组件2 / 组件3 / 验证）？

**考虑过，放弃。**

导师骨架是 Overview → 3 个组件 → 验证 → 鲁棒性，共 4 个正文块。
若照搬，需要把 6 个 step 塞进 3 个组件里（例如 1+2 = 组件1，3+4 = 组件2，5 = 组件3，6 = 验证），
但这与硬性要求「章节标题必须与流程图步骤名称完全一致（不自创名字）」冲突——
一旦合并，`Residual Extraction`、`PCA Projection` 等步骤名就无法成为章节标题，
只能自造 "Subspace Acquisition" 之类的名字（现有 `main.tex` 正是这么干的，正是本次要修正的对象）。

**取舍**：硬性要求优先于骨架的字母编号形式。保留骨架的**修辞弧线**（先立论与洞察 → 再按执行顺序拆组件 → 最后验证），
但把"组件"粒度定为 step 粒度，于是自然得到 6 个子节。导师骨架里的 **鲁棒性** 一节按要求整节删除（见 §4）。

### 2.2 是否给子节加 A./B./C. 字母前缀？

**考虑过，放弃。**

加 `\subsection{A. Paired Perturbation Probing}` 能保留导师的字母版式，
但会让章节标题文本与流程图面板文本不再"完全一致"（多了 `A. ` 前缀）。
选择**纯步骤名**作为标题，字母版式的损失由 `\paragraph` 三段式与统一的 Motivation 开头补回可读性。
流程图中步骤编号由徽章 1–6 承担，正文不必重复编号。

### 2.3 是否合并 Step 1+2（probing 与 residual 都属于"取响应"）？

**考虑过，放弃。**

任务把它们列为两个独立 step，且科学上有明确分界：
Step 1 是**施加激励并采集 h**（协议问题：扰在哪、多大、怎么配对、采哪些层），
Step 2 是**减掉干净样本得到 Δh**（科学主张问题：去掉零阶 Platonic 分量，8.3× 分离间隔来自这一步的消融）。
合并会让"去掉干净样本"这一关键操作被埋进采集小节，削弱 Stage-0 消融的叙事位置。
分开写也让流程图第 2 格能独立承载 "drop clean sample, N−1 = 127" 这个卖点。

### 2.4 是否把 Step 3+4 合并成 "Subspace Alignment"？

**考虑过，放弃。**

PCA 是**逐模型独立降维**（各有各的基），ALS 是**跨模型吸收基不匹配与重参数化对称性**，
两步的假设不同（前者不需要模型间一致，后者专门处理模型间不一致），合并会混淆动机。
另外 `main.tex` 现有的 "Compact PCA Projection, Closed-Form ALS Reversion, and Dual-Scale Normalization"
三合一子节过长且把归一化塞进对齐节，正是本次要拆开的对象。

### 2.5 是否保留 "Complexity and Storage" / "Robustness" 独立小节？

**都不保留。**

- `Complexity and Storage`：属于自创标题，会破坏"标题 = 步骤名"的硬约束。
  存储数字（32 KB/probe）折进 **PCA Projection** 的 Advantages，在线复杂度 $O(TKd^2N)$ 折进 **ALS Procrustes Alignment** 的 Advantages。
- `Robustness Against Adaptive Adversaries` / camouflage 章节：任务明令删除，整节不写。
  与之相关的"ALS 吸收正交 + 对角对称性"的**机制解释**保留在 Step 4 的 Advantages 内（这是方法为何成立的一部分），
  但**不再有针对伪装攻击的评测承诺或 >94% 保留率之类的实验宣称**——那些属于 Experiments 章节，且伪装评测口径本身被禁。

### 2.6 是否在 Method 里放 Algorithm 伪代码？

**考虑过，暂不放。**

现有 `main.tex` 与 `method_llmip.tex` 各有一个 algorithm 环境。本次任务只要求 Method 章节 + 流程图，
且伪代码会引入 "Verification Algorithm" 之类的额外标题或浮动体，与六步骨架竞争注意力。
六步各自的 Design 段已经给出完整的 input → steps → output 前向流程；
若后续需要，可在 `Open-Set Calibration` 子节末尾追加一个不带独立小节标题的算法浮动体。

---

## 3. 写作内容上的关键决策

### 3.1 记号：$R$ / $S$ 冲突的处理

任务括号里写"拟合正交旋转 R + 对角缩放 S"，"S 和 S^norm 两个估计量"。
若照字面，$R$ 同时表示旋转矩阵和参考锚点模型，$S$ 同时表示缩放矩阵和相似度——在一页公式里必然撞车。

**决定**：沿用 `main.tex` 的无冲突记号并在 Overview 末段显式声明：

| 概念 | 记号 | 备注 |
|---|---|---|
| 参考锚点模型 | $R$ | 任务与项目文档一致 |
| 校准模型 | $C$ | |
| 正交旋转 | $Q_\ell \in O(d)$ | 即任务所说的"正交旋转 R" |
| 对角缩放 | $S_\ell = \operatorname{diag}(s_\ell)$ | 即任务所说的"对角缩放 S" |
| 相似度 | $S$ / $S^{\mathrm{norm}}$ | 与任务一致 |
| 锚点间隔 | $\Delta_p$ | 用任务写法；等价于全下标 $\Delta_{x,k}$ |

流程图第 4 格写 "orthogonal $Q$ + diagonal $S$"，与正文一致。

### 3.2 Step 2 "去掉干净样本" 的落实

任务明确要求 residual 阶段**去掉干净样本**。因此全文统一用 $N-1 = 127$ 作为残差云规模：
Step 2 显式写 $j = 1,\dots,N-1$ 且声明 clean sample $j=0$ 被剔除；
Step 3 的 PCA 矩阵维度、Step 4 的 $X_\ell, Y_\ell$ 列数、Step 5 的 $V_\ell^{(M)}$ 归一化分母，全部按 $N-1$ 计。
这与 Stage-0 消融（去掉第 0 个干净样本后分离间隔扩大 8.3×）的叙事严格对齐。

### 3.3 数字的取舍

Method 里只保留**设计超参数**（$\sigma = 2\times10^{-3}$、$N = 128$、$P = 32$、$K = 4$、$d = 8$、$T_{\max}=100$、$\varepsilon=10^{-12}$）
和**机制性证据点**（8.3×、0.9355→0.2487、$r = 0.9556$、五数量级方差差、18/20 vs 7–9/20），
不搬运主表、AUC、效率表等属于 Experiments 的结果，避免 Method 变成 results 的复读。
所有数字均来自仓库既有文档（`paper_overleaf/main.tex`、`docs/PAPER_POSITIONING.md`、`docs/EXPERIMENTAL_PROTOCOL.md`），无一杜撰。

### 3.4 引用

按要求**全篇零 `\cite`**。正文里凡需引用支撑的位置（Platonic Representation、orthogonal Procrustes、CKA 基线等）
只做概念陈述，不加占位符，方便后续统一插入 `references.bib` 条目而不必清理残留标记。
内部 `\label` / `\ref` 已就位（`fig:pipeline` 指向流程图）。

---

## 4. 流程图设计决策

### 4.1 风格：AttnDiff 彩色分区条带

参考规格是"5 步彩色分区流程图，步骤编号 + 名称 + 箭头"。LLMIP 是 6 步，因此做 **6 格**同风格条带：
每格 = 浅色填充 + 同色系描边的圆角矩形（彩色分区），左上角实心数字徽章（步骤编号），
中间粗体步骤名（与 Method 子节标题逐字相同），下方一行脚本体关键式。
格间为粗箭头（`Stealth` 箭头 + 1.15pt 墨色）。底部一条细线 data ribbon 标注每步产出物，帮助读者在不读正文时也能看懂数据流。

### 4.2 布局：单排 6 格 vs 2×3 蛇形

**选择单排横向。**
理由：(i) 6 步是严格串行管线，单排箭头最直白地表达"步骤 1→6"的顺序；
(ii) 2×3 蛇形需要折返箭头，视觉上会暗示并行或分组，与"六步顺序执行"的语义不符；
(iii) 项目已有 `fig1_method_overview.tex` 是 24 cm 宽的单排 8 图标条带，单排 6 格（约 23 cm）与之同族，排版可控。
每格文本压缩到"标题 + 一行公式"，保证 3.35 cm 格宽内不挤。

### 4.3 配色

沿用项目/导师图既有的克制学术色板（与 `fig1_method_overview.tex` 同源的 Navy/Teal/Amber/Crimson），
为第 4、6 步补 Violet 与 Green，凑成 6 色递进：

| Step | 色 | Hex stroke / tint |
|---|---|---|
| 1 Paired Perturbation Probing | Navy | `1F4E79` / `DCE8F5` |
| 2 Residual Extraction | Teal | `0E7C61` / `D8F3EB` |
| 3 PCA Projection | Amber | `B4690E` / `FCE9C5` |
| 4 ALS Procrustes Alignment | Violet | `6D28D9` / `EDE9FE` |
| 5 Similarity Scoring | Crimson | `B83A3A` / `F7D4D4` |
| 6 Open-Set Calibration | Green | `166534` / `DCFCE7` |

浅底深描边，保证黑白打印与投影可读；正文墨色统一 `InkDark`。

### 4.4 交付形态

`flow_diagram.tex` 是**可独立编译的 standalone 文档**（`pdflatex flow_diagram.tex` 已验证通过，输出 1 页 PDF），
同时其 `tikzpicture` 可整段拷入主文 `figure*` 环境。未写"详细文字描述"备份，因为 TikZ 已落地且编译验证过；
若排版同学需要纯文字规格：6 个圆角矩形自左向右中心位于 $x = 0, 4.3, 8.6, 12.9, 17.2, 21.5$（$y = 0$），
每框 $3.35 \times 2.55$ cm，框间中线粗箭头，数字徽章在每框左上 $(-1.42, +1.00)$ 相对位置。

---

## 5. 相对现有草稿的改动清单（供对照）

| 现有 `method_llmip.tex` / `main.tex` | 本次 `method.tex` |
|---|---|
| 子节名 "Paired Perturbation Probing" / "Representation Alignment via ALS Procrustes" / "Similarity Scoring" / "Open-Set Calibration and Verification" / "Robustness Against Adaptive Adversaries" | 全部替换为 6 个 step 原名，标题逐字对齐流程图 |
| 含 `\cite{...}` | 零引用 |
| 含 camouflage / 伪装攻击鲁棒性小节 | 整节删除 |
| 含 Complexity/Storage 独立小节 | 折进 PCA 与 ALS 的 Advantages |
| 独立 PCA 与 ALS 合并在一个子节 | 拆为 Step 3 与 Step 4 两个子节 |
| Residual 与 probing 混写 | Step 1（采集 h）/ Step 2（得 Δh 并剔除干净样本）分立 |
| 记号 $R$ 既作旋转又作参考（`method_llmip.tex`） | $Q_\ell$ 旋转 / $R$ 锚点，Overview 声明 |
| Overview 提到 "four-stage" | 统一为 six-step，与流程图一致 |

---

## 6. 遗留事项

1. **引用**：待补。Platonic Representation、Schönemann Procrustes、REEF/HuRef/AWM 基线、TruthfulQA 等处需插入 `\cite`。
2. **图号/图环境**：`method.tex` 用 `Figure~\ref{fig:pipeline}`；并入主文时把 `flow_diagram.tex` 的 tikzpicture 放进 `figure*` 并打 `\label{fig:pipeline}`。
3. **Algorithm 环节**：若导师要求伪代码，加在 `Open-Set Calibration` 末尾（不新开子节）。
4. **Experiments 章节**：被删的 camouflage/伪装评测不再回填 Method；如需讨论，按定位文档的"诚实边界"口径放在 Experiments 或 Limitations。

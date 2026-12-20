---
feature: paper-narrative
status: delivered
updated: 2026-12-20
source: main
---

# 论文行文思路编排（LLMIP）

## Report

**What was built** — `paper_overleaf/llmip_draft.tex` 的全文行文重排。论证主弧按 S2.1 的 16 个节点落地为「互补盲区 → 局部一阶几何洞察 → 两大校准突破 → 证据链 → 边界」：引言补齐 P3 实证反差段与 Fig.1（`fig1_intro_motivation`）、Roadmap 与贡献点兑现节标注；§2 由 Background 改造为 Problem Formulation（Generate/Verify 契约、访问模型、结构假设），与 §3 的几何直觉复述彻底分离；§3 开头改为「契约发问 + 四步设计逻辑」，3.1–3.4 各加「产出 X / 留下 Y 给下一步」角色首句；实验按 V-A..V-E 重切（拆出 `sec:multibase`），每个 subsection 首句改为可证伪论点；Related Work 改为回收式（回指 §1 三路线、各小节末回收盲区、末段落回对比表）；Conclusion 与 Limitations and Future Work 拆为两个独立块。另修复审阅发现的 4 条 critical：贡献点 1 的 Stage 0 数字（8.3× / 0.3831 / 0.2487）补齐为 §5.4 的 Clean-vs-Residual 消融证据段；拆分后遗留的 §4 目标清单与 §5 导语回指；三处错引（`sec:background`→`sec:intro`、`sec:subspace_als`→新增的 `sec:subspace_reversion`/`sec:copyright`、`sec:conclusion`→`sec:boundaries`）；§5.4.1 的 2×2 因子过度宣称改为「探测生成信号 / ALS 使云可比」并把不变性证据指回 §5.3。同时按 PAPER_POSITIONING 红线 1/2 移除对比表中的 `DiffIP` 能力行、换入 `GhostSpec`，并补 Rot+Scale 的对齐前提脚注。

**Verification** — `pdflatex`×3 + `bibtex` 干净通过（`research/diffip-llm/build/llmip_draft.pdf`，16 页）：0 LaTeX error、0 undefined reference、0 undefined citation、0 overfull hbox。一致性脚本：花括号 1530/1530、全部 `\ref` 有对应 `\label`、53 处 `\cite` 键全部存在于 `references.bib`、`DiffIP-LLM`/`CONTINUE`/`\color` 残留 0、`sec:subspace_als` 陈旧消费者 0。独立审阅两轮：首轮 REQUEST-CHANGES（4 critical），修复后复审 **APPROVE-WITH-NITS**（critical 全清，余两处措辞判断题：`DiffIP` 在 §6 出现两次而非字面「一句」，两次均为客观引用且第二次用于声明非迁移，故保留）。

## [S1] Problem

`paper_overleaf/llmip_draft.tex` 的方法内核与实验数字已经核实无误（ALS 闭式解、99.04%/0.9998 AUC 等均与冻结产物对齐），但**行文是材料堆叠而非论证推进**：审稿人能读到结论，读不到"为什么必然如此"。具体断点：

1. **引言缺实证反差**。定位规范 P3 要求用反常现象切入（`REEF` 把无关 `Llama-1-7B` 排在衍生 chat 之上；权重指纹被旋转击穿），但现稿从"三类各有盲区"的断言直接跳到"我们提出 LLMIP"。仓库里 `figures/fig1_intro_motivation.pdf` 已存在却未被引用。
2. **引言无 Roadmap**，贡献点也未标注在哪一节兑现。
3. **Background 与 Methodology 开头互相重复**。§2 与 §3 首段都在讲"干净流形收敛、局部 Jacobian 才是谱系信号"；§2 剩下的内容（访问模型、"weight-free"含义）没有自己的职能，沦为过渡段。
4. **§3 四阶段小节之间无承接**。读者拿到四个盒子，不知道为何分解成这四步、每步解决前一步留下的什么问题。
5. **实验五节缺"本节证明什么"的落点句**，直接进数字；§5.1 把 V-A（单基座开集）与 V-B（跨架构）压在一节里，与定位规范的 V-A..V-E 划分不齐。
6. **Related Work 只做分类不回收**。引言立下的"三条路线各有盲区"没有在 §6 得到收口，对比表 `tab:related_cmp` 悬空。
7. **Conclusion 与 Limitations 混在一段**，边界条目读起来像事后补丁。

## [S2] Design

主弧已定（用户裁决）：**互补盲区 → 局部一阶几何洞察 → 两大校准突破 → 证据链 → 边界**，落地 `PAPER_POSITIONING.md` 的引言 P1–P5 与实验 V-A..V-E 骨架；方法保留四阶段小节结构。本蓝图只做段落级落地与缺口修补，不重设骨架、不重跑实验、不改任何数字。

### S2.1 全文论证主弧（节点—兑现—承接）

| # | 论证节点 | 兑现位置 | 承接关系 |
|---|---|---|---|
| N1 | LLM 是高投入、高价值的 IP 资产 | §1 P1 | —（起点） |
| N2 | 现有三类防护各有结构性盲区 | §1 P2 | 承 N1：所以要防护，但现成手段不够 |
| N3 | 盲区不是抽象的：干净表征倒挂 + 权重指纹被旋转击穿 | §1 P3 + **Fig.1** | 承 N2：把断言换成现象 |
| N4 | 洞察：谱系信号在局部一阶几何，不在干净激活 | §1 P4 | 承 N3：解释现象的机制 |
| N5 | 方法：四阶段把洞察变成可审计判决 | §1 P5 | 承 N4 |
| N6 | 形式化：Generate/Verify 契约 + 访问模型 + 结构假设 | **§2 Problem Formulation** | 承 N5：先把"要解的问题"钉死 |
| N7 | 机制：探测 → 压缩 → 对齐 → 校准 | §3.1–3.4 | 承 N6：逐条兑现契约 |
| N8 | 不变性前提 + 自适应边界 | §3.5 | 承 §3.3 的对齐声称：限定它成立的条件 |
| N9 | 评测设计：威胁模型/模型池/数据/双标尺/协议 | §4 | 承 N8：在什么条件下测 |
| N10 | V-A 单基座开集校准可靠性 | §5.1 | 承 N9 的协议 |
| N11 | V-B 跨架构泛化 + 方差归一化必要性 | §5.2 | 承 N10：单基座结论不够 |
| N12 | V-C 伪装鲁棒（兑现 N8 的不变性声称） | §5.3 | 承 N8 |
| N13 | V-D 机制因果 + 校准稳定性 | §5.4 | 承 N7：拆开验证每个部件 |
| N14 | V-E 效率可部署 + 诚实边界 | §5.5（效率）+ §5.6（边界） | 承 N5 的"可部署"与全文的诚信口径 |
| N15 | 三路线回收 + 定位 | §6 | 承 N2：收口 |
| N16 | 结论 + 边界 | §7 | 收束 |

写作纪律：**每个节点只在一处兑现**；他处最多一句话回指。凡在 §1 断言的，必须在 §5 有对应证据行；凡在 §5 出现的数字，必须先在 §4 定义口径。

### S2.2 引言段落级地图（P1–P5）

- **P1**（现状 ¶1，微调）：保留训练成本与 IP 价值；`McKinsey` 引用留待核实。落点句改为"因此需要**事后**可验证的所有权证据"——为 P2 的"事后"这一关键词预埋。
- **P2**（现状 ¶2，拆两段）：先讲 watermarking 的侵入性，再讲 fingerprinting 三家族。三家族各一句"能力 + 盲区"，止于"三条路线的盲区是**互补**的"。此段不再展开 Platonic 细节（留给 P3/P4）。
- **P3**（**新增**）：实证反差段。两句话现象 + 两个数字：`REEF` 下无关 `Llama-1-7B` 0.9701 **高于**衍生 `Llama-2-7b-chat` 0.9676；`HuRef`/`AWM` 在 `Rot+RMSNorm(γ')` 下跌至 0.5248/0.0362。**接入 Fig.1（`fig1_intro_motivation.pdf`）**。落点句："这两处失效指向同一个根因。"
- **P4**（现状 ¶2 尾部的 Platonic + ¶3 的机制句，重组）：一句话给 Platonic 解释（`Huh2024Platonic`），一句话给反面机制——局部一阶位移追踪的是参数继承的 Jacobian。落点句引出方法。
- **P5**（现状 ¶3，压缩）：四阶段一句话 + 两大校准突破一句话（同 prompt 锚点差分 $\Delta_{x,k}$、$1-R_\ell^2$ 归一化）。**新增 Roadmap 段**：一句话指向 §2 契约、§3 机制、§4 设计、§5 证据、§6 定位、§7 边界。
- **贡献点**（3 条，各加兑现节标注）：贡献 1 ↔ §3 + §5.4（Stage 0 的 8.3×）；贡献 2 ↔ §3.3–3.4 + §5.1/§5.2；贡献 3 ↔ §5 全部 + §5.5 边界。

### S2.3 Background → Problem Formulation

把 §2 从"背景介绍"改造成**问题形式化**，职能单一化：定义要解的问题，不解释机制（机制归 §3）。

- 标题改为 `Problem Formulation`。
- 内容四块：① 记号与对象（$M,\widehat M,R,C,D,k$）；② **Generate/Verify 两相契约**（借用 `main.tex` 的条目式写法：`Generate(M,D;Ω,R,C)→(F_M,𝒦)` 与 `Verify(…)→{0,1}`），Fig.2 保留；③ 访问模型（`inputs_embeds` + 残差 hook，不读权重张量、不算梯度；明确"weight-free"的精确含义）；④ 结构假设（tokenization/宽度兼容性、CRN 配对在 $(T_x,m,\mathrm{dtype})$ 全同时才位一致）。
- 删除所有几何直觉句（"干净流形收敛 / 局部 Jacobian 是谱系信号"）——那属于 §3 开头与 §1 P4。
- 判定语义保留一句：`Verify=0` 是"证据不足"而非"独立预训练的证明"。

### S2.4 Methodology 开头与四阶段承接

- **§3 开头压缩成两段**：第一段从"契约里的 Verify 需要什么"发问，第二段给四步设计逻辑（为什么探测→为何压缩→为何对齐→为何校准，各一句）。**不再复述** Platonic/收敛论证。
- **每个小节首句改为角色句**（"本节解决 X，留给下一步 Y"）：
  - 3.1 产出 $m$ 维位移响应，但 $m\ge3584$ 存不起、$N\ll m$ 秩亏 → 留给 3.2
  - 3.2 压到 8 维、每探针 32KB，但各模型独立 PCA 基不可直接比 → 留给 3.3
  - 3.3 用 ALS 逆掉旋转/尺度，但 $d_\ell$ 跨架构尺度不可比、且随 prompt 难度漂移 → 留给 3.4
  - 3.4 用同 prompt 锚点差分 + 方差归一化拿到可开集阈值化的 $\Delta$ → 产出 Verify
- 3.5 的前提条目保持现状（已修好），只在其首句加"回指 §3.3 的对齐声称"。

### S2.5 实验 V-A..V-E 与小节映射

| 规范 | 改前 | 改法 |
|---|---|---|
| V-A 单基座开集校准 | §5.1 内的 subsubsection 1 | **拆出**为独立 subsection `Single-Base Open-Set Calibration` |
| V-B 跨架构 + 方差诊断 | §5.1 内的 subsubsection 2、3 | **拆出**为独立 subsection `Cross-Architecture Generalization` |
| V-C 伪装鲁棒 | §5.2 | 保留，加论点首句 |
| V-D 机制因果 | §5.3 | 保留，加论点首句 |
| V-E 效率 + 边界 | §5.4 + §5.5 | 各自保留，各加论点首句 |

每个 subsection 首句必须是**可证伪论点**（不是"本节报告…"），例如 V-C："若 ALS 真的吸收了旋转与通道尺度，则在输出保持的重参数化下相似度保留率应接近 1，而权重指纹应崩溃。"

### S2.6 Related Work 的回收职能

- 开头一句回扣 §1 P2："回到 §1 的三条路线，本节在既有工作的坐标系里定位 LLMIP。"
- 两小节（Watermarking、Fingerprinting）保持，但各自末尾加一句"该路线为何留下 §1 所述盲区"，与 P2 的盲区句一一对应。
- 结尾段落在 `tab:related_cmp` 上收口，并把"与 `DiffIP` 的关系"限定为一句平实引用（定位规范红线 1）。

### S2.7 Conclusion 结构

拆两块：`Conclusion`（回指 N1–N16 的主张链，三句）+ `Limitations and Future Work`（现有边界条目重排为"不变性前提之外 / 口径未统一 / 需融合其他信号 / 开放方向"四组）。

## [S3] Out of Scope

- 不重跑、不新增任何实验；不改任何实验数字、表格数值、图表内容。
- 不改方法本身：公式、算法伪代码、记号体系在上一轮已核实并修好，本轮不动。
- 不动 `paper_overleaf/main.tex`（另一条线的稿件）与 `docs/PAPER_POSITIONING.md`（本轮遵循它，不修订它）。
- 不做英文语言润色、不调整 `\resizebox` 等排版策略。
- 不引入新图：只接入仓库已有的 `fig1_intro_motivation.pdf`。
- 不处理上一轮遗留的开放问题（McKinsey URL 核实、`OpenChat-3.5`/`Starling-7B` 疑似别名、`EXPERIMENTAL_PROTOCOL.md` 的 Base-C 层记录）。

## Tasks

- [x] T1: 引言补 P3 实证反差段并接入 Fig.1 — acceptance: §1 含 P3 段，`\includegraphics` 中出现 `fig1_intro_motivation.pdf`，且 `fig:intro_motivation` 被 `\ref` 引用 (covers: S2.2)
- [x] T2: 引言补 Roadmap 段，贡献点标注兑现节 — acceptance: §1 末尾有 Roadmap；三个贡献点各含节引用（`§3`/`§5.x` 形式的 `\ref`） (covers: S2.2)
- [x] T3: §2 改造为 Problem Formulation — acceptance: 节标题为 `Problem Formulation`；含 Generate/Verify 契约条目、访问模型、结构假设三块；§2 与 §3 开头无重复句（几何直觉只出现在 §1 P4 与 §3） (covers: S2.3)
- [x] T4: §3 开头重写为"契约发问 + 四步设计逻辑"两段，3.1–3.4 各加角色首句 — acceptance: §3 首段不含 Platonic/流形收敛复述；3.1–3.4 每节首句为"产出 X / 留下 Y 给下一节"形式 (covers: S2.4)
- [x] T5: §5.1 拆分为 V-A、V-B 两个 subsection 并各加论点首句 — acceptance: 出现两个独立 `\subsection`，各自首句为可证伪论点而非"本节报告" (covers: S2.5)
- [x] T6: §5.2–§5.5 各加论点首句 — acceptance: 四个 subsection 首句均为可证伪论点 (covers: S2.5)
- [x] T7: §6 改写为回收式定位 — acceptance: §6 首句回指 §1 三路线；三小节各含盲区回收句；末段落在 `tab:related_cmp` (covers: S2.6)
- [x] T8: §7 拆为 Conclusion 与 Limitations and Future Work — acceptance: 两个独立 `\subsection`，Limitations 条目按四组重排 (covers: S2.7)
- [x] T9: 全文一致性与编译校验 — acceptance: `\ref` 目标全部 `\label` 匹配、花括号平衡、无残留 `CONTINUE`/颜色标记、`\cite` 键全部在 `references.bib` 中 (depends: T1,T2,T3,T4,T5,T6,T7,T8)
- [x] T10: 独立子代理按本蓝图验收 — acceptance: 子代理分别给出 Spec compliance / Correctness / Codebase consistency 三项结论，无 critical 遗留 (depends: T9)

## Journey log

- **2026-12-20 · 拆分 §5.1 的连带回指**：把一个 subsection 拆成两个之后，§4 的目标清单与 §5 的导语仍在按旧结构回指（"single-base and multi-base"、"four-base generalization"归在同一个 label 下），`sec:multibase` 无人引用。教训：**任何章节拆分都必须同时扫一遍 `\ref` 调用点**，尤其是实验设计处的目标清单与该章导语。
- **2026-12-20 · label 名实不符**：`sec:subspace_als` 挂在 §3.2 Subspace Acquisition 上，而 ALS 实际在 §3.3 Subspace Reversion；贡献点按图索骥会被引到错的节。已补 `sec:subspace_reversion` / `sec:copyright` 两个 label。教训：**新增贡献点交叉引用前先核对 label 的落点**，不要按 label 的名字猜。
- **2026-12-20 · §1 断言必须有 §5 证据行**：贡献点 1 引用了 8.3× / 0.3831 / 0.2487 三个 Stage 0 数字，但正文从未承载（只在 `main.tex` 里）。已把 Clean-vs-Residual 消融补进 §5.4 作为独立 subsubsection。教训：**从姊妹稿搬运贡献句时必须同步搬运其证据段**。
- **2026-12-20 · PowerShell 不可往返 UTF-8 中文**：用 `Get-Content -Raw` + `Set-Content -Encoding UTF8` 批量勾选任务框时，把整份 spec 的中文按 GBK 误读再写回，全文乱码（文件未被 git 跟踪，无法回滚，只能整篇重写）。教训：**含中文的 UTF-8 文件只能用 Write/Edit 工具改，不要走 PowerShell 的文本往返**。

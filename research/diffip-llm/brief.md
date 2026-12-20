# Research Brief: DiffIP-LLM 草稿审阅与改造

Date: 2026-12-20
Mode: standard（4 个并行子代理，最多 1 轮补充）

## Refined question

用户贴出一份 IEEE TIFS 格式的 LaTeX 论文草稿（标题 *DiffIP-LLM: Protecting Large Language Model
Intellectual Property via Paired Perturbation Geometry*），要求三件事：

1. **简单整理** —— 梳理草稿的结构、主张与核心机制；
2. **找出毛病** —— 逐条列出缺陷（编译/格式、写作、方法学、实验、定位）；
3. **改造** —— 给出可落地的修改方案（问题清单 + 关键段落改写 + 编译级修复）。

## Scope

**In**
- 草稿本身的一切缺陷：LaTeX 编译与格式、空摘要/关键词、占位符引用、图路径、彩色修订标记；
- 写作与叙事逻辑：结构、贡献表述、术语一致性、过度/不足宣称、冗余；
- 方法学与数学正确性：公式推导、记号体系、算法伪代码与正文一致性、ALS/PCA/Jacobian 论证链；
- 实验严谨性：正文与表格数字交叉核对、基线对比公平性、指标口径、缺漏与边界讨论；
- 与仓库现状的冲突：`paper_overleaf/main.tex`（现行 **LLMIP** 正式稿）与
  `docs/PAPER_POSITIONING.md`（立项定位规范，明文禁止正文使用 `DiffIP-LLM` 命名）。

**Out**
- 重新跑实验、重新生成图表；
- 整篇英文学术润色（仅对关键破损段落给改写）；
- 投稿策略、选刊咨询。

## Assumptions

- 交付语言：审阅报告用中文；论文修改示例保持英文（IEEE 语体）。
- 审查对象 = 用户贴出的草稿（已存为 `pasted_draft.tex`）；
  对照基准 = `paper_overleaf/main.tex`、`drafts/main_prev_backup.tex`、
  `docs/PAPER_POSITIONING.md`、`paper_overleaf/references.bib`。
- “改造” = 给出可直接执行的修改（分级问题清单 + 改写示例），不是整篇重写。
- 方法命名冲突（`DiffIP-LLM` vs `LLMIP`）作为一级问题上报，给出建议但最终由用户裁决。

## Angles

| ID | 角度 | 产出 |
|----|------|------|
| F1 | LaTeX 机械缺陷：编译、宏包、图路径（`figures/实验图/` 在仓库中不存在）、引用占位 `[X]`、空 abstract/keywords、`\color` 修订标记、作者行 `**`、表格/算法环境 | `findings/F1.md` |
| F2 | 写作与叙事逻辑：章节结构、贡献点表述、术语一致性、宣称与证据匹配、与 `PAPER_POSITIONING.md` 规范及 `main.tex` 现行稿的回归 | `findings/F2.md` |
| F3 | 方法学与数学：扰动/Jacobian/PCA/ALS 记号与推导正确性、算法伪代码与公式交叉一致、不变性论证、威胁模型自洽 | `findings/F3.md` |
| F4 | 实验严谨性：正文 vs 表格数字逐项核对、基线公平性、指标口径（raw vs normalized）、开集协议、边界实验完整性 | `findings/F4.md` |

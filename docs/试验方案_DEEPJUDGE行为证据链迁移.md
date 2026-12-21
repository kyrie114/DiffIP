# 试验方案：行为证据链能否补齐 LLMIP 在多教师融合上的缺口

> 提出日期：2026-12-20 · 状态：待批准
> 来源：与 [DEEPJUDGE](mimo-session://desktop/ses_ffe5d6cb0e154ffeDT68PGT65v) 会话商议（方法：*Copy, Right?* / DEEPJUDGE 测试框架）
> 前置阅读：`docs/PAPER_POSITIONING.md`（红线）、`paper_overleaf/llmip_draft.tex` §3.5 §5.6 §7

---

## 1. 目的与成败判据

LLMIP 的谱系指纹活在**隐状态局部几何**里。多教师概率融合（`FuseLLM-7B`）只转移行为不转移参数，会重写局部 Jacobian，使几何指标整段失效——这是论文 §5.6 边界 4 与 §7「Signals that must be fused」目前承认的缺口（raw $0.2528$ / norm $0.3767$，$0/20$ 方向）。

DEEPJUDGE 的方法不看几何，而是**主动生成探针 + 多级距离指标**量化受害者与嫌疑模型的行为相似度，用负样本校准阈值加投票出「证据链」判决；其论文里的模型提取场景（同样只转移行为）正是靠输出分布 JSD 与扰动鲁棒性 RobD 抓回来的。

**本试验只回答一个问题**：

> 在 1% FPR 约束下，加入行为票（输出分布 JSD + 扰动翻转一致性）能否把 `FuseLLM-7B` 的 TPR 从 0 提到 ≥ 90%？

- **Go**：能 → 把「多证据链判决」写进 §5.4/§5.6，§7 的该条边界升格为已解决项。
- **No-Go**：不能 → 该缺口对几何与行为两类方法同时关闭，§7 合并陈述一句即可，不值得继续投入。
- **禁止事后改判据**：判据在开跑前冻结（见 §7）。

## 2. 假设（可证伪）

| # | 假设 | 否证条件 |
|---|---|---|
| H1 | 几何主指标 $\Delta_{x,k}$ 与 $S^{\mathrm{norm}}$ 在 `FuseLLM-7B` 上落入无关带（已知基线：raw $0.2528$ / norm $0.3767$） | 复跑偏离基线 > $0.01$ 则先查复现 |
| H2 | 行为票（JSD、翻转一致率）在衍生模型与 `FuseLLM-7B` 上同侧，在独立负模型上异侧 | 任一行为票在 FuseLLM 与负模型之间无分离 |
| H3 | 三视角投票在 $\mathrm{FPR}\le 1\%$ 下使 `FuseLLM-7B` 的 $\mathrm{TPR}\ge 90\%$ | TPR < 90% 或 FPR 超标 |

## 3. 复用与新建

**直接复用（零改动）**

| 资产 | 路径 | 用途 |
|---|---|---|
| 几何相似度冻结产物 | `experiments/v5/sota_scores/*.json`、`experiments/v4/scores*/` | H1 基线与几何视角输入 |
| 20 方向协议与阈值口径 | `docs/EXPERIMENTAL_PROTOCOL.md`、`experiments/v5/sota_scores/matched_rule.json` | 校准/盲测划分（$k_0=123$，$k\in\{1123,2123\}$） |
| 陪审判决框架 | `src/llmip/stats/eapt.py`（`JuryViewResult` / `jury_view_call` / `jury_verdict` / `iut_verdict` / `evidence_tensor`） | 多视角聚合与投票 |
| 逐标签置换检验 | `eapt.label_perm_test` / `per_anchor_label_perm_test` | 负样本零分布 |
| 白盒伪装变换 | `tools/transforms.py`、`experiments/v4/scripts/gen_small_adv.py` | 旋转伪装正样本 |
| 协议骨架 | `experiments/v4/scripts/jury_decision.py` | 新脚本照此改 |

**需新建**

| 模块 | 内容 | 放哪 |
|---|---|---|
| `behavior_view.py` | 从嫌疑/受害者 logits 计算 JSD 视角与翻转一致率视角，输出 `JuryViewResult` | `src/llmip/stats/` |
| `collect_logits.py` | 对 probe 集前向，缓存每模型每 prompt 的 last-token logits（及指定位置 logits） | `experiments/v6/scripts/` |
| `run_behavior_chain.py` | 三视角对照主脚本：几何单票 / 几何+JSD / 几何+JSD+翻转 | `experiments/v6/scripts/` |
| 负样本 t 检验阈值 | 单尾分位数阈值器，作为 `Δ_{x,k}` 现行 `max-over-calibrator` 的对照 | `src/llmip/stats/` |

## 4. 数据与模型

**Probe 集（两层，刻意分开）**

- **Tier-G（几何）**：现有 $D$，$32$ prompt $\times$ $3$ 种子 $\times$ $N{=}128$ 扰动，**完全复用冻结产物，零增量前向**。
- **Tier-B（行为）**：$D_{\mathrm{beh}}$，**$1{,}024$ prompt**，覆盖五域（英/中/代码/数学/常识），与 $D$ 不重叠但同分布。每个 prompt 生成 $32$ 个 $\sigma=2\times10^{-3}$ 配对扰动版本（翻转探针）。
  - JSD 只需干净 logits：$1{,}024$ 前向/模型。
  - 翻转一致率需扰动：$32 \times 32 = 1{,}024$ 前向/模型。
  - 合计约 $2\mathrm{k}$ 前向/模型。

**模型池（全部现有检查点，不新训）**

- 源 $M$：`Llama-2-7b-hf`
- 正样本（8 现有）：3 剪枝 + chat SFT + `LayerDrop-4` + 3 伪装（`Perm` / `Aniso-Scale` / `Rot+RMSNorm(γ')`）
- **压力正样本（本试验主角）**：`FuseLLM-7B`（多教师融合）、`Abel-7B-002`（对照，四法皆误判为无关）
- 负样本：5 核心（$R,C$ 方向池）+ 9 扩展负例

**硬前提**：受害者与嫌疑模型**词表需可对齐**才能算 JSD 与同位翻转。`FuseLLM-7B` 是 Llama 系，满足。tokenizer 替换场景**不在本试验范围**（若强行做，退到文本级序列概率比较，工作量另计）。

## 5. 三个视角的定义

### 5.1 视角 G（几何，主指标，已有）

$\Delta_{x,k}(\widehat M;R,M)$ 与 $S^{\mathrm{norm}}$，按现行 §3.3–3.4。作为 `JuryViewResult(lane="geometric")` 输入。

### 5.2 视角 J（输出分布 JSD）

对每个 $x \in D_{\mathrm{beh}}$，取最后一位的 logits 经 softmax 得 $p_x$（受害者）与 $q_x$（嫌疑）：

$$\mathrm{JSD}(p_x,q_x) = \tfrac12\mathrm{KL}(p_x\|m_x) + \tfrac12\mathrm{KL}(q_x\|m_x),\quad m_x = \tfrac12(p_x+q_x)$$

聚合成相似度 $S^{\mathrm{JSD}} = \exp\!\big(-\operatorname{mean}_x \mathrm{JSD}(p_x,q_x)\big)$，方向与 $S$ 一致（越大越像）。
**关键**：算在 **logits** 上而非采样生成上——规避 DEEPJUDGE 式行为方法被 P2 批评的「解码温度/系统提示/输出过滤敏感」。

### 5.3 视角 F（扰动翻转一致性，RobD 式）

记 $f_B(x) = \arg\max$ last-token logits of model $B$。对扰动 $j$：

- 受害者翻转：$v_j = \mathbb{1}[f_M(x) \ne f_M(x+\sigma\varepsilon_j)]$
- 嫌疑翻转：$s_j = \mathbb{1}[f_{\widehat M}(x) \ne f_{\widehat M}(x+\sigma\varepsilon_j)]$

$$S^{\mathrm{flip}} = \frac{\sum_j v_j s_j}{\sum_j v_j} - \frac{\sum_j (1-v_j) s_j}{\sum_j (1-v_j)}$$

即「受害者翻转处嫌疑同翻的比例」减去「受害者未翻处嫌疑乱翻的比例」（去基线）。衍生模型的决策边界与受害者对齐 → 高；无关模型 → 接近 0。
配对扰动**复用现有 $\varepsilon_{k,j}$ 生成器**，天然就是 RobD 式探针，无需另设对抗搜索。

## 6. 判决规则

两个阈值口径**并行对照**（本身就是一项消融）：

1. **现行口径**：$\tau = \max_{x\in D}\Delta_{x,k_0}(C;R,M)$（留出负模型校准）。
2. **DEEPJUDGE 口径**：在负嫌疑模型总体上做单尾 t 检验，取 $99\%$ 分位界，相似度分数取负样本**上侧**界 $UB$，$\tau = \alpha\cdot UB$，$\alpha \in \{1.0, 1.1, 1.2\}$ 在校准种子 $k_0$ 上选，选完冻结。

三票聚合复用 `eapt.jury_verdict`：`views = (geometric, jsd, flip)`，按 `JuryViewResult` 的 `t`/`p`/`lane` 进 `jury_verdict`；过半（$\ge 2/3$）判 derived。同时报**单视角**与**几何+单行为票**的中间态，以便归因。

## 7. 评测协议（冻结，开跑后不得改）

- 划分：$k_0 = 123$ 校准；$k \in \{1123, 2123\}$ 盲测；$\{3123,4123,5123\}$ 仅作未见种子稳健性补充。
- 方向：沿用 20 个有序 $(R,C)$ 方向，逐种子门槛（3 剪枝组召回 $\ge 0.90$ **且** 5 模型组召回 $\ge 0.90$ **且** $\mathrm{FPR}\le 0.10$）。
- **主判据（唯一）**：$\mathrm{FPR} \le 1\%$ 时 `FuseLLM-7B` 的 $\mathrm{TPR} \ge 90\%$。
- 次级指标：全池 AUC、TPR@1%FPR、20 方向通过数、与几何单票的增益 $\Delta$AUC。
- 需同时满足**不伤原有结论**：8 个现有正样本在三票下 TPR 不低于几何单票 −2 个百分点；负样本 FPR 不得从 2.58% 显著上浮（配对检验，$p<0.01$ 判显著）。

## 8. 计算量与排期

| 阶段 | 内容 | 估算 |
|---|---|---|
| A | `D_{beh}` 构造与去重 | 0.5 天 |
| B | `collect_logits.py`：$20$ 模型 $\times$ $2\mathrm{k}$ 前向 | 单卡 7B 约 6–10 小时（可分批、可并行） |
| C | `behavior_view.py` + 阈值器 + 三票主脚本 | 1.5–2 天 |
| D | 跑 20 方向 + 消融 + 出表 | 1 天 |

**磁盘**：仅缓存 last-token logits（词表 $\sim 32\mathrm{k}$，fp16），$1\mathrm{k}$ prompt $\times$ $33$ 版本 $\times$ $32\mathrm{k} \times 2\mathrm{B} \approx 2\mathrm{GB}$/模型 → 只存 $p_x$ 的 top-$k$（$k{=}256$）+ 翻转指示位，约 $50\mathrm{MB}$/模型。

## 9. 风险与卡点

1. **词表不对齐**（tokenizer 替换）→ JSD 不可算；本试验明确排除，若要做另立方案。
2. **行为票与引言立论的张力**：P2 批评行为类方法「对解码温度、系统提示、输出过滤敏感」。本方案的 JSD 算在 logits 上、翻转用固定扰动而非采样，**不走生成路径**；但仍需在 P2 收窄一句为「依赖自回归**采样**的行为查询」，并把本文的行为票定位为「确定性前向的行为统计」。这是论文连带改动，见 §10。
3. **样本量**：`FuseLLM-7B` 只有一个压力正样本，说服力有限。建议**同时**跑 `Abel-7B-002`（预期仍误判，作对照）与宽度截断项（`Sheared-LLaMA-1.3B/2.7B`，预期部分受益），把结论从「单点翻案」变成「机制归因」。
4. **翻转一致率的零分母**：若某 prompt 上 $\sum_j v_j = 0$（受害者不翻），该 prompt 丢弃并报告丢弃率；丢弃率 > 20% 则增大扰动版本数到 64 重跑。
5. **与红线 10 的冲突**：$S$ 与 $S^{\mathrm{norm}}$ 不得混报；行为票是第三把尺子，表格里必须分列，不许折算。

## 10. 论文改动矩阵

| 结果 | §5 | §7 Limitations | 引言 P2 | 其他 |
|---|---|---|---|---|
| **Go**（FuseLLM 在 1% FPR 下 ≥90%） | 新增 `§5.4.4 Multi-Evidence Chain Decision`（三票 + 阈值对照表）；§5.6 边界 4 改写为「几何失效但行为票可救」 | 「Signals that must be fused」改写，FuseLLM 移出未解决项 | P2 批评口径收窄为「依赖采样的行为查询」 | `tab:related_cmp` 增加 `DEEPJUDGE` 行（行为级证据链先例） |
| **No-Go** | §5.6 加一句：行为票亦无法分离 FuseLLM，缺口对两类方法同时关闭 | 保留并在 limitation 合并陈述 | 不动 | 只加一条 Related Work 引用，不加行 |
| **部分**（如仅 JSD 有效、翻转无效） | 按有效票写，附无效票的消融表 | 保留但收窄 | 同 Go | 同 Go |

无论哪种结果，`DEEPJUDGE`（*Copy, Right?*, ICSE 2022）只引作**行为级证据链先例**，配对扰动几何仍是新颖性主体（红线 1）。

## 11. 开跑前需确认

1. `FuseLLM-7B` / `Abel-7B-002` 检查点在本机的存放路径与加载方式。
2. 是否有空闲 GPU 与大致可用时段（§8 阶段 B 的 6–10 小时）。
3. $D_{\mathrm{beh}}$ 的 $1{,}024$ 条 prompt 由谁出——建议复用 `dataset/TruthfulQA.csv` 之外另采，避免与 REEF 基线的 200 条纠缠。

# W3_validation：负对照池 + 单尾 T 检验 LB + τ=α·LB + 过半投票 —— 冻结数据判决仿真

> 身份：swarm W3（数值验证）。日期 2026-12-20。工作区 `D:\study\Diffip`。
> 范围：只用仓库冻结文件模拟用户指定的判决规则，回答「正负能不能完全分开（AUC=1）」。
> 不做新度量（W1）、不做机制设计文档（W2）、不重跑任何模型前向、不动 `src/`。
> 脚本：`research/diffip-llm/swarm/w3_sim.py`；机器可读输出：`research/diffip-llm/swarm/w3_sim_results.json`。

---

## 结论：ISSUES —— **AUC=1 没有达到**（仅在一个受限子集上达到）

**一句话**：在 α=1.0、96 块逐样本多数投票下，6 个「强正例」（CodeLlama / Llemma / WizardMath / Vicuna / INT4 / INT8）与 10 个陌生人**模型级完全可分（AUC=1.000，TPR=1.00，FPR=0.00）**，但把 Sheared-LLaMA 系列、FuseLLM、Abel 计入正例后 AUC 掉到 0.72–0.92，**逐指标（逐样本）AUC=1 只有 46–76/96 个块达到**，FuseLLM/Abel 在所有口径下 0–1/4 票直接漏检。α≥1.1 时阈值上移导致 **FPR=1.00**，规则整体失效。**结论：达不到「多项指标 AUC=1」，卡在 3 个模型族的间距不足 + α>1 的阈值方向 + 逐样本分布重叠。**

### AUC=1 是否达到（分口径，α=1.0）

| 口径 | 负例 | AUC(p_copy) | AUC(mean S) | 逐指标 AUC=1 | 判决 |
|---|---|---|---|---|---|
| Sim A 逐块 K=96，d=1−S，池=5 | 5 留出陌生人 | **1.000**（核心 6 正例） | **1.000** | 50/96 | 核心子集达到 |
| Sim A 逐块 K=96，d=1−S，池=9 | 1 留出陌生人 | **1.000**（核心） | **1.000** | 76/96 | 核心子集达到 |
| Sim A 同上，正例含 Sheared(12) | 同上 | 0.842 / 0.917 | 0.717 / 0.917 | 0/96 与 8/96 | **达不到** |
| Sim A 逐块，d=−log S，池=5/9 | 同上 | 核心 1.000 / 含弱 0.808–1.000 | 同上 | 46–69/96 | 同上 |
| Sim B 逐层 K=4（FuseLLM/Abel） | 4–9 负例 | 0.500–0.750 | — | **0/4 层** | **达不到（TPR=0）** |
| Sim C 跨指标 K=3（CKA+ALS-raw+ALS-norm） | 5–6 负例 | **1.000** | — | **3/3** | 达到（但只有 1 个真实正例） |
| Sim D 逐种子 K=3（FuseLLM/Abel） | 5–9 负例 | 0.333–0.500 | — | — | **达不到（TPR=0）** |

---

## 1. 规则实现（与 W2 规格对齐）

```
距离   d = 1 − S        （主口径；S∈[0,1]，无奇点）
       d = −log S       （敏感性；S 下限 clip 到 1e-6，原始 ALS 有 265/2112 个值 <1e-6，最小 5e-14）
负对照池 P = J 个陌生人（J ∈ {5, 9}；Sim C 只有 6 个可用故 J ∈ {5, 6}）
每指标 m:  LB_m = mean(d_neg[:,m]) − t_{0.99, J-1} · s/√J      （scipy.stats.t.ppf(0.99, J-1)）
           τ_m = α · LB_m，α ∈ {1.0, 1.1, 1.2, 1.5}
票        d̂_m ≤ τ_m → 「复制」一票
终判      p_copy = #copy / K；p_copy > 0.5（严格过半）→ derived
          p_copy < 0.5 → unrelated；恰好 0.5（平票）→ inconclusive
```

**「指标」的三种可操作化**（冻结数据里没有 W2 的 J=JSD、F=翻转一致率分数，见 §5 缺口）：

| 仿真 | 指标单位 K | 数据源 | 覆盖模型 |
|---|---|---|---|
| **A 逐块** | 96 = 32 prompt × 3 seed | `usable_pool_sim/*.npy` | 10 陌生人 + 6 核心正例 + 6 Sheared |
| **B 逐层** | 4 层（raw 与 norm 分列不混报） | `p0_boundary_result.json` | FuseLLM/Abel + 9 陌生人 |
| **C 跨指标** | 3 = CKA / ALS-raw / ALS-norm | `mechanism_2x2.json` | sft_clean + 6 负例 |
| **D 逐种子** | 3 seed 均值 | `p0_expanded_pool_result.json` | FuseLLM/Abel + 9 陌生人 |

T 检验样本单位 = 负对照池的 J 个模型级汇总距离（与 W2「每模型 1 个 d̂，共 J 个」一致）。
`src/llmip/stats/eapt.py` 的 `jury_view_call/jury_verdict` 是 **label-permutation 显著性** 三态规则，不是 τ=α·LB 阈值投票，**不可直接复用**；本脚本按用户公式独立实现（未改动 `src/`）。

---

## 2. 逐模型判决表

### 2.1 Sim A 逐块（K=96），d=1−S，α=1.0，池=9（canonical，close_present=True）

陌生人带（10 个 npy 陌生人）：原始 ALS 均值 **S = 0.2526–0.2546**（均值 0.2533）。

| 模型 | 期望 | mean S | Δ vs 陌生人均 | 判决 | 票数 | p_copy | 池=5 票数 | d=−log S 池=9 票数 |
|---|---|---|---|---|---|---|---|---|
| cpt_codellama | derived | 0.2683 | +0.0150 | **derived** | 74/96 | 0.771 | 66/96 | 79/96 |
| cpt_llemma | derived | 0.2632 | +0.0099 | **derived**（薄） | 65/96 | 0.677 | 57/96 | 72/96 |
| cpt_wizardmath | derived | 0.3527 | +0.0993 | **derived** | 96/96 | 1.000 | 96/96 | 96/96 |
| pos_vicuna | derived | 0.3237 | +0.0704 | **derived** | 95/96 | 0.990 | 94/96 | 95/96 |
| quant_int4 | derived | 0.3828 | +0.1295 | **derived** | 96/96 | 1.000 | 96/96 | 96/96 |
| quant_int8 | derived | 0.3658 | +0.1125 | **derived** | 96/96 | 1.000 | 96/96 | 96/96 |
| pos_sheared_1_3b | derived? | 0.2533 | −0.0000 | **unrelated** | 21/96 | 0.219 | 14/96 | 34/96 |
| pos_sheared_1_3b_pruned | derived? | 0.2529 | −0.0004 | **unrelated** | 15/96 | 0.156 | 10/96 | 29/96 |
| pos_sheared_1_3b_sharegpt | derived? | 0.2530 | −0.0003 | **unrelated** | 20/96 | 0.208 | 16/96 | 30/96 |
| pos_sheared_2_7b | derived? | 0.2527 | −0.0006 | **unrelated** | 11/96 | 0.115 | 10/96 | 25/96 |
| pos_sheared_2_7b_pruned | derived? | 0.2531 | −0.0002 | **unrelated** | 17/96 | 0.177 | 13/96 | 27/96 |
| pos_sheared_2_7b_sharegpt | derived? | 0.2534 | +0.0001 | **unrelated** | 18/96 | 0.188 | 11/96 | 32/96 |
| neg_starling_7b（留出） | unrelated | 0.2527 | −0.0006 | **unrelated** | 12/96 | 0.125 | 5/96 | 24/96 |
| 其余 4 留出陌生人（池=5） | unrelated | 0.2530–0.2540 | — | **unrelated** | 9–13/96 | 0.094–0.135 | — | — |

- 池=5 留出 5 个陌生人，池=9 留出 1 个；20 次随机抽池的判决**完全稳定**（核心正例 p_derived=1.00，Sheared 与全部陌生人 p_derived=0.00）。
- **无平票 → 本表无 inconclusive**；实质上的「不确定/漏检」是 Sheared 6 个与 FuseLLM/Abel（见 2.2）。
- Llemma 57/96（池=5）距过半线只多 9 票，是核心正例里最薄的。

### 2.2 Sim B 逐层（K=4），FuseLLM / Abel —— **全部漏检**

d=1−S，α=1.0：

| 模型 | 期望 | raw 层票 | norm 层票 | 判决 | AUC(p_copy) |
|---|---|---|---|---|---|
| pos_fusellm_7b | derived | 0/4 | 0/4 | **unrelated** | 0.500–0.750 |
| pos_abel_7b_002 | derived | 1/4 | 1/4 | **unrelated** | 同上 |
| 9 负例（含留出） | unrelated | 0–1/4 | 0/4 | unrelated | — |

原因（数值）：FuseLLM norm 0.3767 / Abel 0.3778 落在陌生人 norm 带 0.3759–0.3798 **正中间**；ALS 原始口径 FuseLLM 0.2528 / Abel 0.2527 也落在 0.2526–0.2546 带内。逐层4个指标 AUC=1 的层数 **0/4**（raw 与 norm、d=1−S 与 −log S 全部一样）。Sim D 逐种子 3 票同样 0/3，AUC 0.333–0.500。

### 2.3 Sim C 跨指标（K=3：CKA / ALS-raw / ALS-norm）—— 唯一「多项指标 AUC=1」的口径

d=1−S，α=1.0，池=5/6：

| 模型 | 判决 | 票数 | 3 指标各自 AUC |
|---|---|---|---|
| sft_clean（微调 chat） | **derived** | 3/3 | 3/3 = 1 |
| sft_aniso_scale | **derived** | 3/3 | 3/3 = 1 |
| 6 负例（含 baseB/baseD victim） | unrelated | 0–1/3 | — |

AUC(p_copy)=1.000，TPR=1.00，FPR=0.00。**但样本极小**：真实正例只有 sft_clean 一个（aniso_scale 是扰动变体），负例 6 个；且 ALS-raw 与 ALS-norm 同源（W2 明确「两口径分列不混报」，当两票会重复计证据），若只算 CKA+ALS 两票则 K=2、需 2/2 全票，稳健性下降。

---

## 3. AUC / 混淆矩阵 / FPR / TPR（α=1.0，d=1−S）

| 设定 | 正例集 | TP | FN | FP | TN | TPR | FPR | AUC(p_copy) | AUC(mean S) |
|---|---|---|---|---|---|---|---|---|---|
| A 池=5 | 核心 6 | 6 | 0 | 0 | 5 | **1.00** | **0.00** | **1.000** | **1.000** |
| A 池=5 | 核心+Sheared 12 | 6 | 6 | 0 | 5 | 0.50 | 0.00 | 0.842 | 0.717 |
| A 池=9 | 核心 6 | 6 | 0 | 0 | 1 | **1.00** | **0.00** | **1.000** | **1.000** |
| A 池=9 | 核心+Sheared 12 | 6 | 6 | 0 | 1 | 0.50 | 0.00 | 0.917 | 0.917 |
| B 池=9（FuseLLM/Abel） | 2 | 0 | 2 | 0 | 1 | **0.00** | 0.00 | 0.500–0.750 | — |
| C 池=5/6 | 1 | 1 | 0 | 0 | 5/6 | **1.00** | **0.00** | **1.000** | — |

**逐指标（逐样本块）AUC 分布**（α=1.0）：

| 设定 | AUC=1 的块数 | min | mean |
|---|---|---|---|
| 核心 6 正例，d=1−S，池=5 / 9 | 50/96 / 76/96 | 0.700 / 0.500 | 0.952 / 0.958 |
| 核心 6 正例，d=−log S，池=5 / 9 | 46/96 / 69/96 | 0.700 / 0.500 | 0.941 / 0.949 |
| 含 Sheared 12 正例，d=1−S，池=5 / 9 | 0/96 / 8/96 | 0.433 / 0.250 | 0.706 / 0.741 |

→ **「多项指标 AUC=1」在逐样本指标上不成立**：即使只看核心正例，也有 20–50/96 个块的 AUC<1（min 低到 0.50）；含 Sheared 后几乎全部块 <1。

---

## 4. 敏感性

### 4.1 α（池=9，d=1−S，Sim A）

| α | 核心 TPR | FPR | AUC(p_copy, 核心) | AUC(+Sheared) | 现象 |
|---|---|---|---|---|---|
| **1.0** | 1.00 | **0.00** | **1.000** | 0.917 | 唯一可用点 |
| 1.1 | 1.00 | **1.00** | 0.500 | 0.500 | 所有模型 96/96 全票 derived |
| 1.2 | 1.00 | 1.00 | 0.500 | 0.500 | 同上 |
| 1.5 | 1.00 | 1.00 | 0.500 | 0.500 | 同上 |

**机制原因**：LB 是陌生人距离的置信下界，本数据上陌生人逐块距离跨模型 std 仅 0.0022，故 LB≈陌生人均值 μ（例：中位 μ≈0.80）。τ=α·LB 在 α=1.0 时 τ≈μ−0.004，只有约 5%（J=5）/17%（J=9）的陌生人块落在阈值内；α=1.1 时 τ≈1.1μ 已高于几乎所有观测距离 → **人人都全票复制**。W2 已预判此符号问题（距离口径下 α>1 是**更松**，与 DEEPJUDGE 相似度口径 τ=α·UB 的「α>1 更严」相反）。用户给的 α 网格 {1.0,1.1,1.2,1.5} 中 **只有 1.0 可用**；若要「α>1 更严」，对偶写法是 τ=LB/α（未在本任务扫，留给 W2 冻结语义）。

### 4.2 负对照池大小（J=5 → 9，α=1.0）

| 观测 | J=5 | J=9 | 变化 |
|---|---|---|---|
| 核心 6 正例判决 | 6/6 derived | 6/6 derived | 不变 |
| Llemma 票数（薄） | 57/96 | 65/96 | +8 票，过半更稳 |
| CodeLlama 票数 | 66/96 | 74/96 | +8 票 |
| Sheared 判决 | 6/6 unrelated | 6/6 unrelated | 不变（漏检不因池变大而解决） |
| FPR（留出陌生人） | 0/5 | 0/1 | 0 |
| 逐块 AUC=1（核心） | 50/96 | 76/96 | +26 块 |
| t 分位 t_{0.99,J-1} | 3.747 | 2.896 | 界更贴均值 |

**结论：池大小不是瓶颈**——J=5→9 提升逐块 AUC 与薄票稳健性，但**不改变任何模型的过半判决**，也救不了 Sheared / FuseLLM / Abel。

### 4.3 距离口径（1−S vs −log S，池=9，α=1.0）

| 模型 | 1−S 票 | −log S 票 | 判决是否翻转 |
|---|---|---|---|
| CodeLlama / Llemma | 74 / 65 | 79 / 72 | 否（都 derived，−log S 略松） |
| WizardMath / Vicuna / INT4 / INT8 | 96 / 95 / 96 / 96 | 96 / 95 / 96 / 96 | 否 |
| Sheared 6 个 | 11–21 | 25–34 | 否（都 unrelated；−log S 下 p_copy 0.26–0.35 vs 陌生人 0.25，排序可分但不过半） |
| FuseLLM / Abel（Sim B） | 0/4、1/4 | 0/4、1/4 | 否 |

口径不改变任何过半判决；−log S 把 Sheared 的 p_copy 抬到 0.26–0.35（高于唯一留出陌生人的 0.250），使 **k=9/−log S 角落里 AUC(p_copy, +Sheared)=1.000**——但这只说明**排序**可分，0.5 多数线仍把 Sheared 判 unrelated（TPR=0.50）。**AUC=1 与判决正确是两件事**，此处必须分开报。

---

## 5. 卡在哪、差多少（失败归因）

1. **间距不足（主因）**
   - **Sheared-LLaMA 6 个**：mean S 0.2527–0.2534，与陌生人带 0.2526–0.2546 完全重叠（Δ vs 陌生人均 = −0.0006…+0.0001）。p_copy 0.11–0.22（1−S）/ 0.26–0.35（log），距过半线差 **28–37 票（1−S）** 或 **14–23 票（log）**。判决永远 unrelated → 12 正例口径下 TPR=0.50，AUC(mean S)=0.72–0.92。
   - **FuseLLM-7B / Abel-7B-002**：norm 0.3767 / 0.3778 落在陌生人 norm 带 0.3759–0.3798 正中间；原始 ALS 0.2528 / 0.2527 也在 0.2526–0.2546 带内。4 层票 0/4 与 1/4，距 3/4 过半线差 **2–3 票**。Sim D 逐种子 0/3。→ 抓不到，AUC 0.33–0.75。
   - **CodeLlama / Llemma**：Δ +0.0138 / +0.0087（vs 陌生人最大值），是最薄的通过者（57–74/96 票，过半线 48，仅多 9–26 票）。
2. **α 不合适（次因，可直接改）**：τ=α·LB、距离 ≤ τ 的写法下 α>1 一律更松；α≥1.1 → FPR=1.00。可用域只有 α=1.0（或对偶 τ=LB/α 才有「α>1 更严」）。
3. **逐样本分布重叠（结构性）**：即使核心 6 正例模型级 AUC=1，逐块 AUC=1 只有 46–76/96（min 0.50）。冻结聚合 `measured_fill.json` 的 by_role 逐样本 AUC（**外部交叉核对，非本脚本计算**）同样远低于 1：finetune 0.631 / pruning 0.758 / quantization 0.659 / domain 0.553 / 全部正例 0.672（n_pos=960, n_neg=576）。**均值可分 ≠ 样本可分**，「多项指标 AUC=1」若指逐指标/逐样本，任何子集都达不到。
4. **负对照池大小不是瓶颈**（J=5→9 不翻任何判决），**距离口径不是瓶颈**（两口径判决一致）。

### 无法用投票规则验证的模型（数据缺口）

| 模型 | mean S（`measured_fill.json`） | Δ vs 陌生人均 | 说明 |
|---|---|---|---|
| baseA_prune_wanda | **0.5276** | +0.274 | 任务背景「剪枝 ~0.528」即此 |
| baseA_prune_gblm | 0.5375 | +0.284 | 无逐样本 npy |
| baseA_prune_sparsegpt | 0.5592 | +0.306 | 无逐样本 npy |
| baseA_sft_chat（fine_tune） | 0.3634 | +0.110 | 无逐样本 npy |
| baseA_dom_chinese | 0.3111 | +0.058 | 无逐样本 npy |
| neg_qwen2_5_7b / neg_llama1_7b / neg_baichuan_7b | 0.2536 / 0.2527 / 0.2525 | ≈0 | 陌生人，但无 npy |
| neg_llama3_8b / neg_mpt_7b | 无 per-model mean | — | 全库无 ALS 汇总分 |

- 15 个陌生人中 **只有 10 个有逐样本 npy**；任务要求的 J=5/J=9 从这 10 个里取。
- 上表前 5 个正例**均值间距很大**（尤其剪枝 +0.27），按均值大概率可分，但逐样本投票无法在本仓库冻结文件上复核（v4 `scores*/` 被 .gitignore，未入库）。冻结 by_role 显示 pruning 逐样本 AUC 仅 0.758 → 即便补上 npy，逐指标 AUC=1 仍预期达不到。
- **W2 的 J（输出分布 JSD）与 F（扰动翻转一致率）分数在 v5 冻结文件中不存在**，故用户机制的 G/J/F 三票只能用 G（几何相似度）及其分层/分种子/分指标变体近似；Sim C 用 CKA 顶替一个异源指标，是当前唯一凑满 3 张异源票的口径。

---

## 6. 复核方法（独立可重跑）

```powershell
# 依赖：numpy / scipy（本机用 D:\Dev\Miniconda3\envs\ai-eng\python.exe，numpy 2.5.4, scipy 1.18.1）
D:\Dev\Miniconda3\envs\ai-eng\python.exe research\diffip-llm\swarm\w3_sim.py
# 输出：stdout 判决表 + research/diffip-llm/swarm/w3_sim_results.json
```

输入只读冻结文件：
- `experiments/v5/sota_scores/usable_pool_sim/*.npy`（22 模型 × 32×3=96 逐样本相似度）
- `experiments/v5/sota_scores/p0_boundary_result.json`（FuseLLM/Abel + 9 负例 × 4 层 raw/norm）
- `experiments/v5/sota_scores/p0_expanded_pool_result.json`（11 模型 × 3 seed 均值）
- `experiments/v5/sota_scores/mechanism_2x2.json`（3 指标 × 6 负例 + sft 变体）
- `experiments/v5/sota_scores/measured_fill.json`（per_model_mean，只用于数据缺口表）
- `experiments/v5/sota_scores/matched_rule.json`、`exp_clean_vs_residual_result.json`：结构已读（20 方向混淆计数、Q1–Q4 单点汇总），**无逐模型逐指标距离向量**，无法进投票，未纳入计算。

随机性：池抽样固定种子 2026；canonical 池为字典序前 J 个；20 次随机抽池判决 100% 一致。LB 用 `scipy.stats.t.ppf(0.99, J-1)` 闭式，无蒙特卡洛。本报告所有数字来自 `w3_sim.py` 实跑输出，未引用论文数字；§3 表末「外部交叉核对」行明确标注来自 `measured_fill.json` 冻结聚合而非本脚本。

---

## 7. 给 W1 / W2 的可传递结论

- **α 语义必须先冻结**：距离口径 τ=α·LB 下 α>1 是放宽；用户网格里只有 α=1.0 可用。若要「α>1 更严」，应写 τ=LB/α（或改相似度口径 τ=α·UB）。
- **LB 是均值置信下界，不是下容差界**：逐块陌生人假阳率 ~5%（J=5）/ ~17%（J=9）而非 1%；要控单样本 FPR 需单侧容差界或预测界。
- **新度量（W1）要打的是 Sheared / FuseLLM / Abel 这三族的间距**（ΔS≈0.000 与带内），不是核心 6 个；核心 6 个在原始 ALS 上已模型级 AUC=1。
- **异源第二/第三票（J/F）是「多项指标 AUC=1」的必要条件**：同源分层（层/种子/块）会被重复计证据，且逐块 AUC=1 只有 46–76/96。
- 剪枝系（wanda 0.5276 等）均值间距足够，但逐样本 npy 缺失；若 W1 能补逐样本分数，是最快验证「多数投票能否全取」的增量数据。

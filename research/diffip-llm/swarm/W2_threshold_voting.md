# W2 判决器规格：负对照池 + 单尾 T 检验阈值 + 指标多数投票

> 身份：swarm W2（判决机制形式化）。日期 2026-12-20。
> 范围：只做判决器规格。不做度量改造（W1）、不做数值验证（W3）、不改生产代码。
> 目标机制（用户给定，本文件形式化）：**负对照池 + 每项指标单尾 T 检验（99% 置信）得下界 LB，阈值 τ = α·LB；距离 ≤ τ 则该指标投「复制」一票；得票过半（p_copy > 0.5）判为盗版。目标是正负完全可分。**

---

## 结论：PASS

规格自洽、可直接实现：3 项投票指标各自有数值化距离定义与样本单位；LB 有闭式公式（t 分位数）；投票有固定分母与明确的三态产生规则；`eapt.JuryViewResult` 的填充与 `jury_verdict` 的语义差有明确映射；给出负对照池=5、指标=3、α=1.2 的完整数字走查（含 α 敏感性翻转与自检修复）。

**ISSUES（实现前需确认，均不阻塞规格本身）**

1. **J/F 票的校准池受词表/支撑约束**：JSD 与同位翻转要求嫌疑/受害者分布定义在同一支撑上（`docs/试验方案_DEEPJUDGE行为证据链迁移.md:70` 硬前提）。Llama-2-7B 词表可对齐的负例实际只有 Llama-1-7B（+ 可能的 OpenLLaMA-7B，`experiments/v7/heldout_standard.md:5` 记「分词不一定相同」），不足 3 个时 J/F 不能做 T 检验。缓解：W1 把 J/F 定义在共享支撑上（同一 continuation 文本上的 next-token 分布 / 序列对数似然），否则 J/F 票降级 max-over-子池+保护带并把 verdict 上限压到 inconclusive。
2. **α 的方向语义与 DEEPJUDGE 原口径相反**：DEEPJUDGE 是相似度口径 τ=α·UB（α>1 更严）；本机制是距离口径 τ=α·LB（α>1 **更松**）。规格按用户给定公式实现，α 网格语义是「递增松弛」，并用校准自检兜底。若本意是「α>1 更严」，对偶写法是 τ=LB/α，需在实现前冻结选哪种。
3. **T 界是负样本均值的置信下界，不是负样本下容差界**：单个硬负例（llama1 型）仍可低于 LB 投出复制票（走查 G 票即如此）。"正负完全可分"由**联合自检**（任何池内负例 #copy ≤ 1）保障，不由 LB 单独保障；更严的替代是单侧容差界（tolerance bound），留作变体。
4. **J=5 认证不了 1% FPR**：0/5 假阳的 rule-of-three 上界约 60%。1% FPR 只能来自评测协议的决策计数（20 方向 × 64 试次），不能来自 5 模型池。本文的阈值是机制性校准，不是 FPR 证书。

---

## 0. 机制一览

```
校准（只用种子 k0=123）:
  负对照池 P = 5 个独立训练模型
  每项指标 m:  d_neg[1..J]（每模型 1 个汇总距离）
  LB_m = mean(d_neg) - t_{0.99,J-1} * s/√J
  α_m ← 在 {1.0, 1.1, 1.2} 上扫，取通过自检的最大者；τ_m = α_m · LB_m
盲测（种子 k ∈ {1123, 2123}）:
  嫌疑模型 d̂_m（同样口径的汇总距离）
  票:  d̂_m ≤ τ_m → 「复制」；d̂_m > τ_m → 「非复制」；不可算 → 「弃权」
终判:  #copy ≥ 2 且 close_present → derived（盗版）
       #noncopy ≥ 2               → unrelated
       其余                        → inconclusive
二元:  盗版 ⇔ verdict == derived ⇔ p_copy = #copy/3 > 0.5
```

---

## 1. 指标清单（进投票的最终 3 项）

**进投票：K = 3（G, J, F）**。全部是距离口径、越小越像、比值尺度（有真零，α·LB 乘法才有意义）、取值统一归到 [0,1]。

| 票 | 指标 | 距离定义 | 取值范围 | d̂ 的样本单位（汇总） | T 检验样本单位 |
|---|---|---|---|---|---|
| **G** | 几何残差/FVU | $d_G=\frac1K\sum_\ell \mathrm{FVU}_\ell=-\ln S^{\mathrm{norm}}$（跨家族用归一化口径；单底座 20 方向沿用未归一化 $S$，两口径分列不混报） | [0,1]（`eapt.fvu_profile` 已 clip，`src/llmip/stats/eapt.py:144`） | **(prompt×seed) 块**：每块取 4 层 FVU 均值；校准 k0 = 32 块，盲测 = 32×2 = 64 块 | **每模型 1 个 d̂**（J 个） |
| **J** | 输出分布 JSD | $d_J=\mathrm{mean}_x\,\mathrm{JSD}_2(p_x,q_x)$，logits softmax、base-2，$x\in D_{\mathrm{beh}}$（1024 prompt，定义见 `docs/试验方案_DEEPJUDGE行为证据链迁移.md:82`） | [0,1]（0=同分布，1=不相交） | **prompt**：1024 条 | 同上，每模型 1 个 d̂ |
| **F** | 扰动翻转一致率 | $d_F=(1-S^{\mathrm{flip}})/2$，$S^{\mathrm{flip}}=\frac{\sum_j v_js_j}{\sum_j v_j}-\frac{\sum_j(1-v_j)s_j}{\sum_j(1-v_j)}$（同上文档 :94） | [0,1]（$S^{\mathrm{flip}}\in[-1,1]$ 线性映射；0=决策边界完全对齐） | **prompt**（仅保留 $\sum_j v_j>0$ 的 prompt，丢弃率>20% 则扰动版本加倍，文档 :134） | 同上，每模型 1 个 d̂ |

**不进投票（2 项候选指标的处置）**

| 候选 | 处置 | 理由 |
|---|---|---|
| 层 FVU 向量 | **诊断量**，不投票。输出 `eapt.evidence_tensor` / 层裕度剖面；可选附加门（G 票要求 ≥3/4 层方向一致）不改变票数 | 它是 G 的逐层分解（`fvu_profile` 输出），与 G 同源；两票一起投=同一证据计两次，违反 §8 风险 2 |
| label-permutation p 值 | **显著性注释**，不投票。可填 `JuryViewResult.p/t` 的替代口径 | (a) p 值无比值尺度，α·LB 乘法无意义；(b) 与 G 共用底层相似度（`label_perm_test` 吃的就是 S 矩阵，`src/llmip/stats/eapt.py:277`）；(c) 负例 p 值实测非 U(0,1)（双峰 0/1，KS FAIL，`experiments/v7/results/eapt_report.md:26-40`），负对照校准不适定 |

三票选择理由（失败模式互补）：G 抓隐状态局部几何（对剪枝/微调/量化敏感），J 抓输出分布（对蒸馏/融合敏感，DEEPJUDGE 场景正靠它），F 抓局部决策边界。已知交叉：J/F 都探决策边界，有一定相关（见 §8）。消融（单票 / G+J / G+F / 3 票）照 `docs/试验方案_DEEPJUDGE行为证据链迁移.md:106` 并列报告，但**终判只用 3 票**。

---

## 2. 负对照池

### 2.1 组成（分层）

**主池 J = 5**（用户示例名单，采纳；比仓库 `NEG5`（`experiments/v5/scripts/exp_gap_seeds.py:26`）多一个同架构硬负例、少 Llama-3-8B）：

| 层 | 模型 | 「同架构、独立训练」是否满足 | 词表与 Llama-2-7B | 角色 |
|---|---|---|---|---|
| 硬负例 | **Llama-1-7B** | ✅ 同架构+同宽 4096+同 32K 词表，Meta 独立预训练（语料/轮次不同） | **同** | 最难负例；G 票已知假阳源（`eapt_report.md:14`） |
| 硬负例 | **OpenLLaMA-7B(v2)** | ✅ Llama 架构、RedPajama 独立预训练（`exp_p0_expanded_pool.py:71`「同架构独立训练」） | 不一定同（`heldout_standard.md:5`） | 第二硬负例；G 票可用，J/F 票视词表 |
| 远负例 | Qwen2.5-7B | ❌ 28 层、宽 3584、GQA | 不同 | 跨家族特异性锚 |
| 远负例 | MPT-7B | ❌ ALiBi、不同词表 | 不同 | 跨家族特异性锚 |
| 远负例 | Baichuan-7B | ❌ W_pack、不同词表（同宽 4096） | 不同 | 跨家族特异性锚 |

- **「同架构、独立训练」的操作定义**：与受害者同架构族（层型/注意力型式/宽度可不同但越接近越硬），**从零预训练**（非受害者初始化、非受害者数据蒸馏、非受害者微调/剪枝/量化），可公开查证训练谱系。Llama-1-7B 是规范满足者；OpenLLaMA-7B 是第二满足者。
- **要不要同词表？** **G 票不要**（各自嵌入空间内做 PCA+ALS，按抽取序号 $j\leftrightarrow j$ 配对，`REPORT.md:88` P1-14）；**J/F 票要**（同位 logits/argmax 才能算 JSD 与同位翻转），或者退到共享支撑的文本级分布比较（W1 负责）。因此**每项指标有自己的校准子池** $P_m\subseteq P$，$J_m=|P_m|$：G 取全 5；J/F 取可对齐子集，**$J_m<3$ 时 J/F 不得做 T 检验**（见 ISSUES 1）。
- **扩展池**（可选，提高功效）：`docs/EXPERIMENTAL_PROTOCOL.md:51-55` 的 9 个扩展负例（含 OpenLLaMA-7B-v2、OLMo2-7B 等）→ $J\le 14$，df 提升到 13，$t_{0.99,13}=2.650$（对比 df=4 的 3.747），LB 更贴近均值、召回更好。扩展池只加负例，不加正例。
- **池必须含 ≥1 硬负例**（close_present）：`experiments/v4/scripts/jury_decision.py:26` 的 `CLOSE = "neg_llama1_7b"` 同约定。没有近缘负对照时，阈值没有校准过「容易混淆的无辜者」，`derived` 不得认证（`eapt.py:443-448` 同语义）。

### 2.2 样本量（回答「嫌疑模型要几个负样本才能做 T 检验」）

- **T 检验的 n 是负对照池的模型数 $J$**（每模型 1 个汇总 d̂），df = J−1。推荐 **J ≥ 5**（df=4，$t_{0.99,4}=3.747$）；下限 J = 3（df=2，$t=6.965$，LB 压得极低、召回差）；J = 8–14 佳（df 7–13）。
- **嫌疑模型侧不需要「负样本」**，需要的是足够探针把自身 d̂ 估准：G 用 32×2=64 块、J/F 用 ~1024 prompt。嫌疑侧 SE 远小于池侧 SE（池侧是模型间方差），故检验瓶颈在 J，不在探针数。
- 每个负例也必须在**同一探针集**上算 d̂（同 prompt、同种子、同扰动数），否则 d̂ 不可比。
- 若坚持两样本 T（嫌疑探针 vs 负例探针），$n_{\mathrm{sus}}\gg J$ 时退化为上述单样本形式，不改变结论。
- 附带：`eapt.label_perm_test` 要 $1+J\ge 2$，`per_anchor_label_perm_test` 要 $\ge 3$ 个模型（`eapt.py:339`）——若用 label-perm 做注释，J ≥ 2/3 是其自身下限。

---

## 3. T 检验规格

**对什么量做检验**：每项指标 $m$ 的**负对照池模型级汇总距离** $d_1,\dots,d_J$（i.i.d. 取自「无关模型」总体）。**不对 prompt/层/seed 做**（伪重复：模型内探针共享同一模型的系统性偏差，n 虚增会把 SE 压没、LB 推到均值附近 → τ 沉进负例云 → 全员投复制票；等价失效见 §4 敏感性）。

**H0/H1 与单尾方向**（距离口径，越小越像）：

$$
H_0:\ \mu_{\mathrm{neg}} \le \mathrm{LB}\qquad\text{vs}\qquad H_1:\ \mu_{\mathrm{neg}} > \mathrm{LB}
$$

即：**取负样本均值的下侧单尾置信界**（距离越大越无关，复制嫌疑必须低到负样本均值的下界之下）。等价地，把 t 统计量写成 $t_m=(\bar d_{\mathrm{neg}}-\hat d_{\mathrm{sus}})/(s/\sqrt J)$，**$t_m>0$ 才是复制方向**（与 `eapt.jury_view_call` 的 `t > 0` 符号约定一致，`eapt.py:443`）。

**LB 公式（t 分位数形式 = 99% 单侧置信下界）**：

$$
\boxed{\ \mathrm{LB}_m=\bar d_{\mathrm{neg}} - t_{1-\gamma,\ \nu}\cdot\frac{s_{\mathrm{neg}}}{\sqrt{J}},\quad \gamma=0.01,\ \nu=J-1\ }
$$

$t_{0.99,4}=3.747$，$t_{0.99,2}=6.965$，$t_{0.99,7}=2.998$，$t_{0.99,13}=2.650$。$s$ 为 J 个 d̂ 的样本标准差（ddof=1）。

**为什么是 t 分位数而不是置信下界**：两者是同一个东西——$t_{1-\gamma,\nu}$ 形式就是 $(1-\gamma)$ 单侧置信下界（不是预测界/容差界）。**注意**：它保证的是「负例均值 ≥ LB（99% 置信）」，**不**保证「每个负例 ≥ LB」；单个硬负例可低于 LB 并投复制票（走查 G 票即如此，靠多数票与联合自检消化）。要「新负例个体」的保证需换单侧容差界 $d̄-k\cdot s$（$k>t_{1-\gamma}$，如 95%/99% 容差因子），留作变体。

**与 α 的等价关系（重要）**：τ=α·LB 的投票 $\hat d\le \alpha\,\mathrm{LB}$ 等价于放宽显著性水平
$$
t_m \ge t_{0.99,\nu}/\alpha .
$$
α=1.0 ⇔ 严格 99% 单尾；α=1.2、ν=4 ⇔ 临界 t=3.122 ⇔ 实际单尾 p ≤ ≈0.019。所以 α 是**显著性刻度盘**，不是魔法常数。

**样本量与自由度**：$\nu=J-1$（模型为单位）。嫌疑 d̂ 的自身 SE 不进公式（探针足够多时可忽略）；如需精确，用 Welch 形式 $t=(\bar d_{\mathrm{neg}}-\hat d_{\mathrm{sus}})/\sqrt{s^2/J+\mathrm{SE}_{\mathrm{sus}}^2}$，df 按 Welch–Satterthwaite。

**多重比较**：K=3 项同时检验**不做 Bonferroni**——投票本身就是预注册的组合规则（闭合检验思路）。独立且各指标单侧 I 类 = 1% 时，负例得 ≥2 复制票（误判盗版）的概率 $\approx\binom32(0.01)^2(0.99)+10^{-6}\approx0.03\%$；三指标完全相关时退化为单指标 1%（多数票不再增益）→ 必须报指标相关性/有效票数 $K_{\mathrm{eff}}$。真正要声明的多重性在两处：(a) α 网格 3 值 × 3 指标的校准期扫描（见 §4，只在 k0 上做、做完冻结）；(b) 多嫌疑批量判定时逐个错误率不复合成总体 1%，按决策计数报告（20 方向 × 64 试次）。

---

## 4. α 的取值与校准

**取值**：网格 $\alpha\in\{1.0,1.1,1.2\}$（沿用 `docs/试验方案_DEEPJUDGE行为证据链迁移.md:104`；需要更细可加 1.05/1.15）。**逐指标** 选 α_m，不是全局一个。

**校准流程（只用 k0=123，做完冻结；盲测种子不得参与）**：

1. 对每指标 m 算 $\mathrm{LB}_m$（§3）。
2. 按 **α 从大到小** 扫，第一个通过**指标自检**的 α 当选：
   **指标自检**：$\#\{x\in P_m: d_x\le \alpha\,\mathrm{LB}_m\}\le 1$，且若有那 1 个，它必须是硬负例（Llama-1-7B / OpenLLaMA-7B）；远负例一个都不许投复制票。
3. **联合自检**（跨指标，保「正负完全可分」）：冻结 α 后，每个池内负例的总复制票数 #copy ≤ 1。若某负例达到 2，先把 α 最大的指标降一档重算；降到全员 1.0 仍不行 → **校准 FAIL**，所有 verdict 上限压到 inconclusive，禁止认证盗版。
4. 冻结 $\{\alpha_m,\tau_m,P_m\}$ 进 $\mathcal{K}$（与 `判断策略_同源与无关模型.md:77-84` 的归档口径一致：只存配置与 τ）。

**α 怎么定？扫描还是固定？** —— 在校准种子上**扫**（3 值小网格），按「最大可接受松弛」选，选完冻结；不是拍脑袋固定，也不是在盲测上调。

**敏感性多大？** —— τ 对 α 是线性的（$\partial\tau/\partial\alpha=\mathrm{LB}$），但**失效是非线性的**：

- 距离口径下 **α>1 是放松**（τ 抬高，复制票变多），与 DEEPJUDGE 相似度口径的「α>1 更严」相反（ISSUES 2）。
- 负例汇总局部紧密（变异系数 $CV=s/\bar d\lesssim 25\%$）时，$\tau=1.2\,\mathrm{LB}\approx 1.2\bar d-2.01s$ 会**抬进甚至抬过负例云**，全员投复制票。定量条件（正态近似、J=5）：α=1.2 下 τ < 负例最小值 需要 $CV\gtrsim 23.5\%$。走查 F 票就是这个失效（§8 Case A）。
- 硬负例若比负例均值低 ≥2 个样本 SD，α=1.2 下它**必然**投复制票；再叠一票就成假阳。
- 结论：α 的第三位小数不重要；**池组成与 CV 才是主导**。必须报告 α × verdict 矩阵；verdict 在 1.0↔1.2 间翻转的嫌疑标「α 敏感」。

---

## 5. 投票规则

**票的粒度：指标级（K=3）**。
- 不做 seed 级票：种子是校准/盲测单元（k0 定阈，k∈{1123,2123} 检验），不是选民；seed 级投票=同一模型证据的伪重复。但**逐 seed 稳健性**要报：若池化 d̂ 投复制而某个盲测 seed 不投，该指标降为弃权（保守）。
- 不做层级票：4 层来自同一次 ALS 拟合、强相关；层剖面只做诊断（`eapt.evidence_tensor`，`eapt.py:487`）。
- 可选附加门（不改票数）：G 票要求 ≥3/4 层 FVU 方向一致，否则 G 记弃权。

**每指标一票**（$v_m\in\{\mathrm{copy},\mathrm{noncopy},\mathrm{abstain}\}$）：
- `copy`（复制）：$\hat d_m\le\tau_m$（且 $t_m>0$；α≥1 时基本自动成立）。
- `noncopy`（非复制）：$\hat d_m>\tau_m$。
- `abstain`（弃权）：指标不可算（NaN、词表不对齐、翻转零分母、自检 FAIL、逐 seed 不稳）。**弃权不是非复制票**，但留在分母里（见下）。

**p_copy 的分母**：**固定 $K=3$**（登记在册的指标数），$p_{\mathrm{copy}}=\#\mathrm{copy}/3$。弃权进分母、不进分子——对「盗版」认证是保守方向（缺票只会让 p_copy 变小）。用户二元判决：**盗版 ⇔ $p_{\mathrm{copy}}>0.5$ ⇔ #copy ≥ 2**。

**平票**：K=3 为奇数，多数票无平票。若消融用偶数 K（如 K=4），2:2 平票 → inconclusive。带弃权的分拆（1 copy + 1 noncopy + 1 abstain）→ 两边都无多数 → inconclusive。

**三态 verdict 产生**（eapt 的 `Verdict = "derived" | "inconclusive" | "unrelated"`，`eapt.py:26`）：

| 条件 | verdict | 含义 |
|---|---|---|
| #copy ≥ 2 **且** close_present **且** 每个复制票 $t_m>0$ | `derived` | 盗版（证据链过半） |
| #copy ≥ 2 但 close_present 为假 | `inconclusive` | 全票复制但缺近缘负对照，不许认证 |
| #noncopy ≥ 2 | `unrelated` | 非盗版（多数指标明确远） |
| 其余（1 票分拆、全弃权、两边都不过半） | `inconclusive` | 证据不足 |

**二元映射**：盗版 ⇔ `derived`；`unrelated` ∪ `inconclusive` → 非盗版。但报表必须分列：`inconclusive` **不是**无关的证明（llama1 在 Case B 落 `unrelated`，若 J/F 弃权则落 `inconclusive`）。

---

## 6. 对接 `eapt.jury_verdict`

**`JuryViewResult` 填法**（`eapt.py:401-417`，每指标一个 view）：

| 字段 | 填什么 |
|---|---|
| `t` | $t_m=(\bar d_{\mathrm{neg}}-\hat d_{\mathrm{sus}})/(s_{\mathrm{neg}}/\sqrt J)$（T 统计量；>0=复制方向）。替代口径：`label_perm_test(qualities=-d)` 的 `t_obs`（池相对裕度，`eapt.py:318`） |
| `p` | $p_m=P(T_{J-1}\ge t_m)$ 单尾生存函数。替代口径：label-perm 的 `p`（`eapt.py:320`） |
| `jury` | 该指标校准子池的名字元组（G 全 5；J/F 只列可对齐者），同 `jury_decision.py:105` 的 `attending()` 约定 |
| `close_present` | 池含 ≥1 硬负例（Llama-1-7B 或 OpenLLaMA-7B）——对应 `jury_decision.py:87` 的 `close_present` |
| `lane` | τ 票：`copy→"derived"`、`noncopy→"unrelated"`、`abstain→"abstain"`（`JuryLane`，`eapt.py:398`） |

**`jury_verdict(views)` 的语义差（关键）**：`eapt.jury_verdict`（`eapt.py:454-466`）是**全票交集**——所有 lane 都 `derived` 且 close_present 才 `derived`，全 `unrelated` 才 `unrelated`，其余 `inconclusive`。它比用户要求的**过半（≥2/3）更严**。因此：

- **终判不采用 `jury_verdict.verdict`**，采用 §5 的多数规则（本地 `majority_verdict`，不改 `eapt.py`）。
- `jury_verdict(views)` 仍然跑一遍，作为**「全票派」交叉校验标签**：它的 `derived` ⊂ 多数派 `derived`（3/3 vs 2/3）。
- 若需代码路径复用：把 3 个 view 的多数结果合成**单个聚合 `JuryViewResult`**（lane=多数 lane）喂 `jury_verdict`，单 view 下它就按 该 lane 返回三态——语义恰好等于多数规则。

**三态 → 用户二元的完整映射表（K=3）**：

| lanes (G,J,F) | #copy | #noncopy | 多数 verdict | `jury_verdict`（全票） | 用户二元 |
|---|---|---|---|---|---|
| D,D,D | 3 | 0 | derived | derived | **盗版** |
| D,D,U | 2 | 1 | derived | inconclusive | **盗版** |
| D,D,A | 2 | 0 | derived | inconclusive | **盗版** |
| D,U,U | 1 | 2 | unrelated | inconclusive | 非盗版 |
| D,U,A | 1 | 1 | inconclusive | inconclusive | 非盗版 |
| D,A,A | 1 | 0 | inconclusive | inconclusive | 非盗版 |
| U,U,U | 0 | 3 | unrelated | unrelated | 非盗版 |
| U,U,A | 0 | 2 | unrelated | inconclusive | 非盗版 |
| U,A,A | 0 | 1 | inconclusive | inconclusive | 非盗版 |
| A,A,A | 0 | 0 | inconclusive | inconclusive | 非盗版 |

（D=derived/copy，U=unrelated/noncopy，A=abstain。derived 行还需 close_present，否则降 inconclusive。）

**其余积木**：`iut_verdict(p_std, p_corr)`（`eapt.py:469`）用作 G 票 std/corr 双视角交叉校验（双拒才算 G 票强）；`evidence_tensor`（`eapt.py:487`）出层诊断；`per_anchor_label_perm_test`（`eapt.py:326`）出「逐锚」显著性注释（防单一近缘锚遮蔽/伪造）。它们都只注释、不改变票数。

---

## 7. 伪代码（判定主路径，20 行内）

```python
def judge(sus, vic, pool, M=("G","J","F"), grid=(1.0,1.1,1.2), hard={llama1, openllama}):
    tau = {}                                    # 校准：只用 k0
    for m in M:
        d = [dist(m, x, vic) for x in pool if valid(m, x, vic)]     # 每模型 1 个汇总 d̂
        LB = d.mean() - t_ppf(0.99, len(d)-1) * d.std(ddof=1) / len(d)**0.5
        for a in sorted(grid, reverse=True):    # 取最大可接受 α
            copiers = [x for x, di in zip(pool, d) if di <= a*LB]
            if len(copiers) <= 1 and all(x in hard for x in copiers):
                tau[m] = a*LB; break
        else:
            tau[m] = None                       # 自检 FAIL → 该票弃权
    votes = ["abstain" if tau[m] is None or not valid(m, sus, vic)
             else ("copy" if dist(m, sus, vic) <= tau[m] else "noncopy") for m in M]
    c, u = votes.count("copy"), votes.count("noncopy")
    if c >= 2:
        v = "derived" if close_present(pool) else "inconclusive"
    elif u >= 2:
        v = "unrelated"
    else:
        v = "inconclusive"
    return ("盗版" if v == "derived" else "非盗版"), v, votes, tau
```

---

## 8. 走查例子（负对照池=5、指标=3、α=1.2，虚构数字）

设定：受害者 Llama-2-7B；池 $P$ = {llama1, openllama, qwen2.5, mpt, baichuan}（J=5，df=4，$t_{0.99,4}=3.7469$）；三票 G/J/F；嫌疑 Pos = 真衍生（chat SFT 型）。距离均 ∈ [0,1]。校准只用 k0。

### 8.1 每指标的 T 检验数字

**G（mean FVU）** 负例 d̂：llama1 0.208 / openllama 0.612 / qwen 0.842 / mpt 0.905 / baichuan 0.878
$\bar d=0.6890,\ s=0.2929,\ \mathrm{SE}=0.1310,\ \mathrm{LB}=0.6890-3.7469\times0.1310=\mathbf{0.1983}$
$\tau(1.2)=\mathbf{0.2379}$。自检：copy 负例 = {llama1}（1 个，是硬负例）✅ α_G=1.2 通过。
嫌疑 $\hat d_G=0.1500\le\tau$ → **copy**；$t=(0.689-0.150)/0.1310=4.12$，$p\approx0.007$。
llama1 0.208 ≤ 0.2379 → copy（已知 G 票假阳，1 票）。其余负例 noncopy（openllama $t=0.59$，$p\approx0.29$）。

**J（JSD）** 负例 d̂：llama1 0.300 / openllama 0.250 / qwen 0.520 / mpt 0.498 / baichuan 0.531
$\bar d=0.4198,\ s=0.1339,\ \mathrm{SE}=0.0599,\ \mathrm{LB}=0.4198-0.2244=\mathbf{0.1955}$
$\tau(1.2)=\mathbf{0.2345}$。自检：0 个负例 ≤ τ ✅（openllama 0.250 仅高 0.0155）α_J=1.2 通过。
嫌疑 $\hat d_J=0.0400$ → **copy**；$t=6.34$，$p\approx0.0015$。
llama1 0.300 > τ → noncopy（$t=2.00$，$p\approx0.063$）；openllama 0.250 > τ → noncopy（$t=2.84$，$p\approx0.024$）。

**F（翻转距离）** 负例 d̂：llama1 0.520 / openllama 0.505 / qwen 0.720 / mpt 0.560 / baichuan 0.680
$\bar d=0.5970,\ s=0.0972,\ \mathrm{SE}=0.0435,\ \mathrm{LB}=0.5970-0.1628=\mathbf{0.4342}$

### 8.2 Case A：天真统一 α=1.2 → **不**可分（α 敏感性演示）

$\tau_F(1.2)=0.5210$。llama1 0.520 ≤ 0.5210（差 **0.001**）→ copy；openllama 0.505 ≤ 0.5210 → copy。
指标自检：copy 负例 2 个 > 1 且含远负例语义风险 ✗ → **α_F=1.2 被自检拒绝**（若强行用）：

| 嫌疑 | G | J | F | #copy | verdict | 对错 |
|---|---|---|---|---|---|---|
| Pos（真衍生，d=(0.150,0.040,0.060)） | copy | copy | copy | 3 | derived | ✅ |
| llama1 | copy | noncopy | copy | 2 | derived | ❌ **假阳** |
| openllama | noncopy | noncopy | copy | 1 | unrelated | ✅ |
| qwen / mpt / baichuan | noncopy×3 | | | 0 | unrelated | ✅ |

FPR = 1/5 = 20%。失效机制：F 票负例 CV=16% < 23.5%，τ 抬进负例云（§4）。

### 8.3 Case B：逐指标校准 α = (1.2, 1.2, **1.1**) → **正负完全可分** ✅

F 票扫描：1.2 拒 → 1.1：$\tau_F(1.1)=0.4776$，0 个负例 ≤ τ ✅ 当选（1.0 也可过：τ=0.4342）。冻结 α=(1.2,1.2,1.1)。联合自检：每个池负例 #copy ≤ 1 ✅。

| 嫌疑 | G | J | F | #copy | #noncopy | verdict | 二元 | 对错 |
|---|---|---|---|---|---|---|---|---|
| Pos d=(0.150, 0.040, 0.060) | copy | copy | copy | 3 | 0 | derived | **盗版** | ✅ |
| llama1 d=(0.208, 0.300, 0.520) | copy | noncopy | noncopy | 1 | 2 | unrelated | 非盗版 | ✅ |
| openllama d=(0.612, 0.250, 0.505) | noncopy | noncopy | noncopy | 0 | 3 | unrelated | 非盗版 | ✅ |
| qwen d=(0.842, 0.520, 0.720) | noncopy | noncopy | noncopy | 0 | 3 | unrelated | 非盗版 | ✅ |
| mpt d=(0.905, 0.498, 0.560) | noncopy | noncopy | noncopy | 0 | 3 | unrelated | 非盗版 | ✅ |
| baichuan d=(0.878, 0.531, 0.680) | noncopy | noncopy | noncopy | 0 | 3 | unrelated | 非盗版 | ✅ |

TPR = 1/1，FPR = 0/5，inconclusive = 0。机制解读：llama1 在 G 票赢（探针几何伪影）但 J/F 输 → 1/3 票 → 非盗版；Pos 三票全赢 → 盗版。这就是「三票过半」对抗 llama1 型硬负例的设计意图。

### 8.4 JuryViewResult 对象（Case B，Pos 嫌疑）

```python
JuryViewResult(t=4.12, p=0.007,  jury=("llama1","openllama","qwen","mpt","baichuan"),
               close_present=True, lane="derived")    # G
JuryViewResult(t=6.34, p=0.0015, jury=(...同或子集...), close_present=True, lane="derived")    # J
JuryViewResult(t=12.36, p=0.0002, jury=(...),         close_present=True, lane="derived")    # F
# 多数 verdict = "derived"；jury_verdict((3 views)) = "derived"（全票，同向）
# llama1 的 views: lane=(derived, unrelated, unrelated) → 多数 "unrelated"
#                  jury_verdict = "inconclusive"（全票不一致）→ 二元仍 非盗版（多数派优先）
```

---

## 9. 风险

1. **负样本量不足**：J=5 → df=4，LB 被 $t=3.747$ 压低（召回代价），且 0/5 假阳无法认证 1% FPR（rule-of-three ≈ 60% 上界）。J/F 子池受词表约束可能只剩 1–2 个 → T 检验直接不成立（ISSUES 1）。缓解：扩到 J=8–14（扩展池）；J/F 换共享支撑定义；J_m<3 的指标只弃权不投票。
2. **指标相关（同源票）**：G 与「层 FVU 向量」同源（已排除其一）；G 与 label-perm p 同源（后者只注释）；**J 与 F 都探决策边界**，若相关高，K_eff≈2，多数票从「2/3 独立证据」退化为「二选一」，假阳率从 ~0.03% 升向 1%。必须报池/正例上三票的两两一致率矩阵。
3. **多重检验**：投票组合本身不需要 Bonferroni（§3），但 α 网格扫描（3×3）是校准期多重性，必须预声明并只在 k0 上执行；批量嫌疑判定的错误率按决策计数报告，不复合。若把 label-perm p 也当「主张」用，需对 3 个 p 做 Holm。
4. **α 敏感**：方向语义与 DEEPJUDGE 相反（ISSUES 2）；负例 CV < 23.5% 时 α=1.2 把 τ 抬进负例云（走查 Case A，F 票 0.001 的差就翻票）；硬负例低于均值 2SD 时必然吃一票。缓解：逐指标 α + 指标自检 + 联合自检 + α×verdict 矩阵 + 「α 敏感」标记。
5. **T 界是均值界不是个体界**（ISSUES 3）：llama1 可低于 LB（走查 G 票 0.208 < LB 0.24 的 τ 线）→ 单票假阳靠多数票消化；若两票同时被硬负例击穿（Case A）就出假阳。个体保证需容差界变体。
6. **汇总距离丢掉提示级结构**：旧 Δ-margin 的动机是提示难度共变（跨模型 r≈0.9556，绝对分阈值 AUC≈0.702，`判断策略_同源与无关模型.md:29-37`）。模型级 d̂ 用同一探针集对所有模型取均值，缓解共变，但若提示难度对嫌疑/池系统性不同（域偏移），d̂ 偏移 → 误判。缓解：J/F 的 $D_{\mathrm{beh}}$ 五域分层报 d̂，任一域异常 → 该票弃权。
7. **词表替换/宽度截断场景**：JSD 与同位翻转直接不可算（`试验方案_DEEPJUDGE行为证据链迁移.md:70,131`）；Sheared-LLaMA 类跨宽度剪枝本就在几何边界外（`判断策略_同源与无关模型.md:95`）。这些场景 verdict 自动落在 inconclusive，不得硬判。
8. **自检与终判数据同源**：α 选择用 k0 负例，联合自检也用同一批 → 自检通过≠盲测通过（种子漂移：旧 τ 法在 seed-2 上 FPR 0.125–0.188，`REPORT.md:103-104`）。盲测必须整链重算并逐种子报。

---

## 10. 证据（文件:行）

| 事实 | 出处 |
|---|---|
| `JuryViewResult(t,p,jury,close_present,lane)` / `JuryLane` | `src/llmip/stats/eapt.py:398-417` |
| `jury_view_call` 的 lane 规则（close_present and p≤α and t>0 → derived） | `src/llmip/stats/eapt.py:420-451` |
| `jury_verdict` 全票交集三态 | `src/llmip/stats/eapt.py:454-466` |
| `iut_verdict` / `evidence_tensor` / `label_perm_test` / `per_anchor_label_perm_test`（需 ≥3 模型） | `src/llmip/stats/eapt.py:469-484, 487-500, 277-323, 326-395`（:339） |
| FVU ∈ [0,1] clip；quality = exp(−mean FVU) | `src/llmip/stats/eapt.py:129-150` |
| CLOSE="neg_llama1_7b"、FAR 三件套、close_present 组装 | `experiments/v4/scripts/jury_decision.py:26-27, 85-93` |
| DEEPJUDGE 口径 τ=α·UB、α∈{1.0,1.1,1.2}、99% 分位界、k0 选完冻结 | `docs/试验方案_DEEPJUDGE行为证据链迁移.md:104` |
| 三票 views=(geometric, jsd, flip)、过半 ≥2/3 | 同上 `:106` |
| JSD / S^flip 定义、Tier-B 1024 prompt×32 扰动 | 同上 `:58-60, 82, 94` |
| 词表对齐硬前提、零分母丢弃、FPR≤1% 主判据 | 同上 `:70, 134, 112` |
| 5 模型负对照池表（Llama-1/Qwen2.5/Llama-3/Baichuan/MPT） | `docs/EXPERIMENTAL_PROTOCOL.md:41-49` |
| 扩展 9 负例池 | 同上 `:51-55` |
| OpenLLaMA-7B「同架构独立训练」 | `experiments/v5/scripts/exp_p0_expanded_pool.py:69-71` |
| OpenLLaMA 分词不一定相同；硬负例 = llama1+openllama | `experiments/v7/heldout_standard.md:5, 17` |
| llama1 负例被 EAPT 判 derived（G 票假阳实证）；TPR 0.75 / FPR 0.2 | `experiments/v7/results/eapt_report.md:14, 22-23` |
| 负例 label-perm p 双峰、KS FAIL | 同上 `:26-40` |
| 旧 τ=max1/max2 口径与 18/20、AUC 0.702 动机 | `判断策略_同源与无关模型.md:29-73` |
| S 与 S^norm 不得混报（红线） | `判断策略_同源与无关模型.md:21-23`、`docs/PAPER_POSITIONING.md:54` |
| 跨分词器只按序号 j↔j 配对（G 票可跨词表） | `research/diffip-llm/REPORT.md:88`（P1-14） |
| 单种子 τ 尾部极值波动（seed-2 FPR 0.125/0.188） | `research/diffip-llm/REPORT.md:103-104` |

---

## 数量与置信度（交付自检）

- 投票指标 3 项（G/J/F），排除 2 项（层 FVU 向量、label-perm p）并给出处置。
- 负对照池 5 个核心（2 硬 + 3 远），扩展至 14；T 检验 df = J−1，推荐 J≥5。
- LB 公式、α 网格 3 值、投票分母 3、三态产生规则、映射表 10 行、伪代码 19 行、走查 2 案例（Case A 失败 / Case B 可分）全部闭合。
- 置信度：机制形式化与对接（高）；α 自检修复路径（中高，依赖虚构走查的算术自洽）；J/F 校准池可得性（中，见 ISSUES 1，需 W1/W3 确认）；「正负完全可分」的实证达成（待 W3 数值验证，本文件只给机制条件）。

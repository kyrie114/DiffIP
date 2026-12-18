# DiffIP-LLM（现名 PertGeo）检测方案与 EAPT 判定方法说明

_2026-12-11 · 代码与实验现状的本地总说明。机器可读的验证表见 `llm_migration_v7/results/eapt_report.md`。_

---

## 一、问题与目标

**问题**：给定受害基座模型 M 和一个嫌疑模型，判定嫌疑模型是不是从 M 衍生出来的（微调、续训、剪枝、蒸馏、换皮重参数化），同时不冤枉独立训练的无关模型。

**目标**：判定层不要"手调阈值"——阈值来源必须可辩护。最终形态是统计检验式判决书：**p 值（巧合概率）+ Z 分数（偏离零分布多少个标准差）+ 效应量（高出多少）**，不设任何经验常数。

---

## 二、检测原理（打分层）

1. **配对微扰探针**。对每个提示词，构造 128 个输入样本：1 个干净样本 + 127 个微扰样本（在词向量上叠加 σ=2e-3 的高斯噪声，噪声由固定种子生成，喂给双方模型的 `inputs_embeds`，绕过嵌入表）。同一批噪声喂给 M 和嫌疑模型——**配对**是信号来源。
2. **取证层**。取均匀分布在深度上的 4 个解码层（even4 = [0,10,21,31]），每层把 128 个样本的隐状态均值池化，做 PCA 投影到 d=8 维（32 KB float64/探针）。
3. **对齐**。ALS Procrustes 回归（正交旋转 ∘ 逐维缩放）把嫌疑侧隐空间映射到受害侧，**吸收重参数化对称性**（旋转、通道缩放、RMSNorm 补偿等换皮手段不影响结果）。
4. **打分**。每层算 FVU（残差方差占比，0=完全对齐），聚合 `q = exp(−mean FVU)` ∈ [0,1]。探测模式两种：`brd`（整句一个扰动系数）、`tok`（逐 token 系数）；锚定词两种：`raw`、`white`（白化）；强度 σ_rel ∈ {0.02, 0.05, 0.10} → 共 5 个配置。

**实测分数地形**（brd_raw_0.05，对 Llama-2-7B）：真衍生 0.79–0.89；无关模型 0.38（llama3）～0.81（**llama1，硬负例**）；打乱配对的地板 ≈0.374。

---

## 三、判定方法演进（来龙去脉）

### 3.1 旧方案：τ 阈值（为什么"丑"）

相似度对无关参照模型做差得裕度 Δ，阈值 τ = 校准模型裕度的最大值 +0.002 缓冲。问题：τ 凭什么是 max 不是分位数？0.002 缓冲从哪来？巧合怎么排除？——阈值是经验值，法律级陈述站不住。

### 3.2 EAPT v1：行对应置换（已作废，勿复用）

最初的假设："把 128 个样本的配对打乱，得到'无关'的零分布"。**实验证伪**：因为双方收到同一批噪声 ε_j，任意两个模型的配对响应天然相关——无关对（llama1×llama2）打分 0.857、z≈200σ，和真衍生一样"显著"。行置换只能回答"配对信号是否存在"（探针体检用），不能回答"是否有衍生关系"。该机制保留为 **G4 探针有效性诊断**（零分布均值须贴 0.374 地板）。

### 3.3 EAPT v2：标签可交换置换（现行方案）

**核心思想**：不拿"打乱配对"当对照，拿**一组已知无关的模型当陪审团**，检验嫌疑模型是否明显高出一截。

- **证据量**（保守裕度）：δ = q(嫌疑, victim) − max_k q(陪审团_k, victim)，逐 (提示词, 种子) 块保留。
- **H0（无关）**：嫌疑模型只是陪审团里普通一员 → 各模型**标签在块内可交换**。
- **置换检验**：每块内随机重排 {嫌疑 ∪ 陪审团} 的标签（B=999），重算全局统计量 T = mean δ。p = (1+#{T_置换 ≥ T_观测})/(1+B)——精确、无分布假设。
- **判决规则**：`derived ⟺ 双视角(std/corr)都 p ≤ 0.01 且 效应量 > 0`。p 值只说明"高于池内平均成员"，**效应量符号**才回答"是否超过所有已知无关"（所有权主张）；单视角拒绝 → `inconclusive`。
- **稳健变体**：逐锚定置换 + Fisher 合并（对齐 v5 多方向协议），能救 M2 这类"低于最像的无关、但高于弱锚"的硬正例。
- **辅助输出**：置换 Z 分数、效应量、层裕度剖面（衍生信号随深度递增）、行置换体检、旧 τ 法 20 方向对照列。

**方法定位**（vs 五篇文献）：EasyDetector 靠准确率断层、REEF/AttnPrint 靠固定相关阈值、AWM 靠权重高斯背景、DistillTrace 靠输出偏好 Wilcoxon；EAPT 是**隐藏态裕度上的精确随机化检验 + 双视角交并门 + 效应量门**，无调参常数（α=0.01 为统计惯例）。

---

## 四、实验与结果

**设置**：5 探测配置 × 9 对模型（4 真衍生 + 5 无关/交叉对），32 提示 × 3 种子 × 4 层 × N=128，B=999，victim = Llama-2-7B。陪审团 = {llama1, qwen2.5, llama3, mpt}（M9 internlm2 除外，见 §5）。

**判决结果**（strict 规则，五配置汇总）：

| 嫌疑 | 性质 | 五配置判定 | 说明 |
|---|---|---|---|
| M1_chat (SFT) | 真衍生 | **derived 5/5** | 效应量 +0.04～+0.26 |
| M3_codellama (CPT) | 真衍生 | **derived 5/5** | +0.02～+0.12 |
| M4_sheared (剪枝跨宽) | 真衍生 | **derived 5/5** | +0.02～+0.20 |
| M2_chinese (CPT) | 真衍生 | inconclusive 4/5 | 分数 0.790 **低于** llama1 的 0.812，证据不足只报存疑；仅 tok 配置抓到 |
| M5_llama1 | 无关 | **derived 5/5（误报）** | 与 llama2 亲缘过近，硬负例 |
| M6_qwen2.5 / M7_llama3 / M8_mpt | 无关 | unrelated | 干净放行 |
| M5 vs M6 交叉 | 无关 | 抖动 | 效应量 ±0.001 噪声级，符号门在零附近翻转 |

**汇总**：抓取率 75%（tok 配置 100%），误报率 20–40%（均源自 llama1 及其零效应交叉对）。与旧 τ 法对照：τ 法在方向 (R=M5,C=M6) 把 llama1 自己误判 derived、在方向 (R=M6,C=M5) 因 τ=+0.48 全灭——EAPT 对照列胜出且结论自洽。

**工件**：`llm_migration_v7/results/eapt_<variant>.json`（全量数值）、`eapt_report.md`（验证表）、`results/blocks/`（证据张量）、`eapt_selftest.py`（6 项断言全绿）。

---

## 五、已知边界与未决问题

1. **llama1 硬负例**：探测相似度 0.81 超过多数真衍生；llama3 入池无效（其探测分仅 0.38，tokenizer 大改后离 llama2 意外地远）。压掉它需要池内再加 llama2 同族近亲，或接受"近亲误报"为论文的诚实边界（原 v5 论文亦单列 Llama-1 FPR 列）。
2. **M2_chinese 硬正例**：分数低于 llama1 → 判决只能"存疑"。tok 探测模式是唯一抓到它的配置（效应量 +0.136）——**探测模式是硬正例的功效旋钮**。
3. **M9 internlm2 提取失败**：transformers 5.20 / torch 2.14 / bf16 下前向约 L19 起确定性 NaN（与掩码、SDPA 内核无关，属自定义建模兼容问题）。三条出路待拍板：放弃（当前方案，4 人陪审团已可用）/ 旧版 transformers 4.x 提取 / fp32 硬跑。
4. **近零效应量抖动**：M5×M6 交叉对效应量 ±0.001，符号门在噪声里翻转；后续可加最小效应量下限（如要求效应 > 0.005）或报告不确定区间。
5. **操作纪律**（已发生过事故）：只用 `diffip-llm` 环境（comfy 为个人环境禁入）；`/data` 下特征/分数缓存与既有结果 JSON 不得擅自覆盖删除；长任务用 `setsid nohup … & disown` 启动；BLAS 线程 pin 1（否则 SVD 慢 30 倍）。

---

## 六、代码与复现入口

| 文件 | 用途 |
|---|---|
| `diffip/eapt.py` | 统计原语：`label_perm_test`、`per_anchor_label_perm_test`、`perm_test_block`（体检）、`iut_verdict` |
| `llm_migration_v7/eapt_eval.py` | 实验驱动（`--variant --B --prompts --seeds --save-blocks`） |
| `llm_migration_v7/eapt_selftest.py` | 自测（置换等价 / v6 分数回归 / GL 陷阱 / 体检 / 两代置换检验） |
| `llm_migration_v7/extract_missing.py` | 特征提取（调 v6 冻结管线，只提缺的 key，不碰 v6 结果快照） |
| `llm_migration_v7/report.py` | 验证报告生成 |

```bash
# 全量单配置（CPU，~14 分钟）
python llm_migration_v7/eapt_eval.py --variant brd_raw_0.05 --B 999 --save-blocks
python llm_migration_v7/report.py llm_migration_v7/results/eapt_*.json

# 特征提取（GPU，diffip-llm 环境）
DIFFIP_MODELS_DIR=/data/luo_lixuan/llms CUDA_VISIBLE_DEVICES=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/lushunxin/miniconda3/envs/diffip-llm/bin/python llm_migration_v7/extract_missing.py --chunk 8
```

---

## 七、并行线程与后续计划

今日其他会话在攻同一判定问题，产物未汇总：`jury_decision.py`/`jury_cached_s.py`（jury 规则）、`ceiling_test.py`/`ceiling_pool.py`（close-ceiling，以 llama1 为天花板直击误报）、`exp_usable_pool.py`（预注册规则扫全量无关池）。**下一步**：合并五配置验证报告与 close-ceiling/jury 结果，四线程归一成一条最终判决规则，再考虑 git 提交与论文 §III-C 改写（Stage C，改写会再生 `check_paper_chapter.py` 校验数字）。

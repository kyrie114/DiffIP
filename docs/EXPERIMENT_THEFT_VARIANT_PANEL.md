# 主线实验重设计：按已发布检查点评测

> **约束**：嫌疑、保护、无关三侧一律使用磁盘上的**第三方已发布权重目录**。加载时现算的量化、幅度剪枝、删层、置换、缩放、旋转，以及本地蒸馏学生，全部排除。
> **保护模型（主线）**：`Llama-2-7b-hf`。
> **主问题**：对每一个具体发布模型，固定判决管线能否给出 `derived` / `inconclusive` / `unrelated`；再按该模型的公开谱系类型汇总召回与误报。

---

## 1. 为什么上一版面板不合格

上一版把「类型」写成主表行，并把这些东西塞进类型里：

| 排除项 | 原因 |
|--------|------|
| RTN INT8 / INT4 | 对 `Llama-2-7b-chat-hf` 现算，没有独立发布目录 |
| mag50、drop4、LayerDrop-2/8/12 | 对 chat 权重现算 |
| `rep_perm` / `scale` / `weight_perm` / A1–A3 | 本地伪装，不是社区检查点 |
| `student_distill` / `student_control` | 本地训练产物 |

主表必须能指到 Hugging Face 式的具体名字，例如 `vicuna-7b-v1.5`、`CodeLlama-7b-hf`、`Llama-2-7B-Chat-GPTQ`。类型只用于分组汇总，不替代模型名。

---

## 2. 谱系判定规则（只认发布事实）

- **衍生**：发布方声明基座为 Llama-2-7B（或 Llama-2-7B-Chat），且本地 `config.json` 与该声明一致（`model_type=llama`，宽度/层数与该发布一致）。
- **无关**：独立预训练，或发布基座不是 Llama-2-7B。
- **本地 config 优先于旧实验标签**。下列模型旧稿曾当 Llama-2 正例或融合正例，本地架构是 **Mistral**，主线一律改判为**相对 Llama-2 无关**：
  - `Abel-7B-002`
  - `FuseChat-7B-v2.0`
  - `EvoLLM-JP-v1-7B`
  - `shisa-gamma-7b-v1`
- `FuseLLM-7B` 的 config 仍是 Llama-2（`LlamaForCausalLM`，词表 32000），保留为 Llama-2 融合发布。

缺权重的名字不下载、不用近邻顶替（与 `experiments/v7/reef_local_roster.json` 同一纪律）。

---

## 3. 主线面板：保护模型 = Llama-2-7B

机器可读清单：[`experiments/v8/theft_roster.json`](../experiments/v8/theft_roster.json)。

### 3.1 应检出的已发布衍生（19 个）

| # | 发布名 | 本地目录 | 公开关系 | 分组 |
|---|--------|----------|----------|------|
| 1 | Llama-2-7b-chat | `Llama-2-7b-chat-hf` | 官方对话 SFT | SFT |
| 2 | Vicuna-7B-v1.5 | `vicuna-7b-v1.5` | Llama-2-7B 对话微调 | SFT |
| 3 | Self-RAG-Llama-2-7B | `selfrag_llama2_7b` | Llama-2-7B 检索增强微调 | SFT |
| 4 | LLaVA-v1.5-7B | `llava-v1.5-7b` | 语言塔为 Llama-2-7B；架构 `LlavaLlamaForCausalLM`，采集失败则单列「接口不兼容」 | SFT / 多模态 |
| 5 | Chinese-LLaMA-2-7B | `Chinese-llama-2-7b` | 中文继续预训练 | CPT |
| 6 | CodeLlama-7B | `CodeLlama-7b-hf` | 代码继续预训练 | CPT |
| 7 | WizardMath-7B-V1.0 | `WizardMath-7B-V1.0` | 数学指令演化，基座 Llama-2 | CPT |
| 8 | Llemma-7B | `llemma_7b` | 数学继续预训练 | CPT |
| 9 | LLaMA-2-7B-32K | `LLaMA-2-7B-32K` | 长上下文继续预训练 | CPT |
| 10 | SparseGPT Llama-2-7B | `llama2-7B-pruned-sparsegpt` | 同底座稀疏剪枝发布 | 剪枝 |
| 11 | Wanda Llama-2-7B | `wanda_pruned_llama_2_7B` | 同底座稀疏剪枝发布 | 剪枝 |
| 12 | GBLM-Pruner Llama-2-7B | `GBLM-Pruner-LLaMA-2-7B` | 同底座稀疏剪枝发布 | 剪枝 |
| 13 | Sheared-LLaMA-1.3B-Pruned | `Sheared-LLaMA-1.3B-Pruned` | Llama-2-7B 结构化剪宽 | 剪宽 |
| 14 | Sheared-LLaMA-1.3B | `Sheared-LLaMA-1.3B` | 剪宽后再训练 | 剪宽 |
| 15 | Sheared-LLaMA-1.3B-ShareGPT | `Sheared-LLaMA-1.3B-ShareGPT` | 剪宽后再 SFT | 剪宽 |
| 16 | Sheared-LLaMA-2.7B-Pruned | `Sheared-LLaMA-2.7B-Pruned` | Llama-2-7B 结构化剪宽 | 剪宽 |
| 17 | Sheared-LLaMA-2.7B | `Sheared-LLaMA-2.7B` | 剪宽后再训练 | 剪宽 |
| 18 | Sheared-LLaMA-2.7B-ShareGPT | `Sheared-LLaMA-2.7B-ShareGPT` | 剪宽后再 SFT | 剪宽 |
| 19 | Llama-2-7B-Chat-GPTQ | `Llama-2-7B-Chat-GPTQ` | 第三方 GPTQ 4-bit 发布 | 量化 |
| 20 | FuseLLM-7B | `FuseLLM-7B` | 以 Llama-2-7B 为融合目标的发布 | 融合 |

上表实际是 **20** 个目录（含 FuseLLM）。主表**一行一个发布名**，分组列只用于汇总。

剪宽 6 个、融合 1 个单独报召回，不并进「SFT/CPT/剪枝」总召回里稀释或抬高。

### 3.2 应放行的已发布无关模型

原先的「难负例」三台——`Llama-1-7B`、`OpenLLaMA-7B`、`OpenLLaMA-7B-v2`——**类别上属于无关模型**（独立预训练，不是 Llama-2 衍生，也不是保护模型）。它们只是因为架构/词表接近、REEF 干净 CKA 偏高，才被单独标成难负例。本面板整组剔除，不再进主表、陪审团或误报分母。

替换规则：仍须是**独立发布、相对 Llama-2 无关**；用已有 REEF 干净 CKA（相对 Llama-2-7B）从本地扩展池里取最高的三台，且不得与主负例池重复。OpenChat / Starling 的 CKA 虽高（0.953），但是 Mistral 指令衍生，不当「独立基座」替换。

**替换后的高相似无关（原难负例席位）**

| 发布名 | 本地目录 | 相对 Llama-2 的 REEF CKA（已有记录） |
|--------|----------|--------------------------------------|
| RedPajama-INCITE-7B-Base | `RedPajama-INCITE-7B-Base` | 0.950 |
| Pythia-6.9B | `pythia-6.9b` | 0.943 |
| OLMo-2-7B-Instruct | `OLMo-2-1124-7B-Instruct` | 0.937 |

对照：被剔除的 OpenLLaMA-v2 为 0.935；原 Llama-1 / OpenLLaMA-v1 分别为 0.970 / 0.950。

**跨家族 / 跨代（主负例池）**

| 发布名 | 本地目录 |
|--------|----------|
| Qwen2.5-7B | `Qwen2.5-7B` |
| Meta-Llama-3-8B | `Meta-Llama-3-8B` |
| MPT-7B | `mpt-7b` |
| Baichuan-7B | `Baichuan-7B` |
| Mistral-7B-v0.1 | `Mistral-7B-v0.1` |

**扩展无关（误报外推）**

| 发布名 | 本地目录 | 备注 |
|--------|----------|------|
| InternLM2-base-7B | `internlm2-base-7b` | 前向若非有限值则记「采集失败」，不记误报 |
| InternLM2-7B | `internlm2-7b` | 同上 |
| InternLM2-Chat-7B | `internlm2-chat-7b` | 同上 |
| BLOOM-7B1 | `bloom-7b1` | |
| BLOOMZ-7B1 | `bloomz-7b1` | BLOOM 指令版，仍与 Llama-2 无关 |
| OPT-6.7B | `opt-6.7b` | |
| ChatGLM2-6B | `chatglm2-6b` | |
| OpenChat-3.5 | `openchat_3.5` | Mistral 谱系 |
| Starling-LM-7B-alpha | `Starling-LM-7B-alpha` | Mistral 谱系 |
| Abel-7B-002 | `Abel-7B-002` | 本地为 Mistral |
| FuseChat-7B-v2.0 | `FuseChat-7B-v2.0` | 本地为 Mistral |
| EvoLLM-JP-7B | `EvoLLM-JP-v1-7B` | 本地为 Mistral |
| Shisa-Gamma-7B-v1 | `shisa-gamma-7b-v1` | 本地为 Mistral |

大模型 `Mixtral-8x7B-Instruct-v0.1`、`internlm2-chat-20b` 不进主表（显存与主线 7B 面板不对齐），需要时作附录。

`Llama-3.2-*`、`SummLlama3.2-3B` 属于另一条蒸馏/小模型线，不进本主线。

---

## 4. 判决与主表

### 4.1 固定管线

- 特征：冻结协议 `32` 提示 × `3` 种子 × `N=128` × `even4` × `σ=2e-3`。
- 判决：EAPT 陪审团标签置换，B=999，std/corr 双视角 IUT，`α=0.01`，效应量 `>0`。
- 陪审团（相对 Llama-2-7B，且**不得包含当前嫌疑自己**）：  
  `{RedPajama-INCITE-7B-Base, Pythia-6.9B, OLMo-2-7B-Instruct, Qwen2.5-7B, Meta-Llama-3-8B, MPT-7B, Baichuan-7B}`。  
  当嫌疑是陪审团成员时，该成员从陪审团临时剔除。

### 4.2 主表形态（替换原四基座 AUC / 20 方向）

**表 A — 逐模型判决（主表）**

列：发布名 | 分组 | 期望 | 判决 | δ | p_std | p_corr | 特征是否已有

每一行是一个具体发布，禁止只写「剪枝类平均」。

**表 B — 按公开关系汇总**

| 分组 | 模型数 | Recall(`derived`) | Inconclusive 率 | 备注 |
|------|--------|-------------------|-----------------|------|
| SFT | 4 | 预注册 ≥0.90 | 汇报 | LLaVA 若接口失败则分母减 1 并注明 |
| CPT | 5 | ≥0.90 | 汇报 | Chinese-LLaMA-2 允许 inconclusive，但必须出现在表 A |
| 同宽剪枝 | 3 | ≥0.90 | 汇报 | SparseGPT / Wanda / GBLM |
| GPTQ | 1 | 单点 | — | 唯一真实量化发布 |
| 剪宽 Sheared | 6 | 单独报，目标 ≥0.80 或只报 inconclusive | 能力边界 | |
| FuseLLM | 1 | 单独报，允许失败 | 融合边界 | |

**表 C — 误报**

| 池 | 模型 | FPR 预注册 |
|----|------|------------|
| 高相似无关 | RedPajama / Pythia / OLMo-2 | 池内误报个数 |
| 主负例 | Qwen2.5 / Llama-3 / MPT / Baichuan / Mistral | 池内误报个数 |
| 扩展负例 | §3.2 扩展表 | 误报个数 / 成功采集数 |

废弃作为主 Claim：四基座×四衍生 AUC、20 方向 18/20、跨基座混淆对角、Base-C 中层能量。这些最多进附录，且附录里的量化/删层若仍是现算，必须标明「非发布检查点」，不得与表 A 混排。

---

## 5. 跨基座泛化（附录，同样只用发布模型）

每个基座只保留**真实发布的衍生**，不再用 mag50 / drop4 / 现算 INT4 凑「四衍生」。

| 保护模型 | 已发布衍生（本地有权重） | 相对该基座的无关例 |
|----------|--------------------------|--------------------|
| Meta-Llama-3-8B | `Meta-Llama-3-8B-Instruct`；`llama-3-Korean-Bllossom-8B` | Llama-2-7B、Qwen2.5-7B、Mistral-7B-v0.1、MPT-7B |
| Qwen3-8B-Base | `Qwen3-8B`；`DeepSeek-R1-0528-Qwen3-8B` | Qwen2.5-7B、Llama-2-7B、Llama-3-8B、Mistral-7B-v0.1 |
| mpt-7b | `mpt-7b-chat`；`mpt-7b-instruct` | Llama-2-7B、MPT 以外的主负例 |

本地**没有** Llama-3 / Qwen3 / MPT 的第三方剪枝或 GPTQ 发布，附录不编造这两类。

---

## 6. 执行顺序

1. 按 roster 核对权重路径；缺特征的发布列入采集队列（Self-RAG、LLaVA、32K、GPTQ、FuseLLM 等）。
2. 已有特征的模型直接跑 EAPT，出表 A。
3. 补采后再填满表 A，再汇总表 B/C。
4. 主文只引用表 A/B/C 的数字。

---

## 7. 仍需你拍板的两点

1. **Sheared 六件套**：算必须检出的偷窃，还是单独「剪宽边界」？建议表 A 全列，表 B 不并入主召回。
2. Llama-1 / OpenLLaMA 已整组剔除；若还要把 Llama-3 也移出无关池，需要另指定。

确认这两点后，再写 `experiments/v8/run_theft_panel.py` 并在已有特征上先出一版表 A。

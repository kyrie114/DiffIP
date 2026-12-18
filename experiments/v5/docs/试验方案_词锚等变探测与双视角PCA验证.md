# 试验方案：词锚等变探测（Token-Anchored CRN）与双视角 PCA 真实大模型验证（2026-11-30）

## 一、实验背景与问题诊断

在论文 Section III（Methodology）的源码与数学定理核查中，我们在本地 4 层 `RMSNorm + SwiGLU` 合成 Transformer 上复现并实锤了当前 v5 坐标加噪方案的 **3 个真实边界漏洞**：

1. **端到端输入词表旋转/置换盲审计失效（最严重漏洞）**：v5 在隐藏坐标轴 $\mathbb{R}^m$ 中注入 $\varepsilon_{k,j}\in\mathbb{R}^{T_x\times m}$。若自适应白盒攻击者将输入词表 $E_{\widehat{M}} = E_M \mathbf{Q}$ 与后续线性层一并施加严格保输出的置换 $P$ 或折叠 RMSNorm 正交块旋转 $\mathbf{Q}\in O(m)$，而审计者未知 $\mathbf{Q}$ 直接盲加噪，则第 0 层输入噪声在源坐标系中变为 $\varepsilon_{k,j}\mathbf{Q}^\top$，导致 CRN 1-to-1 配对当场断裂（合成模型实测 `MaxLogitDiff = 1.9e-6`，但 `S_norm` 从 `1.000` 骤降至 `0.4286`，与独立模型 `0.4369` 混为一谈）。
2. **极端各向异性通道缩放下的主成分劫持**：在 $H^{(B)}\in\mathbb{R}^{KN\times m}$ 上直接做未标准化欧氏 PCA 对正交旋转严格等变，但遭遇极端对角缩放 $\mathbf{D}\in e^{[-4,4]}$ 时，大尺度通道会劫持前 $d=8$ 个主成分方向，使 AOPP 仅能近似补偿（合成模型实测 `S_norm = 0.5343`）。
3. **顺序 RNG 与分词长度/隐藏宽度耦合**：v5 使用单一有状态 `torch.Generator` 按 `(1, T_x, m)` 顺序抽样，一旦 $T_x$ 或 $m$ 不同，随机数流立即错位（同一权重 $T=12$ vs. $14$ 实测 `S_norm = 0.3873`；跨宽度结构剪枝如 `Sheared-LLaMA-2.7B` 无法同空间配对）。

### 针对性算法优化与本地合成验证结果

针对上述 3 个漏洞，我们推导了 **Token-Anchored Broadcast CRN Probing（词锚广播等变探测）+ Dual-View PCA（双视角 PCA）**，本地 4 层 `RMSNorm + SwiGLU` 合成测试结果如下（所有端到端攻击均为 **100% 盲审计**，零额外权重读取、零额外词表存储）：

| 测试场景（4 层 `RMSNorm + SwiGLU` 合成模型） | 旧版 v5 坐标加噪 | **优化方案（词锚广播 + 双视角 PCA）** |
|---|---:|---:|
| 模拟微调漂移（权重扰动 `1e-3`） | `0.99952` | **`0.99960`** |
| **端到端置换（100% 盲审计，`MaxLogitDiff=9.5e-7`）** | `0.42871` | **`1.00000`** |
| **端到端折叠 RMSNorm 正交旋转（100% 盲审计，`1.9e-6`）** | `0.42863` | **`1.00000`** |
| **特征层极端各向异性缩放（$e^{[-4,4]}$）** | `0.53426` | **`1.00000`** |
| **同一权重、分词长度不同（$T=12$ vs. $14$）** | `0.38728` | **`0.99187`** |
| 独立随机模型（5 个模型均值 / 最大值） | `0.43694` | **`0.41046` / `0.41566`** |
| 打乱配对（破坏 CRN） | `0.38087` | **`0.38058`** |

### 必须在真实 7B/8B 大模型上证伪的 4 个核心风险

随机初始化合成模型无法检验真实预训练语言模型的统计特性，因此本方案的核心目标是先对以下 4 个风险进行严格证伪：

1. **风险 R1（最关键）：共享词表独立模型的语义趋同误报**——`Llama-1-7B` 与 `Llama-2-7B` 共用同一套 32K 分词器且在相似英文语料上训练，词嵌入 $U_B$ 张成的子空间是否存在共享语义方向，导致 `Llama-1-7B` 误报升高？
2. **风险 R2：CPT / 扩词表引起的词嵌入漂移**——`CodeLlama-7B`、`Chinese-Llama-2-7B` 等深度领域续训模型更新或扩充了 `embed_tokens`，是否会削弱正例召回？
3. **风险 R3：`bfloat16` 精度截断**——真实 7B 模型词嵌入 RMS 约 `0.015–0.03`，若相对幅值 $\sigma_{\mathrm{rel}}$ 过小，扰动会落在 `bfloat16` 最小精度以下被吞噬；需验证有效 $\sigma_{\mathrm{rel}}$ 甜区。
4. **风险 R4：`Dual Max` 开放集误报膨胀**——取 $\max(S_{\mathrm{std}}^{\mathrm{norm}}, S_{\mathrm{corr}}^{\mathrm{norm}})$ 后，在 15+ 独立负例池上的零泄漏 FPR 是否可控，且能否全程统一为无量纲 FVU 单标尺。

---

## 二、预注册算法规范（写死于运行前，零歧义）

### 1. 公开固定锚点词表 `ANCHOR_WORDS`（$r = 128$）

从高频日常英文实词中固定选取 128 个词（不含任何 special/padding/控制 token，**不存入指纹 $F_M$**）：

```python
ANCHOR_WORDS = [
    "apple", "river", "mountain", "ocean", "forest", "desert", "island", "valley",
    "bridge", "castle", "garden", "harbor", "market", "palace", "temple", "village",
    "window", "mirror", "candle", "hammer", "needle", "ladder", "basket", "bottle",
    "silver", "copper", "marble", "cotton", "velvet", "timber", "carbon", "oxygen",
    "winter", "summer", "autumn", "spring", "morning", "evening", "shadow", "thunder",
    "planet", "galaxy", "comet", "eclipse", "gravity", "magnet", "crystal", "horizon",
    "doctor", "artist", "farmer", "sailor", "scholar", "painter", "teacher", "builder",
    "violin", "trumpet", "canvas", "statue", "poetry", "novel", "chorus", "rhythm",
    "engine", "rocket", "compass", "lantern", "anchor", "pulley", "circuit", "battery",
    "system", "method", "theory", "signal", "matrix", "vector", "kernel", "network",
    "number", "circle", "square", "angle", "volume", "energy", "motion", "balance",
    "memory", "reason", "courage", "justice", "freedom", "wisdom", "honesty", "patience",
    "travel", "voyage", "rescue", "harvest", "whisper", "laughter", "silence", "mystery",
    "orange", "yellow", "purple", "crimson", "emerald", "golden", "scarlet", "indigo",
    "falcon", "dolphin", "panther", "sparrow", "turtle", "beetle", "salmon", "rabbit",
    "coffee", "butter", "pepper", "ginger", "almond", "cherry", "walnut", "noodle",
]
assert len(ANCHOR_WORDS) == 128
```

- **跨模型编码规则**：对每个模型 $B$，在 `float32` 下对每个词 $w_i \in \text{ANCHOR\_WORDS}$ 执行 `ids = tok.encode(w_i, add_special_tokens=False)`（若为空则退回 `tok.encode(" " + w_i, add_special_tokens=False)`），取对应 token 嵌入的均值作为第 $i$ 行，组成锚点嵌入矩阵 $U_B \in \mathbb{R}^{r \times m}$。
- **性质**：对同词表或扩词表派生模型（`Chinese-Llama-2`、`Vicuna`、`CodeLlama`），英文核心词编码完全一致；对异构词表独立模型不会发生 token ID 越界；对任意隐藏维线性变换 $E_{\widehat{M}} = E_M G$，严格满足 $U_{\widehat{M}} = U_M G$。

### 2. 两种锚点预处理变体（Stage 1 同步对照）

- **变体 U1（`raw`）**：直接使用 $U_B$。对任意 $G \in GL(m)$ 严格满足 $U_{\widehat{M}} = U_M G$。
- **变体 U2（`whitened`，反语义趋同备选）**：对 $U_B$ 执行带微正则的 Gram 白化并恢复原整体幅值尺度 $\rho_B = \sqrt{\frac{1}{rm}\|U_B\|_F^2}$：
  $$G_B = U_B U_B^\top \in \mathbb{R}^{r \times r}, \quad \lambda_B = 10^{-4}\frac{\operatorname{tr}(G_B)}{r}, \quad U_B^{\mathrm{white}} = \rho_B \cdot \sqrt{r}\,(G_B + \lambda_B I_r)^{-1/2} U_B / \mathrm{rms}(\cdot)$$
  其中缩放因子使 $\mathrm{rms}(U_B^{\mathrm{white}}) = \rho_B$。因 $(U_M\mathbf{Q})(U_M\mathbf{Q})^\top = U_M U_M^\top$，**$U_B^{\mathrm{white}}$ 对所有正交变换与置换 $\mathbf{Q}\in O(m)$ 依然严格满足 $U_{\widehat{M}}^{\mathrm{white}} = U_M^{\mathrm{white}}\mathbf{Q}$**，同时压平共享语义主成分以抑制 `Llama-1-7B` 类误报。

### 3. 计数器式 CRN 扰动公式（彻底解耦 $T_x$、$m$ 与顺序 RNG）

对第 $p \in \{0,\dots,31\}$ 条探针、种子 $k \in \{123, 1123, 2123\}$、样本索引 $j \in \{1,\dots,N-1\}$（$N=128$，索引 $0$ 保持干净），由 `(p, k, j)` 独立派生确定性种子 `seed_j = (k * 1000003 + p * 1009 + j) & 0x7fffffff`：

- **主方案 `Brd-Anch`（跨 token 广播）**：在 `float32` 抽样 $c_{k,j} \sim \mathcal{N}(\mathbf{0}, I_r)$，计算
  $$\tilde{E}_{B,j} = \mathrm{cast}_{\mathrm{dtype}}\!\left(E_B(x)_{\mathrm{fp32}} + \mathbf{1}_{T_x}\!\left(\frac{\sigma_{\mathrm{rel}}}{\sqrt{r}}\, c_{k,j}^\top \widetilde{U}_B\right)\right)$$
- **对照方案 `Tok-Anch`（逐 token 独立）**：在 `float32` 抽样 $C_{k,j} \in \mathbb{R}^{T_x\times r}$，计算 $\Delta E_{B,j} = \frac{\sigma_{\mathrm{rel}}}{\sqrt{r}} C_{k,j}\widetilde{U}_B$。
- **幅值扫点（Stage 1）**：$\sigma_{\mathrm{rel}} \in \{0.02, 0.05, 0.10\}$，同时记录 `bf16` 实际有效扰动比 $\|\tilde{E}_{B,j} - E_B(x)\|_F / \|E_B(x)\|_F$ 与非零元素改变比例，确保远离 `bf16` 量化截断区。

### 4. 双视角 PCA + 统一无量纲 FVU 打分与零泄漏标定

沿用 `even4` 稀疏四层采集与注意力掩码均值池化（输出 `H_layers` 形状 `[4, 128, m]`，`float32`）：

- **视角 1（`Std PCA`）**：拼接 $H^{(B)} \in \mathbb{R}^{512 \times m}$，中心化截断 SVD 取 $d = 8$，AOPP 拟合后计算 FVU 相似度 $S_{\mathrm{std}}^{\mathrm{norm}}(A, M) = \exp(-\frac{1}{4}\sum_{\ell=1}^4 \tilde{d}_\ell^{\mathrm{std}})$。
- **视角 2（`Corr PCA`）**：对 $H^{(B)} \in \mathbb{R}^{512 \times m}$ 按通道做 z-score 标准化（通道标准差 $<10^{-12}$ 处分母置 $1$），再做截断 SVD 取 $d = 8$ 与 AOPP-FVU 得 $S_{\mathrm{corr}}^{\mathrm{norm}}(A, M)$。
- **双视角融合**：$S^{\mathrm{dual}}(A, M) = \max\!\left(S_{\mathrm{std}}^{\mathrm{norm}}(A, M),\, S_{\mathrm{corr}}^{\mathrm{norm}}(A, M)\right)$。单探针双视角 `float32` 总存储仅 $2 \times 4 \times 128 \times 8 \times 4\text{ B} = 32\text{ KB}$。
- **严格零泄漏校准**：将 $S^{\mathrm{dual}}$（或单视角 $S^{\mathrm{norm}}$）作为整体代入同 Prompt 相对裕度 $\Delta_{x,k}(A; R, M) = S(A, M) - S(R, M)$，仅在种子 0（`123`）和留出独立模型 $C$ 上设 $\tau = \max_{x \in D}\Delta_{x,k_0}(C; R, M)$，**严禁分别对两个视角调参或偷看测试集**。

---

## 三、分阶段执行路线图（Stage 0 $\rightarrow$ Stage 1 $\rightarrow$ Stage 2）

### 阶段 0（零前向控制对照）：干净输入 vs. 局部位移（`exp_clean_vs_residual.py`）

> 完整预注册规则见根目录 [试验方案_干净输入与局部响应间隔.md](file:///d:/study/Diffip/试验方案_干净输入与局部响应间隔.md)，本节将其作为 Stage 1 前置的**零前向控制对照**并入统一路线图：

- **定位与约束**：不运行任何新模型前向、不改 `collect.py` 采集参数、不写 `.npz`、不覆盖 `sota_scores/mechanism_2x2.json`，仅读取服务器上已存好的 `[32, 3, 4, 128, D]` 特征对比三种同一提示/层/池化视图：
  1. `C32`（`pert[:, :, :, 0, :]`，32 条干净提示）；
  2. `Residual`（`pert[:, :, :, 1:128, :] - pert[:, :, :, 0:1, :]`，127 个局部位移）；
  3. `Full`（`pert[:, :, :, :128, :]`，参照）。
- **核心判定（Q1–Q4）**：
  - **Q1**：在 `CKA-center` 与 `CKA-std` 下分别检验 $\mathrm{gap}(\mathrm{Residual}) > \mathrm{gap}(\mathrm{C32})$ 且 $> 0$（正类不含线性伪装，仅报对比线）；
  - **Q2**：在 `Residual`（$N=127, d=8$）上直接跑 `exp_d_prompt_calib.one_direction`（`Qwen2.5-7B ↔ Llama-3-8B` 双向），检验去掉干净样本 0 后是否仍通过实验 D；
  - **Q3 / Q4**：观察 `neg_llama1_7b` 在 `C32` vs. `Residual` 的绝对分下降，以及 `rep_perm` / `scale` 在 `Residual CKA` vs. `Residual ALS-raw` 下的表现。
- **执行命令**：`cd llm_migration_v5 && python exp_clean_vs_residual.py`（产出 `exp_clean_vs_residual_result.json`）。

---

### 第一阶段（15 分钟 Go/No-Go 证伪）：词锚等变探测与双视角 PCA（`Llama-2-7B` 基座）

### 1. 必测的 11 个本地模型与 4 组真权重端到端攻击

全部直接复用 `/data/luo_lixuan/llms/` 已有目录（零下载）：

| 编号 | 类别 | 本地模型路径 / 变换 | 核心验证目标 |
|---|---|---|---|
| M0 | 源模型 | `Llama-2-7b-hf` | 受害者基准 |
| M1 | 常规 SFT | `Llama-2-7b-chat-hf` | SFT 正例基准 |
| M2 | 扩词表 CPT | `Chinese-llama-2-7b` | 验证 R2（扩词表 + 词嵌入漂移） |
| M3 | 重度领域 CPT | `CodeLlama-7b-hf` | 验证 R2（重度续训词嵌入漂移） |
| M4 | 跨宽度剪枝（彩蛋） | `Sheared-LLaMA-2.7B`（$m=2560$） | 检验 `Brd-Anch` 是否打通跨宽度溯源 |
| M5 | 最硬同词表负例 | `llama-7b-hf`（Llama-1-7B） | **核心检验 R1（共享 32K 词表语义趋同误报）** |
| M6–M9 | 跨家族独立负例 | `Qwen2.5-7B`、`Meta-Llama-3-8B`、`mpt-7b`、`internlm2-7b` | 20 方向盲标定负例池（与 M5 构成 5 个独立基座 × 20 方向） |
| M10 | 边界负例 | `FuseLLM-7B` | 验证不会将多教师洁净室融合误判为参数继承 |
| A1 | **端到端真权重 `Perm`** | 在 `Llama-2-7b-chat-hf` 上原地置换 `embed_tokens`、所有 `RMSNorm` 与读写线性层 + `lm_head` | **100% 盲审计**，先测 `MaxLogitDiff` 再提取 |
| A2 | **端到端真权重 `Fold+Orth`** | 在 `Llama-2-7b-chat-hf` 上先折叠全部 `RMSNorm` $\gamma$，再对 `embed_tokens`、全部残差读写矩阵及 `lm_head` 施加 64 维分块正交旋转 $\mathbf{Q}\in O(4096)$ | **100% 盲审计**，先测 `MaxLogitDiff` 再提取 |
| A3 | **端到端真权重 `Rot+RMSNorm (γ')`** | 在 A2 基础上向 `RMSNorm` 重新注入非恒定 $\gamma' \sim \exp(\mathcal{U}[-2.5, 2.5])$ 并在读侧线性层除以 $\gamma'$ 补偿 | **100% 盲审计**，先测 `MaxLogitDiff` 再提取 |
| A4 | **特征层 `Aniso-Scale`** | 对 M1 隐状态施加极端通道缩放 $\mathbf{D}\sim\exp(\mathcal{U}[-4, 4])$ | 检验 `Corr PCA` / `Dual Max` 补全能力 |

> **端到端攻击保输出断言**：A1、A2、A3 在提取指纹前必须在 4 条探针上计算与原始 `Llama-2-7b-chat-hf` 的干净前向 `max |logits_orig - logits_atk|` 与 top-1 一致率并落盘至 JSON（`bfloat16` 下要求 `top-1` 匹配率 $\ge 99\%$，且另测 1 条 `float32` 断言 `MaxLogitDiff < 1e-4`）。

### 2. Go / No-Go 止损红线（写死于运行前）

| 红线项 | 量化通过标准 | 未达标处理动作 |
|---|---|---|
| **G1. 端到端真权重盲审计保留率** | A1（`Perm`）与 A2（`Fold+Orth`）相对 M1 保留率 **$\ge 98\%$**；A3（`Rot+RMSNorm`）与 A4（`Aniso-Scale`）保留率 **$\ge 95\%$** | 若未达标，核查 `Fold+Orth` 旋转代码 `MaxLogitDiff` 与 `bf16` 精度 |
| **G2. 抗语义泄露与 20 方向开集标定** | M5–M9 构成 20 方向盲标定（含 `Llama-1-7B` 轮转）：统一单标尺 FVU 下 **部署 AUC $\ge 0.995$、平均 FPR $\le 3.0\%$、通过方向 $\ge 18/20$**，且 `Llama-1-7B` 单模型无异常高分 | 若 `Raw U_B` 在 `Llama-1-7B` 误报升高，立即切换 `Gram-Whitened U_B` 复核；若仍不通过则触发 **No-Go** |
| **G3. 领域 CPT 召回无退化** | M2（`Chinese-llama-2`）与 M3（`CodeLlama`）在留出种子 `{1123, 2123}` 上 20 方向平均 TPR $\ge$ 旧版 v5 水平 | 对比 `Brd-Anch` vs. `Tok-Anch` 与 $\sigma_{\mathrm{rel}}$ 甜区 |
| **G4. 因果与边界守恒** | 打乱 CRN 配对 `S_norm` 跌至 `0.37–0.39`；M10（`FuseLLM-7B`）显著低于正例区间（不产生误认） | 检查是否意外引入静态语义泄漏 |

**决策规则**：G1–G4 全部通过 $\rightarrow$ 锁定第一阶段胜出的最优超参组合（锚点预处理 × 广播/逐 token × $\sigma_{\mathrm{rel}}$ × 单/双视角），进入第二阶段全量替换；任一核心红线无法修复 $\rightarrow$ 立即止损，论文保持冻结的 v5 数据与防漏洞诚实版 Section III。

---

## 四、第二阶段：全量论文替换实验（通过第一阶段红线后启动）

所有 `REEF`、`HuRef`、`AWM` 静态/激活基线直接复用 `llm_migration_v5/sota_scores/` 既有 JSON，**零重复运行基线**，仅重跑 `DiffIP-LLM (v6)` 五组实验：

1. **Exp 1（开放集 20 方向标定 + 15 负例扩容池，统一 FVU 单标尺）**
   - 在 `Llama-2-7B` 上覆盖全部正例（SFT、剪枝、量化、CPT）与 5 原生负例 + 10 扩容负例（`p0_expanded_pool`），验证冻结 20 方向阈值在未见种子 `{1123, 2123}` 上的外推 FPR 与统一 FVU 单标尺效果（取代旧版 raw/norm 双标尺）。
2. **Exp 2（4 基座 × 4 衍生类型跨架构 SOTA 总表）**
   - `Llama-2-7B`、`Llama-3-8B`、`Qwen3-8B-Base`、`MPT-7B` × `{Pruning, Quantization, SFT, Domain-CPT}`，完整替换论文主表 `Ours` 列与 16 子图。
3. **Exp 3（真权重端到端白盒伪装对抗总表）**
   - 同台对比：`Ours (v6 词锚+双视角)` vs. `Ours (v5 坐标加噪，盲审计)` vs. `REEF` vs. `HuRef` vs. `AWM`，在端到端真权重 `Perm`、`Fold+Orth`、`Rot+RMSNorm (γ')` 与特征层 `Aniso-Scale` 上同报 `MaxLogitDiff` 与保留率。
4. **Exp 4（谱系边界与自适应攻击探测）**
   - 跨宽度剪枝（`Sheared-LLaMA-1.3B` / `2.7B` 全部 6 个检查点）、扩词表 CPT（`Chinese-Llama-2`）、从零蒸馏（`Llama-3.2-1B` 学生 vs. 教师）、多教师融合（`FuseLLM-7B`）；
   - **可选加分项**：在 `Llama-3.2-1B` 上执行 1 组轻量「含噪嵌入微调 / 雅可比平滑（noisy-embedding fine-tuning）」自适应攻击，绘制困惑度（PPL）与指纹得分的效用–规避折中曲线。
5. **Exp 5（因子化消融与开销统计）**
   - 扰动机制：`Coord-Noise (v5)` vs. `Tok-Anch` vs. `Brd-Anch`；
   - 锚点预处理：`Raw U_B` vs. `Gram-Whitened U_B`；
   - 对齐视图：`Std PCA` vs. `Corr PCA` vs. `Dual Max`；
   - 灵敏度扫点：$r \in \{32, 64, 128, 256\}$、$\sigma_{\mathrm{rel}} \in \{0.02, 0.05, 0.10\}$、$d \in \{4, 8, 16, 20\}$；
   - 存储体积（Dual-View `float32` = `32 KB`）与在线对齐耗时。

---

## 五、隔离落盘与产出规范

- **严禁覆盖 `llm_migration_v5/`**：本轮全部代码、特征与结果均独立存放于新目录 `llm_migration_v6/`：
  - `llm_migration_v6/pilot_gl_equiv.py`：第一阶段 Go/No-Go 单文件验证脚本；
  - `llm_migration_v6/feats_pilot/`：第一阶段新提取的 `[32, 3, 4, 128, m]` 特征缓存（支持断点续跑）；
  - `llm_migration_v6/results/pilot_summary.json` 与 `llm_migration_v6/results/pilot_report.md`：第一阶段完整实测数据、`MaxLogitDiff` 断言日志、`bf16` SNR 诊断及 G1–G4 自动红线判定表；
  - 第二阶段正式结果落盘至 `llm_migration_v6/results/full_*.json` 与对应论文表格/图表。
- **服务器执行流程**：第一阶段跑完后将 `pilot_summary.json` 与 `pilot_report.md` 推送回仓库，人工核验 G1–G4 全绿后再启动第二阶段。

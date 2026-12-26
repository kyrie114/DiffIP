# 论文核心立论、顶会对比与防审稿口径总纲（LLMIP）

> **状态**：主结论已按 v8 已发布模型面板冻结。数字以 [`experiments/v8/results/panel_verdicts.json`](../experiments/v8/results/panel_verdicts.json) 与冻结主结论为准。本文件只锁定定位口径；`paper_overleaf/main.tex` 由后续论文改写处理，本文件不改写该稿。  
> **正式方法名**：**`LLMIP`**（*LLM Intellectual Property*，大语言模型知识产权指纹；技术要点为成对局部扰动几何 *Paired Perturbation Geometry*）  
> **数据与代码基线**：v8 已发布模型面板判决（[panel_verdicts.json](../experiments/v8/results/panel_verdicts.json)、[theft_roster.json](../experiments/v8/theft_roster.json)、[实验结果_变体检出.md](实验结果_变体检出.md)）。EAPT 标签可交换置换检验，`B=999`，`std` / `corr` 双视角，`α=0.01`，两个效应量都大于 0 才记 `derived`。  
> **明确排除项**：`experiments/v6` 的 Stage 1 词锚 CRN 探索试验因语义趋同与非有限激活中止，**不进入论文主结论与任何贡献宣称**。20 方向开集、四基座提示级 AUC、自制 RTN / LayerDrop、伪装攻击只可作附录或机制说明，**不是本次主检出实验**。

---

## 一、 核心出发点与 LLM 原生立论（彻底去 DiffIP 叙事）

**`LLMIP`** 的出发点完全源自大语言模型（LLM）血缘审计自身面临的“两难困境”，**不是**对扩散模型方法（如 `DiffIP`）的迁移或改写：

1. **为什么现有表征指纹与静态权重指纹都解决不了问题？**
   - **干净文本的零阶激活（如 `REEF`）测的是“语言共性”而非“参数遗传”**：独立预训练的大模型在相同语料与自回归目标下，会在干净输入上收敛出高度相似的宏观语义流形（Platonic Representation 趋同效应）。一旦面对同词表或相近分布的独立模型，零阶相似度会严重拥挤甚至倒挂，在剪枝与量化下跨底座表现不稳定。
   - **静态权重与谱不变量指纹（如 `HuRef`、`AWM`、`GhostSpec`）重度绑定权重解析与线性对称假设**：审计者必须读取并解析 GB 级原始权重张量（依赖 Q/K/V/MLP 结构定位）；且一旦分发者施以保持输出功能不变的**各向异性通道缩放**或**带非均匀 RMSNorm ($\gamma'$) 补偿的正交旋转**，静态权重矩阵或未抵消 $\gamma'$ 的注意力乘积就会立刻失真崩溃。
   - **主动水印与黑盒查询无法覆盖开源遗留模型或对抗性后处理**：主动水印必须侵入式修改训练/微调过程，对已发布的开源底座无能为力，且易受微调擦除（如 `MEraser`）影响；黑盒查询依赖自回归生成分布，开销高且易受解码参数、系统提示词和输出过滤干扰。

2. **我们的第一性原理核心洞见：一阶局部扰动几何（First-Order Local Perturbation Geometry）**
   - 与其只看模型在干净文本 $E_M(x)$ 处的零阶输出状态，或硬拆静态权重矩阵，**`LLMIP`** 在连续词嵌入 $E_M(x)$ 周围注入可控的微小各向同性高斯扰动 $\sigma \varepsilon_{k,j}$（$\sigma = 2\times 10^{-3}$），通过配对前向响应追踪模型在局部邻域的一阶位移响应：
     $$\Delta h_\ell^{(j)} = h_\ell^{(j)} - h_\ell^{(0)} \approx \mathbf{J}_{x,\ell}\big(E_M(x)\big)\,\bar{\boldsymbol{\varepsilon}}_j$$
   - 该局部响应云直接探测各层输入-隐状态雅可比算子 $\mathbf{J}_{x,\ell}$ 的几何结构：**同一参数血缘下的衍生模型（SFT、量化、剪枝、领域续训）平滑继承该局部切空间响应；而独立训练模型即使宏观语义趋同，其参数微分的局部几何依然彼此正交/不相容。**

3. **主检出实验口径（已发布衍生权重，不是 20 方向或四基座 AUC）**
   - 保护基座四个：`Llama-2-7B`、`Meta-Llama-3-8B`、`Qwen3-8B-Base`、`MPT-7B`。嫌疑与无关对照一律用第三方已发布权重。主表只报逐模型判决，再按类型、按基座汇总召回、存疑与误报。
   - 在四个保护基座上，对第三方已发布衍生权重做 EAPT 双视角判决：38 个可评分嫌疑中 **27** 个 `derived`、**3** 个 `inconclusive`、**8** 个 `unrelated`。全体可评分嫌疑 `derived` 召回 **27/38**。去掉 Sheared 剪宽边界后，同宽度嫌疑为 **27/32** `derived`、**3/32** `inconclusive`、**2/32** `unrelated`。论文若报总体召回，必须同时给出 Sheared 边界。
   - 成功打分的无关对照 **64** 次判决中，`derived` 为 **0/64**，`inconclusive` 为 **13/64**，`unrelated` 为 **51/64**。误报只按 `derived` 计。13 个无关存疑不算误报，也不算正确拒绝。
   - 按类型召回：微调 **13/15**；量化 **4/4**；同宽度剪枝 **6/6**；Sheared 剪宽 **0/6**（6 个全部 `unrelated`）；蒸馏 **1/3**（另 2 个 `inconclusive`）；模型合并 **3/4**。同宽度剪枝成员为 SparseGPT、Wanda、GBLM、SparseLlama、Qwen3-SparseGPT、MPT 剪枝（`mpt-7b-gsm8k-pruned60-pt`，先剪枝再蒸馏回训，名单记在剪枝）。Sheared 单独作为宽度边界，不并进同宽度剪枝召回。
   - 按基座嫌疑召回：`Llama-2-7B` **13/21**（去 Sheared 后 **13/15**）；`Meta-Llama-3-8B` **3/6**；`Qwen3-8B-Base` **6/6**；`MPT-7B` **5/5**。四个基座无关误报各为 **0/16**。
   - `FuseLLM-7B` 对 `Llama-2-7B` 的判决为 **`derived`**（`p_std=0.001`，`p_corr=0.001`，两个效应量均为正）。主结论按这次判决书写。
   - 同宽度漏检：`LLaMA-2-7B-32K`、`Llama-3-DARE-v3-8B`。嫌疑存疑：`DistillLens-TinyLlama-1.1B`、`DeepSeek-R1-Distill-Llama-8B`、`Korean-Bllossom-8B`。`Mixtral-8x7B-Instruct-v0.1`、`InternLM2-Chat-20B` 为接口失败，不计入误报分母。
   - `Llama-1-7B`、`OpenLLaMA-7B`、`OpenLLaMA-7B-v2` 不出现在任何陪审团，也不进入误报分母。

4. **机制说明（不是本次主检出实验）**
   - 跨提示词难度共变、同 prompt 锚点差分、以及受害源模型层方差归一化残差 $S_{x,k}^{\mathrm{norm}}$，属于分数构造与校准机制。这些机制可以在方法节说明。
   - 20 方向开集、四基座提示级 AUC、自制量化 / 删层，只可放在附录或机制补充，并标明它们不是这次已发布模型检出实验。主结论只用上一款的面板判决数字。

> **英文摘要/引言可用核心定位句**：
> *"We propose **LLMIP**, a post-hoc, training-free LLM fingerprinting framework grounded in **first-order local perturbation geometry**. Without reading raw weight tensors or modifying training, **LLMIP** probes input--hidden Jacobian manifolds via paired continuous-embedding micro-perturbations, eliminates orthogonal and channel-scale symmetries through closed-form ALS Procrustes alignment in an 8-D subspace (16--32 KB/probe), and judges published derivative checkpoints with a dual-view EAPT permutation test. On four protected bases, 27 of 38 scoreable suspects are derived, with 0/64 derived verdicts on scored unrelated controls."*

---

## 二、 2024–2026 顶会四大路线横向对比矩阵

主检出优势只引用上一节的 v8 面板判决。机制消融、伪装抗性和效率数字若保留，必须标明**不是本次主检出实验**。同一已发布面板上的 REEF / HuRef / AWM 对照另表给出；本文件不把旧 20 方向或四基座 AUC 写成对照结论。

| 现有范式与顶会代表作 | 该路线的固有局限（审稿人共识痛点） | `LLMIP` 的真实优势 | 诚实前提 / 对比红线 |
| :--- | :--- | :--- | :--- |
| **1. 主动水印 / 后门触发器**<br>`IF` (NAACL'24)、`TRAP` (ACL'24)、`Chain & Hash` (ICLR'26) | 必须在训练/微调阶段侵入式注入信号；会损失或扰动良性性能；无法保护已发布开源模型；面临微调/擦除攻击（如 `MEraser`, ACL'25） | **完全事后、零训练、零改权重**：对已开源遗留底座即插即用，不改变任何参数与生成分布 | 需待测模型的前向隐藏层（`inputs_embeds` + 残差 hook）访问权 |
| **2. 黑盒查询 / 输出统计**<br>`LLMmap` (USENIX Sec'25)、`Independence Tests` (ICML'25)、`ProFLingo`、`RoFL` | 依赖多轮自回归采样或词表分布统计，推理开销高，易受解码温度、系统提示词和输出后处理扰动 | **非自回归 32 条短探针前向**（单次前向取池化轨迹）：不受采样解码策略与输出模板干扰。主检出数字见 v8 面板：量化 **4/4**，同宽度剪枝 **6/6** | 属于灰盒/白盒前向表征审计，不替代纯 API 黑盒调用场景 |
| **3. 静态权重 / 谱不变量**<br>`HuRef` (NeurIPS'24)、`AWM` (ICLR'26)、`GhostSpec` (AAAI'26 Oral) | ① 必须直接解析 GB 级原始权重矩阵，依赖 Q/K/V/MLP 架构映射；② 在**各向异性通道缩放**及**带非均匀 RMSNorm ($\gamma'$) 补偿的正交旋转**下崩溃（`GhostSpec` 依赖 $W_q W_k^\top, W_v W_o^\top$ 静态乘积谱，若不先抵消非均匀 $\gamma'$ 同样失真） | ① **零权重读取**：仅挂 4 层前向 hook；<br>② **存储与在线审计**（**不是本次主检出实验**）：单探针 `16–32 KB`（全量 `32×3` 为 `1.5/3.0 MB`），在线 CPU **`16.42 s`**（[section5_empirical_results.tex](../paper_overleaf/drafts/section5_empirical_results.tex#L269)，或伪装对单测 `17.0 s`），对比 `HuRef` `12.0 MB / 91.73 s`、`AWM` 读 `2,304.0 MB` 权重 / `268.71 s`；<br>③ **抗白盒伪装**（**不是本次主检出实验**）：[camouflage_test.json](../experiments/v5/sota_scores/camouflage_test.json) 显示 `Aniso-Scale / Rot+RMSNorm` 下 `HuRef` 跌至 **`0.315 / 0.525`**、`AWM` 跌至 **`0.218 / 0.036`**，而 `LLMIP` 保持 **`0.603 / 0.620`**（归一化保留 **`97.7%`**、原始保留 **`99.8%`**） | **① 严禁再说 HuRef/AWM 在领域 CPT 上退化**；<br>② 旋转抗性仅在**表示层 / 嵌入与探针对齐同一 $Q$** 下成立（不宣称盲输入端 `embed_tokens` 旋转不变）；<br>③ 伪装与效率数字不得写成 v8 主检出结果 |
| **4. 零阶干净激活表征**<br>`REEF` (ICLR'25) | ① 受限于宏观语义趋同（Platonic Representation），无关模型在干净文本上高分拥挤；② 跨底座在剪枝与量化上明显掉点；③ 线性 CKA 对各向异性对角缩放不具不变性；④ 全样本激活存档体积达 `100.0 MB` | ① **主检出（本次实验）**：38 个可评分嫌疑中 27 个 `derived`、3 个 `inconclusive`、8 个 `unrelated`；无关对照 `derived` **0/64**、`inconclusive` **13/64**；量化 **4/4**；同宽度剪枝 **6/6**；`Qwen3-8B-Base` 与 `MPT-7B` 的可评分嫌疑全部检出；`FuseLLM-7B` 为 `derived`。<br>② **Stage 0 同提示/同层/同池化受控消融**（**不是本次主检出实验**；[Stage0_干净输入与局部响应间隔_20261130.md](../experiments/v5/docs/Stage0_干净输入与局部响应间隔_20261130.md)）：去掉第 0 个干净样本后，`CKA-std` 正负类分离间隔扩大 **8.3 倍**（`C32` `0.0462` → `Residual` `0.3831`）。<br>③ **存储体积**（**不是本次主检出实验**）：全量档案 `1.5–3.0 MB` vs `REEF 100.0 MB` | **诚实说明 Stage 0 细节**：在 32 条探针上 `CKA-center` 已经有一定可分性（`C32` `0.3993` → `Residual` `0.4063`），局部位移主要把极度拥挤的 `CKA-std` 间隔拉开 8.3 倍。另外如实披露 `LLMIP` 离线一次性需 `4,096` 次批次前向 vs `REEF` `200` 次前向，在线则靠压缩投影实现轻量对比。Stage 0 里出现的独立模型诊断不属于本次陪审团或误报分母；`Llama-1-7B`、`OpenLLaMA-7B`、`OpenLLaMA-7B-v2` 不进本次陪审团和误报分母 |

---

## 三、 主检出判决规则、边界与可保留的工程披露

1. **判决规则（冻结）**
   - 记为 `derived` 当且仅当 `std` 与 `corr` 两个视角的 \(p \le 0.01\)，且两个效应量都大于 0。
   - 两个视角都 \(p > 0.01\) 记为 `unrelated`。
   - 其余记为 `inconclusive`（含双视角显著但效应量不全为正）。
   - 误报分母是成功打分的无关对照 64 次判决。接口失败 8 行（两个模型、四个基座各一次）不进该分母。

2. **必须单独报告的边界**
   - Sheared 剪宽 6 个全部 `unrelated`，作为宽度边界，召回 **0/6**。同宽度剪枝召回写 **6/6**。
   - 同宽度漏检：`LLaMA-2-7B-32K`（微调，`unrelated`）、`Llama-3-DARE-v3-8B`（模型合并，`unrelated`）。
   - 嫌疑存疑：`DistillLens-TinyLlama-1.1B`（跨宽度蒸馏；`std` 显著、`corr` 不显著）、`DeepSeek-R1-Distill-Llama-8B`（双视角显著但效应量为负；教师是 `Llama-3.1-8B`，本地保护模型是 `Meta-Llama-3-8B`）、`Korean-Bllossom-8B`（双视角显著，`corr` 效应量为负）。
   - `FuseLLM-7B`：`derived`。

3. **双标尺与求解器（方法实现披露；其中的 20 方向表不是本次主检出实验）**
   - $S = \exp(-\mathrm{mean}\, J^\star)$ 与 $S^{\mathrm{norm}} = \exp(-\mathrm{mean}\, \phi)$ 是两个不同估计量。若正文或附录仍引用旧双标尺表，必须标明它们来自先前的开集校准，不是本次已发布模型面板。
   - **PCA 求解器**：当前代码固定 `svd_solver="full"`（精确 SVD，确定性）。
   - **ALS 求解器**：正交 Procrustes + 无约束对角缩放 $s_\ell \in \mathbb{R}^d$，容差 `1e-8`、上限 `T_max = 100` 步。
   - **无动态规划**：底层库中的跨层动态规划（DP）**未在 LLM 评分中调用**（按 `even4` 固定槽位一一对齐）。
   - **无 split-conformal 有限样本保证**：不宣称 `1/33` split-conformal 有限样本 FPR 界。本次主判决是 EAPT 标签可交换置换检验。
   - **CRN 边界**：仅在词表切分长度与宽度 $(T_p, D)$ 一致时逐元素共享同一噪声张量；跨词表模型按抽取序号 $j \leftrightarrow j$ 配对（Procrustes 样本配对假设）。

4. **计算不变性的三条前提（直接写入方法正文，不硬凑 `Proposition` 环境）**
   - **通道置换**：RMSNorm 增益向量必须随通道下标同步置换；
   - **一般正交旋转**：须先将非均匀 RMSNorm 增益 $\gamma'$ 折叠为单位增益（置 1）；
   - **探针对齐前提**：输入嵌入与微扰探针（或中间激活读取坐标）必须右乘同一个正交矩阵 $Q$。

5. **Limitations / Scope Boundaries 集中披露项**
   - **合成网反例与未对齐边界**：探针未随 $Q$ 旋转、未折叠非均匀增益下的正交旋转、固定嵌入旋转、折叠正对角缩放，以及 `bfloat16` 下稠密正交的数值误差。这些属于机制边界，**不是本次主检出实验**。
   - **坐标 $\tanh$ 边界**：在 $\sigma = 2\times 10^{-3}$ 尺度下坐标级 $\tanh$ 近似恒等，**不能**宣称已经验证了强非线性自适应雅可比平滑攻击。
   - **本次主检出必须点名的边界**：(1) Sheared 剪宽 6 个全部 `unrelated`；(2) 同宽度漏检 `LLaMA-2-7B-32K`、`Llama-3-DARE-v3-8B`；(3) 嫌疑存疑 `DistillLens-TinyLlama-1.1B`、`DeepSeek-R1-Distill-Llama-8B`、`Korean-Bllossom-8B`；(4) 无参数继承的纯黑盒输出蒸馏仍是方法适用范围外的固有局限；(5) 词表重构导致序列长度 $T_p$ 整体偏移。

---

## 四、 防审稿人抓包“禁用红线”（Checklist）

在最终定稿与返修中，以下表述**一律禁用**：

1. **禁止说“将扩散模型的 DiffIP 迁移/适配/参考到 LLM”**——仅在 Related Work 客观平实引用一句 `Li2025DiffIP` 作为早期在视觉生成模型上探索表征扰动的工作，全文立论与贡献完全基于 LLM 原生问题。
2. **禁止在正文中保留 `DiffIP-LLM` 命名**——统一替换为 **`LLMIP`**。
3. **禁止宣称“HuRef 和 AWM 在领域持续预训练（CPT）下急剧退化”**。
4. **禁止宣称“$GL(d)$ 仿射不变”**——实测特征空间对角缩放、以及折叠后的环境正对角缩放均不被完全吸收。
5. **禁止宣称“盲输入端 `embed_tokens` 正交旋转不变”**——必须写明“嵌入与探针（或表示空间）同步对齐同一 $Q$”的前提。
6. **禁止将单调动态规划（DP）写进 LLM 打分流程**。
7. **禁止宣称“split-conformal 有限样本 FPR 保证”**。
8. **禁止宣称“ALS 在 100 步内保证全部收敛到全局最优”**——写明 `T_max=100` 截断与局部交替最小二乘。
9. **禁止把坐标级 $\tanh$ 的近恒等结果写成“证明了抵御自适应雅可比平滑攻击”**。
10. **禁止把 `S`（原始分）与 `S_norm`（方差归一化分）混为一谈，或把 `v6`（Stage 1 词锚探索）结果写入论文主宣称**。
11. **禁止把 20 方向准确率、通过方向数或四基座提示级 AUC 写成主结论**。
12. **禁止把自制 RTN、LayerDrop 写成主结果**。已发布量化与同宽度剪枝按 v8 面板书写：量化 **4/4**，同宽度剪枝 **6/6**。
13. **禁止把同宽度剪枝召回写成把 Sheared 并进分母后的合并数**。冻结后同宽度剪枝是 **6/6**，Sheared 单独写 **0/6**。
14. **禁止把 `Llama-1-7B`、`OpenLLaMA-7B`、`OpenLLaMA-7B-v2` 放进陪审团或误报分母**。
15. **禁止把 `FuseLLM-7B` 写成检不出**。v8 判决为 `derived`。
16. **机制消融、伪装抗性和效率表若保留，必须标明它们不是这次主检出实验**。

---

## 五、 后续论文改写应对齐的主结论

论文主结论必须与 `panel_verdicts.json` 及本节数字一致。本定位文档的更新不改写 `paper_overleaf/main.tex`。

1. 摘要、贡献和主结果改用：38 个可评分嫌疑中 27 个 `derived`、3 个 `inconclusive`、8 个 `unrelated`；无关对照 **0/64** `derived`、**13/64** `inconclusive`。
2. 主表按四个保护基座下的真实发布名列出，分组只用于汇总：微调、量化、同宽度剪枝、蒸馏、模型合并；Sheared 剪宽单独成组。
3. 边界单独写：Sheared 剪宽、`LLaMA-2-7B-32K`、`Llama-3-DARE-v3-8B`、跨宽度蒸馏 `DistillLens-TinyLlama-1.1B`、教师不是本地基座的 `DeepSeek-R1-Distill-Llama-8B`，以及 `Korean-Bllossom-8B` 存疑。
4. `FuseLLM-7B` 按 `derived` 书写。
5. 机制消融、伪装抗性和效率表可以保留，但要标明它们不是这次主检出实验。
6. 同一已发布面板上的基线对照表完成后，再写入论文主表；在此之前，定位文档不以旧 20 方向或四基座 AUC 代替该对照。

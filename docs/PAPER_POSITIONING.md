# 论文核心立论、顶会对比与防审稿口径总纲（LLMIP）

> **状态**：口径已通过 `/grill-me` 对齐锁定（待作者终审确认后执行 `paper_overleaf/main.tex` 与图 1 同步重构）。  
> **正式方法名**：**`LLMIP`**（*LLM Intellectual Property*，大语言模型知识产权指纹；技术要点为成对局部扰动几何 *Paired Perturbation Geometry*）  
> **数据与代码基线**：冻结的 `v5` 全量指标（[summary_metrics.json](file:///d:/study/Diffip/llm_migration_v5/sota_scores/summary_metrics.json)、[matched_rule.json](file:///d:/study/Diffip/llm_migration_v5/sota_scores/matched_rule.json)、[camouflage_test.json](file:///d:/study/Diffip/llm_migration_v5/sota_scores/camouflage_test.json)、[cross_base_diagnosis.json](file:///d:/study/Diffip/llm_migration_v5/sota_scores/cross_base_diagnosis.json)）+ **Stage 0** 受控消融（[Stage0_干净输入与局部响应间隔_20261130.md](file:///d:/study/Diffip/llm_migration_v5/docs/Stage0_干净输入与局部响应间隔_20261130.md)）+ **Section III 源码审计备注**（[SectionIII_诚实版备注_20261130.md](file:///d:/study/Diffip/llm_migration_v5/docs/SectionIII_诚实版备注_20261130.md)）。  
> **明确排除项**：`llm_migration_v6` 的 Stage 1 词锚 CRN 探索试验因语义趋同与非有限激活中止，**不进入论文主结论与任何贡献宣称**。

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

3. **解决部署落地的两个 LLM 原生统计突破（禁止写成“扩散迁移修补”）**
   - **发现并消除跨提示词难度共变（$r = 0.9556$）**：在多领域提示集上，微调子模型与无关负模型的原始对齐分呈现出强正相关（$r = 0.9556$，且与文本长度无关 $r = 0.022$），导致固定全局阈值或减常数均值退化为 $\mathrm{AUC} = 0.702$。**`LLMIP`** 通过**同 prompt、同随机种子锚点差分** $\Delta_{x,k}(A; R, M) = S_{x,k}(A, M) - S_{x,k}(R, M)$ 消除提示词难度混杂因子，在 `Llama-2-7B` 的 20 方向零泄漏跨负例校准下将 AUC 提升至 **`0.9998`**、准确率达 **`99.04%`**（$S$ 口径 `11409/11520`，`18/20` 方向通过，`2.58%` FPR；对比单标量基线在同规则下触发 `50.00%` FPR）。
   - **发现并消除跨架构 $10^5$ 倍层激活能量悬殊**：不同基座家族中间层隐藏状态方差相差约 5 个数量级（如 `Qwen3-8B` 中层能量剧增、`MPT-7B` 能量极小），导致未归一化残差 MSE 无法跨家族设置统一标尺。**`LLMIP`** 提出以受害源模型层方差归一化残差（即裁剪后的未解释方差比 $1 - R_\ell^2$）构造有界分数 $S_{x,k}^{\mathrm{norm}} \in [\exp(-1), 1] \approx [0.3679, 1]$，将所有跨家族无关基线统一锁定在 **`0.376–0.379`** 水平线上，在四大异构底座（`Llama-2-7B`、`Meta-Llama-3-8B`、`Qwen3-8B-Base`、`MPT-7B`）上取得 **`0.9995 / 0.9999 / 0.9999 / 0.9757`**（即主表展示的 `1.000 / 1.000 / 1.000 / 0.976`）平均提示级 AUC。

> **英文摘要/引言可用核心定位句**：
> *"We propose **LLMIP**, a post-hoc, training-free LLM fingerprinting framework grounded in **first-order local perturbation geometry**. Without reading raw weight tensors or modifying training, **LLMIP** probes input--hidden Jacobian manifolds via paired continuous-embedding micro-perturbations, eliminates orthogonal and channel-scale symmetries through closed-form ALS Procrustes alignment in an 8-D subspace (16--32 KB/probe), and cancels prompt-difficulty covariance ($r=0.9556$) and five-order cross-architecture variance gaps via same-prompt anchor margins and bounded $1-R_\ell^2$ normalization."*

---

## 二、 2024–2026 顶会四大路线横向对比矩阵（实测铁证，零夸大）

| 现有范式与顶会代表作 | 该路线的固有局限（审稿人共识痛点） | `LLMIP` 的真实优势（全部由仓库实测数据支撑） | 诚实前提 / 对比红线 |
| :--- | :--- | :--- | :--- |
| **1. 主动水印 / 后门触发器**<br>`IF` (NAACL'24)、`TRAP` (ACL'24)、`Chain & Hash` (ICLR'26) | 必须在训练/微调阶段侵入式注入信号；会损失或扰动良性性能；无法保护已发布开源模型；面临微调/擦除攻击（如 `MEraser`, ACL'25） | **完全事后、零训练、零改权重**：对已开源遗留底座即插即用，不改变任何参数与生成分布 | 需待测模型的前向隐藏层（`inputs_embeds` + 残差 hook）访问权 |
| **2. 黑盒查询 / 输出统计**<br>`LLMmap` (USENIX Sec'25)、`Independence Tests` (ICML'25)、`ProFLingo`、`RoFL` | 依赖多轮自回归采样或词表分布统计，推理开销高，易受解码温度、系统提示词和输出后处理扰动 | **非自回归 32 条短探针前向**（单次前向取池化轨迹）：不受采样解码策略与输出模板干扰；`INT4`/`INT8` 量化与 50% 剪枝下均值 AUC 均为 **`1.000`** | 属于灰盒/白盒前向表征审计，不替代纯 API 黑盒调用场景 |
| **3. 静态权重 / 谱不变量**<br>`HuRef` (NeurIPS'24)、`AWM` (ICLR'26)、`GhostSpec` (AAAI'26 Oral) | ① 必须直接解析 GB 级原始权重矩阵，依赖 Q/K/V/MLP 架构映射；② 在**各向异性通道缩放**及**带非均匀 RMSNorm ($\gamma'$) 补偿的正交旋转**下崩溃（`GhostSpec` 依赖 $W_q W_k^\top, W_v W_o^\top$ 静态乘积谱，若不先抵消非均匀 $\gamma'$ 同样失真）；③ 单标量指纹无提示分布轴，零裕度锚点减法触发 `50.00%` 开集 FPR | ① **零权重读取**：仅挂 4 层前向 hook；<br>② **极小存储与快 5.6–16.4× 在线审计**：单探针 `16–32 KB`（全量 `32×3` 为 `1.5/3.0 MB`），在线 CPU **`16.42 s`**（[section5_empirical_results.tex](file:///d:/study/Diffip/paper_overleaf/drafts/section5_empirical_results.tex#L269)，或伪装对单测 `17.0 s`），对比 `HuRef` `12.0 MB / 91.73 s`、`AWM` 读 `2,304.0 MB` 权重 / `268.71 s`；<br>③ **抗白盒伪装**：[camouflage_test.json](file:///d:/study/Diffip/llm_migration_v5/sota_scores/camouflage_test.json) 显示 `Aniso-Scale / Rot+RMSNorm` 下 `HuRef` 跌至 **`0.315 / 0.525`**、`AWM` 跌至 **`0.218 / 0.036`**，而 `LLMIP` 保持 **`0.603 / 0.620`**（归一化保留 **`97.7%`**、原始保留 **`99.8%`**，稳居 `0.378` 无关底线之上）；<br>④ **20 方向开集校准**：同规则下通过 **`18/20`**（FPR `2.58%`），单标量 `HuRef` 仅 `7/20`、`AWM` 仅 `9/20`（两者 FPR 均为 `50.00%`） | **① 严禁再说 HuRef/AWM 在领域 CPT 上退化**（实测 4 基座主表中二者 Domain AUC 均为 `1.000`）；<br>② 旋转抗性仅在**表示层 / 嵌入与探针对齐同一 $Q$** 下成立（不宣称盲输入端 `embed_tokens` 旋转不变） |
| **4. 零阶干净激活表征**<br>`REEF` (ICLR'25) | ① 受限于宏观语义趋同（Platonic Representation），无关模型在干净文本上高分拥挤、`Llama-1-7B` 等同词表/相近分布模型出现假阳性倒挂；② 跨底座在剪枝（`0.799 ± 0.137`，$\Delta=-0.045$）与量化（`0.915 ± 0.091`）上明显掉点；③ 线性 CKA 对各向异性对角缩放不具不变性，伪装后跌破自身负例上限；④ 全样本激活存档体积达 `100.0 MB` | ① **Stage 0 同提示/同层/同池化受控消融**（[Stage0_干净输入与局部响应间隔_20261130.md](file:///d:/study/Diffip/llm_migration_v5/docs/Stage0_干净输入与局部响应间隔_20261130.md)）：去掉第 0 个干净样本后，`CKA-std` 正负类分离间隔扩大 **8.3 倍**（`C32` `0.0462` → `Residual` `0.3831`），独立 `Llama-1-7B` 的 `CKA-std` 虚高分从 **`0.9355` 降至 `0.2487`**；Q2 实验 D（`Qwen2.5-7B ↔ Llama-3-8B`）在仅用 `Residual`（$N=127$）时 **6/6 全部通过**（AUC `0.9997–1.0000`）；<br>② **4 基座 × 4 衍生 SOTA 主表**（[main_table_and_efficiency.md](file:///d:/study/Diffip/llm_migration_v5/sota_scores/main_table_and_efficiency.md)）：剪枝 **`1.000` vs `0.799`**、量化 **`1.000` vs `0.915`**、微调 **`1.000` vs `0.982`**、领域 **`0.976` vs `0.964`**；<br>③ **20 方向开集校准**：`18/20` (`99.04%`) vs `REEF` 种子规则 `2/20` (`81.67%`, FPR `50%`) / 提示规则 `6/20` (`80.43%`)；<br>④ **存储体积小 33–67 倍**：全量档案 `1.5–3.0 MB` vs `REEF 100.0 MB` | **诚实说明 Stage 0 细节**：在 32 条探针上 `CKA-center` 已经有一定可分性（`C32` `0.3993` → `Residual` `0.4063`），局部位移主要把极度拥挤的 `CKA-std` 间隔拉开 8.3 倍并压低 `Llama-1` 假阳性；另外如实披露 `LLMIP` 离线一次性需 `4,096` 次批次前向 vs `REEF` `200` 次前向，在线则靠压缩投影实现轻量对比 |

---

## 三、 Section III 已锁定的诚实口径与工程规范

按确认后的方案，**Section III 采用“紧凑工程叙事 + 坦诚双标尺”，不重跑任何 7B 实验**，严格对齐 [SectionIII_诚实版备注_20261130.md](file:///d:/study/Diffip/llm_migration_v5/docs/SectionIII_诚实版备注_20261130.md)：

1. **计算不变性的三条前提（直接写入 Section III 正文，不硬凑 `Proposition` 环境）**
   - **通道置换**：RMSNorm 增益向量必须随通道下标同步置换；
   - **一般正交旋转**：须先将非均匀 RMSNorm 增益 $\gamma'$ 折叠为单位增益（置 1）；
   - **探针对齐前提**：输入嵌入与微扰探针（或中间激活读取坐标）必须右乘同一个正交矩阵 $Q$。

2. **双标尺（$S$ 与 $S^{\mathrm{norm}}$）如实披露、各自对应正确表格**
   - 明确写明 $S = \exp(-\mathrm{mean}\, J^\star)$ 与 $S^{\mathrm{norm}} = \exp(-\mathrm{mean}\, \phi)$ 是**两个不同估计量**（第 0 槽位受害侧 PCA 能量中位数仅 `1.41e-4`，中间槽约 `2.4–2.5`，故两者给各深度的投票权重不同）：
     - **20 方向原始分 $S$**：`11409/11520`（`99.04%` Acc，`18/20` 通过，假阳 `33/1280` [`2.58%`]，漏报 `78`，均值 AUC `0.999817`；失败 2 方向为 `Qwen2.5 → MPT`、`Llama-3 → MPT`）。
     - **20 方向归一化分 $S^{\mathrm{norm}}$**：`11493/11520`，`18/20` 通过，假阳 `27/1280`，漏报 `0`（`10240/10240` 全召回），`20/20` 方向 AUC 均 `1.0`（失败 2 方向为 `Llama-3 → Baichuan`、`MPT → Baichuan`）。
     - **4 基座 × 4 衍生主表 & 跨基座矩阵**：全部使用 **$S^{\mathrm{norm}}$**。

3. **求解器与校准协议如实披露**
   - **PCA 求解器**：记录使用的是 `scikit-learn` 默认 `svd_solver="auto"`（在 `512 × {3584, 4096}` 形状、取 `d=8` 时走不设种子的 randomized range finder；已验证相对固定种子/精确 Gram 主成分最大漂移仅 `4.7e-4`，**不改变 11,520 次判决中的任何一票**）。
   - **ALS 求解器**：正交 Procrustes + 无约束对角缩放 $s_\ell \in \mathbb{R}^d$（实测 13 模型 1,248 对 4,992 块拟合中 $s_\ell$ 全非负），容差 `1e-8`、上限 `T_max = 100` 步（如实说明 `1727/4992` 个块在 100 步时未达 `1e-8`，是已实现截断协议的一部分）。
   - **无动态规划**：明确说明底层库中的跨层动态规划（DP）**未在 LLM 评分中调用**（按 `even4` 固定槽位一一对齐）。
   - **无 split-conformal 有限样本保证**：发布承诺是探针日程 + 注册参考云，同一 32 条提示的不同种子不满足可交换性，不宣称 `1/33` split-conformal 有限样本 FPR 界。
   - **CRN 边界**：仅在词表切分长度与宽度 $(T_p, D)$ 一致时逐元素共享同一噪声张量；跨词表模型按抽取序号 $j \leftrightarrow j$ 配对（Procrustes 样本配对假设）。

4. **Limitations / Scope Boundaries 集中披露项**
   - **合成网反例与未对齐边界**：探针未随 $Q$ 旋转（FVU `0.778`, $S^{\mathrm{norm}}=0.459$）、未折叠非均匀增益下的正交旋转（`0.180`）、固定嵌入旋转（`0.807`）、折叠正对角缩放（`0.439–0.567`），以及 `bfloat16` 下稠密正交的数值误差（单次前向 FVU `0.196` vs `float32 3.9e-10`）。
   - **坐标 $\tanh$ 边界**：在 $\sigma = 2\times 10^{-3}$ 尺度下坐标级 $\tanh$ 近似恒等，**不能**宣称已经验证了强非线性自适应雅可比平滑攻击。
   - **三项固有物理局限**：(1) 无参数继承的纯黑盒输出蒸馏（从头初始化学生模型）；(2) 激进通道剪宽（如 `Sheared-LLaMA-1.3B/2.7B`）；(3) 词表重构导致序列长度 $T_p$ 整体偏移。

---

## 四、 防审稿人抓包“十大禁用红线”（Checklist）

在最终定稿与返修中，以下表述**一律禁用**：

1. **禁止说“将扩散模型的 DiffIP 迁移/适配/参考到 LLM”**——仅在 Related Work 客观平实引用一句 `Li2025DiffIP` 作为早期在视觉生成模型上探索表征扰动的工作，全文立论与贡献完全基于 LLM 原生问题。
2. **禁止在正文中保留 `DiffIP-LLM` 命名**——统一替换为 **`LLMIP`**。
3. **禁止宣称“HuRef 和 AWM 在领域持续预训练（CPT）下急剧退化”**——我们自己的实测表格中二者 Domain AUC 均为 `1.000`。
4. **禁止宣称“$GL(d)$ 仿射不变”**——实测特征空间对角缩放、以及折叠后的环境正对角缩放均不被完全吸收。
5. **禁止宣称“盲输入端 `embed_tokens` 正交旋转不变”**——必须写明“嵌入与探针（或表示空间）同步对齐同一 $Q$”的前提。
6. **禁止将单调动态规划（DP）写进 LLM 打分流程**。
7. **禁止宣称“split-conformal 有限样本 FPR 保证”**。
8. **禁止宣称“ALS 在 100 步内保证全部收敛到全局最优”**——写明 `T_max=100` 截断与局部交替最小二乘。
9. **禁止把坐标级 $\tanh$ 的近恒等结果写成“证明了抵御自适应雅可比平滑攻击”**。
10. **禁止把 `S`（原始分）与 `S_norm`（方差归一化分）混为一谈，或把 `v6`（Stage 1 词锚探索）结果写入论文主宣称**。

---

## 五、 待你确认后的下一步执行清单（修改论文与图 1）

若你审阅本总纲无异议，下一步我将**不动任何 `llm_migration_v4/v5/v6` 实验算法、随机种子或冻结 JSON**，仅精准改造以下论文资产并校验编译：

1. **[main.tex](file:///d:/study/Diffip/paper_overleaf/main.tex)**：
   - 第 28、37 行及全文：方法名 `DiffIP-LLM` $\rightarrow$ **`LLMIP`**；
   - Abstract（第 42 行）& Introduction（第 53–62 行）：重写为 **LLM 原生第一性原理立论**（删掉 *"transferring perturbation geometry from diffusion models"* 叙事），融入 **Stage 0** 受控消融亮点、**GhostSpec (AAAI'26)** 在引言/相关工作中的位置（已有 BibTeX Key `Wang2026GhostSpec`）、以及对权重派精确无误的三大真优势；
   - Background & Section III（第 68–238 行）：按 [SectionIII_诚实版备注_20261130.md](file:///d:/study/Diffip/llm_migration_v5/docs/SectionIII_诚实版备注_20261130.md) 落实紧凑工程叙事、三条不变性前提、双标尺 $S$ / $S^{\mathrm{norm}}$ 说明、`auto` SVD / `T_max=100` 如实披露；
   - Limitations / Conclusion：集中纳入未对齐反例摘要、$\tanh$ 边界及三项固有物理局限。
2. **[intro_bilingual.tex](file:///d:/study/Diffip/paper_overleaf/drafts/intro_bilingual.tex)**：
   - 同步清理第 15 行错误的 CPT 退化宣称、第 24 行升级为 Stage 0 受控消融 + 4 基座剪枝量化对比、第 43 行去除 DiffIP 迁移表述并改名 **`LLMIP`**。
3. **[plot_fig1_intro_motivation.py](file:///d:/study/Diffip/llm_migration_v5/paper_figures/plot_fig1_intro_motivation.py)**：
   - 将第 19、52、55、92、103 行的 `"DiffIP-LLM"` 替换为 `"LLMIP"`，重生成并同步更新 `paper_overleaf/figures/fig1_intro_motivation.pdf`（其余图脚本经检索仅 `plot_fig2_principle_subspace.py` 注释中有 `DiffIP-LLM`，图面本身不含旧名；生成前顺带目检 `fig1_method_overview.pdf` 与 `fig_manifold_jacobian.pdf` 确认图内无残留字样）。
4. **[references.bib](file:///d:/study/Diffip/paper_overleaf/references.bib)**：
   - `Wang2026GhostSpec`（AAAI'26）与 `Zhu2025Independence`（ICML'25）已入库；如需在 Related Work 增加 `Chain & Hash` (ICLR'26) 或 `ProFLingo` / `RoFL`，再补齐核实后的 BibTeX 条目。

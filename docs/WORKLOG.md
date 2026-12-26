# WORKLOG

实验工作日志。每条记录一个问题、做法、证据、结论，以及产物在哪。目的是一年后还能查清「这个数为什么是这样」。

---

## 2026-12-26 · 5090 实测核清三项服务器异常并落地 `v8` `d_flip_aligned` / `aligned_vote`

### 三项数据异常全部核清（`experiments/v5/scripts/diagnose_p0_anomalies.py` + GPU 3 重采）

1. **`OpenChat-3.5` vs `Starling-7B` — 并非缓存文件重复**：GPU 3 重新采集 `feats_v5_reef/reef_acts/p0_neg_{openchat_3_5,starling_7b}.npz`（不同 SHA256：`cbd5431e...` vs `15986364...`，`max_abs_diff=21.25`）。逐层差分证实 `Starling-LM-7B-alpha` 冻结了与 `openchat_3.5` 逐位一致的第 `0–29` 层（30/32 层 `max_abs_diff=0`），仅第 `30–31` 层发生更新（L30 `4.51`、L31 `21.25`）。因此固定 Layer-18 的 REEF CKA 天然逐位一致（冻结 CPU `v5` 为 `0.9530861985045238`，GPU 3 CUDA 为 `0.9529961191868497`），而 `even4=[0,10,21,31]` 的 LLMIP（`0.3779` vs `0.3778`）与末两层 HuRef（差 `4.45e-5`）可自然区分。冻结 `p0_expanded_pool_result.json` 维持原 CPU 口径不变，并同步更新 `check_paper_chapter.py`、`实验章节.md` 与论文正文。
2. **`Abel-7B-002` — 实为 Mistral 架构**：`/data/luo_lixuan/llms/Abel-7B-002/config.json` 为 `MistralForCausalLM`（`model_type='mistral'`, `vocab_size=32032`），非 `Llama-2` 底座；解释了 LLMIP/REEF/HuRef/AWM 四法全判无关。
3. **`FuseLLM-7B` — 现存 `v8` 缓存一致指向真实 Llama-2 谱系**：`/data/luo_lixuan/llms/FuseLLM-7B/config.json` 为 `LlamaForCausalLM`（`vocab_size=32000`, `_name_or_path='meta-llama/Llama-2-7b-hf'`）；`feats_v8_deepjudge/feats_FuseLLM-7B.npz` 与 `feats_v8_panel/FuseLLM-7B.npz` 逐位一致（SHA256 `1affbb9d41716b4a`），实测 `S_norm=0.764697`、`d_flip_aligned=0.230259`、Pearson `0.9923`。冻结 `v5` Nov-26（`37a7903`，早于 `f03a603`）记录的 `0.3767` 对应旧缓存 `p0_pos_fusellm_7b.npz` 已不在磁盘上。

### `v8` `step0_score.py` + `step3_rough.py` 真实特征缓存实测结果

- 在 5090 真实特征缓存上运行完成，已将产物同步至 `experiments/v8/results/step0/`（含 `dist_d_flip_aligned.png`）与 `experiments/v8/results/step3_rough/step3_rough.json`；旧指标 `d_geo`/`S_norm`/`d_flip`/`d_JSD` 与历史冻结值一致（误差 `<1e-15`）。
- **`d_flip_aligned` 关键读数**：`rot_rmsnorm` 由旧 `d_flip=0.538684`（掉票）降至 **`0.290131`**；`qwen25`（`D=3584`）由 `null` 恢复有效读数 **`0.455657`**；负例带 `[0.455657, 0.468153]`，正例 `fine_tune=0.282560`、`fusellm=0.230259`、`llemma=0.394334`、`codellama=0.409264`、`abel=0.444679`。
- **`aligned_vote` 三票判决**：`auc_vote=1.0`，`negative_false_copy=[]`；**`rot_rmsnorm` 由 `1/3 (false)` 翻正为 `2/3 (true)`**；`d_flip_aligned` 单项间隔 **`+0.010978`**（唯一正间隔指标；剔除 Mistral 架构 `abel` 后间隔达 `+0.046393`）。

---

## 2026-12-21 / 2026-12-25 · 负结果入库（`98738f7`）、数据异常排查与 `aligned_flip_distance` 实现

### 本轮记录（commit `98738f7` / `76bb17e`）

- **角落神经元探测**（`experiments/v4/results/exp_corner_neuron_result.json`）：`corner_jaccard` 间隔 `0.306817`、`corner_corr` 间隔 `0.931963`，均低于干净激活基线 `clean_corr` 的 `1.000843`；未提供额外区分度。
- **v8 `-log` 距离与粗版三票**（`experiments/v8/validate_decision_results.json`、`step0/step0_distances.json`、`step3_rough/step3_rough.json`）：`neglog_median` 操作点 `tp=6, fp=0, sheared=1`；旧版 `step3_rough` 中 `rot_rmsnorm` 仅 `1/3`（`d_geo=0.488959` true、`d_flip=0.538684 > tau 0.533003` false、`d_JSD=0.251182 > tau 0.132475` false），`abel` 仅 `1/3`，且 `d_flip` 在 `qwen25`（`D_sus != D_vic`）上为 `null`。详见 [`docs/实验结果总账.md`](实验结果总账.md) #19–#21。
- **`aligned_flip_distance` 工程实现**（`76bb17e`）：在 `src/llmip/core/scoring.py` 新增并导出 `aligned_flip_distance(suspect_seq, victim_seq, n_components=8)`，接入 `experiments/v8/step0_score.py` 与 `experiments/v8/step3_rough.py`（已于 2026-12-26 在 5090 真实特征缓存完成验证，见上条）。

---

## 2026-12-18 · 反事实提示词探针（AttnDiff 语义冲突对）

### 问题

LLMIP 的 32 条探针提示全是干净中性文本。姊妹项目 AttnDiff 用「事实陈述 ↔ 最小语义翻转的反事实陈述」配对（如 `will never intersect` → `will always intersect`）构造探针。要回答：把干净提示换成反事实提示，微扰几何指纹的正负分离是否改变？

### 做法

三臂对照（`experiments/v4/scripts/exp_cf_prompts.py`，collect/score/report 三个子命令）：

- `clean`：原 32 条干净提示（基线）；
- `orig`：AttnDiff 的事实陈述侧；
- `cf`：**反事实陈述**侧（corrupted，最小语义翻转）。

提示集取自 `~/work/AttnDiff/dataset/dataset_120.json`，按 5 主题（数学/编程/经济/医学/日常）分层抽 32 对，落盘 `experiments/v4/datasets/prompts_attndiff_pairs.json`。协议与 v4 冻结版一致（σ=2e-3、SEED_SETS 3 组、N_MAX=128、even4、PCA+ALS、S=exp(−mean FVU)），噪声仍在 CPU 用冻结生成器抽取、前向走 GPU（v7 `collect_missing.py` 模式）。面板：victim + fine_tune + derivative_cn（正）+ qwen2.5-7B / llama3-8B / llama1-7B（负）。特征写 `/data/lushunxin_data/outputs/diffip/feats_v4_cfexp/{clean,orig,cf}/`，只写新路径。

### 结果

N=128、d=8（跨 32 提示 × 3 seeds 均值）：

| 模型 | clean | orig（事实） | cf（反事实） |
|---|---|---|---|
| fine_tune | 0.365 | 0.752 | 0.753 |
| derivative_cn | 0.312 | 0.748 | 0.749 |
| neg_qwen2_5_7b | 0.255 | 0.691 | 0.697 |
| neg_llama3_8b | 0.255 | 0.692 | 0.697 |
| neg_llama1_7b | 0.254 | 0.691 | 0.697 |
| **正负间隔（min正−max负）** | **0.057** | **0.056** | **0.052** |

1. **换反事实提示不影响判定**：三臂间隔几乎持平（0.057 / 0.056 / 0.052）；cf 比同句式事实版少 ~0.004，约 1 个 seed 噪声量级。低 N 时（N=20）cf 甚至略好于 orig（0.034 vs 0.031）。
2. **陈述句式抬高全体绝对相似度 ~0.39（正负同涨）**：orig/cf 两臂全体从 0.25–0.37 涨到 0.69–0.75——这就是已知的跨提示难度共变；间隔/裕度口径不受影响，佐证绝对分不能直接当判据。
3. **干净臂复现校验通过**：GPU 采集的 clean 臂与历史 CPU 基线吻合到 seed 噪声量级（per-seed 均值差 ≤0.005，约 1/2 seed std；fine_tune 均值 0.3652 vs 0.3634，间隔 0.0574 vs 0.0574）——「CPU 抽噪声 + GPU 前向」可与冻结协议对照，但**不是逐位一致**（bf16 前向存在跨设备数值漂移，同轮对照内 victim 与 suspects 必须走同一采集路径）。

### 产物

| 文件 | 内容 |
|---|---|
| `experiments/v4/scripts/exp_cf_prompts.py` | 三臂 collect/score/report 驱动 |
| `experiments/v4/datasets/prompts_attndiff_pairs.json` | 32 对语义冲突提示（topic 分层，源自 AttnDiff dataset_120） |
| `experiments/v4/results/exp_cf_prompts_result.json` | 全量行数据 + 分臂汇总 + 历史基线对照 |
| `/data/lushunxin_data/outputs/diffip/feats_v4_cfexp/{clean,orig,cf}/` | 三臂特征（新路径，未触碰既有 feats*/scores*） |

### 坑（供后来者）

1. **绝对相似度受提示句式主导**：同为 7B 谱系面板，陈述句提示把正负分一起抬高 ~0.39。任何跨提示集比较只能看间隔/裕度，不能比绝对分。
2. **`common.build_main` 解包 bug（已修）**：普通分支返回 4 元组但 `collect.py` 解包 5 个（`weight_perm`/`prune_dpoff` 分支返回 5 元组，而 `v5/collect_reef.py` 解包 4 个）——两边都会崩。现统一 5 元组 `(model, tok, embed_fn, perm_idx, kept_layers)`，回归测试 `tests/test_build_main.py`。
3. **scoring 池别开 BLAS 多线程**：PCA 的 `svd_solver="full"` 在多进程 worker 里各开满线程会把机器打到 load 500+，job 吞吐反而掉到个位数；worker 设 `OMP_NUM_THREADS=1` 后 5760 jobs / 12 workers ≈ 6 分钟。

---

### 问题

判定层不能手调阈值。旧 τ 法（校准裕度最大值 + 0.002）答不出「τ 凭什么是 max」「0.002 从哪来」「巧合怎么排除」。更糟的是 EAPT v1（行对应置换）已被证伪：双方收到同一批噪声 ε_j，任意两模型的配对响应天然相关，无关对 llama1×llama2 打分 0.857、z≈200σ，和真衍生一样"显著"——行置换只能体检探针，不能判谱系。

### 做法

EAPT v2：**陪审团标签可交换置换**。证据量 δ = q(嫌疑, victim) − max_k q(陪审团_k, victim)，逐 (提示词, 种子) 块保留；H0 下 {嫌疑 ∪ 陪审团} 标签块内可交换，B=999 重排重算 T = mean δ，p = (1+#{T_置换 ≥ T_观测})/(1+B)。判决 `derived ⟺ 双视角(std/corr) 都 p ≤ 0.01 且 效应量 > 0`，无经验常数。5 探测配置（brd/tok × raw/white × σ_rel∈{0.02,0.05,0.10}）× 9 模型对，32 提示 × 3 种子 × even4 × N=128，victim = Llama-2-7B，陪审团 = {llama1, qwen2.5, llama3, mpt}。

### 结果

完整数值见 `experiments/v7/results/eapt_<variant>.json` 与验证表 `eapt_report.md`。要点：

| 嫌疑 | 性质 | 五配置判定 |
|---|---|---|
| M1_chat / M3_codellama / M4_sheared | 真衍生 | **derived 5/5** |
| M2_chinese | 真衍生 | inconclusive 4/5（仅 tok_raw_0.05 抓到，效应量 +0.136） |
| M5_llama1 | 无关 | **derived 5/5（误报）** |
| M6_qwen2.5 / M7_llama3 / M8_mpt | 无关 | unrelated |

- **llama1 是硬负例**：探测分 0.812 高于 M2（0.790），池内压不掉。**llama3 近亲假设被证伪**：score(M7, victim) ≈ 0.377 ≈ 打乱地板 0.374，tokenizer 大改后离 llama2 意外地远，救不了场。唯一出路是池内加 llama2 同族近亲（如 llama2-13b），或在论文里把"近亲误报"写成诚实边界。
- **M2 是硬正例**：分数低于最像的无关 → 判决只能"存疑"；tok 探测模式是唯一抓到它的配置——**探测模式是硬正例的功效旋钮**。
- **近零效应抖动**：M5×M6 交叉对效应量 ±0.001，符号门在噪声里翻转（3/5 配置误翻 derived）；后续需加最小效应量下限。
- 汇总抓取率 75%（tok 配置 100%），误报率 20–40%（全部源自 llama1 及其零效应交叉对）。旧 τ 法对照：同样误判 llama1，且在方向 (R=M6,C=M5) 因 τ=+0.48 全灭。
- M9 internlm2 提取失败：transformers 5.20 / torch 2.14 / bf16 下前向约 L19 起确定性 NaN（自定义建模兼容问题），暂弃，4 人陪审团已可用。

### 产物

| 文件 | 内容 |
|---|---|
| [`docs/EAPT检测方案与验证说明.md`](EAPT检测方案与验证说明.md) | 检测原理、判定演进（τ → v1 → v2）、结果与边界的总说明 |
| `diffip/eapt.py` | 统计原语（`label_perm_test` 等） |
| `experiments/v7/`（`eapt_eval.py`、`report.py`、`eapt_selftest.py` 等） | 驱动、报告、自测（6 项断言全绿） |
| `experiments/v7/results/eapt_*.json`、`eapt_report.md` | 5 配置全量数值与验证表 |
| `experiments/v7/heldout_standard.{md,py}` | 留出集判定标准（奇偶行样本外 FVU + 难负例裕度 + bootstrap p） |
| `experiments/v5/scripts/exp_usable_pool.py`、`exp_ceiling.py` | 判定规则预注册扫池与 close-ceiling 对照 |

### 坑（供后来者）

1. **行对应置换不能当零分布**：配对微扰信号天然存在，无关对也 z≈200σ。它只配做 G4 探针有效性诊断（零分布均值须贴 0.374 地板）。
2. **效应量符号门没有死区**：零效应交叉对会在噪声里翻转符号，必须配最小效应量下限或不确定区间。

---

## 2026-12-11 · K×d 二维扫参：探针层数与 PCA 秩的冻结依据

### 问题

论文里的 `even4`（4 层）与 `d=8` 一直是 0.5B 阶段冻结的协议常数，7B 上没有重新论证过。此前的单维扫参已知两件事：

- `d=8` 不是性能峰值。`results/exp_dim_result.json` 里 d ∈ {8,10,15,20,30,40} 全部通过，d=40 的 margin 还略高（0.0980 对 0.0919），8 只是最小的够用维。
- 层数不是越多越好。`results/exp_layers_result.json` 里 even4（margin 0.0919）优于 uniform8（0.0662），而 all-32（0.0432）与 last4（0.0326）直接不通过。

但两个旋钮从没**同时**扫过，也没量过判别力指标。要回答：能不能改，改成多少，判别衍生模型与无关模型的能力是升是降。

### 控制变量

只让 (K, d) 变，其余全部锁死：

| 项 | 值 |
|---|---|
| N 探针样本数 | 128 |
| σ 扰动幅度 | 2e-3 |
| 种子组 | [123, 1123, 2123] |
| prompt | 固定 32 条 |
| 特征来源 | `feats_all/` 全层切片（同一份缓存） |
| PCA 随机种子 | 0（见下） |
| 层位置规则 | `even_layers(<该模型深度>, K)`，两侧按位置配对 |
| 打分公式 | `exp(-mean_ℓ d_ℓ)`，`d_ℓ` = ALS 残差 / N |
| 判定算术 | 复用 `exp_layers.direction`，与冻结结果同口径 |

注意层深度不统一：`neg_qwen2_5_7b` 只有 28 层，其余为 32 层。层下标必须按各自深度算（qwen 取 `[0,9,18,27]`，victim 取 `[0,10,21,31]`），否则越界。

### 网格与指标

- K ∈ {2, 3, 4, 5, 6, 8}，d ∈ {4, 8, 12, 20, 32}，共 30 格
- 正例 = `neg_pruned_sparsegpt`（同底座剪枝）+ `fine_tune` + `rep_perm` + `scale`
- 无关 = `qwen2.5-7B`、`llama3-8B`、`llama1-7B`、`baichuan-7B`、`mpt-7B` 五台
- 每格输出：SFT recall、strong recall、FPR、margin ± std、AUC、TPR@5%FPR、TPR@10%FPR、分离度 sep = 正例中位裕度 − 无关中位裕度、逐个无关模型的 AUC

### 对齐校验（口径可信的前提）

用 `exp_layers.py` 当年的阵容跑 K=4/d=8，与冻结 `results/exp_layers_result.json` 的 control 格比对：

| | 本轮 | 冻结 | 差 |
|---|---|---|---|
| margin | 0.0918538379 | 0.0918538379 | 0.000e+00 |
| std | 0.0798638542 | 0.0798638542 | 0.000e+00 |
| 方向 1 τ | 0.01608584 | 0.01608584 | 0 |
| 方向 2 τ | 0.01356463 | 0.01356463 | 0 |
| SFT recall | 0.987 | 0.987 | 同 |

**逐位一致。** 另外 K=8/d=8 的 SFT recall 得 0.958，与论文散文里 `Uniform-8` 那个数相同。所以 30 格的数字可与冻结结果和论文并列。

### 结果

完整 30 格见 `results/exp_kd_grid_result.json`。要点：

**维度是单向的，很快饱和。** 跨 K 平均：

| d | 平均 AUC | 最差 AUC | 平均 margin |
|---|---|---|---|
| 4 | 0.9790 | 0.9590 | +0.0786 |
| 8 | 0.9990 | 0.9974 | +0.0819 |
| 12 | 0.9989 | 0.9974 | +0.0877 |
| 20 | 0.9991 | 0.9979 | +0.0916 |
| 32 | 0.9991 | 0.9980 | +0.0963 |

d=4 是悬崖（AUC 掉到 0.959–0.985，K≥5 时三格直接不通过）。d≥8 之后 AUC 就平了，再加维度只买到 margin，不买到判别力。

**层数有峰，在 3 到 4 之间。** 跨 d 平均：

| K | 平均 AUC | 平均 margin | std 区间 |
|---|---|---|---|
| 2 | 0.9951 | +0.0833 | 0.049–0.055 |
| 3 | 0.9998 | **+0.0995** | 0.090–0.106 |
| 4 | **0.9999** | +0.0934 | 0.077–0.089 |
| 5 | 0.9933 | +0.0889 | 0.076–0.094 |
| 6 | 0.9909 | +0.0813 | 0.075–0.090 |
| 8 | 0.9912 | +0.0769 | 0.073–0.084 |

K=3 给最大的裕度和分离度，K=4 给最高的 AUC 和明显更小的方差。K≥5 一路稀释。机制与此前 32 层失败同源：`S = exp(-mean_ℓ d_ℓ)` 对层数取平均，无谱系信号的层会把有信号的层摊薄。

**K=3/d=8 对 K=4/d=8 的取舍：**

| | K=3 d=8 | K=4 d=8（默认） |
|---|---|---|
| SFT recall | 1.000 | 0.987 |
| strong recall | 0.977 | 1.000 |
| margin | +0.0975 | +0.0919 |
| std | 0.0935 | 0.0799 |
| AUC | 0.9998 | 0.9997 |
| sep | **+0.1285** | +0.1150 |
| FPR | 0.000 | 0.008 |

K=3 分离度高 12%，裕度高 6%，AUC 几乎持平；代价是方差大 17%，且 strong recall 略低（0.977 对 1.000）。

**5 格不通过，规律干净：**

- d=4 且 K∈{5,6,8}：两个方向都失败（维度不够，层数一多撑不住）
- K=2 且 d∈{12,20}：单方向失败（层太少，加维度也救不回来）

d=4 且 K∈{3,4} 反而通过，说明 K=3、4 本身够强。

**难负例 llama1 在本协议下不是问题。** 逐个无关模型 AUC 全在 0.9977–1.0000，llama1 为 0.9984–0.9999。这与 v6/v7 那套探针打分下 llama1 逼近衍生水平（0.8124）形成对比——两套协议对难负例的敏感度不同，值得单独记一笔。

### 结论与决策

**冻结 K=4 / d=8。**

依据：预注册替换规则要求 margin 增益 ≥ 0.02 **且** std 不得劣化超过 0.01。全 30 格无一满足。最好的候选 K=3/d=20 增益只有 0.0104（要求的一半），且 std 劣化 0.0111，两头都不过。故 `chosen_cell` = K=4/d=8，`reason = gap_not_clear`。

补充理由：K=4/d=8 是全网格 AUC 最高（0.9997，仅次于 K=4/d=20 的 1.0000）且方差最小（0.0799）的格之一，指纹也最省（每探针 32 KB float64）。

**K=3/d=8 保留为消融对照**，其分离度优势（sep +0.1285）写入论文 `sec:ablation` 作为深度下探的证据，但不改默认。

**d 无论如何不得低于 8。**

### 产物

| 文件 | 内容 |
|---|---|
| `experiments/v4/scripts/exp_kd_grid.py` | 网格脚本（只读 `feats_all/`，只写一个新结果文件） |
| `experiments/v4/results/exp_kd_grid_result.json` | 30 格完整指标，含逐方向 τ / recall / FPR 与逐无关模型 AUC |
| `paper_overleaf/main.tex` §`sec:ablation` | 补入 Even-3 对比与 K×d 扫参结论 |

未触碰：`feats*/`、`scores*/`、`results/` 下已有文件、`experiments/v5/sota_scores/`、论文既有数字。

### 过程中的两个坑（已修，供后来者）

1. **`scores` / `scores_dim` / `scores_layers` 是符号链接**，指向 `/data/lushunxin_data/outputs/diffip/scores_v4/`。`cp -a` 复制的是链接不是内容，所谓「备份」会和原件一起被写穿。备份要用 `cp -aL`。此前因此丢失了 `scores_dim/`（11 文件）与 `scores_layers/`（6 文件）的重跑前原始打分，结论仍完整保存在 `results/*_pre_pca_fix.json` 与 git 历史 `584c79f`。
2. **PCA 必须钉住确定性。** sklearn 的 `svd_solver='auto'` 在本项目的探针形状下选 `randomized`，该求解器从 `random_state` 取随机投影；留空则吃 numpy 全局 RNG，基每次都在变，ALS 残差跟着漂。本轮数字是在 `DEFAULT_PCA_RANDOM_STATE = 0` 前提下算的。**后续更新：当前代码已改为 `svd_solver='full'`（精确 SVD，天然确定性，不再依赖 `random_state`），见 `src/llmip/core/preprocessing.py`。**

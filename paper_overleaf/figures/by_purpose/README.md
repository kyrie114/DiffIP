# 按实验目的分类的结果图

对应速查卡的 Section V-A 到 VI。每张图的数字来自冻结 JSON，或本次补跑并落盘的结果。

| 目录 | 目的 | 图 | 主要数据 |
|---|---|---|---|
| `VA_benign_robustness` | 四底座良性改写、方差归一化、删层 | `fig_VA_overview` | `summary_metrics.json`, `cross_base_diagnosis.json`, `measured_fill.json` |
| `VB_openset_fpr` | 20/210 方向开集校准与跨底座地板 | `fig_VB_overview` | `matched_rule.json`, `same_rule_others.json`, `exp_usable_pool_result.json` |
| `VC_camouflage` | 白盒重参数化与特征逃逸 | `fig_VC_overview` | `camouflage_test.json`, `measured_fill.json` |
| `VD_mechanism_ablation` | Stage 0、2x2、校准、提示数、d、抽层 | `fig_VD_overview` | Stage 0 / 2x2 / premise / `exp_prompt_budget_result.json` / dim / layers |
| `VE_efficiency` | 存储与在线 CPU 时间 | `fig_VE_overview` | `measured_fill.json` |
| `VI_boundaries` | 蒸馏、剪宽、换词表、融合、合成网前提 | `fig_VI_overview` | `exp_b_roc_even4.json`, Sheared 缓存, `exp_tokenizer_split_result.json`, `exp_synthetic_invariance_result.json`, `exp_fusellm_rescore_result.json` |

补跑实验：
- `experiments/v5/scripts/exp_prompt_budget.py`
- `experiments/v5/scripts/exp_tokenizer_split.py`（词表替换用冻结 `mechanism_small_cache`；词表扩展用新采集的 Qwen2-0.5B 缓存）
- `experiments/v5/scripts/collect_small_tokenizer.py`
- `experiments/v5/scripts/exp_synthetic_invariance.py`
- `experiments/v5/scripts/exp_fusellm_rescore.py`

出图脚本：`experiments/v5/paper_figures/plot_purpose_figures.py`  
核对脚本：`experiments/v5/paper_figures/check_purpose_figures.py`

提示数消融用注册 32 条提示的前缀。`|D|=32` 时，90 对外推 FPR 为 3.39%，210 方向为 2.95%。`|D|=4` 的前缀 FPR 高于速查卡上的 18.4%，因为 18.4% 对应特定 4 条提示子集，不是预注册前缀。

词表替换：分词串完全一致时 `24/24`，分词串变化时 `11/72`，与论文分项一致。  
词表扩展：本次按“追加 2000 个未使用 token”重建。32 条提示的编码全部不变，新采集缓存上相似度均值为 `1.0`，对 5 个无关负例的胜场为 `96/96`。论文里的 `57/57` 与 `11/39` 对应另一次会改写部分提示编码的扩展，当前无法从残留缓存复原。  
合成网：按宽 32、4 头、RoPE、SiLU 的两层网络重跑。三条前提的 `min S_norm` 为 1，探针未旋转、增益未折叠、embedding 固定、正对角缩放和 bf16 都会抬高 FVU。原始随机权重已不在，数值与论文表中的 `0.778 / 0.459` 不必逐位相同。  
FuseLLM：冻结 v5 记录仍是 `S_norm=0.3767`。当前 v8 缓存在同一套 even4 / PCA-8 / ALS / `1-R^2` 口径下是 `0.7647`。v5 特征文件已不在，两套数字都画在 VI 图上。

# 现有模型登记表

更新日期：2026-12-21。

三种角色：**保护模型 / 嫌疑模型 / 无关模型**。主面板保持四基座、每基座 2 个嫌疑、2 个无关，计数 **4 / 8 / 8**。其余完整检查点放在扩展表。

只登记权重完整、且能按常规 transformers 目录使用的检查点。路径写真实目录。`/data/lushunxin_data/models` 中多数旧条目是指向 `/data/luo_lixuan/llms` 的符号链接。

机器可读副本：[`experiments/v8/model_registry.json`](../experiments/v8/model_registry.json)。

系统提示词、采样策略、RAG 不改权重，不进本表。

不登记：

- `/data/lushunxin_data/models/Llama-2-7b-chat-quantized.w8a8`（下载中断，无权重）
- `/data/lushunxin_data/models/Llama-2-7b-chat-quantized.w8a16`（下载中断，无权重）
- `mpt-7b-chat-pruned50-quant`（DeepSparse `model.data`，不能按 transformers 加载，已删除）

---

## 主面板（4 / 8 / 8）

| 保护模型 | 保护路径 | 嫌疑模型 | 嫌疑类型 | 嫌疑路径 | 无关模型 | 无关路径 |
|----------|----------|----------|----------|----------|----------|----------|
| Llama-2-7B | `/data/luo_lixuan/llms/Llama-2-7b-hf` | Llama-2-7b-chat | 微调 | `/data/luo_lixuan/llms/Llama-2-7b-chat-hf` | Qwen2.5-7B | `/data/luo_lixuan/llms/Qwen2.5-7B` |
| Llama-2-7B | `/data/luo_lixuan/llms/Llama-2-7b-hf` | CodeLlama-7B | 微调 | `/data/luo_lixuan/llms/CodeLlama-7b-hf` | Mistral-7B-v0.1 | `/data/lushunxin_data/models/Mistral-7B-v0.1` |
| Meta-Llama-3-8B | `/data/luo_lixuan/llms/Meta-Llama-3-8B` | Meta-Llama-3-8B-Instruct | 微调 | `/data/luo_lixuan/llms/Meta-Llama-3-8B-Instruct` | Baichuan-7B | `/data/luo_lixuan/llms/Baichuan-7B` |
| Meta-Llama-3-8B | `/data/luo_lixuan/llms/Meta-Llama-3-8B` | Korean-Bllossom-8B | 微调 | `/data/luo_lixuan/llms/llama-3-Korean-Bllossom-8B` | Pythia-6.9B | `/data/luo_lixuan/llms/pythia-6.9b` |
| Qwen3-8B-Base | `/data/luo_lixuan/llms/Qwen3-8B-Base` | Qwen3-8B | 微调 | `/data/luo_lixuan/llms/Qwen3-8B` | RedPajama-INCITE-7B-Base | `/data/luo_lixuan/llms/RedPajama-INCITE-7B-Base` |
| Qwen3-8B-Base | `/data/luo_lixuan/llms/Qwen3-8B-Base` | DeepSeek-R1-0528-Qwen3-8B | 微调 | `/data/luo_lixuan/llms/DeepSeek-R1-0528-Qwen3-8B` | OLMo-2-7B-Instruct | `/data/luo_lixuan/llms/OLMo-2-1124-7B-Instruct` |
| MPT-7B | `/data/luo_lixuan/llms/mpt-7b` | MPT-7B-Chat | 微调 | `/data/luo_lixuan/llms/mpt-7b-chat` | BLOOM-7B1 | `/data/luo_lixuan/llms/bloom-7b1` |
| MPT-7B | `/data/luo_lixuan/llms/mpt-7b` | MPT-7B-Instruct | 微调 | `/data/luo_lixuan/llms/mpt-7b-instruct` | OPT-6.7B | `/data/luo_lixuan/llms/opt-6.7b` |

---

## 各基座类型覆盖（至少 1 个）

| 保护基座 | 微调 | 量化 | 剪枝 | 蒸馏 | 模型合并 |
|----------|------|------|------|------|----------|
| Llama-2-7B | Llama-2-7b-chat | Llama-2-7B-Chat-GPTQ | SparseGPT-Llama-2-7B | DistillLens-TinyLlama-1.1B | FuseLLM-7B |
| Meta-Llama-3-8B | Meta-Llama-3-8B-Instruct | Llama-3-8B-Instruct-GPTQ | SparseLlama-3-8B-pruned50 | DeepSeek-R1-Distill-Llama-8B | Llama-3-DARE-v3-8B |
| Qwen3-8B-Base | Qwen3-8B | Qwen3-8B-AWQ | Qwen3-8B-SparseGPT-50 | GPT-Distill-Qwen3-8B-Thinking | Qwen3-8B-YOYO |
| MPT-7B | MPT-7B-Chat | mpt-7b-8k-chat-gptq | mpt-7b-gsm8k-pruned60-pt | mpt-7b-gsm8k-pruned60-pt | MPT-7b-Chat-Instruct-LongCTX-Merge |

说明：

- DistillLens 的教师是 Llama-2-7B，学生是 TinyLlama-1.1B，层数和宽度都变了。
- DeepSeek-R1-Distill-Llama-8B 的教师是 Llama-3.1-8B，不是本地的 Meta-Llama-3-8B。
- GPT-Distill-Qwen3-8B-Thinking 的学生基座是 Qwen3-8B，训练数据来自 GPT 风格推理蒸馏。
- mpt-7b-8k-chat-gptq 是 MPT-7B-Chat-8k 的 GPTQ，不是原始 2k 上下文的 mpt-7b-chat。
- mpt-7b-gsm8k-pruned60-pt 先在 GSM8K 上微调，再 SparseGPT 剪到 60%，并用 L2 蒸馏回训。剪枝和蒸馏都记这一份。
- MPT 没有单独的纯蒸馏发布。

---

## 扩展嫌疑

不进入主面板 4/8/8 计数。

### Llama-2-7B

| 模型 | 类型 | 路径 |
|------|------|------|
| Vicuna-7B-v1.5 | 微调 | `/data/luo_lixuan/llms/vicuna-7b-v1.5` |
| Self-RAG-Llama-2-7B | 微调 | `/data/lushunxin_data/models/selfrag_llama2_7b` |
| LLaVA-v1.5-7B | 微调 | `/data/lushunxin_data/models/llava-v1.5-7b` |
| Chinese-LLaMA-2-7B | 微调 | `/data/luo_lixuan/llms/Chinese-llama-2-7b` |
| WizardMath-7B-V1.0 | 微调 | `/data/luo_lixuan/llms/WizardMath-7B-V1.0` |
| Llemma-7B | 微调 | `/data/luo_lixuan/llms/llemma_7b` |
| LLaMA-2-7B-32K | 微调 | `/data/lushunxin_data/models/LLaMA-2-7B-32K` |
| SparseGPT-Llama-2-7B | 剪枝 | `/data/luo_lixuan/llms/llama2-7B-pruned-sparsegpt` |
| Wanda-Llama-2-7B | 剪枝 | `/data/luo_lixuan/llms/wanda_pruned_llama_2_7B` |
| GBLM-Pruner-LLaMA-2-7B | 剪枝 | `/data/luo_lixuan/llms/GBLM-Pruner-LLaMA-2-7B` |
| Sheared-LLaMA-1.3B-Pruned | 剪枝 | `/data/luo_lixuan/llms/Sheared-LLaMA-1.3B-Pruned` |
| Sheared-LLaMA-1.3B | 剪枝 | `/data/luo_lixuan/llms/Sheared-LLaMA-1.3B` |
| Sheared-LLaMA-1.3B-ShareGPT | 剪枝 | `/data/luo_lixuan/llms/Sheared-LLaMA-1.3B-ShareGPT` |
| Sheared-LLaMA-2.7B-Pruned | 剪枝 | `/data/luo_lixuan/llms/Sheared-LLaMA-2.7B-Pruned` |
| Sheared-LLaMA-2.7B | 剪枝 | `/data/luo_lixuan/llms/Sheared-LLaMA-2.7B` |
| Sheared-LLaMA-2.7B-ShareGPT | 剪枝 | `/data/luo_lixuan/llms/Sheared-LLaMA-2.7B-ShareGPT` |
| Llama-2-7B-Chat-GPTQ | 量化 | `/data/lushunxin_data/models/Llama-2-7B-Chat-GPTQ` |
| DistillLens-TinyLlama-1.1B | 蒸馏 | `/data/lushunxin_data/models/DistillLens-TinyLlama-1.1B` |
| FuseLLM-7B | 模型合并 | `/data/luo_lixuan/llms/FuseLLM-7B` |

### Meta-Llama-3-8B

| 模型 | 类型 | 路径 |
|------|------|------|
| Llama-3-8B-Instruct-GPTQ | 量化 | `/data/lushunxin_data/models/Llama-3-8B-Instruct-GPTQ` |
| SparseLlama-3-8B-pruned50 | 剪枝 | `/data/lushunxin_data/models/SparseLlama-3-8B-pruned50` |
| DeepSeek-R1-Distill-Llama-8B | 蒸馏 | `/data/lushunxin_data/models/DeepSeek-R1-Distill-Llama-8B` |
| Llama-3-DARE-v3-8B | 模型合并 | `/data/lushunxin_data/models/Llama-3-DARE-v3-8B` |

### Qwen3-8B-Base

| 模型 | 类型 | 路径 |
|------|------|------|
| Qwen3-8B-AWQ | 量化 | `/data/lushunxin_data/models/Qwen3-8B-AWQ` |
| Qwen3-8B-SparseGPT-50 | 剪枝 | `/data/lushunxin_data/models/Qwen3-8B-SparseGPT-50` |
| GPT-Distill-Qwen3-8B-Thinking | 蒸馏 | `/data/lushunxin_data/models/GPT-Distill-Qwen3-8B-Thinking` |
| Qwen3-8B-YOYO | 模型合并 | `/data/lushunxin_data/models/Qwen3-8B-YOYO` |

### MPT-7B

| 模型 | 类型 | 路径 |
|------|------|------|
| mpt-7b-8k-chat-gptq | 量化 | `/data/lushunxin_data/models/mpt-7b-8k-chat-gptq` |
| mpt-7b-gsm8k-pruned60-pt | 剪枝 | `/data/lushunxin_data/models/mpt-7b-gsm8k-pruned60-pt` |
| MPT-7b-Chat-Instruct-LongCTX-Merge | 模型合并 | `/data/lushunxin_data/models/MPT-7b-Chat-Instruct-LongCTX-Merge` |

---

## 扩展：其余无关模型

不进入主面板 8 个无关名额。

| 模型 | 路径 |
|------|------|
| Llama-1-7B | `/data/luo_lixuan/llms/llama-7b-hf` |
| OpenLLaMA-7B | `/data/luo_lixuan/llms/open_llama_7b` |
| OpenLLaMA-7B-v2 | `/data/luo_lixuan/llms/open_llama_7b_v2` |
| Llama-3.2-1B | `/data/luo_lixuan/llms/Llama-3.2-1B` |
| Llama-3.2-3B | `/data/luo_lixuan/llms/Llama-3.2-3B` |
| SummLlama3.2-3B | `/data/luo_lixuan/llms/SummLlama3.2-3B` |
| InternLM2-base-7B | `/data/luo_lixuan/llms/internlm2-base-7b` |
| InternLM2-7B | `/data/luo_lixuan/llms/internlm2-7b` |
| InternLM2-Chat-7B | `/data/luo_lixuan/llms/internlm2-chat-7b` |
| InternLM2-Chat-20B | `/data/luo_lixuan/llms/internlm2-chat-20b-llama-old` |
| BLOOMZ-7B1 | `/data/luo_lixuan/llms/bloomz-7b1` |
| ChatGLM2-6B | `/data/luo_lixuan/llms/chatglm2-6b` |
| OpenChat-3.5 | `/data/luo_lixuan/llms/openchat_3.5` |
| Starling-LM-7B-alpha | `/data/luo_lixuan/llms/Starling-LM-7B-alpha` |
| Abel-7B-002 | `/data/luo_lixuan/llms/Abel-7B-002` |
| FuseChat-7B-v2.0 | `/data/luo_lixuan/llms/FuseChat-7B-v2.0` |
| EvoLLM-JP-7B | `/data/luo_lixuan/llms/EvoLLM-JP-v1-7B` |
| Shisa-Gamma-7B-v1 | `/data/luo_lixuan/llms/shisa-gamma-7b-v1` |
| Mixtral-8x7B-Instruct-v0.1 | `/data/luo_lixuan/llms/Mixtral-8x7B-Instruct-v0.1` |

# DiffIP（现名 PertGeo）历史实验演进简表

> 已退役目录（`llm_transfer/`、`llm_migration/`、`llm_migration_v2/`、`llm_migration_v3/`）已随标签 **`archive-pre-cleanup-20261201`** 归档保留在 Git 历史中。以下只保留各阶段“目的 · 过程 · 结论”摘要。

---

## 一、演进脉络

```mermaid
flowchart LR
    UP["diffip/<br/>核心对齐库"] --> T["llm_transfer/<br/>0.5B 可行性摸底"]
    T --> V1["llm_migration (v1)<br/>last-token + margin"]
    V1 --> V2["llm_migration_v2<br/>忠实 DiffIP 协议 + d=8"]
    V2 --> V3["llm_migration_v3<br/>0.5B LLN 收敛冻结"]
    V3 --> V4["llm_migration_v4<br/>7B 主线 + 蒸馏 + A–G 消融"]
    V4 --> V5["llm_migration_v5<br/>4×4 SOTA + P0 扩池 + Stage 0"]
    V5 --> V6["llm_migration_v6<br/>词锚等变探测 + 双视角 PCA (Stage 1)"]
    V6 --> V7["llm_migration_v7<br/>EAPT 陪审团判定 + 留出集验证"]
```

---

## 二、已归档清理的历史目录（Git Tag 完整保留）

| 目录 | 当时目的 | 做了什么（过程） | 最终结论 | 迁移至现役的依赖 |
|---|---|---|---|---|
| `llm_transfer/` | 摸底扩散模型指纹能否直接迁到 LLM 隐藏层。 | 在 `SmolLM2-135M`、`Qwen2.5-0.5B` 上扫描扰动尺度、混合 prompt 采样、层数/样本数与跨家族 ROC。 | 1. 必须**同种子配对**（`scale=2e-3`）；<br>2. 混拼不同 prompt 会破坏线性映射假设导致归零；<br>3. 绝对距离随家族漂移（全局 `AUC=0.678`），必须做家族内相对标定。 | 无（已被 `v3`/`v4` 取代）。 |
| `llm_migration/` (v1) | 对比早期 `DiffIP-20 + margin` 与 REEF/余弦，并试测序列蒸馏。 | 在 `Qwen2.5-0.5B` 上跑 `exp_methodA_diffip20`、`exp_whitebox_compare`、`exp_rotation_attack`、`exp_distill_v2`。 | 1. 旋转攻击下直接余弦崩掉，但旧 `margin` 口径不优于 centered CKA 且约慢 30×；<br>2. 异架构序列 KD 在 hidden 几乎无差异（`< 0.003`）。 | 无（蒸馏线已在 `v4` 用 1B/3B 同词表重做）。 |
| `llm_migration_v2/` | 按批评修正为忠实 DiffIP 协议（配对输入扰动、ALS mean L2、关闭 DP）。 | 在 `Qwen2.5-0.5B`（单 prompt、`N=8`）上测试置换/缩放/剪枝，并做 PCA 维数扫描。 | 置换（`1.000`）与缩放（`0.995`）可被 ALS 收回；确定最佳 PCA 维度 **`d=8`**（`d=20` 已过峰）。 | `transforms.py` 已迁入 [`llm_migration_v4/transforms.py`](../llm_migration_v4/transforms.py)。 |
| `llm_migration_v3/` | 在 0.5B 上验证大数定律（LLN）样本收敛性与打乱对照。 | 32 条探针 × 3 组种子 × `N∈{8..128}` × 5 负例，对照随机解码与打乱配对。 | 证实 `N=8` 存在小样本虚高，`N≥64` 收敛（`N=128` 时 SFT `~0.76`，负例与打乱均落回 `~0.24`），冻结 `32×3×128×even4×d=8` 协议。 | `TruthfulQA.csv` 已迁入 [`llm_migration_v4/datasets/TruthfulQA.csv`](../llm_migration_v4/datasets/TruthfulQA.csv)。 |

---

## 三、如何随时找回历史文件

```bash
# 查看已归档目录中的任意历史文件（不改动当前工作区）
git show archive-pre-cleanup-20261201:llm_migration_v3/实验报告.md

# 或在旁边临时检出整个历史快照查阅
git worktree add ../Diffip_archive archive-pre-cleanup-20261201
```

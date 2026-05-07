# ppt-hnsw：面向查询负相关的自适应混合检索系统

## 摘要

在混合检索中，当查询的向量最近邻与元数据谓词存在**负相关**（最近邻不满足过滤条件）时，传统的 Post-Filter 方法效果严重退化。同时，不同查询的选择度与向量-元数据相关性特征差异显著，单一检索策略难以在所有场景下同时取得高召回与低延迟。本文提出 **Bridging Search（BS，双堆联合搜索）**，通过维护 Good/Bad 两个优先级堆实现双堆联合搜索，结合 Bad Frontier 桥接机制在 HNSW 向量图中穿透不匹配区域发现有效候选。此外设计了**自适应 Planner** （DualStrata 系统），根据查询的探针通过率和选择度动态选择 Pre / Post / BS 执行策略。在 SIFT1M 数据集上构造五组不同选择度与相关性的子数据集进行实验，验证了所提方法的有效性。

---

## 1. 研究动机

### 1.1 查询负相关问题

在"向量相似度搜索 + 元数据过滤"的混合检索场景中，若利用 HNSW 等 ANN 索引进行向量搜索，返回的 top 近邻通常沿向量空间的最小距离流形分布。当元数据谓词要求排除这些近邻所在的区域时（例如 KMeans 聚类标签与查询向量的自然聚类不匹配），ANN 搜索结果中很少有通过过滤的候选，Post-Filter 需大量过取甚至耗尽搜索预算仍无法填满 top-k。

形式化地，定义查询 $q$ 的局部探针通过率 $\rho(q)$ 为向量索引探针结果中满足谓词的比例。设探针返回候选集 $P_s$，则：

$$\rho(q) = \frac{1}{|P_s|}\sum_{e_i \in P_s} M(e_i, p_q)$$

当 $\rho(q) \ll \sigma(q)$（其中 $\sigma(q)$ 为全局选择度）时，称查询处于**负相关**状态。此时 Post-Filter 所需过取规模约为：

$$ef_{\text{required}} \approx \frac{k}{\sigma(q)}$$

当 $\sigma = 0.01$、$k = 10$ 时，$ef_{\text{required}} \approx 1000$，远超常规设置（$ef = 64 \sim 200$），导致 Post-Filter 召回灾难性退化。

### 1.2 单一方法的局限性

| 方法 | 优点 | 缺点 |
|---|---|---|
| **Pre-Filter**（先 bitmap 过滤再暴力计算） | 召回率 100% | 选择度较高时计算量大（线性增长） |
| **Post-Filter**（先 ANN 过取再过滤） | 利用向量索引加速 | 负相关场景下灾难性失败 |
| **Bridging Search / BS**（双堆联合搜索） | 缓解负相关退化 | 固定参数难以适配所有查询场景 |

没有任何单一方法能同时覆盖"高选择度 + 低负相关"和"低选择度 + 高负相关"两类极端场景。需要一种能够**根据查询特征自适应选择策略**的方案。

---

## 2. 方法

### 2.1 Bridging Search（BS，双堆联合搜索）

核心思想：将搜索过程从"在单一流形上贪心推进"转变为"探索与利用的并行博弈"。维护两个独立的优先级堆：

| 堆 | 类型 | 存储内容 | 优化目标 |
|---|---|---|---|
| **Good Frontier** ($\mathcal{F}_G$) | 小顶堆（按距离） | 通过元数据过滤的节点 | 最小化 top-k 距离上界 |
| **Bad Frontier** ($\mathcal{F}_B$) | 大顶堆（按综合评分） | 未通过过滤但与查询距离近的节点 | 桥接发现新的通过节点 |

#### 算法流程

**Phase 1 — 入口搜索**：从 HNSW 顶层逐层下探，利用 `upper_level_pass_bias`（默认 0.7）优先选择通过过滤的节点作为下探方向。若最终入口未通过过滤，额外执行小规模 ANN 搜索寻找更多通过节点作为 Good Frontier 初始种子。

**Phase 2 — 主循环**：交替扩展 Good Frontier 与触发 Bridging。
- **停滞检测**：若 Good Frontier 连续 `stagnation_limit`（默认 8）轮无改善，或 Frontier 规模低于 `min_good_frontier`（默认 8），触发 Bridging。
- **Bridge 评分函数**（选择哪个 Bad 节点作为桥）：

$$s_B(v) = -\widetilde{\operatorname{dist}}(x_q, x_v) + \beta \cdot \hat{p}(v) + \gamma \cdot \hat{\nu}(v) - \theta \cdot h(v)$$

其中 $\hat{p}(v)$ 为邻域通过率估计，$\hat{\nu}(v)$ 为邻域新颖度，$h(v)$ 为桥接扩展次数。默认权重：$\beta = 0.6$、$\gamma = 0.3$、$\theta = 0.4$。

- **自适应深度扩展**：连续 Bridging 失败时，扩展深度从 2 递增至 `adaptive_depth_max`（默认 6）跳，穿透更大范围的不匹配区域。
- **Reseeding 重启**：连续 `reseed_stall_threshold`（默认 12）轮无进展时，随机采样节点重新种入 Frontier（最多 4 轮），避免陷入局部极小。

#### 关键超参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `ef_search` | 64 | 搜索宽度 |
| `bridge_budget` | 100 | 桥接操作总预算 |
| `stagnation_limit` | 8 | 触发桥接的停滞轮数 |
| `bridge_batch_size` | 2 | 每次桥接弹出的 BF 节点数 |
| `adaptive_depth_max` | 6 | 最大自适应扩展深度 |
| `bad_beta / bad_gamma / bad_theta` | 0.6 / 0.3 / 0.4 | Bridge 评分权重 |
| `upper_level_pass_bias` | 0.7 | 上层入口搜索的通过节点偏好 |

### 2.2 自适应 Planner

Planner 将决策建模为单步受限 Markov 决策过程：状态 $s = (N, k, \sigma, \rho)$ 为数据集规模、top-k、选择度和探针通过率；动作 $a \in \{\text{Pre}, \text{Post}, \text{BS}\}$；奖励 $R(s, a) = \alpha \cdot \text{Recall}(s, a) - \beta \cdot \text{Latency}(s, a)$。

#### 决策流程

```
查询到达
  │
  ├─[候选数 ≤ pre_candidate_threshold] → Pre-Filter（候选少，暴力最优）
  │
  ├─[ANN 探针] → 统计 probe_pass_rate (ρ̂)
  │   probe_k = clamp(4·k·log₂(N), 64, 512)
  │
  ├─[负相关检测] ρ̂ < 0.01 AND ρ̂ < 0.25·σ
  │   → Pre-Filter（ANN 处于错误流形，切换暴力计算保召回）
  │
  ├─[高相关性快速通道] ρ̂ ≥ 0.8·σ AND fill_ratio ≥ 1.0
  │   → Post-Filter（高置信度场景，直接用 ANN 结果）
  │
  ├─[动态参数计算]
  │   ├─ K_overfetch = ceil(γ(σ)·k / max(ρ̂, ε))
  │   ├─ Joint_ef = clamp(18·log₂(N)/σ, 64, 512)
  │   └─ Joint_bridge_budget = clamp(1.2·ef, 16, 512)
  │
  ├─[召回/延迟估计]
  │   ├─ recall_post = min(1, fill_ratio / τ_fill(σ))
  │   ├─ joint_gain = (1-recall_post)·max(0, 0.45−1.5·corr_gap)
  │   └─ recall_joint = max(0, recall_post + joint_gain − 0.25·scarcity)
  │
  └─[策略评分] score = α·recall_est − β·latency_est
      → 选择最高分策略（Post / BS / Pre 回退链）
```

其中 $\gamma(\sigma) = \text{clamp}(2 + 20(\sigma - 0.02), 2, 4)$ 为动态过取倍率，$\tau_{\text{fill}}(\sigma)$ 为自适应填充阈值。

**核心配置参数**：`recall_weight = 0.8`、`latency_weight = 0.2`、`pre_candidate_threshold = 5000`、`pre_probe_pass_rate_threshold = 0.01`。

---

## 3. 实验设计

### 3.1 数据集

基于 **SIFT1M**（1,000,000 个 128 维 SIFT 向量，10,000 个查询向量）构造五组子数据集：

| 数据集 | Tag 生成方式 | Tag 数 | 选择度 | 负相关 | 查询数 |
|---|---|---|---|---|---|
| **low_sel** | 均匀随机标签 | 100 | ~1% | 无 | 10,000 |
| **med_sel** | 均匀随机标签 | 20 | ~5% | 无 | 10,000 |
| **high_sel** | 均匀随机标签 | 10 | ~10% | 无 | 10,000 |
| **mixed_sel** | Multi-layer KMeans (100/30/10) | 复数标签 | 0.6–21.6% | 空间相关 | 10,000 |
| **neg_core** | KMeans (50 聚类) | 50 | 1.1–3.6% | 70%负/15%正/15%中 | 10,000 |

- low_sel / med_sel / high_sel：纯选择度基准，标签完全随机分配，与向量位置无关——评估各方法在不同选择度下的原生表现。
- mixed_sel / neg_core：空间相关基准，标签为 KMeans 聚类 ID——评估负相关场景下各方法的鲁棒性和 Planner 的探测能力。

### 3.2 对比基线

| 方法 | 策略 | 说明 |
|---|---|---|
| **Pre-Filter** | 先 bitmap 过滤候选，再暴力计算 L2 距离 | 精确召回上界 |
| **Post-Filter** | HNSW 过取（动态过取倍率）后顺序过滤 | 经典事后过滤方法 |
| **Bridging Search (BS)** | 本文双堆联合搜索 | 验证桥接机制有效性 |
| **DualStrata (Planner)** | Planner 自适应决策 | 本文提出的动态策略选择 |
| **ACORN** | Predicate Subgraph 方法 | 外部基线对比（不支持 mixed_sel 的多粒度标签） |

### 3.3 评估指标

- **Recall@10**：每个查询的 top-10 近邻召回率（以 ground truth 暴力搜索结果为准）
- **Latency (ms)**：单次查询的端到端执行延迟
- **p50 Recall / Latency**：中位数指标，反映典型查询的表现

---

## 4. 实验结果

### 4.1 总体结果

#### 场景一：空间无关数据集（真随机标签，无负相关）

| 数据集 | Pre R@10 / ms | Post R@10 / ms | BS R@10 / ms | **DualStrata R@10 / ms** |
|---|---|---|---|---|---|
| low_sel (σ≈1%) | 1.000 / 2.37 | 0.999 / 5.17 | 0.889 / 9.11 | **1.000 / 2.38** |
| med_sel (σ≈5%) | 1.000 / 7.98 | 0.998 / 2.68 | 0.991 / 6.94 | **0.999 / 2.47** |
| high_sel (σ≈10%) | 1.000 / 13.07 | 0.998 / 2.88 | 0.995 / 5.35 | **0.999 / 1.78** |

在无负相关的场景中，Post-Filter 召回接近 1.0。Planner 做出正确的路由：
- **low_sel**：候选仅 ~10k，Pre-Filter（2.37ms）比 Post-Filter（5.17ms）更快 → Planner 选择 100% Pre
- **med_sel**：候选 ~50k，Post-Filter（2.68ms）比 Pre-Filter（7.98ms）快得多 → Planner 选择 98.1% Post
- **high_sel**：候选 ~100k，Post-Filter（2.88ms）远快于 Pre-Filter（13.07ms）→ Planner 选择 100% Post，DualStrata 延迟仅 1.78ms（得益于探针复用）

#### 场景二：空间相关数据集（KMeans 标签，存在负相关）

| 数据集 | Pre R@10 / ms | Post R@10 / ms | BS R@10 / ms | **DualStrata R@10 / ms** | ACORN R@10 / ms |
|---|---|---|---|---|---|---|
| neg_core | 1.000 / 4.07 | 0.155 / 3.30 | 0.560 / 3.15 | **0.9999 / 3.85** | 0.719 / 0.82 |
| mixed_sel | 1.000 / 6.92 | 0.187 / 3.79 | 0.661 / 3.39 | **0.9998 / 6.12** | N/A |

| neg_core 按查询类型 | Post R@10 | BS R@10 | DualStrata R@10 |
|---|---|---|---|---|
| neg（负相关，70%） | 0.000 | 0.465 | 1.000 |
| mid（中度相关，15%） | 0.035 | 0.564 | 0.9999 |
| pos（正相关，15%） | 0.999 | 0.999 | 0.999 |

在存在空间相关的场景中：
- Post-Filter 召回崩溃至 15.5–18.7%（neg_core 的负相关查询中为 0.0%）
- BS 通过桥接机制恢复至 56.0–66.1%（neg_core 负查询从 0% 恢复至 46.5%）
- DualStrata (Planner) 通过负相关检测将 91.8%（neg_core）/ 85.7%（mixed_sel）的查询路由至 Pre-Filter，取得 ~100% 召回
- ACORN 延迟极低（0.82ms），但召回有限（71.9%），不支持 mixed_sel 的多粒度标签

### 4.2 Auto 选路分析

Planner 在 50,000 个查询（5 数据集 × 10k）中的选路统计：

| 数据集 | Pre | Post | BS | 选路逻辑 |
|---|---|---|---|---|---|
| low_sel | 100.0% | 0% | 0% | 候选少，Pre 最快 |
| med_sel | 0% | 98.1% | 1.9% | 空间无关，Post 高置信 |
| high_sel | 0% | 100% | 0% | 空间无关 + 探针复用 |
| mixed_sel | 85.7% | 11.5% | 2.7% | 空间相关，探针检测到负相关 |
| neg_core | 91.8% | 8.2% | 0.06% | 高负相关比例，探针通过率 ≈0 |

Planner 成功区分了两类场景：
- **空间无关**（low/med/high_sel）：探针通过率 ≈ 选择度，Planner 判定为高置信度 Post 候选 → 大部分路由到 Post-Filter（延迟优先）
- **空间相关**（neg_core/mixed_sel）：探针通过率 ≪ 选择度，判定为负相关 → 路由到 Pre-Filter（召回优先）

### 4.3 ACORN 对比

| 数据集 | ACORN R@10 | ACORN Lat (ms) | DualStrata R@10 | DualStrata Lat (ms) |
|---|---|---|---|---|---|
| low_sel | 0.833 | 0.83 | 1.000 | 2.38 |
| med_sel | 0.815 | 0.92 | 0.999 | 2.47 |
| high_sel | 0.758 | 0.99 | 0.999 | 1.78 |
| mixed_sel | N/A | N/A | 0.9998 | 6.12 |
| neg_core | 0.719 | 0.82 | 0.9999 | 3.85 |

ACORN 在所有数据集上延迟最低（0.82–0.99ms），但召回率波动较大（71.9–83.3%）。mixed_sel 因多粒度多层标签与 ACORN 的单标签模型不兼容而无法运行。

---

## 5. 结论

本文针对混合检索中**查询负相关**场景设计了一套自适应方法：

1. **Bridging Search（BS，双堆联合搜索）**：通过维护 Good/Bad Frontier 双堆，引入 Bridge 评分驱动的桥接机制、自适应深度扩展和 Reseeding 重启策略，在 HNSW 图中穿透不匹配区域。在 KMeans 聚类的负相关数据集上，将 Post-Filter 的召回从 15.5–18.7% 恢复至 56.0–66.1%（neg_core 负查询从 0% 恢复至 46.5%）。

2. **DualStrata 自适应 Planner**：通过小规模 ANN 探针实时检测查询的向量-元数据相关性，结合选择度动态调整过取倍率和 BS 参数，在 Pre / Post / BS 三种策略间自动选择。在所有五个测试数据集上取得 ≥99.9% Recall@10，并在空间无关场景下自动选择低延迟策略（high_sel 延迟较 Pre-Filter 降低 86%）。

3. **多粒度选择度基准数据集**：基于 SIFT1M 构造五组不同选择度与相关性的数据集，覆盖"纯选择度"和"选择度+空间相关"两种评估维度，为混合检索方法的评估提供对比基础。

### 未来工作

- 优化 Bridge 评分模型（如将评分权重作为可学习参数），进一步提升 BS 召回上界
- 扩展 Planner 的状态空间（增加标签多样性、查询难度等特征），探索更精细的策略映射
- 在更大规模数据集（如 SIFT1B）上验证方法的可扩展性
- 将 Planner 的决策过程形式化为轻量级学习模型，替代当前的手工规则

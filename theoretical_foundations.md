# 混合检索相关理论与技术总结

> **核心问题**：在向量相似度搜索与元数据谓词过滤的联合约束下，如何在高维近似最近邻图中，高效发现同时满足距离接近性与谓词一致性的候选节点集合。

---

## 1. 问题形式化定义

### 1.1 基础符号与数据模型

设数据集合为

$$
\mathcal{D}=\{e_i\}_{i=1}^{N},
$$

其中每个数据对象 $e_i$ 可表示为

$$
e_i=(x_i,a_i).
$$

其中，$x_i \in \mathbb{R}^{d}$ 表示对象的 $d$ 维向量特征（本文 $d=128$），$a_i$ 表示对象关联的元数据信息。元数据可以包含类别、标签、时间、来源或其他结构化属性。

给定一次混合检索查询

$$
q=(x_q,p_q),
$$

其中 $x_q \in \mathbb{R}^{d}$ 为查询向量，$p_q$ 为作用于元数据的过滤谓词。定义谓词匹配函数为

$$
M(e_i,p_q)=
\begin{cases}
1, & \text{if } a_i \text{ satisfies } p_q,\\
0, & \text{otherwise}.
\end{cases}
$$

据此，满足过滤条件的候选集合可表示为

$$
\mathcal{C}(q)=\{e_i \in \mathcal{D}\mid M(e_i,p_q)=1\}.
$$

### 1.2 混合检索问题定义

混合检索的目标是在候选集合 $\mathcal{C}(q)$ 中返回与查询向量 $x_q$ 最相近的 $k$ 个对象。设距离函数为

$$
dist(x_q,x_i)=\|x_q - x_i\|^2,
$$

其中 $\|\cdot\|^2$ 为平方欧氏距离（L2）。则精确混合检索结果可以定义为

$$
R_k^*(q)
=
\operatorname{TopK}_{e_i \in \mathcal{C}(q)}
\left(-dist(x_q,x_i)\right).
$$

其中，$R_k^*(q)$ 表示精确 top-$k$ 结果集合。该定义要求返回结果同时满足两个条件：一是对象必须满足元数据谓词约束；二是在所有满足谓词的候选对象中，其向量距离应尽可能小。

候选集合规模可以由选择度表示：

$$
\sigma(q)=\frac{|\mathcal{C}(q)|}{|\mathcal{D}|}.
$$

其中，$\sigma(q)$ 表示满足谓词条件的数据对象在全体数据中的比例。由此可得候选规模为

$$
|\mathcal{C}(q)|=\sigma(q) \cdot N.
$$

### 1.3 检索策略形式化

对于基于近似最近邻索引的检索系统，向量检索阶段通常不会直接返回精确结果，而是返回一组近似候选。定义近似最近邻搜索结果集合 $P_s(x_q, \mathcal{D})$ 为在数据集 $\mathcal{D}$ 上对查询向量 $x_q$ 执行近似最近邻搜索（如 HNSW 的 Beam Search）后返回的前 $s$ 个候选实体集合。该集合仅基于向量距离排序，不涉及元数据过滤。

若采用先向量检索、后元数据过滤的方式（Post-Filter），则其结果可表示为

$$
R_k^{post}(q)
=
\operatorname{TopK}_{e_i \in P_s(x_q,\mathcal{D}),\ M(e_i,p_q)=1}
\left(-dist(x_q,x_i)\right).
$$

若采用先元数据过滤、后向量距离计算的方式（Pre-Filter），则其结果可表示为

$$
R_k^{pre}(q)
=
\operatorname{TopK}_{e_i \in \mathcal{C}(q)}
\left(-dist(x_q,x_i)\right).
$$

### 1.4 召回率评价

若记系统实际返回结果为 $R_k(q)$，则混合检索结果需要满足

$$
R_k(q)\subseteq \mathcal{C}(q),
\quad
|R_k(q)|\leq k.
$$

在评价近似混合检索质量时，可将精确结果 $R_k^*(q)$ 作为参照，定义召回率为

$$
\operatorname{Recall}@k
=
\frac{|R_k(q)\cap R_k^*(q)|}{k}.
$$

因此，混合检索问题可以形式化为：在给定数据集合 $\mathcal{D}$、查询向量 $x_q$、元数据谓词 $p_q$ 和返回规模 $k$ 的条件下，系统需要在满足谓词约束的候选集合 $\mathcal{C}(q)$ 内，尽可能返回接近精确结果 $R_k^*(q)$ 的 top-$k$ 向量近邻结果。

---

## 2. HNSW 图与近似最近邻搜索理论

### 2.1 分层可导航小世界图结构

HNSW (Hierarchical Navigable Small World) 将向量集合嵌入到多层有向图中（Malkov & Yashunin, 2018）。第 $l$ 层图 $G_l = (V_l, E_l)$，其中：

- $V_0 = \mathcal{D}$（全量节点，每个节点对应一个数据对象 $e_i = (x_i, a_i)$）
- $V_{l+1} \subseteq V_l$，通过指数衰减分布随机选取：$P(\text{level}(e) = l) = e^{-l/M}$
- $E_l$ 包含每个节点到其最近 $M$ 个邻居的有向边（层 0 为 $2M$）

**搜索过程**：从顶层入口点贪心下探至层 0，然后在层 0 执行 Beam Search 扩展 $ef$ 大小的候选队列。

**关键理论性质**：HNSW 图满足小世界网络的导航性——在任意两节点间存在期望长度 $O(\log N)$ 的贪心路径。然而，这一性质仅针对纯向量距离度量，未考虑元数据过滤约束。

### 2.2 Beam Search 搜索过程

当在 HNSW 图的层 0 执行搜索时，传统 Beam Search（Malkov & Yashunin, 2018）维护两个优先队列：候选集 $C$（小顶堆，按距离排序）和结果集 $W$（大顶堆，大小上限 $ef$）：

```
算法 BeamSearch(G_0, x_q, ef):
  C = {entry_point}     // 候选集：以距离为键的小顶堆
  W = {entry_point}     // 结果集：以距离为键的大顶堆，大小 ef
  T = {}                // 已访问集合
  while C is not empty:
    c = C.pop_min()
    if dist(c, x_q) > dist(W.max, x_q) and |W| = ef: break
    for each neighbor v of c:
      if v not in T:
        T.add(v)
        C.push(v, dist(x_q, v))
        W.push(v, dist(x_q, v))
```

### 2.3 元数据过滤下的图搜索退化

当查询的向量最近邻与元数据谓词存在严重不匹配时（即 $P_s(x_q, \mathcal{D})$ 中满足 $M(e_i, p_q) = 1$ 的比例极低），$W$ 中通过谓词的节点比例约为 $\sigma(q)$。要获得 $k$ 个通过过滤的候选，过取规模需满足：

$$
ef_{\text{required}} \approx \frac{k}{\sigma(q)}
$$

当 $\sigma(q) = 0.01$，$k = 10$ 时，$ef_{\text{required}} \approx 1000$，远超常规设置（$ef = 64\sim200$）。这解释了 Post-Filter 在低选择度下的灾难性召回退化。

**流形错配问题**：HNSW 搜索的候选分布在 $P_s$ 周围的最小距离流形上。当 $\mathcal{C}(q)$ 与该流形的交集极小时，搜索无法自然"穿越"不匹配区域到达满足谓词的远端区域。该现象的定量描述需要引入探针通过率 $\rho(q)$ 的概念，将在第 4 节中详细定义。

---

## 3. 混合检索基线方法

### 3.1 Pre-Filter 策略

Pre-Filter 首先通过 Bitmap 谓词求值计算候选集合 $\mathcal{C}(q)$，然后在候选集合上执行暴力距离计算，返回距离最小的 $k$ 个结果：

$$
R_k^{pre}(q)
=
\operatorname{TopK}_{e_i \in \mathcal{C}(q)}
\left(-dist(x_q,x_i)\right).
$$

**优点**：召回率始终为 1.0（暴力搜索保证精确结果）。

**缺点**：计算代价与候选规模线性相关 $O(\sigma(q) \cdot N)$，选择度较高时代价急剧增加。

### 3.2 Post-Filter 策略与过取机制

Post-Filter 首先在 HNSW 上执行无过滤的 ANN 搜索，返回 $P_s(x_q, \mathcal{D})$，然后从中筛选满足谓词的节点：

$$
R_k^{post}(q)
=
\operatorname{TopK}_{e_i \in P_s(x_q,\mathcal{D}),\ M(e_i,p_q)=1}
\left(-dist(x_q,x_i)\right).
$$

**优点**：利用向量索引加速，在正相关场景下高效。

**缺点**：负相关场景下灾难性失败——当 $P_s(x_q, \mathcal{D})$ 中通过谓词的比例极低时，需要增大过取规模才能返回 $k$ 个有效结果。

#### 过取机制

Post-Filter 的过取规模 $K_{\text{overfetch}}$ 取决于过取倍数 $\gamma$ 和候选通过率 $p_{\text{eff}}$：

$$
K_{\text{overfetch}} = \left\lceil \frac{\gamma \cdot k}{\max(p_{\text{eff}}, \epsilon)} \right\rceil
$$

其中 $\epsilon = 10^{-6}$ 防止除零。$p_{\text{eff}}$ 为有效通过率，取探针通过率和选择度下界中较大者：

$$
p_{\text{eff}} = \max\left(\hat{\rho},\; \max\left(\theta_{\text{sel}} \cdot \sigma,\; \frac{\theta_{\text{sqrt}}}{\sqrt{N}}\right)\right)
$$

$\theta_{\text{sel}} = 0.25$ 避免当 $\hat{\rho}$ 在极低选择度下过度乐观；$\theta_{\text{sqrt}} = 0.1$ 提供数据量相关的最低下界。

**动态过取倍率** $\gamma$ 与选择度线性相关：

$$
\gamma(\sigma) = \text{clamp}\left(\gamma_0 + \gamma_s \cdot (\sigma - 0.02),\; \gamma_{\min},\; \gamma_{\max}\right)
$$

其中 $\gamma_0 = 2.0$，$\gamma_s = 20.0$，$\gamma_{\min}=2.0$，$\gamma_{\max}=4.0$。选择度越高，需要的过取倍率越大。

### 3.3 Predicate Subgraph 方法（ACORN）

ACORN（Patel et al., 2024）是基于谓词子图遍历的混合检索方法，构建于 HNSW 之上。其核心思想是：在搜索时仅遍历满足谓词 $p_q$ 的节点构成的谓词子图（predicate subgraph），避免访问无关节点。

**ACORN-$\gamma$ 的关键机制**：

1. **邻域扩展**：HNSW 构建时每个节点收集 $M \cdot \gamma$ 个候选邻居（而非原始 $M$ 个），$\gamma$ 为扩展因子。

2. **谓词子图遍历**：搜索时对每个访问节点 $v$，扫描其邻居列表 $N^l(v)$ 并过滤出满足谓词的子集 $N_p^l(v)$，仅遍历这些谓词邻居和截断后的前 $M$ 个。

3. **压缩策略**：引入压缩参数 $M_\beta$，保留每个节点最近的 $M_\beta$ 个邻居，对剩余邻居通过二跳扩展恢复。

**局限性**：ACORN 在正相关场景效率极高，但谓词子图在多粒度标签下可能缺失跨簇连接，导致召回退化。此外，ACORN 的子图连通性依赖于谓词选择度，在低选择度场景下可能退化为 Pre-Filter。

---

## 4. Bridging Search（BS，双堆联合搜索）

### 4.1 算法设计思想

核心洞察：将搜索过程从"在单一流形上竞速"转变为"探索与利用的并行博弈"。

- **Good Frontier** $\mathcal{F}_G$：满足谓词 $M(e, p_q) = 1$ 的节点集，目标是最小化 top-$k$ 结果的距离上界。
- **Bad Frontier** $\mathcal{F}_B$：不满足谓词 $M(e, p_q) = 0$ 但与 $x_q$ 接近的节点集，目标是通过其邻居发现新的满足谓词的节点。

两个 Frontier 以不同的优化目标推进，形成**非对称**探索策略。

### 4.2 数据结构形式化

**Good Frontier** 为基于距离的小顶堆：

$$
\mathcal{F}_G = \{(e_i, dist(x_q, x_i)) \mid M(e_i, p_q) = 1\}
$$

出队优先级：$\min dist(x_q, x_i)$。

**结果集** 为基于距离的大顶堆，大小上限 $ef$：

$$
\mathcal{R} = \{e_1, \ldots, e_{ef}\}, \quad \text{按} \; dist(x_q, x_i) \;\text{降序}
$$

提供 top-$ef$ 距离下界：$L_G = \max_{e \in \mathcal{R}} dist(x_q, x_i)$（当 $|\mathcal{R}| = ef$ 时）。任何距离 $\geq L_G$ 的新候选无需入队（剪枝）。

**Bad Frontier** 为基于综合评分的大顶堆：

$$
\mathcal{F}_B = \{(e_i, s_B(e_i)) \mid M(e_i, p_q) = 0\}
$$

出队优先级：$\max s_B(e_i)$。Bridge 评分 $s_B(e_i)$ 的定义见下节。

### 4.3 Bridge 评分函数的理论推导

对于 Bad Frontier 中节点 $e_i$，其作为"桥梁"的价值取决于四个因素：

1. **距离归一化项** $\widetilde{\operatorname{dist}}(x_q, x_i)$：距离越近，越可能处于有潜力发现满足谓词节点的邻域。
2. **邻域通过率估计** $\hat{p}(e_i)$：$e_i$ 的邻居中满足谓词 $M(\cdot, p_q) = 1$ 的估计比例。
3. **新颖度** $\hat{\nu}(e_i)$：$e_i$ 的邻居中尚未被访问的估计比例。
4. **扩展次数** $h(e_i)$：$e_i$ 已被作为桥接节点展开的次数。

**邻域统计估计**：

对 $e_i$ 的邻居集合 $\mathcal{N}_s(e_i)$，采样 $n_s$ 个邻居（默认 16）：

$$
\hat{p}(e_i) = \frac{|\{e_j \in \mathcal{N}_{\text{sample}}(e_i) \mid M(e_j, p_q) = 1\}|}{n_s}
$$

$$
\hat{\nu}(e_i) = \frac{|\{e_j \in \mathcal{N}_{\text{sample}}(e_i) \mid e_j \notin T\}|}{n_s}
$$

其中 $T$ 为已访问节点集合。

**Bridge 评分函数**：

$$
s_B(e_i) = -\widetilde{\operatorname{dist}}(x_q, x_i) + \beta \cdot \hat{p}(e_i) + \gamma \cdot \hat{\nu}(e_i) - \theta \cdot h(e_i)
$$

默认权重：$\beta = 0.6, \gamma = 0.3, \theta = 0.4$。

**设计原理**：
- $\beta$ 项奖励通过率高的邻域，促进从 Bad 到 Good 的转换
- $\gamma$ 项奖励探索不足的区域，鼓励多样性
- $\theta$ 项防止对同一节点的过度扩展（每次桥接代价递增）

从在线决策角度，$s_B$ 可视为一个启发式的 multi-armed bandit 上置信界（UCB）代理：距离项提供 exploitation（最近最可能），pass_rate 和 novelty 项提供 exploration（探索未知空间）。

### 4.4 去偏上层入口

在 HNSW 上层（$l > 0$）的图遍历中，贪心选择最近邻居可能将搜索引向不匹配的流形深处。**上层入口偏置**修改了贪心选择准则：

在每层遍历结束后，扫描当前最优节点的所有邻居，选择满足以下条件且距离最优的通过谓词的节点：

$$
e_{\text{bias}} = \mathop{\arg\min}_{e_j \in N_{\text{level}}(\text{curr}),\ M(e_j, p_q)=1} \left\{ dist(x_q, x_j) \mid dist(x_q, x_j) < dist(x_q, x_{\text{curr}}) \cdot (1 + \beta) \right\}
$$

其中 $\beta = \text{upper\_level\_pass\_bias} = 0.7$。当 $e_{\text{bias}}$ 存在且其距离在当前最优节点距离的 $1 + 0.7 = 1.7$ 倍范围内时，替换入口为 $e_{\text{bias}}$。这使得搜索在多层级入口选择时偏向满足谓词的区域。

### 4.5 自适应深度桥接扩展

当连续 Bridging 未能发现新的满足谓词的节点时（consecutive_bridge_failures 递增），算法自动加深探索深度：

$$
d_{\text{bridge}} = \min\left(d_{\max},\; 2 + \left\lfloor\frac{f_{\text{fail}}}{f_{\text{stall}}}\right\rfloor\right)
$$

其中 $d_{\max} = 6$ 为最大深度，$f_{\text{stall}} = 6$ 为停滞深度步长。当连续失败 6 次时深度增至 3，12 次时增至 4，以此类推。

**深度扩展 BFS**：从桥接种子节点出发，执行 hop_width（默认 4）宽度的 $d_{\text{bridge}}$ 跳有向 BFS。在第 $h$ 跳，对每层 frontier 的 $k_h$ 个最近邻居展开下一跳。节点被选入下一跳 frontier 的条件：

$$
\text{query\_selectivity} \leq \tau_{\text{low}} \;\text{OR}\; \hat{p}(\text{candidate}) \geq \tau_{\text{pass}} \cdot 0.5
$$

其中 $\tau_{\text{low}} = 0.1$，$\tau_{\text{pass}} = 0.2$。在低选择度下无条件深入（扩大搜索覆盖），在高选择度下仅追踪 pass_rate 有希望的路径（节约计算）。

**理论分析**：深度扩展的 BFS 将图搜索的"感知半径"从 1-hop 扩大到 $d_{\text{bridge}}$ 跳。在 SIFT1M 的 HNSW 图中（$M=32$），1 跳覆盖约 64 个邻居，6 跳可覆盖多达 $64^6$ 个节点（实际因重复访问远小于此）。从图论角度，这相当于临时将搜索子图的直径降低，使不匹配区域变得"透明可穿越"。

### 4.6 Reseeding 机制

当 Bad Frontier 连续 $r_{\text{stall}}$ 轮（默认 12 轮）未产生进展且 Good Frontier 为空时，触发重新播种：随机采样 $N_{\text{reseed}} = 32$ 个节点重新种入 Frontier，

最多执行 $R_{\text{max}} = 4$ 轮重播种。这种随机重启策略在搜索陷入局部极小（Bridge 候选均处于"贫瘠"邻域）时提供跳出机制，类似于随机化算法的 restart 技术。

### 4.7 算法完整流程与复杂度分析

设节点平均度 $\bar{D} = 2M$（层 0）。

| 阶段 | 距离计算次数上界 | 说明 |
|---|---|---|
| 上层下探 | $O(\bar{D} \cdot \log N)$ | 约 $\log N$ 层，每层扫描 $\bar{D}$ 个邻居 |
| Good Frontier 扩展 | $O(ef \cdot \bar{D})$ | 最多展开 $ef$ 个 Good 节点 |
| Bridge 操作 | $O(B \cdot \bar{D})$ | $B$ 次桥接，每次展开 $\bar{D}$ 个 1-hop |
| 深度扩展 BFS | $O(B \cdot d_{\max} \cdot k_h^{\lceil d_{\max}/2 \rceil})$ | 最坏情况（实际因 $T$ 剪枝远小于此） |
| Reseeding | $O(R_{\max} \cdot N_{\text{reseed}})$ | 固定上限 |
| **总计** | $O\left((ef + B) \cdot \bar{D} \cdot \log N\right)$ | 与选择度解耦 |

**与选择度解耦是关键理论优势**：传统 Post-Filter 需要 $ef \approx k / \sigma$，与选择度成反比。双堆方法通过 Bad Frontier 的独立预算 $B$ 完成桥接，不依赖于选择度下界扩展现有 Frontier。

---

## 5. Planner 决策理论

### 5.1 策略选择的决策建模

Planner 的策略选择可建模为：给定查询特征状态，从三种候选策略中选择使综合收益最大化的动作。

- **状态** $s = (N, k, \sigma, \rho)$ 包含数据集规模、top-k、选择度和探针通过率
- **候选动作** $a \in \{\text{Pre}, \text{Post}, \text{BS}\}$ 为执行策略
- **收益函数** $R(s, a) = \alpha \cdot \text{Recall}(s, a) - \beta \cdot \text{Latency}(s, a)$
- **目标**：$\max_a R(s, a)$

由于决策为单步且不涉及后续状态转移，Planner 的选路过程等价于对三种策略的收益估计进行比较并选择最优。

### 5.2 探针通过率与查询负相关

为了描述近似检索候选中满足谓词条件的比例，定义探针通过率（局部通过率）为

$$
\rho(q)
=
\frac{
|P_s(x_q,\mathcal{D})\cap \mathcal{C}(q)|
}{|P_s(x_q, \mathcal{D})|}.
$$

其中，$\rho(q)$ 表示向量索引探针返回的前 $s$ 个候选中满足过滤条件的比例。该指标刻画的是查询向量附近的候选对象与元数据谓词之间的匹配程度。

当 $\rho(q) \ll \sigma(q)$ 时，称该查询处于**查询负相关**状态。极端情况下 $\rho(q) \approx 0$，意味着距离最近的 $s$ 个向量中几乎没有任何一个满足元数据过滤条件。本文将 $\rho(q)$ 与全局选择度 $\sigma(q)$ 共同作为混合检索策略选择的重要依据。

### 5.3 负相关检测

Planner 首先通过小规模 ANN 探针查询标定 $\rho(q)$：

$$
\rho(q) = \frac{|P_{\text{probe}}(x_q, \mathcal{D}) \cap \mathcal{C}(q)|}{|P_{\text{probe}}(x_q, \mathcal{D})|}
$$

其中 $\text{probe} = 4 \cdot k \cdot \log_2(N) = 4 \cdot 10 \cdot \log_2(10^6) \approx 797$，钳位至 $[64, 512]$。

负相关判定条件：

$$
\rho(q) < \theta_{\text{pass}} \;\text{AND}\; \rho(q) < \theta_{\text{ratio}} \cdot \sigma
$$

其中 $\theta_{\text{pass}} = 0.01$，$\theta_{\text{ratio}} = 0.25$。该组合条件确保仅在 $\rho(q)$ 显著低于选择度且绝对值极低时才判定为负相关。当 $\sigma = 0.01$ 时，$\rho(q) < 0.0025$ 即触发；当 $\sigma = 0.001$ 时，$\rho(q) < 0.01$ 才触发，避免极低选择度下的误判。

**流形错配检测的理论解释**：条件 $\rho(q) < 0.25 \cdot \sigma$ 对应"ANN 探针中通过比例远低于均匀随机抽样"。均匀随机抽样的期望通过率为 $\sigma$，ANN 探针按距离排序后若通过率显著低于此值，说明距离近邻与谓词通过的集合在空间上高度分离——即流形错配。

### 5.4 召回率估计模型

**Post-Filter 召回估计**：

$$
\text{fill\_ratio} = \frac{K_{\text{overfetch}} \cdot p_{\text{eff}}}{k}
$$

$$
\text{recall}_{\text{post}} = \min\left(1.0,\; \frac{\text{fill\_ratio}}{\tau_{\text{fill}}(\sigma)}\right)
$$

其中动态填充阈值：

$$
\tau_{\text{fill}}(\sigma) = \text{clamp}\left(\tau_0 + \tau_s \cdot (\sigma - 0.03),\; \tau_{\min},\; \tau_{\max}\right)
$$

$\tau_0=1.5, \tau_s=8.0, \tau_{\min}=1.2, \tau_{\max}=2.0$。

**BS 的额外收益**来自于桥接机制对负相关场景的专门优化。核心假设：Bridge 在相关间隙大时能产生更多收益，在候选稀缺时受限制：

$$
\text{gap}_{\text{corr}} = \max(0,\; \sigma - \hat{\rho})
$$

$$
\text{scarcity} = \max(0,\; 1 - \text{fill\_ratio})
$$

$$
\text{gain}_{\text{bs}} = (1 - \text{recall}_{\text{post}}) \cdot \max(0,\; 0.45 - 1.5 \cdot \text{gap}_{\text{corr}})
$$

$$
\text{recall}_{\text{bs}} = \max\left(0,\; \min\left(1.0,\; \text{recall}_{\text{post}} + \text{gain}_{\text{bs}} - 0.25 \cdot \text{scarcity}\right)\right)
$$

**模型解释**：
- $\text{gap}_{\text{corr}}$ 量化负相关强度：ANN 的通过率（$\rho(q)$）与实际通过率能力（$\sigma$）之间的差距。差距越大，Post-Filter 越无能，BS 的桥接收益潜力越大。
- $0.45 - 1.5 \cdot \text{gap}_{\text{corr}}$：Bridge 收益随相关间隙增大而衰减（间隙极大时即使 BS 也难以穿透），存在收益上界 0.45。
- $(1 - \text{recall}_{\text{post}})$：收益是 Post 召回损失的可恢复部分。
- 最后减去 $0.25 \cdot \text{scarcity}$：候选绝对数量不足时，任何方法都无法保证召回。

### 5.5 延迟估计与策略评分

Post-Filter 延迟估计正比于过取规模：

$$
\text{latency}_{\text{post}} = \frac{K_{\text{overfetch}}}{k}
$$

BS 延迟估计综合考虑搜索宽度和桥接预算：

$$
\text{latency}_{\text{bs}} = \frac{ef + B}{k}
$$

其中 BS 搜索参数动态计算：
- $ef = \text{clamp}\left(18 \cdot \log_2(N) / \sigma,\; 64,\; 384\right)$
- $B = \text{clamp}\left(1.2 \cdot ef,\; 64,\; 512\right)$

最终评分：

$$
\text{score}(a) = \alpha \cdot \text{recall}_{\text{est}}(a) - \beta \cdot \text{latency}_{\text{est}}(a)
$$

其中 $\alpha = 0.8, \beta = 0.2$（召回权重高于延迟）。

**策略选择规则**：
1. **确定性 Pre 路径**：若 $\sigma \cdot N \leq$ `pre_candidate_threshold`（默认 5000），候选数极少 → Pre-Filter（暴力计算代价最低）
2. **负相关路径**：若 $\hat{\rho} < \theta_{\text{pass}}$ AND $\hat{\rho} < \theta_{\text{ratio}} \cdot \sigma$ → Pre-Filter（ANN 处于错误流形，切换暴力计算保召回）
3. **高相关性快速路径**：若 $\hat{\rho} \geq 0.8 \cdot \sigma$ AND $\text{fill\_ratio} \geq 1.0$ → Post-Filter（高置信度场景，直接用 ANN 结果）
4. **评分选择路径**：计算 Post 和 BS 的估计评分，选择最高分策略
5. **回退**：在执行所选策略后若结果不足 $k$，回退到 Pre-Filter

---

## 6. 元数据索引与 Bitmap 代数

### 6.1 Bitmap 谓词求值

谓词求值在 Bitmap 层面以集合代数实现。对于查询谓词 $p_q$ 中涉及的元数据属性，系统将各属性条件映射为 Bitmap 并执行布尔运算。定义：

- **属性 Bitmap** $A_j \in \{0,1\}^N$：第 $i$ 位为 1 当且仅当 $e_i$ 的元数据 $a_i$ 满足第 $j$ 个属性条件
- **正条件 Bitmap**：将所有 must 满足的属性 Bitmap 逐位 AND
- **反条件 Bitmap**：将所有 must_not 满足的属性 Bitmap 逐位 OR
- **候选 Bitmap** $C_{\text{final}}$：正条件 Bitmap 逐位 AND-NOT 反条件 Bitmap

若谓词 $p_q$ 中同时包含离散标签条件和数值区间条件，则将 B+Tree 区间查询返回的 Bitmap 与标签条件 Bitmap 做 AND：

$$
C_{\text{final}} = C_{\text{tag}} \land \left[\text{BTree.Lookup}(\nu_{\text{low}}, \nu_{\text{high}})\right]
$$

单个查询的选择度可通过 Bitmap 的 popcount 高效计算：

$$
\sigma(q) = \frac{\text{popcount}(C_{\text{final}})}{N}
$$

Bitmap 操作在 64 位字上的 SIMD 批量处理，时间复杂度 $O(N / 64)$（理论最优，仅依赖位宽）。

### 6.2 B+Tree 区间查询

数值属性的 B+Tree 存储数据对象 ID 与其数值的对偶，按数值排序。区间查询 $[\nu_{\text{low}}, \nu_{\text{high}}]$：

1. 定位最左叶子（$\nu_{\text{low}}$ 的插入点）：$O(\log_B N)$（$B$ 为分支因子）
2. 顺序扫描叶子链表直至超出上界：$O(|\text{result}|)$
3. 总复杂度：$O(\log_B N + \sigma N)$

---

## 7. 算法复杂度分析

### 7.1 Asymmetric Frontier Search

见 §4.7 复杂度分析表。

### 7.2 Planner

全部决策计算为 $O(1)$ 闭式表达式，不增加额外数据库 I/O。探针搜索开销为 $O(\text{probe} \cdot \log N)$，约 797 次距离计算，占单次查询总延迟的比例 $\ll 1\%$。

### 7.3 Pre-Filter 对比

Pre-Filter 的距离计算次数为 $|\mathcal{C}(q)| = \sigma(q) \cdot N$。当选择度极低时（$\sigma < ef / N$），Pre-Filter 的 Bruteforce 距离计算量甚至小于 ANN 搜索本身的邻居扩展量，因此此时 Pre-Filter 反而是理论最优选择——Planner 的 `pre_candidate_threshold` 路由规则正是基于这一分析。

---

## 8. 数据集设计的理论依据

### 8.1 选择性-相关性二维空间

混合检索方法的有效性取决于 $(\sigma, \rho)$ 在 2D 空间中的位置：

```
         σ (selectivity)
         ↑
   high  │  Pre: O(σN)大, BS: 通过率高    │  Post: 极佳
         │  (需权衡，混合方法关键区域)       │
         │─────────────────────────────────│
   low   │  Pre: O(σN)小, BS: 桥接需         │  Post: 灾难
         │  更长时间                           │  (负相关)
         └──────────────────────────────────→ ρ (pass_rate)
              low (负相关)          high (正相关)
```

本项目的五组数据集（high_sel / med_sel / low_sel / mixed_sel / neg_core）覆盖了此二维空间的关键区域：

| 数据集 | $(\sigma, \rho)$ 位置 | 测试目标 |
|---|---|---|
| high_sel | 高 $\sigma$, 低 $\rho$ | 高选择度负相关极限 |
| low_sel | 低 $\sigma$, 低 $\rho$ | 低选择度负相关极限 |
| med_sel | 中 $\sigma$, 低 $\rho$ | 中段泛化 |
| mixed_sel | 混合 $(\sigma, \rho)$ | Planner 跨区域切换能力 |
| neg_core | 中 $\sigma$, 渐变 $\rho$ | 相关性渐变连续谱 |

### 8.2 K-Means 元数据构造

使用 MiniBatchKMeans 将 $N = 10^6$ 个向量聚类为 $K$ 个簇，每个基对象的元数据 $a_i$ 包含所属簇 ID 作为标签。构造负相关查询：

1. 从簇 $c$ 随机选取查询向量 $x_q$
2. 将 must_tag 设为与 $c$ 的 L2 簇中心距离最远的簇 $c'$ 的 ID
3. 此时 $\mathcal{C}(q)$ 包含簇 $c'$ 的全部对象，而 $P_s(x_q, \mathcal{D})$ 集中在簇 $c$ 附近

这一构造方法确保了 $\rho$ 的可控性：通过调整聚类数 $K$ 控制选择度 $\sigma \approx 1/K$，通过设置 must_tag 与查询来源簇的距离控制相关性强度。

**corrgrades 模式**将查询按 pos/mid/neg 三类分层采样：

- pos (15%)：must_tag = 查询来源簇 → $\rho \approx 1/K$
- mid (15%)：must_tag = 次近簇
- neg (70%)：must_tag = 最远簇 → $\rho \ll 1/K$

这使得单一数据集中同时存在正/中/负相关查询，为 Planner 的跨策略自适应提供了内生的验证环境。

---

## 9. 与相关工作对比的理论定位

### 9.1 相对于 ACORN

ACORN（Patel et al., 2024）通过谓词子图过滤边来约束搜索空间。其核心操作是仅保留连接满足同一谓词节点的边，在查询时进行子图上的搜索。

**理论差异**：
- **边过滤 vs. 双堆导航**：ACORN 通过**缩减图**（删除不符合当前谓词的边）来保证搜索结果满足过滤条件；本方法保留完整图结构，通过 Bad Frontier 的评分函数**选择性穿透**不匹配区域。
- **查询构建时 vs. 搜索时**：ACORN 在查询时根据谓词动态构建子图（Predicate Subgraph），开销与谓词复杂度和图大小的乘积相关；本方法不对图做任何修改，桥接开销由 `bridge_budget` 硬约束。
- **适用性**：ACORN 在正相关场景效率极高，但 mixed_sel 下召回退化——因为谓词子图在混合多粒度下丢失了跨簇连接。本方法保留全图信息，在混合场景下通过 Planner 切换策略未出现同类退化。

### 9.2 相对于 Pre/Post-Filter

将 Pre-Filter 和 Post-Filter 视作本方法在 Planner 决策空间的两个极端策略：

| 策略 | Planner 中的等价条件 |
|---|---|
| Pre-Filter | $\rho(q) < \theta_{\text{pass}}$ AND $\rho(q) < \theta_{\text{ratio}} \cdot \sigma$（负相关检测触发） |
| Post-Filter | $\rho(q) \geq 0.8 \sigma$ AND $\text{fill\_ratio} \geq 1.0$（高相关性、充足填充） |

BS 方法填充了两者之间的策略光谱，是 "Pre 与 Post 的连续插值"，而非离散跳变。

---

## 10. 总结

本项目的核心理论贡献可归纳为以下三个层面：

1. **搜索策略层面**：将受约束的近似最近邻搜索从"单一流形上的 Beam Search"推广为"Good/Bad 双流形的交替探索博弈"（Bridging Search, BS），通过 Bridge 评分函数的组合优化设计，使得算法能够以可控的计算预算穿透向量-元数据不匹配区域。

2. **元决策层面**：将策略选择形式化为基于探针反馈的单步 MDP，提出流形错配的在线检测条件和召回-延迟的解析估计模型，实现了无需人工调参的跨查询自适应。

3. **实验方法层面**：提出选择度-相关性二维评估框架，通过 K-Means 聚类构造了覆盖 $(\sigma, \rho)$ 关键区域的五组基准数据集，为混合检索方法的对比评估提供了系统化的实验设计范式。
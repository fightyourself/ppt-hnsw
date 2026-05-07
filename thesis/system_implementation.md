# 系统实现

DualStrata 系统以 C++17 实现，核心代码约 3,000 行，编译依赖仅需 hnswlib 和 CMake。系统采用模块化设计，各模块之间通过明确定义的接口耦合，便于独立测试和替换。以下从整体架构、数据组织、核心模块和对外接口四个层面说明实现细节。

## 1. 整体架构与数据流

系统启动时加载三项持久化数据：SIFT 格式的向量数据（fvecs），HNSW 索引文件（bin），以及元数据索引文件（meta.idx）。向量数据以 128 维 float 数组常驻内存，HNSW 索引通过 hnswlib 的 `load_index` 接口一次性加载。元数据索引打包了 Bitmap 数组和 B+Tree，在加载阶段完成位向量的内存分配和树的页面反序列化。

一次查询处理的数据流为：CLI 解析参数 → Planner 决策 → Executor 执行 → Evaluator 评估。查询以 CSV 行格式从文件流式读入，每条查询依次经历 Bitmap 谓词求值（获得 $\sigma(q)$ 和候选 Bitmap）、ANN 探针搜索（获得 $\rho(q)$）、Planner 策略选择、对应策略执行、以及结果写回 CSV。

## 2. 元数据索引

元数据索引模块由两个子组件构成，分别对应离散标签过滤和数值区间过滤。

### 2.1 Bitmap 索引

Bitmap 索引为每个离散标签取值维护一个位向量，位向量的长度等于数据集规模 $N$，每位标记对应的数据对象是否拥有该标签。位向量的物理存储使用 `uint64_t` 数组，每 64 个对象占用一个字，空间效率为 $N / 64$ 字节/标签。在多标签数据集（例如 $K=100$、$N=10^6$）中，Bitmap 索引的总存储约为 $100 \times 10^6 / 64 / 1024^2 \approx 1.5$ MB，开销极低。

谓词求值时，系统将 must 条件对应的 Bitmap 做逐字 AND，将 must_not 条件对应的 Bitmap 做逐字 OR 后再与前者做 AND-NOT，得到最终候选 Bitmap。该操作的物理执行是对 64 位字的批量逻辑运算，在 $N=10^6$ 时约需操作 15,625 个字，借助编译器的自动向量化（`-mavx2`）可在数十微秒内完成。计算选择度 $\sigma(q)$ 时，系统对候选 Bitmap 做 `__builtin_popcountll` 逐字累加，结果除以 $N$ 即得 $\sigma(q)$。

在 Bitmap 构建阶段，系统扫描 CSV 格式的元数据文件，将每个对象的标签 ID 映射为 Bitmap 中对应位的置位操作。对于包含多标签的对象，多个 Bitmap 的对应位同时置 1，位向量之间不存在互斥约束。

### 2.2 B+Tree 索引

B+Tree 负责处理数值属性的区间过滤。树中存储的键值对为 `(value, object_id)`，按 value 升序组织。内部节点仅存储键作为路由信息，叶节点存储键值对本身，相邻叶节点通过链表指针串联。

区间查询 $[\nu_{\text{low}}, \nu_{\text{high}}]$ 的执行流程为：从树根出发，递归定位 $\nu_{\text{low}}$ 应插入的最左叶节点，然后沿叶节点链表顺序遍历，直至当前节点的最小键值超过 $\nu_{\text{high}}$。路径中每访问一个叶节点的键值对，系统将该 object_id 对应在最终候选 Bitmap 中的位置 1。叶节点规模由分支因子 $\beta$（默认 64）决定——$\beta$ 取值平衡了树高（影响定位延迟）和叶节点扫描带宽（影响区间覆盖速度）。在 $N=10^6$ 的数据集上，树高约为 3–4 层，区间查询的定位部分需要约 4 次节点访问和数十次键值比较。

Bitmap 和 B+Tree 的结果合并是通过位级 AND 实现的：离散标签条件产生的 Bitmap 作为初始候选，B+Tree 区间查询产生的 Bitmap 按位与其做 AND。多条件组合（例如同时要求标签 A 和范围 B）的求值顺序是：先做 Bitmap 求值（避免 B+Tree 的树遍历开销），再用求值结果裁剪 B+Tree 的实际扫描范围。

## 3. 向量索引集成

系统封装 hnswlib 的 C++ API，提供统一的 `IVectorIndex` 抽象接口。该接口定义了三个核心操作：`build`（构建索引）、`search`（执行搜索）和 `load`/`save`（持久化）。HnswlibBSIndex 是该接口的具体实现，在 hnswlib 的 `HierarchicalNSW` 之上扩展了 Bridging Search 的相关逻辑。

BS 的实现不修改 hnswlib 本身的索引结构。在层间下降阶段，BS 使用 hnswlib 的内建方法逐层获取最近邻入口，但在每层下降后插入 debiased 检查——扫描当前层入口节点的邻居集合，若存在距离在 $1.7\times$ 范围内的谓词满足节点，则将其替换为入口。在层 0 搜索阶段，BS 完全接管搜索逻辑：维护自己的 Good Frontier 和 Bad Frontier 数据结构，通过 hnswlib 的 `getDataByInternalId` 接口获取节点的向量数据计算距离，通过 `get_linklist_at_level` 接口获取邻居列表做 BFS 扩展。双 Frontier 的内存分配在搜索开始时完成，搜索结束后释放，不与索引存储耦合。

索引构建使用推荐的保守参数：$M = 32$（层 0 为 $2M = 64$），$\text{ef\_construction} = 200$。构建完成后将图和向量数据一起序列化为二进制文件，后续启动时通过 `load_index` 直接加载，避免重复构建。在 $N = 10^6, d = 128$ 的 SIFT1M 上，索引文件体积约为 800 MB（向量数据约占 500 MB，图边数据约占 300 MB）。

## 4. 执行引擎

Executor 模块是系统的中枢调度器，对外暴露 `execute(Query, ExecutorMode)` 接口。支持的模式包括 Pre-Filter、Post-Filter、BS 和 Auto（即 DualStrata 的 Planner 模式）。Auto 模式下，Executor 内部调用 Planner 获取建议模式后，再分发到对应的具体执行路径。

Pre-Filter 的执行路径相对直接：从 Bitmap 索引获取候选 Bitmap，将置位的对象 ID 收集到一个 `vector<size_t>` 中，对该列表中的每个向量执行 L2 距离计算，排序后取前 $k$ 个。在 $\sigma = 0.01$ 时，候选列表约 10,000 个 ID，对 128 维向量的 L2 距离计算（每次 128 次乘加操作）在现代 CPU 上可在约 2 ms 内完成。L2 距离计算通过编译器自动向量化（`-mavx2 -mfma`）加速，每条 AVX2 指令处理 8 个 float。

Post-Filter 的执行路径分为两步。第一步调用 hnswlib 的 `searchKnn` 执行纯向量搜索，搜索宽度由动态过取倍率计算得出。第二步对返回的候选序列按 ID 顺序检查谓词 Bitmap，收集前 $k$ 个满足条件的对象。若筛选后的有效结果不足 $k$，Executor 扩大搜索宽度重试。

BS 的执行路径直接调用 HnswlibBSIndex 的 `bridgingSearch` 方法，按照 §4.3 的算法流程执行。桥接预算 $B$ 从 Planner 的输出获取（Auto 模式下）或使用默认值（固定 BS 模式下）。回退保障在所有模式中统一处理：若策略执行完成后 $R_k(q)$ 规模不足 $k$，Executor 自动以 Pre-Filter 补充缺失的结果。

## 5. Planner 模块

Planner 的实现遵循无状态设计——每次决策只依赖当前查询的 $(\sigma, \rho)$，不维护跨查询的状态变量和模型参数。这简化了实现，也使策略选择行为的分析和调试更加透明。

Planner 对外暴露 `selectMode(N, k, sigma, rho) → ExecutorMode` 的纯函数接口。内部逻辑按 §4.2.3 的策略选择链实现：依次检查候选规模阈值、高相关性快速通道条件和负相关检测条件，若均不命中则在 Post-Filter 和 BS 之间按评分比较选择。评分函数分别对 Post-Filter 和 BS 估计延迟，比较后选取延迟较低的策略。召回率估计模型（参见 §4.2.3）决定了 $\rho$ 信号处于中间地带时系统对 Post 和 BS 的倾向程度。

在实现上，Planner 独立于元数据索引和向量索引运行——它只接收 $\sigma$ 和 $\rho$ 的数值结果，不直接访问 Bitmap 或 HNSW 的内部数据结构。这种松耦合设计使得在未来的版本中替换 Planner 为更复杂的决策模型时，其他模块无需修改。

## 6. 数据 I/O 与命令行接口

向量数据的读写使用 SIFT 标准的 fvecs 格式：每个文件以一个小端序 32 位整数开头指示向量维度，随后紧跟维度数个 float。批量查询从 CSV 文件中读取，每行包含查询 ID、查询向量在 fvecs 文件中的行偏移和谓词条件。查询向量和谓词条件的分离存储允许同一组查询向量以不同的谓词条件重复实验。

运行结果的 CSV 输出包含查询 ID、选择度、延迟（毫秒）、结果 ID 列表（`|` 分隔）、距离列表、桥接扩展次数和桥接发现节点数。后两个字段仅在 BS 或 Auto（当路由至 BS）模式下非零，为实验结果分析中的搜索行为统计提供数据。

系统通过 `ppt_cli` 命令行工具对外交互，支持以下子命令：

| 命令 | 功能 |
|---|---|
| `metadata_build` | 从 CSV 元数据文件构建 Bitmap + B+Tree 索引，序列化为 meta.idx |
| `metadata_eval` | 对 CSV 查询文件中的谓词做选择度计算，输出每查询的 $\sigma$ |
| `run` | 执行查询（支持 pre\_filter / post\_filter / bs / auto 四种模式） |
| `eval` | 对 run 的结果 CSV 和 ground truth CSV 做召回率和延迟评估 |

参数传递使用字符串映射（`map<string,string>`）解析 CLI 参数，调用方以 key-value 对的形式传入所有配置。该设计在原型阶段平衡了参数传递的灵活性和实现复杂度——参数的新增不需要修改函数签名，仅需要在调用链中传递 key-value 映射。

## 7. 编译与依赖

项目使用 CMake 构建系统，要求 C++17 标准。外部依赖仅有 hnswlib（以 git submodule 引入），编译时静态链接进可执行文件。向量化加速通过编译器标志 `-mavx2 -mfma` 启用，在 Bitmap 逐字操作和 L2 距离计算两个热点路径上利用 SIMD。构建产物为单一可执行文件 `ppt_cli`，无需运行时依赖。

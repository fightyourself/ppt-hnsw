# PPT Hybrid Retrieval System (DualStrata)

混合检索系统，支持 Pre-Filter、Post-Filter、Bridging Search（BS）和 DualStrata Planner（Auto）模式。

## 数据集

本系统在 SIFT1M 基础上构造五组数据集（详见 `outputs/` 目录）：
- `low_sel` — 低选择度（σ ≈ 0.01）
- `med_sel` — 中等选择度（σ ≈ 0.05）
- `high_sel` — 高选择度（σ ≈ 0.10）
- `neg_core` — 强负相关（70% 负 / 15% 正 / 15% 中相关）
- `mixed_sel` — 多粒度标签混合（100/30/10 层次标签）

## 依赖

- 编译器支持 C++17
- FAISS（可选，位于 `/opt/faiss-avx2`）

## 编译

```bash
# 默认（使用 hnswlib）
cmake -S . -B build
cmake --build build -j"$(nproc)"

# 启用 FAISS
cmake -S . -B build_faiss \
  -DUSE_FAISS=ON \
  -DCMAKE_PREFIX_PATH=/opt/faiss-avx2
cmake --build build_faiss -j"$(nproc)"
```

## CLI 命令

```bash
# 构建元数据索引
./build/ppt_cli metadata_build \
  --meta_csv ./outputs_highsel/object_meta.csv \
  --out_index ./outputs_highsel/meta.idx

# 评估选择度
./build/ppt_cli metadata_eval \
  --meta_index ./outputs_highsel/meta.idx \
  --pred_csv ./outputs_highsel/query_predicates.csv \
  --out_csv ./outputs_highsel/selectivity.csv

# 运行检索模式（pre_filter / post_filter / bs / auto / ground_truth）
./build/ppt_cli run \
  --mode auto \
  --vector_index hnswlib_joint \
  --vector_index_path ./index/hnsw_joint.bin \
  --base_fvecs sift_base.fvecs \
  --query_fvecs sift_query.fvecs \
  --meta_index ./outputs_highsel/meta.idx \
  --pred_csv ./outputs_highsel/query_predicates.csv \
  --out_csv ./outputs_highsel/auto.csv

# 评估
./build/ppt_cli eval \
  --gt_csv ./outputs_highsel/gt.csv \
  --run_csv ./outputs_highsel/post.csv \
  --k 10 \
  --out_dir ./outputs_highsel/eval_post
```

## 实验结果统一汇总

为避免手工统计口径错误，使用统一脚本：`scripts/summarize_eval.sh`。

统计口径固定为：

- `recall` 使用 `per_query_eval.csv` 第 4 列 `recall_at_k`
- `latency` 使用 `per_query_eval.csv` 第 3 列 `latency_ms`

常用示例：

```bash
# 统计 opt_full，并导出长表 CSV
./scripts/summarize_eval.sh \
  --base-dir /root/workspace/ppt-hnsw/outputs \
  --suffix opt_full \
  --datasets low_sel,med_sel,high_sel,mixed_sel,neg_core \
  --methods pre_filter,post_filter,bs,auto,acorn \
  --out-csv /root/workspace/ppt-hnsw/outputs/summary_opt_full.csv

# 统计所有 post_filter 结果（包含不同 suffix），以 markdown 表输出
./scripts/summarize_eval.sh \
  --base-dir /root/workspace/ppt-hnsw/outputs \
  --methods post_filter \
  --format md
```

更多参数见：`./scripts/summarize_eval.sh --help` 和 `output_format_spec.md`。

## 数据生成

使用 Python 脚本一次性生成五组实验数据集（`low_sel` / `med_sel` / `high_sel` / `mixed_sel` / `neg_core`）：

```bash
python3 tools/generate_negcorr_data.py all \
  --base_fvecs /root/workspace/sift/sift_base.fvecs \
  --out_dir ./outputs \
  --query_count 10000 \
  --topk 10 \
  --seed 42
```

每个数据集目录会输出：

- `object_meta.csv`
- `query.fvecs`
- `query_predicates.csv`
- `selectivity_report.csv`

可选参数：

- `--neg_ratio`：控制 `neg_core` 中负相关查询占比（默认 `0.70`）
- `--max_base_vectors`：仅用于快速 smoke test（例如 `--max_base_vectors 50000`）

## 作图

```bash
python ./tools/plot_metrics.py \
  --method_eval pre_filter=./outputs_highsel/eval_pre_full \
  --method_eval post_filter=./outputs_highsel/eval_post_full \
  --method_eval joint_filter=./outputs_highsel/eval_joint_adaptive_full \
  --method_eval auto=./outputs_highsel/eval_auto_new_full \
  --out_dir ./outputs_highsel/plots
```
ppt-hnsw/
  include/
    common.hpp
    dataset.hpp
    metadata.hpp
    vector_index.hpp
    executor.hpp
    evaluator.hpp
  src/
    main.cpp
    dataset.cpp
    metadata.cpp
    vector_index.cpp
    executor.cpp
    evaluator.cpp
  CMakeLists.txt
```

## 可扩展设计点

- `IVectorIndex`：向量索引统一接口，支持 `brute` 和 `faiss_hnsw`（编译时打开 `USE_FAISS`）
- `MetadataIndex`：标签 bitmap + 数值区间检索 + 谓词集合运算
- Executor 独立：`PreFilterExecutor`、`PostFilterExecutor` 分离，便于后续加 `BSExecutor`
- CLI 子命令化：`prepare / metadata_build / metadata_eval / run / eval`

## Ubuntu + FAISS（与你现有环境对齐）

你已有 `/opt/faiss-avx2` 安装后，可这样编译：

```bash
cmake -S . -B build_faiss \
  -DUSE_FAISS=ON \
  -DCMAKE_PREFIX_PATH=/opt/faiss-avx2
cmake --build build_faiss -j"$(nproc)"
```

## 运行流程（对应毕设前 4 点 + 统计）

### 1) 数据准备

```bash
./ppt_cli prepare \
  --base_fvecs /root/workspace/sift/sift_base.fvecs \
  --query_fvecs /root/workspace/sift/sift_query.fvecs \
  --out_dir ../outputs \
  --tag_vocab 256 \
  --tags_per_object 3 \
  --topk 10 \
  --range_width 0.2
```

输出：`object_meta.csv`, `query_predicates.csv`

可以通过调整`--tag_vocab`、`--tags_per_object`、`--range_width`来调整选择度

也可以使用 Python 脚本生成（推荐后续把 C++ 聚焦在检索部分）：

```bash
python3 tools/generate_negcorr_data.py prepare \
  --base_fvecs /root/workspace/sift/sift_base.fvecs \
  --query_fvecs /root/workspace/sift/sift_query.fvecs \
  --out_dir ../outputs \
  --tag_vocab 256 \
  --tags_per_object 3 \
  --topk 10 \
  --range_width 0.2
```

构造查询负相关数据集（低选择性 0.01-0.05 的推荐起点）：

```bash
python3 tools/generate_negcorr_data.py negcorr \
  --base_fvecs /root/workspace/sift/sift_base.fvecs \
  --out_dir ../outputs_negcorr \
  --query_count 10000 \
  --n_clusters 50 \
  --topk 10 \
  --seed 42
```

`negcorr` 模式会输出：
- `object_meta.csv`
- `query.fvecs`
- `query_predicates.csv`（默认负相关）
- `query_predicates_neg.csv`（负相关）
- `query_predicates_pos.csv`（正相关对照组）
- `selectivity_report.csv`、`cluster_stats.csv`

### 2) 元数据索引落盘

```bash
./ppt_cli metadata_build \
  --meta_csv ../outputs/object_meta.csv \
  --out_index ../outputs/meta.idx
```

### 3) 元数据选择度统计

```bash
./ppt_cli metadata_eval \
  --meta_index ../outputs/meta.idx \
  --pred_csv ../outputs/query_predicates.csv \
  --out_csv ../outputs/selectivity.csv
```

### 4) 真值基线

```bash
./ppt_cli run \
  --mode ground_truth \
  --base_fvecs /root/workspace/sift/sift_base.fvecs \
  --query_fvecs /root/workspace/sift/sift_query.fvecs \
  --meta_index ../outputs/meta.idx \
  --pred_csv ../outputs/query_predicates.csv \
  --out_csv ../outputs/gt.csv
```

### 5) Pre-Filter + Brute Force

```bash
./ppt_cli run \
  --mode pre_filter \
  --base_fvecs /root/workspace/sift/sift_base.fvecs \
  --query_fvecs /root/workspace/sift/sift_query.fvecs \
  --meta_index ../outputs/meta.idx \
  --pred_csv ../outputs/query_predicates.csv \
  --out_csv ../outputs/pre.csv
```

### 6) Post-Filter HNSW（单路径自动 load-or-build）

```bash
./ppt_cli run \
  --mode post_filter \
  --vector_index faiss_hnsw \
  --vector_index_path ../outputs/hnsw.faiss \
  --overfetch_k 200 \
  --base_fvecs /root/workspace/sift/sift_base.fvecs \
  --query_fvecs /root/workspace/sift/sift_query.fvecs \
  --meta_index ../outputs/meta.idx \
  --pred_csv ../outputs/query_predicates.csv \
  --out_csv ../outputs/post.csv
```

说明：

- 首次运行若 `../outputs/hnsw.faiss` 不存在，会构建并保存 HNSW 索引。
- 后续运行若文件已存在，会直接加载索引并跳过重建。

### 7) 为每个方案生成评估数据

先对 pre_filter 生成评估数据：

```bash
./ppt_cli eval \
  --gt_csv ../outputs/gt.csv \
  --run_csv ../outputs/pre.csv \
  --k 10 \
  --out_dir ../outputs/eval_pre
```

再对 post_filter(HNSW) 生成评估数据：

```bash
./ppt_cli eval \
  --gt_csv ../outputs/gt.csv \
  --run_csv ../outputs/post.csv \
  --k 10 \
  --out_dir ../outputs/eval_post
```

ground_truth 自身可直接作为对比中的“上界”点集：

```bash
./ppt_cli eval \
  --gt_csv ../outputs/gt.csv \
  --run_csv ../outputs/gt.csv \
  --k 10 \
  --out_dir ../outputs/eval_gt
```

输出：

- `per_query_eval.csv`
- `selectivity_recall_latency.csv`

### 8) 把多个方案画在同一张图上（论文对比图）

```bash
python ./tools/plot_metrics.py \
  --method_eval ground_truth=./outputs/eval_gt \
  --method_eval pre_filter=./outputs/eval_pre \
  --method_eval post_filter_hnsw=./outputs/eval_post \
  --out_dir ./outputs/compare_plots \
  --title_prefix sift
```

输出对比图：

- `selectivity_recall_compare.png`
- `latency_recall_compare.png`

Windows 单行示例：

```bash
python ./tools/plot_metrics.py --method_eval ground_truth=./outputs/eval_gt --method_eval pre_filter=./outputs/eval_pre --method_eval post_filter_hnsw=./outputs/eval_post --out_dir ./outputs/compare_plots --title_prefix sift
```

兼容单方案作图（旧用法仍可用）：

```bash
python ./tools/plot_metrics.py \
  --bucket_csv ./outputs/eval_post/selectivity_recall_latency.csv \
  --per_query_csv ./outputs/eval_post/per_query_eval.csv \
  --out_dir ./outputs/eval_post/plots \
  --title_prefix post_filter
```

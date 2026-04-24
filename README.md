# PPT Hybrid Retrieval System

这个目录是按你当前毕设路线搭建的可扩展代码骨架，覆盖：

1. 数据准备（为 SIFT 生成结构化属性和查询谓词）
2. 真值基线（先过滤再精排）
3. 元数据索引（bitmap + 数值区间索引 + 选择度计算）
4. Post-Filter / Pre-Filter 基线
5. 评估统计（导出选择度-召回率、时延-召回率作图数据）

## 目录结构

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
- Executor 独立：`PreFilterExecutor`、`PostFilterExecutor` 分离，便于后续加 `JointFilterExecutor`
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

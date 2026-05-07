# 输出格式规范

本文档定义 `ppt_cli run` 与 `ppt_cli eval` 的输出 CSV 结构，作为统一实验结果口径。

## 1. `run` 命令输出格式

`run` 会写出逐查询结果 CSV，表头固定为：

```csv
qid,selectivity,latency_ms,ids,distances,bridge_expansions,bridge_discovered_pass
```

### 字段说明

| 字段名 | 类型 | 含义 |
|---|---|---|
| `qid` | int | 查询 ID |
| `selectivity` | float | 该查询谓词选择度 |
| `latency_ms` | float | 单查询执行耗时（毫秒） |
| `ids` | string | 返回结果 ID 列表，`|` 分隔，整体用双引号包裹 |
| `distances` | string | 与 `ids` 对应的距离列表，`|` 分隔，整体用双引号包裹 |
| `bridge_expansions` | int | 桥接扩展次数 |
| `bridge_discovered_pass` | int | 桥接阶段发现的通过过滤节点数 |

### 不同模式下桥接字段约定

- `pre_filter`：`bridge_expansions=0`，`bridge_discovered_pass=0`
- `post_filter`：`bridge_expansions=0`，`bridge_discovered_pass=0`
- `bs`：两个桥接字段可大于 0
- `auto`：DualStrata Planner 自适应路由，当路由到 `bs` 路径时可大于 0；路由到 `pre/post` 时为 0
- `ground_truth`：两个桥接字段为 0

### 行示例

```csv
0,0.007836,2.50074,"123|456|789","0.421|0.557|0.603",0,0
```

## 2. `eval` 命令输出格式

`eval` 会输出两个文件：

1) `per_query_eval.csv`（逐查询）

```csv
qid,selectivity,latency_ms,recall_at_k
```

2) `selectivity_recall_latency.csv`（按选择度分桶汇总）

```csv
selectivity_bucket,query_count,avg_recall,avg_latency_ms
```

### `per_query_eval.csv` 列位置约定（用于脚本统计）

- `$1` = `qid`
- `$2` = `selectivity`
- `$3` = `latency_ms`
- `$4` = `recall_at_k`

> 注意：统计平均召回必须使用第 4 列（`recall_at_k`），不能使用第 2 列。

## 3. 推荐统计口径

从 `per_query_eval.csv` 计算整体均值时：

- 平均召回：对 `recall_at_k` 求均值
- 平均延迟：对 `latency_ms` 求均值

示例（awk）：

```bash
awk -F',' 'NR>1 && $4!="" {r+=$4;l+=$3;c++} END{printf "avg_recall=%.4f avg_latency=%.3fms\n", r/c, l/c}' per_query_eval.csv
```

## 4. 统一汇总脚本用法

仓库内提供统一统计脚本：`scripts/summarize_eval.sh`。

该脚本会自动扫描：

```text
<base-dir>/<dataset>/eval_<method>[_<suffix>]/per_query_eval.csv
```

并按统一口径统计：

- `avg_recall` = `per_query_eval.csv` 第 4 列 `recall_at_k`
- `avg_latency_ms` = 第 3 列 `latency_ms`

### 常用参数

| 参数 | 说明 |
|---|---|
| `--base-dir DIR` | 结果根目录（默认 `/root/workspace/ppt-hnsw/outputs`） |
| `--suffix NAME` | 仅统计 `eval_<method>_<NAME>` 的目录 |
| `--datasets a,b,c` | 仅统计指定数据集 |
| `--methods x,y,z` | 仅统计指定方法 |
| `--format table|csv|md` | 标准输出格式（默认 `table`） |
| `--out-csv FILE` | 额外导出长表 CSV |
| `--strict-header` | 要求第 4 列必须是 `recall_at_k`，否则报错退出 |
| `--include-missing` | 当同时指定 `--datasets` 和 `--methods` 时，输出缺失组合占位行 |

### 示例

1) 统计 `opt_full` 全量实验并导出 CSV：

```bash
./scripts/summarize_eval.sh \
  --base-dir /root/workspace/ppt-hnsw/outputs \
  --suffix opt_full \
  --datasets low_sel,med_sel,high_sel,mixed_sel,neg_core \
  --methods pre_filter,post_filter,bs,auto,acorn \
  --out-csv /root/workspace/ppt-hnsw/outputs/summary_opt_full.csv
```

2) 统计所有 `post_filter` 结果（包含不同 suffix，如 `opt_full`、`fixed200_small_300`）：

```bash
./scripts/summarize_eval.sh \
  --base-dir /root/workspace/ppt-hnsw/outputs \
  --methods post_filter \
  --format md
```

3) 严格校验表头：

```bash
./scripts/summarize_eval.sh --strict-header
```

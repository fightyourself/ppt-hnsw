#!/usr/bin/env bash
# Run full benchmark on ACORN-compatible 5 datasets.
set -euo pipefail

PPT="/root/workspace/ppt-hnsw/build/ppt_cli"
ACORN="/root/workspace/ACORN/build/demos/acorn_ppt_runner"
BASE="/root/workspace/ppt-hnsw"
SIFT_BASE="/root/workspace/sift/sift_base.fvecs"
SHARED_HNSW="$BASE/index/hnsw_joint.bin"

DATASETS=(neg_core low_sel med_sel high_sel mixed_sel)

if [[ ! -x "$PPT" ]]; then
  echo "ppt_cli not found or not executable: $PPT" >&2
  exit 1
fi

if [[ ! -f "$SIFT_BASE" ]]; then
  echo "sift base file not found: $SIFT_BASE" >&2
  exit 1
fi

if [[ ! -f "$SHARED_HNSW" ]]; then
  echo "shared HNSW index not found: $SHARED_HNSW" >&2
  exit 1
fi

echo "=== RUN: ground truth ==="
for ds in "${DATASETS[@]}"; do
  D="$BASE/outputs/$ds"
  Q="$D/query.fvecs"
  echo "[$ds] ground_truth..."
  "$PPT" run --mode ground_truth \
    --base_fvecs "$SIFT_BASE" \
    --query_fvecs "$Q" \
    --meta_index "$D/meta.idx" \
    --pred_csv "$D/query_predicates.csv" \
    --out_csv "$D/gt.csv"
done

echo "=== RUN: pre_filter ==="
for ds in "${DATASETS[@]}"; do
  D="$BASE/outputs/$ds"
  Q="$D/query.fvecs"
  echo "[$ds] pre_filter..."
  "$PPT" run --mode pre_filter \
    --base_fvecs "$SIFT_BASE" \
    --query_fvecs "$Q" \
    --meta_index "$D/meta.idx" \
    --pred_csv "$D/query_predicates.csv" \
    --out_csv "$D/pre_filter_opt_full.csv"
done

echo "=== RUN: post_filter (HNSW) ==="
for ds in "${DATASETS[@]}"; do
  D="$BASE/outputs/$ds"
  Q="$D/query.fvecs"
  echo "[$ds] post_filter..."
  "$PPT" run --mode post_filter \
    --vector_index hnswlib_bs \
    --vector_index_path "$SHARED_HNSW" \
    --base_fvecs "$SIFT_BASE" \
    --query_fvecs "$Q" \
    --meta_index "$D/meta.idx" \
    --pred_csv "$D/query_predicates.csv" \
    --out_csv "$D/post_filter_opt_full.csv"
done

echo "=== RUN: bs / auto ==="
for ds in "${DATASETS[@]}"; do
  D="$BASE/outputs/$ds"
  Q="$D/query.fvecs"
  for mode in bs auto; do
    echo "[$ds] $mode..."
    "$PPT" run --mode "$mode" \
      --vector_index hnswlib_bs \
      --vector_index_path "$SHARED_HNSW" \
      --base_fvecs "$SIFT_BASE" \
      --query_fvecs "$Q" \
      --meta_index "$D/meta.idx" \
      --pred_csv "$D/query_predicates.csv" \
      --out_csv "$D/${mode}_opt_full.csv" \
      --ef_search 64
  done
done

if [[ -x "$ACORN" ]]; then
  echo "=== RUN: ACORN ==="
  for ds in "${DATASETS[@]}"; do
    D="$BASE/outputs/$ds"
    Q="$D/query.fvecs"
    echo "[$ds] acorn..."
    "$ACORN" \
      --base_fvecs "$SIFT_BASE" \
      --query_fvecs "$Q" \
      --base_attrs_json "$D/acorn_inputs/base_attrs.json" \
      --query_filters_json "$D/acorn_inputs/query_filters.json" \
      --out_csv "$D/acorn_opt_full.csv"
  done
else
  echo "WARN: ACORN runner not found/executable, skip ACORN benchmark: $ACORN"
fi

echo "=== EVAL ==="
for ds in "${DATASETS[@]}"; do
  D="$BASE/outputs/$ds"
  GT="$D/gt.csv"

  for suffix in pre_filter post_filter bs auto; do
    echo "eval: $ds/$suffix"
    "$PPT" eval \
      --gt_csv "$GT" \
      --run_csv "$D/${suffix}_opt_full.csv" \
      --k 10 \
      --out_dir "$D/eval_${suffix}_opt_full"
  done

  if [[ -f "$D/acorn_opt_full.csv" ]]; then
    echo "eval: $ds/acorn"
    "$PPT" eval \
      --gt_csv "$GT" \
      --run_csv "$D/acorn_opt_full.csv" \
      --k 10 \
      --out_dir "$D/eval_acorn_opt_full"
  fi
done

echo "=== ALL DONE ==="

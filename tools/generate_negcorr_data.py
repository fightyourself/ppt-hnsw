#!/usr/bin/env python3
"""Generate PPT-HNSW metadata/predicate datasets.

This script has two modes:
1) `prepare`: Python replacement of C++ `cmd_prepare` random generation.
2) `negcorr`: Build a query-negative-correlation benchmark via vector clustering.
"""

from __future__ import annotations

import argparse
import csv
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass
class ObjectMeta:
    object_id: int
    tags: list[int]
    numeric_value: float


@dataclass
class QueryPredicate:
    qid: int
    topk: int
    must_tags: list[int]
    must_not_tags: list[int]
    num_low: float | None
    num_high: float | None


def read_fvecs(path: Path, max_vectors: int | None = None) -> np.ndarray:
    """Read fvecs as float32 array [n, d]."""
    if not path.exists():
        raise FileNotFoundError(f"fvecs file not found: {path}")

    file_size = path.stat().st_size
    if file_size < 4:
        raise ValueError(f"invalid fvecs file (too small): {path}")

    with path.open("rb") as f:
        raw_dim = f.read(4)
    if len(raw_dim) != 4:
        raise ValueError(f"invalid fvecs file (cannot read dim): {path}")

    dim = struct.unpack("<i", raw_dim)[0]
    if dim <= 0:
        raise ValueError(f"invalid fvecs dimension {dim} in {path}")

    stride = 4 + 4 * dim
    if file_size % stride != 0:
        raise ValueError(f"broken fvecs file, size not divisible by stride: {path}")

    n = file_size // stride
    if max_vectors is not None:
        n = min(n, max_vectors)

    dtype = np.dtype([("dim", "<i4"), ("vec", "<f4", (dim,))])
    mmap = np.memmap(path, mode="r", dtype=dtype, shape=(n,))
    if not np.all(mmap["dim"] == dim):
        raise ValueError(f"inconsistent dimensions in fvecs file: {path}")

    return np.array(mmap["vec"], dtype=np.float32, copy=True)


def write_fvecs(path: Path, vectors: np.ndarray) -> None:
    """Write float32 array [n, d] to fvecs format."""
    if vectors.ndim != 2:
        raise ValueError("vectors must be 2D")
    vectors = np.asarray(vectors, dtype=np.float32)
    n, d = vectors.shape

    dtype = np.dtype([("dim", "<i4"), ("vec", "<f4", (d,))])
    out = np.empty(n, dtype=dtype)
    out["dim"] = d
    out["vec"] = vectors

    path.parent.mkdir(parents=True, exist_ok=True)
    out.tofile(path)


def write_object_meta_csv(path: Path, objects: list[ObjectMeta]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("id,tags,numeric_value\n")
        for obj in objects:
            tags = "|".join(str(t) for t in obj.tags)
            f.write(f'{obj.object_id},"{tags}",{obj.numeric_value:.6f}\n')


def write_query_predicates_csv(path: Path, predicates: list[QueryPredicate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("qid,topk,must_tags,must_not_tags,num_low,num_high\n")
        for q in predicates:
            must_tags = "|".join(str(t) for t in q.must_tags)
            must_not_tags = "|".join(str(t) for t in q.must_not_tags)
            low = "" if q.num_low is None else f"{q.num_low:.6f}"
            high = "" if q.num_high is None else f"{q.num_high:.6f}"
            f.write(f'{q.qid},{q.topk},"{must_tags}","{must_not_tags}",{low},{high}\n')


def run_prepare_mode(args: argparse.Namespace) -> None:
    base_path = Path(args.base_fvecs)
    query_path = Path(args.query_fvecs)
    out_dir = Path(args.out_dir)

    if args.tags_per_object > args.tag_vocab:
        raise ValueError("tags_per_object cannot be larger than tag_vocab")

    base = read_fvecs(base_path)
    queries = read_fvecs(query_path)

    rng = np.random.default_rng(args.seed)

    objects: list[ObjectMeta] = []
    for object_id in range(base.shape[0]):
        tags = rng.choice(args.tag_vocab, size=args.tags_per_object, replace=False).tolist()
        objects.append(ObjectMeta(object_id=object_id, tags=tags, numeric_value=float(rng.random())))

    predicates: list[QueryPredicate] = []
    half = args.range_width / 2.0
    for qid in range(queries.shape[0]):
        must_tags = [int(rng.integers(0, args.tag_vocab))]
        if qid % 3 == 0:
            must_tags.append(int(rng.integers(0, args.tag_vocab)))

        must_not_tags: list[int] = []
        if qid % 5 == 0:
            must_not_tags.append(int(rng.integers(0, args.tag_vocab)))

        center = float(rng.random())
        num_low = max(0.0, center - half)
        num_high = min(1.0, center + half)
        predicates.append(
            QueryPredicate(
                qid=qid,
                topk=args.topk,
                must_tags=must_tags,
                must_not_tags=must_not_tags,
                num_low=num_low,
                num_high=num_high,
            )
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_object_meta_csv(out_dir / "object_meta.csv", objects)
    write_query_predicates_csv(out_dir / "query_predicates.csv", predicates)

    print(f"prepare done: generated object_meta.csv and query_predicates.csv in {out_dir}")


def build_cluster_mapping(centers: np.ndarray) -> np.ndarray:
    """For each cluster, pick the farthest other cluster as negative target."""
    k = centers.shape[0]
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
    np.fill_diagonal(dists, -1.0)
    return np.argmax(dists, axis=1)


def run_negcorr_mode(args: argparse.Namespace) -> None:
    base_path = Path(args.base_fvecs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base = read_fvecs(base_path)
    n, dim = base.shape
    if args.n_clusters < 2:
        raise ValueError("n_clusters must be >= 2")
    if args.n_clusters > n:
        raise ValueError("n_clusters must be <= number of base vectors")

    rng = np.random.default_rng(args.seed)

    if args.cluster_sample > 0 and args.cluster_sample < n:
        fit_idx = rng.choice(n, size=args.cluster_sample, replace=False)
        fit_data = base[fit_idx]
        print(f"clustering sample: {fit_data.shape[0]} vectors (dim={dim})")
    else:
        fit_data = base
        print(f"clustering all base vectors: {fit_data.shape[0]} vectors (dim={dim})")

    kmeans = MiniBatchKMeans(
        n_clusters=args.n_clusters,
        random_state=args.seed,
        batch_size=args.batch_size,
        n_init="auto",
        max_iter=args.max_iter,
    )
    kmeans.fit(fit_data)

    labels = kmeans.predict(base)
    centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    farthest_target = build_cluster_mapping(centers)

    cluster_members: list[np.ndarray] = []
    cluster_sizes = np.zeros(args.n_clusters, dtype=np.int64)
    for cid in range(args.n_clusters):
        members = np.flatnonzero(labels == cid)
        cluster_members.append(members)
        cluster_sizes[cid] = members.shape[0]
        if members.shape[0] == 0:
            raise RuntimeError(f"empty cluster found: {cid}; try changing seed or n_clusters")

    objects: list[ObjectMeta] = []
    random_tag_low = args.n_clusters
    random_tag_high = args.n_clusters + args.random_tag_vocab

    for object_id in range(n):
        primary_tag = int(labels[object_id])
        tags = [primary_tag]
        if args.extra_random_tags > 0:
            extra = rng.choice(
                np.arange(random_tag_low, random_tag_high, dtype=np.int32),
                size=args.extra_random_tags,
                replace=False,
            ).tolist()
            tags.extend(int(t) for t in extra)
        objects.append(ObjectMeta(object_id=object_id, tags=tags, numeric_value=float(rng.random())))

    query_vectors = np.empty((args.query_count, dim), dtype=np.float32)
    pred_neg: list[QueryPredicate] = []
    pred_pos: list[QueryPredicate] = []

    source_clusters = rng.integers(0, args.n_clusters, size=args.query_count)

    for qid, source_c in enumerate(source_clusters.tolist()):
        members = cluster_members[source_c]
        object_idx = int(members[rng.integers(0, members.shape[0])])
        query_vectors[qid] = base[object_idx]

        neg_tag = int(farthest_target[source_c])
        pos_tag = int(source_c)

        pred_neg.append(
            QueryPredicate(
                qid=qid,
                topk=args.topk,
                must_tags=[neg_tag],
                must_not_tags=[],
                num_low=None,
                num_high=None,
            )
        )
        pred_pos.append(
            QueryPredicate(
                qid=qid,
                topk=args.topk,
                must_tags=[pos_tag],
                must_not_tags=[],
                num_low=None,
                num_high=None,
            )
        )

    write_object_meta_csv(out_dir / "object_meta.csv", objects)
    write_fvecs(out_dir / "query.fvecs", query_vectors)
    write_query_predicates_csv(out_dir / "query_predicates.csv", pred_neg)
    write_query_predicates_csv(out_dir / "query_predicates_neg.csv", pred_neg)
    write_query_predicates_csv(out_dir / "query_predicates_pos.csv", pred_pos)

    report_path = out_dir / "selectivity_report.csv"
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "qid",
                "source_cluster",
                "neg_target_cluster",
                "pos_target_cluster",
                "neg_selectivity",
                "pos_selectivity",
            ]
        )
        for qid, source_c in enumerate(source_clusters.tolist()):
            neg_tag = int(farthest_target[source_c])
            pos_tag = int(source_c)
            neg_sel = cluster_sizes[neg_tag] / float(n)
            pos_sel = cluster_sizes[pos_tag] / float(n)
            writer.writerow([qid, source_c, neg_tag, pos_tag, f"{neg_sel:.6f}", f"{pos_sel:.6f}"])

    cluster_path = out_dir / "cluster_stats.csv"
    with cluster_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["cluster_id", "size", "selectivity"])
        for cid in range(args.n_clusters):
            writer.writerow([cid, int(cluster_sizes[cid]), f"{cluster_sizes[cid] / float(n):.6f}"])

    neg_sels = cluster_sizes[farthest_target[source_clusters]] / float(n)
    print("negcorr done:")
    print(f"  out_dir: {out_dir}")
    print(f"  base vectors: {n}")
    print(f"  queries: {args.query_count}")
    print(f"  n_clusters: {args.n_clusters}")
    print(f"  neg selectivity mean: {neg_sels.mean():.6f}")
    print(f"  neg selectivity min/max: {neg_sels.min():.6f}/{neg_sels.max():.6f}")
    print("  files: object_meta.csv, query.fvecs, query_predicates.csv, query_predicates_neg.csv, query_predicates_pos.csv,")
    print("         selectivity_report.csv, cluster_stats.csv")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate random or negative-correlation datasets for PPT-HNSW")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_prepare = sub.add_parser("prepare", help="Python replacement for C++ cmd_prepare")
    p_prepare.add_argument("--base_fvecs", required=True)
    p_prepare.add_argument("--query_fvecs", required=True)
    p_prepare.add_argument("--out_dir", required=True)
    p_prepare.add_argument("--tag_vocab", type=int, default=256)
    p_prepare.add_argument("--tags_per_object", type=int, default=3)
    p_prepare.add_argument("--topk", type=int, default=10)
    p_prepare.add_argument("--seed", type=int, default=42)
    p_prepare.add_argument("--range_width", type=float, default=0.2)

    p_neg = sub.add_parser("negcorr", help="Generate query-negative-correlation benchmark")
    p_neg.add_argument("--base_fvecs", required=True)
    p_neg.add_argument("--out_dir", required=True)
    p_neg.add_argument("--query_count", type=int, default=10000)
    p_neg.add_argument("--topk", type=int, default=10)
    p_neg.add_argument("--seed", type=int, default=42)
    p_neg.add_argument("--n_clusters", type=int, default=50)
    p_neg.add_argument("--cluster_sample", type=int, default=200000)
    p_neg.add_argument("--batch_size", type=int, default=8192)
    p_neg.add_argument("--max_iter", type=int, default=100)
    p_neg.add_argument("--extra_random_tags", type=int, default=2)
    p_neg.add_argument("--random_tag_vocab", type=int, default=256)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "prepare":
        run_prepare_mode(args)
        return

    if args.mode == "negcorr":
        run_negcorr_mode(args)
        return

    raise ValueError(f"unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()

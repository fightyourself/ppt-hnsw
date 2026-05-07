#!/usr/bin/env python3
"""Generate selective and (anti-)correlated hybrid retrieval datasets.

Outputs per dataset:
  - object_meta.csv
  - query.fvecs
  - query_predicates.csv
  - selectivity_report.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass
class QueryRow:
    qid: int
    topk: int
    must_tag: int
    query_type: str
    source_cluster: int
    target_cluster: int
    selectivity: float
    layer: str


def read_fvecs(path: str, max_vectors: int | None = None) -> np.ndarray:
    """Read fvecs into a float32 numpy array with shape [n, dim]."""
    file_size = os.path.getsize(path)
    if file_size < 4:
        raise ValueError(f"fvecs file too small: {path}")

    with open(path, "rb") as f:
        dim = struct.unpack("i", f.read(4))[0]
    if dim <= 0:
        raise ValueError(f"invalid dimension in fvecs: {dim}")

    rec_bytes = 4 + 4 * dim
    if file_size % rec_bytes != 0:
        raise ValueError(f"broken fvecs layout: {path}")

    n = file_size // rec_bytes
    raw = np.memmap(path, dtype=np.int32, mode="r")
    raw = raw.reshape(n, dim + 1)
    if not np.all(raw[: min(1024, n), 0] == dim):
        raise ValueError("inconsistent fvecs dimension prefix")

    vecs = raw[:, 1:].view(np.float32)
    if max_vectors is not None:
        vecs = vecs[:max_vectors]
    return np.asarray(vecs, dtype=np.float32)


def write_fvecs(path: str, vectors: np.ndarray) -> None:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError("vectors must be 2D")
    dim = vectors.shape[1]

    with open(path, "wb") as f:
        for row in vectors:
            f.write(struct.pack("i", dim))
            f.write(row.tobytes())


def fit_kmeans(vectors: np.ndarray, n_clusters: int, seed: int, batch_size: int, max_iter: int) -> Tuple[np.ndarray, np.ndarray]:
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=batch_size,
        max_iter=max_iter,
        n_init="auto",
        reassignment_ratio=0.01,
        verbose=0,
    )
    labels = km.fit_predict(vectors)
    centers = km.cluster_centers_.astype(np.float32)
    return labels.astype(np.int32), centers


def build_members(labels: np.ndarray, n_clusters: int) -> Tuple[List[np.ndarray], np.ndarray]:
    members: List[np.ndarray] = []
    counts = np.zeros(n_clusters, dtype=np.int64)
    for cid in range(n_clusters):
        idx = np.flatnonzero(labels == cid)
        members.append(idx)
        counts[cid] = idx.size
    if np.any(counts == 0):
        empty = np.flatnonzero(counts == 0)
        raise ValueError(f"empty clusters detected: {empty.tolist()}")
    return members, counts


def center_rankings(centers: np.ndarray) -> np.ndarray:
    # Pairwise squared L2 between centers; argsort per source cluster.
    diff = centers[:, None, :] - centers[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    return np.argsort(d2, axis=1)


def choose_target_cluster(src_cluster: int, ranking: np.ndarray, mode: str, rng: np.random.Generator) -> int:
    row = ranking[src_cluster]
    non_self = row[row != src_cluster]
    if non_self.size == 0:
        return int(src_cluster)

    if mode == "pos":
        return int(src_cluster)
    if mode == "random":
        return int(rng.integers(0, ranking.shape[0]))
    if mode == "neg":
        return int(non_self[-1])
    if mode == "mid":
        lo = non_self.size // 3
        hi = (non_self.size * 2) // 3
        if hi <= lo:
            return int(non_self[non_self.size // 2])
        return int(rng.choice(non_self[lo:hi]))
    raise ValueError(f"unknown mode: {mode}")


def sample_query_sources(members: List[np.ndarray], query_count: int, rng: np.random.Generator) -> np.ndarray:
    n_clusters = len(members)
    # Uniform over clusters to avoid severe skew in query distribution.
    source_clusters = rng.integers(0, n_clusters, size=query_count, endpoint=False)
    src_indices = np.empty(query_count, dtype=np.int64)
    for i, c in enumerate(source_clusters):
        candidates = members[int(c)]
        src_indices[i] = candidates[rng.integers(0, candidates.size)]
    return src_indices


def write_object_meta_csv(path: Path, tags: np.ndarray, numeric_values: np.ndarray) -> None:
    n = tags.shape[0]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "tags", "numeric_value"])
        for i in range(n):
            tag_str = "|".join(str(int(t)) for t in tags[i])
            w.writerow([i, tag_str, f"{float(numeric_values[i]):.6f}"])


def write_query_predicates_csv(path: Path, rows: List[QueryRow]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "topk", "must_tags", "must_not_tags", "num_low", "num_high"])
        for r in rows:
            w.writerow([r.qid, r.topk, str(r.must_tag), "", "", ""])


def write_predicate_records(path: Path, records: List[Tuple[int, int, str, str, str, str]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "topk", "must_tags", "must_not_tags", "num_low", "num_high"])
        for rec in records:
            w.writerow(list(rec))


def write_selectivity_report(path: Path, dataset: str, rows: List[QueryRow]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "qid",
            "dataset",
            "query_type",
            "layer",
            "source_cluster",
            "target_cluster",
            "must_tag",
            "selectivity",
        ])
        for r in rows:
            w.writerow([
                r.qid,
                dataset,
                r.query_type,
                r.layer,
                r.source_cluster,
                r.target_cluster,
                r.must_tag,
                f"{r.selectivity:.8f}",
            ])


def generate_negative_dataset(
    dataset_name: str,
    out_dir: Path,
    vectors: np.ndarray,
    n_clusters: int,
    query_count: int,
    topk: int,
    seed: int,
    batch_size: int,
    max_iter: int,
    correlation_mode: str = "neg",
) -> None:
    rng = np.random.default_rng(seed)
    n = vectors.shape[0]

    if correlation_mode == "random":
        # For correlation-free datasets, tags are independent from vector geometry.
        labels = rng.integers(0, n_clusters, size=n, endpoint=False, dtype=np.int32)
        counts = np.bincount(labels, minlength=n_clusters).astype(np.int64)
        src_idx = rng.integers(0, n, size=query_count, endpoint=False, dtype=np.int64)
        query_vectors = vectors[src_idx]
        ranking = None
    else:
        labels, centers = fit_kmeans(vectors, n_clusters, seed, batch_size, max_iter)
        members, counts = build_members(labels, n_clusters)
        ranking = center_rankings(centers)
        src_idx = sample_query_sources(members, query_count, rng)
        query_vectors = vectors[src_idx]

    rows: List[QueryRow] = []
    for qid, base_idx in enumerate(src_idx):
        src_cluster = int(labels[base_idx])
        if correlation_mode == "random":
            tgt_cluster = int(rng.integers(0, n_clusters, endpoint=False))
        else:
            tgt_cluster = choose_target_cluster(src_cluster, ranking, correlation_mode, rng)
        sel = float(counts[tgt_cluster] / n)
        rows.append(
            QueryRow(
                qid=qid,
                topk=topk,
                must_tag=tgt_cluster,
                query_type=correlation_mode,
                source_cluster=src_cluster,
                target_cluster=tgt_cluster,
                selectivity=sel,
                layer=f"k{n_clusters}",
            )
        )

    numeric_values = rng.random(vectors.shape[0], dtype=np.float32)
    tags = labels.reshape(-1, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_object_meta_csv(out_dir / "object_meta.csv", tags, numeric_values)
    write_fvecs(str(out_dir / "query.fvecs"), query_vectors)
    write_query_predicates_csv(out_dir / "query_predicates.csv", rows)
    write_selectivity_report(out_dir / "selectivity_report.csv", dataset_name, rows)


def generate_mixed_selectivity_dataset(
    out_dir: Path,
    vectors: np.ndarray,
    query_count: int,
    topk: int,
    seed: int,
    batch_size: int,
    max_iter: int,
    correlation_mode: str = "neg",
) -> None:
    rng = np.random.default_rng(seed)
    layers = [100, 30, 10]
    offsets = {100: 0, 30: 100, 10: 130}

    labels_map: Dict[int, np.ndarray] = {}
    members_map: Dict[int, List[np.ndarray]] = {}
    counts_map: Dict[int, np.ndarray] = {}
    ranking_map: Dict[int, np.ndarray] = {}

    for k in layers:
        labels, centers = fit_kmeans(vectors, k, seed + k, batch_size, max_iter)
        members, counts = build_members(labels, k)
        labels_map[k] = labels
        members_map[k] = members
        counts_map[k] = counts
        ranking_map[k] = center_rankings(centers)

    n = vectors.shape[0]
    object_tags = np.column_stack([
        labels_map[100] + offsets[100],
        labels_map[30] + offsets[30],
        labels_map[10] + offsets[10],
    ]).astype(np.int32)
    numeric_values = rng.random(n, dtype=np.float32)

    q1 = query_count // 3
    q2 = query_count // 3
    q3 = query_count - q1 - q2
    plan = [(100, q1), (30, q2), (10, q3)]

    rows: List[QueryRow] = []
    query_vectors_list: List[np.ndarray] = []
    qid = 0
    for layer_k, qn in plan:
        src_idx = sample_query_sources(members_map[layer_k], qn, rng)
        query_vectors_list.append(vectors[src_idx])
        labels = labels_map[layer_k]
        ranking = ranking_map[layer_k]
        counts = counts_map[layer_k]
        for i in range(qn):
            sidx = int(src_idx[i])
            src_cluster = int(labels[sidx])
            tgt_cluster = choose_target_cluster(src_cluster, ranking, correlation_mode, rng)
            must_tag = int(tgt_cluster + offsets[layer_k])
            sel = float(counts[tgt_cluster] / n)
            rows.append(
                QueryRow(
                    qid=qid,
                    topk=topk,
                    must_tag=must_tag,
                    query_type=correlation_mode,
                    source_cluster=src_cluster,
                    target_cluster=tgt_cluster,
                    selectivity=sel,
                    layer=f"k{layer_k}",
                )
            )
            qid += 1

    query_vectors = np.vstack(query_vectors_list).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_object_meta_csv(out_dir / "object_meta.csv", object_tags, numeric_values)
    write_fvecs(str(out_dir / "query.fvecs"), query_vectors)
    write_query_predicates_csv(out_dir / "query_predicates.csv", rows)
    write_selectivity_report(out_dir / "selectivity_report.csv", "mixed_sel", rows)


def generate_neg_core_dataset(
    out_dir: Path,
    vectors: np.ndarray,
    query_count: int,
    topk: int,
    seed: int,
    batch_size: int,
    max_iter: int,
    n_clusters: int = 50,
    neg_ratio: float = 0.70,
    pos_ratio: float | None = None,
    mid_ratio: float | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    labels, centers = fit_kmeans(vectors, n_clusters, seed, batch_size, max_iter)
    members, counts = build_members(labels, n_clusters)
    ranking = center_rankings(centers)
    src_idx = sample_query_sources(members, query_count, rng)
    query_vectors = vectors[src_idx]

    n_neg = int(query_count * neg_ratio)
    if pos_ratio is not None and mid_ratio is not None:
        n_pos = int(query_count * pos_ratio)
        n_mid = int(query_count * mid_ratio)
        total = n_neg + n_pos + n_mid
        if total < query_count:
            n_mid += query_count - total
        elif total > query_count:
            n_mid = max(0, n_mid - (total - query_count))
    else:
        rem = query_count - n_neg
        n_pos = rem // 2
        n_mid = rem - n_pos
    q_types = np.array(["neg"] * n_neg + ["pos"] * n_pos + ["mid"] * n_mid, dtype=object)
    rng.shuffle(q_types)

    n = vectors.shape[0]
    rows: List[QueryRow] = []
    for qid, base_idx in enumerate(src_idx):
        mode = str(q_types[qid])
        src_cluster = int(labels[base_idx])
        tgt_cluster = choose_target_cluster(src_cluster, ranking, mode, rng)
        sel = float(counts[tgt_cluster] / n)
        rows.append(
            QueryRow(
                qid=qid,
                topk=topk,
                must_tag=tgt_cluster,
                query_type=mode,
                source_cluster=src_cluster,
                target_cluster=tgt_cluster,
                selectivity=sel,
                layer=f"k{n_clusters}",
            )
        )

    numeric_values = rng.random(vectors.shape[0], dtype=np.float32)
    tags = labels.reshape(-1, 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_object_meta_csv(out_dir / "object_meta.csv", tags, numeric_values)
    write_fvecs(str(out_dir / "query.fvecs"), query_vectors)
    write_query_predicates_csv(out_dir / "query_predicates.csv", rows)
    write_selectivity_report(out_dir / "selectivity_report.csv", "neg_core", rows)


def print_brief_report(dataset_dir: Path) -> None:
    report_path = dataset_dir / "selectivity_report.csv"
    vals: List[float] = []
    with report_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vals.append(float(row["selectivity"]))
    if not vals:
        print(f"[{dataset_dir.name}] no selectivity stats")
        return
    arr = np.array(vals, dtype=np.float64)
    print(
        f"[{dataset_dir.name}] queries={arr.size}, "
        f"sel_min={arr.min():.4f}, sel_p50={np.percentile(arr, 50):.4f}, "
        f"sel_p90={np.percentile(arr, 90):.4f}, sel_max={arr.max():.4f}"
    )


def cmd_all(args: argparse.Namespace) -> None:
    vectors = read_fvecs(args.base_fvecs, args.max_base_vectors)
    out_root = Path(args.out_dir)

    generate_negative_dataset(
        dataset_name="low_sel",
        out_dir=out_root / "low_sel",
        vectors=vectors,
        n_clusters=100,
        query_count=args.query_count,
        topk=args.topk,
        seed=args.seed + 89,
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        correlation_mode="random",
    )
    print_brief_report(out_root / "low_sel")

    generate_negative_dataset(
        dataset_name="med_sel",
        out_dir=out_root / "med_sel",
        vectors=vectors,
        n_clusters=20,
        query_count=args.query_count,
        topk=args.topk,
        seed=args.seed + 30,
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        correlation_mode="random",
    )
    print_brief_report(out_root / "med_sel")

    generate_negative_dataset(
        dataset_name="high_sel",
        out_dir=out_root / "high_sel",
        vectors=vectors,
        n_clusters=10,
        query_count=args.query_count,
        topk=args.topk,
        seed=args.seed + 10,
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        correlation_mode="random",
    )
    print_brief_report(out_root / "high_sel")

    generate_mixed_selectivity_dataset(
        out_dir=out_root / "mixed_sel",
        vectors=vectors,
        query_count=args.query_count,
        topk=args.topk,
        seed=args.seed + 1000,
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        correlation_mode="random",
    )
    print_brief_report(out_root / "mixed_sel")

    generate_neg_core_dataset(
        out_dir=out_root / "neg_core",
        vectors=vectors,
        query_count=args.query_count,
        topk=args.topk,
        seed=args.seed + 50,
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        n_clusters=50,
        neg_ratio=args.neg_ratio,
    )
    print_brief_report(out_root / "neg_core")


def cmd_prepare(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    base = read_fvecs(args.base_fvecs, args.max_base_vectors)
    queries = read_fvecs(args.query_fvecs)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = base.shape[0]
    tag_vocab = args.tag_vocab
    tags_per_object = args.tags_per_object
    if tags_per_object > tag_vocab:
        raise ValueError("tags_per_object cannot exceed tag_vocab")

    tags = np.empty((n, tags_per_object), dtype=np.int32)
    for i in range(n):
        tags[i] = rng.choice(tag_vocab, size=tags_per_object, replace=False)
    numeric_values = rng.random(n, dtype=np.float32)
    write_object_meta_csv(out_dir / "object_meta.csv", tags, numeric_values)

    half = args.range_width / 2.0
    records: List[Tuple[int, int, str, str, str, str]] = []
    for qid in range(queries.shape[0]):
        must_tags = [str(int(rng.integers(0, tag_vocab)))]
        if qid % 3 == 0:
            must_tags.append(str(int(rng.integers(0, tag_vocab))))

        must_not_tags: List[str] = []
        if qid % 5 == 0:
            must_not_tags.append(str(int(rng.integers(0, tag_vocab))))

        center = float(rng.random())
        low = max(0.0, center - half)
        high = min(1.0, center + half)
        records.append(
            (
                qid,
                args.topk,
                "|".join(must_tags),
                "|".join(must_not_tags),
                f"{low:.6f}",
                f"{high:.6f}",
            )
        )

    write_predicate_records(out_dir / "query_predicates.csv", records)
    print(f"[prepare] wrote object_meta.csv and query_predicates.csv to {out_dir}")


def cmd_negcorr(args: argparse.Namespace) -> None:
    vectors = read_fvecs(args.base_fvecs, args.max_base_vectors)
    out_dir = Path(args.out_dir)
    generate_neg_core_dataset(
        out_dir=out_dir,
        vectors=vectors,
        query_count=args.query_count,
        topk=args.topk,
        seed=args.seed,
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        n_clusters=args.n_clusters,
        neg_ratio=1.0,
    )
    print_brief_report(out_dir)


def cmd_corrgrades(args: argparse.Namespace) -> None:
    vectors = read_fvecs(args.base_fvecs, args.max_base_vectors)
    out_dir = Path(args.out_dir)
    generate_neg_core_dataset(
        out_dir=out_dir,
        vectors=vectors,
        query_count=args.query_count,
        topk=args.topk,
        seed=args.seed,
        batch_size=args.batch_size,
        max_iter=args.max_iter,
        n_clusters=args.n_clusters,
        neg_ratio=0.30,
        pos_ratio=0.30,
        mid_ratio=0.40,
    )
    print_brief_report(out_dir)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate selectivity/correlation datasets for ppt-hnsw")
    sub = p.add_subparsers(dest="cmd", required=True)

    all_cmd = sub.add_parser("all", help="Generate low_sel/med_sel/high_sel/mixed_sel/neg_core")
    all_cmd.add_argument("--base_fvecs", required=True, help="Path to sift_base.fvecs")
    all_cmd.add_argument("--out_dir", required=True, help="Output root, e.g. ./outputs")
    all_cmd.add_argument("--query_count", type=int, default=10000, help="Queries per dataset")
    all_cmd.add_argument("--topk", type=int, default=10, help="Top-k written to query predicates")
    all_cmd.add_argument("--seed", type=int, default=42, help="Random seed")
    all_cmd.add_argument("--batch_size", type=int, default=4096, help="MiniBatchKMeans batch size")
    all_cmd.add_argument("--max_iter", type=int, default=120, help="MiniBatchKMeans max iterations")
    all_cmd.add_argument("--neg_ratio", type=float, default=0.70, help="Negative ratio for neg_core")
    all_cmd.add_argument(
        "--max_base_vectors",
        type=int,
        default=None,
        help="Optional cap for quick local smoke tests",
    )

    prepare_cmd = sub.add_parser("prepare", help="Generate random metadata and predicates")
    prepare_cmd.add_argument("--base_fvecs", required=True)
    prepare_cmd.add_argument("--query_fvecs", required=True)
    prepare_cmd.add_argument("--out_dir", required=True)
    prepare_cmd.add_argument("--tag_vocab", type=int, default=256)
    prepare_cmd.add_argument("--tags_per_object", type=int, default=3)
    prepare_cmd.add_argument("--topk", type=int, default=10)
    prepare_cmd.add_argument("--seed", type=int, default=42)
    prepare_cmd.add_argument("--range_width", type=float, default=0.2)
    prepare_cmd.add_argument("--max_base_vectors", type=int, default=None)

    negcorr_cmd = sub.add_parser("negcorr", help="Generate single negative-correlation dataset")
    negcorr_cmd.add_argument("--base_fvecs", required=True)
    negcorr_cmd.add_argument("--out_dir", required=True)
    negcorr_cmd.add_argument("--query_count", type=int, default=10000)
    negcorr_cmd.add_argument("--topk", type=int, default=10)
    negcorr_cmd.add_argument("--seed", type=int, default=42)
    negcorr_cmd.add_argument("--n_clusters", type=int, default=50)
    negcorr_cmd.add_argument("--batch_size", type=int, default=4096)
    negcorr_cmd.add_argument("--max_iter", type=int, default=120)
    negcorr_cmd.add_argument("--max_base_vectors", type=int, default=None)

    corrgrades_cmd = sub.add_parser("corrgrades", help="Generate mixed pos/mid/neg correlation dataset")
    corrgrades_cmd.add_argument("--base_fvecs", required=True)
    corrgrades_cmd.add_argument("--out_dir", required=True)
    corrgrades_cmd.add_argument("--query_count", type=int, default=10000)
    corrgrades_cmd.add_argument("--topk", type=int, default=10)
    corrgrades_cmd.add_argument("--seed", type=int, default=42)
    corrgrades_cmd.add_argument("--n_clusters", type=int, default=50)
    corrgrades_cmd.add_argument("--batch_size", type=int, default=4096)
    corrgrades_cmd.add_argument("--max_iter", type=int, default=120)
    corrgrades_cmd.add_argument("--max_base_vectors", type=int, default=None)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "all":
        cmd_all(args)
    elif args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "negcorr":
        cmd_negcorr(args)
    elif args.cmd == "corrgrades":
        cmd_corrgrades(args)
    else:
        raise ValueError(f"unsupported command: {args.cmd}")


if __name__ == "__main__":
    main()

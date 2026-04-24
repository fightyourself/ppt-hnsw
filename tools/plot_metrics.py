#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt


def read_bucket_csv(path: Path):
    xs, recall, latency = [], [], []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bucket = int(row["selectivity_bucket"])
            qn = int(row["query_count"])
            if qn <= 0:
                continue
            xs.append((bucket + 0.5) / 10.0)
            recall.append(float(row["avg_recall"]))
            latency.append(float(row["avg_latency_ms"]))
    return xs, recall, latency


def read_per_query_csv(path: Path):
    selectivity, latency, recall = [], [], []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            selectivity.append(float(row["selectivity"]))
            latency.append(float(row["latency_ms"]))
            recall.append(float(row["recall_at_k"]))
    return selectivity, latency, recall


def build_curve(xs, ys, bins):
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if not pairs:
        return [], []
    pairs.sort(key=lambda t: t[0])

    step = max(1, math.ceil(len(pairs) / max(1, bins)))
    out_x, out_y = [], []
    for i in range(0, len(pairs), step):
        chunk = pairs[i : i + step]
        if not chunk:
            continue
        sx = sum(x for x, _ in chunk)
        sy = sum(y for _, y in chunk)
        out_x.append(sx / len(chunk))
        out_y.append(sy / len(chunk))
    return out_x, out_y


def parse_named_path(item: str):
    if "=" not in item:
        raise ValueError(f"invalid named path '{item}', expected name=path")
    name, path = item.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise ValueError(f"invalid named path '{item}', expected name=path")
    return name, Path(path)


def collect_methods(args):
    methods = {}

    for item in args.method_eval:
        name, eval_dir = parse_named_path(item)
        methods.setdefault(name, {})["bucket_csv"] = eval_dir / "selectivity_recall_latency.csv"
        methods.setdefault(name, {})["per_query_csv"] = eval_dir / "per_query_eval.csv"

    for item in args.method_bucket:
        name, path = parse_named_path(item)
        methods.setdefault(name, {})["bucket_csv"] = path

    for item in args.method_per_query:
        name, path = parse_named_path(item)
        methods.setdefault(name, {})["per_query_csv"] = path

    if args.bucket_csv and args.per_query_csv:
        methods.setdefault(args.title_prefix, {})["bucket_csv"] = Path(args.bucket_csv)
        methods.setdefault(args.title_prefix, {})["per_query_csv"] = Path(args.per_query_csv)

    if not methods:
        raise ValueError("no method input provided")

    for name, entry in methods.items():
        if "bucket_csv" not in entry or "per_query_csv" not in entry:
            raise ValueError(f"method '{name}' missing bucket or per_query csv")

    return methods


def main():
    p = argparse.ArgumentParser(description="Plot selectivity-recall and latency-recall curves for one or many methods")
    p.add_argument("--bucket_csv", default="", help="single-method: selectivity_recall_latency.csv")
    p.add_argument("--per_query_csv", default="", help="single-method: per_query_eval.csv")
    p.add_argument("--method_eval", action="append", default=[], help="multi-method input as name=eval_dir")
    p.add_argument("--method_bucket", action="append", default=[], help="multi-method input as name=selectivity_recall_latency.csv")
    p.add_argument("--method_per_query", action="append", default=[], help="multi-method input as name=per_query_eval.csv")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--title_prefix", default="method")
    p.add_argument("--curve_bins", type=int, default=30, help="number of averaged points per curve")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = collect_methods(args)

    method_stats = {}
    for name, files in methods.items():
        bx, br, bl = read_bucket_csv(files["bucket_csv"])
        sx, lx, lr = read_per_query_csv(files["per_query_csv"])
        s_curve_x, s_curve_y = build_curve(sx, lr, args.curve_bins)
        l_curve_x, l_curve_y = build_curve(lx, lr, args.curve_bins)
        method_stats[name] = {
            "bx": bx,
            "br": br,
            "bl": bl,
            "sx": sx,
            "s_curve_x": s_curve_x,
            "s_curve_y": s_curve_y,
            "lx": lx,
            "lr": lr,
            "l_curve_x": l_curve_x,
            "l_curve_y": l_curve_y,
        }

    plt.figure(figsize=(7, 4.5))
    for name, s in method_stats.items():
        plt.plot(s["s_curve_x"], s["s_curve_y"], marker="o", linewidth=1.6, label=name)
    plt.xlabel("Selectivity")
    plt.ylabel("Recall@k")
    plt.title(f"{args.title_prefix}: Selectivity-Recall Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "selectivity_recall_compare.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    for name, s in method_stats.items():
        plt.plot(s["l_curve_x"], s["l_curve_y"], marker="o", linewidth=1.6, label=name)
    plt.xlabel("Latency (ms)")
    plt.ylabel("Recall@k")
    plt.title(f"{args.title_prefix}: Latency-Recall Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "latency_recall_compare.png", dpi=180)
    plt.close()

    if len(method_stats) == 1:
        only = next(iter(method_stats.values()))
        plt.figure(figsize=(6, 4))
        plt.plot(only["s_curve_x"], only["s_curve_y"], marker="o")
        plt.xlabel("Selectivity")
        plt.ylabel("Recall@k")
        plt.title(f"{args.title_prefix}: Selectivity-Recall")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "selectivity_recall.png", dpi=160)
        plt.close()

        plt.figure(figsize=(6, 4))
        plt.plot(only["l_curve_x"], only["l_curve_y"], marker="o")
        plt.xlabel("Latency (ms)")
        plt.ylabel("Recall@k")
        plt.title(f"{args.title_prefix}: Latency-Recall")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "latency_recall.png", dpi=160)
        plt.close()


if __name__ == "__main__":
    main()

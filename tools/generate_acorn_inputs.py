#!/usr/bin/env python3
"""Generate ACORN input JSON files from ppt-hnsw CSV datasets.

For each dataset directory, writes:
  - acorn_inputs/base_attrs.json
  - acorn_inputs/query_filters.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List


def parse_single_tag(tag_field: str, context: str) -> int:
    tag_field = tag_field.strip()
    if not tag_field:
        raise ValueError(f"empty tag field in {context}")
    first = tag_field.split("|")[0].strip()
    if not first:
        raise ValueError(f"invalid tag field in {context}: {tag_field!r}")
    return int(first)


def load_base_attrs(meta_csv: Path) -> List[int]:
    attrs: List[int] = []
    with meta_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            attrs.append(parse_single_tag(row["tags"], f"{meta_csv}:{i + 2}"))
    return attrs


def load_query_filters(pred_csv: Path) -> List[int]:
    filters: List[int] = []
    with pred_csv.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            filters.append(parse_single_tag(row["must_tags"], f"{pred_csv}:{i + 2}"))
    return filters


def write_json(path: Path, values: List[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(values, f)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate ACORN input json files for selected datasets")
    p.add_argument("--outputs_dir", required=True, help="Root outputs dir, e.g. ./outputs")
    p.add_argument("--datasets", required=True, help="Comma-separated dataset names")
    args = p.parse_args()

    outputs_dir = Path(args.outputs_dir)
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    if not datasets:
        raise ValueError("no datasets provided")

    for ds in datasets:
        ds_dir = outputs_dir / ds
        meta_csv = ds_dir / "object_meta.csv"
        pred_csv = ds_dir / "query_predicates.csv"
        if not meta_csv.exists() or not pred_csv.exists():
            raise FileNotFoundError(f"missing required files in {ds_dir}")

        base_attrs = load_base_attrs(meta_csv)
        query_filters = load_query_filters(pred_csv)

        acorn_dir = ds_dir / "acorn_inputs"
        write_json(acorn_dir / "base_attrs.json", base_attrs)
        write_json(acorn_dir / "query_filters.json", query_filters)
        print(f"[{ds}] base_attrs={len(base_attrs)} query_filters={len(query_filters)}")


if __name__ == "__main__":
    main()

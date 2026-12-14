#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Merge data-parallel checkpoint-comparison shards into exact aggregate metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable


WEIGHTED_ARTIFACT_KEYS = {
    "aggregate_metrics.csv": ("model", "dataset", "action_key"),
    "dimension_metrics.csv": (
        "model",
        "dataset",
        "action_key",
        "dimension",
        "dimension_name",
    ),
    "horizon_metrics.csv": (
        "model",
        "dataset",
        "action_key",
        "horizon_step",
        "time_offset_seconds",
    ),
}
ROW_ARTIFACTS = ("episode_metrics.csv", "episode_field_metrics.csv")
NON_IDENTITY_FIELDS = {
    "frames",
    "dimensions",
    "action_dimensions",
    "count",
    "mse",
    "rmse",
    "mae",
    "mean_inference_seconds",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--expected-shards-per-checkpoint", type=int, required=True)
    return parser.parse_args()


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def write_csv_rows(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def merge_weighted_metrics(
    sources: list[Path], destination: Path, group_keys: tuple[str, ...]
) -> list[dict]:
    fieldnames = None
    totals = {}
    for source in sources:
        candidate_fieldnames, rows = read_csv_rows(source)
        if fieldnames is None:
            fieldnames = candidate_fieldnames
        elif candidate_fieldnames != fieldnames:
            raise ValueError(f"CSV fields differ in {source}")
        for row in rows:
            key = tuple(row[field] for field in group_keys)
            count = int(row["count"])
            accumulator = totals.setdefault(
                key, {"count": 0, "squared_error": 0.0, "absolute_error": 0.0}
            )
            accumulator["count"] += count
            accumulator["squared_error"] += float(row["mse"]) * count
            accumulator["absolute_error"] += float(row["mae"]) * count

    if fieldnames is None:
        raise ValueError(f"No sources provided for {destination.name}")
    merged_rows = []
    for key in sorted(totals):
        accumulator = totals[key]
        count = accumulator["count"]
        if count <= 0:
            raise ValueError(f"Metric group {key} has no samples")
        mse = accumulator["squared_error"] / count
        row = dict(zip(group_keys, key, strict=True))
        row.update(
            {
                "count": count,
                "mse": mse,
                "rmse": math.sqrt(mse),
                "mae": accumulator["absolute_error"] / count,
            }
        )
        merged_rows.append(row)
    write_csv_rows(destination, fieldnames, merged_rows)
    return merged_rows


def concatenate_rows(sources: list[Path], destination: Path) -> list[dict[str, str]]:
    fieldnames = None
    merged_rows = []
    for source in sources:
        candidate_fieldnames, rows = read_csv_rows(source)
        if fieldnames is None:
            fieldnames = candidate_fieldnames
        elif candidate_fieldnames != fieldnames:
            raise ValueError(f"CSV fields differ in {source}")
        merged_rows.extend(rows)
    if fieldnames is None:
        raise ValueError(f"No sources provided for {destination.name}")

    identity_fields = [field for field in fieldnames if field not in NON_IDENTITY_FIELDS]
    identities = [tuple(row[field] for field in identity_fields) for row in merged_rows]
    if len(identities) != len(set(identities)):
        raise ValueError(f"Duplicate rows while merging {destination.name}")
    merged_rows.sort(key=lambda row: tuple(row[field] for field in identity_fields))
    write_csv_rows(destination, fieldnames, merged_rows)
    return merged_rows


def merge_trajectory_selections(shard_dirs: list[Path], destination: Path) -> dict:
    selections = [
        json.loads((shard / "trajectory_selection.json").read_text()) for shard in shard_dirs
    ]
    dataset_labels = set(selections[0])
    if any(set(selection) != dataset_labels for selection in selections[1:]):
        raise ValueError("Trajectory-selection datasets differ between shards")

    merged = {}
    for dataset_label in sorted(dataset_labels):
        records = [selection[dataset_label] for selection in selections]
        shard_count = int(records[0]["shard_count"])
        shard_indices = sorted(int(record["shard_index"]) for record in records)
        if shard_count != len(records) or shard_indices != list(range(shard_count)):
            raise ValueError(
                f"Incomplete trajectory shards for {dataset_label}: {shard_indices}/{shard_count}"
            )
        stable_fields = ("mode", "selected_count", "seed", "shard_count")
        if any(
            any(record[field] != records[0][field] for field in stable_fields)
            for record in records[1:]
        ):
            raise ValueError(f"Trajectory-selection protocol differs for {dataset_label}")
        ids = [int(value) for record in records for value in record["ids"]]
        if len(ids) != len(set(ids)) or len(ids) != int(records[0]["selected_count"]):
            raise ValueError(f"Trajectory shards overlap or do not cover {dataset_label}")
        merged[dataset_label] = {
            "mode": records[0]["mode"],
            "count": len(ids),
            "selected_count": len(ids),
            "seed": records[0]["seed"],
            "shard_count": shard_count,
            "shard_index": "ALL",
            "ids": sorted(ids),
        }
    destination.write_text(json.dumps(merged, indent=2))
    return merged


def merge_checkpoint(checkpoint_dir: Path, expected_shards: int) -> dict:
    shard_dirs = sorted(path for path in checkpoint_dir.glob("shard-*") if path.is_dir())
    if len(shard_dirs) != expected_shards:
        raise ValueError(
            f"Expected {expected_shards} shards under {checkpoint_dir}, got {len(shard_dirs)}"
        )
    expected_names = [f"shard-{index}" for index in range(expected_shards)]
    if [path.name for path in shard_dirs] != expected_names:
        raise ValueError(f"Unexpected shard directories under {checkpoint_dir}: {shard_dirs}")

    merged_artifacts = {}
    weighted_rows = {}
    for artifact_name, group_keys in WEIGHTED_ARTIFACT_KEYS.items():
        destination = checkpoint_dir / artifact_name
        weighted_rows[artifact_name] = merge_weighted_metrics(
            [shard / artifact_name for shard in shard_dirs], destination, group_keys
        )
        merged_artifacts[artifact_name] = str(destination)
    for artifact_name in ROW_ARTIFACTS:
        destination = checkpoint_dir / artifact_name
        concatenate_rows([shard / artifact_name for shard in shard_dirs], destination)
        merged_artifacts[artifact_name] = str(destination)

    selection_path = checkpoint_dir / "trajectory_selection.json"
    merge_trajectory_selections(shard_dirs, selection_path)
    merged_artifacts["trajectory_selection.json"] = str(selection_path)

    shard_summaries = [json.loads((shard / "summary.json").read_text()) for shard in shard_dirs]
    protocol = dict(shard_summaries[0]["protocol"])
    protocol["trajectory_shard_index"] = "ALL"
    for summary in shard_summaries[1:]:
        candidate = dict(summary["protocol"])
        candidate["trajectory_shard_index"] = "ALL"
        if candidate != protocol:
            raise ValueError(f"Shard protocols differ under {checkpoint_dir}")
        if summary["models"] != shard_summaries[0]["models"]:
            raise ValueError(f"Shard models differ under {checkpoint_dir}")
        if summary["datasets"] != shard_summaries[0]["datasets"]:
            raise ValueError(f"Shard datasets differ under {checkpoint_dir}")

    overall_metrics = {}
    for row in weighted_rows["aggregate_metrics.csv"]:
        if row["dataset"] == "ALL" and row["action_key"] == "ALL":
            overall_metrics[row["model"]] = {
                field: row[field] for field in ("count", "mse", "rmse", "mae")
            }
    summary = {
        "protocol": protocol,
        "models": shard_summaries[0]["models"],
        "datasets": shard_summaries[0]["datasets"],
        "overall_metrics": overall_metrics,
        "runtime_shards": [summary["runtime"] for summary in shard_summaries],
        "shard_summaries": [str(shard / "summary.json") for shard in shard_dirs],
        "artifacts": merged_artifacts,
    }
    summary_path = checkpoint_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def merge_all(input_root: Path, expected_shards: int) -> dict:
    if expected_shards <= 0:
        raise ValueError("--expected-shards-per-checkpoint must be positive")
    input_root = input_root.expanduser().resolve()
    checkpoint_dirs = sorted(path for path in input_root.glob("checkpoint-*") if path.is_dir())
    if not checkpoint_dirs:
        raise FileNotFoundError(f"No checkpoint directories found under {input_root}")

    summaries = {
        checkpoint_dir.name: merge_checkpoint(checkpoint_dir, expected_shards)
        for checkpoint_dir in checkpoint_dirs
    }
    combined_artifacts = {}
    for artifact_name in (*WEIGHTED_ARTIFACT_KEYS, *ROW_ARTIFACTS):
        destination = input_root / f"combined_{artifact_name}"
        concatenate_rows(
            [checkpoint_dir / artifact_name for checkpoint_dir in checkpoint_dirs], destination
        )
        combined_artifacts[artifact_name] = str(destination)

    combined_summary = {
        "checkpoints": summaries,
        "combined_artifacts": combined_artifacts,
    }
    (input_root / "combined_summary.json").write_text(json.dumps(combined_summary, indent=2))
    return combined_summary


def main() -> None:
    args = parse_args()
    merge_all(args.input_root, args.expected_shards_per_checkpoint)
    print(f"combined results: {args.input_root.expanduser().resolve()}")


if __name__ == "__main__":
    main()

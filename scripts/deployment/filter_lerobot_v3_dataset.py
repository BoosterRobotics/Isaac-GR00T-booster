#!/usr/bin/env python3
"""Copy finalized onboard v3 episodes into a filtered, indexed LeRobot v2.1 dataset."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
from typing import Any

from lerobot.datasets.compute_stats import aggregate_stats
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _episode_stats(record: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    result: dict[str, dict[str, np.ndarray]] = {}
    for key, value in record.items():
        if key.startswith("stats/"):
            _, feature, statistic = key.split("/", 2)
            result.setdefault(feature, {})[statistic] = np.asarray(value)
    return result


def _serializable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _serializable(item) for key, item in value.items()}
    return value


def build_subset(source: Path, output: Path) -> dict[str, Any]:
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents:
        raise ValueError("Output must be separate from the source")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    info = json.loads((source / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError("Expected onboard LeRobot v3.0 source")
    records = []
    for path in sorted((source / "meta/episodes").glob("chunk-*/file-*.parquet")):
        records.extend(pq.read_table(path).to_pylist())
    records.sort(key=lambda row: int(row["episode_index"]))
    indices = {int(row["episode_index"]) for row in records}
    if not records or len(indices) != len(records):
        raise ValueError("Episode metadata is empty or has duplicate indices")
    outcomes = {
        int(row["episode_index"]): row
        for row in _read_jsonl(source / "meta/episode_outcomes.jsonl")
    }
    discarded = {int(index) for index in info.get("discarded_episode_indices", [])}
    discarded.update(
        index for index, row in outcomes.items() if row.get("outcome") in {"discard", "discarded"}
    )
    if discarded - indices:
        raise ValueError(f"Discard metadata refers to unknown episodes: {discarded - indices}")
    kept = [row for row in records if int(row["episode_index"]) not in discarded]
    if not kept:
        raise ValueError("All episodes were discarded")
    video_keys = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    chunks_size = int(info.get("chunks_size", 1000))
    output.mkdir(parents=True)
    meta = output / "meta"
    meta.mkdir()
    shutil.copy2(source / "meta/modality.json", meta / "modality.json")
    tasks = pq.read_table(source / "meta/tasks.parquet").to_pylist()
    _write_jsonl(meta / "tasks.jsonl", tasks)
    episodes, episode_stats, output_outcomes, mapping = [], [], [], []
    total_frames = 0
    validity_counts: Counter[str] = Counter()
    for new_index, record in enumerate(kept):
        source_index, length = int(record["episode_index"]), int(record["length"])
        source_data = source / info["data_path"].format(
            chunk_index=record["data/chunk_index"], file_index=record["data/file_index"]
        )
        table = pq.read_table(source_data)
        if table.num_rows != length or set(table["episode_index"].to_pylist()) != {source_index}:
            raise ValueError(f"Episode {source_index}: expected one complete episode per data file")
        if table["frame_index"].to_pylist() != list(range(length)):
            raise ValueError(f"Episode {source_index}: frame indices are not continuous")
        sources = (
            dict(Counter(str(value) for value in table["telemetry.control_source"].to_pylist()))
            if "telemetry.control_source" in table.column_names
            else {}
        )
        control_source = record.get("control_source") or (
            "teleop"
            if set(sources) == {"1"}
            else "vla_intervention"
            if "0" in sources
            else "unknown"
        )
        invalid = {}
        for key in ("telemetry.state_valid", "telemetry.camera_valid", "telemetry.policy_valid"):
            if key in table.column_names:
                invalid[key] = length - sum(table[key].to_pylist())
                validity_counts[key] += invalid[key]
        for key, array in (
            ("episode_index", np.full(length, new_index)),
            ("index", np.arange(total_frames, total_frames + length)),
        ):
            field = table.schema.field(key)
            table = table.set_column(
                table.schema.get_field_index(key), field, pa.array(array, type=field.type)
            )
        dest_data = (
            output / f"data/chunk-{new_index // chunks_size:03d}/episode_{new_index:06d}.parquet"
        )
        dest_data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dest_data)
        for video_key in video_keys:
            prefix = f"videos/{video_key}"
            if abs(float(record[f"{prefix}/from_timestamp"])) > 1e-6:
                raise ValueError("Expected one video per episode beginning at zero")
            source_video = source / info["video_path"].format(
                video_key=video_key,
                chunk_index=record[f"{prefix}/chunk_index"],
                file_index=record[f"{prefix}/file_index"],
            )
            dest_video = (
                output
                / f"videos/chunk-{new_index // chunks_size:03d}/{video_key}/episode_{new_index:06d}.mp4"
            )
            dest_video.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_video, dest_video)
        outcome = outcomes.get(source_index, {}).get("outcome", "unreviewed")
        task_list = record.get("tasks", [])
        episodes.append(
            {
                "episode_index": new_index,
                "source_episode_index": source_index,
                "tasks": task_list,
                "length": length,
                "outcome": outcome,
                "control_source": control_source,
            }
        )
        output_outcomes.append(
            {
                "episode_index": new_index,
                "source_episode_index": source_index,
                "length": length,
                "outcome": outcome,
                "task": outcomes.get(source_index, {}).get(
                    "task", task_list[0] if task_list else ""
                ),
            }
        )
        episode_stats.append({"episode_index": new_index, "stats": _episode_stats(record)})
        mapping.append(
            {
                "source_episode_index": source_index,
                "output_episode_index": new_index,
                "length": length,
                "control_source": control_source,
                "recorded_control_sources": sources,
                "invalid_frames": invalid,
            }
        )
        total_frames += length
    _write_jsonl(meta / "episodes.jsonl", episodes)
    _write_jsonl(
        meta / "episodes_stats.jsonl",
        [
            {"episode_index": row["episode_index"], "stats": _serializable(row["stats"])}
            for row in episode_stats
        ],
    )
    _write_jsonl(meta / "episode_outcomes.jsonl", output_outcomes)
    _write_jsonl(meta / "source_episode_map.jsonl", mapping)
    stats = aggregate_stats([row["stats"] for row in episode_stats])
    (meta / "stats.json").write_text(json.dumps(_serializable(stats), indent=2) + "\n")
    manifest = {
        "source_dataset": str(source),
        "source_episode_count": len(records),
        "retained_episode_count": len(kept),
        "removed_source_episode_indices": sorted(discarded),
        "discard_selection": "source info.json and episode_outcomes.jsonl",
        "raw_source_preserved": True,
        "total_frames": total_frames,
        "invalid_frame_counts": dict(validity_counts),
        "frame_filter": "none; existing discard metadata only",
        "task_labels": "original labels retained until human review",
        "stats_aggregation": "LeRobot aggregate of retained episode statistics",
    }
    (meta / "discard_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    info.update(
        {
            "codebase_version": "v2.1",
            "total_episodes": len(kept),
            "total_frames": total_frames,
            "total_chunks": math.ceil(len(kept) / chunks_size),
            "total_videos": len(kept) * len(video_keys),
            "splits": {"train": f"0:{len(kept)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        }
    )
    for key in ("discarded_episode_indices", "data_files_size_in_mb", "video_files_size_in_mb"):
        info.pop(key, None)
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_subset(args.source, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()

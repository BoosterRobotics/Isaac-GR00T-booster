#!/usr/bin/env python3
"""Finalize a reviewed v2.1 episode dataset without changing its source."""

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


TASK_CLASSES = {
    "pick_up": "pick up the brown box",
    "put_down": "put down the brown box",
    "pick_up_then_put_down": "pick up the brown box and then put it down",
}
VIDEO_KEYS = (
    "observation.images.ego_view",
    "observation.images.wrist_left",
    "observation.images.wrist_right",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def serializable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    return value


def constant_stats(length: int, value: float) -> dict[str, list[float]]:
    return {name: [value] for name in ("min", "max", "mean", "q01", "q10", "q50", "q90", "q99")} | {
        "std": [0.0],
        "count": [length],
    }


def shift_stats(stats: dict[str, Any], shift: float) -> dict[str, Any]:
    shifted = {
        key: list(np.asarray(value, dtype=float) + shift)
        if key in {"min", "max", "mean", "q01", "q10", "q50", "q90", "q99"}
        else list(np.asarray(value, dtype=float))
        for key, value in stats.items()
    }
    return shifted


def finalize(source: Path, output: Path) -> dict[str, Any]:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    source_meta = source / "meta"
    episodes = read_jsonl(source_meta / "episodes.jsonl")
    reviews = {
        int(row["episode_index"]): row
        for row in read_jsonl(source_meta / "episode_task_reviews.jsonl")
    }
    if len(episodes) != len(reviews) or {int(row["episode_index"]) for row in episodes} != set(
        reviews
    ):
        raise ValueError("Episode metadata and review rows do not match")
    invalid = [
        index
        for index, review in reviews.items()
        if review.get("review_status") not in {"reviewed", "discarded"}
        or review.get("task_class") not in TASK_CLASSES
    ]
    if invalid:
        raise ValueError(f"Unfinalized or invalid reviews: {invalid}")
    discarded = {
        index for index, review in reviews.items() if review["review_status"] == "discarded"
    }
    kept = [row for row in episodes if int(row["episode_index"]) not in discarded]
    if not discarded or not kept:
        raise ValueError("Expected at least one discarded episode and one retained episode")

    info = json.loads((source_meta / "info.json").read_text())
    chunks_size = int(info["chunks_size"])
    output.mkdir(parents=True)
    (output / "data").mkdir()
    (output / "videos").mkdir()
    output_meta = output / "meta"
    output_meta.mkdir()

    for name in ("modality.json", "tasks.jsonl"):
        shutil.copy2(source_meta / name, output_meta / name)

    old_to_new: dict[int, int] = {}
    output_episodes: list[dict[str, Any]] = []
    output_outcomes: list[dict[str, Any]] = []
    output_map: list[dict[str, Any]] = []
    frame_starts: dict[int, int] = {}
    total_frames = 0
    video_count = 0
    for new_index, episode in enumerate(kept):
        old_index = int(episode["episode_index"])
        old_to_new[old_index] = new_index
        frame_starts[old_index] = total_frames
        length = int(episode["length"])
        old_path = (
            source
            / "data"
            / f"chunk-{old_index // chunks_size:03d}"
            / f"episode_{old_index:06d}.parquet"
        )
        table = pq.read_table(old_path)
        if table.num_rows != length or set(table["episode_index"].to_pylist()) != {old_index}:
            raise ValueError(f"Episode {old_index}: parquet metadata mismatch")
        if table["frame_index"].to_pylist() != list(range(length)):
            raise ValueError(f"Episode {old_index}: frame indices are not continuous")
        for name, values in (
            ("episode_index", np.full(length, new_index)),
            ("index", np.arange(total_frames, total_frames + length)),
        ):
            field = table.schema.field(name)
            column = pa.array(values, type=field.type)
            table = table.set_column(table.schema.get_field_index(name), field, column)
        new_path = (
            output
            / "data"
            / f"chunk-{new_index // chunks_size:03d}"
            / f"episode_{new_index:06d}.parquet"
        )
        new_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, new_path)

        review = reviews[old_index]
        task = TASK_CLASSES[review["task_class"]]
        output_episodes.append(
            {
                "episode_index": new_index,
                "source_episode_index": episode.get("source_episode_index", old_index),
                "tasks": [task],
                "length": length,
                "outcome": episode.get("outcome", "unreviewed"),
                "control_source": episode.get("control_source", "unknown"),
                "task_class": review["task_class"],
                "review_status": "reviewed",
            }
        )
        output_outcomes.append(
            {
                "episode_index": new_index,
                "source_episode_index": episode.get("source_episode_index", old_index),
                "length": length,
                "outcome": episode.get("outcome", "unreviewed"),
                "task": task,
            }
        )
        output_map.append(
            {
                "source_episode_index": episode.get("source_episode_index", old_index),
                "review_output_episode_index": old_index,
                "output_episode_index": new_index,
                "length": length,
            }
        )
        for video_key in VIDEO_KEYS:
            old_video = (
                source
                / "videos"
                / f"chunk-{old_index // chunks_size:03d}"
                / video_key
                / f"episode_{old_index:06d}.mp4"
            )
            new_video = (
                output
                / "videos"
                / f"chunk-{new_index // chunks_size:03d}"
                / video_key
                / f"episode_{new_index:06d}.mp4"
            )
            new_video.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old_video, new_video)
            video_count += 1
        total_frames += length

    source_stats = {
        int(row["episode_index"]): row["stats"]
        for row in read_jsonl(source_meta / "episodes_stats.jsonl")
    }
    episode_stats: list[dict[str, Any]] = []
    for old_index, new_index in old_to_new.items():
        stats = {
            feature: {key: np.asarray(value, dtype=float) for key, value in feature_stats.items()}
            for feature, feature_stats in source_stats[old_index].items()
        }
        length = int(episodes[old_index]["length"])
        stats["episode_index"] = {
            key: np.asarray(value, dtype=float)
            for key, value in constant_stats(length, new_index).items()
        }
        task_index = list(TASK_CLASSES).index(reviews[old_index]["task_class"])
        stats["task_index"] = {
            key: np.asarray(value, dtype=float)
            for key, value in constant_stats(length, task_index).items()
        }
        start = frame_starts[old_index]
        end = start + length - 1
        stats["index"] = {
            "min": np.asarray([start], dtype=float),
            "max": np.asarray([end], dtype=float),
            "mean": np.asarray([(start + end) / 2], dtype=float),
            "std": np.asarray([np.std(np.arange(start, end + 1), ddof=0)], dtype=float),
            "count": np.asarray([length], dtype=float),
            "q01": np.asarray([np.quantile(np.arange(start, end + 1), 0.01)], dtype=float),
            "q10": np.asarray([np.quantile(np.arange(start, end + 1), 0.10)], dtype=float),
            "q50": np.asarray([np.quantile(np.arange(start, end + 1), 0.50)], dtype=float),
            "q90": np.asarray([np.quantile(np.arange(start, end + 1), 0.90)], dtype=float),
            "q99": np.asarray([np.quantile(np.arange(start, end + 1), 0.99)], dtype=float),
        }
        episode_stats.append({"episode_index": new_index, "stats": stats})
    write_jsonl(
        output_meta / "episodes_stats.jsonl",
        [
            {"episode_index": row["episode_index"], "stats": serializable(row["stats"])}
            for row in episode_stats
        ],
    )
    aggregate = aggregate_stats([row["stats"] for row in episode_stats])
    (output_meta / "stats.json").write_text(json.dumps(serializable(aggregate), indent=2) + "\n")
    write_jsonl(output_meta / "episodes.jsonl", output_episodes)
    write_jsonl(output_meta / "episode_outcomes.jsonl", output_outcomes)
    write_jsonl(output_meta / "source_episode_map.jsonl", output_map)
    shutil.copy2(
        source_meta / "episode_task_proposals.jsonl", output_meta / "episode_task_proposals.jsonl"
    )
    shutil.copy2(
        source_meta / "episode_task_reviews.jsonl", output_meta / "episode_task_reviews.jsonl"
    )

    info.update(
        {
            "codebase_version": "v2.1",
            "total_episodes": len(output_episodes),
            "total_frames": total_frames,
            "total_chunks": math.ceil(len(output_episodes) / chunks_size),
            "total_videos": video_count,
            "total_tasks": len(TASK_CLASSES),
            "splits": {"train": f"0:{len(output_episodes)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        }
    )
    (output_meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    source_manifest = json.loads((source_meta / "discard_manifest.json").read_text())
    source_indices = sorted(
        set(source_manifest["removed_source_episode_indices"])
        | {int(episodes[index].get("source_episode_index", index)) for index in discarded}
    )
    manifest = {
        "source_dataset": str(source),
        "reviewed_dataset": str(source),
        "source_episode_count": int(source_manifest["source_episode_count"]),
        "retained_episode_count": len(output_episodes),
        "removed_source_episode_indices": source_indices,
        "removed_review_output_episode_indices": sorted(discarded),
        "discard_selection": "initial discard metadata plus human review status=discarded",
        "raw_source_preserved": True,
        "total_frames": total_frames,
        "task_labels": "human reviewed English three-class task labels",
    }
    (output_meta / "discard_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "episodes": len(output_episodes),
        "frames": total_frames,
        "videos": video_count,
        "discarded_review_indices": sorted(discarded),
        "task_counts": dict(Counter(row["tasks"][0] for row in output_episodes)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.source, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()

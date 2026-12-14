#!/usr/bin/env python3
"""Merge LeRobot v2.1/v3.0 folders into a trainable v2.1 dataset and zip it."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any, Iterable
import zipfile

from lerobot.datasets.compute_stats import aggregate_stats
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


try:
    from .filter_lerobot_v3_dataset import build_subset
except ImportError:
    from filter_lerobot_v3_dataset import build_subset


DISCARDED_OUTCOMES = {"discard", "discarded"}
VIDEO_DTYPE = "video"
DEFAULT_CHUNKS_SIZE = 1000
STAT_NAMES = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _json_key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _normalize_task(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context}: task must be a string")
    task = " ".join(value.split())
    if not task:
        raise ValueError(f"{context}: task cannot be empty")
    return task


def _indexed_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        try:
            index = int(row["episode_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid episode_index in {path}: {row}") from exc
        if index in rows:
            raise ValueError(f"Duplicate episode_index {index} in {path}")
        rows[index] = row
    return rows


def _stats_from_v3_row(row: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    stats: dict[str, dict[str, np.ndarray]] = {}
    for key, value in row.items():
        if not key.startswith("stats/"):
            continue
        _, feature, statistic = key.split("/", 2)
        stats.setdefault(feature, {})[statistic] = np.asarray(value)
    return stats


def _stats_from_v2_row(row: dict[str, Any], context: str) -> dict[str, dict[str, np.ndarray]]:
    if not isinstance(row, dict):
        raise ValueError(f"{context}: stats must be an object")
    result: dict[str, dict[str, np.ndarray]] = {}
    for feature, values in row.items():
        if not isinstance(values, dict):
            raise ValueError(f"{context}: stats for {feature!r} must be an object")
        result[feature] = {name: np.asarray(value) for name, value in values.items()}
    return result


def _serializable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_serializable(item) for item in value]
    return value


def _constant_stats(length: int, value: int | float) -> dict[str, np.ndarray]:
    return {
        name: np.asarray([float(length if name == "count" else value)]) for name in STAT_NAMES
    } | {"std": np.asarray([0.0])}


def _index_stats(start: int, length: int) -> dict[str, np.ndarray]:
    values = np.arange(start, start + length, dtype=np.float64)
    return {
        "min": np.asarray([values.min()]),
        "max": np.asarray([values.max()]),
        "mean": np.asarray([values.mean()]),
        "std": np.asarray([values.std()]),
        "count": np.asarray([float(length)]),
        "q01": np.asarray([np.quantile(values, 0.01)]),
        "q10": np.asarray([np.quantile(values, 0.10)]),
        "q50": np.asarray([np.quantile(values, 0.50)]),
        "q90": np.asarray([np.quantile(values, 0.90)]),
        "q99": np.asarray([np.quantile(values, 0.99)]),
    }


def _stats_for_aggregate(feature_stats: dict[str, Any], length: int) -> dict[str, np.ndarray]:
    values = {name: np.asarray(value) for name, value in feature_stats.items()}
    if "mean" not in values or "std" not in values:
        raise ValueError("Episode stats must contain mean and std")
    values.setdefault("count", np.asarray([float(length)]))
    return values


def _set_column(table: pa.Table, name: str, values: Any) -> pa.Table:
    if name not in table.column_names:
        raise ValueError(f"Parquet is missing required column {name!r}")
    field = table.schema.field(name)
    array = pa.array(values, type=field.type)
    return table.set_column(table.schema.get_field_index(name), field, array)


def _format_path(template: str, values: dict[str, Any], context: str) -> Path:
    try:
        return Path(template.format(**values))
    except KeyError as exc:
        raise ValueError(
            f"{context}: path template needs unsupported field {exc.args[0]!r}"
        ) from exc


def _video_features_compatible(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    if expected.get("dtype") != actual.get("dtype") or expected.get("names") != actual.get("names"):
        return False
    expected_shape = expected.get("shape")
    actual_shape = actual.get("shape")
    if (
        not isinstance(expected_shape, list)
        or not isinstance(actual_shape, list)
        or len(expected_shape) != len(actual_shape)
        or expected_shape[2:] != actual_shape[2:]
    ):
        return False
    expected_info = expected.get("info", {})
    actual_info = actual.get("info", {})
    ignored_info = {"video.height", "video.width"}
    expected_info = {key: value for key, value in expected_info.items() if key not in ignored_info}
    actual_info = {key: value for key, value in actual_info.items() if key not in ignored_info}
    return expected_info == actual_info


@dataclass
class SourceDataset:
    root: Path
    info: dict[str, Any]
    is_v3: bool
    episodes: dict[int, dict[str, Any]]
    outcomes: dict[int, dict[str, Any]]
    reviews: dict[int, dict[str, Any]]
    tasks_by_index: dict[int, str]
    episode_stats: dict[int, dict[str, dict[str, np.ndarray]]]
    origin_root: Path | None = None
    original_episode_count: int | None = None
    original_discarded_count: int | None = None
    original_reviewed_count: int | None = None

    @property
    def source_root(self) -> Path:
        return self.origin_root or self.root

    @property
    def source_codebase_version(self) -> str | None:
        if self.origin_root is None:
            return self.info.get("codebase_version")
        info_path = self.origin_root / "meta/info.json"
        return json.loads(info_path.read_text(encoding="utf-8")).get("codebase_version")

    @property
    def source_episode_count(self) -> int:
        return self.original_episode_count or len(self.episodes)

    @property
    def source_discarded_count(self) -> int:
        if self.original_discarded_count is not None:
            return self.original_discarded_count
        return sum(self.is_discarded(index) for index in self.episodes)

    @property
    def source_reviewed_count(self) -> int:
        if self.original_reviewed_count is not None:
            return self.original_reviewed_count
        return sum(self.status_for(index) in {"reviewed", "discarded"} for index in self.episodes)

    @property
    def video_keys(self) -> list[str]:
        return [
            key
            for key, feature in self.info.get("features", {}).items()
            if feature.get("dtype") == VIDEO_DTYPE
        ]

    @property
    def chunks_size(self) -> int:
        return int(self.info.get("chunks_size", DEFAULT_CHUNKS_SIZE))

    def task_for(self, episode_index: int) -> str:
        episode = self.episodes[episode_index]
        review = self.reviews.get(episode_index, {})
        outcome = self.outcomes.get(episode_index, {})
        candidates = [
            review.get("task"),
            outcome.get("task"),
            episode.get("task"),
            episode.get("tasks", [None])[0] if episode.get("tasks") else None,
        ]
        for candidate in candidates:
            if isinstance(candidate, str) and candidate.strip():
                return _normalize_task(candidate, f"{self.root} episode {episode_index}")
        for source in (review, outcome, episode):
            try:
                task_index = int(source["task_index"])
            except (KeyError, TypeError, ValueError):
                continue
            if task_index in self.tasks_by_index:
                return self.tasks_by_index[task_index]
        raise ValueError(f"{self.root} episode {episode_index}: no task label found")

    def status_for(self, episode_index: int) -> str:
        episode = self.episodes[episode_index]
        review = self.reviews.get(episode_index, {})
        outcome = self.outcomes.get(episode_index, {})
        return str(
            review.get("review_status")
            or episode.get("review_status")
            or outcome.get("review_status")
            or "unreviewed"
        )

    def outcome_for(self, episode_index: int) -> str:
        episode = self.episodes[episode_index]
        outcome = self.outcomes.get(episode_index, {})
        return str(outcome.get("outcome") or episode.get("outcome") or "unreviewed")

    def is_discarded(self, episode_index: int) -> bool:
        discarded_indices = {int(index) for index in self.info.get("discarded_episode_indices", [])}
        return (
            episode_index in discarded_indices
            or self.outcome_for(episode_index) in DISCARDED_OUTCOMES
            or self.status_for(episode_index) == "discarded"
        )

    def data_path(self, episode_index: int) -> Path:
        episode = self.episodes[episode_index]
        values = {
            "episode_index": episode_index,
            "episode_chunk": episode_index // self.chunks_size,
            "chunk_index": episode.get("data/chunk_index", episode_index // self.chunks_size),
            "file_index": episode.get("data/file_index", episode_index),
        }
        return self.root / _format_path(
            self.info["data_path"], values, f"{self.root} episode {episode_index} data"
        )

    def video_path(self, episode_index: int, video_key: str) -> Path:
        episode = self.episodes[episode_index]
        prefix = f"videos/{video_key}"
        values = {
            "episode_index": episode_index,
            "episode_chunk": episode_index // self.chunks_size,
            "chunk_index": episode.get(f"{prefix}/chunk_index", episode_index // self.chunks_size),
            "file_index": episode.get(f"{prefix}/file_index", episode_index),
            "video_key": video_key,
        }
        return self.root / _format_path(
            self.info["video_path"], values, f"{self.root} episode {episode_index} {video_key}"
        )


def _load_tasks(root: Path, is_v3: bool) -> dict[int, str]:
    if is_v3:
        path = root / "meta/tasks.parquet"
        if not path.is_file():
            raise ValueError(f"Missing v3 task table: {path}")
        rows = pq.read_table(path).to_pylist()
    else:
        rows = _read_jsonl(root / "meta/tasks.jsonl")
    tasks: dict[int, str] = {}
    for position, row in enumerate(rows):
        try:
            task_index = int(row.get("task_index", position))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid task_index in {root}: {row}") from exc
        task = _normalize_task(row.get("task"), f"{root} task {task_index}")
        if task_index in tasks and tasks[task_index] != task:
            raise ValueError(f"Duplicate task_index {task_index} in {root}")
        tasks[task_index] = task
    return tasks


def _load_source(root: Path) -> SourceDataset:
    root = root.expanduser().resolve()
    meta = root / "meta"
    info_path = meta / "info.json"
    if not info_path.is_file():
        raise ValueError(f"Not a LeRobot dataset: missing {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    is_v3 = info.get("codebase_version") == "v3.0" or (
        not (meta / "episodes.jsonl").exists() and (meta / "episodes").is_dir()
    )
    if is_v3:
        episode_paths = sorted((meta / "episodes").glob("chunk-*/file-*.parquet"))
        episodes: dict[int, dict[str, Any]] = {}
        episode_stats: dict[int, dict[str, dict[str, np.ndarray]]] = {}
        for path in episode_paths:
            for row in pq.read_table(path).to_pylist():
                index = int(row["episode_index"])
                if index in episodes:
                    raise ValueError(f"Duplicate episode_index {index} in {root}")
                episodes[index] = row
                episode_stats[index] = _stats_from_v3_row(row)
    else:
        episodes = _indexed_jsonl(meta / "episodes.jsonl")
        stats_rows = _indexed_jsonl(meta / "episodes_stats.jsonl")
        episode_stats = {
            index: _stats_from_v2_row(row.get("stats", {}), f"{root} episode {index} stats")
            for index, row in stats_rows.items()
        }
    if not episodes:
        raise ValueError(f"No episodes found in {root}")
    missing_stats = sorted(set(episodes) - set(episode_stats))
    if missing_stats:
        raise ValueError(f"Missing episode stats in {root}: {missing_stats[:10]}")
    return SourceDataset(
        root=root,
        info=info,
        is_v3=is_v3,
        episodes=episodes,
        outcomes=_indexed_jsonl(meta / "episode_outcomes.jsonl"),
        reviews=_indexed_jsonl(meta / "episode_task_reviews.jsonl"),
        tasks_by_index=_load_tasks(root, is_v3),
        episode_stats=episode_stats,
        origin_root=root,
    )


def _is_v3_dataset(root: Path) -> bool:
    info_path = root / "meta/info.json"
    if not info_path.is_file():
        return False
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return info.get("codebase_version") == "v3.0" or (
        not (root / "meta/episodes.jsonl").exists() and (root / "meta/episodes").is_dir()
    )


def _load_sources(
    input_paths: list[Path],
    temporary_root: Path,
    *,
    keep_discarded: bool,
    require_reviewed: bool,
) -> list[SourceDataset]:
    sources = []
    for position, input_path in enumerate(input_paths):
        if _is_v3_dataset(input_path) and not keep_discarded and not require_reviewed:
            original = _load_source(input_path)
            converted = temporary_root / f"v3-source-{position:03d}"
            build_subset(input_path, converted)
            source = _load_source(converted)
            source.origin_root = input_path
            source.original_episode_count = len(original.episodes)
            source.original_discarded_count = sum(
                original.is_discarded(index) for index in original.episodes
            )
            source.original_reviewed_count = sum(
                original.status_for(index) in {"reviewed", "discarded"}
                for index in original.episodes
            )
        else:
            source = _load_source(input_path)
        sources.append(source)
    return sources


def _input_paths(positional: list[Path], repeated: list[Path], lists: list[Path]) -> list[Path]:
    values = [*positional, *repeated]
    for list_path in lists:
        if not list_path.is_file():
            raise ValueError(f"Input list does not exist: {list_path}")
        for line_number, line in enumerate(list_path.read_text(encoding="utf-8").splitlines(), 1):
            value = line.split("#", 1)[0].strip()
            if value:
                values.append(Path(value).expanduser())
            elif line.strip() and not line.lstrip().startswith("#"):
                raise ValueError(f"Empty input path at {list_path}:{line_number}")
    resolved: list[Path] = []
    seen: set[Path] = set()
    for value in values:
        path = value.resolve()
        if path in seen:
            continue
        if not path.is_dir():
            raise ValueError(f"Input dataset directory does not exist: {path}")
        seen.add(path)
        resolved.append(path)
    if not resolved:
        raise ValueError("Provide at least one dataset directory or --input-list")
    return resolved


def _check_compatible_sources(
    sources: list[SourceDataset], kept: list[tuple[SourceDataset, int]]
) -> tuple[list[str], pa.Schema]:
    first = sources[0]
    first_features = first.info.get("features", {})
    first_video_keys = first.video_keys
    first_modality = (first.root / "meta/modality.json").read_text(encoding="utf-8")
    reference_schema: pa.Schema | None = None
    canonical_columns: list[str] | None = None
    for source in sources:
        features = source.info.get("features", {})
        missing_features = sorted(set(first_features) - set(features))
        if missing_features:
            raise ValueError(
                f"Input feature schema is missing required fields in {source.root}: "
                f"{missing_features}"
            )
        extra_features = sorted(set(features) - set(first_features))
        unexpected_features = [
            feature for feature in extra_features if not feature.startswith("telemetry.")
        ]
        if unexpected_features:
            raise ValueError(
                f"Input feature schema has unsupported extra fields in {source.root}: "
                f"{unexpected_features}"
            )
        for feature, expected in first_features.items():
            actual = features[feature]
            if expected.get("dtype") == VIDEO_DTYPE:
                compatible = _video_features_compatible(expected, actual)
            else:
                compatible = _json_key(expected) == _json_key(actual)
            if not compatible:
                raise ValueError(f"Input feature schemas differ: {source.root} ({feature})")
        if source.video_keys != first_video_keys:
            raise ValueError(f"Input video modalities differ: {source.root}")
        modality_path = source.root / "meta/modality.json"
        if (
            not modality_path.is_file()
            or modality_path.read_text(encoding="utf-8") != first_modality
        ):
            raise ValueError(f"Input modality.json files differ or are missing: {source.root}")
    for source, episode_index in kept:
        table = pq.read_table(source.data_path(episode_index))
        if reference_schema is None:
            reference_schema = table.schema
            canonical_columns = list(table.column_names)
            continue
        missing_columns = sorted(set(canonical_columns) - set(table.column_names))
        if missing_columns:
            raise ValueError(
                f"Input Parquet schema is missing required columns in {source.root} "
                f"episode {episode_index}: {missing_columns}"
            )
        extra_columns = sorted(set(table.column_names) - set(canonical_columns))
        unexpected_columns = [
            column for column in extra_columns if not column.startswith("telemetry.")
        ]
        if unexpected_columns:
            raise ValueError(
                f"Input Parquet schema has unsupported extra columns in {source.root} "
                f"episode {episode_index}: {unexpected_columns}"
            )
        projected = table.select(canonical_columns)
        if not projected.schema.equals(reference_schema, check_metadata=True):
            raise ValueError(
                "Input Parquet schemas differ; combine only datasets with the same core "
                f"feature schema: {source.root} episode {episode_index}"
            )
    if reference_schema is None or canonical_columns is None:
        raise ValueError("No episode data found for schema validation")
    return canonical_columns, reference_schema


def _prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output}; use --overwrite")
        if output.is_dir():
            shutil.rmtree(output)
        else:
            output.unlink()
    output.mkdir(parents=True)


def _build_zip(dataset_dir: Path, archive_path: Path, overwrite: bool) -> str:
    archive_path = archive_path.resolve()
    if archive_path.exists() and not overwrite:
        raise FileExistsError(f"Archive already exists: {archive_path}; use --overwrite")
    if archive_path == dataset_dir or dataset_dir in archive_path.parents:
        raise ValueError("Archive must be outside the output dataset directory")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    root_name = dataset_dir.name
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path in sorted(dataset_dir.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(dataset_dir).as_posix()
            compression = (
                zipfile.ZIP_STORED
                if path.suffix.lower() in {".mp4", ".jpg", ".png"}
                else zipfile.ZIP_DEFLATED
            )
            archive.write(path, f"{root_name}/{relative}", compress_type=compression)
    with zipfile.ZipFile(archive_path) as archive:
        broken = archive.testzip()
        if broken is not None:
            raise ValueError(f"Archive verification failed at {broken}")
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    archive_path.with_name(archive_path.name + ".sha256").write_text(
        f"{digest}  {archive_path.name}\n", encoding="utf-8"
    )
    return digest


def _package_readme(manifest: dict[str, Any], archive_path: Path) -> str:
    source_lines = "\n".join(
        f"- `{item['path']}`: {item['kept_episodes']} kept / {item['discarded_episodes']} discarded"
        for item in manifest["source_datasets"]
    )
    return f"""# Trainable LeRobot Dataset

This directory is a generated, train-ready LeRobot **v2.1** dataset.

## Summary

- Episodes: `{manifest["episodes"]}`
- Frames: `{manifest["frames"]}`
- Tasks: `{manifest["tasks"]}`
- Videos: `{manifest["videos"]}`
- Discarded episodes included: `{manifest["discarded_included"]}`
- Reviewed-only input: `{manifest["require_reviewed"]}`
- Zip archive: `{archive_path.name}`

## Source folders

{source_lines}

## Layout

- `data/`: per-episode Parquet files
- `videos/`: video files referenced by the dataset
- `meta/info.json`: LeRobot dataset metadata
- `meta/episodes.jsonl`: episode index and task labels
- `meta/tasks.jsonl`: continuous task indices
- `meta/episodes_stats.jsonl` and `meta/stats.json`: training statistics
- `meta/source_episode_map.jsonl`: source-to-output episode mapping
- `meta/package_manifest.json`: generation manifest

## Training

Use this directory as the dataset path in the repository's normal training command.
The original input folders are not modified. The sibling `.sha256` file verifies the zip archive.
"""


def build_train_dataset(
    input_paths: list[Path],
    output_dir: Path,
    archive_path: Path,
    *,
    keep_discarded: bool,
    require_reviewed: bool,
    chunks_size: int,
    overwrite: bool,
) -> dict[str, Any]:
    if chunks_size < 1:
        raise ValueError("chunks_size must be positive")
    output_dir = output_dir.expanduser().resolve()
    archive_path = archive_path.expanduser().resolve()
    if any(output_dir == path or output_dir in path.parents for path in input_paths):
        raise ValueError("Output directory must be separate from every input dataset")
    if archive_path.exists() and not overwrite:
        raise FileExistsError(f"Archive already exists: {archive_path}; use --overwrite")

    with TemporaryDirectory(prefix="gr00t-train-package-") as temporary_dir:
        sources = _load_sources(
            input_paths,
            Path(temporary_dir),
            keep_discarded=keep_discarded,
            require_reviewed=require_reviewed,
        )
        return _build_train_dataset(
            input_paths,
            sources,
            output_dir,
            archive_path,
            keep_discarded=keep_discarded,
            require_reviewed=require_reviewed,
            chunks_size=chunks_size,
            overwrite=overwrite,
        )


def _build_train_dataset(
    input_paths: list[Path],
    sources: list[SourceDataset],
    output_dir: Path,
    archive_path: Path,
    *,
    keep_discarded: bool,
    require_reviewed: bool,
    chunks_size: int,
    overwrite: bool,
) -> dict[str, Any]:
    kept: list[tuple[SourceDataset, int]] = []
    source_summary = []
    for source in sources:
        discarded_count = 0
        reviewed_count = 0
        kept_count = 0
        for episode_index in sorted(source.episodes):
            if source.status_for(episode_index) in {"reviewed", "discarded"}:
                reviewed_count += 1
            discarded = source.is_discarded(episode_index)
            if discarded:
                discarded_count += 1
            if (
                require_reviewed
                and not discarded
                and source.status_for(episode_index) != "reviewed"
            ):
                raise ValueError(
                    f"{source.source_root} episode {episode_index} is not reviewed: "
                    f"{source.status_for(episode_index)}"
                )
            if keep_discarded or not discarded:
                kept.append((source, episode_index))
                kept_count += 1
        source_summary.append(
            {
                "path": str(source.source_root),
                "codebase_version": source.source_codebase_version,
                "source_episodes": source.source_episode_count,
                "kept_episodes": kept_count,
                "discarded_episodes": source.source_discarded_count,
                "reviewed_episodes": source.source_reviewed_count,
            }
        )
    if not kept:
        raise ValueError("No episodes remain after discard filtering")
    canonical_columns, _ = _check_compatible_sources(sources, kept)

    task_rows: list[dict[str, Any]] = []
    task_by_key: dict[str, int] = {}
    for source, episode_index in kept:
        task = source.task_for(episode_index)
        key = task.casefold()
        if key not in task_by_key:
            task_index = len(task_rows)
            task_by_key[key] = task_index
            task_rows.append({"task": task, "task_index": task_index})

    _prepare_output(output_dir, overwrite)
    output_meta = output_dir / "meta"
    output_meta.mkdir()
    first = sources[0]
    shutil.copy2(first.root / "meta/modality.json", output_meta / "modality.json")

    output_episodes: list[dict[str, Any]] = []
    output_outcomes: list[dict[str, Any]] = []
    output_stats: list[dict[str, Any]] = []
    output_reviews: list[dict[str, Any]] = []
    output_proposals: list[dict[str, Any]] = []
    output_map: list[dict[str, Any]] = []
    global_frame_index = 0
    task_counts: Counter[str] = Counter()

    for output_index, (source, source_index) in enumerate(kept):
        episode = source.episodes[source_index]
        length = int(episode["length"])
        if length < 1:
            raise ValueError(f"{source.root} episode {source_index}: invalid length {length}")
        task = source.task_for(source_index)
        task_index = task_by_key[task.casefold()]
        data_path = source.data_path(source_index)
        table = pq.read_table(data_path)
        if table.num_rows != length:
            raise ValueError(
                f"{source.root} episode {source_index}: data rows {table.num_rows} != length {length}"
            )
        if "episode_index" not in table.column_names or set(table["episode_index"].to_pylist()) != {
            source_index
        }:
            raise ValueError(f"{source.root} episode {source_index}: data episode_index mismatch")
        if "frame_index" not in table.column_names or table["frame_index"].to_pylist() != list(
            range(length)
        ):
            raise ValueError(f"{source.root} episode {source_index}: frame_index is not continuous")
        table = table.select(canonical_columns)
        table = _set_column(table, "episode_index", [output_index] * length)
        table = _set_column(table, "index", range(global_frame_index, global_frame_index + length))
        table = _set_column(table, "task_index", [task_index] * length)
        output_data = (
            output_dir
            / f"data/chunk-{output_index // chunks_size:03d}/episode_{output_index:06d}.parquet"
        )
        output_data.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, output_data)

        for video_key in first.video_keys:
            source_video = source.video_path(source_index, video_key)
            if not source_video.is_file() or source_video.stat().st_size == 0:
                raise ValueError(f"Missing or empty video: {source_video}")
            output_video = output_dir / (
                f"videos/chunk-{output_index // chunks_size:03d}/{video_key}/episode_{output_index:06d}.mp4"
            )
            output_video.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_video, output_video)

        outcome = source.outcome_for(source_index)
        status = source.status_for(source_index)
        output_episode = {
            "episode_index": output_index,
            "source_episode_index": source_index,
            "tasks": [task],
            "length": length,
            "outcome": outcome,
            "control_source": episode.get("control_source", "unknown"),
            "review_status": status,
        }
        if "task_class" in episode:
            output_episode["task_class"] = episode["task_class"]
        output_episodes.append(output_episode)

        outcome_row = deepcopy(source.outcomes.get(source_index, {}))
        outcome_row.update(
            {
                "episode_index": output_index,
                "source_episode_index": source_index,
                "length": length,
                "outcome": outcome,
                "task": task,
                "task_index": task_index,
                "review_status": status,
                "source_dataset": str(source.source_root),
            }
        )
        output_outcomes.append(outcome_row)

        stats = {
            feature: deepcopy(feature_stats)
            for feature, feature_stats in source.episode_stats[source_index].items()
            if feature in canonical_columns
        }
        stats["episode_index"] = _constant_stats(length, output_index)
        stats["task_index"] = _constant_stats(length, task_index)
        stats["index"] = _index_stats(global_frame_index, length)
        output_stats.append({"episode_index": output_index, "stats": _serializable(stats)})

        for source_rows, output_rows in (
            (source.reviews, output_reviews),
            (_indexed_jsonl(source.root / "meta/episode_task_proposals.jsonl"), output_proposals),
        ):
            if source_index not in source_rows:
                continue
            row = deepcopy(source_rows[source_index])
            row.update(
                {
                    "episode_index": output_index,
                    "source_episode_index": source_index,
                    "task": task,
                    "task_index": task_index,
                    "source_dataset": str(source.source_root),
                }
            )
            output_rows.append(row)

        output_map.append(
            {
                "source_dataset": str(source.source_root),
                "source_episode_index": source_index,
                "output_episode_index": output_index,
                "length": length,
                "task": task,
                "task_index": task_index,
                "outcome": outcome,
                "review_status": status,
            }
        )
        task_counts[task] += 1
        global_frame_index += length

    aggregate = aggregate_stats(
        [
            {
                feature: _stats_for_aggregate(
                    feature_stats, output_episodes[row["episode_index"]]["length"]
                )
                for feature, feature_stats in row["stats"].items()
            }
            for row in output_stats
        ]
    )
    info = deepcopy(first.info)
    info["features"] = {
        feature: definition
        for feature, definition in first.info.get("features", {}).items()
        if feature in canonical_columns or definition.get("dtype") == VIDEO_DTYPE
    }
    info.update(
        {
            "codebase_version": "v2.1",
            "chunks_size": chunks_size,
            "total_episodes": len(output_episodes),
            "total_frames": global_frame_index,
            "total_chunks": (len(output_episodes) + chunks_size - 1) // chunks_size,
            "total_videos": len(output_episodes) * len(first.video_keys),
            "total_tasks": len(task_rows),
            "splits": {"train": f"0:{len(output_episodes)}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        }
    )
    for key in ("discarded_episode_indices", "data_files_size_in_mb", "video_files_size_in_mb"):
        info.pop(key, None)

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output_dataset": str(output_dir),
        "output_codebase_version": "v2.1",
        "discarded_included": keep_discarded,
        "require_reviewed": require_reviewed,
        "source_datasets": source_summary,
        "episodes": len(output_episodes),
        "frames": global_frame_index,
        "videos": len(output_episodes) * len(first.video_keys),
        "tasks": len(task_rows),
        "task_counts": dict(task_counts),
        "raw_sources_preserved": True,
        "archive": archive_path.name,
    }

    _write_jsonl(output_meta / "tasks.jsonl", task_rows)
    _write_jsonl(output_meta / "episodes.jsonl", output_episodes)
    _write_jsonl(output_meta / "episodes_stats.jsonl", output_stats)
    _write_jsonl(output_meta / "episode_outcomes.jsonl", output_outcomes)
    _write_jsonl(output_meta / "source_episode_map.jsonl", output_map)
    if output_reviews:
        _write_jsonl(output_meta / "episode_task_reviews.jsonl", output_reviews)
    if output_proposals:
        _write_jsonl(output_meta / "episode_task_proposals.jsonl", output_proposals)
    _json_dump(output_meta / "stats.json", _serializable(aggregate))
    _json_dump(output_meta / "info.json", info)
    _json_dump(output_meta / "package_manifest.json", manifest)
    (output_dir / "README.md").write_text(_package_readme(manifest, archive_path), encoding="utf-8")
    digest = _build_zip(output_dir, archive_path, overwrite)
    return manifest | {"archive_sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_paths", nargs="*", type=Path, help="Dataset directories")
    parser.add_argument("--input", dest="repeated_inputs", action="append", type=Path)
    parser.add_argument("--input-list", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zip", dest="archive", type=Path)
    parser.add_argument("--keep-discarded", action="store_true")
    parser.add_argument("--require-reviewed", action="store_true")
    parser.add_argument("--chunks-size", type=int, default=DEFAULT_CHUNKS_SIZE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    input_paths = _input_paths(args.input_paths, args.repeated_inputs or [], args.input_list)
    output_dir = args.output_dir.expanduser().resolve()
    archive = (args.archive or output_dir.with_suffix(".zip")).expanduser().resolve()
    result = build_train_dataset(
        input_paths,
        output_dir,
        archive,
        keep_discarded=args.keep_discarded,
        require_reviewed=args.require_reviewed,
        chunks_size=args.chunks_size,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

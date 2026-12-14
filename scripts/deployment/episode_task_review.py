#!/usr/bin/env python3
"""Browser-based task description labeler for LeRobot episode datasets."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import RLock
from typing import Any
import uuid


if __package__:
    from .subtask_annotation import AnnotationHandler, _atomic_write_jsonl, _indexed_rows
else:
    from subtask_annotation import AnnotationHandler, _atomic_write_jsonl, _indexed_rows


ASSETS = Path(__file__).with_suffix("")
TASK_LIBRARY = "task_library.jsonl"
REVIEWS = "episode_task_reviews.jsonl"
MEDIA = re.compile(r"^/media/ego_view/episode_(\d{6})\.mp4$")
EPISODE = re.compile(r"^/api/episodes/(\d+)(?:/(review))?$")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _clean_task(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("task must be a string")
    task = " ".join(value.split())
    if not task:
        raise ValueError("task description cannot be empty")
    if len(task) > 500:
        raise ValueError("task description is too long (maximum 500 characters)")
    return task


def _task_key(task: str) -> str:
    return task.casefold()


def _new_task_id() -> str:
    return f"task_{uuid.uuid4().hex}"


class TaskStore:
    def __init__(self, root: Path):
        self.root = root.expanduser().resolve()
        self.meta = self.root / "meta"
        self.info = json.loads((self.meta / "info.json").read_text(encoding="utf-8"))
        self.is_v3 = self.info.get("codebase_version") == "v3.0" or (
            not (self.meta / "episodes.jsonl").exists() and (self.meta / "episodes").is_dir()
        )
        self.v3_episode_metadata_paths: list[Path] = []
        self.review_path = self.meta / REVIEWS
        self.outcome_rows = _indexed_rows(self.meta / "episode_outcomes.jsonl")
        self.episodes = self._load_episodes()
        self.fps = float(self.info.get("fps", 50.0))
        self.task_library_path = Path.home() / ".local/share/gr00t" / TASK_LIBRARY
        self.dataset_task_rows = self._load_dataset_tasks()
        self.dataset_library_rows = _read_jsonl(self.meta / TASK_LIBRARY)
        self.lock = RLock()
        if not self.episodes:
            raise ValueError("No episodes to label")
        self.shared_tasks, self.dataset_tasks = self._load_task_library()
        self.task_library = self.dataset_tasks
        self._task_indices_synced = False

    def _load_episodes(self) -> dict[int, dict[str, Any]]:
        if not self.is_v3:
            return _indexed_rows(self.meta / "episodes.jsonl")
        import pyarrow.parquet as pq

        rows: dict[int, dict[str, Any]] = {}
        discarded = set(self.info.get("discarded_episode_indices", []))
        self.v3_episode_metadata_paths = sorted(
            (self.meta / "episodes").glob("chunk-*/file-*.parquet")
        )
        for path in self.v3_episode_metadata_paths:
            for row in pq.read_table(path).to_pylist():
                index = int(row["episode_index"])
                if index in rows:
                    raise ValueError(f"Duplicate episode_index {index} in {path}")
                outcome = self.outcome_rows.get(index)
                if outcome:
                    row["outcome"] = outcome.get("outcome", "unreviewed")
                    if outcome.get("review_status"):
                        row["review_status"] = outcome["review_status"]
                if index in discarded or row.get("outcome") in {"discard", "discarded"}:
                    row["outcome"] = "discard"
                    row["review_status"] = "discarded"
                rows[index] = row
        return rows

    def _load_dataset_tasks(self) -> list[dict[str, Any]]:
        if not self.is_v3:
            return _read_jsonl(self.meta / "tasks.jsonl")
        import pyarrow.parquet as pq

        path = self.meta / "tasks.parquet"
        if not path.exists():
            return []
        return pq.read_table(path).to_pylist()

    def _task_from_source(
        self,
        source: dict[str, Any],
        legacy_by_index: dict[int, str] | None = None,
        shared_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> str | None:
        value = source.get("task")
        if not isinstance(value, str):
            tasks = source.get("tasks")
            value = tasks[0] if isinstance(tasks, list) and tasks else None
        if not isinstance(value, str) and shared_by_id is not None:
            shared = shared_by_id.get(str(source.get("task_id", "")))
            value = shared.get("task") if shared else None
        if not isinstance(value, str) and legacy_by_index is not None:
            try:
                value = legacy_by_index[int(source["task_index"])]
            except (KeyError, TypeError, ValueError):
                value = None
        if not isinstance(value, str):
            return None
        try:
            return _clean_task(value)
        except ValueError:
            return None

    def _load_task_library(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        source_path = self.task_library_path
        source_rows = _read_jsonl(source_path)
        legacy_by_index: dict[int, str] = {}
        for position, row in enumerate(self.dataset_task_rows):
            task = self._task_from_source(row)
            if task is None:
                continue
            try:
                legacy_by_index[int(row["task_index"])] = task
            except (KeyError, TypeError, ValueError):
                legacy_by_index[position] = task

        shared: list[dict[str, Any]] = []
        shared_by_key: dict[str, dict[str, Any]] = {}
        shared_by_id: dict[str, dict[str, Any]] = {}

        def add_shared(source: dict[str, Any], default_source: str) -> dict[str, Any] | None:
            task = self._task_from_source(source, legacy_by_index, shared_by_id)
            if task is None:
                return None
            key = _task_key(task)
            existing = shared_by_key.get(key)
            if existing is not None:
                return existing
            task_id = str(source.get("task_id", "")).strip()
            if not task_id or (task_id in shared_by_id and shared_by_id[task_id]["task"] != task):
                task_id = _new_task_id()
            row = {
                "task_id": task_id,
                "task": task,
                "source": source.get("source", default_source),
                "created_at": source.get("created_at", ""),
            }
            shared.append(row)
            shared_by_key[key] = row
            shared_by_id[task_id] = row
            return row

        review_rows = _read_jsonl(self.review_path)
        for source, default_source in (
            (source_rows, "shared_library"),
            (self.dataset_library_rows, "dataset_library"),
            (self.dataset_task_rows, "existing_dataset"),
            (list(self.episodes.values()), "existing_dataset"),
            (review_rows, "legacy_review"),
        ):
            for row in source:
                add_shared(row, default_source)

        self._persist_shared_tasks(shared)

        dataset: list[dict[str, Any]] = []
        dataset_by_key: dict[str, dict[str, Any]] = {}

        def add_dataset(source: dict[str, Any], default_source: str) -> None:
            task = self._task_from_source(source, legacy_by_index, shared_by_id)
            if task is None:
                return
            key = _task_key(task)
            if key in dataset_by_key:
                return
            shared_row = shared_by_key[key]
            row = {
                "task_index": len(dataset),
                "task_id": shared_row["task_id"],
                "task": shared_row["task"],
                "source": source.get("source", default_source),
                "created_at": shared_row.get("created_at", ""),
            }
            dataset.append(row)
            dataset_by_key[key] = row

        ordered_dataset_rows = sorted(
            enumerate(self.dataset_task_rows),
            key=lambda item: (
                int(item[1]["task_index"])
                if str(item[1].get("task_index", "")).lstrip("-").isdigit()
                else item[0]
            ),
        )
        for _, row in ordered_dataset_rows:
            add_dataset(row, "existing_dataset")
        for row in self.episodes.values():
            add_dataset(row, "existing_dataset")
        for row in review_rows:
            add_dataset(row, "legacy_review")

        self._persist_dataset_tasks(dataset)
        return shared, dataset

    def _persist_shared_tasks(self, rows: list[dict[str, Any]] | None = None) -> None:
        rows = self.shared_tasks if rows is None else rows
        if _read_jsonl(self.task_library_path) != rows:
            _atomic_write_jsonl(self.task_library_path, rows)

    def _persist_dataset_tasks(self, rows: list[dict[str, Any]] | None = None) -> None:
        rows = self.dataset_tasks if rows is None else rows
        if not self.is_v3:
            if _read_jsonl(self.meta / "tasks.jsonl") != rows:
                _atomic_write_jsonl(self.meta / "tasks.jsonl", rows)
            return

        import pyarrow as pa
        import pyarrow.parquet as pq

        path = self.meta / "tasks.parquet"
        task_rows = [{"task_index": int(row["task_index"]), "task": row["task"]} for row in rows]
        if path.exists():
            existing = pq.read_table(path)
            existing_core = existing.select(["task_index", "task"]).to_pylist()
            if existing_core == task_rows:
                return
            schema = existing.schema
            arrays = []
            for field in schema:
                if field.name == "task_index":
                    values = [row["task_index"] for row in task_rows]
                elif field.name == "task":
                    values = [row["task"] for row in task_rows]
                else:
                    old_values = existing[field.name].to_pylist()
                    values = old_values[: len(task_rows)] + [None] * max(
                        0, len(task_rows) - len(old_values)
                    )
                arrays.append(pa.array(values, type=field.type))
            table = pa.Table.from_arrays(arrays, schema=schema)
        else:
            table = pa.table(
                {
                    "task_index": pa.array(
                        [row["task_index"] for row in task_rows], type=pa.int64()
                    ),
                    "task": pa.array([row["task"] for row in task_rows], type=pa.string()),
                }
            )
        temporary = path.with_suffix(".parquet.tmp")
        pq.write_table(table, temporary)
        temporary.replace(path)

    def _shared_by_id(self) -> dict[str, dict[str, Any]]:
        return {str(row["task_id"]): row for row in self.shared_tasks}

    def _shared_by_key(self) -> dict[str, dict[str, Any]]:
        return {_task_key(row["task"]): row for row in self.shared_tasks}

    def _dataset_by_id(self) -> dict[str, dict[str, Any]]:
        return {str(row["task_id"]): row for row in self.dataset_tasks}

    def _dataset_by_key(self) -> dict[str, dict[str, Any]]:
        return {_task_key(row["task"]): row for row in self.dataset_tasks}

    def _task_by_index(self) -> dict[int, dict[str, Any]]:
        return {int(row["task_index"]): row for row in self.dataset_tasks}

    def _add_task_locked(self, value: Any, source: str = "human_new") -> dict[str, Any]:
        task = _clean_task(value)
        key = _task_key(task)
        existing = self._shared_by_key().get(key)
        if existing is not None:
            local = self._dataset_by_id().get(existing["task_id"])
            return dict(existing) | {"task_index": local["task_index"] if local else None}
        row = {
            "task_id": _new_task_id(),
            "task": task,
            "source": source,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.shared_tasks.append(row)
        self._persist_shared_tasks()
        return dict(row) | {"task_index": None}

    def _ensure_dataset_task_locked(self, shared_row: dict[str, Any]) -> dict[str, Any]:
        existing = self._dataset_by_id().get(str(shared_row["task_id"]))
        if existing is not None:
            return existing
        row = {
            "task_index": len(self.dataset_tasks),
            "task_id": shared_row["task_id"],
            "task": shared_row["task"],
            "source": "human_review",
            "created_at": shared_row.get("created_at", ""),
        }
        self.dataset_tasks.append(row)
        self._persist_dataset_tasks()
        return row

    def add_task(self, value: Any) -> dict[str, Any]:
        with self.lock:
            return self._add_task_locked(value)

    def tasks(self) -> list[dict[str, Any]]:
        local_ids = {str(row["task_id"]) for row in self.dataset_tasks}
        rows = list(self.dataset_tasks)
        rows.extend(
            dict(row, task_index=None)
            for row in self.shared_tasks
            if str(row["task_id"]) not in local_ids
        )
        return rows

    def video_path(self, index: int) -> Path:
        if index not in self.episodes:
            raise ValueError(f"Unknown episode {index}")
        template = self.info.get(
            "video_path",
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        )
        episode = self.episodes[index]
        video_key = "observation.images.ego_view"
        if self.is_v3:
            prefix = f"videos/{video_key}"
            format_args = {
                "episode_index": index,
                "episode_chunk": index // int(self.info.get("chunks_size", 1000)),
                "video_key": video_key,
                "chunk_index": int(episode[f"{prefix}/chunk_index"]),
                "file_index": int(episode[f"{prefix}/file_index"]),
            }
        else:
            format_args = {
                "episode_index": index,
                "episode_chunk": index // int(self.info.get("chunks_size", 1000)),
                "video_key": video_key,
            }
        path = self.root / template.format(**format_args)
        if not path.is_file():
            raise FileNotFoundError(f"Ego video not found: {path}")
        return path

    def _resolve_task_locked(self, body: dict[str, Any], add_to_dataset: bool) -> dict[str, Any]:
        shared_by_id = self._shared_by_id()
        shared_by_key = self._shared_by_key()
        task_id = str(body.get("task_id", "")).strip()
        shared = shared_by_id.get(task_id) if task_id else None
        if shared is None and isinstance(body.get("task"), str):
            task = _clean_task(body["task"])
            shared = shared_by_key.get(_task_key(task))
            if shared is None:
                shared = self._add_task_locked(task)
        if shared is None and body.get("task_index") is not None:
            try:
                local = self._task_by_index()[int(body["task_index"])]
                shared = shared_by_id.get(str(local["task_id"]))
            except (KeyError, TypeError, ValueError):
                shared = None
        if shared is None:
            raise ValueError("Choose an existing task or create a new task")
        local = self._dataset_by_id().get(str(shared["task_id"]))
        if local is None:
            if not add_to_dataset:
                raise ValueError(f"Task is not present in dataset: {shared['task']}")
            local = self._ensure_dataset_task_locked(shared)
        return local

    def _episode_task_locked(self, episode: dict[str, Any]) -> dict[str, Any] | None:
        task = self._task_from_source(episode, shared_by_id=self._shared_by_id())
        if task is not None:
            return self._dataset_by_key().get(_task_key(task))
        try:
            return self._task_by_index().get(int(episode["task_index"]))
        except (KeyError, TypeError, ValueError):
            return None

    def _review_for_response(self, review: dict[str, Any] | None) -> dict[str, Any] | None:
        if review is None:
            return None
        result = dict(review)
        task = self._resolve_task_locked(result, add_to_dataset=True)
        result["task_id"] = task["task_id"]
        result["task_index"] = task["task_index"]
        result["task"] = task["task"]
        return result

    def rows(self) -> list[dict[str, Any]]:
        reviews = _indexed_rows(self.review_path)
        with self.lock:
            result = []
            for index, episode in sorted(self.episodes.items()):
                task = self._episode_task_locked(episode)
                review = self._review_for_response(reviews.get(index))
                result.append(
                    {
                        "episode_index": index,
                        "source_episode_index": episode.get("source_episode_index", index),
                        "duration_seconds": episode["length"] / self.fps,
                        "original_task": task["task"] if task else "",
                        "task": task["task"] if task else "",
                        "task_id": task["task_id"] if task else None,
                        "task_index": task["task_index"] if task else None,
                        "review_status": episode.get("review_status")
                        or (review or {}).get("review_status", "pending"),
                        "review": review,
                    }
                )
            return result

    def save_review(self, index: int, body: dict[str, Any]) -> dict[str, Any]:
        if index not in self.episodes:
            raise ValueError(f"Unknown episode {index}")
        status = body.get("review_status", "reviewed")
        if status not in {"reviewed", "needs_attention", "discarded"}:
            raise ValueError("Invalid review_status")
        with self.lock:
            self._sync_existing_task_indices_locked()
            task = self._resolve_task_locked(body, add_to_dataset=True)
            row = {
                "episode_index": index,
                "source_episode_index": self.episodes[index].get("source_episode_index", index),
                "task_id": task["task_id"],
                "task_index": task["task_index"],
                "task": task["task"],
                "review_status": status,
                "source": "human_review",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            reviews = _indexed_rows(self.review_path)
            reviews[index] = row
            self._set_episode_label_locked(index, task, status)
            self._persist_metadata_locked(reviews)
            return row

    def apply_reviewed(self) -> dict[str, Any]:
        reviews = _indexed_rows(self.review_path)
        missing = [
            index
            for index in self.episodes
            if reviews.get(index, {}).get("review_status") not in {"reviewed", "discarded"}
        ]
        if missing:
            raise ValueError(f"Unreviewed episodes remain: {missing}")

        with self.lock:
            self._sync_existing_task_indices_locked()
            for index, review in sorted(reviews.items()):
                if index not in self.episodes:
                    raise ValueError(f"Review contains unknown episode {index}")
                task = self._resolve_task_locked(review, add_to_dataset=True)
                reviews[index] = {
                    **review,
                    "task_id": task["task_id"],
                    "task_index": task["task_index"],
                    "task": task["task"],
                }
                self._set_episode_label_locked(index, task, review["review_status"])
            self._persist_metadata_locked(reviews)
        return {"episodes": len(self.episodes), "tasks": len(self.dataset_tasks)}

    def _data_path(self, index: int) -> Path:
        episode = self.episodes[index]
        format_args = {
            "episode_index": index,
            "episode_chunk": index // int(self.info.get("chunks_size", 1000)),
        }
        if self.is_v3:
            format_args.update(
                {
                    "chunk_index": int(episode["data/chunk_index"]),
                    "file_index": int(episode["data/file_index"]),
                }
            )
        return self.root / self.info["data_path"].format(**format_args)

    def _write_parquet_task_index(self, index: int, task_index: int) -> None:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        path = self._data_path(index)
        table = pq.read_table(path)
        try:
            field = table.schema.field("task_index")
        except KeyError as exc:
            raise ValueError(f"Parquet has no task_index column: {path}") from exc
        episode_mask = pc.equal(table["episode_index"], index)
        matching_rows = pc.sum(episode_mask).as_py()
        if matching_rows != int(self.episodes[index]["length"]):
            raise ValueError(f"Episode {index}: parquet row count does not match metadata: {path}")
        values = pc.if_else(
            episode_mask, pa.scalar(task_index, type=field.type), table["task_index"]
        )
        table = table.set_column(table.schema.get_field_index("task_index"), field, values)
        temporary = path.with_suffix(".parquet.tmp")
        pq.write_table(table, temporary)
        temporary.replace(path)

    def _sync_existing_task_indices_locked(self) -> None:
        if self._task_indices_synced:
            return
        import pyarrow.parquet as pq

        updates: list[tuple[int, int]] = []
        for index, episode in sorted(self.episodes.items()):
            task = self._episode_task_locked(episode)
            if task is None:
                continue
            expected = int(task["task_index"])
            values = pq.read_table(
                self._data_path(index),
                columns=["task_index"],
                filters=[("episode_index", "=", index)],
            )["task_index"]
            if any(int(value) != expected for value in values.to_pylist()):
                updates.append((index, expected))
            episode["task_index"] = expected
        for index, task_index in updates:
            self._write_parquet_task_index(index, task_index)
        self._task_indices_synced = True

    @staticmethod
    def _constant_stats(length: int, value: int) -> dict[str, list[float]]:
        return {
            key: [float(value)] for key in ("min", "max", "mean", "q01", "q10", "q50", "q90", "q99")
        } | {"std": [0.0], "count": [float(length)]}

    def _persist_v3_episode_metadata_locked(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        stats_names = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
        for path in self.v3_episode_metadata_paths:
            table = pq.read_table(path)
            episode_indices = [int(value) for value in table["episode_index"].to_pylist()]
            updates: dict[str, list[Any]] = {}
            if "tasks" in table.column_names:
                values = table["tasks"].to_pylist()
                for position, index in enumerate(episode_indices):
                    task = self._episode_task_locked(self.episodes[index])
                    if task is not None:
                        values[position] = [task["task"]]
                updates["tasks"] = values
            for statistic in stats_names:
                column = f"stats/task_index/{statistic}"
                if column not in table.column_names:
                    continue
                values = table[column].to_pylist()
                for position, index in enumerate(episode_indices):
                    episode = self.episodes[index]
                    task = self._episode_task_locked(episode)
                    if task is None:
                        continue
                    value: int | float = (
                        int(episode["length"])
                        if statistic == "count"
                        else 0.0
                        if statistic == "std"
                        else float(task["task_index"])
                    )
                    values[position] = [value]
                updates[column] = values
            for column, values in updates.items():
                field = table.schema.field(column)
                table = table.set_column(
                    table.schema.get_field_index(column), field, pa.array(values, type=field.type)
                )
            temporary = path.with_suffix(".parquet.tmp")
            pq.write_table(table, temporary)
            temporary.replace(path)

    def _set_episode_label_locked(self, index: int, task: dict[str, Any], status: str) -> None:
        self._write_parquet_task_index(index, int(task["task_index"]))
        episode = self.episodes[index]
        episode["tasks"] = [task["task"]]
        episode["task_index"] = int(task["task_index"])
        episode["review_status"] = status
        episode.pop("task_class", None)
        if status == "discarded":
            episode["outcome"] = "discard"
        elif episode.get("outcome") in {"discard", "discarded"}:
            episode["outcome"] = "unreviewed"

    def _persist_metadata_locked(self, reviews: dict[int, dict[str, Any]]) -> None:
        outcomes = _indexed_rows(self.meta / "episode_outcomes.jsonl")
        for index, episode in self.episodes.items():
            task = self._episode_task_locked(episode)
            if task is None:
                continue
            outcome = outcomes.get(index)
            if outcome is None:
                outcome = {
                    "episode_index": index,
                    "source_episode_index": episode.get("source_episode_index", index),
                    "length": episode.get("length", 0),
                }
                outcomes[index] = outcome
            outcome["task"] = task["task"]
            outcome["task_index"] = int(task["task_index"])
            outcome["review_status"] = episode.get("review_status", "pending")
            outcome["outcome"] = episode.get("outcome", outcome.get("outcome", "unreviewed"))

        episodes_stats_path = self.meta / "episodes_stats.jsonl"
        episode_stats = _read_jsonl(episodes_stats_path)
        if not self.is_v3:
            for stats_row in episode_stats:
                episode_index = int(stats_row["episode_index"])
                episode = self.episodes.get(episode_index)
                task = self._episode_task_locked(episode) if episode else None
                if task is not None:
                    stats_row.setdefault("stats", {})["task_index"] = self._constant_stats(
                        int(episode["length"]), int(task["task_index"])
                    )

        stats_path = self.meta / "stats.json"
        if stats_path.exists():
            import numpy as np

            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            values = [
                int(task["task_index"])
                for episode in self.episodes.values()
                for task in [self._episode_task_locked(episode)]
                if task is not None
                for _ in range(int(episode["length"]))
            ]
            if values:
                values_array = np.asarray(values, dtype=float)
                stats["task_index"] = {
                    "min": [float(values_array.min())],
                    "max": [float(values_array.max())],
                    "mean": [float(values_array.mean())],
                    "std": [float(values_array.std())],
                    "count": [float(values_array.size)],
                    "q01": [float(np.quantile(values_array, 0.01))],
                    "q10": [float(np.quantile(values_array, 0.10))],
                    "q50": [float(np.quantile(values_array, 0.50))],
                    "q90": [float(np.quantile(values_array, 0.90))],
                    "q99": [float(np.quantile(values_array, 0.99))],
                }
                stats_path.write_text(
                    json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )

        self._persist_dataset_tasks()
        if self.is_v3:
            self._persist_v3_episode_metadata_locked()
            self.info["discarded_episode_indices"] = sorted(
                index
                for index, episode in self.episodes.items()
                if episode.get("outcome") in {"discard", "discarded"}
            )
        else:
            _atomic_write_jsonl(self.meta / "episodes.jsonl", list(self.episodes.values()))
        _atomic_write_jsonl(self.meta / "episode_outcomes.jsonl", list(outcomes.values()))
        _atomic_write_jsonl(self.review_path, [reviews[i] for i in sorted(reviews)])
        if episode_stats and not self.is_v3:
            _atomic_write_jsonl(episodes_stats_path, episode_stats)
        self.info["total_tasks"] = len(self.dataset_tasks)
        (self.meta / "info.json").write_text(
            json.dumps(self.info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


class TaskHandler(AnnotationHandler):
    def do_GET(self) -> None:
        try:
            if self.path in {"/", "/index.html", "/app.js", "/styles.css"}:
                self._serve_file(ASSETS / ("index.html" if self.path == "/" else self.path[1:]))
            elif self.path == "/api/episodes":
                self._json(
                    200, {"episodes": self.server.store.rows(), "tasks": self.server.store.tasks()}
                )
            elif self.path == "/api/tasks":
                self._json(200, {"tasks": self.server.store.tasks()})
            elif match := MEDIA.fullmatch(self.path):
                self._serve_video(self.server.store.video_path(int(match[1])))
            else:
                self._error(404, "Not found")
        except (ValueError, OSError, KeyError) as exc:
            self._error(400, str(exc))

    def do_POST(self) -> None:
        if self.path != "/api/tasks":
            self._error(404, "Not found")
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            if not isinstance(body, dict):
                raise ValueError("Expected JSON object")
            self._json(200, self.server.store.add_task(body.get("task")))
        except (ValueError, OSError) as exc:
            self._error(400, str(exc))

    def do_PUT(self) -> None:
        match = EPISODE.fullmatch(self.path)
        if not match or match[2] != "review":
            self._error(404, "Not found")
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            if not isinstance(body, dict):
                raise ValueError("Expected JSON object")
            self._json(200, self.server.store.save_review(int(match[1]), body))
        except (ValueError, OSError) as exc:
            self._error(400, str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--apply-reviewed", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    store = TaskStore(args.dataset_path)
    if args.apply_reviewed:
        print(json.dumps(store.apply_reviewed(), ensure_ascii=False), flush=True)
        return
    server = ThreadingHTTPServer((args.host, args.port), TaskHandler)
    server.store = store
    print(f"Task labeler: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

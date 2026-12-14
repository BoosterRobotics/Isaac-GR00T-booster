from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import sys


SCRIPT_PATH = Path(__file__).parents[2] / "scripts" / "merge_checkpoint_comparison_shards.py"
SPEC = importlib.util.spec_from_file_location("merge_checkpoint_comparison_shards", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_shard(shard: Path, shard_index: int, episode: int, count: int, mse: float) -> None:
    shard.mkdir(parents=True)
    aggregate_rows = [
        {
            "model": "checkpoint-1",
            "dataset": "ALL",
            "action_key": "ALL",
            "count": count,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": mse / 2,
        }
    ]
    dimension_rows = [
        {
            "model": "checkpoint-1",
            "dataset": "bones_seed",
            "action_key": "motion_joint_pos",
            "dimension": 0,
            "dimension_name": "motion_joint_pos.0",
            "count": count,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": mse / 2,
        }
    ]
    horizon_rows = [
        {
            "model": "checkpoint-1",
            "dataset": "bones_seed",
            "action_key": "motion_joint_pos",
            "horizon_step": 0,
            "time_offset_seconds": 0.0,
            "count": count,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": mse / 2,
        }
    ]
    episode_rows = [
        {
            "model": "checkpoint-1",
            "dataset": "bones_seed",
            "episode": episode,
            "frames": 1,
            "action_dimensions": 1,
            "count": 1,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": mse / 2,
            "mean_inference_seconds": 0.1,
        }
    ]
    episode_field_rows = [
        {
            "model": "checkpoint-1",
            "dataset": "bones_seed",
            "episode": episode,
            "action_key": "motion_joint_pos",
            "frames": 1,
            "dimensions": 1,
            "count": 1,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "mae": mse / 2,
        }
    ]
    _write_csv(shard / "aggregate_metrics.csv", aggregate_rows)
    _write_csv(shard / "dimension_metrics.csv", dimension_rows)
    _write_csv(shard / "horizon_metrics.csv", horizon_rows)
    _write_csv(shard / "episode_metrics.csv", episode_rows)
    _write_csv(shard / "episode_field_metrics.csv", episode_field_rows)
    (shard / "trajectory_selection.json").write_text(
        json.dumps(
            {
                "bones_seed": {
                    "mode": "random_sample",
                    "count": 1,
                    "selected_count": 2,
                    "seed": 42,
                    "shard_count": 2,
                    "shard_index": shard_index,
                    "ids": [episode],
                }
            }
        )
    )
    (shard / "summary.json").write_text(
        json.dumps(
            {
                "protocol": {
                    "trajectory_shard_count": 2,
                    "trajectory_shard_index": shard_index,
                },
                "models": {"checkpoint-1": "/checkpoint-1"},
                "datasets": {"bones_seed": "/bones_seed"},
                "runtime": {"checkpoint-1": {"load_seconds": 1}},
            }
        )
    )


def test_merge_all_weights_metrics_and_validates_shards(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-1"
    _write_shard(checkpoint / "shard-0", shard_index=0, episode=10, count=1, mse=1.0)
    _write_shard(checkpoint / "shard-1", shard_index=1, episode=20, count=3, mse=9.0)

    summary = MODULE.merge_all(tmp_path, expected_shards=2)

    metrics = summary["checkpoints"]["checkpoint-1"]["overall_metrics"]["checkpoint-1"]
    assert metrics["count"] == 4
    assert metrics["mse"] == 7.0
    assert metrics["rmse"] == math.sqrt(7.0)
    assert metrics["mae"] == 3.5
    selection = json.loads((checkpoint / "trajectory_selection.json").read_text())
    assert selection["bones_seed"]["ids"] == [10, 20]
    assert len(list(csv.DictReader((checkpoint / "episode_metrics.csv").open()))) == 2

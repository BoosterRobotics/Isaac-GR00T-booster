# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from argparse import Namespace
import json
from pathlib import Path
import sys

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.types import ModalityConfig
import numpy as np
import pandas as pd


SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import add_t2_root_position_sidecar as sidecar  # noqa: E402


def _stats(dimension: int) -> dict[str, list[float]]:
    return {
        "mean": [0.0] * dimension,
        "std": [1.0] * dimension,
        "min": [-1.0] * dimension,
        "max": [1.0] * dimension,
        "q01": [-1.0] * dimension,
        "q99": [1.0] * dimension,
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def _build_original_dataset(root: Path) -> tuple[Path, list[Path]]:
    episode_length = 40
    info = {
        "codebase_version": "v2.1",
        "robot_type": "booster_t2_motion_command",
        "total_episodes": 3,
        "total_frames": 3 * episode_length,
        "total_tasks": 1,
        "chunks_size": 2,
        "fps": 50,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [105]},
            "action": {"dtype": "float32", "shape": [68]},
        },
    }
    modality = {
        "state": {
            "root_orientation_6d": {
                "start": 99,
                "end": 105,
                "original_key": "observation.state",
            }
        },
        "action": {
            "motion_root_orientation_6d": {
                "start": 62,
                "end": 68,
                "original_key": "action",
            }
        },
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    stats = {
        "observation.state": _stats(105),
        "action": _stats(68),
        "__fingerprints__": {},
    }
    _write_json(root / "meta/info.json", info)
    _write_json(root / "meta/modality.json", modality)
    _write_json(root / "meta/stats.json", stats)
    (root / "meta/tasks.jsonl").write_text('{"task_index": 0, "task": "walk"}\n')

    episodes = []
    parquet_paths = []
    for episode_index in range(3):
        start = episode_index * episode_length
        episodes.append(
            {
                "episode_index": episode_index,
                "length": episode_length,
                "motion_relpath": "motion.npz",
                "source_frame_start": start,
                "source_frame_end_exclusive": start + episode_length,
                "tasks": ["walk"],
            }
        )
        path = (
            root
            / "data"
            / f"chunk-{episode_index // 2:03d}"
            / f"episode_{episode_index:06d}.parquet"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "observation.state": [np.zeros(105, dtype=np.float32)] * episode_length,
                "action": [np.zeros(68, dtype=np.float32)] * episode_length,
                "task_index": np.zeros(episode_length, dtype=np.int64),
            }
        ).to_parquet(path, index=False)
        parquet_paths.append(path)
    (root / "meta/episodes.jsonl").write_text(
        "".join(json.dumps(episode) + "\n" for episode in episodes)
    )
    return root, parquet_paths


def test_sidecar_upgrade_preserves_parquet_and_loads_chunk_offsets(tmp_path, monkeypatch):
    dataset, parquet_paths = _build_original_dataset(tmp_path / "dataset")
    original_parquet = {path: path.read_bytes() for path in parquet_paths}
    motion_root = tmp_path / "motions"
    motion_root.mkdir()
    positions = np.zeros((120, 1, 3), dtype=np.float32)
    positions[:, 0, 0] = np.arange(120, dtype=np.float32)
    quaternions = np.zeros((120, 1, 4), dtype=np.float32)
    quaternions[:, 0, 0] = 1.0
    np.savez(
        motion_root / "motion.npz",
        body_names=np.asarray(["trunk"]),
        body_pos_w=positions,
        body_quat_w=quaternions,
    )
    monkeypatch.setattr(sidecar, "CHUNK_SIZE", 2)

    sidecar.upgrade(
        Namespace(
            dataset=dataset,
            motion_root=motion_root,
            stats_anchor_stride=1,
            replace_incomplete=False,
        )
    )

    assert all(path.read_bytes() == original_parquet[path] for path in parquet_paths)
    assert np.load(dataset / "root_position/chunk-000.npy", mmap_mode="r").shape == (80, 3)
    assert np.load(dataset / "root_position/chunk-001.npy", mmap_mode="r").shape == (40, 3)
    info = json.loads((dataset / "meta/info.json").read_text())
    modality = json.loads((dataset / "meta/modality.json").read_text())
    assert info["features"]["action"]["shape"] == [68]
    assert info["features"]["observation.state"]["shape"] == [105]
    assert info["features"]["root.position"]["shape"] == [3]
    assert modality["action"]["motion_root_position"]["original_key"] == "root.position"

    loader = LeRobotEpisodeLoader(
        dataset,
        modality_configs={
            "state": ModalityConfig(delta_indices=[0], modality_keys=["root_orientation_6d"]),
            "action": ModalityConfig(delta_indices=[0], modality_keys=["motion_root_position"]),
            "language": ModalityConfig(
                delta_indices=[0], modality_keys=["annotation.human.task_description"]
            ),
        },
    )
    episode = loader[2]
    np.testing.assert_allclose(
        np.stack(episode["action.motion_root_position"]),
        np.stack((np.arange(40, dtype=np.float32), np.zeros(40), np.zeros(40)), axis=1),
    )

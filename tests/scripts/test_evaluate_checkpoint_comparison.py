from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


SCRIPT_PATH = Path(__file__).parents[2] / "scripts" / "evaluate_checkpoint_comparison.py"
SPEC = importlib.util.spec_from_file_location("evaluate_checkpoint_comparison", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _observation(value: float) -> dict:
    return {
        "state": {"joint_pos": np.asarray([[[value]]], dtype=np.float32)},
        "language": {"task": [[f"task-{value}"]]},
    }


class _AdaptiveFakePolicy:
    def __init__(self, maximum_batch_size: int) -> None:
        self.maximum_batch_size = maximum_batch_size
        self.batch_sizes = []

    def get_action(self, observation):
        values = observation["state"]["joint_pos"][:, 0, 0]
        batch_size = len(values)
        self.batch_sizes.append(batch_size)
        if batch_size > self.maximum_batch_size:
            raise RuntimeError("CUDA out of memory")
        action = np.repeat(values[:, None, None], repeats=10, axis=1).astype(np.float32)
        return {"motion_joint_pos": action}, {}


class _FakeLoader:
    def __init__(self) -> None:
        self.modality_configs = {
            "state": SimpleNamespace(modality_keys=["joint_pos"]),
            "action": SimpleNamespace(modality_keys=["motion_joint_pos"]),
            "language": SimpleNamespace(modality_keys=["annotation.task"]),
        }
        self.trajectories = {0: list(range(25)), 1: list(range(15))}

    def __getitem__(self, trajectory_id: int):
        return self.trajectories[trajectory_id]


def test_concatenate_observations_preserves_batch_order() -> None:
    combined = MODULE.concatenate_observations([_observation(1.0), _observation(2.0)])

    np.testing.assert_array_equal(combined["state"]["joint_pos"][:, 0, 0], np.asarray([1.0, 2.0]))
    assert combined["language"]["task"] == [["task-1.0"], ["task-2.0"]]


def test_trajectory_sample_is_reproducible_and_unique() -> None:
    first = MODULE.select_trajectory_ids(
        100,
        all_trajectories=False,
        sample_size=12,
        traj_ids=[0, 1, 2],
        seed=20260811,
    )
    second = MODULE.select_trajectory_ids(
        100,
        all_trajectories=False,
        sample_size=12,
        traj_ids=[0, 1, 2],
        seed=20260811,
    )

    assert first == second
    assert len(first) == 12
    assert first == sorted(set(first))
    assert all(0 <= trajectory_id < 100 for trajectory_id in first)


def test_trajectory_shards_are_disjoint_and_cover_selection() -> None:
    selected = list(range(17))
    shards = [
        MODULE.shard_trajectory_ids(selected, shard_count=3, shard_index=index)
        for index in range(3)
    ]

    assert sorted(trajectory_id for shard in shards for trajectory_id in shard) == selected
    assert not (set(shards[0]) & set(shards[1]))
    assert not (set(shards[0]) & set(shards[2]))
    assert not (set(shards[1]) & set(shards[2]))


def test_inference_batch_halves_on_oom_and_preserves_outputs() -> None:
    policy = _AdaptiveFakePolicy(maximum_batch_size=2)
    observations = [_observation(float(index)) for index in range(5)]

    actions, inference_times, effective_batch_size = MODULE.infer_observation_batch(
        policy,
        observations,
        ["motion_joint_pos"],
        preferred_batch_size=16,
    )

    assert policy.batch_sizes == [5, 2, 2, 1]
    assert effective_batch_size == 2
    assert len(inference_times) == 5
    assert [action["motion_joint_pos"][0, 0] for action in actions] == [0, 1, 2, 3, 4]


def test_trajectory_batch_uses_ground_truth_observations_at_fixed_stride(monkeypatch) -> None:
    loader = _FakeLoader()
    policy = _AdaptiveFakePolicy(maximum_batch_size=16)

    def fake_prepare(
        trajectory,
        step,
        modality_configs,
        embodiment_tag,
        passed_loader,
        *,
        allow_padding,
    ):
        del modality_configs, embodiment_tag
        assert passed_loader is loader
        assert allow_padding is True
        trajectory_id = 0 if len(trajectory) == 25 else 1
        return _observation(float(trajectory_id * 100 + step))

    monkeypatch.setattr(MODULE, "prepare_observation_data", fake_prepare)
    results, effective_batch_size = MODULE.run_trajectory_batch(
        policy,
        loader,
        [0, 1],
        object(),
        steps=sys.maxsize,
        execution_horizon=10,
        preferred_batch_size=16,
        data_prep_workers=4,
    )

    assert effective_batch_size == 16
    assert policy.batch_sizes == [2, 2, 1]
    first_prediction = results[0][2][:, 0]
    second_prediction = results[1][2][:, 0]
    np.testing.assert_array_equal(
        first_prediction,
        np.asarray([0] * 10 + [10] * 10 + [20] * 5, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        second_prediction,
        np.asarray([100] * 10 + [110] * 5, dtype=np.float32),
    )

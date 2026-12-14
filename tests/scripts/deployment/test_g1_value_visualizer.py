from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parents[3] / "scripts" / "deployment" / "g1_value_visualizer.py"
SPEC = spec_from_file_location("g1_value_visualizer", SCRIPT)
MODULE = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_resolve_checkpoint_uses_highest_numeric_step(tmp_path):
    for name in ("checkpoint-2", "checkpoint-10"):
        path = tmp_path / name
        path.mkdir()
        (path / "config.json").write_text("{}")

    assert MODULE.resolve_checkpoint(tmp_path).name == "checkpoint-10"


def test_intervention_segments_are_half_open():
    values = np.array([0, 1, 1, 0, 1, 0])

    assert MODULE._intervention_segments(values, fps=2.0) == [
        {"start_seconds": 0.5, "end_seconds": 1.5},
        {"start_seconds": 2.0, "end_seconds": 2.5},
    ]


def test_select_episodes_respects_d1_and_intervention_cells():
    episodes = []
    interventions = {}
    for batch_start, batch_end in ((0, 7), (101, 108), (160, 167)):
        for episode_index in range(batch_start, batch_end + 1):
            outcome = "success" if episode_index % 2 == 0 else "failure"
            episodes.append({"episode_index": episode_index, "outcome": outcome})
            if episode_index >= 101:
                interventions[episode_index] = episode_index % 4 < 2

    selected, availability = MODULE.select_episodes(episodes, interventions, limit=3)

    assert len(selected) == sum(row["selected"] for row in availability)
    assert all(row["intervention"] is None for row in availability if row["batch_id"] == "D1")
    assert all(row["selected"] <= 3 for row in availability)
    assert {row["batch_id"] for row in availability} == {"D1", "D2", "D3"}


def test_anchor_indices_adds_final_training_anchor():
    assert MODULE._anchor_indices(120) == [0, 40, 80]
    assert MODULE._anchor_indices(121) == [0, 40, 80, 81]
    assert MODULE._anchor_indices(39) == []


def test_value_indices_follow_realtime_replan_and_include_training_anchors():
    assert MODULE._value_indices(120, 10) == list(range(0, 81, 10))
    assert MODULE._value_indices(121, 10) == list(range(0, 82, 10)) + [81]
    assert MODULE._value_indices(121, 15) == [0, 15, 30, 40, 45, 60, 75, 80, 81]
    assert MODULE._value_indices(39, 10) == []


def test_value_indices_reject_invalid_replan_interval():
    for interval in (0, MODULE.ACTION_HORIZON + 1):
        try:
            MODULE._value_indices(120, interval)
        except ValueError:
            pass
        else:
            raise AssertionError(f"interval {interval} should be rejected")


def test_dense_chunk_returns_use_every_valid_frame_start():
    returns = MODULE._dense_chunk_returns(
        [1.0, 2.0, 3.0, 4.0],
        [],
        outcome="success",
        action_horizon=2,
        gamma=0.5,
        terminal_rewards={"success": 100.0, "failure": -100.0},
        takeover_reward=-50.0,
    )

    np.testing.assert_allclose(returns, [53.25, 54.25, 103.5])


def test_dense_chunk_returns_preserve_full_takeover_penalty():
    returns = MODULE._dense_chunk_returns(
        [1.0, -249.0, 1.0],
        [1],
        outcome="failure",
        action_horizon=2,
        gamma=0.5,
        terminal_rewards={"success": 500.0, "failure": -500.0},
        takeover_reward=-250.0,
    )

    np.testing.assert_allclose(returns, [-623.5, -749.0])

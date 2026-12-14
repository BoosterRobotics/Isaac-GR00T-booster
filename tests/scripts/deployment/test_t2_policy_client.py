# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
from scripts.deployment.t2_policy_client import MsgSerializer


def test_policy_wire_serializer_round_trips_numeric_arrays() -> None:
    payload = {
        "observation": {
            "state": {"joint_pos": np.arange(31, dtype=np.float32).reshape(1, 1, 31)},
            "language": {"annotation.human.task_description": [["walk"]]},
        }
    }
    decoded = MsgSerializer.from_bytes(MsgSerializer.to_bytes(payload))
    np.testing.assert_array_equal(
        decoded["observation"]["state"]["joint_pos"],
        payload["observation"]["state"]["joint_pos"],
    )


def test_policy_wire_serializer_rejects_object_arrays() -> None:
    payload = np.asarray(["unsafe"], dtype=object)
    try:
        MsgSerializer.to_bytes(payload)
    except TypeError as error:
        assert "object-dtype" in str(error)
    else:  # pragma: no cover - assertion clarity
        raise AssertionError("object-dtype arrays must be rejected")

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import onnx
from onnx import TensorProto, helper
import pytest
from scripts.deployment.t2_eqd_native_trt import (
    _configure_trt_profile_shape,
    inspect_t2_eqd_onnx_io,
)


def _write_eqd(path: Path, state_dim: int = 990) -> None:
    graph = helper.make_graph(
        [
            helper.make_node("Slice", ["motion_cmd", "starts", "ends", "axes"], ["output"]),
        ],
        "eqd",
        [
            helper.make_tensor_value_info("motion_cmd", TensorProto.FLOAT, ["batch", 680]),
            helper.make_tensor_value_info("robot_state", TensorProto.FLOAT, ["batch", state_dim]),
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 31])],
        initializer=[
            helper.make_tensor("starts", TensorProto.INT64, [1], [0]),
            helper.make_tensor("ends", TensorProto.INT64, [1], [31]),
            helper.make_tensor("axes", TensorProto.INT64, [1], [1]),
        ],
    )
    onnx.save(helper.make_model(graph), path)


def test_inspect_t2_eqd_onnx_io_resolves_dynamic_batch(tmp_path: Path) -> None:
    path = tmp_path / "controller.onnx"
    _write_eqd(path)
    inputs, outputs = inspect_t2_eqd_onnx_io(path)
    assert inputs == {"motion_cmd": (1, 680), "robot_state": (1, 990)}
    assert outputs == {"output": (1, 31)}


def test_inspect_t2_eqd_onnx_io_rejects_wrong_state_dim(tmp_path: Path) -> None:
    path = tmp_path / "controller.onnx"
    _write_eqd(path, state_dim=989)
    with pytest.raises(ValueError, match="Unexpected T2 EQD ONNX inputs"):
        inspect_t2_eqd_onnx_io(path)


def test_tensorrt_10_13_none_profile_result_is_success() -> None:
    class Profile:
        def set_shape(self, name, minimum, optimum, maximum):
            self.value = (minimum, optimum, maximum)
            return None

        def get_shape(self, name):
            return self.value

    _configure_trt_profile_shape(Profile(), "motion_cmd", (1, 680))

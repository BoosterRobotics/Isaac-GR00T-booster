from pathlib import Path

import onnx
from onnx import TensorProto, helper
from scripts.deployment.export_t2_motion_token_decoder import export_decoder


def test_export_t2_decoder_replaces_quantizer_boundary(tmp_path: Path) -> None:
    motion = helper.make_tensor_value_info("motion_cmd", TensorProto.FLOAT, ["batch", 680])
    state = helper.make_tensor_value_info("robot_state", TensorProto.FLOAT, ["batch", 990])
    token = helper.make_tensor_value_info(
        "/quantizer/Add_1_output_0", TensorProto.FLOAT, ["batch", 64]
    )
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 31])
    weight = helper.make_tensor("weight", TensorProto.FLOAT, [31, 1054], [0.0] * (31 * 1054))
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [31], [0.0] * 31)
    nodes = [
        helper.make_node("Identity", ["motion_cmd"], [token.name], name="/quantizer/Identity"),
        helper.make_node("Concat", [token.name, "robot_state"], ["joined"], axis=1),
        helper.make_node(
            "Gemm", ["joined", "weight", "bias"], ["output"], name="/dyn_decoder/Gemm"
        ),
    ]
    source = tmp_path / "source.onnx"
    onnx.save(
        helper.make_model(
            helper.make_graph(
                nodes, "source", [motion, state], [output], [weight, bias], value_info=[token]
            )
        ),
        source,
    )
    destination = tmp_path / "decoder.onnx"
    exported = export_decoder(source, destination)
    model = onnx.load(exported)
    assert {item.name for item in model.graph.input} == {"motion_token", "robot_state"}
    assert [item.name for item in model.graph.output] == ["output"]
    assert [node.op_type for node in model.graph.node] == ["Concat", "Gemm"]

#!/usr/bin/env python3
"""Extract the T2 dynamic decoder from an EQDS ONNX graph.

The exported model accepts the GR00T/T2 64D motion token directly.  It keeps
the original T2 decoder weights and robot-state contract, while removing the
motion-command encoder and quantizer from the executable graph.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import StringStringEntryProto, TensorProto, helper


TOKEN_DIM = 64
ROBOT_STATE_DIM = 990
ACTION_DIM = 31


def _shape(value_info: onnx.ValueInfoProto) -> list[int | str]:
    return [dim.dim_value or dim.dim_param for dim in value_info.type.tensor_type.shape.dim]


def export_decoder(source: str | Path, destination: str | Path) -> Path:
    source_path = Path(source).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    model = onnx.load(str(source_path), load_external_data=False)
    output_names = {value.name for value in model.graph.output}
    if "output" not in output_names:
        raise ValueError("source ONNX must expose an 'output' tensor")
    state_input = next((v for v in model.graph.input if v.name == "robot_state"), None)
    if state_input is None or _shape(state_input)[-1] != ROBOT_STATE_DIM:
        raise ValueError("source ONNX must have robot_state[..., 990] input")

    # Walk backwards from action output. This retains Concat and dyn_decoder,
    # plus their weight initializers, but excludes the old command encoder and
    # quantizer. The internal quantizer output is replaced with a public input.
    # The source Concat identifies the boundary between the quantizer and the
    # decoder. Do not walk through that boundary when collecting nodes.
    source_concat = next(
        (n for n in model.graph.node if n.op_type == "Concat" and "robot_state" in n.input), None
    )
    if source_concat is None:
        raise ValueError("could not identify the T2 token + robot_state Concat node")
    internal_token = next((name for name in source_concat.input if "quantizer" in name), None)
    if internal_token is None:
        raise ValueError("Concat does not consume the quantizer token")

    needed = {"output"}
    kept_reversed: list[onnx.NodeProto] = []
    for node in reversed(model.graph.node):
        if any(name in needed for name in node.output):
            kept_reversed.append(node)
            needed.update(name for name in node.input if name and name != internal_token)
    kept_nodes = list(reversed(kept_reversed))
    concat_nodes = [n for n in kept_nodes if n.op_type == "Concat" and "robot_state" in n.input]
    if len(concat_nodes) != 1:
        raise ValueError("could not identify the T2 token + robot_state Concat node")
    concat = concat_nodes[0]
    token_position = next(
        (i for i, name in enumerate(concat.input) if name == internal_token), None
    )
    if token_position is None:
        raise ValueError("decoder Concat boundary changed while extracting graph")
    concat.input[token_position] = "motion_token"

    token_info = helper.make_tensor_value_info(
        "motion_token", TensorProto.FLOAT, ["batch", TOKEN_DIM]
    )
    state_info = helper.make_tensor_value_info(
        "robot_state", TensorProto.FLOAT, ["batch", ROBOT_STATE_DIM]
    )
    action_info = next(value for value in model.graph.output if value.name == "output")
    action_info.type.tensor_type.shape.dim[0].dim_param = "batch"
    action_info.type.tensor_type.shape.dim[1].dim_value = ACTION_DIM

    used_initializers = {name for node in kept_nodes for name in node.input}
    initializers = [item for item in model.graph.initializer if item.name in used_initializers]
    graph = helper.make_graph(
        kept_nodes,
        "t2_motion_token_decoder",
        [token_info, state_info],
        [action_info],
        initializer=initializers,
    )
    graph.doc_string = (
        "T2 decoder extracted from EQDS ONNX: motion_token[64] + robot_state[990] -> output[31]."
    )
    exported = helper.make_model(
        graph, producer_name="isaac-gr00t", opset_imports=model.opset_import
    )
    exported.metadata_props.extend(
        [
            StringStringEntryProto(key="source_model", value=str(source_path)),
            StringStringEntryProto(key="motion_token_dim", value=str(TOKEN_DIM)),
            StringStringEntryProto(key="robot_state_dim", value=str(ROBOT_STATE_DIM)),
            StringStringEntryProto(key="action_dim", value=str(ACTION_DIM)),
            StringStringEntryProto(key="removed_internal_input", value=internal_token),
        ]
    )
    onnx.checker.check_model(exported)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(exported, str(destination_path))
    return destination_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="full T2 EQDS ONNX")
    parser.add_argument("--output", required=True, help="motion-token decoder ONNX")
    args = parser.parse_args()
    path = export_decoder(args.source, args.output)
    print(f"[T2 decoder] wrote {path}")
    print("  inputs: motion_token[batch,64], robot_state[batch,990]")
    print("  outputs: output[batch,31]")


if __name__ == "__main__":
    main()

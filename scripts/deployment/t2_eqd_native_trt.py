#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Native TensorRT 10 runner for the fixed-shape Booster T2 EQD ONNX."""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
import re
from typing import Any

import numpy as np
import onnx


MOTION_COMMAND_DIM = 680
ROBOT_STATE_DIM = 990
ACTION_DIM = 31


@dataclass(frozen=True)
class InferenceTensorSpec:
    name: str
    shape: list[int]


def _configure_trt_profile_shape(profile: Any, name: str, target_shape: tuple[int, ...]) -> None:
    """Handle TensorRT APIs that return either bool or None from set_shape."""

    result = profile.set_shape(name, target_shape, target_shape, target_shape)
    if result is False:
        raise RuntimeError(f"Failed to set TensorRT optimization profile for {name}")
    configured = tuple(tuple(int(dim) for dim in shape) for shape in profile.get_shape(name))
    if configured != (target_shape, target_shape, target_shape):
        raise RuntimeError(f"Failed to configure TensorRT profile for {name}: {configured}")


def _value_shape(value_info: Any) -> tuple[int | None, ...]:
    result = []
    for dim in value_info.type.tensor_type.shape.dim:
        result.append(int(dim.dim_value) if dim.dim_value > 0 else None)
    return tuple(result)


def inspect_t2_eqd_onnx_io(
    model_path: Path,
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
    """Read names from ONNX while enforcing the 680D + 990D -> 31D contract."""

    model = onnx.load(str(model_path.expanduser().resolve()), load_external_data=False)
    inputs = {item.name: _value_shape(item) for item in model.graph.input}
    outputs = {item.name: _value_shape(item) for item in model.graph.output}
    if len(inputs) != 2 or sorted(shape[-1] for shape in inputs.values()) != [
        MOTION_COMMAND_DIM,
        ROBOT_STATE_DIM,
    ]:
        raise ValueError(f"Unexpected T2 EQD ONNX inputs: {inputs}")
    if len(outputs) != 1 or next(iter(outputs.values()))[-1] != ACTION_DIM:
        raise ValueError(f"Unexpected T2 EQD ONNX outputs: {outputs}")

    def fixed(shape: tuple[int | None, ...]) -> tuple[int, ...]:
        if len(shape) != 2 or shape[-1] is None:
            raise ValueError(f"T2 EQD tensors must be rank-2 with a fixed feature dim: {shape}")
        if shape[0] not in (None, 1):
            raise ValueError(f"T2 EQD TensorRT deployment only supports batch size 1: {shape}")
        return (1, int(shape[-1]))

    return (
        {name: fixed(shape) for name, shape in inputs.items()},
        {name: fixed(shape) for name, shape in outputs.items()},
    )


class _CudaRuntime:
    _HOST_TO_DEVICE = 1
    _DEVICE_TO_HOST = 2

    def __init__(self) -> None:
        candidates = (
            ctypes.util.find_library("cudart"),
            "libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so",
        )
        errors = []
        self.lib = None
        for candidate in candidates:
            if not candidate:
                continue
            try:
                self.lib = ctypes.CDLL(candidate)
                break
            except OSError as error:
                errors.append(f"{candidate}: {error}")
        if self.lib is None:
            raise RuntimeError("CUDA Runtime library not found: " + "; ".join(errors))

        self.lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int
        self.lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.cudaMemcpyAsync.restype = ctypes.c_int
        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int

    def _check(self, status: int, operation: str) -> None:
        if status == 0:
            return
        raw_message = self.lib.cudaGetErrorString(status)
        message = raw_message.decode() if raw_message else f"CUDA error {status}"
        raise RuntimeError(f"{operation} failed: {message}")

    def malloc(self, size: int) -> ctypes.c_void_p:
        pointer = ctypes.c_void_p()
        self._check(self.lib.cudaMalloc(ctypes.byref(pointer), size), "cudaMalloc")
        return pointer

    def free(self, pointer: ctypes.c_void_p | None) -> None:
        if pointer is not None and pointer.value:
            self._check(self.lib.cudaFree(pointer), "cudaFree")

    def create_stream(self) -> ctypes.c_void_p:
        stream = ctypes.c_void_p()
        self._check(self.lib.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")
        return stream

    def destroy_stream(self, stream: ctypes.c_void_p | None) -> None:
        if stream is not None and stream.value:
            self._check(self.lib.cudaStreamDestroy(stream), "cudaStreamDestroy")

    def copy_to_device(
        self, destination: ctypes.c_void_p, source: np.ndarray, stream: ctypes.c_void_p
    ) -> None:
        self._check(
            self.lib.cudaMemcpyAsync(
                destination,
                ctypes.c_void_p(source.ctypes.data),
                source.nbytes,
                self._HOST_TO_DEVICE,
                stream,
            ),
            "cudaMemcpyAsync(H2D)",
        )

    def copy_to_host(
        self, destination: np.ndarray, source: ctypes.c_void_p, stream: ctypes.c_void_p
    ) -> None:
        self._check(
            self.lib.cudaMemcpyAsync(
                ctypes.c_void_p(destination.ctypes.data),
                source,
                destination.nbytes,
                self._DEVICE_TO_HOST,
                stream,
            ),
            "cudaMemcpyAsync(D2H)",
        )

    def synchronize(self, stream: ctypes.c_void_p) -> None:
        self._check(self.lib.cudaStreamSynchronize(stream), "cudaStreamSynchronize")


class T2EqdTensorRTSession:
    """Fixed-batch TensorRT runner exposing the ONNX Runtime methods EQD uses."""

    def __init__(self, model_path: Path) -> None:
        try:
            import tensorrt as trt
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                "TensorRT Python bindings are required on the robot. Install the "
                "python3-libnvinfer package matching the onboard libnvinfer version."
            ) from error

        self.model_path = model_path.expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"T2 controller ONNX does not exist: {self.model_path}")
        self._input_shapes, self._output_shapes = inspect_t2_eqd_onnx_io(self.model_path)
        self._trt = trt
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._closed = False

        cache_root = Path(
            os.environ.get("T2_EQD_TRT_CACHE", str(self.model_path.parent / ".trt_cache"))
        ).expanduser()
        cache_root.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()[:16]
        trt_version = re.sub(r"[^A-Za-z0-9_.-]", "_", str(trt.__version__))
        use_fp16 = os.environ.get("T2_EQD_TRT_FP16", "0") == "1"
        precision = "fp16" if use_fp16 else "fp32"
        # Serialized TensorRT engines are device-specific. Include a host
        # namespace by default; deployments can set an explicit tag when
        # several machines share the same hostname.
        device_tag = os.environ.get("T2_EQD_TRT_DEVICE_TAG", platform.node()) or "unknown-device"
        device_tag = re.sub(r"[^A-Za-z0-9_.-]", "_", device_tag)
        self.cache_path = cache_root / (
            f"{self.model_path.stem}.{digest}.trt-{trt_version}.{device_tag}.{precision}.engine"
        )

        serialized_engine = None
        if self.cache_path.is_file() and os.environ.get("T2_EQD_TRT_REBUILD", "0") != "1":
            serialized_engine = self.cache_path.read_bytes()
            print(f"[t2-eqd-trt] loading engine cache: {self.cache_path}", flush=True)
        if serialized_engine is None:
            serialized_engine = self._build_engine(use_fp16)
            temporary = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
            temporary.write_bytes(serialized_engine)
            os.replace(temporary, self.cache_path)
            print(f"[t2-eqd-trt] wrote engine cache: {self.cache_path}", flush=True)

        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(serialized_engine)
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.cache_path}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("Failed to create TensorRT execution context")

        self._input_names = []
        self._output_names = []
        for index in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(index)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self._input_names.append(name)
            elif mode == trt.TensorIOMode.OUTPUT:
                self._output_names.append(name)
        if set(self._input_names) != set(self._input_shapes) or set(self._output_names) != set(
            self._output_shapes
        ):
            raise ValueError(
                f"Unexpected TensorRT tensors: inputs={self._input_names}, "
                f"outputs={self._output_names}"
            )

        for name, shape in self._input_shapes.items():
            if not self._context.set_input_shape(name, shape):
                raise RuntimeError(f"TensorRT rejected input {name!r} shape {shape}")
        for name, expected in {**self._input_shapes, **self._output_shapes}.items():
            actual = tuple(int(dim) for dim in self._context.get_tensor_shape(name))
            if actual != expected:
                raise ValueError(
                    f"Unexpected TensorRT shape for {name}: {actual}, expected {expected}"
                )

        self._dtypes = {
            name: np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            for name in (*self._input_names, *self._output_names)
        }
        non_float32 = {
            name: dtype for name, dtype in self._dtypes.items() if dtype != np.dtype(np.float32)
        }
        if non_float32:
            raise ValueError(f"TensorRT model IO must be float32, got {non_float32}")

        self._cuda = _CudaRuntime()
        self._stream = self._cuda.create_stream()
        self._device_buffers: dict[str, ctypes.c_void_p] = {}
        self._host_outputs: dict[str, np.ndarray] = {}
        for name, shape in {**self._input_shapes, **self._output_shapes}.items():
            size = int(np.prod(shape)) * self._dtypes[name].itemsize
            buffer = self._cuda.malloc(size)
            self._device_buffers[name] = buffer
            if not self._context.set_tensor_address(name, int(buffer.value)):
                raise RuntimeError(f"Failed to bind TensorRT buffer for {name}")
        for name, shape in self._output_shapes.items():
            self._host_outputs[name] = np.empty(shape, dtype=self._dtypes[name])

    def _build_engine(self, use_fp16: bool) -> bytes:
        trt = self._trt
        print(
            f"[t2-eqd-trt] building engine from {self.model_path}; first start may take minutes",
            flush=True,
        )
        builder = trt.Builder(self._logger)
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, self._logger)
        if not parser.parse(self.model_path.read_bytes()):
            errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
            raise RuntimeError("TensorRT failed to parse T2 EQD ONNX: " + "; ".join(errors))

        network_inputs = {
            network.get_input(index).name: network.get_input(index)
            for index in range(network.num_inputs)
        }
        if set(network_inputs) != set(self._input_shapes):
            raise ValueError(
                f"Unexpected TensorRT network inputs {sorted(network_inputs)}, "
                f"expected {sorted(self._input_shapes)}"
            )
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024 * 1024 * 1024)
        dynamic_inputs = []
        for name, target_shape in self._input_shapes.items():
            source_shape = tuple(int(dim) for dim in network_inputs[name].shape)
            if len(source_shape) != len(target_shape) or any(
                actual not in (-1, expected) for actual, expected in zip(source_shape, target_shape)
            ):
                raise ValueError(f"Unexpected TensorRT input shape for {name}: {source_shape}")
            if -1 in source_shape:
                dynamic_inputs.append(name)
        if dynamic_inputs:
            profile = builder.create_optimization_profile()
            for name in dynamic_inputs:
                _configure_trt_profile_shape(profile, name, self._input_shapes[name])
            if config.add_optimization_profile(profile) < 0:
                raise RuntimeError("Failed to add TensorRT optimization profile")
        if use_fp16:
            if not builder.platform_has_fast_fp16:
                raise RuntimeError("T2_EQD_TRT_FP16=1 but the robot GPU has no fast FP16")
            config.set_flag(trt.BuilderFlag.FP16)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT failed to build the T2 EQD engine")
        return bytes(serialized)

    def get_inputs(self) -> list[InferenceTensorSpec]:
        return [
            InferenceTensorSpec(name, list(self._input_shapes[name])) for name in self._input_names
        ]

    def get_outputs(self) -> list[InferenceTensorSpec]:
        return [
            InferenceTensorSpec(name, list(self._output_shapes[name]))
            for name in self._output_names
        ]

    def get_providers(self) -> list[str]:
        return ["NativeTensorRTExecutionProvider"]

    def run(self, output_names: list[str] | None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        requested = self._output_names if output_names is None else output_names
        if not requested or any(name not in self._output_shapes for name in requested):
            raise ValueError(
                f"Invalid TensorRT outputs {requested}; available={self._output_names}"
            )
        if set(feed) != set(self._input_names):
            raise ValueError(
                f"TensorRT inputs must be {sorted(self._input_names)}, got {sorted(feed)}"
            )
        for name in self._input_names:
            value = np.ascontiguousarray(feed[name], dtype=self._dtypes[name])
            if value.shape != self._input_shapes[name]:
                raise ValueError(
                    f"TensorRT input {name} must have shape {self._input_shapes[name]}, "
                    f"got {value.shape}"
                )
            self._cuda.copy_to_device(self._device_buffers[name], value, self._stream)
        if not self._context.execute_async_v3(int(self._stream.value)):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        for name in requested:
            self._cuda.copy_to_host(
                self._host_outputs[name], self._device_buffers[name], self._stream
            )
        self._cuda.synchronize(self._stream)
        return [self._host_outputs[name].copy() for name in requested]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        cuda = getattr(self, "_cuda", None)
        if cuda is None:
            return
        for buffer in self._device_buffers.values():
            cuda.free(buffer)
        cuda.destroy_stream(self._stream)
        self._cuda = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "InferenceTensorSpec",
    "T2EqdTensorRTSession",
    "inspect_t2_eqd_onnx_io",
]

#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Small robot-side client for the standard GR00T PolicyServer wire format.

Keeping this client local means the robot bundle does not need the full GR00T
Python package; only ZeroMQ, msgpack-numpy, and NumPy are required.
"""

from __future__ import annotations

import functools
import io
from typing import Any

import msgpack
import msgpack_numpy as mnp
import numpy as np
import zmq


class MsgSerializer:
    """Safe msgpack-numpy serializer compatible with GR00T's PolicyServer."""

    @staticmethod
    def to_bytes(data: Any) -> bytes:
        default = functools.partial(MsgSerializer._safe_encode)
        return msgpack.packb(data, default=default)

    @staticmethod
    def from_bytes(data: bytes) -> Any:
        return msgpack.unpackb(
            data,
            object_hook=functools.partial(MsgSerializer._safe_decode),
            raw=False,
        )

    @staticmethod
    def _safe_encode(obj: Any) -> Any:
        if isinstance(obj, np.ndarray) and obj.dtype.kind == "O":
            raise TypeError("object-dtype arrays are not allowed on the policy wire")
        return mnp.encode(obj)

    @staticmethod
    def _safe_decode(obj: Any) -> Any:
        if isinstance(obj, dict):
            marker = obj.get("__ndarray_class__", obj.get(b"__ndarray_class__"))
            if marker:
                payload = obj.get("as_npy", obj.get(b"as_npy"))
                if payload is None:
                    raise ValueError("Malformed ndarray payload")
                return np.load(io.BytesIO(payload), allow_pickle=False)
            if obj.get("nd", obj.get(b"nd")) and obj.get("kind", obj.get(b"kind")) in ("O", b"O"):
                raise ValueError("object-dtype arrays are not allowed on the policy wire")
        return mnp.decode(obj)


class PolicyClient:
    """Minimal synchronous client used from the bridge's planner thread."""

    def __init__(self, host: str, port: int, timeout_ms: int = 3000):
        self.host = str(host)
        self.port = int(port)
        self.timeout_ms = int(timeout_ms)
        self.context = zmq.Context()
        self._closed = False
        self._connect()

    def _connect(self) -> None:
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(f"tcp://{self.host}:{self.port}")

    def _reconnect(self) -> None:
        self.socket.close(linger=0)
        self._connect()

    def call(self, endpoint: str, data: dict[str, Any] | None = None) -> Any:
        request: dict[str, Any] = {"endpoint": str(endpoint)}
        if data is not None:
            request["data"] = data
        try:
            self.socket.send(MsgSerializer.to_bytes(request))
            response = MsgSerializer.from_bytes(self.socket.recv())
        except zmq.error.Again:
            self._reconnect()
            raise
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"GR00T PolicyServer error: {response['error']}")
        return response

    def ping(self) -> bool:
        return self.call("ping")

    def get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        response = self.call(
            "get_action",
            {"observation": observation, "options": options},
        )
        return tuple(response)  # type: ignore[return-value]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.socket.close(linger=0)
        self.context.term()

    def __enter__(self) -> "PolicyClient":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

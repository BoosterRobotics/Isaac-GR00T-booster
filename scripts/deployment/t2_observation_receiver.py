"""Receive observations while inference runs, without sharing ZMQ sockets across threads."""

from collections import deque
from dataclasses import dataclass
import json
import threading
import time
from typing import Any

import zmq


@dataclass(frozen=True)
class ReceivedObservation:
    topic: bytes
    frame: dict[str, Any]
    wall_ns: int
    monotonic_ns: int


class ObservationReceiver:
    def __init__(
        self,
        endpoint: str,
        preferred_endpoint: str | None = None,
        *,
        capacity: int = 4096,
        probe_timeout_s: float = 1.0,
    ):
        self.endpoint = endpoint
        self.preferred_endpoint = preferred_endpoint
        self.capacity = capacity
        self.probe_timeout_s = probe_timeout_s
        self._pending: deque[ReceivedObservation] = deque()
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="t2-observations", daemon=True)
        self._dropped = 0
        self._error: Exception | None = None
        self._full_stream = threading.Event()
        self._history_ready = threading.Event()
        self._active_endpoint = ""

    @property
    def active_endpoint(self) -> str:
        with self._lock:
            return self._active_endpoint

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def require_history(self) -> None:
        self._full_stream.set()
        with self._lock:
            self._pending.clear()
            self._ready.clear()

    def start(self) -> None:
        self._thread.start()

    def wait(self, timeout_s: float) -> None:
        self._ready.wait(timeout_s)
        if self._error is not None:
            raise RuntimeError("Observation receiver failed") from self._error

    def take(self, limit: int) -> tuple[list[ReceivedObservation], int]:
        with self._lock:
            if self._full_stream.is_set() and not self._history_ready.is_set():
                return [], 0
            items = [self._pending.popleft() for _ in range(min(limit, len(self._pending)))]
            dropped, self._dropped = self._dropped, 0
            if not self._pending:
                self._ready.clear()
        return items, dropped

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            raise RuntimeError("Observation receiver did not stop")

    def _run(self) -> None:
        context = zmq.Context()
        poller = zmq.Poller()
        subscribers = {}

        def connect(endpoint):
            subscriber = context.socket(zmq.SUB)
            subscribers[endpoint] = subscriber
            subscriber.setsockopt(zmq.RCVHWM, self.capacity)
            subscriber.setsockopt(zmq.LINGER, 0)
            for topic in (b"t2.state", b"t2.camera", b"t2.feedback.hand"):
                subscriber.subscribe(topic)
            subscriber.connect(endpoint)
            poller.register(subscriber, zmq.POLLIN)

        def disconnect(endpoint):
            subscriber = subscribers.pop(endpoint)
            poller.unregister(subscriber)
            subscriber.close(0)

        def select(endpoint, *, clear_pending=False):
            with self._lock:
                self._active_endpoint = endpoint
                if clear_pending:
                    self._pending.clear()
                    self._ready.clear()

        try:
            selected = self.preferred_endpoint or self.endpoint
            connect(selected)
            select(selected)
            print(
                "[T2 GR00T] waiting for robot observations; "
                "bridge may start after model selection in the web UI",
                flush=True,
            )
            deadline = time.monotonic() + self.probe_timeout_s
            received = False
            while not self._stop.is_set():
                if selected != self.endpoint and (
                    self._full_stream.is_set() or (not received and time.monotonic() >= deadline)
                ):
                    selected = self.endpoint
                    connect(selected)
                    select(selected, clear_pending=True)
                    reason = (
                        "history required"
                        if self._full_stream.is_set()
                        else "initial probe elapsed; still monitoring inference stream"
                    )
                    print(
                        f"[T2 GR00T] using full observation stream: {selected} ({reason})",
                        flush=True,
                    )
                if (
                    selected == self.endpoint
                    and self._full_stream.is_set()
                    and not self._history_ready.is_set()
                ):
                    with self._lock:
                        self._pending.clear()
                        self._ready.clear()
                        self._history_ready.set()
                    for endpoint in list(subscribers):
                        if endpoint != self.endpoint:
                            disconnect(endpoint)
                events = dict(poller.poll(20))
                for endpoint, subscriber in list(subscribers.items()):
                    if subscriber not in events:
                        continue
                    parts = subscriber.recv_multipart()
                    wall_ns, monotonic_ns = time.time_ns(), time.monotonic_ns()
                    if len(parts) != 2:
                        continue
                    try:
                        frame = json.loads(parts[1])
                        if not isinstance(frame, dict) or frame.get("protocol") not in {
                            "booster.t2.data.v1",
                            "booster.t2.data.v2",
                            "booster.t2.data.v3",
                        }:
                            raise ValueError("unsupported robot observation protocol")
                    except (ValueError, UnicodeDecodeError) as exc:
                        print(f"[T2 GR00T] dropped observation: {exc}", flush=True)
                        continue
                    if endpoint != selected:
                        if (
                            self._full_stream.is_set()
                            or parts[0] != b"t2.state"
                            or frame.get("kind") != "state"
                        ):
                            continue
                        selected = endpoint
                        select(selected, clear_pending=True)
                        disconnect(self.endpoint)
                        print(
                            f"[T2 GR00T] switched to inference observation stream: {selected}",
                            flush=True,
                        )
                    if not received:
                        received = True
                        print(f"[T2 GR00T] background observation input: {selected}", flush=True)
                    item = ReceivedObservation(parts[0], frame, wall_ns, monotonic_ns)
                    with self._lock:
                        if len(self._pending) == self.capacity:
                            self._pending.popleft()
                            self._dropped += 1
                        self._pending.append(item)
                        self._ready.set()
                    if len(subscribers) == 1:
                        break
        except Exception as exc:
            self._error = exc
            self._ready.set()
        finally:
            for subscriber in subscribers.values():
                subscriber.close(0)
            context.term()

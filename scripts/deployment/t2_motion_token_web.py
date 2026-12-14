#!/usr/bin/env python3
"""LAN dashboard for T2 motion-token policy inference."""

from __future__ import annotations

import base64
from collections import deque
import hmac
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import queue
import threading
import time
from typing import Any
from urllib.parse import urlparse
import uuid

import zmq


STREAMS = ("ego_view", "wrist_left", "wrist_right")
DATA_PROTOCOLS = {
    "booster.t2.data.v1",
    "booster.t2.data.v2",
    "booster.t2.data.v3",
}
TOKEN_PROTOCOL = "booster.t2.target.v1"
WINDOW_S = 5.0


class RobotStateMachineControl:
    def __init__(self, endpoint: str, token: str) -> None:
        self.endpoint = endpoint
        self.token = token
        self._lock = threading.Lock()
        self._commands: dict[str, dict[str, Any]] = {}
        self._command_order: deque[str] = deque(maxlen=64)
        self._queue: queue.Queue[tuple[str, str]] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._state = {"available": False, "robot_state": "unavailable", "error": None}
        self._thread = threading.Thread(
            target=self._run, name="t2-web-state-machine-client", daemon=True
        )
        self._thread.start()

    def request(self, action: Any) -> dict[str, Any]:
        if action not in {"walking", "start_vla", "pause", "resume", "shutdown"}:
            raise ValueError("unsupported state-machine action")
        command_id = uuid.uuid4().hex
        command = {
            "command_id": command_id,
            "action": action,
            "status": "queued",
            "message": "sending command to robot",
            "updated_wall_ns": time.time_ns(),
        }
        with self._lock:
            if len(self._command_order) == self._command_order.maxlen:
                expired = self._command_order.popleft()
                self._commands.pop(expired, None)
            self._commands[command_id] = command
            self._command_order.append(command_id)
        try:
            self._queue.put_nowait((command_id, action))
        except queue.Full as error:
            with self._lock:
                command.update(status="failed", message="web command queue is full")
            raise ValueError("web command queue is full") from error
        return dict(command)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "commands": [dict(self._commands[key]) for key in self._command_order],
            }

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        context = zmq.Context()
        socket = None

        def connect() -> zmq.Socket:
            result = context.socket(zmq.REQ)
            result.setsockopt(zmq.LINGER, 0)
            result.setsockopt(zmq.RCVTIMEO, 700)
            result.setsockopt(zmq.SNDTIMEO, 500)
            result.connect(self.endpoint)
            return result

        def call(request: dict[str, Any]) -> dict[str, Any]:
            nonlocal socket
            if socket is None:
                socket = connect()
            try:
                socket.send_json({**request, "token": self.token})
                result = socket.recv_json()
            except (zmq.Again, zmq.ZMQError, ValueError) as error:
                socket.close(linger=0)
                socket = None
                raise RuntimeError(f"robot control endpoint unavailable: {error}") from error
            if not isinstance(result, dict) or not result.get("ok"):
                raise RuntimeError(
                    str(result.get("error", "invalid robot control response"))
                    if isinstance(result, dict)
                    else "invalid robot control response"
                )
            return result

        try:
            next_status = 0.0
            while not self._stop.is_set():
                now = time.monotonic()
                if now >= next_status:
                    try:
                        status = call({"op": "status"})
                        with self._lock:
                            self._state = {
                                "available": True,
                                "robot_state": status.get("state", "unknown"),
                                "error": None,
                            }
                            for command in status.get("commands", []):
                                if command.get("command_id") in self._commands:
                                    self._commands[command["command_id"]].update(command)
                    except RuntimeError as error:
                        with self._lock:
                            self._state = {
                                "available": False,
                                "robot_state": "unavailable",
                                "error": str(error),
                            }
                    next_status = now + 0.5
                try:
                    command_id, action = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                with self._lock:
                    self._commands[command_id].update(
                        status="running", message="waiting for robot acknowledgement"
                    )
                try:
                    result = call({"op": "command", "command_id": command_id, "action": action})
                    command = result["command"]
                    with self._lock:
                        self._commands[command_id].update(command)
                except (RuntimeError, KeyError, TypeError) as error:
                    with self._lock:
                        self._commands[command_id].update(
                            status="failed", message=str(error), updated_wall_ns=time.time_ns()
                        )
        finally:
            if socket is not None:
                socket.close(linger=0)
            context.term()


class PromptControl:
    def __init__(self, prompt: str) -> None:
        self._lock = threading.Lock()
        self._requested = prompt
        self._applied: str | None = None
        self._error: str | None = None

    def request(self, prompt: Any) -> dict[str, Any]:
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1024:
            raise ValueError("prompt must be 1-1024 characters")
        with self._lock:
            self._requested = prompt.strip()
            self._error = None
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requested": self._requested,
                "applied": self._applied,
                "pending": self._requested != self._applied,
                "error": self._error,
            }

    def complete(self, prompt: str, error: str | None = None) -> None:
        with self._lock:
            if error is None:
                self._applied = prompt
            if prompt == self._requested:
                self._error = error


class HandOverride:
    def __init__(self, token: str, left: str, right: str) -> None:
        if not token:
            raise ValueError("hand override requires T2_WEB_CONTROL_TOKEN")
        self._token = token
        self._positions = {"left": self._parse(left), "right": self._parse(right)}
        self._lock = threading.Lock()
        self._modes = {"left": "vla", "right": "vla"}
        self._paused = False

    @staticmethod
    def _parse(value: str) -> tuple[float, ...]:
        try:
            values = tuple(float(item) for item in value.split(","))
        except ValueError as error:
            raise ValueError("hand closed pose must contain six comma-separated radians") from error
        if len(values) != 6 or any(
            not math.isfinite(item) or not 0 <= item <= 1.74533 for item in values
        ):
            raise ValueError("hand closed pose requires six finite values in [0, 1.74533] radians")
        return values

    def request(self, token: Any, side: Any, mode: Any) -> dict[str, str]:
        if not isinstance(token, str) or not hmac.compare_digest(
            token.encode(), self._token.encode()
        ):
            raise PermissionError("invalid control token")
        if side not in ("left", "right", "both") or mode not in ("close", "vla"):
            raise ValueError("invalid hand side or mode")
        with self._lock:
            if self._paused and mode == "close":
                raise ValueError("VLA inference is paused")
            for name in ("left", "right") if side == "both" else (side,):
                self._modes[name] = mode
            return dict(self._modes)

    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return dict(self._modes)

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
            if paused:
                self._modes = {"left": "vla", "right": "vla"}

    def apply(self, left: Any, right: Any) -> tuple[Any, Any]:
        with self._lock:
            if self._modes["left"] == "close":
                left = left.copy()
                left[...] = self._positions["left"]
            if self._modes["right"] == "close":
                right = right.copy()
                right[...] = self._positions["right"]
        return left, right


class T2MotionTokenWebState:
    def __init__(
        self,
        robot_endpoint: str,
        *,
        action_horizon: int,
        token_target_endpoint: str | None = None,
    ) -> None:
        self.robot_endpoint = robot_endpoint
        self.token_target_endpoint = token_target_endpoint
        self.action_horizon = int(action_horizon)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt(zmq.RCVHWM, 256)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(robot_endpoint)
        for topic in (b"t2.state", b"t2.camera"):
            self._socket.subscribe(topic)
        if token_target_endpoint:
            self._socket.connect(token_target_endpoint)
            self._socket.subscribe(b"t2.decoded_target")
        self._events: dict[str, deque[tuple[float, int]]] = {
            "state": deque(),
            **{stream: deque() for stream in STREAMS},
            "token": deque(),
            "inference": deque(),
        }
        self._cameras: dict[str, dict[str, Any]] = {}
        self._state_seq: int | None = None
        self._state_age_origin: float | None = None
        self._inference_total = 0
        self._inference_latency_ms: float | None = None
        self._inference_time: float | None = None
        self._inference_timing_ms: dict[str, float] = {}
        self._inference_input_stats: dict = {}
        self._rtc_mode = "auto"
        self._token_revision: int | None = None
        self._token_frame_index: int | None = None
        self._token_time: float | None = None
        self._decode_errors = 0
        self._thread = threading.Thread(
            target=self._receive_loop, name="t2-motion-token-web-receiver", daemon=True
        )
        self._thread.start()

    @staticmethod
    def _topic_payload(parts: list[bytes]) -> tuple[str, bytes]:
        if len(parts) >= 2:
            return parts[0].decode("utf-8"), parts[-1]
        if len(parts) == 1:
            topic, separator, payload = parts[0].partition(b" ")
            if separator:
                return topic.decode("utf-8"), payload
        raise ValueError("invalid T2 telemetry message")

    def _record_event(self, topic: str, seq: int, now: float) -> None:
        events = self._events[topic]
        events.append((now, seq))
        cutoff = now - WINDOW_S
        while events and events[0][0] < cutoff:
            events.popleft()

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self._socket.poll(100) == 0:
                    continue
                parts = self._socket.recv_multipart()
                topic, payload = self._topic_payload(parts)
                item = json.loads(payload)
                if not isinstance(item, dict):
                    raise ValueError("telemetry payload must be a JSON object")
                now = time.monotonic()
                if topic in {"t2.state", "t2.camera"}:
                    if item.get("protocol") not in DATA_PROTOCOLS:
                        raise ValueError("unsupported T2 observation protocol")
                    if topic == "t2.state" and item.get("kind") == "state":
                        seq = int(item.get("seq", -1))
                        with self._lock:
                            self._state_seq = seq
                            self._state_age_origin = now
                            self._record_event("state", seq, now)
                    elif topic == "t2.camera" and item.get("kind") == "camera":
                        stream = str(item.get("stream", "ego_view"))
                        if stream not in STREAMS:
                            continue
                        encoded = item.get("jpeg_b64")
                        if not isinstance(encoded, str):
                            raise ValueError("camera payload is missing jpeg_b64")
                        jpeg = base64.b64decode(encoded, validate=True)
                        seq = int(item.get("seq", -1))
                        with self._lock:
                            self._cameras[stream] = {"seq": seq, "jpeg": jpeg, "time": now}
                            self._record_event(stream, seq, now)
                elif topic == "t2.decoded_target" and item.get("kind") == "decoded_target":
                    if item.get("protocol") != TOKEN_PROTOCOL:
                        raise ValueError("unsupported decoded-target protocol")
                    revision = int(item.get("revision", -1))
                    frame_index = int(item.get("frame_index", -1))
                    if revision < 0 or not 0 <= frame_index < self.action_horizon:
                        raise ValueError("invalid decoded-target revision or frame index")
                    with self._lock:
                        self._token_revision = revision
                        self._token_frame_index = frame_index
                        self._token_time = now
                        self._record_event("token", frame_index, now)
            except (KeyError, TypeError, ValueError, UnicodeError, zmq.ZMQError):
                if not self._stop.is_set():
                    with self._lock:
                        self._decode_errors += 1

    def set_rtc_mode(self, mode: str) -> None:
        with self._lock:
            self._rtc_mode = mode

    def record_vla_inference(
        self,
        latency_ms: float,
        rtc_mode: str,
        *,
        timing_ms: dict[str, float] | None = None,
        input_stats: dict | None = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self._inference_total += 1
            self._inference_latency_ms = float(latency_ms)
            self._inference_time = now
            self._rtc_mode = rtc_mode
            self._inference_timing_ms = dict(timing_ms or {})
            self._inference_input_stats = dict(input_stats or {})
            self._record_event("inference", self._inference_total, now)

    @staticmethod
    def _stream_status(events: deque[tuple[float, int]], now: float) -> dict[str, Any]:
        if not events:
            return {"fps": 0.0, "age_ms": None, "seq": None, "online": False}
        first, latest = events[0], events[-1]
        fps = (len(events) - 1) / max(latest[0] - first[0], 1e-3) if len(events) > 1 else 0.0
        age_ms = (now - latest[0]) * 1000.0
        return {
            "fps": fps,
            "age_ms": age_ms,
            "seq": latest[1],
            "online": age_ms <= 1500.0,
        }

    def status_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            inference_age_ms = (
                None if self._inference_time is None else (now - self._inference_time) * 1000.0
            )
            state_age_ms = (
                None if self._state_age_origin is None else (now - self._state_age_origin) * 1000.0
            )
            return {
                "robot_endpoint": self.robot_endpoint,
                "updated_wall_ns": time.time_ns(),
                "streams": {
                    name: self._stream_status(events, now) for name, events in self._events.items()
                },
                "state": {
                    "seq": self._state_seq,
                    "age_ms": state_age_ms,
                    "online": state_age_ms is not None and state_age_ms <= 1500.0,
                },
                "inference": {
                    "total": self._inference_total,
                    "fps": self._stream_status(self._events["inference"], now)["fps"],
                    "latency_ms": self._inference_latency_ms,
                    "age_ms": inference_age_ms,
                    "online": inference_age_ms is not None and inference_age_ms <= 5000.0,
                    "rtc_mode": self._rtc_mode,
                    "timing_ms": dict(self._inference_timing_ms),
                    "input_stats": dict(self._inference_input_stats),
                },
                "token": {
                    "revision": self._token_revision,
                    "frame_index": self._token_frame_index,
                    "age_ms": None
                    if self._token_time is None
                    else (now - self._token_time) * 1000.0,
                },
                "decode_errors": self._decode_errors,
            }

    def camera_snapshot(self, stream: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._cameras.get(stream)
            if item is None:
                return None
            return {"seq": item["seq"], "jpeg": item["jpeg"]}

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._socket.close(linger=0)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>T2 Motion-Token Monitor</title><style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#07110e;color:#edf7f2}*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#12352a 0,#07110e 45%);min-height:100vh}.top{display:flex;justify-content:space-between;align-items:center;padding:16px 22px;background:#0b1d17ee;border-bottom:1px solid #315849}h1{font-size:21px;margin:0}.sub{color:#91ac9f;font:12px ui-monospace,monospace;margin-top:5px}.badge{padding:7px 12px;border-radius:99px;background:#5d241f;color:#ffc0b9;font-weight:800}.badge.ok{background:#124936;color:#77ebbc}.layout{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:12px;padding:12px}.panel{background:#0d211acc;border:1px solid #284d3f;border-radius:10px;overflow:hidden;margin-bottom:12px}.panel h2{font-size:14px;margin:0;padding:10px 12px;background:#133027;border-bottom:1px solid #284d3f}.cams{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:8px}.cam{position:relative;height:230px;background:#020403;border-radius:7px;overflow:hidden}.cam:first-child{grid-column:1/-1;height:380px}.cam img{width:100%;height:100%;object-fit:contain}.cam label{position:absolute;left:8px;top:7px;padding:4px 7px;background:#000b;border-radius:4px}.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:1px;background:#284d3f}.stat{padding:13px;background:#0d211a}.stat strong{display:block;font:700 23px ui-monospace,monospace}.stat span{color:#91ac9f;font-size:12px}.streams{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:#284d3f}.stream{padding:9px;background:#0d211a}.stream b{display:block}.muted{color:#91ac9f;font-size:12px}.online{color:#62e2ad}.offline{color:#ff8d83}.form{padding:12px}.form textarea{width:100%;min-height:88px;resize:vertical;background:#07110e;color:#edf7f2;border:1px solid #315849;border-radius:6px;padding:9px;font:14px system-ui}.form button{margin-top:8px;padding:9px 14px;background:#16704f;color:white;border:0;border-radius:6px;font-weight:700;cursor:pointer}.note{font-size:12px;color:#91ac9f;margin-top:8px}@media(max-width:850px){.layout{grid-template-columns:1fr}.cam:first-child{height:260px}}@media(max-width:520px){.cams{grid-template-columns:1fr}.cam:first-child{grid-column:auto}.cam{height:190px}.cam:first-child{height:220px}}
</style></head><body><header class="top"><div><h1>T2 Motion-Token Monitor</h1><div class="sub" id="endpoint">connecting to telemetry...</div></div><div class="badge" id="overall">WAITING</div></header>
<main class="layout"><section class="panel"><h2>Live cameras</h2><div class="cams"><div class="cam"><img src="/stream/ego_view.mjpg"><label>ego_view</label></div><div class="cam"><img src="/stream/wrist_left.mjpg"><label>wrist_left</label></div><div class="cam"><img src="/stream/wrist_right.mjpg"><label>wrist_right</label></div></div></section><aside><section class="panel"><h2>Policy status</h2><div class="stats"><div class="stat"><strong id="inference">0</strong><span>inferences · <i id="inference-fps">0.0</i> Hz</span></div><div class="stat"><strong id="latency">--</strong><span>last latency (ms)</span></div><div class="stat"><strong id="rtc">auto</strong><span>RTC mode</span></div><div class="stat"><strong id="token">--</strong><span>decoded token frame</span></div></div><div class="streams" id="streams"></div></section><section class="panel"><h2>Task instruction</h2><form class="form" id="prompt-form"><textarea id="prompt" maxlength="1024" required></textarea><button type="submit">Apply instruction</button><div class="note" id="prompt-status">Prompt applies at the next inference boundary.</div><div class="note">Use only on a trusted network. Prompt control is unauthenticated.</div></form></section></aside></main>
<script>
const byId=id=>document.getElementById(id),fmt=value=>value==null?'--':Number(value).toFixed(1);
async function refresh(){try{const s=await(await fetch('/api/status',{cache:'no-store'})).json();byId('endpoint').textContent=s.robot_endpoint;byId('inference').textContent=s.inference.total;byId('inference-fps').textContent=fmt(s.inference.fps);byId('latency').textContent=fmt(s.inference.latency_ms);byId('rtc').textContent=s.inference.rtc_mode;byId('token').textContent=s.token.revision==null?'--':`${s.token.revision} / ${s.token.frame_index}`;const healthy=s.state.online&&s.inference.online;byId('overall').textContent=healthy?'ONLINE':'WAITING';byId('overall').className='badge '+(healthy?'ok':'');byId('streams').innerHTML=Object.entries(s.streams).filter(([k])=>!['token','inference'].includes(k)).map(([k,v])=>`<div class="stream"><b class="${v.online?'online':'offline'}">${k}: ${v.online?'online':'offline'}</b><span class="muted">${fmt(v.fps)} Hz · ${fmt(v.age_ms)} ms · seq ${v.seq??'--'}</span></div>`).join('');}catch(_){byId('overall').textContent='OFFLINE';byId('overall').className='badge';}}
async function refreshPrompt(){try{const p=await(await fetch('/api/prompt',{cache:'no-store'})).json();if(document.activeElement!==byId('prompt'))byId('prompt').value=p.requested;byId('prompt-status').textContent=p.error?`Inference error: ${p.error}`:p.pending?'Prompt pending…':`Active: ${p.applied??'waiting for first inference'}`;}catch(_){}}
byId('prompt-form').addEventListener('submit',async event=>{event.preventDefault();const response=await fetch('/api/prompt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:byId('prompt').value})});const result=await response.json();byId('prompt-status').textContent=response.ok?'Prompt queued for the next inference.':result.error;});
setInterval(refresh,1000);setInterval(refreshPrompt,1000);refresh();refreshPrompt();
</script></body></html>"""


ROBOT_CONTROL_CSS = r""".robot-control{padding:12px}.robot-state{display:flex;justify-content:space-between;gap:8px;align-items:center;margin-bottom:10px}.robot-state strong{font:700 17px ui-monospace,monospace}.control-buttons{display:grid;grid-template-columns:1fr 1fr;gap:7px}.control-buttons button{padding:9px 8px;background:#16704f;color:#fff;border:0;border-radius:6px;font-weight:700;cursor:pointer}.control-buttons button.warn{background:#8b3d2f}.control-buttons button:disabled{opacity:.45;cursor:not-allowed}.robot-available{color:#62e2ad;font-weight:700}.robot-unavailable{color:#ff8d83;font-weight:700}"""
ROBOT_CONTROL_PANEL = r"""<section class="panel"><h2>Robot state machine</h2><div class="robot-control"><div class="robot-state"><span id="robot-availability" class="robot-unavailable">disabled</span><strong id="robot-state">--</strong></div><div class="control-buttons"><button data-robot-action="walking">Walking</button><button data-robot-action="start_vla">Start VLA / Tracking</button><button data-robot-action="pause">Pause VLA</button><button data-robot-action="resume">Resume VLA</button><button class="warn" data-robot-action="shutdown">Shutdown robot deployment</button></div><div class="note" id="robot-control-status">State-machine control is unavailable.</div><div class="note">Commands are authenticated by the robot-side control token. Keep this dashboard on a trusted network.</div></div></section>"""
ROBOT_CONTROL_SCRIPT = r"""
async function refreshRobot(){try{const response=await fetch('/api/robot',{cache:'no-store'});const state=await response.json();const available=Boolean(state.available);const availability=byId('robot-availability');availability.textContent=available?'CONTROL AVAILABLE':state.robot_state==='disabled'?'CONTROL DISABLED':'ROBOT OFFLINE';availability.className=available?'robot-available':'robot-unavailable';byId('robot-state').textContent=state.robot_state??'--';document.querySelectorAll('[data-robot-action]').forEach(button=>{button.disabled=!available;});const commands=state.commands??[];const latest=commands.length?commands[commands.length-1]:null;byId('robot-control-status').textContent=state.error??(latest?`${latest.action}: ${latest.status} — ${latest.message??''}`:'Ready for a robot command.');}catch(error){byId('robot-availability').textContent='ROBOT OFFLINE';byId('robot-availability').className='robot-unavailable';byId('robot-state').textContent='unavailable';byId('robot-control-status').textContent=String(error);document.querySelectorAll('[data-robot-action]').forEach(button=>{button.disabled=true;});}}
async function sendRobotAction(action){if(action==='shutdown'&&!window.confirm('Confirm shutdown of the robot-side deployment? The robot must return to Walking first.'))return;const status=byId('robot-control-status');status.textContent=`Sending ${action}…`;try{const response=await fetch('/api/robot',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action})});const result=await response.json();status.textContent=response.ok?`${action}: ${result.status??'queued'} — ${result.message??'waiting for robot acknowledgement'}`:result.error;setTimeout(refreshRobot,150);}catch(error){status.textContent=String(error);}}
document.querySelectorAll('[data-robot-action]').forEach(button=>button.addEventListener('click',()=>sendRobotAction(button.dataset.robotAction)));
setInterval(refreshRobot,500);refreshRobot();"""

HAND_CONTROL_PANEL = r"""<section class="panel"><h2>手部覆盖 / Hand override</h2><div class="robot-control"><input id="hand-token" type="password" autocomplete="off" placeholder="Control token"><div class="control-buttons"><button data-hand-side="left" data-hand-mode="close">左手闭合</button><button data-hand-side="right" data-hand-mode="close">右手闭合</button><button data-hand-side="both" data-hand-mode="close">双手闭合</button><button data-hand-side="left" data-hand-mode="vla">左手交还 VLA</button><button data-hand-side="right" data-hand-mode="vla">右手交还 VLA</button><button data-hand-side="both" data-hand-mode="vla">双手交还 VLA</button></div><div class="note" id="hand-status">读取覆盖状态…</div><div class="note">需要确认手部闭合位置已校准；仅在 VLA 正常发布动作时生效。交还 VLA 不等于张开。页面状态不是硬件反馈。</div></div></section>"""
HAND_CONTROL_SCRIPT = r"""
async function refreshHand(){try{const response=await fetch('/api/hand',{cache:'no-store'});const value=await response.json();byId('hand-status').textContent=value.enabled?`请求状态: 左 ${value.modes.left}, 右 ${value.modes.right}；非硬件反馈`:'手部覆盖未启用';document.querySelectorAll('[data-hand-side]').forEach(button=>button.disabled=!value.enabled);}catch(error){byId('hand-status').textContent=String(error);}}
document.querySelectorAll('[data-hand-side]').forEach(button=>button.addEventListener('click',async()=>{const side=button.dataset.handSide,mode=button.dataset.handMode;if(mode==='close'&&!window.confirm(`确认闭合 ${side} 手？请确保手部周围安全。`))return;try{const response=await fetch('/api/hand',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:byId('hand-token').value,side,mode})});const result=await response.json();if(!response.ok){byId('hand-status').textContent=result.error;return;}await refreshHand();}catch(error){byId('hand-status').textContent=String(error);}}));
setInterval(refreshHand,2000);refreshHand();"""


class T2MotionTokenWebServer:
    def __init__(
        self,
        *,
        bind: str,
        port: int,
        state: T2MotionTokenWebState,
        prompt_control: PromptControl,
        title: str,
        robot_control: RobotStateMachineControl | None = None,
        hand_override: HandOverride | None = None,
        deployment_controls: Any = None,
    ) -> None:
        self.state = state
        self.prompt_control = prompt_control
        self.robot_control = robot_control
        self.hand_override = hand_override
        self.deployment_controls = deployment_controls
        self.stopping = threading.Event()
        page = PAGE.replace("T2 Motion-Token Monitor", html.escape(title))
        page = page.replace("</style>", ROBOT_CONTROL_CSS + "</style>", 1)
        page = page.replace("</aside>", ROBOT_CONTROL_PANEL + "</aside>", 1)
        page = page.replace("</aside>", HAND_CONTROL_PANEL + "</aside>", 1)
        page = page.replace(
            "</script></body></html>", ROBOT_CONTROL_SCRIPT + "</script></body></html>", 1
        )
        page = page.replace(
            "</script></body></html>", HAND_CONTROL_SCRIPT + "</script></body></html>", 1
        )
        if self.deployment_controls is not None:
            page = self.deployment_controls.page(page)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:
                owner._handle_get(self, page)

            def do_POST(self) -> None:
                owner._handle_post(self)

            def log_message(self, _format: str, *_args: Any) -> None:
                return

        self.httpd = ThreadingHTTPServer((bind, int(port)), Handler)
        self.httpd.daemon_threads = True

    @staticmethod
    def _write(
        handler: BaseHTTPRequestHandler, status: int, content_type: str, body: bytes
    ) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        handler.wfile.write(body)

    def _handle_get(self, handler: BaseHTTPRequestHandler, page: str) -> None:
        path = urlparse(handler.path).path
        if path == "/":
            self._write(handler, 200, "text/html; charset=utf-8", page.encode())
        elif path == "/api/deployment" and self.deployment_controls is not None:
            result = self.deployment_controls.snapshot(self.state.status_snapshot())
            self._write(handler, 200, "application/json", json.dumps(result).encode())
        elif path == "/deployment.js" and self.deployment_controls is not None:
            self._write(
                handler, 200, "application/javascript", self.deployment_controls.javascript()
            )
        elif path == "/api/status":
            self._write(
                handler,
                200,
                "application/json",
                json.dumps(self.state.status_snapshot(), separators=(",", ":")).encode(),
            )
        elif path == "/api/prompt":
            self._write(
                handler,
                200,
                "application/json",
                json.dumps(self.prompt_control.snapshot()).encode(),
            )
        elif path == "/api/robot":
            result = (
                {"available": False, "robot_state": "disabled", "commands": []}
                if self.robot_control is None
                else self.robot_control.snapshot()
            )
            self._write(
                handler,
                200,
                "application/json",
                json.dumps(result, separators=(",", ":")).encode(),
            )
        elif path == "/api/hand":
            result = {"enabled": self.hand_override is not None}
            if self.hand_override is not None:
                result["modes"] = self.hand_override.snapshot()
            self._write(handler, 200, "application/json", json.dumps(result).encode())
        elif path.startswith("/stream/") and path.endswith(".mjpg"):
            stream = path[len("/stream/") : -len(".mjpg")]
            if stream not in STREAMS:
                self._write(handler, 404, "application/json", b'{"error":"not found"}')
            else:
                self._stream(handler, stream)
        else:
            self._write(handler, 404, "application/json", b'{"error":"not found"}')

    def _handle_post(self, handler: BaseHTTPRequestHandler) -> None:
        handler.close_connection = True
        path = urlparse(handler.path).path
        deployment_request = (
            path in {"/api/deployment/launch", "/api/deployment/robot"}
            and self.deployment_controls is not None
        )
        if not deployment_request and path not in {"/api/prompt", "/api/robot", "/api/hand"}:
            self._write(handler, 404, "application/json", b'{"error":"not found"}')
            return
        origin = handler.headers.get("Origin")
        if origin and urlparse(origin).netloc != handler.headers.get("Host"):
            self._write(
                handler, 403, "application/json", b'{"error":"cross-origin request rejected"}'
            )
            return
        try:
            length = int(handler.headers.get("Content-Length", "0"))
            if handler.headers.get_content_type() != "application/json" or not 0 < length <= 8192:
                raise ValueError("expected a JSON prompt under 8 KiB")
            handler.connection.settimeout(5.0)
            body = json.loads(handler.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("expected JSON object")
            if deployment_request:
                try:
                    result = self.deployment_controls.request(path, body)
                except self.deployment_controls.conflict_error as error:
                    self._write(
                        handler, 409, "application/json", json.dumps({"error": str(error)}).encode()
                    )
                    return
            elif path == "/api/prompt":
                result = self.prompt_control.request(body.get("prompt"))
            elif path == "/api/hand":
                if self.hand_override is None:
                    raise ValueError("hand override is disabled")
                result = self.hand_override.request(
                    body.get("token"), body.get("side"), body.get("mode")
                )
            elif self.robot_control is None:
                raise ValueError("robot state-machine control is disabled")
            else:
                result = self.robot_control.request(body.get("action"))
        except PermissionError as error:
            self._write(
                handler, 403, "application/json", json.dumps({"error": str(error)}).encode()
            )
            return
        except (TypeError, ValueError, UnicodeError, OSError) as error:
            self._write(
                handler, 400, "application/json", json.dumps({"error": str(error)}).encode()
            )
            return
        self._write(
            handler,
            200 if path == "/api/deployment/robot" else 202,
            "application/json",
            json.dumps(result).encode(),
        )

    def _stream(self, handler: BaseHTTPRequestHandler, stream: str) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        last_seq: int | None = None
        try:
            while not self.stopping.is_set():
                frame = self.state.camera_snapshot(stream)
                if frame is not None and frame["seq"] != last_seq:
                    jpeg = frame["jpeg"]
                    handler.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                        + jpeg
                        + b"\r\n"
                    )
                    handler.wfile.flush()
                    last_seq = int(frame["seq"])
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            return

    def serve_forever(self) -> None:
        try:
            self.httpd.serve_forever(poll_interval=0.25)
        finally:
            self.stopping.set()
            self.httpd.server_close()

# T2 GR00T + EQD deployment

This setup keeps the two inference stages on their intended machines:

- GR00T runs on the server and exposes the standard `PolicyServer` on TCP 5555.
- The robot computer runs the `sandbox/hjw/t2` EQD task with native TensorRT,
  subscribes to `/low_state`, and publishes the 50 Hz reference stream locally.
- The bridge never publishes `/joint_ctrl`; it starts in hold mode and only
  accepts `/play` after it was started with `--allow-play`.

The commands below are examples for this checkout. Replace `ROBOT_IP` and
`BOOSTER_ROOT` with the robot-side values.

## Server: GR00T

```bash
export GR00T_ROOT=/path/to/Isaac-GR00T
cd "$GR00T_ROOT"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python gr00t/eval/run_gr00t_server.py \
  --model-path checkpoints/t2_motion_command_t2m_bones_seed_clean_dq1_8gpu/checkpoint-500000 \
  --embodiment-tag BOOSTER_T2_MOTION_COMMAND \
  --device cuda --host 0.0.0.0 --port 5555 --offline
```

Verify from the robot computer before starting the bridge:

```bash
nc -vz SERVER_IP 5555
```

## Robot: bundle installation

Copy the latest `dist/t2_booster_robot_bundle_rtlookahead.tar.gz` to the robot
and extract it. All
robot-side commands below are relative to the extracted bundle root; they do
not require the server's Isaac-GR00T checkout or absolute server paths.

```bash
mkdir -p "$HOME/booster_deploy_t2"
tar -xzf /tmp/t2_booster_robot_bundle_rtlookahead.tar.gz -C "$HOME"
export BOOSTER_ROOT="$HOME/booster_deploy_t2"
cd "$BOOSTER_ROOT"
python -m pip install -r scripts/deployment/t2_robot_requirements.txt
```

Put the metadata-bearing controller at:

```text
$BOOSTER_ROOT/models/controller.t2-eqds-contract-v2.onnx
```

## Robot: EQD TensorRT controller

Use the untouched checkout of `booster_deploy` at the commit containing
`origin/sandbox/hjw/t2`. The launcher builds or loads the TensorRT engine on
the robot and reads KP, KD, limits, joint order, and action scaling from the
embedded ONNX v2 contract.

The packaged controller deliberately does not clamp final PD `q` targets to
the MJCF joint limits. It still rejects malformed or non-finite target vectors.
The EQD policy's normalized residual `[-10, 10]` clip is unchanged; this is
separate from final PD-target clipping.

Do not copy `.trt_cache` from this server to the robot. Serialized TensorRT
engines are device-specific; the launcher namespaces its cache by host by
default. Set `T2_EQD_TRT_DEVICE_TAG` to a stable robot-GPU identifier when a
robot has multiple deployment hosts.

Preflight only:

```bash
cd "$BOOSTER_ROOT"
python scripts/deployment/t2_eqd_robot_launcher.py
```

Run this once before real deployment so TensorRT builds and validates the
device-local engine cache. The real run intentionally skips CUDA preflight in
its parent process because `BoosterRobotPortal` forks the inference process.

When the robot is mechanically secured and the operator has explicitly
authorized the mode transition, add `--run --allow-real-robot`. The launcher
still does not ARM the robot automatically.

## Robot: GR00T bridge

Run this in a second robot-side terminal. The bridge publishes one reference
frame every 20 ms, so the EQD task sees a normal 50 Hz stream instead of a
burst of 40 frames. `realtime` requests a new chunk whenever a fresh state is
available and the previous request has completed; `fixed_frequency` limits
requests to `--inference-hz`.

```bash
cd "$BOOSTER_ROOT"
python scripts/deployment/t2_gr00t_robot_bridge.py \
  --policy-host SERVER_IP \
  --inference-schedule realtime \
  --control-host 0.0.0.0 \
  --allow-play \
  --control-port 8090
```

The bridge defaults to `--state-velocity-source diff`, matching the deployment
contract used for the recent tracking checks. Use `--state-velocity-source
reported` only when the robot-side `dq`/IMU stream has been independently
validated.

## Control API

The bridge binds the control API to localhost by default. For the server web
console to reach it, bind the control listener to the robot LAN interface (or
use the robot's specific LAN address instead of `0.0.0.0`) and keep port 8090
firewalled to the server:

```bash
curl -s http://127.0.0.1:8090/status
curl -s -X POST http://127.0.0.1:8090/prompt \
  -H 'content-type: application/json' \
  -d '{"prompt":"walk forward"}'
curl -s -X POST http://127.0.0.1:8090/play \
  -H 'content-type: application/json' \
  -d '{"playing":true}'
curl -s -X POST http://127.0.0.1:8090/play \
  -H 'content-type: application/json' \
  -d '{"playing":false}'
curl -s -X POST http://127.0.0.1:8090/reset
```

## Server: browser console

Start the local console on the GR00T server and point it at the robot bridge:

```bash
cd "$GR00T_ROOT"
.venv/bin/python scripts/deployment/t2_text_to_motion_web.py \
  --model-path checkpoints/t2_motion_command_t2m_bones_seed_clean_dq1_8gpu/checkpoint-500000 \
  --host 127.0.0.1 --port 7860 \
  --robot-control-url http://ROBOT_IP:8090
```

Open `http://127.0.0.1:7860/` and select `Robot bridge / mirror`. The page sends
prompt and reference-publish requests and shows read-only robot diagnostics;
the local MJCF stage is not used as a physical-state display.

The bridge's `/play` only controls reference publishing. It is not the robot's
low-level play transition and it does not enter tracking. On the robot, first
enter low-level play, then press `r` in
`python scripts/deployment/t2_eqd_robot_launcher.py` to enter tracking.

`/play` returns an error unless the bridge was started with `--allow-play`.
Changing the prompt replaces only future reference frames; already published
frames are never rewritten. RTC options are available with `--rtc`,
`--rtc-overlap-frames`, `--rtc-frozen-frames`, and `--rtc-ramp-rate`.

## Stop and evidence

Stop the bridge and EQD launcher with `Ctrl-C`; stop the GR00T server through
its tmux pane or `PolicyClient.kill_server()`. Check listeners before claiming
the deployment is stopped:

```bash
ss -ltnp | rg ':5555|:5556|:7860|:8090'
```

Software preflight and latency numbers do not prove physical execution. Keep
the robot in a safe support setup and perform the mode/ARM handoff manually.

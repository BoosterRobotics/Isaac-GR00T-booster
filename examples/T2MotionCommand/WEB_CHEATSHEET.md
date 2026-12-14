# T2 Text-to-Motion Web Cheatsheet

This local service supports two rollout modes with the root-position checkpoint:

```text
simulate=true:  text + 6 x 71D state -> GR00T checkpoint-500000
               -> EQD ONNX -> MuJoCo T2 plant -> MJCF render

simulate=false: text + 6 x 71D state -> GR00T checkpoint-500000
               -> predicted joints + root pose -> kinematic MJCF render
```

The local rollout itself stays simulation-only or kinematic-only. An optional
Robot Bridge panel can send prompt/play/stop/reset commands through the server
to a robot-side bridge URL. In `Robot bridge / mirror`, the stage renders the
measured robot pose from `/prediction` and overlays the latest 40-frame GR00T
reference as a transparent MJCF ghost; this is read-only visualization. The
checkpoint outputs joint position (31), joint velocity (31), root orientation
(6), and root position (3).
The older `checkpoint-400000` has no root-position output and therefore supports
only `simulate=true`.

Playback emulates the deployment timing contract: EQD and MuJoCo run in a
server-side 50 Hz control thread, GR00T replans in a separate inference thread,
and the browser polls the latest rendered state at 25 Hz. A prompt update queues
a new plan without pausing control; policy frames made stale by inference latency
are skipped before the new suffix is applied.

After each full prediction/replan, the stage can overlay the next 40 poses as a
transparent MJCF render. This is a local preview of the server-side reference
chunk, not the robot's measured pose or a second physics rollout. The bridge
panel separately shows measured/reference waist, hip, and knee diagnostics when
the deployed bridge has the read-only `/prediction` support.

Each rollout selects one inference schedule. `fixed_frequency` keeps the existing
interval-based suffix replacement. `realtime_chunking` uses GR00T's normalized
action-tail inpainting, reads the latest state after each completed inference,
and applies the newest result as soon as its execution alignment is valid. RTC
defaults are 20 overlap frames, 4 frozen frames, and ramp rate 6.0.

## Recommended launch

Run from the repository root. The command uses the 500k root-position checkpoint,
feeds MuJoCo state back for simulated rollouts, derives velocity from 20 ms state
differences, and disables action-output clipping. The controller file must contain
the versioned `t2_eqds` control contract; the original metadata-free ONNX is rejected.

Create the metadata-bearing copy once, preserving the original ONNX:

```bash
/home/ubuntu/projects/Isaac-GR00T/.venv/bin/python \
  scripts/deployment/embed_t2_eqd_onnx_contract.py
```

To deploy a different controller, embed its contract first and rebuild the
self-contained robot package. The package contains the bridge and controller
ONNX, but not the GR00T checkpoint or a TensorRT engine:

```bash
/home/ubuntu/projects/Isaac-GR00T/.venv/bin/python \
  scripts/deployment/embed_t2_eqd_onnx_contract.py \
  --input checkpoints/NEW_CONTROLLER.onnx \
  --output checkpoints/NEW_CONTROLLER.t2-eqds-contract-v2.onnx
/home/ubuntu/projects/Isaac-GR00T/.venv/bin/python \
  scripts/deployment/build_t2_robot_bundle.py \
  --controller-onnx checkpoints/NEW_CONTROLLER.t2-eqds-contract-v2.onnx \
  --output dist/t2_booster_robot_bundle_rtlookahead.tar.gz
```

```bash
tmux kill-session -t t2_t2m_web 2>/dev/null || true
tmux new-session -d -s t2_t2m_web -c "$PWD"
tmux send-keys -t t2_t2m_web:0 \
  "/home/ubuntu/projects/Isaac-GR00T/.venv/bin/python \
  scripts/deployment/t2_text_to_motion_web.py \
  --model-path checkpoints/t2_motion_command_t2m_bones_seed_clean_dq1_8gpu/checkpoint-500000 \
  --mjcf-path /home/ubuntu/projects/IM_retargeter/assets/booster_t2_v1p2/T2_v1p2_31dof.xml \
  --controller-onnx checkpoints/2026-08-14_19-30-55_t2_f10d1a1_seed-v1-v3_eqd_large-dr_16kX8_exp13-5_s11_model_82400.t2-eqds-contract-v2.onnx \
  --controller-python /home/ubuntu/projects/unidentified-flying-objects/.venv/bin/python \
  --gr00t-state-source mujoco \
  --gr00t-velocity-source difference \
  --no-action-output-clip \
  --actuator-delay-mode none" Enter
```

Open <http://127.0.0.1:7860/> on the host. From another machine, forward the
loopback-only service over SSH:

```bash
ssh -L 7860:127.0.0.1:7860 ubuntu@HOST
```

Then open <http://127.0.0.1:7860/> locally.

## Web control for the real robot

The browser talks only to the web service on the server. The web service
proxies Robot Bridge commands to `ROBOT_IP:8090`; GR00T inference for the robot
is still served on `SERVER_IP:5555` and is called by the robot-side bridge.
The local web process also keeps its own preview/controller state so the next
40 predicted frames can be rendered as transparent ghosts.

### 1. Copy the packaged robot bundle

The latest realtime-lookahead bundle already contains the 82400 controller
ONNX; do not copy a second ONNX or a server-built TensorRT engine:

```bash
sha256sum dist/t2_booster_robot_bundle_rtlookahead.tar.gz
scp -p dist/t2_booster_robot_bundle_rtlookahead.tar.gz \
  booster@ROBOT_IP:/home/booster/
ssh booster@ROBOT_IP
mkdir -p ~/deploy_82400
tar -xzf ~/t2_booster_robot_bundle_rtlookahead.tar.gz -C ~/deploy_82400
export BOOSTER_ROOT="$HOME/deploy_82400/booster_deploy_t2"
cd "$BOOSTER_ROOT"
python -m pip install -r scripts/deployment/t2_robot_requirements.txt
sha256sum models/controller.t2-eqds-contract-v2.onnx
```

### 2. Start GR00T on the server

Run this in a server tmux pane. The robot bridge must be able to reach TCP
5555:

```bash
cd /home/ubuntu/projects/Isaac-GR00T
tmux kill-session -t t2_gr00t 2>/dev/null || true
tmux new-session -d -s t2_gr00t -c "$PWD"
tmux send-keys -t t2_gr00t:0 \
  "/home/ubuntu/projects/Isaac-GR00T/.venv/bin/python \
  gr00t/eval/run_gr00t_server.py \
  --model-path checkpoints/t2_motion_command_t2m_bones_seed_clean_dq1_8gpu/checkpoint-500000 \
  --embodiment-tag BOOSTER_T2_MOTION_COMMAND \
  --device cuda --host 0.0.0.0 --port 5555 --offline" Enter
```

From the robot, check the route before starting the bridge:

```bash
nc -vz SERVER_IP 5555
```

### 3. Start the robot controller and bridge

After the normal mechanical safety handoff, start the EQD launcher in one
robot terminal:

```bash
cd "$BOOSTER_ROOT"
python scripts/deployment/t2_eqd_robot_launcher.py \
  --run --allow-real-robot
```

In a second robot terminal, expose only the control API to the server LAN and
keep the bridge in hold until the browser sends Play:

```bash
cd "$BOOSTER_ROOT"
python scripts/deployment/t2_gr00t_robot_bridge.py \
  --policy-host SERVER_IP \
  --policy-port 5555 \
  --inference-schedule realtime \
  --control-host 0.0.0.0 \
  --control-port 8090 \
  --allow-play
```

Check the bridge from the server before opening the browser:

```bash
curl -sS http://ROBOT_IP:8090/status | jq
```

### 4. Start the web control panel

Run this on the server. The `--robot-control-url` option may be omitted if the
URL will be entered in the Robot Bridge panel manually:

```bash
cd /home/ubuntu/projects/Isaac-GR00T
tmux kill-session -t t2_t2m_web 2>/dev/null || true
tmux new-session -d -s t2_t2m_web -c "$PWD"
tmux send-keys -t t2_t2m_web:0 \
  "/home/ubuntu/projects/Isaac-GR00T/.venv/bin/python \
  scripts/deployment/t2_text_to_motion_web.py \
  --model-path checkpoints/t2_motion_command_t2m_bones_seed_clean_dq1_8gpu/checkpoint-500000 \
  --mjcf-path /home/ubuntu/projects/IM_retargeter/assets/booster_t2_v1p2/T2_v1p2_31dof.xml \
  --controller-onnx checkpoints/2026-08-14_19-30-55_t2_f10d1a1_seed-v1-v3_eqd_large-dr_16kX8_exp13-5_s11_model_82400.t2-eqds-contract-v2.onnx \
  --controller-python /home/ubuntu/projects/unidentified-flying-objects/.venv/bin/python \
  --gr00t-state-source mujoco \
  --gr00t-velocity-source difference \
  --no-action-output-clip \
  --actuator-delay-mode none \
  --robot-control-url http://ROBOT_IP:8090 \
  --host 127.0.0.1 --port 7860" Enter
```

Open <http://127.0.0.1:7860/>. Select one execution target at the top of the
left panel: `Local MuJoCo preview` or `Robot bridge / mirror`. The same
Generate/Publish, Play/Stop refs, and Reset buttons change meaning with that
target. Robot mode only sends prompt/reference-publish requests and reads the
robot-side state/reference chunk; it does not replace the robot launcher.

For the physical path, first put the robot into low-level play, then press `r`
in `python scripts/deployment/t2_eqd_robot_launcher.py` to enter tracking. The
web UI deliberately does not synthesize that `r` event or claim that bridge
reference publishing has started physical tracking.

For a browser on another machine, keep the web service bound to loopback and
use an SSH tunnel:

```bash
ssh -L 7860:127.0.0.1:7860 ubuntu@SERVER_IP
```

Then open <http://127.0.0.1:7860/> on that machine.

## Operate the tmux service

```bash
# Attach; detach with Ctrl-b, then d.
tmux attach -t t2_t2m_web

# Inspect recent logs without attaching.
tmux capture-pane -pt t2_t2m_web:0 -S -80

# Stop the web process and its renderer/controller children, retaining the shell.
tmux send-keys -t t2_t2m_web:0 C-c

# Remove the stopped tmux session if it is no longer needed.
tmux kill-session -t t2_t2m_web
```

The Python process closes its renderer and controller workers on normal
shutdown. Confirm that the service is gone with:

```bash
ss -ltnp | rg ':7860'
```

For the complete deployment, check all listeners:

```bash
ss -ltnp | rg ':5555|:5556|:7860|:8090'
```

## Status and API

```bash
curl -sS http://127.0.0.1:7860/api/status | jq '{
  status,
  error,
  model_path,
  motion_controller,
  controller_simulator,
  simulate,
  execution_mode,
  gr00t_state_source,
  gr00t_velocity_source,
  clip_action_output,
  controller_control_contract,
  controller_actuator_delay_mode,
  cursor,
  execution_frame,
  chunk_cursor,
  inference_schedule,
  rtc_plan_ready,
  horizon
}'
```

Start and pause the independent 50 Hz control loop:

```bash
curl -sS -H 'Content-Type: application/json' \
  -d '{"playing":true}' \
  http://127.0.0.1:7860/api/play

curl -sS -H 'Content-Type: application/json' \
  -d '{"playing":false}' \
  http://127.0.0.1:7860/api/play
```

Fetch only the latest frame and runtime telemetry. This endpoint omits the full
trajectory and is intended for 25 Hz polling:

```bash
curl -sS http://127.0.0.1:7860/api/frame | jq '{
  cursor,
  playing,
  replan_pending,
  replan_latency_frames,
  control_rate_hz,
  control_deadline_misses
}'
```

With a rollout already active, set `continue_from_current=true` to switch the
prompt asynchronously while the control loop keeps running.

Start a rollout with a 40-frame model horizon and replan after every 10
executed frames:

```bash
curl -sS -X POST http://127.0.0.1:7860/api/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "walk forward",
    "seed": 42,
    "denoising_steps": 4,
    "replan_interval_frames": 10,
    "inference_schedule": "fixed_frequency",
    "continue_from_current": false,
    "simulate": true
  }' > /tmp/t2_generate.json
```

Start a pure kinematic rollout by setting `simulate` to `false`. This bypasses
the EQD controller and MuJoCo plant and renders the predicted root trajectory:

```bash
curl -sS -X POST http://127.0.0.1:7860/api/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "walk forward",
    "seed": 42,
    "denoising_steps": 4,
    "replan_interval_frames": 10,
    "continue_from_current": false,
    "simulate": false
  }' > /tmp/t2_kinematic.json
```

`simulate` is fixed for one rollout. Keep the same value when
`continue_from_current=true`; reset or start a new rollout before changing it.

Use RTC instead of a fixed interval when the model's normalized action tail
should constrain the next chunk. The horizon remains 40 frames; the
`rtc_overlap_frames` and `rtc_frozen_frames` values must satisfy
`0 <= frozen < overlap < 40`:

```bash
curl -sS -X POST http://127.0.0.1:7860/api/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "walk forward",
    "seed": 42,
    "denoising_steps": 4,
    "inference_schedule": "realtime_chunking",
    "rtc_overlap_frames": 20,
    "rtc_frozen_frames": 4,
    "rtc_ramp_rate": 6.0,
    "continue_from_current": false,
    "simulate": true
  }' > /tmp/t2_rtc.json
```

`execution_frame` is monotonic; `chunk_cursor` is the local cursor inside the
current 40-frame chunk. `rtc_plan_ready` is only transient when a result arrives
before its current execution alignment is valid.

When playback is paused, manually advance physics and trigger replanning when
an interval boundary is crossed:

```bash
curl -sS -X POST http://127.0.0.1:7860/api/step \
  -H 'Content-Type: application/json' \
  -d '{"frames": 10}' > /tmp/t2_step.json
```

Queue a prompt change without pausing playback or discarding the executed prefix:

```bash
curl -sS -X POST http://127.0.0.1:7860/api/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "stop walking and wave with both hands",
    "seed": 42,
    "denoising_steps": 4,
    "replan_interval_frames": 10,
    "continue_from_current": true,
    "simulate": true
  }' > /tmp/t2_prompt_switch.json
```

Reset the rollout and MuJoCo plant:

```bash
curl -sS -X POST http://127.0.0.1:7860/api/reset \
  -H 'Content-Type: application/json' \
  -d '{}'
```

## A/B switches

The recommended launch above is the current clean baseline. Change one switch
at a time when comparing behavior:

| Question | Baseline | Alternative |
| --- | --- | --- |
| GR00T feedback state | `--gr00t-state-source mujoco` | `--gr00t-state-source reference` |
| Joint/root velocity | `--gr00t-velocity-source difference` | `--gr00t-velocity-source direct` |
| Action decode | `--no-action-output-clip` | omit the flag to clip normalized values to `[-1, 1]` |
| Rollout execution | request `"simulate": true` | request `"simulate": false` for root-position kinematics |

`replan_interval_frames` is independent of the model's 40-frame output
horizon. Values from 1 through 40 are accepted; 10 frames is 0.2 seconds at
50 Hz.

## Diagnostics

Teacher-force the 400k policy from exact rows in the supplied 105D training
parquet. The prompt is intentionally user-supplied because the standalone
parquet does not contain its task text:

```bash
.venv/bin/python scripts/deployment/track_t2_training_sample.py \
  --parquet demo_data/episode_000000.parquet \
  --prompt 'walk forward' \
  --starts 0,100,300,500 \
  --no-clip \
  --output /tmp/t2_track_ep0.json
```

Replay an exported web trajectory through the training-style MJLab plant:

```bash
/home/ubuntu/projects/unidentified-flying-objects/.venv/bin/python \
  scripts/deployment/replay_t2_web_trajectory_mjlab.py \
  /tmp/t2_web_trajectory.json \
  --output /tmp/t2_web_mjlab.npz \
  --delay-mode none
```

The web JSON accepted by the replay tool may be either a raw trajectory object
or an API snapshot containing a top-level `trajectory` field.

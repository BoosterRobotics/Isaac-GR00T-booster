# Booster T2 Motion-Token

[English](README.md) | [简体中文](README.zh-CN.md)

This example adds the T2 modality configuration and Portal token adapter to
upstream Isaac-GR00T.

## Sample Rollouts

Each video is shown at **1× speed (not sped up)**.

The table uses reduced-frame-rate GIF previews at the original speed instead of an embedded
video player. Click a preview or "View/download MP4" to access the original video.

| Task | Playback speed | GIF preview and original video |
| --- | --- | --- |
| Pick up the green toy on the bed, walk to the front of the basket, and put it in the basket. | 1× (not sped up) | [![Pick up the green toy and put it in the basket](../../media/booster-t2-pick-up-green-toy.gif)](../../media/booster-t2-pick-up-green-toy.mp4) · [View/download MP4](../../media/booster-t2-pick-up-green-toy.mp4) |
| Pick up the yellow toy on the bed and put it in the basket. | 1× (not sped up) | [![Pick up the yellow toy and put it in the basket](../../media/booster-t2-pick-up-yellow-toy.gif)](../../media/booster-t2-pick-up-yellow-toy.mp4) · [View/download MP4](../../media/booster-t2-pick-up-yellow-toy.mp4) |
| Pull the bedsheet taut. | 1× (not sped up) | [![Pull the bedsheet taut](../../media/booster-t2-pull-bedsheet-taut.gif)](../../media/booster-t2-pull-bedsheet-taut.mp4) · [View/download MP4](../../media/booster-t2-pull-bedsheet-taut.mp4) |

## Data Collection

Record your own T2 demonstrations through teleoperation and convert them to the
GR00T-compatible LeRobot format. The collection and conversion tools are in the
[Booster whole-body teleoperation repository](https://gitee.com/booster_robotics/booster_whole_body_teleoperation.git).

**Use the same robot-side motion control policy for data collection and
deployment.**

For a reference on the expected LeRobot format, see the
[sample dataset](https://huggingface.co/datasets/BoosterRobotics/Isaac-GR00T-Booster-T2-Hello-World-Data).

## Fine-tuning

Fine-tune the GR00T N1.7 base model on your own converted LeRobot dataset.
Run from the repository root and adjust the paths and training options for
your setup.

The example uses three RGB views (`ego_view`, `wrist_left`, `wrist_right`),
robot and end-effector state, and 40 future action frames. Each frame has a 64D
motion token plus a 6D Revo2 action or a 1D EG2 action per side. Training-time
RTC is enabled with a maximum delay of 8.

Use `NEW_EMBODIMENT` for Revo2 and `BOOSTER_T2_MOTION_TOKEN_EG2` for EG2. Both
configurations read the measured position, velocity, and effort on each side.
When the export includes validity flags, training zeros invalid state fields
after normalization and masks invalid commands out of the action loss.

```bash
USE_WANDB=0 \
bash examples/finetune.sh \
  --base-model-path /path/to/GR00T-N1.7-3B \
  --dataset-path /path/to/your/t2_lerobot_dataset \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path examples/T2MotionToken/t2_motion_token_config.py \
  --output-dir outputs/t2_motion_token \
  --state-dropout-prob 0 \
  -- \
  --use_training_time_rtc \
  --rtc_max_delay 8
```

For mixed training, set `--dataset-path /path/to/revo2:/path/to/eg2` and
`--embodiment-tag NEW_EMBODIMENT,BOOSTER_T2_MOTION_TOKEN_EG2` in the command
above. List the tags in dataset order. A mixed checkpoint shares the backbone
and diffusion model and uses a separate projector and normalization statistics
for each hardware type. Use the same motion-token representation across
all datasets intended for the same robot-side decoder.

## Deployment

Use the same motion control policy ONNX as in data collection.

### Server deployment

Follow the [Booster whole-body teleoperation repository](https://gitee.com/booster_robotics/booster_whole_body_teleoperation) for server deployment. The robot launcher detects Revo2 or EG2 over ROS. For an EG2 checkpoint, set `T2_GR00T_EMBODIMENT=BOOSTER_T2_MOTION_TOKEN_EG2` in the GR00T session. Revo2 uses the default embodiment.

### Onboard Jetson Thor on T2

In this setup, GR00T inference and the motion controller both run onboard the T2.
On Thor with JetPack 7.2, `uv`, and `tmux`, run the following from the GR00T repository root.
Run the installer once, then activate the environment in each new shell.
Set `T2_TELEOP_ROOT` to the local checkout of the teleoperation repository and
`T2_GR00T_MODEL` to your fine-tuned checkpoint directory. Set the same long random
`T2_WEB_CONTROL_TOKEN` in the GR00T and motion control sessions to enable the web controls.

```bash
bash scripts/deployment/thor/install_inference_deps.sh

source .venv-inference/bin/activate
source scripts/activate_thor.sh
export T2_GR00T_PYTHON="$PWD/.venv-inference/bin/python"
export T2_TELEOP_ROOT="/path/to/booster_whole_body_teleoperation"
export T2_GR00T_MODEL="/path/to/finetuned_t2_checkpoint"
export T2_WEB_CONTROL_TOKEN="<shared_random_secret>"
bash scripts/deployment/start_t2_motion_token.sh "127.0.0.1" "<task_instruction>"
```

After starting GR00T, follow the teleoperation repository's instructions to start the
motion controller with `SERVER_IP` set to `127.0.0.1`. Use the same EG2 settings above when applicable.
Open `http://<robot_ip>:8090/` and select the motion control policy used for data collection.
Thor defaults to inference-only mode. TensorRT builds and verifies engines from the first
camera observation when needed, then reuses the verified cache on subsequent starts.
If backbone or processor assets are missing locally, set `T2_GR00T_OFFLINE=0` to download them.
[Detailed Thor setup](../../scripts/deployment/README.md#minimal-online-inference-tensorrt-included)

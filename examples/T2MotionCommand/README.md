# Booster T2 Training

## Default T2 configuration

Use `t2_eqds_motion_token_hand_obs_current_state_config.py` as the baseline for
new T2 configurations. The default contract is:

- Video: `ego_view`, `wrist_left`, and `wrist_right` at the current timestep.
- State: one current frame (`delta_indices=[0]`), with 71D body proprioception
  plus left/right hand position, velocity, and effort (36D).
- Action: 40 frames of `motion_token` (64D), `hand_left` (6D), and
  `hand_right` (6D), registered as `NEW_EMBODIMENT`.
- Training-time RTC (TTRTC): enabled, maximum prefix delay 8, with prefix loss
  masking. State dropout remains `0.2`; motion-command auxiliary losses are off.

Modality layout and model training options are separate: the Python config
defines observations/actions, while `training_defaults.sh` supplies the common
T2 defaults and RTC CLI arguments. Non-T2 finetuning defaults are unchanged.

## Default training entrypoint

`scripts/train_t2.sh` handles both single datasets and colon-separated mixtures.
It validates metadata, hand channel mappings, statistics, and camera shapes,
then launches `examples/finetune.sh`. Hugging Face loading is offline by default;
W&B credentials must come from the runtime environment.

```bash
DATASET_PATH=data/t2_toys DRY_RUN=1 bash scripts/train_t2.sh

DATASET_PATH=data/t2_toys \
OUTPUT_DIR=outputs/t2_finetune/my_current_state_ttrtc_run \
bash scripts/train_t2.sh
```

Defaults are four GPUs, global batch 64, 40,000 steps, and a checkpoint every
20,000 steps. `NUM_GPUS`, `GLOBAL_BATCH_SIZE`, `MAX_STEPS`, `SAVE_STEPS`,
`BASE_MODEL_PATH`, `OUTPUT_DIR`, and `MODALITY_CONFIG_PATH` remain overridable.
For mixtures, pass `DATASET_PATH=path/to/first:path/to/second`; the default
`DS_WEIGHTS_ALPHA=0.0` gives equal dataset sampling weights.

`train_t2_toys_training_time_rtc.sh` and
`train_t2_mixed_training_time_rtc.sh` are thin compatibility presets for the
existing 20k toys and 60k mixed-data runs. They retain their dataset paths,
batch sizes, save intervals, ports, and output directories, but share the same
configuration, validation, and training code.

Set `TRAINING_TIME_RTC=0` for an RTC-off ablation, `RTC_MAX_DELAY` to an integer
from 0 to 39, or `RTC_MASK_LOSS=0` to include the known prefix in the loss.
`STATE_DROPOUT_PROB=0.0` selects an explicit no-dropout ablation.

### RECAP outcome-conditioned training

Pass `--recap` to train with the binary-outcome RECAP-style condition while
retaining both successful and failed episodes. The dataset loader treats only
an episode whose normalized `outcome` is exactly `failure` as failed; missing,
`unreviewed`, `success`, and other outcome values are treated as successful.
Do not combine `--recap` with `--exclude-failed-episodes` or
`--successful-episodes-only`, because RECAP needs both outcome groups:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
NUM_GPUS=4 \
GLOBAL_BATCH_SIZE=128 \
GRADIENT_ACCUMULATION_STEPS=1 \
MAX_STEPS=60000 \
SAVE_STEPS=10000 \
DS_WEIGHTS_ALPHA=0.0 \
USE_WANDB=0 \
BASE_MODEL_PATH="$PWD/checkpoints/GR00T-N1.7-3B" \
DATASET_PATH="data/t2_20261020:data/t2_20261021:data/t2_20261022:data/t2_20261023" \
OUTPUT_DIR="$PWD/outputs/t2_finetune/3task_4gpu_bs128_60k_recap" \
bash scripts/train_t2.sh --recap
```

The launcher checks the FFmpeg runtime and prepares the CUDA compiler
environment before multi-GPU training. Set `FFMPEG_RUNTIME_DIR` or
`FFMPEG_RUNTIME_ARCHIVE` when the machine does not use the shared default
runtime. RECAP logs `recap_value_loss`, `recap_value_mae`, and the fraction of
samples with an advantage above `RECAP_ADVANTAGE_THRESHOLD`.

The task runner `scripts/run_t2_finetune_task.sh` and
`t2_finetune_task_template.yaml` default to the same current-state motion-token
configuration and TTRTC settings. Legacy onboard motion-command training is
still available with an explicit `T2_TARGET=motion_command`.

## Legacy motion-command workflow

The remaining sections describe Bones-Seed motion-command pretraining, not the
default motion-token/hand workflow. Its `train_8gpu.sh` entrypoint intentionally
keeps the original dataset, embodiment, history, and physics auxiliary losses;
it shares the T2 RTC defaults but must not use motion-token modality metadata.
Older modality files remain available for reproducing distinct data contracts
and temporal-context ablations, rather than as defaults for new experiments.

For the local checkpoint-400000 interactive MuJoCo service, see
[WEB_CHEATSHEET.md](WEB_CHEATSHEET.md). That service targets the earlier
105D-state/68D-action checkpoint contract documented in the cheatsheet, not
the 71D state-history contract described below.

For the physics-aux smooth-L1 checkpoint at step 500000, see
[WEB_CHEATSHEET_PHYSICS_AUX.md](WEB_CHEATSHEET_PHYSICS_AUX.md).

This path trains a no-vision policy directly from retargeted Bones Seed motions:

```text
text + six x 71D proprioception -> GR00T -> 40 x 71 motion references
                                      -> optional position-difference joint velocity
                                      -> deterministic 680D packer (root position omitted)
                                      -> supplied EQD controller -> joint targets
```

Each predicted reference frame is joint position (31), joint velocity (31),
canonical root orientation (6), and an auxiliary current-root-frame position (3).
Joint velocity participates directly in the 71D flow-matching objective and also
provides the target for the position-difference velocity consistency loss. Runtime
consumers may use the direct velocity output or derive a position-consistent value;
the command-line MuJoCo evaluator currently uses the latter.
The position trajectory is stored by the evaluation harness for optional
rendering, but is intentionally omitted from the EQD controller input. It does
not use MJLab rollout data, FSQ
tokens, domain randomization, dataset cycles, or a collection daemon. MJLab and
the supplied Booster controller are only used later for closed-loop evaluation.

## Legacy data contract

The existing `bones_seed_lerobot` dataset remains the source dataset. Its
Parquet files stay in the original 68D/105D storage layout; the T2 modality
configuration selects the 71D state subset and adds root position through a
sidecar. This avoids rewriting the converted Parquet corpus.

The high-level state is ordered as default-relative joint position (31), joint
velocity (31), root orientation relative to startup yaw (6), and base angular
velocity in the current root frame (3). Six frames are sampled at offsets
`[-50, -40, -30, -20, -10, 0]` from a 50 Hz ring buffer; the first observed
frame is repeated until one second of history is available. Joint fields use
`POLICY_JOINT_NAMES`, and the orientation is the first two rotation-matrix
columns in the controller's row-major layout. Random world-yaw augmentation is
disabled by default in all built-in T2 and EQDS example configurations. To opt in
for explicit motion-command targets, set `random_yaw_rotation_6d_keys` on both the
state and action modalities so their orientations share the same rotation. Do not
enable state-only yaw augmentation for motion-token targets unless the token
representation has been verified to be yaw-invariant. T2 training follows the
generic GR00T finetune default of `state_dropout_prob=0.2`; override it with
`STATE_DROPOUT_PROB=0.0` only for an explicit no-dropout ablation.

The reconstruction objective uses Smooth L1, projects predicted 6D rotations onto
SO(3), applies root-orientation and derived angular-velocity losses, and evaluates
FK points in the chunk's frame-0 root coordinate system. No root angular-velocity
output slot is added. Fixed evaluation reports orientation RMSE in degrees and
root angular velocity RMSE in degrees per second every 100,000 optimizer steps by
default.

At runtime the adapter finite-differences predicted joint positions at 50 Hz,
takes the next ten predicted frames, converts canonical
root orientation to orientation relative to the current robot root, and packs
`10 x (joint_pos + joint_vel) + 10 x root_orientation_6d = 680`. It maintains
the controller's term-major 990D state history and applies the returned residual
around the first reference pose. There is no learned decoder.

The converter preserves per-frame temporal descriptions, falling back to the
motion-level description only in annotation gaps. Frames covered by atomic
events lasting at least 10 seconds are excluded. Each remaining contiguous
region becomes one episode, so a 40-frame action chunk cannot cross an excluded
region or episode boundary. There is no validation split.

## Enrich an existing dataset

Run this once against the existing conversion. It reads only the source NPZ
root poses and writes memory-mapped `root_position/chunk-*.npy` files plus
metadata/statistics. It does not rewrite any Parquet file:

```bash
/home/liuxinpeng/isaac-groot-venv/bin/python \
  scripts/add_t2_root_position_sidecar.py \
  --dataset outputs/t2_motion_command/bones_seed_lerobot \
  --motion-root /Workspace2/hanjunwei/gitRepo/IM_retargeter/outputs2/Bones-npz
```

The sidecar is activated only after all chunks and statistics have been
written. The training loader memory-maps only the requested chunk.

## Prepare a new dataset (optional)

```bash
/home/liuxinpeng/isaac-groot-venv/bin/python \
  scripts/prepare_bones_seed_t2_motion_command_dataset.py \
  --workers 16
```

The optional full converter writes
`outputs/t2_motion_command/bones_seed_lerobot_t2m` by default.
Conversion writes normalization statistics once in the same atomic output.
Full-data moments and extrema are exact; q01/q99 use a deterministic one-in-100
frame sample to keep memory bounded.

For a small conversion smoke check, use a different output path:

```bash
/home/liuxinpeng/isaac-groot-venv/bin/python \
  scripts/prepare_bones_seed_t2_motion_command_dataset.py \
  --max-motions 32 \
  --output /tmp/t2_motion_command_smoke
```

## Train

The launcher starts from `checkpoints/GR00T-N1.7-3B` and keeps the language and
vision backbones frozen while training the projector and action stack. It defaults
to eight GPUs, global batch 768 (96 per GPU), 500k steps, resumable checkpoints
every 20k steps, and inference-only deployment checkpoints every 100k steps. Joint
velocity is included in raw flow matching. In addition, every batch uses a one-step
reconstruction for joint-velocity consistency, root height, root xy trajectory,
and batched T2 FK losses. FK evaluates every fourth predicted frame to keep its
cost small relative to the VLA forward. The complete reconstruction/FK loss kernel
is compiled with TorchInductor by default using fixed-shape graphs. A deterministic
768-sample subset, with fixed flow noise/time, is evaluated every 100k optimizer
steps and logs every loss plus physical RMSE metrics.

```bash
bash examples/T2MotionCommand/train_8gpu.sh
```

Override any setting through the corresponding environment variable, for
example `GLOBAL_BATCH_SIZE=640`, `DATALOADER_NUM_WORKERS=8`, or one of the
`MOTION_AUX_*_WEIGHT` variables. Set `MOTION_AUX_COMPILE=0` only when debugging
an environment-specific compiler failure; this falls back to the eager loss
implementation without changing checkpoint contents or loss semantics.

The eight-RTX-4090 task uses global batch 128 (16 per GPU) with six gradient
accumulation passes, preserving an effective batch of 768 per optimizer step.
The H20 launcher remains at global batch 768 with one pass.

## Small task YAMLs

New onboard fine-tunes should start from
[`t2_finetune_task_template.yaml`](../../t2_finetune_task_template.yaml). The
YAML contains only resources, the `/Workspace2/liuxinpeng` mount, and an
experiment block with four values to edit:

```yaml
export T2_TARGET=motion_command   # or motion_token
export DATASET_PATH=/workspace/project/Isaac-GR00T/outputs/<dataset>
export BASE_MODEL_PATH=/workspace/project/Isaac-GR00T/<checkpoint>
export OUTPUT_DIR=/workspace/project/Isaac-GR00T/outputs/<new-run>
```

`motion_command` selects `t2_eqds_motion_command_config.py` and trains
68+6+6 action dimensions; `motion_token` selects
`t2_eqds_motion_token_config.py` and trains 64+6+6. If the command target is
pointed at an onboard export containing `telemetry.policy_motion_cmd` (680D),
the runner creates a task-local metadata view under `/tmp` and leaves the
source Parquet/video files untouched. Runtime extraction, offline Hugging Face
cache setup, FFmpeg/CUDA probes, and dataset validation are centralized in
`scripts/run_t2_finetune_task.sh`; `WANDB_API_KEY` must be injected by the task
environment and is never written to the YAML.

The task YAML for this run initializes from the verified base checkpoint rather
than the completed motion checkpoint:

```bash
BASE_MODEL_PATH=checkpoints/GR00T-N1.7-3B \
OUTPUT_DIR=outputs/t2_motion_command/pretrain_t2m_physics_aux_smooth_l1_from_groot_8gpu \
EXPERIMENT_NAME=t2_motion_command_t2m_bones_seed_clean_dq1_physics_aux_smooth_l1_from_groot_8gpu \
bash examples/T2MotionCommand/train_8gpu.sh
```

`BOOSTER_T2_MOTION_COMMAND_WITH_HANDS` reserves left/right seven-dimensional
hand state and action groups on the same projector slot. A later hand
post-training run can initialize from the motion checkpoint; the Bones motion
stage does not supervise those dimensions.

## Task submission

`/Workspace/ns-liuxinpeng/projects/t2_motion_command_pretrain.yaml` follows the
v1 task format. It requests one eight-GPU node, mounts `/Workspace2/liuxinpeng`
for runtime archives/cache and the Bones NPZ root for sidecar enrichment. Both
explicit mounts are read-only inside the task. At task startup, the supplied
`isaac-groot-venv-py312-cu128.tar.zst` and
`isaac-groot-python-runtime-py312.tar.zst` are expanded automatically into
the task node's local `/tmp`; no `/home` path is required and no packages are
installed. The Python runtime, Torch, Triton, and temporary-file caches use
`/tmp`; Hugging Face is forced offline against the mounted shared cache.
Training outputs remain under the writable repository mount at
`/workspace/project/Isaac-GR00T/outputs`. Submit the ns-side YAML with the normal
task-submission command or UI.

The mounted paths resolved inside the task are:

```text
checkpoint: /workspace/project/Isaac-GR00T/checkpoints/GR00T-N1.7-3B
dataset:    /workspace/project/Isaac-GR00T/outputs/t2_motion_command/bones_seed_lerobot
motion NPZ: /workspace/project/bones-seed-npz
output:     /workspace/project/Isaac-GR00T/outputs/t2_motion_command/pretrain_t2m_8gpu
```

The task activates the compact root-position sidecar only when it is absent,
validates the checkpoint and augmented dataset contract, and then calls
`train_8gpu.sh`; it does not install dependencies. Override `MAX_STEPS`,
`GLOBAL_BATCH_SIZE`, `OUTPUT_DIR`, or other launcher variables through the task
environment. W&B remains enabled, but `WANDB_API_KEY` must be injected
externally and is not stored in the YAML.

For eight RTX 4090 GPUs, submit
`/Workspace/ns-liuxinpeng/projects/t2_motion_command_physics_aux_8x4090.yaml`.
It uses global batch 128 plus six accumulation passes because each 4090 runs
16 samples per microbatch; the effective optimizer batch remains 768.

## Closed-loop evaluation

Run this with the MJLab environment after a checkpoint exists:

```bash
python scripts/eval_t2_motion_command_text_mujoco.py \
  --model-path <checkpoint> \
  --sim-device cuda:0 \
  --policy-device cuda:0
```

The adapter invokes the controller and simulator at 50 Hz. By default GR00T
replans after executing 10 of its 40 predicted reference frames, which gives a
5 Hz high-level closed loop. Use `--controller-onnx` to override the supplied
15000-step controller and `--controller-device-id 0` to run it with ONNX CUDA.

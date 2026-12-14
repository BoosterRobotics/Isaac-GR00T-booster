# G1 Direct Joint Finetuning and Deployment

This workflow predicts a 40-step chunk of direct 43-DoF Unitree G1 joint
commands. The state and action groups use this fixed order:

| Group | Dimension | Action representation |
|---|---:|---|
| `left_leg` | 6 | Relative |
| `right_leg` | 6 | Relative |
| `waist` | 3 | Absolute |
| `left_arm` | 7 | Relative |
| `right_arm` | 7 | Relative |
| `left_hand` | 7 | Absolute |
| `right_hand` | 7 | Absolute |

The finetuning checkpoint saves its modality config, normalization statistics,
and embodiment mapping under `processor/`. Deployment reads those files
directly, so do not pass `g1_joint_config.py` to the model server.

## Build TensorRT Engines

Use a synthetic observation when the deployment host does not have the
training dataset:

```bash
uv run python scripts/deployment/build_trt_pipeline.py \
  --model-path <joint-checkpoint> \
  --embodiment-tag NEW_EMBODIMENT \
  --synthetic-observation \
  --export-mode full_pipeline \
  --steps export,build,verify \
  --output-dir gr00t_trt_deployment/g1_joint
```

The embodiment must be explicit because a finetuning processor retains the
base checkpoint's other embodiment configs as well as `new_embodiment`.
TensorRT engines are tied to the checkpoint interface, action horizon, batch
size, image grid, GPU architecture, and TensorRT version. Rebuild them when any
of those changes.

## Start the Model Server

PyTorch remains the default:

```bash
uv run python gr00t/eval/run_gr00t_server.py \
  --model-path <joint-checkpoint> \
  --embodiment-tag NEW_EMBODIMENT \
  --device cuda
```

Enable the full TensorRT pipeline explicitly:

```bash
uv run python gr00t/eval/run_gr00t_server.py \
  --model-path <joint-checkpoint> \
  --embodiment-tag NEW_EMBODIMENT \
  --device cuda \
  --trt-engine-path gr00t_trt_deployment/g1_joint/engines \
  --trt-mode n17_full_pipeline
```

Add `--offline` when all model and tokenizer assets are already cached and the
deployment host must not access Hugging Face.

## Runtime Interface

Each request uses one `ego_view` RGB frame, the seven state groups above, and
`annotation.human.task_description`. Batched array shapes are:

```text
video.ego_view:                                [B, 1, H, W, 3] uint8
state.left_leg/right_leg:                      [B, 1, 6] float32
state.waist:                                   [B, 1, 3] float32
state.left_arm/right_arm/left_hand/right_hand: [B, 1, 7] float32
language.annotation.human.task_description:   [B, 1] string
```

The response contains the same seven action groups with shape `[B, 40, D]`.
Relative leg and arm predictions are converted back to absolute joint targets
using the current request state; waist and hand predictions are already
absolute. Apply robot-side joint limits, velocity limits, collision checks, and
an emergency stop before executing any chunk.

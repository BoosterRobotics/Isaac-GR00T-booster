#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$REPO_ROOT/examples/T2MotionCommand/training_defaults.sh"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-$REPO_ROOT/checkpoints/GR00T-N1.7-3B}"
DATASET_PATH="${DATASET_PATH:-$REPO_ROOT/outputs/t2_motion_command/bones_seed_lerobot}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/t2_motion_command/pretrain_t2m_8gpu}"

export NUM_GPUS="${NUM_GPUS:-8}"
export MASTER_PORT="${MASTER_PORT:-50137}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-768}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
export MAX_STEPS="${MAX_STEPS:-500000}"
export SAVE_STEPS="${SAVE_STEPS:-20000}"
export LEARNING_RATE="${LEARNING_RATE:-1e-4}"
export EPISODE_SAMPLING_RATE="${EPISODE_SAMPLING_RATE:-1.0}"
export SHARD_SIZE="${SHARD_SIZE:-1024}"
export NUM_SHARDS_PER_EPOCH="${NUM_SHARDS_PER_EPOCH:-100000}"
export USE_WANDB="${USE_WANDB:-1}"
export COLOR_JITTER_PARAMS=""
export FIXED_EVAL_STEPS="${FIXED_EVAL_STEPS:-100000}"
export MOTION_AUX_VELOCITY_WEIGHT="${MOTION_AUX_VELOCITY_WEIGHT:-1.0}"
export MOTION_AUX_ROOT_HEIGHT_WEIGHT="${MOTION_AUX_ROOT_HEIGHT_WEIGHT:-1.0}"
export MOTION_AUX_ROOT_TRAJECTORY_WEIGHT="${MOTION_AUX_ROOT_TRAJECTORY_WEIGHT:-1.0}"
export MOTION_AUX_ROOT_ORIENTATION_WEIGHT="${MOTION_AUX_ROOT_ORIENTATION_WEIGHT:-1.0}"
export MOTION_AUX_ROOT_ANGULAR_VELOCITY_WEIGHT="${MOTION_AUX_ROOT_ANGULAR_VELOCITY_WEIGHT:-1.0}"
export MOTION_AUX_FK_WEIGHT="${MOTION_AUX_FK_WEIGHT:-1.0}"
export MOTION_AUX_FK_FRAME_STRIDE="${MOTION_AUX_FK_FRAME_STRIDE:-4}"
export MOTION_AUX_ROOT_ANGULAR_VELOCITY_SCALE="${MOTION_AUX_ROOT_ANGULAR_VELOCITY_SCALE:-10.0}"
MOTION_AUX_COMPILE="${MOTION_AUX_COMPILE:-1}"

MOTION_AUX_COMPILE_ARG=()
case "$MOTION_AUX_COMPILE" in
    1) ;;
    0) MOTION_AUX_COMPILE_ARG+=(--no-motion-aux-compile) ;;
    *)
        echo "MOTION_AUX_COMPILE must be 0 or 1, got: $MOTION_AUX_COMPILE" >&2
        exit 1
        ;;
esac

exec bash "$REPO_ROOT/examples/finetune.sh" \
    --base-model-path "$BASE_MODEL_PATH" \
    --dataset-path "$DATASET_PATH" \
    --embodiment-tag BOOSTER_T2_MOTION_COMMAND \
    --output-dir "$OUTPUT_DIR" \
    --experiment-name "${EXPERIMENT_NAME:-t2_motion_command_t2m_bones_seed_8gpu}" \
    --wandb-project "${WANDB_PROJECT:-gr00t-t2-motion-command}" \
    --state-dropout-prob "$STATE_DROPOUT_PROB" \
    --use-percentiles true \
    -- \
    --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
    --no-tune-llm \
    --no-tune-visual \
    --tune-projector \
    --tune-diffusion-model \
    --motion-aux-loss-enabled \
    --motion-aux-velocity-weight "$MOTION_AUX_VELOCITY_WEIGHT" \
    --motion-aux-root-height-weight "$MOTION_AUX_ROOT_HEIGHT_WEIGHT" \
    --motion-aux-root-trajectory-weight "$MOTION_AUX_ROOT_TRAJECTORY_WEIGHT" \
    --motion-aux-root-orientation-weight "$MOTION_AUX_ROOT_ORIENTATION_WEIGHT" \
    --motion-aux-root-angular-velocity-weight "$MOTION_AUX_ROOT_ANGULAR_VELOCITY_WEIGHT" \
    --motion-aux-fk-weight "$MOTION_AUX_FK_WEIGHT" \
    --motion-aux-fk-frame-stride "$MOTION_AUX_FK_FRAME_STRIDE" \
    --motion-aux-root-angular-velocity-scale "$MOTION_AUX_ROOT_ANGULAR_VELOCITY_SCALE" \
    "${MOTION_AUX_COMPILE_ARG[@]}" \
    --fixed-eval-steps "$FIXED_EVAL_STEPS" \
    --fixed-eval-subset-size "$GLOBAL_BATCH_SIZE" \
    --deploy-checkpoint-steps "${DEPLOY_CHECKPOINT_STEPS:-100000}" \
    "${TRAINING_TIME_RTC_ARGS[@]}"

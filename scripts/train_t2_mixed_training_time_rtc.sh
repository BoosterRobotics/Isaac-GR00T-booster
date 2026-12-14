#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DATASET_PATH="${DATASET_PATH:-$REPO_ROOT/data/t2_toys:$REPO_ROOT/data/t2_onboard_20261008_154458_train_final:$REPO_ROOT/data/t2_cloth_1016_lerobot_v21}"
export OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/t2_mixed_toys_onboard_cloth_motion_token_hand_current_state_ttrtc_4x4090_60k}"
export NUM_GPUS="${NUM_GPUS:-4}"
export MASTER_PORT="${MASTER_PORT:-50139}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
export MAX_STEPS="${MAX_STEPS:-60000}"
export SAVE_STEPS="${SAVE_STEPS:-20000}"
export WANDB_PROJECT="${WANDB_PROJECT:-gr00t-t2-mixed-training-time-rtc}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-t2_mixed_toys_onboard_cloth_motion_token_hand_current_state_ttrtc_4x4090_60k}"

exec bash "$REPO_ROOT/scripts/train_t2.sh" "$@"

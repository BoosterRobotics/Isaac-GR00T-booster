#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

VENV_PATH="${VENV_PATH:-/home/liuxinpeng/isaac-groot-venv}"
source "${VENV_PATH}/bin/activate"

export HF_HOME="${HF_HOME:-/Workspace2/liuxinpeng/cache/huggingface}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NUM_GPUS="${NUM_GPUS:-8}"
export MASTER_PORT="${MASTER_PORT:-29531}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
export EPISODE_SAMPLING_RATE="${EPISODE_SAMPLING_RATE:-0.1}"
export MAX_STEPS="${MAX_STEPS:-20000}"
export SAVE_STEPS="${SAVE_STEPS:-5000}"
export USE_WANDB="${USE_WANDB:-1}"

RUN_NAME="${RUN_NAME:-g1_joint_gmr_wbc43_full_finetune_8gpu_20260728}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "${LOG_DIR}"

bash examples/finetune.sh \
    --base-model-path checkpoints/g1_joint_gmr_wbc43_init_from_sonic_full_step20000 \
    --dataset-path /Workspace2/liuxinpeng/g1-joint-gmr-action-wbc43 \
    --modality-config-path examples/G1Joint/g1_joint_config.py \
    --embodiment-tag NEW_EMBODIMENT \
    --output-dir "${OUTPUT_DIR}" \
    --experiment-name "${RUN_NAME}" \
    --wandb-project gr00t-g1-joint \
    -- \
    --tune-llm \
    --tune-visual \
    --learning-rate 1e-5 \
    2>&1 | tee "${LOG_DIR}/${RUN_NAME}.log"

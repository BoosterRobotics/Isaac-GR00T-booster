#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATASET_PATH="${DATASET_PATH:-/Workspace/ns-liuxinpeng/projects/2026-08-07-progress-merged-v2}"
OFFLINE_RL_MANIFEST="${OFFLINE_RL_MANIFEST:-/tmp/g1_progress_awr_manifest.jsonl}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-/Workspace2/liuxinpeng/projects/Isaac-GR00T/outputs/g1_sonic_0729_0730_expert_2gpu_b32_20260731/checkpoint-20000}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/g1_sonic_A_offline_awr_value2k_actor10k_4gpu_b16_20260814}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-unitree_g1_sonic}"

export NUM_GPUS="${NUM_GPUS:-4}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
export MAX_STEPS="${MAX_STEPS:-12000}"
export SAVE_STEPS="${SAVE_STEPS:-1000}"
export LEARNING_RATE="${LEARNING_RATE:-1e-5}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
export USE_WANDB="${USE_WANDB:-1}"
export AWR_CRITIC_WARMUP_STEPS="${AWR_CRITIC_WARMUP_STEPS:-2000}"
export AWR_BC_LOSS_COEF="${AWR_BC_LOSS_COEF:-0.0}"

if [[ ! -f "$OFFLINE_RL_MANIFEST" ]]; then
    echo "Missing offline AWR manifest: $OFFLINE_RL_MANIFEST" >&2
    echo "Build it with scripts/build_progress_awr_manifest.py first." >&2
    exit 1
fi
if [[ ! -d "$BASE_MODEL_PATH" ]]; then
    echo "Missing A checkpoint: $BASE_MODEL_PATH" >&2
    exit 1
fi
for required_file in config.json model.safetensors.index.json model-00001-of-00002.safetensors; do
    if [[ ! -f "$BASE_MODEL_PATH/$required_file" ]]; then
        echo "A checkpoint is incomplete; missing $BASE_MODEL_PATH/$required_file" >&2
        exit 1
    fi
done

exec bash "${REPO_ROOT}/examples/finetune.sh" \
    --base-model-path "$BASE_MODEL_PATH" \
    --dataset-path "$DATASET_PATH" \
    --embodiment-tag "$EMBODIMENT_TAG" \
    --output-dir "$OUTPUT_DIR" \
    --offline-rl-manifest "$OFFLINE_RL_MANIFEST"

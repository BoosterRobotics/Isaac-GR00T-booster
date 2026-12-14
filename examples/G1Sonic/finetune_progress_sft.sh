#!/usr/bin/env bash

set -euo pipefail

if [ "$#" -ne 1 ] || { [ "$1" != "base" ] && [ "$1" != "a" ]; }; then
    echo "Usage: $0 base|a" >&2
    exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATASET_PATH="${DATASET_PATH:-/Workspace/ns-liuxinpeng/projects/2026-08-07-progress-merged-v2}"
PROGRESS_MANIFEST="${PROGRESS_MANIFEST:-/tmp/g1_positive_progress_anchors.jsonl}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-unitree_g1_sonic}"
NUM_GPUS="${NUM_GPUS:-4}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
USE_WANDB="${USE_WANDB:-1}"

if [ "$1" = "base" ]; then
    BASE_MODEL_PATH="${BASE_MODEL_PATH:-${REPO_ROOT}/checkpoints/GR00T-N1.7-3B}"
    OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/g1_sonic_positive_progress_sft_4gpu_b16_20260810}"
    MAX_STEPS="${MAX_STEPS:-20000}"
else
    BASE_MODEL_PATH="${BASE_MODEL_PATH:-/Workspace2/liuxinpeng/projects/Isaac-GR00T/outputs/g1_sonic_0729_0730_expert_2gpu_b32_20260731/checkpoint-20000}"
    OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/g1_sonic_A_positive_progress_sft_4gpu_b16_20260810}"
    MAX_STEPS="${MAX_STEPS:-10000}"
fi
export NUM_GPUS GLOBAL_BATCH_SIZE MAX_STEPS SAVE_STEPS LEARNING_RATE USE_WANDB

if [ ! -f "$PROGRESS_MANIFEST" ]; then
    echo "Missing progress manifest: $PROGRESS_MANIFEST" >&2
    echo "Build it with scripts/build_progress_anchor_manifest.py first." >&2
    exit 1
fi

exec bash "${REPO_ROOT}/examples/finetune.sh" \
    --base-model-path "$BASE_MODEL_PATH" \
    --dataset-path "$DATASET_PATH" \
    --embodiment-tag "$EMBODIMENT_TAG" \
    --output-dir "$OUTPUT_DIR" \
    --progress-anchor-manifest "$PROGRESS_MANIFEST"

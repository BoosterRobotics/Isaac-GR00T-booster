#!/usr/bin/env bash

# Start the two positive-progress SFT runs sequentially when four GPUs are free.
# Stage 1 (experiment 1) runs from GR00T N1.7 in tmux 1:0. After it exits
# successfully, stage 2 (experiment 3) runs from A in tmux 1:2.

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_SCRIPT="${REPO_ROOT}/examples/G1Sonic/finetune_progress_sft.sh"

DATASET_PATH="${DATASET_PATH:-/Workspace/ns-liuxinpeng/projects/2026-08-07-progress-merged-v2}"
PROGRESS_MANIFEST="${PROGRESS_MANIFEST:-/tmp/g1_positive_progress_anchors.jsonl}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${REPO_ROOT}/checkpoints/GR00T-N1.7-3B}"
A_CHECKPOINT="${A_CHECKPOINT:-/Workspace2/liuxinpeng/projects/Isaac-GR00T/outputs/g1_sonic_0729_0730_expert_2gpu_b32_20260731/checkpoint-20000}"

OUTPUT_DIR_BASE="${OUTPUT_DIR_BASE:-${REPO_ROOT}/outputs/g1_sonic_positive_progress_sft_4gpu_b16_20260810}"
OUTPUT_DIR_A="${OUTPUT_DIR_A:-${REPO_ROOT}/outputs/g1_sonic_A_positive_progress_sft_4gpu_b16_20260810}"

TMUX_SESSION="${TMUX_SESSION:-1}"
STAGE1_WINDOW="${STAGE1_WINDOW:-0}"
STAGE2_WINDOW="${STAGE2_WINDOW:-2}"

# The training entry point receives global batch size, so b16 on four cards is 64.
NUM_GPUS=4
GLOBAL_BATCH_SIZE=64
STAGE1_MAX_STEPS="${STAGE1_MAX_STEPS:-20000}"
STAGE2_MAX_STEPS="${STAGE2_MAX_STEPS:-10000}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
USE_WANDB="${USE_WANDB:-1}"
MASTER_PORT="${MASTER_PORT:-29500}"

GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-30}"
GPU_FREE_MEMORY_GIB="${GPU_FREE_MEMORY_GIB:-2}"
GPU_FREE_UTILIZATION="${GPU_FREE_UTILIZATION:-5}"
STATE_ROOT="${STATE_ROOT:-/tmp/g1_progress_sft_scheduler}"
DRY_RUN="${DRY_RUN:-0}"

timestamp() {
    date '+%Y-%m-%d %H:%M:%S'
}

log() {
    printf '[%s] %s\n' "$(timestamp)" "$*"
}

die() {
    printf '[%s] ERROR: %s\n' "$(timestamp)" "$*" >&2
    exit 1
}

trim() {
    local value="$1"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    printf '%s' "$value"
}

require_file() {
    [[ -f "$1" ]] || die "missing file: $1"
}

require_dir() {
    [[ -d "$1" ]] || die "missing directory: $1"
}

validate_integer() {
    [[ "$2" =~ ^[0-9]+$ ]] || die "$1 must be a non-negative integer, got: $2"
}

validate_integer GPU_POLL_SECONDS "$GPU_POLL_SECONDS"
validate_integer GPU_FREE_MEMORY_GIB "$GPU_FREE_MEMORY_GIB"
validate_integer GPU_FREE_UTILIZATION "$GPU_FREE_UTILIZATION"
validate_integer STAGE1_MAX_STEPS "$STAGE1_MAX_STEPS"
validate_integer STAGE2_MAX_STEPS "$STAGE2_MAX_STEPS"
validate_integer SAVE_STEPS "$SAVE_STEPS"
validate_integer MASTER_PORT "$MASTER_PORT"
(( GPU_FREE_UTILIZATION <= 100 )) || die "GPU_FREE_UTILIZATION must be <= 100"

require_file "$TRAIN_SCRIPT"
require_dir "$DATASET_PATH"
require_file "$PROGRESS_MANIFEST"
require_dir "$BASE_MODEL_PATH"
require_dir "$A_CHECKPOINT"

if [[ "$DRY_RUN" != "1" ]]; then
    command -v flock >/dev/null 2>&1 || die "flock is required for scheduler locking"
    mkdir -p "$STATE_ROOT"
    exec 9>"${STATE_ROOT}/scheduler.lock"
    flock -n 9 || die "another scheduler is already running (lock: ${STATE_ROOT}/scheduler.lock)"
fi

if [[ -e "$OUTPUT_DIR_BASE" ]]; then
    die "stage 1 output already exists; choose another OUTPUT_DIR_BASE: $OUTPUT_DIR_BASE"
fi
if [[ -e "$OUTPUT_DIR_A" ]]; then
    die "stage 2 output already exists; choose another OUTPUT_DIR_A: $OUTPUT_DIR_A"
fi

if command -v pgrep >/dev/null 2>&1; then
    existing_training="$(pgrep -af 'finetune_progress_sft\.sh (base|a)' || true)"
    [[ -z "$existing_training" ]] || die "an existing progress SFT process was found:\n$existing_training"
fi

RUN_DIR="${STATE_ROOT}/run_$(date '+%Y%m%d_%H%M%S')_$$"
mkdir -p "$RUN_DIR"
STAGE1_STATUS="${RUN_DIR}/stage1.exit"
STAGE2_STATUS="${RUN_DIR}/stage2.exit"

find_free_gpu_pair() {
    local snapshot compute_output
    if ! snapshot="$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)"; then
        return 2
    fi

    declare -A compute_uuids=()
    if compute_output="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits 2>/dev/null)"; then
        while IFS= read -r uuid; do
            uuid="$(trim "$uuid")"
            if [[ -n "$uuid" && "$uuid" != "N/A" ]]; then
                compute_uuids["$uuid"]=1
            fi
        done <<< "$compute_output"
    else
        # Memory/utilization thresholds remain a conservative fallback if the
        # driver does not expose the compute-app query.
        log "warning: could not query compute processes; using memory/utilization thresholds" >&2
    fi

    local index uuid memory utilization
    local -a free_gpus=()
    while IFS=',' read -r index uuid memory utilization; do
        index="$(trim "$index")"
        uuid="$(trim "$uuid")"
        memory="$(trim "$memory")"
        utilization="$(trim "$utilization")"
        [[ "$index" =~ ^[0-9]+$ ]] || continue
        [[ -n "$uuid" ]] || continue
        [[ "$memory" =~ ^[0-9]+$ && "$utilization" =~ ^[0-9]+$ ]] || continue
        [[ -z "${compute_uuids[$uuid]+busy}" ]] || continue
        if (( memory < GPU_FREE_MEMORY_MIB && utilization <= GPU_FREE_UTILIZATION )); then
            free_gpus+=("$index")
        fi
    done <<< "$snapshot"

    if (( ${#free_gpus[@]} < NUM_GPUS )); then
        return 1
    fi
    local gpu_ids=""
    local index
    for index in "${free_gpus[@]:0:NUM_GPUS}"; do
        gpu_ids+="${gpu_ids:+,}${index}"
    done
    printf '%s\n' "$gpu_ids"
}

wait_for_free_gpu_pair() {
    local label="$1"
    local pair query_status
    while true; do
        if pair="$(find_free_gpu_pair)"; then
            log "$label: selected free GPUs ${pair} (memory < ${GPU_FREE_MEMORY_GIB} GiB, utilization <= ${GPU_FREE_UTILIZATION}%)" >&2
            printf '%s\n' "$pair"
            return 0
        else
            query_status=$?
        fi
        if (( query_status == 2 )); then
            log "$label: nvidia-smi query failed; retrying in ${GPU_POLL_SECONDS}s" >&2
        else
            log "$label: fewer than ${NUM_GPUS} free GPUs; retrying in ${GPU_POLL_SECONDS}s" >&2
        fi
        sleep "$GPU_POLL_SECONDS"
    done
}

tmux_window_exists() {
    tmux list-windows -t "${TMUX_SESSION}:$1" -F '#{window_index}' >/dev/null 2>&1
}

check_target_windows() {
    if ! tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
        return 0
    fi
    tmux_window_exists "$STAGE1_WINDOW" && die "tmux target ${TMUX_SESSION}:${STAGE1_WINDOW} already exists; refusing to overwrite it"
    tmux_window_exists "$STAGE2_WINDOW" && die "tmux target ${TMUX_SESSION}:${STAGE2_WINDOW} already exists; refusing to overwrite it"
}

shell_quote() {
    printf '%q' "$1"
}

build_stage_command() {
    local mode="$1" gpu_ids="$2" max_steps="$3" base_model="$4" output_dir="$5" status_file="$6"
    local quoted_root quoted_gpu quoted_data quoted_manifest quoted_base quoted_output quoted_train quoted_status quoted_mode
    quoted_root="$(shell_quote "$REPO_ROOT")"
    quoted_gpu="$(shell_quote "$gpu_ids")"
    quoted_data="$(shell_quote "$DATASET_PATH")"
    quoted_manifest="$(shell_quote "$PROGRESS_MANIFEST")"
    quoted_base="$(shell_quote "$base_model")"
    quoted_output="$(shell_quote "$output_dir")"
    quoted_train="$(shell_quote "$TRAIN_SCRIPT")"
    quoted_status="$(shell_quote "$status_file")"
    quoted_mode="$(shell_quote "$mode")"
    printf 'cd %s && CUDA_VISIBLE_DEVICES=%s NUM_GPUS=%d GLOBAL_BATCH_SIZE=%d MAX_STEPS=%s SAVE_STEPS=%s USE_WANDB=%s MASTER_PORT=%s DATASET_PATH=%s PROGRESS_MANIFEST=%s BASE_MODEL_PATH=%s OUTPUT_DIR=%s bash %s %s; rc=$?; printf "%%s\\n" "$rc" > %s; exit "$rc"' \
        "$quoted_root" "$quoted_gpu" "$NUM_GPUS" "$GLOBAL_BATCH_SIZE" "$max_steps" "$SAVE_STEPS" "$USE_WANDB" "$MASTER_PORT" \
        "$quoted_data" "$quoted_manifest" "$quoted_base" "$quoted_output" "$quoted_train" "$quoted_mode" "$quoted_status"
}

if [[ "$DRY_RUN" == "1" ]]; then
    DRY_RUN_GPU_IDS="${DRY_RUN_GPU_IDS:-0,1,2,3}"
    DRY_STAGE1_COMMAND="$(build_stage_command base "$DRY_RUN_GPU_IDS" "$STAGE1_MAX_STEPS" "$BASE_MODEL_PATH" "$OUTPUT_DIR_BASE" "$STAGE1_STATUS")"
    DRY_STAGE2_COMMAND="$(build_stage_command a "$DRY_RUN_GPU_IDS" "$STAGE2_MAX_STEPS" "$A_CHECKPOINT" "$OUTPUT_DIR_A" "$STAGE2_STATUS")"
    log "DRY_RUN=1; no GPU query, tmux window, or training process will be started"
    log "stage 1 -> ${TMUX_SESSION}:${STAGE1_WINDOW}, GPUs=${DRY_RUN_GPU_IDS}, mode=base, max_steps=${STAGE1_MAX_STEPS}"
    log "stage 1 command: $DRY_STAGE1_COMMAND"
    log "stage 2 -> ${TMUX_SESSION}:${STAGE2_WINDOW}, GPUs=${DRY_RUN_GPU_IDS}, mode=a, max_steps=${STAGE2_MAX_STEPS}"
    log "stage 2 command: $DRY_STAGE2_COMMAND"
    log "dataset: $DATASET_PATH"
    log "manifest: $PROGRESS_MANIFEST"
    log "outputs: $OUTPUT_DIR_BASE ; $OUTPUT_DIR_A"
    exit 0
fi

command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is required"
command -v tmux >/dev/null 2>&1 || die "tmux is required"

GPU_FREE_MEMORY_MIB=$((GPU_FREE_MEMORY_GIB * 1024))

launch_in_tmux() {
    local window="$1" name="$2" command="$3"
    local target="${TMUX_SESSION}:${window}"
    if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
        tmux_window_exists "$window" && die "tmux target $target already exists; refusing to overwrite it"
        tmux new-window -d -t "$target" -n "$name" -c "$REPO_ROOT"
    else
        tmux new-session -d -s "$TMUX_SESSION" -n "$name" -c "$REPO_ROOT"
        local created_window
        created_window="$(tmux list-windows -t "$TMUX_SESSION" -F '#{window_index}' | sort -n | head -n1)"
        [[ -n "$created_window" ]] || die "tmux session $TMUX_SESSION was created without a window"
        if [[ "$created_window" != "$window" ]]; then
            tmux move-window -s "${TMUX_SESSION}:${created_window}" -t "$target"
        fi
    fi
    tmux set-window-option -t "$target" remain-on-exit on
    tmux respawn-window -k -t "$target" "$command"
    log "launched $target; attach with: tmux attach -t $TMUX_SESSION"
    log "command in $target: $command"
}

wait_for_stage() {
    local label="$1" window="$2" status_file="$3"
    local status
    while true; do
        if [[ -s "$status_file" ]]; then
            read -r status < "$status_file"
            if [[ "$status" == "0" ]]; then
                log "$label completed successfully"
                return 0
            fi
            die "$label failed with exit code ${status:-unknown}; inspect tmux ${TMUX_SESSION}:${window}"
        fi
        if ! tmux has-session -t "$TMUX_SESSION" 2>/dev/null || ! tmux_window_exists "$window"; then
            die "$label window ${TMUX_SESSION}:${window} disappeared before an exit status was recorded"
        fi
        sleep "$GPU_POLL_SECONDS"
    done
}

check_target_windows

log "waiting for ${NUM_GPUS} free GPUs for experiment 1 (GR00T N1.7 + positive-progress SFT)"
GPU_IDS="$(wait_for_free_gpu_pair 'experiment 1')"
STAGE1_COMMAND="$(build_stage_command base "$GPU_IDS" "$STAGE1_MAX_STEPS" "$BASE_MODEL_PATH" "$OUTPUT_DIR_BASE" "$STAGE1_STATUS")"
launch_in_tmux "$STAGE1_WINDOW" "exp1_progress_sft" "$STAGE1_COMMAND"
wait_for_stage "experiment 1" "$STAGE1_WINDOW" "$STAGE1_STATUS"

[[ -e "$OUTPUT_DIR_A" ]] && die "stage 2 output appeared before launch: $OUTPUT_DIR_A"
log "experiment 1 is done; waiting for ${NUM_GPUS} free GPUs for experiment 3 (A + positive-progress SFT)"
GPU_IDS="$(wait_for_free_gpu_pair 'experiment 3')"
STAGE2_COMMAND="$(build_stage_command a "$GPU_IDS" "$STAGE2_MAX_STEPS" "$A_CHECKPOINT" "$OUTPUT_DIR_A" "$STAGE2_STATUS")"
launch_in_tmux "$STAGE2_WINDOW" "exp3_A_progress_sft" "$STAGE2_COMMAND"
wait_for_stage "experiment 3" "$STAGE2_WINDOW" "$STAGE2_STATUS"

log "both positive-progress SFT experiments completed"

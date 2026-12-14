#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/examples/T2MotionCommand/training_defaults.sh"
VENV_PATH="${VENV_PATH:-/home/liuxinpeng/isaac-groot-venv}"
if [[ -d "$VENV_PATH/bin" ]]; then
    export PATH="$VENV_PATH/bin:$PATH"
fi
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-$REPO_ROOT/checkpoints/GR00T-N1.7-3B}"
DATASET_PATH="${DATASET_PATH:-$REPO_ROOT/data/t2_toys}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/t2_finetune/motion_token_hand_current_state_ttrtc}"
MODALITY_CONFIG_PATH="${MODALITY_CONFIG_PATH:-$T2_DEFAULT_MODALITY_CONFIG_PATH}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-NEW_EMBODIMENT}"

export NUM_GPUS="${NUM_GPUS:-4}"
export MASTER_PORT="${MASTER_PORT:-50137}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$((NUM_GPUS * 16))}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
export MAX_STEPS="${MAX_STEPS:-40000}"
export SAVE_STEPS="${SAVE_STEPS:-20000}"
export LEARNING_RATE="${LEARNING_RATE:-1e-4}"
export STATE_DROPOUT_PROB
export EPISODE_SAMPLING_RATE="${EPISODE_SAMPLING_RATE:-0.1}"
export SHARD_SIZE="${SHARD_SIZE:-1024}"
export NUM_SHARDS_PER_EPOCH="${NUM_SHARDS_PER_EPOCH:-100000}"
export USE_WANDB="${USE_WANDB:-1}"
export WANDB_PROJECT="${WANDB_PROJECT:-gr00t-t2-motion-token}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-$(basename "$OUTPUT_DIR")}"
DS_WEIGHTS_ALPHA="${DS_WEIGHTS_ALPHA:-0.0}"
DRY_RUN="${DRY_RUN:-0}"
RECAP_ENABLED="${RECAP_ENABLED:-0}"

[[ -f "$BASE_MODEL_PATH/config.json" ]] || {
    echo "Missing base model config: $BASE_MODEL_PATH/config.json" >&2
    exit 2
}
[[ -f "$MODALITY_CONFIG_PATH" ]] || {
    echo "Missing modality config: $MODALITY_CONFIG_PATH" >&2
    exit 2
}
[[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] || {
    echo "NUM_GPUS must be positive: $NUM_GPUS" >&2
    exit 2
}
[[ "$GLOBAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || {
    echo "GLOBAL_BATCH_SIZE must be positive: $GLOBAL_BATCH_SIZE" >&2
    exit 2
}
(( GLOBAL_BATCH_SIZE % NUM_GPUS == 0 )) || {
    echo "GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS=$NUM_GPUS" >&2
    exit 2
}
[[ "$GRADIENT_ACCUMULATION_STEPS" =~ ^[1-9][0-9]*$ ]] || {
    echo "GRADIENT_ACCUMULATION_STEPS must be positive: $GRADIENT_ACCUMULATION_STEPS" >&2
    exit 2
}
[[ "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || {
    echo "MAX_STEPS must be positive: $MAX_STEPS" >&2
    exit 2
}
[[ "$SAVE_STEPS" =~ ^[1-9][0-9]*$ ]] || {
    echo "SAVE_STEPS must be positive: $SAVE_STEPS" >&2
    exit 2
}
(( MAX_STEPS % SAVE_STEPS == 0 )) || {
    echo "MAX_STEPS=$MAX_STEPS must be divisible by SAVE_STEPS=$SAVE_STEPS" >&2
    exit 2
}
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x "$VENV_PATH/bin/python" ]]; then
        PYTHON_BIN="$VENV_PATH/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3)"
    else
        echo "Python executable not found; set PYTHON_BIN" >&2
        exit 2
    fi
fi
[[ -x "$PYTHON_BIN" ]] || {
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 2
}

setup_cuda_compiler() {
    local candidate
    local nvcc_version
    local nvcc_path
    local runtime_root
    local nvcc_root
    local bootstrap_root="${TASK_LOCAL_ROOT:-/tmp/isaac-groot-t2-cuda-${UID:-$(id -u)}}"
    local nvcc_archive="$bootstrap_root/cuda_nvcc-linux-x86_64-12.8.93.tar.xz"
    local nvcc_download_root="$bootstrap_root/cuda-nvcc-redist"
    local toolchain_root="$bootstrap_root/cuda-12.8"
    local nvcc_url="${CUDA_NVCC_URL:-https://developer.download.nvidia.cn/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz}"
    local candidates=("${CUDA_HOME:-}" "$toolchain_root" /usr/local/cuda /usr/local/cuda-12.8 /usr/local/cuda-12.9)

    if nvcc_path=$(command -v nvcc 2>/dev/null); then
        candidates=("$(dirname "$(dirname "$nvcc_path")")" "${candidates[@]}")
    fi
    for candidate in "${candidates[@]}"; do
        [[ -n "$candidate" && -x "$candidate/bin/nvcc" ]] || continue
        nvcc_version=$("$candidate/bin/nvcc" -V 2>&1) || continue
        [[ "$nvcc_version" == *"release 12."* ]] || continue
        export CUDA_HOME="$candidate"
        export PATH="$CUDA_HOME/bin:$PATH"
        echo "Using CUDA compiler: $CUDA_HOME/bin/nvcc" >&2
        return 0
    done

    echo "No CUDA 12.x compiler found; preparing nvcc under $bootstrap_root" >&2
    mkdir -p "$nvcc_download_root"
    if [[ ! -f "$nvcc_archive" ]]; then
        curl -fL --retry 4 --retry-delay 2 --connect-timeout 10 \
            --max-time "${CUDA_NVCC_DOWNLOAD_TIMEOUT:-600}" \
            -o "$nvcc_archive" "$nvcc_url" || {
            echo "Failed to download the CUDA compiler redistributable; set CUDA_NVCC_URL to a reachable mirror" >&2
            return 2
        }
    fi
    nvcc_path=$(find "$nvcc_download_root" -type f -path '*/bin/nvcc' -print -quit 2>/dev/null || true)
    if [[ -z "$nvcc_path" ]]; then
        tar -xJf "$nvcc_archive" -C "$nvcc_download_root" || return 2
        nvcc_path=$(find "$nvcc_download_root" -type f -path '*/bin/nvcc' -print -quit)
    fi
    [[ -n "$nvcc_path" ]] || {
        echo "CUDA compiler redistributable did not contain bin/nvcc" >&2
        return 2
    }
    nvcc_root=$(dirname "$(dirname "$nvcc_path")")
    ln -sfn "$nvcc_root/bin" "$toolchain_root/bin"
    [[ ! -d "$nvcc_root/nvvm" ]] || ln -sfn "$nvcc_root/nvvm" "$toolchain_root/nvvm"
    [[ ! -d "$nvcc_root/include" ]] || ln -sfn "$nvcc_root/include" "$toolchain_root/include"
    runtime_root=$("$PYTHON_BIN" - <<'PY'
try:
    from pathlib import Path
    import nvidia.cuda_runtime as cuda_runtime
except Exception:
    print("")
else:
    print(Path(cuda_runtime.__file__).parent)
PY
    )
    if [[ -n "$runtime_root" && ! -e "$toolchain_root/include" && -d "$runtime_root/include" ]]; then
        ln -s "$runtime_root/include" "$toolchain_root/include"
    fi
    if [[ -n "$runtime_root" && -d "$runtime_root/lib" ]]; then
        ln -sfn "$runtime_root/lib" "$toolchain_root/lib64"
    fi
    export CUDA_HOME="$toolchain_root"
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "$CUDA_HOME/bin/nvcc" -V >/dev/null || return 2
}

setup_ffmpeg_runtime() {
    local runtime_dir="${FFMPEG_RUNTIME_DIR:-${TASK_LOCAL_ROOT:-/tmp/isaac-groot-t2-runtime-${UID:-$(id -u)}}/ffmpeg-runtime}"
    local archive="${FFMPEG_RUNTIME_ARCHIVE:-/Workspace2/liuxinpeng/ffmpeg-runtime-x86_64.tar.zst}"
    local ffmpeg_bin=""
    local version_line=""
    local major=""
    local lib_dirs=""
    local zstd_bin=""

    if [[ ! -x "$runtime_dir/bin/ffmpeg" && -f "$archive" ]]; then
        mkdir -p "$runtime_dir"
        case "$archive" in
            *.tar.zst|*.tzst)
                zstd_bin="${ZSTD_BIN:-$(command -v zstd || command -v unzstd || true)}"
                [[ -n "$zstd_bin" && -x "$zstd_bin" ]] || {
                    echo "zstd is missing; cannot extract FFmpeg runtime archive: $archive" >&2
                    return 2
                }
                "$zstd_bin" -dc "$archive" | tar -xf - -C "$runtime_dir" || {
                    echo "Failed to extract FFmpeg runtime archive: $archive" >&2
                    return 2
                }
                ;;
            *.tar.xz|*.txz) tar -xJf "$archive" -C "$runtime_dir" || return 2 ;;
            *.tar.gz|*.tgz) tar -xzf "$archive" -C "$runtime_dir" || return 2 ;;
            *.tar) tar -xf "$archive" -C "$runtime_dir" || return 2 ;;
            *)
                echo "Unsupported FFmpeg runtime archive format: $archive" >&2
                return 2
                ;;
        esac
    fi

    if [[ -x "$runtime_dir/bin/ffmpeg" ]]; then
        ffmpeg_bin="$runtime_dir/bin/ffmpeg"
        export PATH="$runtime_dir/bin:$PATH"
        lib_dirs="$(find -L "$runtime_dir" -type f -name '*.so*' -printf '%h\n' | sort -u | paste -sd: -)"
        [[ -z "$lib_dirs" ]] || export LD_LIBRARY_PATH="$lib_dirs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    else
        ffmpeg_bin="$(command -v ffmpeg || true)"
    fi
    [[ -n "$ffmpeg_bin" ]] || {
        echo "FFmpeg is missing; stage $archive or set FFMPEG_RUNTIME_DIR" >&2
        return 2
    }

    version_line="$("$ffmpeg_bin" -version 2>&1 | sed -n '1p')" || return 2
    major="$(sed -nE 's/^ffmpeg version ([0-9]+).*/\1/p' <<<"$version_line")"
    [[ "$major" =~ ^[4-7]$ ]] || {
        echo "Incompatible FFmpeg runtime: $version_line (torchcodec 0.8.0 needs FFmpeg 4-7)" >&2
        return 2
    }
    export FFMPEG_BINARY="$ffmpeg_bin"
    echo "Using FFmpeg runtime: $version_line" >&2
}

IFS=: read -r -a DATASET_PATHS <<< "$DATASET_PATH"
if [[ "$DATASET_PATH" == :* || "$DATASET_PATH" == *: || "$DATASET_PATH" == *::* ]]; then
    echo "DATASET_PATH must contain non-empty colon-separated paths" >&2
    exit 2
fi
for dataset_path in "${DATASET_PATHS[@]}"; do
    for metadata in meta/info.json meta/modality.json meta/stats.json; do
        [[ -f "$dataset_path/$metadata" ]] || {
            echo "Missing dataset metadata: $dataset_path/$metadata" >&2
            exit 2
        }
    done
done

"$PYTHON_BIN" - "${DATASET_PATHS[@]}" <<'PY'
import json
import sys
from pathlib import Path

feature_shapes = {
    "observation.state": [71],
    "action.motion_token": [64],
    "action.hand_left": [6],
    "action.hand_right": [6],
    "observation.hand_left.position": [6],
    "observation.hand_left.velocity": [6],
    "observation.hand_left.effort": [6],
    "observation.hand_right.position": [6],
    "observation.hand_right.velocity": [6],
    "observation.hand_right.effort": [6],
}
state_mapping = {
    "joint_pos": ("observation.state", 0, 31),
    "joint_vel": ("observation.state", 31, 62),
    "root_orientation_6d": ("observation.state", 62, 68),
    "base_ang_vel": ("observation.state", 68, 71),
    "hand_left_position": ("observation.hand_left.position", 0, 6),
    "hand_left_velocity": ("observation.hand_left.velocity", 0, 6),
    "hand_left_effort": ("observation.hand_left.effort", 0, 6),
    "hand_right_position": ("observation.hand_right.position", 0, 6),
    "hand_right_velocity": ("observation.hand_right.velocity", 0, 6),
    "hand_right_effort": ("observation.hand_right.effort", 0, 6),
}
action_mapping = {
    "motion_token": ("action.motion_token", 0, 64),
    "hand_left": ("action.hand_left", 0, 6),
    "hand_right": ("action.hand_right", 0, 6),
}
video_mapping = {
    "ego_view": "observation.images.ego_view",
    "wrist_left": "observation.images.wrist_left",
    "wrist_right": "observation.images.wrist_right",
}
baseline_hand_names = None
for raw_path in sys.argv[1:]:
    dataset_path = Path(raw_path)
    meta = dataset_path / "meta"
    info = json.loads((meta / "info.json").read_text())
    modality = json.loads((meta / "modality.json").read_text())
    stats = json.loads((meta / "stats.json").read_text())
    features = info.get("features", {})
    if (
        info.get("codebase_version") != "v2.1"
        or info.get("total_episodes", 0) <= 0
        or info.get("total_frames", 0) <= 0
    ):
        raise ValueError(f"{dataset_path}: invalid v2.1 dataset totals")
    for feature, shape in feature_shapes.items():
        if features.get(feature, {}).get("shape") != shape:
            raise ValueError(f"{dataset_path}: {feature} shape mismatch")
        if len(stats.get(feature, {}).get("mean", [])) != shape[0]:
            raise ValueError(f"{dataset_path}: {feature} statistics mismatch")

    hand_features = (
        "action.hand_left",
        "action.hand_right",
        "observation.hand_left.position",
        "observation.hand_left.velocity",
        "observation.hand_left.effort",
        "observation.hand_right.position",
        "observation.hand_right.velocity",
        "observation.hand_right.effort",
    )
    feature_names = {}
    for feature in hand_features:
        names = features[feature].get("names")
        if not isinstance(names, list) or len(names) != 6:
            raise ValueError(f"{dataset_path}: missing six-joint hand field names")
        feature_names[feature] = names
    if baseline_hand_names is None:
        baseline_hand_names = feature_names
    elif feature_names != baseline_hand_names:
        print(
            f"WARNING {dataset_path}: hand joint labels differ from the first dataset; "
            "confirm these channels represent the same physical joints in the same order"
        )

    for group, mapping in (("state", state_mapping), ("action", action_mapping)):
        for key, expected in mapping.items():
            entry = modality.get(group, {}).get(key, {})
            actual = (entry.get("original_key"), entry.get("start"), entry.get("end"))
            if actual != expected:
                raise ValueError(
                    f"{dataset_path}: {group}.{key} mapping {actual} != {expected}"
                )
    for key, expected_feature in video_mapping.items():
        entry = modality.get("video", {}).get(key, {})
        if entry.get("original_key") != expected_feature:
            raise ValueError(f"{dataset_path}: video.{key} mapping mismatch")
        shape = features.get(expected_feature, {}).get("shape")
        if not isinstance(shape, list) or len(shape) != 3 or shape[-1] != 3:
            raise ValueError(f"{dataset_path}: video.{key} image shape mismatch: {shape}")
    annotation = modality.get("annotation", {}).get("human.task_description", {})
    if annotation.get("original_key") != "task_index":
        raise ValueError(f"{dataset_path}: task annotation mapping mismatch")
    image_shapes = {
        key: features[feature]["shape"][:2]
        for key, feature in video_mapping.items()
    }
    print(
        f"validated {dataset_path}: episodes={info['total_episodes']} "
        f"frames={info['total_frames']} images={image_shapes}"
    )
PY

echo "Datasets: ${#DATASET_PATHS[@]}; sampling weights: len(dataset)^$DS_WEIGHTS_ALPHA (alpha=0 gives equal weights)"
echo "Batch: $NUM_GPUS GPUs x $((GLOBAL_BATCH_SIZE / NUM_GPUS)) per GPU x $GRADIENT_ACCUMULATION_STEPS accumulation = $((GLOBAL_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)) effective"
echo "Config: $MODALITY_CONFIG_PATH; embodiment: $EMBODIMENT_TAG"
echo "Steps: $MAX_STEPS; save every $SAVE_STEPS; training-time RTC=$TRAINING_TIME_RTC, max delay=$RTC_MAX_DELAY, mask loss=$RTC_MASK_LOSS"
echo "Output: $OUTPUT_DIR"

if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN=1: validation passed; training was not launched"
    exit 0
fi

TRAINING_EXTRA_ARGS=()
TRAINING_MODE_ARGS=()
FILTER_FAILED_EPISODES=0
SUCCESSFUL_EPISODES_ONLY=0
for argument in "$@"; do
    case "$argument" in
        --recap) RECAP_ENABLED=1 ;;
        --exclude-failed-episodes) FILTER_FAILED_EPISODES=1 ;;
        --successful-episodes-only) SUCCESSFUL_EPISODES_ONLY=1 ;;
        *) TRAINING_EXTRA_ARGS+=("$argument") ;;
    esac
done
if [[ "$RECAP_ENABLED" == "1" ]]; then
    if [[ "$FILTER_FAILED_EPISODES" == "1" || "$SUCCESSFUL_EPISODES_ONLY" == "1" ]]; then
        echo "--recap requires all outcome groups; do not filter failures" >&2
        exit 2
    fi
    TRAINING_MODE_ARGS+=(--recap)
fi
[[ "$FILTER_FAILED_EPISODES" != "1" ]] || TRAINING_MODE_ARGS+=(--exclude-failed-episodes)
[[ "$SUCCESSFUL_EPISODES_ONLY" != "1" ]] || TRAINING_MODE_ARGS+=(--successful-episodes-only)

setup_ffmpeg_runtime || exit $?

if (( NUM_GPUS > 1 )) && "$PYTHON_BIN" -c 'import torch; raise SystemExit(not torch.cuda.is_available())'; then
    setup_cuda_compiler || exit $?
fi

exec bash "$REPO_ROOT/examples/finetune.sh" \
    --base-model-path "$BASE_MODEL_PATH" \
    --dataset-path "$DATASET_PATH" \
    --modality-config-path "$MODALITY_CONFIG_PATH" \
    --embodiment-tag "$EMBODIMENT_TAG" \
    --output-dir "$OUTPUT_DIR" \
    --experiment-name "$EXPERIMENT_NAME" \
    --wandb-project "$WANDB_PROJECT" \
    --state-dropout-prob "$STATE_DROPOUT_PROB" \
    --use-percentiles true \
    --ds-weights-alpha "$DS_WEIGHTS_ALPHA" \
    "${TRAINING_MODE_ARGS[@]}" \
    -- \
    --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
    --no-tune-llm \
    --no-tune-visual \
    --tune-projector \
    --tune-diffusion-model \
    --filter-invalid-action-anchors \
    "${TRAINING_TIME_RTC_ARGS[@]}" \
    "${TRAINING_EXTRA_ARGS[@]}"

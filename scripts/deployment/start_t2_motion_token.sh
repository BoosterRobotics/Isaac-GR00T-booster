#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
    cat >&2 <<'EOF'
Usage:
  T2_GR00T_MODEL=/path/to/checkpoint \
    bash scripts/deployment/start_t2_motion_token.sh ROBOT_IP "instruction"

Optional environment variables:
  T2_GR00T_MODEL              checkpoint directory or a directory containing one checkpoint-* (required)
  T2_GR00T_EMBODIMENT         embodiment tag (default: NEW_EMBODIMENT)
  T2_GR00T_DEVICE              torch device (default: cuda:0)
  T2_ROBOT_INFERENCE_PORT      sampled robot observations (default: 5568; 0 disables probing)
  T2_GR00T_BACKGROUND_RECEIVE  receive during inference (default: 1; 0 disables)
  T2_GR00T_INFERENCE_MODE      tensorrt (default; auto-build) or pytorch
  T2_GR00T_TRT_ENGINE_PATH     dedicated managed engine directory (optional)
  T2_GR00T_TRT_WORKSPACE       TRT build workspace in MB (default: 8192)
  T2_GR00T_TRT_IMAGE_HEIGHT    raw RGB height for TRT export (default: 480)
  T2_GR00T_TRT_IMAGE_WIDTH     raw RGB width for TRT export (default: 640)
  T2_GR00T_TRT_BUILD_ON_FIRST_OBSERVATION  1 builds from first camera frame (default: 1)
  T2_GR00T_POLICY_TIMEOUT_MS    adapter request timeout; first build may be long (default: 900000)
  T2_GR00T_PYTHON              Python executable path (default: local/sibling .venv, then uv/python3)
  T2_GR00T_OFFLINE             1 enables local/offline HF loading (default: 1)
  T2_GR00T_SHARED_CAMERA_CROP  1 reuses ego_view's deterministic crop across cameras (default: 1)
  T2_GR00T_POLICY_HOST          policy bind host (default: 127.0.0.1)
  T2_GR00T_POLICY_PORT          policy port (default: 5555)
  T2_ROBOT_OBS_PORT             robot observation port (default: 5560)
  T2_ROBOT_CONTROL_PORT         robot pause/resume port (default: 5565)
  T2_TOKEN_PORT                 robot token output port (default: 5562)
  T2_GR00T_INFERENCE_HZ         optional inference cap in Hz; 0 = unlimited (default: 0)
  T2_GR00T_TRT_EXECUTION_PROFILE  auto enables optimized BF16; RECAP uses baseline (default: auto)
  T2_GR00T_TRT_VIT_PRECISION    bf16 (default) or fp32 for the previous ViT precision
  T2_GR00T_CPU_THREADS          policy CPU/BLAS thread limit (default: 8)
  T2_GR00T_OPENCV_THREADS       OpenCV workers per process (default: 1; 0 disables workers)
  T2_GR00T_INFERENCE_CACHE      static inference caches (default: 1; 0 disables)
  T2_GR00T_TRT_LLM_CUDA_GRAPH   experimental LLM graph capture (default: 0; async TRT)
  T2_GR00T_COALESCE_CAMERA_FRAMES  1 decodes only latest queued frames when no video history (default: 1)
  T2_GR00T_TIMING_LOG_INTERVAL_S  adapter timing log interval in seconds; 0 disables logs (default: 5)
  T2_GR00T_RTC_MODE             auto, off, bare, or training-time (default: auto)
  T2_GR00T_RTC_OVERLAP_FRAMES   optional override for normal RTC overlap (adapter default: 20)
  T2_GR00T_RECAP_CONDITION      positive (default), negative, or unconditional
  T2_TMUX_SESSION               tmux session name (default: t2-motion-token)
  T2_TELEOP_ROOT                teleoperation repo with the shared console (auto-detected)
  T2_VLA_RECORD                auto (default: off on Thor, on elsewhere), 1 forces recording, 0 deploys only
  BOOSTER_DATA_ENV              collector environment, required only when T2_VLA_RECORD=1
  T2_VLA_RECORD_WEB_PORT        shared console port (default: 8090)
  T2_MODEL_SELECTION            web (default) or off for noninteractive robot startup
  T2_VLA_WEB_MONITOR            1, 0, or auto (default: auto; enables OSS dashboard)
  T2_VLA_WEB_PORT               dashboard port (default: 8090; recording backend: 8091)
  T2_VLA_WEB_BIND               bind address (default: 0.0.0.0; recording backend: 127.0.0.1)
  T2_WEB_CONTROL_TOKEN           shared token; enables web state-machine control
  T2_WEB_HAND_OVERRIDE           set to 1 to enable calibrated web hand override
  T2_WEB_HAND_LEFT_CLOSED        six calibrated left-hand positions in radians
  T2_WEB_HAND_RIGHT_CLOSED       six calibrated right-hand positions in radians
  T2_ROBOT_WEB_CONTROL_PORT      robot state-machine port (default: 5566)
  T2_ROBOT_WEB_CONTROL_CONNECT   explicit robot state-machine endpoint (optional)
EOF
    exit 2
}

quote() {
    printf '%q' "$1"
}

validate_port() {
    local name="$1"
    local value="$2"
    if [[ ! "${value}" =~ ^[0-9]+$ ]] || (( value < 1 || value > 65535 )); then
        echo "${name} must be an integer in [1, 65535], got: ${value}" >&2
        exit 2
    fi
}

detect_thor() {
    local hardware_file hardware
    for hardware_file in /proc/device-tree/model /proc/device-tree/compatible \
        /sys/firmware/devicetree/base/model /sys/firmware/devicetree/base/compatible; do
        if [[ -r "${hardware_file}" ]]; then
            hardware="$(tr '\0' '\n' < "${hardware_file}")"
            case "${hardware,,}" in
                *thor*|*nvidia,tegra264*) return 0 ;;
            esac
        fi
    done
    if command -v nvidia-smi >/dev/null 2>&1; then
        hardware="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"
        [[ "${hardware,,}" == *thor* ]] && return 0
    fi
    return 1
}

ROBOT_IP="${1:-}"
PROMPT="${2:-pick up the cup}"
MODEL="${T2_GR00T_MODEL:-}"
[[ -n "${ROBOT_IP}" ]] || usage
[[ -n "${MODEL}" ]] || {
    echo "T2_GR00T_MODEL is required" >&2
    usage
}

if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux is required; install it before starting the launcher" >&2
    exit 2
fi

[[ -d "${MODEL}" ]] || {
    echo "local checkpoint directory does not exist: ${MODEL}" >&2
    exit 2
}
if [[ ! -s "${MODEL}/config.json" ]]; then
    mapfile -t CHECKPOINT_CONFIGS < <(
        find "${MODEL}" -mindepth 2 -maxdepth 2 -type f -name config.json -print | sort
    )
    if (( ${#CHECKPOINT_CONFIGS[@]} == 1 )); then
        MODEL="${CHECKPOINT_CONFIGS[0]%/config.json}"
    fi
fi
[[ -s "${MODEL}/config.json" ]] || {
    echo "checkpoint is missing config.json: ${MODEL}" >&2
    exit 2
}
[[ -s "${MODEL}/processor_config.json" || -s "${MODEL}/processor/processor_config.json" ]] || {
    echo "checkpoint is missing processor_config.json: ${MODEL}" >&2
    exit 2
}
if [[ ! -s "${MODEL}/model.safetensors.index.json" && ! -s "${MODEL}/model.safetensors" ]]; then
    echo "checkpoint is missing safetensors weights: ${MODEL}" >&2
    exit 2
fi

EMBODIMENT="${T2_GR00T_EMBODIMENT:-NEW_EMBODIMENT}"
DEVICE="${T2_GR00T_DEVICE:-cuda:0}"
POLICY_HOST="${T2_GR00T_POLICY_HOST:-127.0.0.1}"
POLICY_PORT="${T2_GR00T_POLICY_PORT:-5555}"
ROBOT_OBS_PORT="${T2_ROBOT_OBS_PORT:-5560}"
ROBOT_INFERENCE_PORT="${T2_ROBOT_INFERENCE_PORT:-5568}"
BACKGROUND_RECEIVE="${T2_GR00T_BACKGROUND_RECEIVE:-1}"
ROBOT_CONTROL_PORT="${T2_ROBOT_CONTROL_PORT:-5565}"
ROBOT_WEB_CONTROL_PORT="${T2_ROBOT_WEB_CONTROL_PORT:-5566}"
TOKEN_PORT="${T2_TOKEN_PORT:-5562}"
INFERENCE_HZ="${T2_GR00T_INFERENCE_HZ:-0}"
COALESCE_CAMERA_FRAMES="${T2_GR00T_COALESCE_CAMERA_FRAMES:-1}"
TIMING_LOG_INTERVAL_S="${T2_GR00T_TIMING_LOG_INTERVAL_S:-5}"
RTC_MODE="${T2_GR00T_RTC_MODE:-auto}"
RECAP_CONDITION="${T2_GR00T_RECAP_CONDITION:-positive}"
SESSION="${T2_TMUX_SESSION:-t2-motion-token}"
OFFLINE="${T2_GR00T_OFFLINE:-1}"
SHARED_CAMERA_CROP="${T2_GR00T_SHARED_CAMERA_CROP:-1}"
INFERENCE_MODE="${T2_GR00T_INFERENCE_MODE:-tensorrt}"
TRT_WORKSPACE="${T2_GR00T_TRT_WORKSPACE:-8192}"
TRT_EXECUTION_PROFILE="${T2_GR00T_TRT_EXECUTION_PROFILE:-auto}"
TRT_VIT_PRECISION="${T2_GR00T_TRT_VIT_PRECISION:-bf16}"
CPU_THREADS="${T2_GR00T_CPU_THREADS:-8}"
OPENCV_THREADS="${T2_GR00T_OPENCV_THREADS:-1}"
INFERENCE_CACHE="${T2_GR00T_INFERENCE_CACHE:-1}"
TRT_LLM_CUDA_GRAPH="${T2_GR00T_TRT_LLM_CUDA_GRAPH:-0}"
TRT_IMAGE_HEIGHT="${T2_GR00T_TRT_IMAGE_HEIGHT:-480}"
TRT_IMAGE_WIDTH="${T2_GR00T_TRT_IMAGE_WIDTH:-640}"
TRT_BUILD_ON_FIRST_OBSERVATION="${T2_GR00T_TRT_BUILD_ON_FIRST_OBSERVATION:-1}"
POLICY_TIMEOUT_MS="${T2_GR00T_POLICY_TIMEOUT_MS:-900000}"

PYTHON_OVERRIDE="${T2_GR00T_PYTHON:-}"
if [[ -n "${PYTHON_OVERRIDE}" ]]; then
    [[ -x "${PYTHON_OVERRIDE}" ]] || {
        echo "T2_GR00T_PYTHON is not executable: ${PYTHON_OVERRIDE}" >&2
        exit 2
    }
    PYTHON_RUN="$(quote "${PYTHON_OVERRIDE}")"
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
    PYTHON_RUN="$(quote "${ROOT}/.venv/bin/python")"
elif [[ -x "${ROOT}/../Isaac-GR00T/.venv/bin/python" ]]; then
    PYTHON_RUN="$(quote "${ROOT}/../Isaac-GR00T/.venv/bin/python")"
elif command -v uv >/dev/null 2>&1; then
    PYTHON_RUN="uv run python"
else
    PYTHON_RUN="python3"
fi

if [[ "${OFFLINE}" != 0 && "${OFFLINE}" != 1 ]]; then
    echo "T2_GR00T_OFFLINE must be 0 or 1" >&2
    exit 2
fi
if [[ "${COALESCE_CAMERA_FRAMES}" != 0 && "${COALESCE_CAMERA_FRAMES}" != 1 ]]; then
    echo "T2_GR00T_COALESCE_CAMERA_FRAMES must be 0 or 1" >&2
    exit 2
fi
if [[ "${INFERENCE_MODE}" != tensorrt && "${INFERENCE_MODE}" != pytorch ]]; then
    echo "T2_GR00T_INFERENCE_MODE must be tensorrt or pytorch" >&2
    exit 2
fi
if [[ "${TRT_EXECUTION_PROFILE}" != auto && "${TRT_EXECUTION_PROFILE}" != baseline && "${TRT_EXECUTION_PROFILE}" != optimized ]]; then
    echo "T2_GR00T_TRT_EXECUTION_PROFILE must be auto, baseline, or optimized" >&2
    exit 2
fi
if [[ "${TRT_VIT_PRECISION}" != bf16 && "${TRT_VIT_PRECISION}" != fp32 ]]; then
    echo "T2_GR00T_TRT_VIT_PRECISION must be bf16 or fp32" >&2
    exit 2
fi
if [[ ! "${CPU_THREADS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "T2_GR00T_CPU_THREADS must be a positive integer" >&2
    exit 2
fi
if [[ ! "${OPENCV_THREADS}" =~ ^[0-9]+$ ]]; then
    echo "T2_GR00T_OPENCV_THREADS must be a non-negative integer" >&2
    exit 2
fi
if [[ ! "${ROBOT_INFERENCE_PORT}" =~ ^[0-9]+$ ]] || (( 10#${ROBOT_INFERENCE_PORT} > 65535 )); then
    echo "T2_ROBOT_INFERENCE_PORT must be an integer in [0, 65535]" >&2
    exit 2
fi
if [[ "${BACKGROUND_RECEIVE}" != 0 && "${BACKGROUND_RECEIVE}" != 1 ]] ||
   [[ "${INFERENCE_CACHE}" != 0 && "${INFERENCE_CACHE}" != 1 ]]; then
    echo "T2_GR00T_BACKGROUND_RECEIVE and T2_GR00T_INFERENCE_CACHE must be 0 or 1" >&2
    exit 2
fi
if [[ "${TRT_LLM_CUDA_GRAPH}" != 0 && "${TRT_LLM_CUDA_GRAPH}" != 1 ]]; then
    echo "T2_GR00T_TRT_LLM_CUDA_GRAPH must be 0 or 1" >&2
    exit 2
fi
for value in "${TRT_WORKSPACE}" "${TRT_IMAGE_HEIGHT}" "${TRT_IMAGE_WIDTH}"; do
    if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
        echo "TRT workspace and image dimensions must be positive integers" >&2
        exit 2
    fi
done
if [[ "${SHARED_CAMERA_CROP}" != 0 && "${SHARED_CAMERA_CROP}" != 1 ]]; then
    echo "T2_GR00T_SHARED_CAMERA_CROP must be 0 or 1" >&2
    exit 2
fi
if [[ "${TRT_BUILD_ON_FIRST_OBSERVATION}" != 0 && "${TRT_BUILD_ON_FIRST_OBSERVATION}" != 1 ]]; then
    echo "T2_GR00T_TRT_BUILD_ON_FIRST_OBSERVATION must be 0 or 1" >&2
    exit 2
fi
if [[ ! "${POLICY_TIMEOUT_MS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "T2_GR00T_POLICY_TIMEOUT_MS must be a positive integer" >&2
    exit 2
fi
if [[ "${RTC_MODE}" != auto && "${RTC_MODE}" != off && "${RTC_MODE}" != bare && "${RTC_MODE}" != training-time ]]; then
    echo "T2_GR00T_RTC_MODE must be auto, off, bare, or training-time" >&2
    exit 2
fi
validate_port T2_GR00T_POLICY_PORT "${POLICY_PORT}"
validate_port T2_ROBOT_OBS_PORT "${ROBOT_OBS_PORT}"
validate_port T2_ROBOT_CONTROL_PORT "${ROBOT_CONTROL_PORT}"
validate_port T2_ROBOT_WEB_CONTROL_PORT "${ROBOT_WEB_CONTROL_PORT}"
validate_port T2_TOKEN_PORT "${TOKEN_PORT}"

PLATFORM=host
if detect_thor; then
    PLATFORM=thor
fi
RECORD="${T2_VLA_RECORD:-auto}"
case "${RECORD}" in
    auto) RECORD=1; [[ "${PLATFORM}" != thor ]] || RECORD=0 ;;
    0|1) ;;
    *) echo "T2_VLA_RECORD must be auto, 0, or 1" >&2; exit 2 ;;
esac
echo "platform: ${PLATFORM}; exporter=${RECORD} (T2_VLA_RECORD=${T2_VLA_RECORD:-auto})"
MODEL_SELECTION="${T2_MODEL_SELECTION:-web}"
if [[ "${MODEL_SELECTION}" != web && "${MODEL_SELECTION}" != off ]]; then
    echo "T2_MODEL_SELECTION must be web or off" >&2
    exit 2
fi
DEFAULT_WEB_PORT=8090
DEFAULT_WEB_BIND=0.0.0.0
if [[ "${RECORD}" == 1 ]]; then
    DEFAULT_WEB_PORT=8091
    DEFAULT_WEB_BIND=127.0.0.1
fi
WEB_MONITOR="${T2_VLA_WEB_MONITOR:-auto}"
WEB_PORT="${T2_VLA_WEB_PORT:-0}"
WEB_BIND="${T2_VLA_WEB_BIND:-${DEFAULT_WEB_BIND}}"
WEB_ARGS="--web-port 0"

if [[ "${WEB_MONITOR}" != auto && "${WEB_MONITOR}" != 0 && "${WEB_MONITOR}" != 1 ]]; then
    echo "T2_VLA_WEB_MONITOR must be auto, 0, or 1" >&2
    exit 2
fi
if [[ "${WEB_MONITOR}" == 1 && "${WEB_PORT}" == 0 ]]; then
    WEB_PORT="${DEFAULT_WEB_PORT}"
fi
if [[ "${WEB_MONITOR}" == auto && "${WEB_PORT}" == 0 ]]; then
    WEB_PORT="${DEFAULT_WEB_PORT}"
fi
if [[ "${WEB_MONITOR}" == 0 ]]; then
    WEB_PORT=0
fi
if [[ "${WEB_PORT}" != 0 ]]; then
    validate_port T2_VLA_WEB_PORT "${WEB_PORT}"
fi
if [[ "${WEB_MONITOR}" == 1 || "${WEB_PORT}" != 0 ]]; then
    WEB_ARGS="--web-bind $(quote "${WEB_BIND}") --web-port $(quote "${WEB_PORT}")"
fi

if [[ "${OFFLINE}" == 1 ]]; then
    POLICY_ENV="GROOT_PATCH_MISTRAL=1 GROOT_HF_LOCAL_FIRST=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
else
    POLICY_ENV=""
fi
POLICY_ENV="OMP_NUM_THREADS=$(quote "${CPU_THREADS}") MKL_NUM_THREADS=$(quote "${CPU_THREADS}") OPENBLAS_NUM_THREADS=$(quote "${CPU_THREADS}") ${POLICY_ENV}"
POLICY_ENV="GROOT_TRT_LLM_CUDA_GRAPH=$(quote "${TRT_LLM_CUDA_GRAPH}") ${POLICY_ENV}"

ROOT_Q="$(quote "${ROOT}")"
MODEL_Q="$(quote "${MODEL}")"
EMBODIMENT_Q="$(quote "${EMBODIMENT}")"
DEVICE_Q="$(quote "${DEVICE}")"
POLICY_HOST_Q="$(quote "${POLICY_HOST}")"
POLICY_PORT_Q="$(quote "${POLICY_PORT}")"
ROBOT_IP_Q="$(quote "${ROBOT_IP}")"
PROMPT_Q="$(quote "${PROMPT}")"
POLICY_CMD="cd ${ROOT_Q} && PYTHONPATH=${ROOT_Q} ${POLICY_ENV}${PYTHON_RUN} gr00t/eval/run_gr00t_server.py"
POLICY_CMD+=" --model-path ${MODEL_Q} --embodiment-tag ${EMBODIMENT_Q}"
POLICY_CMD+=" --recap-condition $(quote "${RECAP_CONDITION}")"
POLICY_CMD+=" --device ${DEVICE_Q} --host ${POLICY_HOST_Q} --port ${POLICY_PORT_Q}"
POLICY_CMD+=" --inference-mode $(quote "${INFERENCE_MODE}")"
POLICY_CMD+=" --trt-execution-profile $(quote "${TRT_EXECUTION_PROFILE}")"
POLICY_CMD+=" --trt-vit-precision $(quote "${TRT_VIT_PRECISION}")"
POLICY_CMD+=" --opencv-threads $(quote "${OPENCV_THREADS}")"
if [[ "${INFERENCE_CACHE}" == 0 ]]; then
    POLICY_CMD+=" --no-inference-cache"
fi
POLICY_CMD+=" --trt-workspace ${TRT_WORKSPACE} --trt-image-size ${TRT_IMAGE_HEIGHT} ${TRT_IMAGE_WIDTH}"
if [[ "${INFERENCE_MODE}" == tensorrt && "${TRT_BUILD_ON_FIRST_OBSERVATION}" == 1 ]]; then
    POLICY_CMD+=" --trt-build-on-first-observation"
fi
if [[ -n "${T2_GR00T_TRT_ENGINE_PATH:-}" ]]; then
    POLICY_CMD+=" --trt-engine-path $(quote "${T2_GR00T_TRT_ENGINE_PATH}")"
fi
if [[ "${SHARED_CAMERA_CROP}" == 1 ]]; then
    POLICY_CMD+=" --shared-camera-crop"
fi
POLICY_CMD+='; rc=$?; echo "[policy server exited with status ${rc}]"; exec bash'

ADAPTER_CMD="cd ${ROOT_Q} && PYTHONPATH=${ROOT_Q} ${PYTHON_RUN}"
ADAPTER_CMD+=" scripts/deployment/t2_gr00t_token_adapter.py"
ADAPTER_CMD+=" --robot-connect tcp://${ROBOT_IP_Q}:${ROBOT_OBS_PORT}"
if [[ "${BACKGROUND_RECEIVE}" == 0 ]]; then
    ADAPTER_CMD+=" --no-background-receive"
elif [[ "${ROBOT_INFERENCE_PORT}" != 0 ]]; then
    ADAPTER_CMD+=" --robot-inference-connect tcp://${ROBOT_IP_Q}:${ROBOT_INFERENCE_PORT}"
fi
ADAPTER_CMD+=" --control-connect tcp://${ROBOT_IP_Q}:${ROBOT_CONTROL_PORT}"
ADAPTER_CMD+=" --policy-host ${POLICY_HOST_Q} --policy-port ${POLICY_PORT_Q}"
ADAPTER_CMD+=" --token-port $(quote "${TOKEN_PORT}") --prompt ${PROMPT_Q}"
ADAPTER_CMD+=" --opencv-threads $(quote "${OPENCV_THREADS}")"
ADAPTER_CMD+=" --inference-hz $(quote "${INFERENCE_HZ}") --rtc-mode $(quote "${RTC_MODE}")"
if [[ "${COALESCE_CAMERA_FRAMES}" == 0 ]]; then
    ADAPTER_CMD+=" --no-coalesce-camera-frames"
fi
ADAPTER_CMD+=" --timing-log-interval-s $(quote "${TIMING_LOG_INTERVAL_S}")"
if [[ -n "${T2_GR00T_RTC_OVERLAP_FRAMES:-}" ]]; then
    ADAPTER_CMD+=" --rtc-overlap-frames $(quote "${T2_GR00T_RTC_OVERLAP_FRAMES}")"
fi
ADAPTER_CMD+=" --policy-timeout-ms ${POLICY_TIMEOUT_MS}"
ADAPTER_CMD+=" --web-control-port $(quote "${ROBOT_WEB_CONTROL_PORT}")"
if [[ -n "${T2_ROBOT_WEB_CONTROL_CONNECT:-}" ]]; then
    ADAPTER_CMD+=" --web-control-connect $(quote "${T2_ROBOT_WEB_CONTROL_CONNECT}")"
fi
ADAPTER_CMD+=" ${WEB_ARGS}"
ADAPTER_CMD+='; rc=$?; echo "[token adapter exited with status ${rc}]"; exec bash'

TELEOP_ROOT="${T2_TELEOP_ROOT:-}"
if [[ -z "${TELEOP_ROOT}" ]]; then
    for candidate in "${ROOT}/../booster_whole_body_teleoperation" "${HOME}/booster_whole_body_teleoperation" "${ROOT}/../boosterteleoplxp"; do
        if [[ -f "${candidate}/scripts/data_collection/ensure_vla_console.py" ]]; then
            TELEOP_ROOT="${candidate}"
            break
        fi
    done
fi
MODEL_SELECTION_ROOT=""
if [[ "${RECORD}" == 1 ]]; then
    [[ -f "${TELEOP_ROOT}/scripts/data_collection/ensure_vla_console.py" ]] || {
        echo "Recording console not found; set T2_TELEOP_ROOT to the teleoperation repository" >&2
        exit 2
    }
    CONSOLE_PYTHON="${BOOSTER_DATA_ENV:-${TELEOP_ROOT}/.venv_data_collection}/bin/python"
    CONSOLE_PYTHON="${CONSOLE_PYTHON/#\~/${HOME}}"
    [[ -x "${CONSOLE_PYTHON}" ]] || {
        echo "Missing collector environment: ${CONSOLE_PYTHON}; install the collector role or use T2_VLA_RECORD=0" >&2
        exit 2
    }
    MONITOR_HOST="${WEB_BIND}"
    [[ "${MONITOR_HOST}" != 0.0.0.0 ]] || MONITOR_HOST=127.0.0.1
    MONITOR_URL="${T2_VLA_MONITOR_URL:-http://${MONITOR_HOST}:${WEB_PORT}}"
    [[ "${WEB_PORT}" != 0 ]] || MONITOR_URL=off
    ROBOT_IP="${ROBOT_IP}" TASK_PROMPT="${PROMPT}" T2_ROBOT_OBS_PORT="${ROBOT_OBS_PORT}" \
        T2_VLA_MONITOR_URL="${MONITOR_URL}" \
        env -u PYTHONHOME -u PYTHONPATH "${CONSOLE_PYTHON}" \
        "${TELEOP_ROOT}/scripts/data_collection/ensure_vla_console.py" --session "${SESSION}-console"
elif [[ "${MODEL_SELECTION}" == web && "${WEB_PORT}" != 0 ]]; then
    [[ -f "${TELEOP_ROOT}/booster_deploy/data_collection/deployment_controls.py" ]] || {
        echo "Model controls not found; set T2_TELEOP_ROOT, or T2_MODEL_SELECTION=off on both hosts for explicit-model deployment" >&2
        exit 2
    }
    MODEL_SELECTION_ROOT="$(cd "${TELEOP_ROOT}" && pwd)"
fi

if tmux has-session -t "=${SESSION}" 2>/dev/null; then
    echo "tmux session already exists: ${SESSION}" >&2
    if [[ "${T2_TMUX_ATTACH:-1}" == 1 ]]; then
        if [[ -n "${TMUX:-}" ]]; then
            exec tmux switch-client -t "${SESSION}"
        fi
        exec tmux attach-session -t "${SESSION}"
    fi
    echo "attach with: tmux attach -t $(quote "${SESSION}")" >&2
    exit 2
fi
tmux new-session -d -s "${SESSION}" -n t2 -c "${ROOT}" "${POLICY_CMD}"
tmux set-option -g mouse on
tmux set-option -t "${SESSION}" mouse on
tmux set-option -t "${SESSION}" remain-on-exit on
tmux set-environment -t "${SESSION}" T2_VLA_MODEL_SELECTION_ROOT "${MODEL_SELECTION_ROOT}"
tmux select-pane -t "${SESSION}:t2.0" -T policy
if [[ -n "${T2_WEB_CONTROL_TOKEN:-}" ]]; then
    tmux set-environment -t "${SESSION}" T2_WEB_CONTROL_TOKEN "${T2_WEB_CONTROL_TOKEN}"
fi
for name in T2_WEB_HAND_OVERRIDE T2_WEB_HAND_LEFT_CLOSED T2_WEB_HAND_RIGHT_CLOSED; do
    if [[ -n "${!name:-}" ]]; then
        tmux set-environment -t "${SESSION}" "${name}" "${!name}"
    fi
done
tmux split-window -h -t "${SESSION}:t2" -c "${ROOT}" "${ADAPTER_CMD}"
tmux select-pane -t "${SESSION}:t2.1" -T adapter
tmux select-layout -t "${SESSION}:t2" even-horizontal
tmux select-pane -t "${SESSION}:t2.0"

echo "tmux session: ${SESSION}"
echo "policy:  ${POLICY_HOST}:${POLICY_PORT}"
echo "adapter: tcp://${ROBOT_IP}:${ROBOT_OBS_PORT} -> tcp://*:${TOKEN_PORT}"
if [[ "${RECORD}" == 0 ]]; then
    echo "record:  disabled (no exporter or collector environment required)"
    if [[ "${WEB_PORT}" != 0 ]]; then
        echo "web:     http://<server-ip>:${WEB_PORT} (model selection and VLA controls)"
    else
        echo "web:     disabled; use T2_MODEL_SELECTION=off or an explicit model on the robot"
    fi
elif [[ "${WEB_PORT}" != 0 ]]; then
    echo "backend: http://${MONITOR_HOST}:${WEB_PORT} (internal adapter API)"
else
    echo "backend: disabled"
fi
if [[ "${RECORD}" == 1 ]]; then
    echo "web:     http://<server-ip>:${T2_VLA_RECORD_WEB_PORT:-8090} (model selection, VLA, recording)"
    echo "console: ${SESSION}-console (persists across policy restarts; stop from its web page after saving)"
fi
if [[ -n "${T2_WEB_CONTROL_TOKEN:-}" ]]; then
    echo "control: authenticated robot state-machine control on tcp://${ROBOT_IP}:${ROBOT_WEB_CONTROL_PORT}"
else
    echo "control: disabled (set T2_WEB_CONTROL_TOKEN on both hosts to enable)"
fi

if [[ "${T2_TMUX_ATTACH:-1}" == 1 ]]; then
    if [[ -n "${TMUX:-}" ]]; then
        exec tmux switch-client -t "${SESSION}"
    fi
    exec tmux attach-session -t "${SESSION}"
fi

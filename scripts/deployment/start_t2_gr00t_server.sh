#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BOOSTER_ROOT="${T2_BOOSTER_DEPLOY_ROOT:-${ROOT}/../booster_deploy-hjw-t2-ufo}"
MODE="${T2_GR00T_MODE:-motion_command}"
if [[ -n "${T2_GR00T_MODEL:-}" ]]; then
  MODEL="${T2_GR00T_MODEL}"
elif [[ "${MODE}" == "token" ]]; then
  MODEL="${ROOT}/checkpoints/t2_eqds_motion_token_from_gr00t_4x4090/checkpoint-20000"
else
  MODEL="${ROOT}/checkpoints/t2_eqds_motion_command_from_gr00t_cups_4x4090/checkpoint-40000"
fi
EMBODIMENT="${T2_GR00T_EMBODIMENT:-new_embodiment}"
if [[ "${MODE}" == "token" ]]; then
  ROBOT_CONNECT="${1:?usage: T2_GR00T_MODE=token $0 ROBOT_IP [PROMPT] [ROBOT_OBS_PORT] [TOKEN_PORT] [PROFILE]}"
else
  ROBOT_CONNECT="${1:?usage: T2_GR00T_MODE=motion_command $0 ROBOT_IP [PROMPT] [ROBOT_OBS_PORT]}"
fi
PROMPT="${2:-walk forward}"
ROBOT_OBS_PORT="${3:-5560}"
TOKEN_PORT="${4:-5562}"
PROFILE="${5:-auto}"
COLLECT="${T2_GR00T_COLLECT:-0}"
DATASET_NAME="${T2_GR00T_DATASET_NAME:-t2_gr00t_$(date +%Y%m%d_%H%M%S)}"
POLICY_PORT="${POLICY_PORT:-5555}"
INTERVENTION="${T2_GR00T_INTERVENTION:-0}"
REFERENCE_PORT="${T2_GR00T_REFERENCE_PORT:-$([[ "${INTERVENTION}" == 1 ]] && echo 5567 || echo 5556)}"
JOINT_VELOCITY_SOURCE="${T2_GR00T_JOINT_VELOCITY_SOURCE:-difference}"
INFERENCE_SCHEDULE="${T2_GR00T_INFERENCE_SCHEDULE:-realtime_chunking}"
INFERENCE_HZ="${T2_GR00T_INFERENCE_HZ:-5.0}"
RTC_OVERLAP_FRAMES="${T2_GR00T_RTC_OVERLAP_FRAMES:-20}"
RTC_FROZEN_FRAMES="${T2_GR00T_RTC_FROZEN_FRAMES:-4}"
RTC_RAMP_RATE="${T2_GR00T_RTC_RAMP_RATE:-6.0}"
STATUS_INTERVAL_S="${T2_GR00T_STATUS_INTERVAL_S:-2.0}"
WEB_MONITOR="${T2_VLA_WEB_MONITOR:-1}"
WEB_BIND="${T2_VLA_WEB_BIND:-0.0.0.0}"
WEB_PORT="${T2_VLA_WEB_PORT:-8091}"
SESSION="${T2_GR00T_SERVER_SESSION:-t2-gr00t-server}"
HF_HOME_DIR="${HF_HOME:-${HOME}/.cache/huggingface}"
HF_HUB_CACHE_DIR="${HF_HUB_CACHE:-${HUGGINGFACE_HUB_CACHE:-${HF_HOME_DIR}/hub}}"

if [[ "${MODE}" != "motion_command" && "${MODE}" != "token" ]]; then
  echo "T2_GR00T_MODE must be motion_command or token" >&2
  exit 2
fi
if [[ "${PROFILE}" != "auto" && "${PROFILE}" != "pico" ]]; then
  echo "PROFILE must be auto or pico" >&2
  exit 2
fi
if [[ "${JOINT_VELOCITY_SOURCE}" != "difference" && "${JOINT_VELOCITY_SOURCE}" != "model" ]]; then
  echo "T2_GR00T_JOINT_VELOCITY_SOURCE must be difference or model" >&2
  exit 2
fi
if [[ "${INFERENCE_SCHEDULE}" != "realtime_chunking" && "${INFERENCE_SCHEDULE}" != "fixed_frequency" ]]; then
  echo "T2_GR00T_INFERENCE_SCHEDULE must be realtime_chunking or fixed_frequency" >&2
  exit 2
fi
if [[ "${WEB_MONITOR}" != 0 && "${WEB_MONITOR}" != 1 ]]; then
  echo "T2_VLA_WEB_MONITOR must be 0 or 1" >&2
  exit 2
fi
if [[ ! "${WEB_PORT}" =~ ^[0-9]+$ ]] || (( WEB_PORT < 1 || WEB_PORT > 65535 )); then
  echo "T2_VLA_WEB_PORT must be in [1, 65535]" >&2
  exit 2
fi
if [[ "${PROFILE}" == "pico" ]]; then
  echo "[t2-gr00t-server] PROFILE=pico is legacy convenience; runtime attach script is preferred." >&2
fi
if [[ "${MODE}" == "motion_command" && ( "${PROFILE}" != "auto" || "${COLLECT}" == "1" ) ]]; then
  echo "motion_command mode does not support PROFILE or collection in this script." >&2
  exit 2
fi

for item in "${MODEL}/config.json" "${MODEL}/processor_config.json" "${MODEL}/model.safetensors.index.json"; do
  test -s "${item}" || { echo "missing checkpoint file: ${item}" >&2; exit 2; }
done
test -d "${HF_HUB_CACHE_DIR}/models--nvidia--Cosmos-Reason2-2B" || {
  echo "missing local Cosmos cache under ${HF_HUB_CACHE_DIR}" >&2
  exit 2
}
if [[ "${WEB_MONITOR}" == 1 ]]; then
  test -s "${BOOSTER_ROOT}/scripts/t2_vla_web_monitor.py" || {
    echo "missing T2 VLA web monitor: ${BOOSTER_ROOT}/scripts/t2_vla_web_monitor.py" >&2
    exit 2
  }
fi

ADAPTER_WEB_ARGS=""
if [[ "${WEB_MONITOR}" == 1 ]]; then
  printf -v ADAPTER_WEB_ARGS ' --web-bind %q --web-port %q --web-title %q' "${WEB_BIND}" "${WEB_PORT}" "T2 GR00T VLA Monitor"
fi
cd "${ROOT}"
tmux kill-session -t "${SESSION}" 2>/dev/null || true
tmux new-session -d -s "${SESSION}" -n policy \
  "cd $(printf '%q' "${ROOT}") && HF_HOME=$(printf '%q' "${HF_HOME_DIR}") HF_HUB_CACHE=$(printf '%q' "${HF_HUB_CACHE_DIR}") HUGGINGFACE_HUB_CACHE=$(printf '%q' "${HF_HUB_CACHE_DIR}") GROOT_HF_LOCAL_FIRST=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python gr00t/eval/run_gr00t_server.py --model-path $(printf '%q' "${MODEL}") --embodiment-tag $(printf '%q' "${EMBODIMENT}") --device cuda:0 --host 0.0.0.0 --port ${POLICY_PORT} --offline; rc=\$?; echo \"[policy exited with status \${rc}]\"; exec bash"
tmux set-option -t "${SESSION}" remain-on-exit on
tmux set-option -t "${SESSION}" mouse on
if [[ "${MODE}" == "token" ]]; then
  tmux split-window -h -t "${SESSION}:policy" \
    "cd $(printf '%q' "${ROOT}") && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/deployment/t2_gr00t_token_adapter.py --robot-connect tcp://$(printf '%q' "${ROBOT_CONNECT}"):${ROBOT_OBS_PORT} --control-connect tcp://$(printf '%q' "${ROBOT_CONNECT}"):5565 --policy-host 127.0.0.1 --policy-port ${POLICY_PORT} --token-port ${TOKEN_PORT} --prompt $(printf '%q' "${PROMPT}") ${ADAPTER_WEB_ARGS}; rc=\$?; echo \"[token adapter exited with status \${rc}]\"; exec bash"
fi
if [[ "${MODE}" == "motion_command" ]]; then
  tmux split-window -h -t "${SESSION}:policy" \
    "cd $(printf '%q' "${ROOT}") && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/deployment/t2_gr00t_motion_command_adapter.py --robot-connect tcp://$(printf '%q' "${ROBOT_CONNECT}"):${ROBOT_OBS_PORT} --policy-port ${POLICY_PORT} --prompt $(printf '%q' "${PROMPT}") --inference-schedule $(printf '%q' "${INFERENCE_SCHEDULE}") --inference-hz $(printf '%q' "${INFERENCE_HZ}") --rtc-overlap-frames $(printf '%q' "${RTC_OVERLAP_FRAMES}") --rtc-frozen-frames $(printf '%q' "${RTC_FROZEN_FRAMES}") --rtc-ramp-rate $(printf '%q' "${RTC_RAMP_RATE}") --joint-velocity-source $(printf '%q' "${JOINT_VELOCITY_SOURCE}") --status-interval-s $(printf '%q' "${STATUS_INTERVAL_S}") --reference-bind 0.0.0.0 --reference-port ${REFERENCE_PORT} ${ADAPTER_WEB_ARGS}; rc=\$?; echo \"[motion-command adapter exited with status \${rc}]\"; exec bash"
fi
if [[ "${MODE}" == "token" && "${PROFILE}" == "pico" ]]; then
  TELEOP_ROOT="${T2_TELEOP_ROOT:-/home/ubuntu/projects/gr00t--full-body-control}"
  TELEOP_PYTHON="${T2_PICO_TELEOP_PYTHON:-${TELEOP_ROOT}/.venv_teleop/bin/python}"
  tmux split-window -v -t "${SESSION}:policy.0" \
    "cd $(printf '%q' "${TELEOP_ROOT}") && $(printf '%q' "${TELEOP_PYTHON}") scripts/pico_rt_zmq_publisher.py --bind 0.0.0.0 --port 5566 --print-interval 50 & pico=\$!; $(printf '%q' "${TELEOP_PYTHON}") scripts/retarget_rt_zmq_worker.py --input-source pico_rt --input-host 127.0.0.1 --input-port 5566 --robot-name t2 --output-bind 0.0.0.0 --output-port 5556 --print-interval 50; rc=\$?; kill \$pico 2>/dev/null || true; wait \$pico 2>/dev/null || true; echo \"[PICO/GMR exited with status \${rc}]\"; exec bash"
fi
if [[ "${MODE}" == "token" && "${COLLECT}" == "1" ]]; then
  EXPORTER_PYTHON="${T2_DATA_EXPORTER_PYTHON:-${ROOT}/../booster_deploy-hjw-t2-ufo/.venv_data_collection/bin/python}"
  tmux split-window -v -t "${SESSION}:policy.1" \
    "cd $(printf '%q' "${ROOT}/../booster_deploy-hjw-t2-ufo") && $(printf '%q' "${EXPORTER_PYTHON}") scripts/run_t2_data_exporter.py --robot-endpoint tcp://$(printf '%q' "${ROBOT_CONNECT}"):${ROBOT_OBS_PORT} --task-prompt $(printf '%q' "${PROMPT}") --dataset-name $(printf '%q' "${DATASET_NAME}"); rc=\$?; echo \"[exporter exited with status \${rc}]\"; exec bash"
fi
tmux select-layout -t "${SESSION}:policy" tiled
if [[ "${MODE}" == "motion_command" ]]; then
  echo "policy and motion-command adapter ready; start the robot deploy script separately" >&2
fi
if [[ "${WEB_MONITOR}" == 1 ]]; then
  echo "VLA web monitor: http://127.0.0.1:${WEB_PORT} or http://<server-ip>:${WEB_PORT}" >&2
fi
tmux attach -t "${SESSION}"

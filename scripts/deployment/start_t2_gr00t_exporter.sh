#!/usr/bin/env bash
set -euo pipefail

ROBOT_IP="${1:?usage: $0 ROBOT_IP [PROMPT] [DATASET_NAME]}"
PROMPT="${2:-walk forward}"
DATASET_NAME="${3:-t2_gr00t_$(date +%Y%m%d_%H%M%S)}"
T2_ROOT="${T2_DEPLOY_ROOT:-/home/ubuntu/projects/booster_deploy-hjw-t2-ufo}"
PYTHON="${T2_DATA_EXPORTER_PYTHON:-${T2_ROOT}/.venv_data_collection/bin/python}"
SESSION="${T2_EXPORTER_SESSION:-t2-gr00t-exporter}"

[[ -x "${PYTHON}" ]] || { echo "missing exporter environment: ${PYTHON}" >&2; exit 2; }
command -v tmux >/dev/null || { echo "tmux is required" >&2; exit 2; }
tmux new-session -d -s "${SESSION}" "cd $(printf '%q' "${T2_ROOT}") && exec $(printf '%q' "${PYTHON}") scripts/run_t2_data_exporter.py --robot-endpoint tcp://$(printf '%q' "${ROBOT_IP}"):5560 --task-prompt $(printf '%q' "${PROMPT}") --dataset-name $(printf '%q' "${DATASET_NAME}")"
tmux set-option -t "${SESSION}" remain-on-exit on
tmux set-option -t "${SESSION}" mouse on
echo "exporter started: ${SESSION}; c=start/stop/save, x=discard"
exec tmux attach -t "${SESSION}"

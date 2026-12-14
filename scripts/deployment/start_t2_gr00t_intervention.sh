#!/usr/bin/env bash
set -euo pipefail

# Optional runtime attachment: starts the existing PICO -> GMR chain without
# restarting GR00T, token adapter, or the robot process.
TELEOP_ROOT="${T2_TELEOP_ROOT:-/home/ubuntu/projects/gr00t--full-body-control}"
TELEOP_PYTHON="${T2_PICO_TELEOP_PYTHON:-${TELEOP_ROOT}/.venv_teleop/bin/python}"
SESSION="${T2_INTERVENTION_SESSION:-t2-gr00t-intervention}"
PICO_PORT="${T2_PICO_PORT:-5566}"
GMR_PORT="${T2_GMR_PORT:-5556}"
ATTACH=1

while (($#)); do
  case "$1" in
    --no-attach) ATTACH=0; shift ;;
    -h|--help)
      echo "usage: $0 [--no-attach]"
      exit 0
      ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -x "${TELEOP_PYTHON}" ]] || { echo "missing PICO environment: ${TELEOP_PYTHON}" >&2; exit 2; }
command -v tmux >/dev/null || { echo "tmux is required" >&2; exit 2; }
tmux has-session -t "${SESSION}" 2>/dev/null && {
  echo "session already exists: ${SESSION}"
  echo "tmux attach -t ${SESSION}"
  exit 0
}

PICO_CMD="cd $(printf '%q' "${TELEOP_ROOT}") && exec $(printf '%q' "${TELEOP_PYTHON}") scripts/pico_rt_zmq_publisher.py --bind 0.0.0.0 --port ${PICO_PORT} --print-interval 50"
GMR_CMD="cd $(printf '%q' "${TELEOP_ROOT}") && exec $(printf '%q' "${TELEOP_PYTHON}") scripts/retarget_rt_zmq_worker.py --input-source pico_rt --input-host 127.0.0.1 --input-port ${PICO_PORT} --robot-name t2 --output-bind 0.0.0.0 --output-port ${GMR_PORT} --print-interval 50"
tmux new-session -d -s "${SESSION}" -n intervention
tmux set-option -t "${SESSION}" remain-on-exit on
tmux set-option -t "${SESSION}" mouse on
tmux split-window -h -t "${SESSION}:intervention"
tmux send-keys -t "${SESSION}:intervention.0" "exec bash --noprofile --norc -c $(printf '%q' "${PICO_CMD}")" C-m
tmux send-keys -t "${SESSION}:intervention.1" "exec bash --noprofile --norc -c $(printf '%q' "${GMR_CMD}")" C-m
echo "PICO/GMR intervention attached: tcp://<server>:${PICO_PORT} control, tcp://<server>:${GMR_PORT} reference"
if (( ATTACH )); then
  exec tmux attach -t "${SESSION}"
fi

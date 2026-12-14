#!/usr/bin/env bash

T2_DEFAULT_MODALITY_CONFIG_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/t2_eqds_motion_token_hand_obs_current_state_config.py"
STATE_DROPOUT_PROB="${STATE_DROPOUT_PROB:-0.2}"
TRAINING_TIME_RTC="${TRAINING_TIME_RTC:-1}"
RTC_MAX_DELAY="${RTC_MAX_DELAY:-8}"
RTC_MASK_LOSS="${RTC_MASK_LOSS:-1}"

TRAINING_TIME_RTC_ARGS=()
case "$TRAINING_TIME_RTC" in
    1|true|yes|on) TRAINING_TIME_RTC_ARGS+=(--use-training-time-rtc) ;;
    0|false|no|off) TRAINING_TIME_RTC_ARGS+=(--no-use-training-time-rtc) ;;
    *)
        echo "TRAINING_TIME_RTC must be 0/1 (or true/false), got: $TRAINING_TIME_RTC" >&2
        return 2
        ;;
esac
if [[ ! "$RTC_MAX_DELAY" =~ ^[0-9]+$ ]] || (( 10#$RTC_MAX_DELAY >= 40 )); then
    echo "RTC_MAX_DELAY must be an integer from 0 to 39, got: $RTC_MAX_DELAY" >&2
    return 2
fi
TRAINING_TIME_RTC_ARGS+=(--rtc-max-delay "$RTC_MAX_DELAY")
case "$RTC_MASK_LOSS" in
    1|true|yes|on) TRAINING_TIME_RTC_ARGS+=(--rtc-mask-loss) ;;
    0|false|no|off) TRAINING_TIME_RTC_ARGS+=(--no-rtc-mask-loss) ;;
    *)
        echo "RTC_MASK_LOSS must be 0/1 (or true/false), got: $RTC_MASK_LOSS" >&2
        return 2
        ;;
esac

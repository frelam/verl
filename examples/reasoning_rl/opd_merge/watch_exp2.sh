#!/usr/bin/env bash
# Guardian for exp2 (mixed_rl_b_512_lr35): keeps exactly one trainer alive.
#
#   setsid nohup bash opd_merge/watch_exp2.sh >> logs/exp2_guard.log 2>&1 < /dev/null &
#
# Every INTERVAL seconds (default 180):
#   * trainer alive and log fresh            -> heartbeat, nothing else
#   * trainer alive but log frozen           -> after 2 consecutive stale ticks (~40 min) kill + restart
#   * trainer gone                           -> restart from the newest ckpt of $RUN_NAME
#   * 3 restarts in a row without a 1 h healthy stretch -> 30 min circuit break
# Restarts always go through relaunch_exp2.sh with opd_merge/exp2_env.sh, so the config
# cannot drift. Create opd_merge/EXP2_STOP to stop the guardian (and leave the trainer alone).
#
# This script never touches any other run: it only matches "verl.trainer.main_ppo.*$RUN_NAME".
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
cd "$ROOT" || exit 1
# shellcheck disable=SC1091
source opd_merge/exp2_env.sh

LOG=$ROOT/logs/${RUN_NAME}.log
GLOG=$ROOT/logs/exp2_guard.log
HB=$ROOT/logs/exp2_guard.heartbeat
STOP=$ROOT/opd_merge/EXP2_STOP
CNTF=$ROOT/logs/.exp2_restart_count
INTERVAL=${INTERVAL:-180}
STALE_MIN=${STALE_MIN:-35}

exec 9>"$ROOT/.exp2_guard.lock" || exit 1
if ! flock -n 9; then
    echo "[$(date '+%F %T')] another guardian holds the lock — exiting" >> "$GLOG"
    exit 0
fi

log() { echo "[$(date '+%F %T')] $*" >> "$GLOG"; }

steps() { grep -ac ' - training/global_step' "$LOG" 2>/dev/null || echo 0; }

log "guardian started (run=$RUN_NAME interval=${INTERVAL}s stale=${STALE_MIN}m)"
tick=0
stale_hits=0
healthy_since=0

while true; do
    tick=$((tick + 1))
    date +%s > "$HB"

    if [ -f "$STOP" ]; then
        log "stop flag $STOP present — guardian exiting, trainer left as is"
        exit 0
    fi

    PID=$(pgrep -f "verl.trainer.main_ppo.*${RUN_NAME}" | head -1 || true)
    now=$(date +%s)
    mt=$(stat -Lc %Y "$LOG" 2>/dev/null || echo 0)
    age=$(( (now - mt) / 60 ))

    if [ -n "${PID:-}" ]; then
        if [ "$age" -ge "$STALE_MIN" ]; then
            stale_hits=$((stale_hits + 1))
            log "WARN pid=$PID alive but $LOG is ${age}m old (stale hit $stale_hits/2)"
            if [ "$stale_hits" -lt 2 ]; then
                sleep "$INTERVAL"; continue
            fi
            log "ALARM frozen for ~$((age))m — TERM pid=$PID, will restart"
            kill -TERM "$PID" 2>/dev/null
            sleep 40
            pkill -KILL -f "verl.trainer.main_ppo.*${RUN_NAME}" 2>/dev/null
            sleep 10
        else
            stale_hits=0
            if [ -z "${healthy_since:-0}" ] || [ "${healthy_since:-0}" -eq 0 ]; then
                healthy_since=$now
            fi
            # a full hour of health resets the restart counter
            if [ $((now - healthy_since)) -ge 3600 ] && [ "$(cat "$CNTF" 2>/dev/null || echo 0)" != "0" ]; then
                echo 0 > "$CNTF"; log "1 h healthy — restart counter reset"
            fi
            if [ $((tick % 20)) -eq 0 ]; then
                log "ok pid=$PID log_age=${age}m steps=$(steps)"
            fi
            sleep "$INTERVAL"; continue
        fi
    else
        healthy_since=0
        log "trainer for $RUN_NAME not running (steps=$(steps))"
    fi

    # ---- restart path ----
    cnt=$(cat "$CNTF" 2>/dev/null || echo 0)
    if [ "${cnt:-0}" -ge 3 ]; then
        log "CIRCUIT BREAK after $cnt restarts without a healthy hour — sleeping 30m"
        sleep 1800 9>&-   # do not let the lock fd leak into an orphaned sleep
        echo 0 > "$CNTF"
        continue
    fi
    echo $((cnt + 1)) > "$CNTF"
    NEWEST=$(ls -d "$ROOT"/checkpoints_mixed_rl/"$RUN_NAME"/global_step_* 2>/dev/null | sort -V | tail -1 || true)
    log "restarting (attempt $((cnt + 1))) resume=$([ -n "${NEWEST:-}" ] && echo "$NEWEST" || echo 'step-20 seed') total_steps=$TOTAL_STEPS"
    # shellcheck disable=SC1091
    ( exec 9>&-; source opd_merge/exp2_env.sh; bash opd_merge/relaunch_exp2.sh "$PPO_TOK" ) >> "$GLOG" 2>&1
    sleep 120
done

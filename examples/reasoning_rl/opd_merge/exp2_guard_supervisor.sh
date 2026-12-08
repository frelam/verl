#!/usr/bin/env bash
# Cron supervisor (no_agent): revive opd_merge/watch_exp2.sh if it died.
# Prints nothing when healthy, so the cron stays silent.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
cd "$ROOT" || exit 1
HB=$ROOT/logs/exp2_guard.heartbeat
GLOG=$ROOT/logs/exp2_guard.log

PID=$(pgrep -f "bash opd_merge/watch_exp2.sh" | head -1 || true)
if [ -z "${PID:-}" ]; then
    echo "[$(date '+%F %T')] guardian not running — restarting" >> "$GLOG"
    setsid nohup bash "$ROOT/opd_merge/watch_exp2.sh" >> "$GLOG" 2>&1 < /dev/null &
    sleep 5
    echo "guardian restarted pid=$(pgrep -f 'bash opd_merge/watch_exp2.sh' | head -1) at $(date '+%F %T')"
    exit 0
fi

AGE=$(( $(date +%s) - $(cat "$HB" 2>/dev/null || echo 0) ))
if [ "$AGE" -gt 900 ]; then
    echo "[$(date '+%F %T')] guardian pid=$PID hung (heartbeat ${AGE}s) — killing and restarting" >> "$GLOG"
    kill -TERM "$PID" 2>/dev/null; sleep 5; kill -KILL "$PID" 2>/dev/null
    setsid nohup bash "$ROOT/opd_merge/watch_exp2.sh" >> "$GLOG" 2>&1 < /dev/null &
    sleep 5
    echo "guardian restarted after hang, new pid=$(pgrep -f 'bash opd_merge/watch_exp2.sh' | head -1) at $(date '+%F %T')"
fi
exit 0

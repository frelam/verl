#!/usr/bin/env bash
# Waits for the c<=2 chain to finish, then starts the hard-dataset chain (run_hard.sh).
# Armed via cron check: if c<=2 chain is DONE and this launcher has not fired yet, it starts.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
LOG=$ROOT/rft/c_le2_chain.log
while true; do
    if grep -q "CHAIN DONE" "$LOG" 2>/dev/null; then
        break
    fi
    sleep 60
done
if ! (ps -eo args | grep -v grep | grep -q "run_hard.sh"); then
    echo "[$(date '+%F %T')] c<=2 chain done -> launching hard chain" >> $ROOT/rft/hard_chain.log
    cd $ROOT/rft && exec bash run_hard.sh
fi

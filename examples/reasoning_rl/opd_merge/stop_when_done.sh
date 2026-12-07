#!/usr/bin/env bash
# Stop the exp2 guardian once training has actually finished, so it does not relaunch the trainer
# from the last checkpoint forever (the relaunch would exit immediately at step == TOTAL_STEPS and
# the guardian would keep retrying every 3 minutes).
#
#   bash opd_merge/stop_when_done.sh [TOTAL_STEPS]
#
# Silent while training is still running; prints one line when it arms the stop.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
cd "$ROOT" || exit 1
# shellcheck disable=SC1091
source opd_merge/exp2_env.sh
RUN_NAME=${RUN_NAME:-mixed_rl_b_512_lr35}
TOTAL=${1:-${TOTAL_STEPS:-142}}

STOP=$ROOT/opd_merge/EXP2_STOP
CKPT=$ROOT/checkpoints_mixed_rl/$RUN_NAME
DONE_F=$(cat "$CKPT/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)

[ -f "$STOP" ] && exit 0
[ "${DONE_F:-0}" -ge "$TOTAL" ] 2>/dev/null || exit 0

# only arm when no trainer for this run is alive (the final validation may still be running)
alive=0
for p in $(ps -eo pid,args | grep "[v]erl.trainer.main_ppo" | awk '{print $1}'); do
    if tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "$RUN_NAME"; then alive=1; fi
done
[ "$alive" = 1 ] && exit 0

date '+%F %T' > "$STOP"
echo "[$(date '+%F %T')] training finished at step $DONE_F/$TOTAL — EXP2_STOP set, guardian will idle" \
    >> "$ROOT/logs/exp2_guard.log"
echo "exp2 finished at step $DONE_F/$TOTAL; guardian stopped (logs/.exp2_guard.lock free)."

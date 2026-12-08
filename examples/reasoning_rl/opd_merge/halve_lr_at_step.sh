#!/usr/bin/env bash
# Halve the actor learning rate once a given checkpoint exists, then let the guardian resume.
#
#   bash opd_merge/halve_lr_at_step.sh [STEP=40] [NEW_LR=1.75e-6]
#
# Idempotent: marker logs/.lr_halved_at_<STEP>. Silent (and exit 0) until global_step_<STEP> is on
# disk, so it is safe to run from a cron every few minutes.
#
# The LR lives in opd_merge/exp2_env.sh, which watch_exp2.sh sources on every restart, so editing
# the file and stopping the trainer is enough: the guardian relaunches from the newest checkpoint
# with the new LR. We kill it rather than wait for a natural boundary because a step takes ~1 h.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
cd "$ROOT" || exit 1

STEP=${1:-40}
NEW_LR=${2:-1.75e-6}
# shellcheck disable=SC1091
source opd_merge/exp2_env.sh
RUN_NAME=${RUN_NAME:-mixed_rl_b_512_lr35}

MARK=$ROOT/logs/.lr_halved_at_$STEP
CK=$ROOT/checkpoints_mixed_rl/$RUN_NAME/global_step_$STEP
LOG=$ROOT/logs/lr_schedule.log

[ -f "$MARK" ] && exit 0
[ -d "$CK" ] || exit 0

OLD_LR=$(grep -m1 '^export ACTOR_LR=' opd_merge/exp2_env.sh | cut -d= -f2)
if [ "$OLD_LR" = "$NEW_LR" ]; then
    : > "$MARK"
    exit 0
fi

# 1. rewrite the canonical config first, so any restart picks it up
sed -i "s/^export ACTOR_LR=.*/export ACTOR_LR=$NEW_LR/" opd_merge/exp2_env.sh
grep -q "^export ACTOR_LR=$NEW_LR$" opd_merge/exp2_env.sh || { echo "ERROR: LR rewrite failed" >&2; exit 1; }
echo "[$(date '+%F %T')] step $STEP reached: ACTOR_LR $OLD_LR -> $NEW_LR (resume $CK)" >> "$LOG"

# 2. stop the trainer; watch_exp2.sh restarts from the newest ckpt within ~3 min.
#    Match on the full cmdline + run name; never pgrep a pattern that also appears in this script.
for p in $(ps -eo pid,args | grep "[v]erl.trainer.main_ppo" | awk '{print $1}'); do
    if tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "$RUN_NAME"; then
        kill -TERM "$p" && echo "[$(date '+%F %T')]   TERM pid=$p" >> "$LOG"
    fi
done

: > "$MARK"
echo "[$(date '+%F %T')]   marker written; waiting for guardian relaunch at LR=$NEW_LR" >> "$LOG"

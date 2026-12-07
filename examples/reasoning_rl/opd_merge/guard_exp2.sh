#!/usr/bin/env bash
# Restart-on-death guard for mixed_rl_b_1024.
# The 16->32 card run died at 21/31 steps from an external SIGTERM while blocked in
# ray.get (nothing in the log, no OOM in dmesg) - the driver was simply signalled.
# This guard keeps exp2 alive across such kills: it relaunches with RESUME_MODE=auto,
# which makes verl pick up the newest checkpoint in the same output dir.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
NEW=mixed_rl_b_1024
TOTAL=${TOTAL:-49}
LOG=$ROOT/logs/${NEW}.log
GLOG=$ROOT/logs/guard_exp2.log
say() { echo "[$(date '+%F %T')] $*" >> "$GLOG"; }

say "guard armed (target $TOTAL steps)"
sleep 180   # let the already-running instance get going

while :; do
    if ! ps -eo args | grep -q "[m]ain_ppo.*experiment_name=${NEW}"; then
        if grep -aq "Training Progress: 100%" "$LOG" 2>/dev/null; then
            say "run finished normally"; break
        fi
        STEPS=$(grep -ac "critic/rewards/mean" "$LOG" 2>/dev/null || true)
        STEPS=${STEPS:-0}
        if [ "$STEPS" -ge "$TOTAL" ]; then
            say "reached $STEPS/$TOTAL steps, guard exiting"; break
        fi
        say "trainer gone at $STEPS/$TOTAL steps -> relaunch with RESUME_MODE=auto"
        cd "$ROOT" || exit 1
        SHARDS=$(ls $ROOT/data/opd_merge_b/shard/part-*.parquet | tr '\n' ',' | sed 's/,$//')
        RUN_NAME=$NEW NNODES=2 DATA_DIR=$ROOT/data/opd_merge_b \
            TRAIN_FILES="$SHARDS" \
            RESUME_MODE=auto \
            TRAIN_BATCH_SIZE=1024 PPO_MINI_BATCH_SIZE=256 ROLLOUT_N=32 ACTOR_LR=5e-6 \
            CLIP_LOW=0.2 CLIP_HIGH=0.5 LOSS_AGG_MODE=token-mean \
            ROLLOUT_GPU_MEM_UTIL=0.55 ROLLOUT_MAX_SEQS=128 ROLLOUT_MAX_BATCHED_TOKENS=32768 \
            AGENT_WORKERS=32 SAVE_FREQ=5 TOTAL_EPOCHS=1 \
            bash opd_merge/launch_mixed_rl.sh >> "$ROOT/logs/${NEW}.driver.log" 2>&1
        say "relaunch returned rc=$?"
        sleep 120
    fi
    sleep 120
done

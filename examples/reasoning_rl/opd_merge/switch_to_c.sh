#!/usr/bin/env bash
# Switch exp2 to the option-C dataset (math-boosted) + the three-set validation, at step N.
#
#   bash opd_merge/switch_to_c.sh [STEP]      (default 30; exits silently until the ckpt exists)
#
# What it does, once checkpoints_mixed_rl/$RUN_NAME/global_step_$STEP exists:
#   1. rewrites opd_merge/exp2_env.sh to point at data/opd_merge_c (5 shards, 50,438 rows) and the
#      three validation files (AIME24/25 + HumanEval + BFCL),
#   2. stops the current trainer; the bash guardian (opd_merge/watch_exp2.sh) restarts it within
#      ~3 minutes with the new config, resuming from global_step_$STEP,
#   3. falls back to launching directly if no trainer is back after 5 minutes.
#
# Idempotent: a marker file stops it from firing a second time.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
cd "$ROOT" || exit 1

STEP=${1:-30}
# shellcheck disable=SC1091
source opd_merge/exp2_env.sh
RUN_NAME=${RUN_NAME:-mixed_rl_b_512_lr35}
MARK=$ROOT/logs/.switched_to_c_$STEP
CK=$ROOT/checkpoints_mixed_rl/$RUN_NAME/global_step_$STEP

[ -f "$MARK" ] && exit 0
[ -d "$CK" ] || exit 0

# row count of the new dataset, so the epoch length always matches what is on disk
ROWS=$(/usr/local/python3.12.13/bin/python - <<PY
import glob
import pyarrow.parquet as pq
print(sum(pq.ParquetFile(f).metadata.num_rows for f in sorted(glob.glob("$ROOT/data/opd_merge_c/shard/part-*.parquet"))))
PY
)
[ -n "${ROWS:-}" ] && [ "$ROWS" -gt 1000 ] || { echo "ERROR: bad row count '$ROWS'" >&2; exit 1; }
NEW_TOTAL=$((STEP + (ROWS + 511) / 512))

kill_trainer() {
    for p in $(pgrep -f "verl.trainer.main_ppo" 2>/dev/null); do
        tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "$RUN_NAME" && kill -TERM "$p"
    done
}

trainer_pid() {
    for p in $(pgrep -f "verl.trainer.main_ppo" 2>/dev/null); do
        tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "$RUN_NAME" && { echo "$p"; return; }
    done
}

echo "[$(date '+%F %T')] switching exp2 to dataset C at step $STEP (resume $CK)"

cat > opd_merge/exp2_env.sh <<EOF
# Canonical config for exp2 (mixed-data GRPO). Rewritten by opd_merge/switch_to_c.sh at step $STEP.
# Dataset C = option-B shards + Omni-MATH + NuminaMath-1.5 competition geometry/NT/combinatorics.
export RUN_NAME=$RUN_NAME
export ACTOR_LR=3.5e-6
export CLIP_LOW=0.2
export CLIP_HIGH=0.28
export LOSS_AGG_MODE=seq-mean-token-mean
export TRAIN_BATCH_SIZE=512
export PPO_MINI_BATCH_SIZE=128
export ROLLOUT_N=32
export VAL_N=4
export VAL_TOP_K=20
export MAX_RESPONSE_LENGTH=24576
export ULYSSES_SP=4
export PPO_TOK=20480
export DATA_ROWS='$ROWS'
export DATA_DIR=$ROOT/data/opd_merge_c
export SH=$ROOT/data/opd_merge_c/shard
export TRAIN_FILES=$ROOT/data/opd_merge_c/shard/part-00.parquet,$ROOT/data/opd_merge_c/shard/part-01.parquet,$ROOT/data/opd_merge_c/shard/part-02.parquet,$ROOT/data/opd_merge_c/shard/part-03.parquet,$ROOT/data/opd_merge_c/shard/part-04.parquet
export VAL_FILES=$ROOT/data/opd_merge_c/val_aime.parquet,$ROOT/data/opd_merge_c/val_humaneval.parquet,$ROOT/data/opd_merge_c/val_bfcl.parquet
export TOTAL_STEPS=$NEW_TOTAL
export SAVE_FREQ=5
export TEST_FREQ=5
export ROLLOUT_GPU_MEM_UTIL=0.55
export ROLLOUT_MAX_SEQS=128
export ROLLOUT_MAX_BATCHED_TOKENS=32768
export AGENT_WORKERS=32
EOF
touch "$MARK"
echo "  env rewritten: data/opd_merge_c, val = aime + humaneval + bfcl, total_steps=$NEW_TOTAL"

kill_trainer
echo "  trainer stopped, waiting for the guardian to relaunch…"
for _ in $(seq 1 30); do
    sleep 10
    if [ -n "$(trainer_pid)" ]; then
        echo "  trainer back, pid=$(trainer_pid)"
        exit 0
    fi
done
echo "  no trainer after 5 min — launching directly"
bash opd_merge/relaunch_exp2.sh "$PPO_TOK" >> "$ROOT/logs/${RUN_NAME}.out" 2>&1 &
sleep 15
echo "  direct launch pid=$(trainer_pid)"
exit 0

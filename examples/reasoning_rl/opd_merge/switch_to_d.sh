#!/usr/bin/env bash
# Switch exp2 from dataset C to dataset D (the capability increment) at a checkpoint boundary.
#
#   bash opd_merge/switch_to_d.sh [STEP]          default 80; exits silently until that ckpt exists
#   DRY=1 bash opd_merge/switch_to_d.sh 80        show what would change, change nothing
#
# Unlike switch_to_c.sh this does NOT rewrite exp2_env.sh wholesale — that heredoc is a stale
# snapshot (lr 3.5e-6 / n=32 / seq-mean-token-mean) and would silently undo the stage8 recipe. Only
# the four data lines and DATA_ROWS are edited; TOTAL_STEPS stays 142 so the LR schedule and the
# wall-clock budget do not change.
#
# After the edit it stops the trainer; the guardian (opd_merge/watch_exp2.sh) relaunches from the
# newest checkpoint within ~3 minutes, which also reloads compute_score.py / bench_rewards.py, so
# the reward fixes take effect in the same restart.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
cd "$ROOT" || exit 1
STEP=${1:-80}
DRY=${DRY:-0}
# shellcheck disable=SC1091
source opd_merge/exp2_env.sh
RUN_NAME=${RUN_NAME:-mixed_rl_b_512_lr35}
MARK=$ROOT/logs/.switched_to_d_$STEP
CK=$ROOT/checkpoints_mixed_rl/$RUN_NAME/global_step_$STEP
NEW=$ROOT/data/opd_merge_d

[ -f "$MARK" ] && exit 0
[ -d "$CK" ] || exit 0
NFILES=$(find "$CK" -type f | wc -l)
[ "$NFILES" -ge 60 ] || exit 0          # wait for a complete checkpoint (~71 files)

FILES=$(ls "$NEW"/shard/part-0*.parquet 2>/dev/null | paste -sd, -)
[ -n "$FILES" ] || { echo "ERROR: no shards under $NEW/shard" >&2; exit 1; }
SEED=$(( ${DATA_SEED:-20261207} + 1 ))   # fresh sampler order so the new mix is not a replay of C
ROWS=$(/usr/local/python3.12.13/bin/python - <<PY
import glob
import pyarrow.parquet as pq
print(sum(pq.ParquetFile(f).metadata.num_rows for f in sorted(glob.glob("$NEW/shard/part-*.parquet"))))
PY
)
[ -n "${ROWS:-}" ] && [ "$ROWS" -gt 50000 ] || { echo "ERROR: bad row count '$ROWS'" >&2; exit 1; }

if [ "$DRY" = "1" ]; then
    echo "DRY: would switch at step $STEP (ckpt has $NFILES files)"
    echo "DRY: DATA_ROWS=$ROWS"
    echo "DRY: DATA_DIR=$NEW"
    echo "DRY: TRAIN_FILES=$FILES"
    echo "DRY: DATA_SEED $DATA_SEED -> $SEED"
    echo "DRY: keeping ACTOR_LR=$ACTOR_LR LOSS_AGG_MODE=$LOSS_AGG_MODE ROLLOUT_N=$ROLLOUT_N TOTAL_STEPS=$TOTAL_STEPS"
    exit 0
fi

trainer_pids() {
    for p in $(pgrep -f "verl.trainer.main_ppo" 2>/dev/null); do
        tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "$RUN_NAME" && echo "$p"
    done
}

echo "[$(date '+%F %T')] switching exp2 to dataset D at step $STEP ($ROWS rows, resume $CK)"
sed -i \
    -e "s#^export DATA_ROWS=.*#export DATA_ROWS='$ROWS'#" \
    -e "s#^export DATA_DIR=.*#export DATA_DIR=$NEW#" \
    -e "s#^export SH=.*#export SH=$NEW/shard#" \
    -e "s#^export TRAIN_FILES=.*#export TRAIN_FILES=$FILES#" \
    -e "s#^export DATA_SEED=.*#export DATA_SEED=$SEED#" \
    opd_merge/exp2_env.sh
touch "$MARK"
grep -E "^export (DATA_SEED|DATA_ROWS|DATA_DIR|TRAIN_FILES|TOTAL_STEPS|ACTOR_LR|LOSS_AGG_MODE|ROLLOUT_N)" opd_merge/exp2_env.sh

for p in $(trainer_pids); do kill -TERM "$p" && echo "  TERM $p"; done
echo "  waiting for the guardian to relaunch…"
for _ in $(seq 1 36); do
    sleep 10
    P=$(trainer_pids | head -1)
    if [ -n "${P:-}" ]; then
        sleep 20
        CMD=$(tr '\0' '\n' < "/proc/$P/cmdline" 2>/dev/null)
        echo "  trainer back, pid=$P"
        echo "$CMD" | grep -oE "part-0[0-9]\.parquet|data\.seed=[0-9]*|loss_agg_mode=[^ ]*|rollout\.n=[0-9]*|optim\.lr=[^ ]*|resume_from_path=[^ ]*" | sort -u
        exit 0
    fi
done
echo "  guardian did not relaunch in 6 min; leaving it to the supervisor cron" >&2
exit 0

#!/usr/bin/env bash
# Chain experiment 2 after the current 32-card run finishes.
#   exp2 = option-B data (opd_merge_b: v6+v5 tool union + 3:1 stage6 reason),
#          bs 1024 prompts x n=32 = 32768 trajectories/step, mini 256 prompts
#          (= 8192 sequences per update, 4 updates/step), lr 5e-6, clip 0.2/0.5,
#          token-mean, 2 nodes x 16 NPU.
# Read-only while waiting; it only starts the trainer once nothing is running.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
LOG=$ROOT/logs/chain_exp2.log
CUR=mixed_rl_1204_lr5e6_32c
NEW=mixed_rl_b_1024
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

say "chain armed: waiting for $CUR to exit (max 40h)"

# 1) wait for the current trainer to disappear
for i in $(seq 1 2400); do
    if ! ps -eo args | grep -q "[m]ain_ppo.*experiment_name=${CUR}"; then
        say "$CUR is gone at iteration $i"; break
    fi
    sleep 60
done

# 2) nothing else may be running
if ps -eo args | grep -q "[m]ain_ppo.*experiment_name="; then
    say "ERROR: another trainer is still alive, not launching"; exit 1
fi

# 3) data + cluster checks
if [ ! -f "$ROOT/data/opd_merge_b/train.parquet" ]; then
    say "ERROR: $ROOT/data/opd_merge_b/train.parquet missing"; exit 1
fi
if [ ! -f "$ROOT/data/opd_merge_b/val_aime.parquet" ]; then
    say "ERROR: $ROOT/data/opd_merge_b/val_aime.parquet missing (run opd_merge/build_val_aime.py)"; exit 1
fi
ROWS=$(/usr/local/python3.12.13/bin/python -c "import pyarrow.parquet as pq;print(pq.ParquetFile('$ROOT/data/opd_merge_b/train.parquet').metadata.num_rows)")
say "option-B rows: $ROWS"
NPU_LINE=$(ray status 2>&1 | grep -oE "[0-9.]+/32\.0 NPU" | head -1)
say "ray NPU: ${NPU_LINE:-unknown}"
NODES=$(ray status 2>&1 | grep -c "^ 1 node_")
[ "$NODES" -ge 2 ] || { say "ERROR: only $NODES node(s) in the cluster, need 2"; exit 1; }

# 4) launch exp2
cd "$ROOT" || exit 1
say "launching $NEW"
RUN_NAME=$NEW NNODES=2 DATA_DIR=$ROOT/data/opd_merge_b \
    VAL_FILES=$ROOT/data/opd_merge_b/val_aime.parquet \
    TEST_FREQ=5 VAL_BEFORE_TRAIN=True LOG_VAL_GENERATIONS=2 \
    TRAIN_BATCH_SIZE=1024 PPO_MINI_BATCH_SIZE=256 ROLLOUT_N=32 ACTOR_LR=5e-6 \
    CLIP_LOW=0.2 CLIP_HIGH=0.5 LOSS_AGG_MODE=token-mean \
    ROLLOUT_GPU_MEM_UTIL=0.55 ROLLOUT_MAX_SEQS=128 ROLLOUT_MAX_BATCHED_TOKENS=32768 \
    AGENT_WORKERS=32 SAVE_FREQ=5 TOTAL_EPOCHS=1 \
    bash opd_merge/launch_mixed_rl.sh 2>&1 | tee -a "$ROOT/logs/${NEW}.driver.log"
say "$NEW exited with rc=$?"

#!/usr/bin/env bash
# (Re)launch the mixed-data exp2 run (tool_rl agentic rows + reasoning rows) on 32 NPUs.
#
#   bash opd_merge/relaunch_exp2.sh [PPO_MAX_TOKEN_PER_GPU] [RUN_NAME]
#
# Env overrides (all optional):
#   RUN_NAME, RESUME_FROM=<ckpt dir>   explicit resume ckpt (default: newest of RUN_NAME,
#                                      else the step-20 ckpt the exp2 line was seeded from)
#   TRAIN_BATCH_SIZE (1024), PPO_MINI_BATCH_SIZE (bs/4), ROLLOUT_N (32)
#   ACTOR_LR (5e-6), CLIP_LOW (0.2), CLIP_HIGH (0.5)
#   TOTAL_STEPS  (default: resume step + ceil(49252 / TRAIN_BATCH_SIZE) = one epoch)
#   MAX_RESPONSE_LENGTH (24576), PPO_MAX_TOKEN_PER_GPU (20480), ULYSSES_SP (4)
#   TEST_FREQ (5), SAVE_FREQ (5), ROLLOUT_GPU_MEM_UTIL (0.55), ROLLOUT_MAX_SEQS (128),
#   ROLLOUT_MAX_BATCHED_TOKENS (32768), AGENT_WORKERS (32)
#   DRY=1 -> print the resolved command instead of running it.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
cd "$ROOT" || exit 1

DATA_ROWS=${DATA_ROWS:-49252}
DATA_DIR=${DATA_DIR:-$ROOT/data/opd_merge_b}
SH=${SH:-$DATA_DIR/shard}
TRAIN_FILES=${TRAIN_FILES:-$SH/part-00.parquet,$SH/part-01.parquet,$SH/part-02.parquet,$SH/part-03.parquet,$SH/part-04.parquet}
VAL_FILES=${VAL_FILES:-$ROOT/data/opd_merge_b/val_aime.parquet}
RUN_NAME=${2:-${RUN_NAME:-mixed_rl_b_1024}}
PPO_TOK=${1:-${PPO_TOK:-20480}}
BS=${TRAIN_BATCH_SIZE:-1024}
MINI=${PPO_MINI_BATCH_SIZE:-$((BS / 4))}
CKPT_ROOT=$ROOT/checkpoints_mixed_rl/$RUN_NAME

if [ -n "${RESUME_FROM:-}" ]; then
    CK=$RESUME_FROM
elif [ -d "$CKPT_ROOT" ] && ls -d "$CKPT_ROOT"/global_step_* >/dev/null 2>&1; then
    CK=$(ls -d "$CKPT_ROOT"/global_step_* | sort -V | tail -1)
else
    # No checkpoint of this run yet: cold-start from MODEL_PATH (e.g. a merged HF export of
    # the previous lineage's last step). Keeps the guardian usable for 32->16 card moves.
    CK=""
fi
if [ -n "$CK" ]; then
    [ -d "$CK" ] || { echo "ERROR: no checkpoint to resume from ($CK)" >&2; exit 1; }
    STEP=$(basename "$CK" | sed 's/global_step_//')
else
    STEP=0
fi
EPOCH_STEPS=$(( (DATA_ROWS + BS - 1) / BS ))
TOTAL=${TOTAL_STEPS:-$((STEP + EPOCH_STEPS))}

if [ -n "$CK" ]; then
    RESUME_ENV=(RESUME_MODE=resume_path RESUME_FROM_PATH="$CK")
else
    RESUME_ENV=(RESUME_MODE=disable MODEL_PATH="${MODEL_PATH:?cold start needs MODEL_PATH}")
fi

CMD=(env
    RUN_NAME="$RUN_NAME" NNODES="${NNODES:-2}" TOTAL_NPUS="${TOTAL_NPUS:-16}"
    DATA_DIR="$DATA_DIR"
    TRAIN_FILES="$TRAIN_FILES"
    VAL_FILES="$VAL_FILES"
    TEST_FREQ="${TEST_FREQ:-5}" VAL_BEFORE_TRAIN=True VAL_TOP_K="${VAL_TOP_K:-20}" VAL_N="${VAL_N:-2}" LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-2}"
    VAL_DUMP_DIR="$ROOT/eval_runs/$RUN_NAME/val_generations"
    "${RESUME_ENV[@]}"
    MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-24576}" ULYSSES_SP="${ULYSSES_SP:-4}" PPO_MAX_TOKEN_PER_GPU="$PPO_TOK"
    TRAIN_BATCH_SIZE="$BS" PPO_MINI_BATCH_SIZE="$MINI" ROLLOUT_N="${ROLLOUT_N:-32}"
    ACTOR_LR="${ACTOR_LR:-5e-6}" LR_WARMUP_STEPS="${LR_WARMUP_STEPS:-0}" CLIP_LOW="${CLIP_LOW:-0.2}" CLIP_HIGH="${CLIP_HIGH:-0.5}" LOSS_AGG_MODE="${LOSS_AGG_MODE:-token-mean}"
    ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.55}" ROLLOUT_MAX_SEQS="${ROLLOUT_MAX_SEQS:-128}"
    ROLLOUT_MAX_BATCHED_TOKENS="${ROLLOUT_MAX_BATCHED_TOKENS:-32768}" AGENT_WORKERS="${AGENT_WORKERS:-32}"
    SAVE_FREQ="${SAVE_FREQ:-5}" TOTAL_STEPS="$TOTAL" TOTAL_EPOCHS=1
    bash opd_merge/launch_mixed_rl.sh)

echo "[$(date '+%F %T')] run=$RUN_NAME resume=${CK:-COLD:${MODEL_PATH:-}} step=$STEP bs=$BS mini=$MINI total=$TOTAL ppo_tok=$PPO_TOK lr=${ACTOR_LR:-5e-6} warmup=${LR_WARMUP_STEPS:-0} clip_high=${CLIP_HIGH:-0.5} nodes=${NNODES:-2}x${TOTAL_NPUS:-16}"
if [ "${DRY:-0}" = "1" ]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi
setsid nohup "${CMD[@]}" >> "$ROOT/logs/${RUN_NAME}.out" 2>&1 < /dev/null &
echo "started pid=$!"

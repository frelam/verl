#!/usr/bin/env bash
# Mixed-data RL (stage 7): one GRPO run over tool_rl agentic rows + reasoning rows.
#
# Derived from opd_merge/launch_opd_merge.sh (which already runs this exact mixed
# parquet through the agent loop) with the distillation branch removed:
#   * no teachers            -> all 16 NPUs go to train+rollout
#   * task reward IN the loss -> reward_mixed.py dispatches tool rows to the env
#     reward and reasoning rows to the stage-6 hallucination reward
#   * lr 1e-6, bs 256 prompts x n=32 = 8192 trajectories/step, mini 128 (stage-7 config)
#
# Data: data/opd_merge/train.parquet  (1962 tool + 5886 reason; data_source is the
# routing key, extra_info.orig_data_source keeps the original source).
#
# Usage:
#   bash opd_merge/launch_mixed_rl.sh                  # 16 NPU, n=8
#   SMOKE=1 bash opd_merge/launch_mixed_rl.sh          # 2 steps, bs 16
#   RESUME_MODE=resume_path RESUME_FROM_PATH=<ckpt>/global_step_N bash ...
set -xeuo pipefail

REPO_ROOT=${REPO_ROOT:-/opt/huawei/dataset/lhy/tool_rl/verl}
CANN=${CANN:-/usr/local/Ascend/cann-9.1.0}
export PATH=/usr/local/python3.12.13/bin:$PATH
export PYTHONPATH="$REPO_ROOT:${CANN}/python/site-packages:${CANN}/opp/built-in/op_impl/ai_core/tbe:${PYTHONPATH:-}"
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TORCH_COMPILE_DISABLE=1
export NPU_GRAPH_CAPTURE_DISABLE=1 VLLM_NO_SUBCLASS_INSPECT=1 TOKENIZERS_PARALLELISM=false
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-7200} HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-7200}
ulimit -s unlimited || true

TOTAL_NPUS=${TOTAL_NPUS:-16}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 $((TOTAL_NPUS - 1)) )}
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
MODEL_PATH=${MODEL_PATH:-$ROOT/eval_ckpts/opd_merge_step160_hf}   # or stage6_32card_step80_hf
DATA_DIR=${DATA_DIR:-$ROOT/data/opd_merge}
train_files=${TRAIN_FILES:-$DATA_DIR/train.parquet}
val_files=${VAL_FILES:-$DATA_DIR/val.parquet}
reward_path=${REWARD_PATH:-$ROOT/opd_merge/reward_mixed.py}
agent_loop_config=${AGENT_LOOP_CONFIG:-$REPO_ROOT/agentic_rl_data/verl/agent_loop_config.yaml}

RUN_NAME=${RUN_NAME:-mixed_rl_$(date +%m%d_%H%M)}
OUTPUT_DIR=${RL_OUTPUT_DIR:-$ROOT/checkpoints_mixed_rl/$RUN_NAME}
SAVE_FREQ=${SAVE_FREQ:-10}
TEST_FREQ=${TEST_FREQ:--1}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-False}
VAL_TOP_K=${VAL_TOP_K:--1}
VAL_N=${VAL_N:-1}
VAL_DUMP_DIR=${VAL_DUMP_DIR:-}
LOG_VAL_GENERATIONS=${LOG_VAL_GENERATIONS:-0}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TOTAL_STEPS=${TOTAL_STEPS:-}
RESUME_MODE=${RESUME_MODE:-disable}

# 256 prompts x n=32 = 8192 trajectories/step (2 updates of 128 prompts x 32 = 4096
# samples each). 7848 mixed rows -> 31 steps per epoch.
# NOTE: verl 0.9 multiplies ppo_mini_batch_size by rollout.n, so the two numbers
# above are in PROMPTS, not sequences.
train_batch_size=${TRAIN_BATCH_SIZE:-256}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-128}
rollout_n=${ROLLOUT_N:-32}
actor_lr=${ACTOR_LR:-5e-6}
ulysses_sp=${ULYSSES_SP:-1}
weight_decay=${WEIGHT_DECAY:-0.01}
max_prompt_length=${MAX_PROMPT_LENGTH:-8192}
max_response_length=${MAX_RESPONSE_LENGTH:-12288}
max_seq_len=$((max_prompt_length + max_response_length))
# ppo/infer budgets are PER-GPU: verl multiplies them by ulysses_sequence_parallel_size
# internally (engine/utils.py: max_token_len = max_token_len_per_gpu * sp_size), so under
# SP=4 the per-gpu value is the full sequence length / 4 (plus headroom for multi-turn rows).
max_num_tokens=${PPO_MAX_TOKEN_PER_GPU:-$(( max_seq_len / ulysses_sp ))}
rollout_gpu_mem=${ROLLOUT_GPU_MEM_UTIL:-0.55}
rollout_max_seqs=${ROLLOUT_MAX_SEQS:-128}
rollout_max_batched=${ROLLOUT_MAX_BATCHED_TOKENS:-32768}
agent_workers=${AGENT_WORKERS:-16}
clip_low=${CLIP_LOW:-0.2}
clip_high=${CLIP_HIGH:-0.5}
loss_agg=${LOSS_AGG_MODE:-token-mean}
nccl_timeout=${NCCL_TIMEOUT:-7200}
# Linear LR warmup (optimiser steps, i.e. one per training step: the scheduler is stepped
# on the last mini-batch of each step). Needed because this checkpoint stores no optimizer
# state, so every resume re-initialises Adam's moments.
lr_warmup_steps=${LR_WARMUP_STEPS:-0}
# 1-indexed warmup: the first update of a fresh optimizer would otherwise run at lr=0, which
# wastes a 512-prompt batch. Matches the original stage8 patch, which hard-coded this in
# get_constant_schedule_with_warmup; it is now driven by optim.zero_indexed_step.
zero_indexed_step=${ZERO_INDEXED_STEP:-false}

SMOKE=${SMOKE:-0}
if [ "$SMOKE" = "1" ]; then
    train_batch_size=16; ppo_mini_batch_size=8; rollout_n=2
    TOTAL_STEPS=${SMOKE_TOTAL_STEPS:-2}; TOTAL_EPOCHS=1; SAVE_FREQ=1
fi

for p in "$MODEL_PATH" "$reward_path" "$agent_loop_config"; do
    [ -e "$p" ] || { echo "ERROR: missing $p" >&2; exit 1; }
done
# val_files may be a comma-separated list (aime + code + tool capability sets)
_val_files=()
IFS=',' read -r -a _val_files <<< "$val_files"
for p in "${_val_files[@]}"; do
    [ -e "$p" ] || { echo "ERROR: missing val file $p" >&2; exit 1; }
done
if [[ "$val_files" == *,* ]]; then
    val_files_arg="[$val_files]"
else
    val_files_arg="$val_files"
fi
# train_files may be a comma-separated list of shards (see data/opd_merge_b/shard)
_train_files=()
IFS=',' read -r -a _train_files <<< "$train_files"
for p in "${_train_files[@]}"; do
    [ -e "$p" ] || { echo "ERROR: missing $p" >&2; exit 1; }
done
mkdir -p "$OUTPUT_DIR" "$ROOT/logs"
# hydra needs explicit list syntax for several files ("a,b" is ambiguous)
if [[ "$train_files" == *,* ]]; then
    train_files_arg="[$train_files]"
else
    train_files_arg="$train_files"
fi

REWARD=(
    reward.custom_reward_function.path="$reward_path"
    reward.custom_reward_function.name=compute_score
    reward.reward_manager.name=naive
    +reward.custom_reward_function.reward_kwargs.length_penalty_targets_path="${LEN_TARGETS:-$ROOT/opd_merge/length_targets_stage8.json}"
    +reward.custom_reward_function.reward_kwargs.length_penalty_coef=${LEN_COEF:-0.18}
    +reward.custom_reward_function.reward_kwargs.length_penalty_max=${LEN_MAX:-0.3}
)

TRAINER=(
    trainer.device=npu
    trainer.logger="['console']"
    trainer.project_name=mixed_rl
    trainer.experiment_name=${RUN_NAME}
    trainer.n_gpus_per_node=${TOTAL_NPUS}
    trainer.nnodes=${NNODES:-1}
    trainer.val_before_train=${VAL_BEFORE_TRAIN}
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=${TEST_FREQ}
    trainer.log_val_generations=${LOG_VAL_GENERATIONS}
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP:-3}
    trainer.default_local_dir="$OUTPUT_DIR"
    trainer.resume_mode=${RESUME_MODE}
    +ray_kwargs.ray_init.address=auto
)
if [ -n "$TOTAL_STEPS" ]; then TRAINER+=("trainer.total_training_steps=${TOTAL_STEPS}"); fi
# DAPO group filtering: drop prompt groups whose 16 rollouts all score the same (zero variance ->
# zero GRPO advantage), and refill the batch with fresh prompts instead of burning the step on
# samples that cannot teach anything. Set FILTER_GROUPS=0 to disable.
if [ "${FILTER_GROUPS:-0}" = "1" ]; then
    TRAINER+=(
        "++algorithm.filter_groups.enable=True"
        "++algorithm.filter_groups.metric=${FILTER_GROUPS_METRIC:-score}"
        "++algorithm.filter_groups.max_inflight_gen_batches=${FILTER_GROUPS_INFLIGHT:-2}"
    )
fi
if [ -n "$VAL_DUMP_DIR" ]; then TRAINER+=("+trainer.validation_data_dir=${VAL_DUMP_DIR}"); fi
if [ "$RESUME_MODE" = "resume_path" ]; then
    [ -n "${RESUME_FROM_PATH:-}" ] || { echo "ERROR: RESUME_MODE=resume_path needs RESUME_FROM_PATH" >&2; exit 1; }
    TRAINER+=("trainer.resume_from_path=${RESUME_FROM_PATH}")
    # our checkpoints store model+extra only (no optimizer state), so a resume must
    # ask for the model only; the default load_contents expects optimizer shards.
    TRAINER+=("++actor_rollout_ref.actor.checkpoint.load_contents=[\"model\"]")
fi

# PYTHONUNBUFFERED: stdout goes through `tee`, so without it the per-step metrics
# sit in an 8 KB block buffer and the log looks frozen for hours.
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$train_files_arg" \
    data.val_files="$val_files_arg" \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.truncation=left \
    data.filter_overlong_prompts=False \
    data.return_raw_chat=True \
    data.dataloader_num_workers=0 \
    data.seed=${DATA_SEED:-1} \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=${actor_lr} \
    actor_rollout_ref.actor.optim.lr_warmup_steps=${lr_warmup_steps} \
    actor_rollout_ref.actor.optim.zero_indexed_step=${zero_indexed_step} \
    actor_rollout_ref.actor.optim.weight_decay=${weight_decay} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${max_num_tokens} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.clip_ratio_low=${clip_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_high} \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg} \
    actor_rollout_ref.actor.calculate_entropy=False \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=${ulysses_sp} \
    actor_rollout_ref.actor.checkpoint.save_contents='["model","extra"]' \
    actor_rollout_ref.nccl_timeout=${nccl_timeout} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_mem} \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    actor_rollout_ref.rollout.n=${rollout_n} \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.max_model_len=${max_seq_len} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${rollout_max_batched} \
    actor_rollout_ref.rollout.max_num_seqs=${rollout_max_seqs} \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${max_num_tokens} \
    actor_rollout_ref.rollout.agent.default_agent_loop=agentic_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$agent_loop_config" \
    actor_rollout_ref.rollout.agent.num_workers=${agent_workers} \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=24 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=25 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=4 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
    actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side=middle \
    actor_rollout_ref.rollout.multi_turn.use_inference_chat_template=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.top_k=${VAL_TOP_K} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_N} \
    "${REWARD[@]}" \
    "${TRAINER[@]}" \
    "$@" 2>&1 | tee -a "$ROOT/logs/${RUN_NAME}.log"

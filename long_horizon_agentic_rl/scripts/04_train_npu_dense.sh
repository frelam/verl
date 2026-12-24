#!/usr/bin/env bash
# S3/S4 训练启动：uni-agent + 黑盒 harness（claude_code / hermes）+ 稠密 4-9B + 昇腾 NPU。
#
# 骨架来自 uni-agent 的 examples/claude_code_swe_task/run_train.sh（NPU + Megatron/mbridge +
# colocate_async + AgentFrameworkRolloutAdapter），改动：
#   * 稠密模型默认并行（TP2/PP1/CP8），轮数预算与超时由 task config 控制；
#   * task config 渲染到共享存储绝对路径（worker 按路径读）；
#   * train/val 支持多 parquet（data.train_files 列表）；
#   * 运行时 env 合并生成，节点级变量（UNI_AGENT_GATEWAY_BIND_ADDRESS / ASCEND_RT_VISIBLE_DEVICES）
#     不写进 runtime_env，避免多节点指错 Gateway。
#
# 用法：
#   set -a; . env/cluster.env; set +a
#   bash scripts/04_train_npu_dense.sh                 # 正式
#   SMOKE=1 bash scripts/04_train_npu_dense.sh         # 2 step / bsz8 x n2 / 20 轮
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFRA_ROOT="${INFRA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
# 后面生成 runtime_env 的 python 块要求 INFRA_ROOT 在**子进程环境**里（它通常是这里派生的，
# 不在 cluster.env 里）；render_task_config.py 的宿主路径守卫也要这四个变量都在环境里。
export INFRA_ROOT UNI_AGENT_ROOT DATA_DIR RUNTIME_DIR

: "${UNI_AGENT_ROOT:?需要 UNI_AGENT_ROOT}"
: "${MODEL_PATH:?需要 MODEL_PATH}"
: "${DATA_DIR:?需要 DATA_DIR}"
: "${RUNTIME_DIR:?需要 RUNTIME_DIR}"

AGENT="${AGENT:-claude_code}"
TOOL_PARSER="${TOOL_PARSER:-hermes}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "${MODEL_PATH}")}"
SMOKE="${SMOKE:-0}"

# ---------------------------------------------------------------- 冒烟覆盖
if [[ "${SMOKE}" == "1" ]]; then
    MAX_TURNS="${MAX_TURNS_SMOKE:-20}"
    AGENT_RUN_TIMEOUT="${AGENT_RUN_TIMEOUT_SMOKE:-1800}"
    TRAIN_PROMPT_BSZ="${TRAIN_PROMPT_BSZ_SMOKE:-8}"
    N_RESP_PER_PROMPT="${N_RESP_PER_PROMPT_SMOKE:-2}"
    PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE_SMOKE:-4}"
    CONCURRENCY="${CONCURRENCY_SMOKE:-16}"
    GATEWAY_COUNT="${GATEWAY_COUNT_SMOKE:-1}"
    NUM_WARMUP_BATCHES="${NUM_WARMUP_BATCHES_SMOKE:-0}"
    TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS_SMOKE:-2}"
    TEST_FREQ="${TEST_FREQ_SMOKE:--1}"
    SAVE_FREQ="${SAVE_FREQ_SMOKE:--1}"
    EXP_NAME="${EXP_NAME:-smoke_${AGENT}_$(date +%Y%m%d_%H%M%S)}"
fi

PROJECT_NAME="${PROJECT_NAME:-uni-agent-long-horizon}"
EXP_NAME="${EXP_NAME:-${AGENT}_$(date +%Y%m%d_%H%M%S)}"
CKPTS_DIR="${CKPTS_DIR:-${RUNTIME_DIR}/ckpts/${PROJECT_NAME}/${EXP_NAME}}"
AGENT_LOG_DIR="${AGENT_LOG_DIR:-${RUNTIME_DIR}/logs/${PROJECT_NAME}/${EXP_NAME}}"

# ---------------------------------------------------------------- 算法 / 预算
adv_estimator="${ADV_ESTIMATOR:-grpo}"
loss_mode="${LOSS_MODE:-vanilla}"
loss_agg_mode="${LOSS_AGG_MODE:-token-mean}"
use_kl_in_reward="${USE_KL_IN_REWARD:-False}"
kl_coef="${KL_COEF:-0.0}"
use_kl_loss="${USE_KL_LOSS:-True}"
kl_loss_coef="${KL_LOSS_COEF:-0.001}"
clip_ratio_low="${CLIP_RATIO_LOW:-0.2}"
clip_ratio_high="${CLIP_RATIO_HIGH:-0.28}"
clip_ratio_c="${CLIP_RATIO_C:-10.0}"
filter_zero_adv_groups="${FILTER_ZERO_ADV_GROUPS:-True}"
filter_groups_metric="${FILTER_GROUPS_METRIC:-score}"
actor_lr="${ACTOR_LR:-1e-6}"

# ---------------------------------------------------------------- 长度 / 并行
max_prompt_length="${MAX_PROMPT_LENGTH:-65536}"
max_response_length="${MAX_RESPONSE_LENGTH:-196608}"
max_model_len="${MAX_MODEL_LEN:-$((max_prompt_length + max_response_length))}"
if (( max_model_len < max_prompt_length + max_response_length )); then
    echo "[train] ERROR: MAX_MODEL_LEN 小于 MAX_PROMPT_LENGTH+MAX_RESPONSE_LENGTH" >&2
    exit 2
fi
train_tp="${TP:-2}"
train_pp="${PP:-1}"
train_cp="${CP:-8}"
gen_tp="${GEN_TP:-2}"
use_dynamic_bsz="${USE_DYNAMIC_BSZ:-False}"
ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
log_prob_micro_batch_size_per_gpu="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}"
actor_ppo_max_token_len=$((max_model_len / train_cp))
infer_ppo_max_token_len=$((max_model_len / train_cp))
rollout_max_num_seqs="${ROLLOUT_MAX_NUM_SEQS:-16}"
rollout_max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-65536}"
rollout_gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL:-0.7}"

USE_MBRIDGE="${USE_MBRIDGE:-True}"
VANILLA_MBRIDGE="${VANILLA_MBRIDGE:-False}"
USE_DIST_CKPT="${USE_DIST_CKPT:-False}"
PARAM_OFFLOAD="${PARAM_OFFLOAD:-True}"
OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-True}"
OFFLOAD_FRACTION="${OFFLOAD_FRACTION:-1.0}"
OVERRIDE_MAX_POSITION_EMBEDDINGS="${OVERRIDE_MAX_POSITION_EMBEDDINGS:-1}"

# ---------------------------------------------------------------- rollout 修正
bypass_mode="${BYPASS_MODE:-True}"
bypass_loss_type="${BYPASS_LOSS_TYPE:-ppo_clip}"
rollout_is="${ROLLOUT_IS:-null}"
rollout_is_threshold="${ROLLOUT_IS_THRESHOLD:-2.0}"
rollout_is_batch_normalize="${ROLLOUT_IS_BATCH_NORMALIZE:-False}"
rollout_rs="${ROLLOUT_RS:-null}"
rollout_rs_threshold="${ROLLOUT_RS_THRESHOLD:-null}"

# ---------------------------------------------------------------- 采样
temperature="${TEMPERATURE:-1.0}"
top_p="${TOP_P:-1.0}"
top_k="${TOP_K:--1}"
val_temperature="${VAL_TEMPERATURE:-1.0}"
val_top_p="${VAL_TOP_P:-0.95}"
val_top_k="${VAL_TOP_K:--1}"

# ---------------------------------------------------------------- 批大小 / 框架
NNODES="${NNODES:-2}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-16}"
train_prompt_bsz="${TRAIN_PROMPT_BSZ:-32}"
n_resp_per_prompt="${N_RESP_PER_PROMPT:-8}"
train_prompt_mini_bsz="${PPO_MINI_BATCH_SIZE:-16}"
num_warmup_batches="${NUM_WARMUP_BATCHES:-1}"
CONCURRENCY="${CONCURRENCY:-64}"
GATEWAY_COUNT="${GATEWAY_COUNT:-8}"
NUM_AGENT_WORKERS="${NUM_AGENT_WORKERS:-32}"
MASK_UNFINISHED_EPISODE="${MASK_UNFINISHED_EPISODE:-False}"
TRAJECTORY_SELECTION="${TRAJECTORY_SELECTION:-longest}"
rollout_mode="${ROLLOUT_MODE:-async}"
rollout_name="${ROLLOUT_NAME:-vllm}"
total_epochs="${TOTAL_EPOCHS:-10}"
total_training_steps="${TOTAL_TRAINING_STEPS:-200}"
save_freq="${SAVE_FREQ:-10}"
test_freq="${TEST_FREQ:-10}"

# ---------------------------------------------------------------- task config（共享存储绝对路径）
# 渲染器从环境变量取占位符；用户可能只 source 了 cluster.env 而没 set -a，这里统一导出。
export MAX_TURNS AGENT_RUN_TIMEOUT MAX_CONTEXT_TOKENS AUTO_COMPACT_WINDOW MAX_TOKENS_PER_TURN \
    CLAUDE_TOOL_IMAGE HERMES_TOOL_IMAGE SWE_REBENCH_IMAGE_PREFIX SWE_BENCH_IMAGE_PREFIX \
    SWE_BENCH_PRO_IMAGE_PREFIX R2E_GYM_IMAGE_PREFIX REGISTRY \
    SANDBOX_NETWORK SANDBOX_PIDS_LIMIT SANDBOX_MEMORY SANDBOX_CPUS SANDBOX_NOFILE \
    DATA_DIR RUNTIME_DIR INFRA_ROOT UNI_AGENT_ROOT

case "${AGENT}" in
    claude_code) template="${INFRA_ROOT}/configs/task_config_claude_code_docker.yaml" ;;
    hermes) template="${INFRA_ROOT}/configs/task_config_hermes_docker.yaml" ;;
    *) echo "[train] ERROR: AGENT 只能是 claude_code / hermes" >&2; exit 2 ;;
esac
mkdir -p "${RUNTIME_DIR}/configs" "${CKPTS_DIR}" "${AGENT_LOG_DIR}"
TASK_CONFIG="${RUNTIME_DIR}/configs/$(basename "${template}")"
python "${SCRIPT_DIR}/render_task_config.py" --template "${template}" --out "${TASK_CONFIG}"

# ---------------------------------------------------------------- 数据（支持多 parquet）
for list_file in "${DATA_DIR}/train_files.txt" "${DATA_DIR}/val_files.txt"; do
    [[ -f "${list_file}" ]] || { echo "[train] ERROR: 缺少 ${list_file}，先跑 scripts/01_prepare_data.py" >&2; exit 1; }
done
train_files="[$(paste -sd, "${DATA_DIR}/train_files.txt" | sed "s/[^,]*/'&'/g")]"
val_files="[$(paste -sd, "${DATA_DIR}/val_files.txt" | sed "s/[^,]*/'&'/g")]"
echo "[train] train_files=${train_files}"
echo "[train] val_files=${val_files}"

# TransferQueue 收发超时：必须在合并 runtime env 之前导出，否则 worker/actor 读不到
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT="${TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT:-2400}"

# ---------------------------------------------------------------- runtime env（合并节点无关的开关）
RUN_RUNTIME_ENV="${RUNTIME_DIR}/configs/runtime_env_run.yaml"
python - "${INFRA_ROOT}/configs/runtime_env.yaml" "${RUN_RUNTIME_ENV}" <<'PY'
import os
import sys

import yaml

base = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
env = dict(base.get("env_vars") or {})
# 只放「所有节点取值相同」的开关；节点级变量（UNI_AGENT_GATEWAY_BIND_ADDRESS、
# ASCEND_RT_VISIBLE_DEVICES）必须留在节点环境里，不能进 runtime_env。
for key in (
    "SANDBOX_STARTUP_CONCURRENCY",
    "SANDBOX_STARTUP_TIMEOUT",
    "SANDBOX_STOP_TIMEOUT",
    "VLLM_USE_V1",
    "TASK_QUEUE_ENABLE",
    "TOKENIZERS_PARALLELISM",
    "CPU_AFFINITY_CONF",
    "OMP_PROC_BIND",
    "VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE",
    "HCCL_EXEC_TIMEOUT",
    "HCCL_CONNECT_TIMEOUT",
    "HCCL_ASYNC_ERROR_HANDLING",
    "TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT",
):
    value = os.environ.get(key)
    if value:
        env[key] = value
base["env_vars"] = env
# clean-room runner（runner_fqn=isolated_runner.run_task_isolated）必须可导入。
# ray job submit 的 job 不继承节点环境变量，所以只能走 runtime_env 的 PYTHONPATH；
# 这里是在**已有**的 PYTHONPATH 上追加，不是新增一个重复键。
infra_root = os.environ.get("INFRA_ROOT", "")
if not infra_root:
    print("[train] ERROR: INFRA_ROOT 未设置（clean-room runner 需要它可导入）", file=sys.stderr)
    raise SystemExit(1)
existing_pythonpath = env.get("PYTHONPATH", "")
env["PYTHONPATH"] = f"{infra_root}/scripts:{existing_pythonpath}" if existing_pythonpath else f"{infra_root}/scripts"
base["env_vars"] = env
with open(sys.argv[2], "w", encoding="utf-8") as handle:
    yaml.safe_dump(base, handle, sort_keys=False)
print(f"[train] runtime env -> {sys.argv[2]} env_vars={sorted(env)} PYTHONPATH={env['PYTHONPATH']}")
PY

if [[ -z "${UNI_AGENT_GATEWAY_BIND_ADDRESS:-}" ]]; then
    echo "[train] ERROR: UNI_AGENT_GATEWAY_BIND_ADDRESS 未导出（Docker 无 reverse tunnel，容器必须直连 Gateway）" >&2
    exit 1
fi

model_overrides=()
if [[ "${OVERRIDE_MAX_POSITION_EMBEDDINGS}" == "1" ]]; then
    # 128K 轨迹容量需要模型 config 的 max_position_embeddings 覆盖到 max_model_len；
    # 若模型已用 rope_scaling 扩过上下文，可设 OVERRIDE_MAX_POSITION_EMBEDDINGS=0 关闭。
    model_overrides+=("+actor_rollout_ref.model.override_config.model_config.max_position_embeddings=${max_model_len}")
fi

RAY_ARGS=(--working-dir . --runtime-env "${RUN_RUNTIME_ENV}")
[[ -n "${RAY_ADDRESS:-}" ]] && RAY_ARGS+=(--address "${RAY_ADDRESS}")

cd "${UNI_AGENT_ROOT}"
ray job submit "${RAY_ARGS[@]}" \
    -- env RAY_OVERRIDE_JOB_RUNTIME_ENV=1 \
    TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT="${TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT}" \
    python3 -m verl.trainer.main_ppo \
    --config-name=ppo_megatron_trainer \
    trainer.use_v1=True \
    trainer.v1.trainer_mode=colocate_async \
    trainer.v1.colocate_async.num_warmup_batches="${num_warmup_batches}" \
    transfer_queue.enable=True \
    transfer_queue.metrics.enabled=True \
    trainer.device=npu \
    actor_rollout_ref.nccl_timeout=9600 \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=False \
    "${model_overrides[@]+"${model_overrides[@]}"}" \
    "data.train_files=${train_files}" \
    "data.val_files=${val_files}" \
    data.prompt_key=prompt \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.max_prompt_length="${max_prompt_length}" \
    data.max_response_length="${max_response_length}" \
    data.train_batch_size="${train_prompt_bsz}" \
    data.gen_batch_size="${train_prompt_bsz}" \
    data.return_raw_chat=True \
    data.trust_remote_code=True \
    data.dataloader_num_workers=0 \
    actor_rollout_ref.rollout.n="${n_resp_per_prompt}" \
    actor_rollout_ref.actor.policy_loss.loss_mode="${loss_mode}" \
    actor_rollout_ref.actor.checkpoint.strict=False \
    algorithm.adv_estimator="${adv_estimator}" \
    algorithm.filter_groups.enable="${filter_zero_adv_groups}" \
    algorithm.filter_groups.metric="${filter_groups_metric}" \
    algorithm.filter_groups.max_inflight_gen_batches=1 \
    algorithm.use_kl_in_reward="${use_kl_in_reward}" \
    algorithm.kl_ctrl.kl_coef="${kl_coef}" \
    actor_rollout_ref.actor.use_kl_loss="${use_kl_loss}" \
    actor_rollout_ref.actor.kl_loss_coef="${kl_loss_coef}" \
    actor_rollout_ref.actor.clip_ratio_low="${clip_ratio_low}" \
    actor_rollout_ref.actor.clip_ratio_high="${clip_ratio_high}" \
    actor_rollout_ref.actor.clip_ratio_c="${clip_ratio_c}" \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=False \
    actor_rollout_ref.actor.loss_agg_mode="${loss_agg_mode}" \
    actor_rollout_ref.actor.use_dynamic_bsz="${use_dynamic_bsz}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${train_prompt_mini_bsz}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${ppo_micro_batch_size_per_gpu}" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${actor_ppo_max_token_len}" \
    actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True \
    actor_rollout_ref.actor.optim.main_grads_dtype=bf16 \
    '+actor_rollout_ref.actor.megatron.override_ddp_config={grad_reduce_in_fp32: false, overlap_grad_reduce: true, bucket_size: 50000000}' \
    actor_rollout_ref.actor.optim.lr="${actor_lr}" \
    actor_rollout_ref.actor.optim.lr_decay_style=constant \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction="${OFFLOAD_FRACTION}" \
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True \
    actor_rollout_ref.actor.megatron.use_mbridge="${USE_MBRIDGE}" \
    actor_rollout_ref.actor.megatron.vanilla_mbridge="${VANILLA_MBRIDGE}" \
    actor_rollout_ref.actor.megatron.use_dist_checkpointing="${USE_DIST_CKPT}" \
    actor_rollout_ref.actor.megatron.param_offload="${PARAM_OFFLOAD}" \
    actor_rollout_ref.actor.megatron.optimizer_offload="${OPTIMIZER_OFFLOAD}" \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size="${train_tp}" \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size="${train_pp}" \
    actor_rollout_ref.actor.megatron.context_parallel_size="${train_cp}" \
    actor_rollout_ref.actor.megatron.use_remove_padding=False \
    actor_rollout_ref.actor.megatron.pad_bshd_to_minibatch_max=True \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_naive_l2norm=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1 \
    algorithm.rollout_correction.bypass_mode="${bypass_mode}" \
    algorithm.rollout_correction.rollout_is="${rollout_is}" \
    algorithm.rollout_correction.rollout_is_threshold="${rollout_is_threshold}" \
    algorithm.rollout_correction.rollout_is_batch_normalize="${rollout_is_batch_normalize}" \
    algorithm.rollout_correction.rollout_rs="${rollout_rs}" \
    algorithm.rollout_correction.rollout_rs_threshold="${rollout_rs_threshold}" \
    algorithm.rollout_correction.loss_type="${bypass_loss_type}" \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode="${bypass_mode}" \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is="${rollout_is}" \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold="${rollout_is_threshold}" \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize="${rollout_is_batch_normalize}" \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs="${rollout_rs}" \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs_threshold="${rollout_rs_threshold}" \
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type="${bypass_loss_type}" \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz="${use_dynamic_bsz}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${log_prob_micro_batch_size_per_gpu}" \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${infer_ppo_max_token_len}" \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    ++actor_rollout_ref.rollout.multi_turn.format="${TOOL_PARSER}" \
    actor_rollout_ref.rollout.agent.num_workers="${NUM_AGENT_WORKERS}" \
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter \
    ++actor_rollout_ref.rollout.custom.agent_framework.gateway_count="${GATEWAY_COUNT}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.log_dir="${AGENT_LOG_DIR}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=isolated_runner.run_task_isolated \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task \
    ++actor_rollout_ref.rollout.custom.agent_framework.allowed_request_sampling_param_keys="[temperature,top_p,top_k]" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions="${CONCURRENCY}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection="${TRAJECTORY_SELECTION}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path="${TASK_CONFIG}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name="${SERVED_MODEL_NAME}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.report_reward=True \
    ++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode="${MASK_UNFINISHED_EPISODE}" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${rollout_gpu_memory_utilization}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${gen_tp}" \
    actor_rollout_ref.rollout.prompt_length="${max_prompt_length}" \
    actor_rollout_ref.rollout.response_length="${max_response_length}" \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    +actor_rollout_ref.rollout.enable_sleep_mode=True \
    actor_rollout_ref.rollout.max_num_batched_tokens="${rollout_max_num_batched_tokens}" \
    actor_rollout_ref.rollout.max_model_len="${max_model_len}" \
    actor_rollout_ref.rollout.max_num_seqs="${rollout_max_num_seqs}" \
    actor_rollout_ref.rollout.temperature="${temperature}" \
    actor_rollout_ref.rollout.top_p="${top_p}" \
    actor_rollout_ref.rollout.top_k="${top_k}" \
    actor_rollout_ref.rollout.val_kwargs.temperature="${val_temperature}" \
    actor_rollout_ref.rollout.val_kwargs.top_p="${val_top_p}" \
    actor_rollout_ref.rollout.val_kwargs.top_k="${val_top_k}" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.name="${rollout_name}" \
    actor_rollout_ref.rollout.mode="${rollout_mode}" \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048 \
    actor_rollout_ref.rollout.free_cache_engine=True \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"' \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_cache_mode=align \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=true \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz="${use_dynamic_bsz}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${log_prob_micro_batch_size_per_gpu}" \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${infer_ppo_max_token_len}" \
    actor_rollout_ref.ref.megatron.param_offload="${PARAM_OFFLOAD}" \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size="${train_tp}" \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size="${train_pp}" \
    actor_rollout_ref.ref.megatron.context_parallel_size="${train_cp}" \
    actor_rollout_ref.ref.megatron.use_remove_padding=False \
    reward.reward_manager.name=EfficiencyDAPORewardManager \
    reward.reward_manager.source=importlib \
    ++reward.reward_manager.module.path="${INFRA_ROOT}/scripts/efficiency_reward.py" \
    reward.custom_reward_function.path="${INFRA_ROOT}/scripts/efficiency_reward.py" \
    reward.custom_reward_function.name=score_with_efficiency_penalty \
    ++reward.custom_reward_function.reward_kwargs.efficiency_profile_path="${INFRA_ROOT}/configs/efficiency_penalty.yaml" \
    ++reward.custom_reward_function.reward_kwargs.violation_profile_path="${INFRA_ROOT}/configs/violation_penalty.yaml" \
    ++reward.custom_reward_function.reward_kwargs.group_size="${N_RESP_PER_PROMPT}" \
    'trainer.logger=["console"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.val_before_train=False \
    trainer.save_freq="${save_freq}" \
    trainer.test_freq="${test_freq}" \
    trainer.total_epochs="${total_epochs}" \
    trainer.resume_mode=auto \
    trainer.log_val_generations=10 \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.nnodes="${NNODES}" \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.total_training_steps="${total_training_steps}" \
    "$@"

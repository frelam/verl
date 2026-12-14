#!/usr/bin/env bash
# Qwen3-4B long-context RL——单轮 GRPO，无工具和 agentic harness。
#
#   * 输入窗口由课程阶段设置，rollout 与训练都沿用 YaRN checkpoint 的 RoPE 配置；
#   * GRPO 严格 on-policy：每轮 rollout 只做 1 次梯度更新（ppo_mini_batch_size == train_batch_size），
#     KL loss 默认系数 0.001、entropy = 0；短答案任务的 response budget 默认 512 tokens；
#   * 32K/64K/128K/200K/256K 是连续独立 checkpoint 阶段，不做一条作业里的在线扩窗。
#
# 前置：安装本仓库 verl 的 Ascend 环境，在每个 Ray 节点启动前设置相同的 NPU/Ray 环境。
#
# 用法：
#   TOTAL_STEPS=20 bash scripts/30_train_long_context.sh
#   TOTAL_STEPS=20 LC_DATA_DIR=<curriculum/32k> bash scripts/30_train_long_context.sh
#   TOTAL_STEPS=20 LC_DATA_DIR=<curriculum/64k> bash scripts/30_train_long_context.sh
#   TOTAL_STEPS=20 LC_DATA_DIR=<curriculum/256k> bash scripts/30_train_long_context.sh
#   TOTAL_EPOCHS=2 bash scripts/30_train_long_context.sh           # 选择完整数据轮数
#   TOTAL_STEPS=20 bash scripts/30_train_long_context.sh <hydra override...>
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LC_ROOT="${LC_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

CLUSTER_ENV="${CLUSTER_ENV:-${LC_ROOT}/env/cluster.env}"
if [[ -f "${CLUSTER_ENV}" ]]; then
    set -a; . "${CLUSTER_ENV}"; set +a
fi
if [[ -n "${NPU_ENV_FILE:-}" ]]; then
    # shellcheck source=/dev/null
    . "${NPU_ENV_FILE}"
fi

export PYTHONPATH="${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT="${TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT:-2400}"

# ---------------------------------------------------------------- 基本变量
SMOKE="${SMOKE:-0}"
ROOT="${RUNTIME_DIR:?需要 RUNTIME_DIR（共享存储）}"
LC_DATA_DIR="${LC_DATA_DIR:?需要 LC_DATA_DIR（scripts/20_build_long_context_data.py 的输出目录）}"
MODEL_PATH="${MODEL_PATH:?需要 MODEL_PATH（HF 目录）}"
PROJECT_NAME="${PROJECT_NAME:-long-context-rl}"
RUN_NAME="${RUN_NAME:-lc_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/ckpts/${PROJECT_NAME}/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

LC_REWARD_PATH="${LC_REWARD_PATH:-${SCRIPT_DIR}/lc_reward.py}"
[[ -f "${LC_REWARD_PATH}" ]] || { echo "ERROR: reward 文件不存在: ${LC_REWARD_PATH}" >&2; exit 1; }

# ---------------------------------------------------------------- 训练模式
# sync            严格 on-policy（论文口径，默认）
# colocate_async  训练与 rollout 共卡异步（吞吐更高，权重同步仍在 step 边界）
# separate_async  fully async：策略会滞后，偏离论文的严格 on-policy，需显式允许
TRAINER_MODE="${TRAINER_MODE:-sync}"
case "${TRAINER_MODE}" in
    sync|colocate_async|separate_async) ;;
    *) echo "ERROR: TRAINER_MODE 只能是 sync / colocate_async / separate_async，当前 ${TRAINER_MODE}" >&2; exit 2 ;;
esac
if [[ "${TRAINER_MODE}" == "separate_async" && "${ALLOW_OFF_POLICY:-0}" != "1" ]]; then
    echo "ERROR: separate_async 会让策略滞后（论文要求严格 on-policy）。确认要跑请设 ALLOW_OFF_POLICY=1" >&2
    exit 2
fi

# ---------------------------------------------------------------- 规模 / 长度（论文口径）
NNODES="${NNODES:-2}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-16}"
train_tp="${TP:-2}"
train_pp="${PP:-1}"
train_cp="${CP:-8}"
gen_tp="${GEN_TP:-2}"
stage_report="${LC_DATA_DIR}/curriculum_report.json"
planned_prompt_length=""
planned_model_length=""
if [[ -f "${stage_report}" ]]; then
    planned_prompt_length="$(python3 - "${stage_report}" <<'PY'
import json
import sys
from pathlib import Path

print(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["max_prompt_tokens"])
PY
)"
    planned_model_length="$(python3 - "${stage_report}" <<'PY'
import json
import sys
from pathlib import Path

print(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["max_model_tokens"])
PY
)"
fi
max_prompt_length="${MAX_PROMPT_LENGTH:-${planned_prompt_length:-32256}}"
max_response_length="${MAX_RESPONSE_LENGTH:-512}"
max_model_len=$((max_prompt_length + max_response_length))
max_num_tokens=$((max_model_len / train_cp))
if [[ -n "${planned_prompt_length}" ]]; then
    if [[ "${max_prompt_length}" != "${planned_prompt_length}" ]]; then
        echo "ERROR: MAX_PROMPT_LENGTH=${max_prompt_length} differs from curriculum plan ${planned_prompt_length}" >&2
        exit 2
    fi
    if [[ "${max_model_len}" != "${planned_model_length}" ]]; then
        echo "ERROR: prompt + response length ${max_model_len} differs from curriculum plan ${planned_model_length}" >&2
        exit 2
    fi
fi

if (( max_prompt_length >= 131072 )); then
    default_train_batch_size=2; default_rollout_n=4; default_rollout_max_seqs=4
elif (( max_prompt_length >= 65536 )); then
    default_train_batch_size=4; default_rollout_n=4; default_rollout_max_seqs=8
else
    default_train_batch_size=8; default_rollout_n=8; default_rollout_max_seqs=16
fi
train_batch_size="${TRAIN_PROMPT_BSZ:-${default_train_batch_size}}"
rollout_n="${N_RESP_PER_PROMPT:-${default_rollout_n}}"
ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-${train_batch_size}}"
if [[ "${ppo_mini_batch_size}" != "${train_batch_size}" && "${ALLOW_MULTI_UPDATE:-0}" != "1" ]]; then
    echo "ERROR: 严格 on-policy 要求 PPO_MINI_BATCH_SIZE == TRAIN_PROMPT_BSZ（当前 ${ppo_mini_batch_size} vs ${train_batch_size}）" >&2
    echo "       确认要多步更新请设 ALLOW_MULTI_UPDATE=1（会偏离论文 recipe）" >&2
    exit 2
fi
num_warmup_batches="${NUM_WARMUP_BATCHES:-1}"
rollout_max_seqs="${ROLLOUT_MAX_NUM_SEQS:-${default_rollout_max_seqs}}"
rollout_gpu_mem="${ROLLOUT_GPU_MEM_UTIL:-0.7}"
actor_lr="${ACTOR_LR:-3e-6}"

TOTAL_STEPS="${TOTAL_STEPS:-}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-}"
USE_KL_LOSS="${USE_KL_LOSS:-True}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TEST_FREQ="${TEST_FREQ:-5}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"          # 先量一次基线
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-10}"
MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-3}"
RESUME_MODE="${RESUME_MODE:-auto}"
FILTER_GROUPS="${FILTER_GROUPS:-1}"

# 截断 / 长度惩罚：DAPO overlong buffer（软惩罚）+ reward 里「没有 Answer 行即 0 分」（硬惩罚）
OVERLONG_ENABLE="${OVERLONG_ENABLE:-False}"
OVERLONG_BUFFER_LEN="${OVERLONG_BUFFER_LEN:-2048}"
OVERLONG_PENALTY_FACTOR="${OVERLONG_PENALTY_FACTOR:-1.0}"
REWARD_NUM_WORKERS="${REWARD_NUM_WORKERS:-8}"

if [[ "${SMOKE}" == "1" ]]; then
    train_batch_size=4; ppo_mini_batch_size=4; rollout_n=2; num_warmup_batches=0
    TOTAL_STEPS="${SMOKE_TOTAL_STEPS:-2}"; TOTAL_EPOCHS=""
    SAVE_FREQ=-1; TEST_FREQ=-1; VAL_BEFORE_TRAIN=False
    RUN_NAME="smoke_${RUN_NAME}"
    OUTPUT_DIR="${ROOT}/ckpts/${PROJECT_NAME}/${RUN_NAME}"
    mkdir -p "${OUTPUT_DIR}"
fi

if [[ -n "${TOTAL_STEPS}" && -n "${TOTAL_EPOCHS}" ]]; then
    echo "ERROR: set exactly one of TOTAL_STEPS or TOTAL_EPOCHS" >&2
    exit 2
fi
if [[ -z "${TOTAL_STEPS}" && -z "${TOTAL_EPOCHS}" ]]; then
    echo "ERROR: set TOTAL_STEPS for a budgeted run or TOTAL_EPOCHS for a full data pass" >&2
    exit 2
fi
if [[ -n "${TOTAL_STEPS}" && ! "${TOTAL_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: TOTAL_STEPS must be a positive integer" >&2
    exit 2
fi

# ---------------------------------------------------------------- 数据
for list_file in "${LC_DATA_DIR}/train_files.txt" "${LC_DATA_DIR}/val_files.txt" "${LC_DATA_DIR}/lc_data_report.json"; do
    [[ -e "${list_file}" ]] || { echo "ERROR: 缺少 ${list_file}（先跑 scripts/20_build_long_context_data.py）" >&2; exit 1; }
done
if [[ "${SKIP_DATA_GATE:-0}" != "1" ]]; then
    python3 "${SCRIPT_DIR}/21_check_long_context_data.py" --data-dir "${LC_DATA_DIR}" --tokenizer "${MODEL_PATH}"
else
    echo "ERROR: SKIP_DATA_GATE=1 is unsupported for training; exact data validation is required" >&2
    exit 2
fi
train_files="$(paste -sd, "${LC_DATA_DIR}/train_files.txt")"
val_files="$(paste -sd, "${LC_DATA_DIR}/val_files.txt")"
if [[ "$train_files" == *,* ]]; then train_files_arg="[$train_files]"; else train_files_arg="$train_files"; fi
if [[ "$val_files" == *,* ]]; then val_files_arg="[$val_files]"; else val_files_arg="$val_files"; fi

# ---------------------------------------------------------------- 依赖自检
for p in "${MODEL_PATH}/config.json" "${MODEL_PATH}/tokenizer_config.json"; do
    [[ -e "$p" ]] || { echo "ERROR: missing $p" >&2; exit 1; }
done
python - "${MODEL_PATH}" "${max_model_len}" "${MODEL_CONTEXT_LENGTH:-}" "${LC_DATA_DIR}" "${max_prompt_length}" <<'PY'
import importlib.util
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

missing = [name for name in ("verl",) if importlib.util.find_spec(name) is None]
if missing:
    print(f"ERROR: 当前 python 环境缺少 {missing}（本启动器不注入 Ray runtime env）", file=sys.stderr)
    raise SystemExit(1)
optional = [name for name in ("torch_npu", "vllm_ascend") if importlib.util.find_spec(name) is None]
if optional:
    print(f"[lc] WARN: 提交节点缺少 {optional}（训练节点必须有）")
import verl

model_path = Path(sys.argv[1])
requested_length = int(sys.argv[2])
data_dir = Path(sys.argv[4])
prompt_limit = int(sys.argv[5])
config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
rope = config.get("rope_scaling") or config.get("rope_parameters") or {}
max_positions = int(config.get("max_position_embeddings", 0) or 0)
original_positions = int(rope.get("original_max_position_embeddings", max_positions) or max_positions)
factor = float(rope.get("factor", 1.0) or 1.0)
effective_positions = int(sys.argv[3]) if sys.argv[3] else max(max_positions, int(original_positions * factor))
if effective_positions < requested_length:
    print(
        f"ERROR: requested prompt + response = {requested_length}, but model config supports "
        f"about {effective_positions} ({max_positions=} {original_positions=} {factor=}). "
        "Use a YaRN checkpoint with a matching RoPE setup or explicitly set a verified MODEL_CONTEXT_LENGTH.",
        file=sys.stderr,
    )
    raise SystemExit(2)
print(f"[lc] verified model context capacity {effective_positions} >= requested {requested_length}")
for split in ("train", "val"):
    list_path = data_dir / f"{split}_files.txt"
    if not list_path.is_file():
        raise SystemExit(f"ERROR: missing {list_path}")
    files = [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    maximum = 0
    for file in files:
        table = pq.read_table(file, columns=["extra_info"])
        values = table.column("extra_info").field("input_tokens").to_pylist()
        maximum = max(maximum, max((int(value or 0) for value in values), default=0))
    if maximum > prompt_limit:
        raise SystemExit(f"ERROR: {split} contains {maximum} prompt tokens, above MAX_PROMPT_LENGTH={prompt_limit}")
    print(f"[lc] verified {split} input_tokens max={maximum} <= {prompt_limit}")
print(f"[lc] verl={verl.__file__}")
PY

# ---------------------------------------------------------------- hydra 分组
DATA=(
    "data.train_files=${train_files_arg}"
    "data.val_files=${val_files_arg}"
    data.prompt_key=prompt
    data.filter_overlong_prompts=True
    data.truncation=error
    data.max_prompt_length="${max_prompt_length}"
    data.max_response_length="${max_response_length}"
    data.train_batch_size="${train_batch_size}"
    data.gen_batch_size="${train_batch_size}"
    data.return_raw_chat=True
    data.trust_remote_code=True
    data.dataloader_num_workers=0
)

ALGO=(
    algorithm.adv_estimator="${ADV_ESTIMATOR:-grpo}"
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.0
    algorithm.rollout_correction.bypass_mode="${BYPASS_MODE:-True}"
    algorithm.rollout_correction.rollout_is="${ROLLOUT_IS:-null}"
    algorithm.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD:-2.0}"
    algorithm.rollout_correction.rollout_is_batch_normalize="${ROLLOUT_IS_BATCH_NORMALIZE:-False}"
    algorithm.rollout_correction.rollout_rs="${ROLLOUT_RS:-null}"
    algorithm.rollout_correction.rollout_rs_threshold="${ROLLOUT_RS_THRESHOLD:-null}"
    algorithm.rollout_correction.loss_type="${BYPASS_LOSS_TYPE:-ppo_clip}"
)
# DAPO 组过滤：整组 reward 相同 -> GRPO 优势为 0，丢弃并用新 prompt 补齐
if [[ "${FILTER_GROUPS}" == "1" ]]; then
    ALGO+=(
        "++algorithm.filter_groups.enable=True"
        "++algorithm.filter_groups.metric=${FILTER_GROUPS_METRIC:-acc}"
        "++algorithm.filter_groups.max_inflight_gen_batches=${FILTER_GROUPS_INFLIGHT:-1}"
    )
fi

ACTOR=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.actor.policy_loss.loss_mode="${LOSS_MODE:-vanilla}"
    actor_rollout_ref.actor.checkpoint.strict=False
    actor_rollout_ref.actor.use_kl_loss="${USE_KL_LOSS}"
    actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}"
    actor_rollout_ref.actor.clip_ratio_low="${CLIP_RATIO_LOW:-0.2}"
    actor_rollout_ref.actor.clip_ratio_high="${CLIP_RATIO_HIGH:-0.28}"
    actor_rollout_ref.actor.clip_ratio_c="${CLIP_RATIO_C:-10.0}"
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=False
    actor_rollout_ref.actor.loss_agg_mode="${LOSS_AGG_MODE:-token-mean}"
    actor_rollout_ref.actor.use_dynamic_bsz="${USE_DYNAMIC_BSZ:-False}"
    actor_rollout_ref.actor.ppo_mini_batch_size="${ppo_mini_batch_size}"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${max_num_tokens}"
    actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True
    actor_rollout_ref.actor.optim.main_grads_dtype=bf16
    '++actor_rollout_ref.actor.megatron.override_ddp_config={grad_reduce_in_fp32: false, overlap_grad_reduce: true, bucket_size: 50000000}'
    actor_rollout_ref.actor.optim.lr="${actor_lr}"
    actor_rollout_ref.actor.optim.lr_decay_style=constant
    actor_rollout_ref.actor.optim.weight_decay=0.1
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction="${OFFLOAD_FRACTION:-1.0}"
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=True
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True
    actor_rollout_ref.actor.megatron.use_mbridge="${USE_MBRIDGE:-True}"
    actor_rollout_ref.actor.megatron.vanilla_mbridge="${VANILLA_MBRIDGE:-False}"
    actor_rollout_ref.actor.megatron.use_dist_checkpointing="${USE_DIST_CKPT:-False}"
    actor_rollout_ref.actor.megatron.param_offload="${PARAM_OFFLOAD:-True}"
    actor_rollout_ref.actor.megatron.optimizer_offload="${OPTIMIZER_OFFLOAD:-True}"
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size="${train_tp}"
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size="${train_pp}"
    actor_rollout_ref.actor.megatron.context_parallel_size="${train_cp}"
    actor_rollout_ref.actor.megatron.use_remove_padding=False
    actor_rollout_ref.actor.megatron.pad_bshd_to_minibatch_max=True
    ++actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=auto
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_flash_attn=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_naive_l2norm=True
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode="${BYPASS_MODE:-True}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is="${ROLLOUT_IS:-null}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD:-2.0}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize="${ROLLOUT_IS_BATCH_NORMALIZE:-False}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs="${ROLLOUT_RS:-null}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs_threshold="${ROLLOUT_RS_THRESHOLD:-null}"
    ++actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type="${BYPASS_LOSS_TYPE:-ppo_clip}"
    actor_rollout_ref.nccl_timeout="${NCCL_TIMEOUT:-9600}"
    actor_rollout_ref.hybrid_engine=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz="${USE_DYNAMIC_BSZ:-False}"
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}"
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${max_num_tokens}"
    actor_rollout_ref.ref.megatron.param_offload="${PARAM_OFFLOAD:-True}"
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size="${train_tp}"
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size="${train_pp}"
    actor_rollout_ref.ref.megatron.context_parallel_size="${train_cp}"
    actor_rollout_ref.ref.megatron.use_remove_padding=False
)

# Keep the checkpoint's YaRN config. Override positions only for a tested backend-specific need.
if [[ "${OVERRIDE_MAX_POSITION_EMBEDDINGS:-0}" == "1" ]]; then
    ACTOR+=("+actor_rollout_ref.model.override_config.model_config.max_position_embeddings=${max_model_len}")
fi
if [[ "${SAVE_HF_MODEL:-1}" == "1" ]]; then
    ACTOR+=("actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model','optimizer','extra']")
fi

ROLLOUT=(
    actor_rollout_ref.rollout.name="${ROLLOUT_NAME:-vllm}"
    actor_rollout_ref.rollout.mode="${ROLLOUT_MODE:-async}"
    actor_rollout_ref.rollout.n="${rollout_n}"
    actor_rollout_ref.rollout.tensor_model_parallel_size="${gen_tp}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${rollout_gpu_mem}"
    actor_rollout_ref.rollout.prompt_length="${max_prompt_length}"
    actor_rollout_ref.rollout.response_length="${max_response_length}"
    actor_rollout_ref.rollout.max_model_len="${max_model_len}"
    actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-${max_model_len}}"
    actor_rollout_ref.rollout.max_num_seqs="${rollout_max_seqs}"
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.enable_prefix_caching=True
    +actor_rollout_ref.rollout.enable_sleep_mode=True
    actor_rollout_ref.rollout.temperature="${TEMPERATURE:-1.0}"
    actor_rollout_ref.rollout.top_p="${TOP_P:-1.0}"
    actor_rollout_ref.rollout.top_k="${TOP_K:--1}"
    actor_rollout_ref.rollout.val_kwargs.temperature="${VAL_TEMPERATURE:-1.0}"
    actor_rollout_ref.rollout.val_kwargs.top_p="${VAL_TOP_P:-0.95}"
    actor_rollout_ref.rollout.val_kwargs.top_k="${VAL_TOP_K:--1}"
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.n=1
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz="${USE_DYNAMIC_BSZ:-False}"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1}"
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${max_num_tokens}"
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=2048
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.multi_turn.enable=False
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_cache_mode=align
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=true
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false
)
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    : "${ROLLOUT_NNODES:?separate_async 需要 ROLLOUT_NNODES}"
    : "${ROLLOUT_NGPUS_PER_NODE:?separate_async 需要 ROLLOUT_NGPUS_PER_NODE}"
    ROLLOUT+=(
        "actor_rollout_ref.rollout.nnodes=${ROLLOUT_NNODES}"
        "actor_rollout_ref.rollout.n_gpus_per_node=${ROLLOUT_NGPUS_PER_NODE}"
    )
fi

REWARD=(
    reward.reward_manager.name=dapo
    reward.num_workers="${REWARD_NUM_WORKERS}"
    reward.custom_reward_function.path="${LC_REWARD_PATH}"
    reward.custom_reward_function.name=compute_score
    +reward.reward_kwargs.max_resp_len="${max_response_length}"
    +reward.reward_kwargs.overlong_buffer_cfg.enable="${OVERLONG_ENABLE}"
    +reward.reward_kwargs.overlong_buffer_cfg.len="${OVERLONG_BUFFER_LEN}"
    +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor="${OVERLONG_PENALTY_FACTOR}"
    +reward.reward_kwargs.overlong_buffer_cfg.log=True
)

TRAINER=(
    trainer.use_v1=True
    trainer.v1.trainer_mode="${TRAINER_MODE}"
    transfer_queue.enable=True
    transfer_queue.metrics.enabled=True
    trainer.device=npu
    'trainer.logger=["console"]'
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${RUN_NAME}"
    trainer.nnodes="${NNODES}"
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}"
    trainer.val_before_train="${VAL_BEFORE_TRAIN}"
    trainer.save_freq="${SAVE_FREQ}"
    trainer.test_freq="${TEST_FREQ}"
    trainer.log_val_generations="${LOG_VAL_GENERATIONS}"
    trainer.max_actor_ckpt_to_keep="${MAX_ACTOR_CKPT_TO_KEEP}"
    trainer.default_local_dir="${OUTPUT_DIR}"
    trainer.resume_mode="${RESUME_MODE}"
    +ray_kwargs.ray_init.address=auto
)
if [[ -n "${TOTAL_STEPS}" ]]; then
    TRAINER+=("trainer.total_training_steps=${TOTAL_STEPS}")
else
    TRAINER+=("trainer.total_epochs=${TOTAL_EPOCHS}")
fi
if [[ -n "${VAL_DUMP_DIR:-}" ]]; then TRAINER+=("trainer.validation_data_dir=${VAL_DUMP_DIR}"); fi
if [[ "${RESUME_MODE}" == "resume_path" ]]; then
    [[ -n "${RESUME_FROM_PATH:-}" ]] || { echo "ERROR: RESUME_MODE=resume_path 需要 RESUME_FROM_PATH" >&2; exit 1; }
    TRAINER+=("trainer.resume_from_path=${RESUME_FROM_PATH}")
fi

MODE_ARGS=()
case "${TRAINER_MODE}" in
    colocate_async) MODE_ARGS+=("trainer.v1.colocate_async.num_warmup_batches=${num_warmup_batches}") ;;
    separate_async)
        MODE_ARGS+=(
            "trainer.v1.separate_async.num_warmup_batches=${num_warmup_batches}"
            "trainer.v1.separate_async.parameter_sync_step=${PARAMETER_SYNC_STEP:-4}"
        )
        ;;
esac

# ---------------------------------------------------------------- Ray runtime env
# 只注入「所有节点取值相同」的开关；judge 端点也是全局一致，注入便于 reward worker 读取。
RAY_INIT_ENV_ARGS=()
if [[ "${RAY_INIT_ENV_VARS:-1}" == "1" ]]; then
    RAY_INIT_ENV_ARGS+=(
        '+ray_kwargs.ray_init.runtime_env.env_vars.TRANSFER_QUEUE_ENABLE=""'
        "+ray_kwargs.ray_init.runtime_env.env_vars.TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT=\"${TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.TOKENIZERS_PARALLELISM=\"false\""
    )
    for key in LC_JUDGE_BASE_URL LC_JUDGE_MODEL LC_JUDGE_API_KEY LC_JUDGE_TIMEOUT LC_JUDGE_MAX_RETRIES LC_F1_THRESHOLD; do
        value="${!key:-}"
        [[ -n "${value}" ]] && RAY_INIT_ENV_ARGS+=("+ray_kwargs.ray_init.runtime_env.env_vars.${key}=\"${value}\"")
    done
    if [[ "${NPU_MULTI_NODE_TUNING:-1}" == "1" ]]; then
        RAY_INIT_ENV_ARGS+=(
            '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE="1"'
            '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE="1"'
        )
    fi
fi

echo "=== Qwen3-4B long-context RL ==="
echo "Trainer mode: ${TRAINER_MODE}（严格 on-policy：mini_bsz=${ppo_mini_batch_size} == bsz=${train_batch_size}）"
echo "Batch:        ${train_batch_size} prompt x ${rollout_n} rollout = $((train_batch_size * rollout_n))"
echo "Sequence:     prompt=${max_prompt_length} response=${max_response_length} model_len=${max_model_len}"
echo "Optim:        lr=${actor_lr} constant wd=0.1 kl=${USE_KL_LOSS}/${KL_LOSS_COEF} entropy=0 epochs=${TOTAL_EPOCHS:-auto} steps=${TOTAL_STEPS:-auto}"
echo "Reward:       ${LC_REWARD_PATH}（规则答案校验 + 可选证据引用校验）"
echo "Data:         train=${train_files_arg}"
echo "              val=${val_files_arg}"
echo "Ckpt:         ${OUTPUT_DIR}"

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    --config-name=ppo_megatron_trainer \
    "${DATA[@]}" \
    "${ALGO[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REWARD[@]}" \
    "${TRAINER[@]}" \
    "${MODE_ARGS[@]+"${MODE_ARGS[@]}"}" \
    "${RAY_INIT_ENV_ARGS[@]+"${RAY_INIT_ENV_ARGS[@]}"}" \
    "$@" 2>&1 | tee -a "${LOG_DIR}/${RUN_NAME}.log"

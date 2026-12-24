#!/usr/bin/env bash
# 长程 agentic RL（uni-agent + 黑盒 harness + 稠密 4-9B + 昇腾 NPU）——reasoning_rl 风格启动器。
#
# 与 scripts/04_train_npu_dense.sh 的区别：
#   * 不走 `ray job submit`，直接 `python3 -m verl.trainer.main_ppo`，
#     用 `+ray_kwargs.ray_init.address=auto` 连已有 Ray 集群（同 examples/reasoning_rl/*）；
#   * 不注入 Ray runtime env：依赖（uni-agent、pinned verl、swebench）必须已经装在
#     **集群各节点的 python 环境**里，且每节点已 source 过 env/npu_env.sh；
#   * 日志 tee 到 $LOG_DIR/${RUN_NAME}.log，PYTHONUNBUFFERED=1 避免 buffer 假死。
#
# 前置：
#   set -a; . env/cluster.env; set +a      # 或 export 关键变量
#   每节点 ray start 之前：. env/npu_env.sh
#
# Usage:
#   bash scripts/launch_train.sh                       # 正式
#   SMOKE=1 bash scripts/launch_train.sh               # 2 step / bsz8 x n2 / 20 轮
#   AGENT=hermes bash scripts/launch_train.sh
#   RESUME_MODE=resume_path RESUME_FROM_PATH=<ckpt>/global_step_N bash scripts/launch_train.sh
#   bash scripts/launch_train.sh trainer.total_epochs=3   # 末尾参数原样透传给 hydra
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFRA_ROOT="${INFRA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

# ---------------------------------------------------------------- 环境（NPU / 引擎 / Gateway）
# 先加载 cluster.env（可能覆盖 INFRA_ROOT / UNI_AGENT_ROOT），再做必填校验
CLUSTER_ENV="${CLUSTER_ENV:-${INFRA_ROOT}/env/cluster.env}"
if [[ -f "${CLUSTER_ENV}" ]]; then
    set -a; . "${CLUSTER_ENV}"; set +a
fi
: "${UNI_AGENT_ROOT:?需要 UNI_AGENT_ROOT（uni-agent 仓库根）}"
# render_task_config.py 的宿主路径守卫要求这四个变量都在环境里（未导出就不会比对）。INFRA_ROOT
# 通常是这里派生出来的，cluster.env 里未必有，所以显式 export。
export INFRA_ROOT UNI_AGENT_ROOT DATA_DIR RUNTIME_DIR
# shellcheck source=/dev/null
. "${INFRA_ROOT}/env/npu_env.sh"

export PYTHONPATH="${UNI_AGENT_ROOT}:${UNI_AGENT_ROOT}/verl:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT="${TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT:-2400}"
# 渲染器从环境变量取占位符
export MAX_TURNS AGENT_RUN_TIMEOUT MAX_CONTEXT_TOKENS AUTO_COMPACT_WINDOW MAX_TOKENS_PER_TURN \
    CLAUDE_TOOL_IMAGE HERMES_TOOL_IMAGE SWE_REBENCH_IMAGE_PREFIX SWE_BENCH_IMAGE_PREFIX \
    SWE_BENCH_PRO_IMAGE_PREFIX R2E_GYM_IMAGE_PREFIX REGISTRY

# ---------------------------------------------------------------- 基本变量
AGENT="${AGENT:-claude_code}"
TOOL_PARSER="${TOOL_PARSER:-hermes}"
SMOKE="${SMOKE:-0}"
ROOT="${RUNTIME_DIR:?需要 RUNTIME_DIR（共享存储）}"
DATA_DIR="${DATA_DIR:?需要 DATA_DIR（共享存储）}"
MODEL_PATH="${MODEL_PATH:?需要 MODEL_PATH（OPD-merge 后的 HF 目录）}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "${MODEL_PATH}")}"
PROJECT_NAME="${PROJECT_NAME:-uni-agent-long-horizon}"
RUN_NAME="${RUN_NAME:-${AGENT}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/ckpts/${PROJECT_NAME}/${RUN_NAME}}"
AGENT_LOG_DIR="${AGENT_LOG_DIR:-${ROOT}/logs/${PROJECT_NAME}/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
mkdir -p "${OUTPUT_DIR}" "${AGENT_LOG_DIR}" "${LOG_DIR}" "${ROOT}/configs"

# ---------------------------------------------------------------- 规模 / 并行
# TRAINER_MODE：
#   colocate_async  训练与 rollout 共用同一批卡（rollout 在 train step 期间 sleep）
#   separate_async  fully async：训练池与 rollout 池**物理分开**，rollout 持续生成、训练异步消费
#   sync            同步（调试用）
TRAINER_MODE="${TRAINER_MODE:-colocate_async}"
case "${TRAINER_MODE}" in
    colocate_async|separate_async|sync) ;;
    *) echo "ERROR: TRAINER_MODE 只能是 colocate_async / separate_async / sync，当前 ${TRAINER_MODE}" >&2; exit 2 ;;
esac
NNODES="${NNODES:-2}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-16}"
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    : "${ROLLOUT_NNODES:?fully async 需要 ROLLOUT_NNODES（rollout 池节点数，与训练池分开）}"
    : "${ROLLOUT_NGPUS_PER_NODE:?fully async 需要 ROLLOUT_NGPUS_PER_NODE（rollout 池每节点卡数）}"
fi
# fully async：每多少个 train step 做一次权重同步；越大越省带宽、策略越 off-policy
# 默认 2：verl 断言 train_batch_size == PARAMETER_SYNC_STEP * PPO_MINI_BATCH_SIZE（32/16/2 成立，4 会挂）
PARAMETER_SYNC_STEP="${PARAMETER_SYNC_STEP:-2}"
# 单 session 硬超时（秒）。不设的话，卡死的 session 会一直占着并发槽位拖住整个 batch
SESSION_TIMEOUT_SECONDS="${SESSION_TIMEOUT_SECONDS:-}"
train_tp="${TP:-2}"
train_pp="${PP:-1}"
train_cp="${CP:-8}"
gen_tp="${GEN_TP:-2}"
max_prompt_length="${MAX_PROMPT_LENGTH:-65536}"
max_response_length="${MAX_RESPONSE_LENGTH:-196608}"
# 允许把同一套配置分阶段跑在 128K / 256K 上。显式 MAX_MODEL_LEN 时，
# 它必须覆盖 prompt + response，否则 Gateway 与 vLLM 的容量会不一致。
max_model_len="${MAX_MODEL_LEN:-$((max_prompt_length + max_response_length))}"
if (( max_model_len < max_prompt_length + max_response_length )); then
    echo "ERROR: MAX_MODEL_LEN=${max_model_len} 小于 MAX_PROMPT_LENGTH+MAX_RESPONSE_LENGTH=$((max_prompt_length + max_response_length))" >&2
    exit 2
fi
max_num_tokens=$((max_model_len / train_cp))

train_batch_size="${TRAIN_PROMPT_BSZ:-32}"
ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-16}"
rollout_n="${N_RESP_PER_PROMPT:-8}"
num_warmup_batches="${NUM_WARMUP_BATCHES:-1}"
# 并发上限：32 卡实测 256 会引发 KV 缓存排队 + 沙箱容器过载，64 左右才稳（见 README 并发一节）
CONCURRENCY="${CONCURRENCY:-64}"
GATEWAY_COUNT="${GATEWAY_COUNT:-8}"
NUM_AGENT_WORKERS="${NUM_AGENT_WORKERS:-32}"
rollout_max_seqs="${ROLLOUT_MAX_NUM_SEQS:-16}"
rollout_gpu_mem="${ROLLOUT_GPU_MEM_UTIL:-0.7}"
actor_lr="${ACTOR_LR:-1e-6}"

TOTAL_EPOCHS="${TOTAL_EPOCHS:-10}"
TOTAL_STEPS="${TOTAL_STEPS:-200}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TEST_FREQ="${TEST_FREQ:-10}"
MAX_ACTOR_CKPT_TO_KEEP="${MAX_ACTOR_CKPT_TO_KEEP:-3}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-False}"
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-10}"
VAL_DUMP_DIR="${VAL_DUMP_DIR:-}"
RESUME_MODE="${RESUME_MODE:-auto}"
FILTER_GROUPS="${FILTER_GROUPS:-1}"
MASK_UNFINISHED_EPISODE="${MASK_UNFINISHED_EPISODE:-False}"
TRAJECTORY_SELECTION="${TRAJECTORY_SELECTION:-longest}"

if [ "${SMOKE}" = "1" ]; then
    MAX_TURNS="${MAX_TURNS_SMOKE:-20}"
    AGENT_RUN_TIMEOUT="${AGENT_RUN_TIMEOUT_SMOKE:-1800}"
    train_batch_size=8; ppo_mini_batch_size=4; rollout_n=2
    CONCURRENCY="${CONCURRENCY_SMOKE:-16}"; GATEWAY_COUNT=1; num_warmup_batches=0
    TOTAL_STEPS="${SMOKE_TOTAL_STEPS:-2}"; TOTAL_EPOCHS=1
    SAVE_FREQ=-1; TEST_FREQ=-1
    RUN_NAME="smoke_${AGENT}_$(date +%Y%m%d_%H%M%S)"
    OUTPUT_DIR="${ROOT}/ckpts/${PROJECT_NAME}/${RUN_NAME}"
    AGENT_LOG_DIR="${ROOT}/logs/${PROJECT_NAME}/${RUN_NAME}"
    mkdir -p "${OUTPUT_DIR}" "${AGENT_LOG_DIR}"
fi
export MAX_TURNS AGENT_RUN_TIMEOUT

# ---------------------------------------------------------------- separate_async 硬约束
# verl 的 PPOTrainerSeparateAsync.__init__ 断言
#   train_batch_size == parameter_sync_step * ppo_mini_batch_size
# （verl/trainer/ppo/v1/trainer_separate_async.py）。不满足会在建 trainer 时 AssertionError，
# 这里提前 fail-fast，且必须放在 SMOKE 覆盖批大小之后。
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    if (( train_batch_size != PARAMETER_SYNC_STEP * ppo_mini_batch_size )); then
        echo "ERROR: separate_async 要求 train_batch_size == PARAMETER_SYNC_STEP * PPO_MINI_BATCH_SIZE" >&2
        echo "       当前 ${train_batch_size} != ${PARAMETER_SYNC_STEP} * ${ppo_mini_batch_size}" >&2
        echo "       调 PARAMETER_SYNC_STEP 或 PPO_MINI_BATCH_SIZE（32 卡常用 PARAMETER_SYNC_STEP=2）" >&2
        exit 2
    fi
fi

# ---------------------------------------------------------------- task config（共享存储绝对路径）
case "${AGENT}" in
    claude_code) template="${INFRA_ROOT}/configs/task_config_claude_code_docker.yaml" ;;
    hermes) template="${INFRA_ROOT}/configs/task_config_hermes_docker.yaml" ;;
    *) echo "ERROR: AGENT 只能是 claude_code / hermes，当前 ${AGENT}" >&2; exit 2 ;;
esac
TASK_CONFIG="${ROOT}/configs/$(basename "${template}")"

# sandbox 隔离的占位符必须齐：缺 SANDBOX_NETWORK 的话模板渲染会直接报错（fail-closed），
# 这里提前给出更明确的提示。
for v in SANDBOX_NETWORK SANDBOX_PIDS_LIMIT SANDBOX_MEMORY SANDBOX_CPUS SANDBOX_NOFILE; do
    [ -n "${!v:-}" ] || {
        echo "ERROR: ${v} 未设置（task config 模板需要它，见 env/cluster.env）" >&2
        exit 2
    }
done

# clean-room runner 必须在**本节点**可导入：runner_fqn 在 Ray worker 里由
# load_class_from_fqn 解析，而 runtime_env 刻意不设 PYTHONPATH（重复会被 Ray 拒）。
# 漏了会在 worker 里 ImportError，每个 rollout 都失败。
python -c "import isolated_runner" 2>/dev/null || {
    echo "ERROR: 无法 import isolated_runner（clean-room runner）" >&2
    echo "       ${INFRA_ROOT}/scripts 必须在节点环境的 PYTHONPATH 上。" >&2
    echo "       每台节点 ray start 之前 source env/npu_env.sh。" >&2
    exit 1
}

python "${SCRIPT_DIR}/render_task_config.py" --template "${template}" --out "${TASK_CONFIG}"

# ---------------------------------------------------------------- 数据（多 parquet -> hydra 列表）
for list_file in "${DATA_DIR}/train_files.txt" "${DATA_DIR}/val_files.txt"; do
    [ -e "${list_file}" ] || { echo "ERROR: missing ${list_file}（先跑 scripts/01_prepare_data.py）" >&2; exit 1; }
done
train_files="$(paste -sd, "${DATA_DIR}/train_files.txt")"
val_files="$(paste -sd, "${DATA_DIR}/val_files.txt")"
# hydra 需要显式列表语法（"a,b" 会被当成单值）
if [[ "$train_files" == *,* ]]; then train_files_arg="[$train_files]"; else train_files_arg="$train_files"; fi
if [[ "$val_files" == *,* ]]; then val_files_arg="[$val_files]"; else val_files_arg="$val_files"; fi

# ---------------------------------------------------------------- 依赖自检
for p in "${MODEL_PATH}/config.json" "${MODEL_PATH}/tokenizer_config.json" "${UNI_AGENT_ROOT}/uni_agent" "${TASK_CONFIG}"; do
    [ -e "$p" ] || { echo "ERROR: missing $p" >&2; exit 1; }
done
python - <<'PY'
import importlib.util
import sys

required = [name for name in ("uni_agent", "verl", "swebench") if importlib.util.find_spec(name) is None]
if required:
    print(
        f"ERROR: 当前 python 环境缺少 {required}"
        "（本启动器不注入 Ray runtime env，依赖必须装在集群各节点的环境里）",
        file=sys.stderr,
    )
    raise SystemExit(1)
optional = [name for name in ("torch_npu", "vllm_ascend") if importlib.util.find_spec(name) is None]
if optional:
    print(f"[launch] WARN: 提交节点缺少 {optional}（训练节点必须有；提交节点不是 NPU 节点时可忽略）")
import verl

print(f"[launch] verl={verl.__file__}")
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
    algorithm.use_kl_in_reward="${USE_KL_IN_REWARD:-False}"
    algorithm.kl_ctrl.kl_coef="${KL_COEF:-0.0}"
    algorithm.rollout_correction.bypass_mode="${BYPASS_MODE:-True}"
    algorithm.rollout_correction.rollout_is="${ROLLOUT_IS:-null}"
    algorithm.rollout_correction.rollout_is_threshold="${ROLLOUT_IS_THRESHOLD:-2.0}"
    algorithm.rollout_correction.rollout_is_batch_normalize="${ROLLOUT_IS_BATCH_NORMALIZE:-False}"
    algorithm.rollout_correction.rollout_rs="${ROLLOUT_RS:-null}"
    algorithm.rollout_correction.rollout_rs_threshold="${ROLLOUT_RS_THRESHOLD:-null}"
    algorithm.rollout_correction.loss_type="${BYPASS_LOSS_TYPE:-ppo_clip}"
)
# DAPO 组过滤：整组 reward 相同 -> GRPO 优势为 0，丢弃并用新 prompt 补齐
if [ "${FILTER_GROUPS}" = "1" ]; then
    ALGO+=(
        "++algorithm.filter_groups.enable=True"
        # runner scorer 同时提供 score 与 acc。score 能保留 verifier 的部分分，
        # 对 Terminal-Bench 比二值 acc 更适合作为 DAPO 混合组过滤指标。
        "++algorithm.filter_groups.metric=${FILTER_GROUPS_METRIC:-score}"
        "++algorithm.filter_groups.max_inflight_gen_batches=${FILTER_GROUPS_INFLIGHT:-1}"
    )
fi

ACTOR=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.actor.policy_loss.loss_mode="${LOSS_MODE:-vanilla}"
    actor_rollout_ref.actor.checkpoint.strict=False
    actor_rollout_ref.actor.use_kl_loss="${USE_KL_LOSS:-True}"
    actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF:-0.001}"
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
    '+actor_rollout_ref.actor.megatron.override_ddp_config={grad_reduce_in_fp32: false, overlap_grad_reduce: true, bucket_size: 50000000}'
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
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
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

# 128K 轨迹容量需要模型 config 的 max_position_embeddings 覆盖到 max_model_len；
# 若模型已用 rope_scaling 扩过上下文，设 OVERRIDE_MAX_POSITION_EMBEDDINGS=0 关闭。
if [ "${OVERRIDE_MAX_POSITION_EMBEDDINGS:-1}" = "1" ]; then
    ACTOR+=("+actor_rollout_ref.model.override_config.model_config.max_position_embeddings=${max_model_len}")
fi
# 默认 save_contents 不含 hf_model；导出 HF 权重方便后续评测 / merge
if [ "${SAVE_HF_MODEL:-1}" = "1" ]; then
    ACTOR+=("+actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model','optimizer','extra']")
fi
# fully async + bypass：actor 直接用 rollout logprob 当 old_log_prob（官方 dsh recipe 同款）
if [[ "${TRAINER_MODE}" == "separate_async" && "${BYPASS_MODE:-True}" == "True" ]]; then
    ACTOR+=("+actor_rollout_ref.actor.use_rollout_log_probs=True")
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
    # 256K 上限不等于一次 batch 要预留 256K token，默认分块 prefill，
    # 避免长尾 session 把 rollout KV cache 一次性吃满。
    actor_rollout_ref.rollout.max_num_batched_tokens="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-65536}"
    actor_rollout_ref.rollout.max_num_seqs="${rollout_max_seqs}"
    actor_rollout_ref.rollout.enable_chunked_prefill=True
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
    '+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"'
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_cache_mode=align
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_cpu_binding=true
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=false
    actor_rollout_ref.rollout.multi_turn.enable=True
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1
    ++actor_rollout_ref.rollout.multi_turn.format="${TOOL_PARSER}"
    actor_rollout_ref.rollout.agent.num_workers="${NUM_AGENT_WORKERS}"
)

# fully async：rollout 池与训练池分开，必须显式告诉 verl rollout 用哪些节点/卡
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    ROLLOUT+=(
        "actor_rollout_ref.rollout.nnodes=${ROLLOUT_NNODES}"
        "actor_rollout_ref.rollout.n_gpus_per_node=${ROLLOUT_NGPUS_PER_NODE}"
    )
fi

# uni-agent Agent Framework：Gateway + task runner（task config 用共享存储绝对路径）
FRAMEWORK=(
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=uni_agent.framework.entry.AgentFrameworkRolloutAdapter
    ++actor_rollout_ref.rollout.custom.agent_framework.gateway_count="${GATEWAY_COUNT}"
    ++actor_rollout_ref.rollout.custom.agent_framework.log_dir="${AGENT_LOG_DIR}"
    ++actor_rollout_ref.rollout.custom.agent_framework.mask_unfinished_episode="${MASK_UNFINISHED_EPISODE}"
    ++actor_rollout_ref.rollout.custom.agent_framework.allowed_request_sampling_param_keys="[temperature,top_p,top_k]"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=isolated_runner.run_task_isolated
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.dispatch_mode=ray_task
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.max_concurrent_sessions="${CONCURRENCY}"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.trajectory_selection="${TRAJECTORY_SELECTION}"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.task_config_path="${TASK_CONFIG}"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.model_name="${SERVED_MODEL_NAME}"
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_kwargs.report_reward=True
)
if [[ -n "${SESSION_TIMEOUT_SECONDS}" ]]; then
    FRAMEWORK+=(
        "++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.session_timeout_seconds=${SESSION_TIMEOUT_SECONDS}"
    )
elif [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    echo "[launch] WARN: fully async 未设 SESSION_TIMEOUT_SECONDS；卡死的 session 会一直占并发槽位拖住 batch" >&2
fi

REWARD=(
    reward.reward_manager.name=EfficiencyDAPORewardManager
    reward.reward_manager.source=importlib
    ++reward.reward_manager.module.path="${INFRA_ROOT}/scripts/efficiency_reward.py"
    reward.custom_reward_function.path="${INFRA_ROOT}/scripts/efficiency_reward.py"
    reward.custom_reward_function.name=score_with_efficiency_penalty
    ++reward.custom_reward_function.reward_kwargs.efficiency_profile_path="${INFRA_ROOT}/configs/efficiency_penalty.yaml"
    ++reward.custom_reward_function.reward_kwargs.violation_profile_path="${INFRA_ROOT}/configs/violation_penalty.yaml"
    # 阶梯与 advantage 界的 fail-closed 校验需要真实组大小：n 变了，C_max_fail 的上限就变。
    ++reward.custom_reward_function.reward_kwargs.group_size="${N_RESP_PER_PROMPT}"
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
    trainer.total_epochs="${TOTAL_EPOCHS}"
    trainer.max_actor_ckpt_to_keep="${MAX_ACTOR_CKPT_TO_KEEP}"
    trainer.default_local_dir="${OUTPUT_DIR}"
    trainer.resume_mode="${RESUME_MODE}"
    +ray_kwargs.ray_init.address=auto
)
if [ -n "${TOTAL_STEPS}" ]; then TRAINER+=("trainer.total_training_steps=${TOTAL_STEPS}"); fi
if [ -n "${VAL_DUMP_DIR}" ]; then TRAINER+=("+trainer.validation_data_dir=${VAL_DUMP_DIR}"); fi
if [ "${RESUME_MODE}" = "resume_path" ]; then
    [ -n "${RESUME_FROM_PATH:-}" ] || { echo "ERROR: RESUME_MODE=resume_path needs RESUME_FROM_PATH" >&2; exit 1; }
    TRAINER+=("trainer.resume_from_path=${RESUME_FROM_PATH}")
    # 若 checkpoint 只存了 model+extra（没存 optimizer），resume 时只加载模型
    if [ "${RESUME_LOAD_MODEL_ONLY:-0}" = "1" ]; then
        TRAINER+=('++actor_rollout_ref.actor.checkpoint.load_contents=["model"]')
    fi
fi

# ---------------------------------------------------------------- trainer mode 相关
MODE_ARGS=()
case "${TRAINER_MODE}" in
    colocate_async)
        MODE_ARGS+=("trainer.v1.colocate_async.num_warmup_batches=${num_warmup_batches}")
        ;;
    separate_async)
        MODE_ARGS+=(
            "trainer.v1.separate_async.num_warmup_batches=${num_warmup_batches}"
            "trainer.v1.separate_async.parameter_sync_step=${PARAMETER_SYNC_STEP}"
        )
        ;;
esac

# ---------------------------------------------------------------- Ray：资源与 runtime env
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    TOTAL_NPUS=$(( NNODES * NGPUS_PER_NODE + ROLLOUT_NNODES * ROLLOUT_NGPUS_PER_NODE ))
else
    TOTAL_NPUS=$(( NNODES * NGPUS_PER_NODE ))
fi
echo "=== 长程 agentic RL (${AGENT}) ==="
echo "Trainer mode: ${TRAINER_MODE}"
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    echo "Pools:        trainer=${NNODES}x${NGPUS_PER_NODE}  rollout=${ROLLOUT_NNODES}x${ROLLOUT_NGPUS_PER_NODE}  total=${TOTAL_NPUS}"
    echo "Async:        warmup_batches=${num_warmup_batches}  parameter_sync_step=${PARAMETER_SYNC_STEP}"
else
    echo "Pools:        colocated=${NNODES}x${NGPUS_PER_NODE}"
fi
echo "Sessions:     max_concurrent=${CONCURRENCY}  in-flight<=${train_batch_size}x${rollout_n}x$((1 + num_warmup_batches))=$(( train_batch_size * rollout_n * (1 + num_warmup_batches) ))"
echo "Sequence:     prompt=${max_prompt_length} response=${max_response_length} model_len=${max_model_len}"
echo "Task config:  ${TASK_CONFIG}"
echo "Data:         train=${train_files_arg}"
echo "              val=${val_files_arg}"

if [[ "${AUTO_START_RAY:-0}" == "1" ]]; then
    if ! ray status >/dev/null 2>&1; then
        # head 只声明**本节点**的卡数：worker 节点自己 ray start 时会再上报一份，
        # 若这里写 TOTAL_NPUS，多节点下 Ray 资源会虚高，池子可能被排到同一节点或超卖。
        echo "[launch] 未检测到 Ray 集群，按本节点 ${NGPUS_PER_NODE} 张卡启动 head..."
        if [[ "${RAY_RESOURCE_KEY:-NPU}" == "NPU" ]]; then
            ray start --head --resources="{\"NPU\": ${NGPUS_PER_NODE}}" --disable-usage-stats
        else
            ray start --head --num-gpus="${NGPUS_PER_NODE}" --disable-usage-stats
        fi
        if (( NNODES > 1 )); then
            echo "[launch] 还需在另外 $((NNODES - 1)) 台节点上手动执行（AUTO_START_RAY 不会自动组网）："
            echo "         ray start --address=<head_ip>:6379 --resources='{\"NPU\": ${NGPUS_PER_NODE}}'"
        fi
    else
        echo "[launch] Ray 集群已在运行（确认资源 >= ${TOTAL_NPUS}）"
    fi
fi

# 通过 verl 的 ray.init runtime_env 把「所有节点取值相同」的开关注入每个 actor。
# 注意（官方 dsh recipe 的坑）：
#   * 值必须写成带引号的字符串（hydra 会当 str，Ray 要求 Dict[str,str]）；
#   * 一旦自定义 env_vars，TRANSFER_QUEUE_ENABLE 必须预先存在（verl 会自己覆写成 "1"，
#     键不存在会报 "Key ... is not in struct"）；
#   * 不要在这里设 PYTHONPATH（verl 自己注入，重复会被 Ray 拒绝合并）。
RAY_INIT_ENV_ARGS=()
if [[ "${RAY_INIT_ENV_VARS:-1}" == "1" ]]; then
    RAY_INIT_ENV_ARGS+=(
        '+ray_kwargs.ray_init.runtime_env.env_vars.TRANSFER_QUEUE_ENABLE=""'
        "+ray_kwargs.ray_init.runtime_env.env_vars.TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT=\"${TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.TOKENIZERS_PARALLELISM=\"false\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.SANDBOX_STARTUP_CONCURRENCY=\"${SANDBOX_STARTUP_CONCURRENCY:-32}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.SANDBOX_STARTUP_TIMEOUT=\"${SANDBOX_STARTUP_TIMEOUT:-900}\""
        "+ray_kwargs.ray_init.runtime_env.env_vars.SANDBOX_STOP_TIMEOUT=\"${SANDBOX_STOP_TIMEOUT:-120}\""
    )
    # 与 04 脚本保持一致：把「所有节点取值相同」的 NPU/HCCL 开关也注入 actor，
    # 否则某个 worker 节点漏 source env/npu_env.sh 时会静默用默认 HCCL 超时。
    for key in VLLM_USE_V1 TASK_QUEUE_ENABLE CPU_AFFINITY_CONF OMP_PROC_BIND \
        VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE HCCL_EXEC_TIMEOUT HCCL_CONNECT_TIMEOUT \
        HCCL_ASYNC_ERROR_HANDLING; do
        value="${!key:-}"
        if [[ -n "${value}" ]]; then
            RAY_INIT_ENV_ARGS+=("+ray_kwargs.ray_init.runtime_env.env_vars.${key}=\"${value}\"")
        fi
    done
    # 多节点 NPU：官方 dsh recipe 关闭 P2P/SHM
    if [[ "${NPU_MULTI_NODE_TUNING:-1}" == "1" ]]; then
        RAY_INIT_ENV_ARGS+=(
            '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_P2P_DISABLE="1"'
            '+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE="1"'
        )
    fi
fi

# PYTHONUNBUFFERED：stdout 走 tee，不加会在 8KB buffer 里卡住几小时
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    --config-name=ppo_megatron_trainer \
    "${DATA[@]}" \
    "${ALGO[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${FRAMEWORK[@]}" \
    "${REWARD[@]}" \
    "${TRAINER[@]}" \
    "${MODE_ARGS[@]+"${MODE_ARGS[@]}"}" \
    "${RAY_INIT_ENV_ARGS[@]+"${RAY_INIT_ENV_ARGS[@]}"}" \
    "$@" 2>&1 | tee -a "${LOG_DIR}/${RUN_NAME}.log"

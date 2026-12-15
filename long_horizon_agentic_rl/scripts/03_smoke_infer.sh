#!/usr/bin/env bash
# S2 推理冒烟：用 verl rollout 引擎 + uni-agent Gateway 跑 1-2 条样本，
# 验证「Docker sandbox <-> Gateway <-> 黑盒 harness <-> 你的模型」整条通路，
# 并确认能产出 token 级轨迹（训练的前提）。
#
# 用法：
#   set -a; . env/cluster.env; set +a
#   bash scripts/03_smoke_infer.sh                      # 按 AGENT 跑
#   AGENT=hermes LIMIT=1 bash scripts/03_smoke_infer.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFRA_ROOT="${INFRA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

: "${UNI_AGENT_ROOT:?需要 UNI_AGENT_ROOT}"
: "${MODEL_PATH:?需要 MODEL_PATH}"
: "${RUNTIME_DIR:?需要 RUNTIME_DIR（共享存储）}"
: "${DATA_DIR:?需要 DATA_DIR（共享存储）}"
# Docker 无 reverse tunnel：容器必须直连 Gateway，缺这个变量 rollout 会全失败（且报错很隐蔽）
: "${UNI_AGENT_GATEWAY_BIND_ADDRESS:?需要 UNI_AGENT_GATEWAY_BIND_ADDRESS（本节点容器可达的裸 IP）}"

AGENT="${AGENT:-claude_code}"
TOOL_PARSER="${TOOL_PARSER:-hermes}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-$(basename "${MODEL_PATH}")}"
LIMIT="${LIMIT:-2}"
N="${N:-1}"
SMOKE_CONCURRENCY="${SMOKE_CONCURRENCY:-1}"
SMOKE_GATEWAY_COUNT="${SMOKE_GATEWAY_COUNT:-1}"
ROLLOUT_NNODES="${ROLLOUT_NNODES:-1}"
ROLLOUT_NGPUS_PER_NODE="${ROLLOUT_NGPUS_PER_NODE:-${NGPUS_PER_NODE:-16}}"
GEN_TP="${GEN_TP:-2}"
ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.6}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-128000}"

RUN_TAG="${RUN_TAG:-smoke_${AGENT}_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${RUNTIME_DIR}/logs/${RUN_TAG}"
RESULT_PATH="${RUNTIME_DIR}/results/${RUN_TAG}/result.json"
mkdir -p "${LOG_DIR}" "$(dirname "${RESULT_PATH}")"

# 设备：NPU 节点默认 npu（上游推理脚本没有暴露 trainer.device）
if [[ -z "${SMOKE_DEVICE:-}" ]]; then
    if command -v npu-smi >/dev/null 2>&1; then SMOKE_DEVICE=npu; else SMOKE_DEVICE=""; fi
fi

# 数据：默认取验证集第一个文件
DATA_FILE="${SMOKE_DATA_FILE:-}"
if [[ -z "${DATA_FILE}" ]]; then
    DATA_FILE="$(head -n 1 "${DATA_DIR}/val_files.txt")"
fi
[[ -f "${DATA_FILE}" ]] || { echo "[smoke] ERROR: 数据文件不存在: ${DATA_FILE}" >&2; exit 1; }

# task config：渲染到共享存储（worker 按绝对路径读）
# 渲染器从环境变量取占位符；用户可能只 source 了 cluster.env 而没 set -a，这里统一导出。
export MAX_TURNS AGENT_RUN_TIMEOUT MAX_CONTEXT_TOKENS AUTO_COMPACT_WINDOW MAX_TOKENS_PER_TURN \
    CLAUDE_TOOL_IMAGE HERMES_TOOL_IMAGE SWE_REBENCH_IMAGE_PREFIX SWE_BENCH_IMAGE_PREFIX \
    SWE_BENCH_PRO_IMAGE_PREFIX R2E_GYM_IMAGE_PREFIX REGISTRY

case "${AGENT}" in
    claude_code) template="${INFRA_ROOT}/configs/task_config_claude_code_docker.yaml" ;;
    hermes) template="${INFRA_ROOT}/configs/task_config_hermes_docker.yaml" ;;
    *) echo "[smoke] ERROR: AGENT 只能是 claude_code / hermes" >&2; exit 2 ;;
esac
TASK_CONFIG="${RUNTIME_DIR}/configs/$(basename "${template}")"
python "${SCRIPT_DIR}/render_task_config.py" --template "${template}" --out "${TASK_CONFIG}"

echo "[smoke] agent=${AGENT} parser=${TOOL_PARSER} device=${SMOKE_DEVICE:-default}"
echo "[smoke] data=${DATA_FILE} limit=${LIMIT} n=${N} log_dir=${LOG_DIR}"

RAY_ARGS=(--working-dir . --runtime-env "${INFRA_ROOT}/configs/runtime_env.yaml")
[[ -n "${RAY_ADDRESS:-}" ]] && RAY_ARGS+=(--address "${RAY_ADDRESS}")

cd "${UNI_AGENT_ROOT}"
ray job submit "${RAY_ARGS[@]}" \
    -- env SMOKE_DEVICE="${SMOKE_DEVICE}" UNI_AGENT_ROOT="${UNI_AGENT_ROOT}" \
    python "${INFRA_ROOT}/scripts/smoke_infer_entry.py" \
    --data-path "${DATA_FILE}" \
    --model-path "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --task-config "${TASK_CONFIG}" \
    --tool-parser "${TOOL_PARSER}" \
    --limit "${LIMIT}" \
    --n "${N}" \
    --concurrency "${SMOKE_CONCURRENCY}" \
    --gateway-count "${SMOKE_GATEWAY_COUNT}" \
    --engine vllm \
    --nnodes "${ROLLOUT_NNODES}" \
    --n-gpus-per-node "${ROLLOUT_NGPUS_PER_NODE}" \
    --tensor-parallel-size "${GEN_TP}" \
    --gpu-memory-utilization "${ROLLOUT_GPU_MEM_UTIL}" \
    --prompt-length "${MAX_PROMPT_LENGTH}" \
    --response-length "${MAX_RESPONSE_LENGTH}" \
    --log-dir "${LOG_DIR}" \
    --result-path "${RESULT_PATH}" \
    --allowed-request-sampling-param-keys temperature top_p top_k

echo "[smoke] 校验产物..."
python "${SCRIPT_DIR}/05_check_run.py" \
    --result-path "${RESULT_PATH}" \
    --log-dir "${LOG_DIR}" \
    --expect-sessions "$(( LIMIT * N ))"

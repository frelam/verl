#!/usr/bin/env bash
# Long-context CPT (mid-training) launcher using verl's FSDP SFT trainer.
#
# Data must be built and gated first:
#   python scripts/10_fetch_cpt_sources.py --out-dir "$CPT_RAW_DIR"
#   python scripts/20_build_cpt_data.py --stage 1a --raw-dir "$CPT_RAW_DIR" \
#       --out-dir "$CPT_DATA_DIR" --tokenizer "$MODEL_PATH"
#   python scripts/21_check_cpt_data.py --data-dir "$CPT_DATA_DIR" --tokenizer "$MODEL_PATH"
#
# Usage:
#   RUNTIME_DIR=/mnt/shared/cpt MODEL_PATH=/mnt/models/Qwen3-4B-YaRN-256K \
#   CPT_DATA_DIR=/mnt/data/cpt/stage_1a TOTAL_STEPS=20 bash scripts/30_train_cpt.sh
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPT_ROOT="${CPT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CPT_RECIPE="${CPT_RECIPE:-${CPT_ROOT}/configs/cpt_recipe.yaml}"

export PYTHONPATH="${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

# ---------------------------------------------------------------- required env
ROOT="${RUNTIME_DIR:?需要 RUNTIME_DIR（共享存储）}"
CPT_DATA_DIR="${CPT_DATA_DIR:?需要 CPT_DATA_DIR（20_build_cpt_data.py 输出目录）}"
MODEL_PATH="${MODEL_PATH:?需要 MODEL_PATH（HF checkpoint 目录）}"
STAGE="${STAGE:-1a}"
PROJECT_NAME="${PROJECT_NAME:-long-context-cpt}"
RUN_NAME="${RUN_NAME:-cpt_${STAGE}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/ckpts/${PROJECT_NAME}/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs}"
mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

# ---------------------------------------------------------------- budget mode
TOTAL_STEPS="${TOTAL_STEPS:-}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-}"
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

# ---------------------------------------------------------------- report / stage checks
[[ -f "${CPT_DATA_DIR}/cpt_data_report.json" ]] || {
    echo "ERROR: 缺少 ${CPT_DATA_DIR}/cpt_data_report.json（先跑 scripts/20_build_cpt_data.py）" >&2
    exit 1
}
planned_max_length="$(python3 - "${CPT_DATA_DIR}/cpt_data_report.json" "${STAGE}" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
requested_stage = sys.argv[2]
stage = report.get("stage") or {}
errors = []
if report.get("incomplete"):
    errors.append("report is incomplete (source mixture deficit)")
if report.get("approximate_tokens"):
    errors.append("report used approximate token counts")
if report.get("budget_overridden"):
    errors.append("report used --target-tokens override; build a production recipe instead")
if stage.get("name") != requested_stage:
    errors.append(f"stage mismatch: report={stage.get('name')!r} requested={requested_stage!r}")
if errors:
    print("ERROR: " + "; ".join(errors), file=sys.stderr)
    raise SystemExit(2)
print(stage["max_tokens"])
PY
)"
MAX_LENGTH="${MAX_LENGTH:-${planned_max_length}}"
if [[ "${MAX_LENGTH}" != "${planned_max_length}" ]]; then
    echo "ERROR: MAX_LENGTH=${MAX_LENGTH} differs from report stage max_tokens=${planned_max_length}" >&2
    exit 2
fi

# ---------------------------------------------------------------- data gate
for list_file in "${CPT_DATA_DIR}/train_files.txt" "${CPT_DATA_DIR}/val_files.txt"; do
    [[ -e "${list_file}" ]] || { echo "ERROR: 缺少 ${list_file}" >&2; exit 1; }
done
python3 "${SCRIPT_DIR}/21_check_cpt_data.py" \
    --data-dir "${CPT_DATA_DIR}" \
    --tokenizer "${MODEL_PATH}" \
    --recipe "${CPT_RECIPE}"

train_files="$(paste -sd, "${CPT_DATA_DIR}/train_files.txt")"
val_files="$(paste -sd, "${CPT_DATA_DIR}/val_files.txt")"
if [[ "${train_files}" == *,* ]]; then train_files_arg="[${train_files}]"; else train_files_arg="${train_files}"; fi
if [[ "${val_files}" == *,* ]]; then val_files_arg="[${val_files}]"; else val_files_arg="${val_files}"; fi

# ---------------------------------------------------------------- model / tokenizer capacity
for p in "${MODEL_PATH}/config.json" "${MODEL_PATH}/tokenizer_config.json"; do
    [[ -e "${p}" ]] || { echo "ERROR: missing ${p}" >&2; exit 1; }
done
python3 - "${MODEL_PATH}" "${MAX_LENGTH}" "${MODEL_CONTEXT_LENGTH:-}" <<'PY'
import importlib.util
import json
import sys
from pathlib import Path

missing = [name for name in ("verl",) if importlib.util.find_spec(name) is None]
if missing:
    print(f"ERROR: 当前 python 环境缺少 {missing}", file=sys.stderr)
    raise SystemExit(1)
import verl  # noqa: F401

model_path = Path(sys.argv[1])
requested_length = int(sys.argv[2])
config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
rope = config.get("rope_scaling") or config.get("rope_parameters") or {}
max_positions = int(config.get("max_position_embeddings", 0) or 0)
original_positions = int(rope.get("original_max_position_embeddings", max_positions) or max_positions)
factor = float(rope.get("factor", 1.0) or 1.0)
effective_positions = int(sys.argv[3]) if sys.argv[3] else max(max_positions, int(original_positions * factor))
if effective_positions < requested_length:
    print(
        f"ERROR: requested max_length={requested_length}, but model config supports about {effective_positions}. "
        "Use a YaRN checkpoint with matching RoPE setup or explicitly set MODEL_CONTEXT_LENGTH.",
        file=sys.stderr,
    )
    raise SystemExit(2)
print(f"[cpt] verified model context capacity {effective_positions} >= {requested_length}")
PY

# ---------------------------------------------------------------- parallel / optim settings
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-8}"
SP_SIZE="${SP_SIZE:-1}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-${MAX_LENGTH}}"
DATA_NUM_WORKERS="${DATA_NUM_WORKERS:-0}"
ACTOR_LR="${ACTOR_LR:-${LR:-3e-6}}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
CLIP_GRAD="${CLIP_GRAD:-1.0}"
SAVE_FREQ="${SAVE_FREQ:--1}"
TEST_FREQ="${TEST_FREQ:--1}"
RESUME_MODE="${RESUME_MODE:-auto}"
TRAINER_DEVICE="${TRAINER_DEVICE:-npu}"

DATA=(
    "data.train_files=${train_files_arg}"
    "data.val_files=${val_files_arg}"
    "data.messages_key=messages"
    "data.tools_key=tools"
    "data.custom_cls.path=${SCRIPT_DIR}/cpt_dataset.py"
    "data.custom_cls.name=CPTMultiTurnSFTDataset"
    "data.max_length=${MAX_LENGTH}"
    "data.truncation=error"
    "data.pad_mode=no_padding"
    "data.use_dynamic_bsz=True"
    "data.max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU}"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.micro_batch_size_per_gpu=${MICRO_BATCH_SIZE_PER_GPU}"
    "data.train_max_samples=-1"
    "data.val_max_samples=-1"
    "data.num_workers=${DATA_NUM_WORKERS}"
    "data.ignore_input_ids_mismatch=True"
)

MODEL=(
    "model.path=${MODEL_PATH}"
    "model.trust_remote_code=True"
    "model.use_remove_padding=True"
)

ENGINE=(
    "engine=fsdp"
    "engine.ulysses_sequence_parallel_size=${SP_SIZE}"
)

OPTIM=(
    "optim.lr=${ACTOR_LR}"
    "optim.lr_warmup_steps_ratio=${WARMUP_RATIO}"
    "optim.weight_decay=${WEIGHT_DECAY}"
    "optim.clip_grad=${CLIP_GRAD}"
    "optim.lr_scheduler_type=cosine"
    "optim.min_lr_ratio=${MIN_LR_RATIO}"
)

TRAINER=(
    "trainer.default_local_dir=${OUTPUT_DIR}"
    "trainer.project_name=${PROJECT_NAME}"
    "trainer.experiment_name=${RUN_NAME}"
    "trainer.logger=[\"console\"]"
    "trainer.device=${TRAINER_DEVICE}"
    "trainer.nnodes=${NNODES}"
    "trainer.n_gpus_per_node=${NGPUS_PER_NODE}"
    "trainer.save_freq=${SAVE_FREQ}"
    "trainer.test_freq=${TEST_FREQ}"
    "trainer.resume_mode=${RESUME_MODE}"
)
if [[ -n "${TOTAL_STEPS}" ]]; then
    TRAINER+=("trainer.total_training_steps=${TOTAL_STEPS}")
else
    TRAINER+=("trainer.total_epochs=${TOTAL_EPOCHS}")
fi
if [[ "${SAVE_HF_MODEL:-1}" == "1" ]]; then
    TRAINER+=("checkpoint.save_contents=['model','hf_model','optimizer','extra']")
fi

if (( NNODES > 1 )); then
    TORCHRUN_ARGS=(--nnodes="${NNODES}" --node_rank="${NODE_RANK}" --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" --nproc_per_node="${NGPUS_PER_NODE}")
else
    TORCHRUN_ARGS=(--standalone --nproc_per_node="${NGPUS_PER_NODE}")
fi

echo "=== Qwen3-4B long-context CPT (no replay) ==="
echo "Stage:        ${STAGE} max_length=${MAX_LENGTH}"
echo "Batch:        train=${TRAIN_BATCH_SIZE} micro/gpu=${MICRO_BATCH_SIZE_PER_GPU} sp=${SP_SIZE}"
echo "Optim:        lr=${ACTOR_LR} cosine min_ratio=${MIN_LR_RATIO} wd=${WEIGHT_DECAY} warmup_ratio=${WARMUP_RATIO}"
echo "Data:         train=${train_files_arg}"
echo "              val=${val_files_arg}"
echo "Ckpt:         ${OUTPUT_DIR}"

PYTHONUNBUFFERED=1 torchrun "${TORCHRUN_ARGS[@]}" -m verl.trainer.sft_trainer \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ENGINE[@]}" \
    "${OPTIM[@]}" \
    "${TRAINER[@]}" \
    "$@" 2>&1 | tee -a "${LOG_DIR}/${RUN_NAME}.log"

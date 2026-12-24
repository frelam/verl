#!/usr/bin/env bash
# Local judge server: Qwen3.5-35B-A3B on this node's 16 NPUs (TP4 x DP4), OpenAI-compatible API
# on port 8301 (served-model-name judge35b).  Replaces the paid/dead remote API (yibuapi/minimax).
# Flags follow the proven Qwen3.5-35B-A3B recipe from run_eval_dpo_vs_base.sh (TP4 x DP4,
# FULL_DECODE_ONLY cudagraph, cpu binding); --language-model-only skips the vision tower.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
MODEL_DIR=${JUDGE_MODEL_DIR:-/opt/huawei/dataset/downloaded_models/Qwen3.5-35B-A3B}
OUT=$ROOT/eval_runs/serve_judge35b
PORT=${JUDGE_PORT:-8301}
mkdir -p "$OUT"
export PATH=/usr/local/python3.12.13/bin:$PATH
export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.1.0}
set +u
[ -f "$ASCEND_HOME_PATH/set_env.sh" ] && source "$ASCEND_HOME_PATH/set_env.sh"
[ -f "$ASCEND_HOME_PATH/../nnal/atb/set_env.sh" ] && source "$ASCEND_HOME_PATH/../nnal/atb/set_env.sh"
set -u
export PYTHONPATH="$ASCEND_HOME_PATH/python/site-packages:$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_USE_V1=1
# NOTE: do NOT set VLLM_TORCH_COMPILE=0 / TORCH_COMPILE_DISABLE=1 here.  TORCH_COMPILE_DISABLE
# forces compilation_config.mode=NONE, so _use_aclgraph() is False and set_graph_params() is never
# called; the explicit FULL_DECODE_ONLY cudagraph capture then crashes with
# "'NoneType' object has no attribute 'workspaces'" (seen 2026-12-24 01:17).
export VLLM_ASCEND_ENABLE_NZ=0
export HCCL_EXEC_TIMEOUT=3600 HCCL_CONNECT_TIMEOUT=3600
export HCCL_HOST_SOCKET_PORT_RANGE=auto HCCL_NPU_SOCKET_PORT_RANGE=auto
exec setsid nohup vllm serve "$MODEL_DIR" \
    --served-model-name judge35b \
    --host 0.0.0.0 --port "$PORT" \
    --tensor-parallel-size 4 \
    --data-parallel-size 4 \
    --max-model-len 36864 --gpu-memory-utilization 0.88 \
    --max-num-seqs 64 --max-num-batched-tokens 16384 \
    --no-enable-prefix-caching --block-size 128 \
    --language-model-only \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --additional-config '{"enable_cpu_binding":true}' \
    > "$OUT/vllm.log" 2>&1 < /dev/null &
sleep 2
echo "judge35b vllm started pid=$! port=$PORT $(date '+%F %T')"

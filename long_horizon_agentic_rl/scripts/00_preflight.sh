#!/usr/bin/env bash
# S0 预检：环境 / 架构 / Docker / Gateway 可达性 / 镜像 / 模型与 tool parser / NPU / 并发。
# 任一 FAIL 即非 0 退出（fail-closed），不要跳过。
#
# 用法：
#   set -a; . env/cluster.env; set +a
#   bash scripts/00_preflight.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFRA_ROOT="${INFRA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
# 内联 python 与渲染器靠环境变量读配置，这里统一导出，避免用户只 source 了 cluster.env 而未 set -a
export UNI_AGENT_ROOT MODEL_PATH TOOL_PARSER AGENT RUNTIME_DIR VERL_EXPECTED_COMMIT \
    MAX_TURNS AGENT_RUN_TIMEOUT MAX_CONTEXT_TOKENS AUTO_COMPACT_WINDOW MAX_TOKENS_PER_TURN \
    CLAUDE_TOOL_IMAGE HERMES_TOOL_IMAGE SWE_REBENCH_IMAGE_PREFIX SWE_BENCH_IMAGE_PREFIX \
    SWE_BENCH_PRO_IMAGE_PREFIX R2E_GYM_IMAGE_PREFIX REGISTRY
PROBE_IMAGE="${PROBE_IMAGE:-busybox:latest}"
PROBE_PORT="${PROBE_PORT:-18099}"

FAILED=0
pass() { echo "[PASS] $*"; }
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*" >&2; FAILED=1; }

echo "===== S0 preflight (INFRA_ROOT=${INFRA_ROOT}) ====="

# ---------------------------------------------------------------- 1. uni-agent + pinned verl
if [[ -z "${UNI_AGENT_ROOT:-}" || ! -d "${UNI_AGENT_ROOT:-}/uni_agent" ]]; then
    fail "UNI_AGENT_ROOT 未设置或不含 uni_agent/：${UNI_AGENT_ROOT:-<unset>}"
else
    pass "UNI_AGENT_ROOT=${UNI_AGENT_ROOT}"
    if [[ -d "${UNI_AGENT_ROOT}/verl" ]]; then
        actual_commit="$(git -C "${UNI_AGENT_ROOT}/verl" rev-parse HEAD 2>/dev/null || echo unknown)"
        if [[ "${actual_commit}" == "${VERL_EXPECTED_COMMIT:-}" ]]; then
            pass "verl submodule commit=${actual_commit}"
        else
            fail "verl commit=${actual_commit}，期望 ${VERL_EXPECTED_COMMIT:-<unset>}（必须用 uni-agent 自带 pinned verl）"
        fi
    else
        fail "${UNI_AGENT_ROOT}/verl 不存在：请先 git submodule update --init --recursive && pip install --no-deps -e ./verl"
    fi

    if python - <<'PY' "${UNI_AGENT_ROOT}"
import sys
root = sys.argv[1]
import verl, uni_agent  # noqa: F401
verl_path = verl.__file__ or ""
if not verl_path.startswith(root):
    print(f"verl 解析到了 {verl_path}，不在 {root} 下（环境里可能装了别的 verl）")
    raise SystemExit(1)
print(f"verl={verl_path}")
PY
    then
        pass "python 可 import verl/uni_agent，且 verl 来自 uni-agent 树"
    else
        fail "verl/uni_agent import 失败或 verl 不来自 ${UNI_AGENT_ROOT}"
    fi

    # swe_bench / swe_rebench 的 reward 需要 swebench；Terminal-Bench 数据准备需要 harbor CLI
    if python -c "import swebench" >/dev/null 2>&1; then
        pass "swebench 可 import（SWE reward 依赖）"
    else
        fail "缺少 swebench：pip install swebench==4.1.0（SWE reward 会在 rollout 时报错）"
    fi
    if command -v harbor >/dev/null 2>&1; then
        pass "harbor CLI 可用（Terminal-Bench 数据准备依赖）"
    else
        warn "找不到 harbor CLI：pip install harbor（仅 01_prepare_data.py 需要）"
    fi
fi

# ---------------------------------------------------------------- 2. CPU 架构
ARCH="$(uname -m)"
if [[ "${ARCH}" == "x86_64" ]]; then
    pass "CPU 架构 ${ARCH}（SWE/Terminal-Bench 镜像为 x86_64）"
else
    warn "CPU 架构 ${ARCH}：SWE-reBench/SWE-bench 镜像与 Terminal-Bench 的 --platform linux/amd64 需要 qemu/binfmt，会非常慢；优先在 x86 节点跑 sandbox"
fi

# ---------------------------------------------------------------- 3. Docker + containerd image store
if ! command -v docker >/dev/null 2>&1; then
    fail "找不到 docker（黑盒 harness 需要 Docker sandbox）"
else
    if docker version >/dev/null 2>&1; then
        pass "docker daemon 可用"
    else
        fail "docker daemon 不可用"
    fi

    if docker pull "${PROBE_IMAGE}" >/dev/null 2>&1; then
        if docker run --rm --mount "type=image,source=${PROBE_IMAGE},destination=/opt/probe" \
            --entrypoint ls "${PROBE_IMAGE}" /opt/probe >/dev/null 2>&1; then
            pass "image_mounts 可用（containerd image store 已启用）"
        else
            fail "docker run --mount type=image 失败：daemon 未启用 containerd image store。降级方案见 README（用 run_args -v 绑定挂载替代 image_mounts）"
        fi
    else
        fail "无法拉取探测镜像 ${PROBE_IMAGE}：image_mounts（containerd image store）与容器->Gateway 实测都无法进行；换 PROBE_IMAGE 或修 registry"
    fi

    df_line="$(docker system df --format '{{.Type}} {{.Reclaimable}}' 2>/dev/null | head -n 5 || true)"
    [[ -n "${df_line}" ]] && echo "[INFO] docker system df:" && echo "${df_line}" | sed 's/^/[INFO]   /'
fi

# ---------------------------------------------------------------- 4. Gateway 可达性（容器 -> 节点 IP）
if [[ -z "${UNI_AGENT_GATEWAY_BIND_ADDRESS:-}" ]]; then
    fail "UNI_AGENT_GATEWAY_BIND_ADDRESS 未设置（Docker 无 reverse tunnel，容器必须直连 Gateway）"
elif [[ "${UNI_AGENT_GATEWAY_BIND_ADDRESS}" =~ ^https?:// || "${UNI_AGENT_GATEWAY_BIND_ADDRESS}" == *:* ]]; then
    fail "UNI_AGENT_GATEWAY_BIND_ADDRESS 必须是裸 IP（不带 scheme/端口）：${UNI_AGENT_GATEWAY_BIND_ADDRESS}"
else
    pass "UNI_AGENT_GATEWAY_BIND_ADDRESS=${UNI_AGENT_GATEWAY_BIND_ADDRESS}"
    if command -v docker >/dev/null 2>&1; then
        python -m http.server "${PROBE_PORT}" --bind "${UNI_AGENT_GATEWAY_BIND_ADDRESS}" >/dev/null 2>&1 &
        probe_pid=$!
        trap 'kill ${probe_pid} 2>/dev/null || true' EXIT
        sleep 2
        if docker run --rm --entrypoint wget "${PROBE_IMAGE}" -qO- --timeout=5 \
            "http://${UNI_AGENT_GATEWAY_BIND_ADDRESS}:${PROBE_PORT}/" >/dev/null 2>&1; then
            pass "容器内可直连 ${UNI_AGENT_GATEWAY_BIND_ADDRESS}:${PROBE_PORT}（Gateway 通路前提成立）"
        else
            fail "容器内无法访问 ${UNI_AGENT_GATEWAY_BIND_ADDRESS}:${PROBE_PORT}：Gateway session URL 不可达，rollout 会全失败"
        fi
        kill "${probe_pid}" 2>/dev/null || true
        trap - EXIT
    fi
fi

# ---------------------------------------------------------------- 5. sidecar 镜像
case "${AGENT:-claude_code}" in
    claude_code) TOOL_IMAGE="${CLAUDE_TOOL_IMAGE:-}" ;;
    hermes) TOOL_IMAGE="${HERMES_TOOL_IMAGE:-}" ;;
    *) fail "AGENT 必须是 claude_code 或 hermes，当前 ${AGENT:-<unset>}"; TOOL_IMAGE="" ;;
esac
if [[ -n "${TOOL_IMAGE}" ]]; then
    if docker pull "${TOOL_IMAGE}" >/dev/null 2>&1; then
        pass "sidecar 镜像可拉取：${TOOL_IMAGE}"
    else
        fail "sidecar 镜像拉取失败：${TOOL_IMAGE}（先跑 scripts/02_build_sidecars.sh 并确认 registry 可达）"
    fi
else
    fail "未解析出 sidecar 镜像（检查 AGENT / CLAUDE_TOOL_IMAGE / HERMES_TOOL_IMAGE）"
fi

# ---------------------------------------------------------------- 6. 模型 + tool parser
if [[ -z "${MODEL_PATH:-}" || ! -f "${MODEL_PATH:-}/config.json" ]]; then
    fail "MODEL_PATH 不含 config.json：${MODEL_PATH:-<unset>}"
else
    pass "MODEL_PATH=${MODEL_PATH}"
    if python - <<'PY'
import json, os, sys
from pathlib import Path

model_path = Path(os.environ["MODEL_PATH"])
tokenizer_config = model_path / "tokenizer_config.json"
if not tokenizer_config.is_file():
    print("缺少 tokenizer_config.json")
    raise SystemExit(1)

template = ""
try:
    template = json.loads(tokenizer_config.read_text(encoding="utf-8")).get("chat_template") or ""
except Exception as exc:  # noqa: BLE001
    print(f"读取 tokenizer_config.json 失败: {exc}")
    raise SystemExit(1)
if not template:
    jinja = model_path / "chat_template.jinja"
    template = jinja.read_text(encoding="utf-8") if jinja.is_file() else ""

inferred = "unknown"
if "<function=" in template:
    inferred = "qwen3_coder"
elif "<tool_call>" in template:
    inferred = "hermes"

configured = os.environ.get("TOOL_PARSER", "")
print(f"chat_template 推断 parser={inferred}，配置 TOOL_PARSER={configured}")
if inferred != "unknown" and configured and inferred != configured:
    print("TOOL_PARSER 与 chat template 不匹配：Gateway 会解析不到工具调用，reward 全 0")
    raise SystemExit(1)

registry = None
for module_name in (
    "verl.experimental.agent_loop.tool_parser",
    "verl.workers.rollout.tool_parser",
):
    try:
        module = __import__(module_name, fromlist=["ToolParser"])
        registry = module.ToolParser._registry  # noqa: SLF001
        break
    except Exception:  # noqa: BLE001
        continue
if registry is None:
    print("无法 import pinned verl 的 ToolParser 注册表")
    raise SystemExit(1)
if configured not in registry:
    print(f"TOOL_PARSER={configured!r} 未注册；可用: {sorted(registry)}")
    raise SystemExit(1)
print(f"ToolParser 注册表校验通过（{len(registry)} 个）")
PY
    then
        pass "模型目录与 tool parser 校验通过"
    else
        fail "模型目录或 TOOL_PARSER 校验失败（见上方输出）"
    fi
fi

# ---------------------------------------------------------------- 7. NPU
if command -v npu-smi >/dev/null 2>&1; then
    if npu-smi info >/dev/null 2>&1; then
        pass "npu-smi 可用"
    else
        fail "npu-smi info 失败"
    fi
else
    warn "找不到 npu-smi：当前节点可能不是 NPU 节点（sandbox 侧节点可以忽略）"
fi
if python -c "import torch_npu, vllm_ascend" >/dev/null 2>&1; then
    pass "torch_npu / vllm_ascend 可 import"
else
    warn "torch_npu 或 vllm_ascend 不可 import（仅训练节点需要）"
fi
for var in ASCEND_RT_VISIBLE_DEVICES HCCL_EXEC_TIMEOUT HCCL_CONNECT_TIMEOUT VLLM_USE_V1 TASK_QUEUE_ENABLE; do
    if [[ -z "${!var:-}" ]]; then
        warn "${var} 未导出（训练节点必须先 source env/npu_env.sh）"
    fi
done

# ---------------------------------------------------------------- 8. 并发与限流
bsz="${TRAIN_PROMPT_BSZ:-0}"
n="${N_RESP_PER_PROMPT:-0}"
warmup="${NUM_WARMUP_BATCHES:-0}"
capacity=$(( bsz * n * (1 + warmup) ))
if [[ "${capacity}" -le 0 ]]; then
    warn "TRAIN_PROMPT_BSZ / N_RESP_PER_PROMPT / NUM_WARMUP_BATCHES 未导出，无法校验 CONCURRENCY"
elif [[ "${CONCURRENCY:-0}" -gt "${capacity}" ]]; then
    warn "CONCURRENCY=${CONCURRENCY} 超过在飞上限 ${capacity}（bsz*n*(1+warmup)），多余 session 只会排队"
elif [[ "${CONCURRENCY:-0}" -lt "${capacity}" ]]; then
    warn "CONCURRENCY=${CONCURRENCY:-0} 低于在飞上限 ${capacity}：rollout 会被限流，吞吐达不到预期"
else
    pass "CONCURRENCY=${CONCURRENCY:-<unset>} == 在飞上限 ${capacity}"
fi
if [[ -z "${SANDBOX_STARTUP_CONCURRENCY:-}" ]]; then
    warn "SANDBOX_STARTUP_CONCURRENCY 未设置：并发拉 SWE 镜像容易打爆磁盘/网络"
else
    pass "SANDBOX_STARTUP_CONCURRENCY=${SANDBOX_STARTUP_CONCURRENCY}"
fi

# ---------------------------------------------------------------- 9. task config 渲染 + 校验
case "${AGENT:-claude_code}" in
    claude_code) template="${INFRA_ROOT}/configs/task_config_claude_code_docker.yaml" ;;
    hermes) template="${INFRA_ROOT}/configs/task_config_hermes_docker.yaml" ;;
    *) template="" ;;
esac
if [[ -z "${template}" ]]; then
    fail "AGENT 只能是 claude_code / hermes，跳过 task config 校验"
else
    out="${RUNTIME_DIR:-/tmp}/configs/$(basename "${template}")"
    if python "${SCRIPT_DIR}/render_task_config.py" --template "${template}" --out "${out}"; then
        pass "task config 渲染 + 校验通过：${out}"
    else
        fail "task config 渲染或校验失败"
    fi
fi

echo "===== S0 preflight result: $([[ ${FAILED} -eq 0 ]] && echo ALL PASS || echo FAILED) ====="
exit "${FAILED}"

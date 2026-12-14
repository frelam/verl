#!/usr/bin/env bash
# S1 sidecar 镜像：构建并推送 claude-code / hermes 黑盒 harness 的工具镜像。
#
# sidecar 是「文件系统载荷」（FROM scratch），通过 sandbox.image_mounts 挂进任务镜像：
#   claude_code -> /opt/claude-code  (+ executable_paths: claude=/opt/claude-code/bin/claude)
#   hermes      -> /opt/hermes       (tool_python=/opt/hermes/bin/python)
# 镜像引用必须与 env/cluster.env 里的 CLAUDE_TOOL_IMAGE / HERMES_TOOL_IMAGE 完全一致，
# task config 渲染时直接取这两个变量，所以这里从变量反推 name/tag/registry。
#
# 用法：
#   bash scripts/02_build_sidecars.sh                # 按 AGENT 构建（默认 claude_code）
#   bash scripts/02_build_sidecars.sh --only all
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFRA_ROOT="${INFRA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

ONLY="${AGENT:-claude_code}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) ONLY="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

: "${UNI_AGENT_ROOT:?需要 UNI_AGENT_ROOT（uni-agent 仓库根）}"
command -v docker >/dev/null 2>&1 || { echo "[sidecar] ERROR: 找不到 docker" >&2; exit 1; }

ARCH="$(uname -m)"
if [[ "${ARCH}" != "x86_64" ]]; then
    echo "[sidecar] WARN: 当前架构 ${ARCH}。hermes 的 Dockerfile 硬编码 x86_64 的 python-build-standalone，" >&2
    echo "[sidecar]       在非 x86_机器上会构建失败；请在 x86 机器上构建（任务镜像本身也是 x86_64）。" >&2
fi

split_ref() {
    # <ref> -> 依次输出 registry、name、tag
    local ref="$1" registry name_tag name tag
    if [[ "${ref}" != */*/* || "${ref##*/}" != *:* ]]; then
        echo "[sidecar] ERROR: 镜像引用必须形如 <registry>/<name>:<tag>：${ref}" >&2
        return 1
    fi
    registry="${ref%/*}"
    name_tag="${ref##*/}"
    name="${name_tag%%:*}"
    tag="${name_tag##*:}"
    printf '%s\n%s\n%s\n' "${registry}" "${name}" "${tag}"
}

parse_ref() {
    # 把 split_ref 的三行结果装进全局数组 REF_PARTS，失败即退出
    local ref="$1"
    REF_PARTS=()
    mapfile -t REF_PARTS < <(split_ref "${ref}")
    if [[ "${#REF_PARTS[@]}" -ne 3 ]]; then
        echo "[sidecar] ERROR: 无法解析镜像引用 ${ref}" >&2
        return 1
    fi
}

build_claude_code() {
    local ref="${CLAUDE_TOOL_IMAGE:?需要 CLAUDE_TOOL_IMAGE}"
    parse_ref "${ref}"
    local registry="${REF_PARTS[0]}" name="${REF_PARTS[1]}" tag="${REF_PARTS[2]}"
    echo "[sidecar] claude_code -> ${ref}"
    local args=(--registry "${registry}")
    [[ -n "${NPM_REGISTRY:-}" ]] && args+=(--npm-registry "${NPM_REGISTRY}")
    [[ -n "${CLAUDE_TOOL_VERSION:-}" ]] && args+=(--tool-version "${CLAUDE_TOOL_VERSION}")
    TOOL_IMAGE="${name}" TOOL_TAG="${tag}" \
        bash "${UNI_AGENT_ROOT}/examples/claude_code_swe_task/build_tool.sh" "${args[@]}"
    docker pull "${ref}"
    echo "[sidecar] OK: ${ref}"
}

build_hermes() {
    local ref="${HERMES_TOOL_IMAGE:?需要 HERMES_TOOL_IMAGE}"
    parse_ref "${ref}"
    local registry="${REF_PARTS[0]}" name="${REF_PARTS[1]}" tag="${REF_PARTS[2]}"
    echo "[sidecar] hermes -> ${ref}（hermes-agent pin ${HERMES_COMMIT:-5eb99eb2844b22ebb723711b8e6a0bbb80bb5f04}）"
    local args=(--registry "${registry}")
    [[ -n "${PIP_INDEX_URL:-}" ]] && args+=(--pip-index "${PIP_INDEX_URL}")
    [[ -n "${HERMES_COMMIT:-}" ]] && args+=(--hermes-commit "${HERMES_COMMIT}")
    TOOL_IMAGE="${name}" TOOL_TAG="${tag}" \
        bash "${UNI_AGENT_ROOT}/examples/blackbox_recipes/hermes_swe_task/build_tool.sh" "${args[@]}"
    docker pull "${ref}"
    echo "[sidecar] OK: ${ref}"
}

case "${ONLY}" in
    claude_code) build_claude_code ;;
    hermes) build_hermes ;;
    all) build_claude_code; build_hermes ;;
    *) echo "[sidecar] ERROR: --only 只能是 claude_code / hermes / all，当前 ${ONLY}" >&2; exit 2 ;;
esac

echo "[sidecar] 完成。提醒：sidecar 挂载依赖 daemon 的 containerd image store（见 00_preflight.sh）。"

#!/usr/bin/env bash
# Sandbox 网络封锁：专用 docker bridge + 出口白名单。
#
# 为什么需要
# ----------
# uni-agent 的 DockerSandbox 从不传 --network（uni_agent/sandbox/docker.py:124-158），
# 容器默认落在 docker 的 default bridge 上：**完整外网**。对 SWE 类任务这意味着
#   - `git remote add origin ... && git fetch` 直接拿到上游的修复提交（base_commit 在
#     git log 里可见，repo 名从代码里就能看出来）；
#   - curl GitHub API 拿 PR diff、pip install 一个已含修复的新版本、或者搜索；
#   - 访问宿主机上 Ray 的 GCS(6379) / dashboard(8265)，进而向集群提交任意 job。
# 这些都是「拿答案」或「改 reward」的直通车。
#
# 为什么不能 --network none
# ------------------------
# Docker provider 不支持 reverse tunnel（sandbox_kwargs.proxy_port 会被 uni-agent 直接
# 报错），容器必须能**直连** Gateway。所以做法是：专用网段 + 只放行 Gateway 主机。
#
# Gateway 端口无法预知
# --------------------
# gateway actor 用 run_uvicorn(app, None, addr) 起服务，端口是随机分配的，
# GatewayActorConfig 也没有端口字段。所以白名单的粒度是**主机**而不是 host:port。
# 代价是 Gateway 所在节点上的其它服务也一并放行了——因此必须显式 DROP 掉集群服务端口
# （见 SANDBOX_EGRESS_DENY_PORTS）。这是本方案最主要的残留风险，见 README。
#
# 两条链都要挂
# ------------
# 容器 -> 其它主机 / 外网 走 FORWARD -> DOCKER-USER；
# 容器 -> **本机**（bridge IP）走 INPUT，**绕过** DOCKER-USER。只挂 DOCKER-USER 会漏。
#
# 用法（每台跑 sandbox 的节点，root）：
#   set -a; . env/cluster.env; set +a
#   bash scripts/setup_sandbox_network.sh            # 建网 + 装规则（幂等）
#   bash scripts/setup_sandbox_network.sh --check    # 只读校验
#   bash scripts/setup_sandbox_network.sh --remove   # 回滚

set -euo pipefail

NETWORK="${SANDBOX_NETWORK:-ua-rl-isolated}"
SUBNET="${SANDBOX_NETWORK_SUBNET:-172.31.0.0/16}"
CHAIN="UA-RL-EGRESS"

# 允许出站的目标主机：跑 Gateway actor 的节点。默认只有本节点；多节点时把所有节点 IP
# 都列上（Gateway actor 可能落在任意节点）。
ALLOW_HOSTS="${SANDBOX_EGRESS_ALLOW_HOSTS:-${UNI_AGENT_GATEWAY_BIND_ADDRESS:-}}"

# 在 ALLOW_HOSTS 上也必须 DROP 的端口：Ray GCS / dashboard / metrics / docker API。
# 放行 Gateway 主机全端口是迫不得已（端口随机），但这些端口一旦放行，容器里的 agent
# 就能向集群提交 job（6379/8265），或者直接拿到 Docker API 逃逸（2375/2376）。
DENY_PORTS="${SANDBOX_EGRESS_DENY_PORTS:-6379 8265 8076 3000 2375 2376 8080}"

MODE="apply"
case "${1:-}" in
    --check) MODE="check" ;;
    --remove) MODE="remove" ;;
    --apply|"") MODE="apply" ;;
    *) echo "[net] ERROR: 未知参数 ${1}（可用 --apply / --check / --remove）" >&2; exit 2 ;;
esac

die() { echo "[net] ERROR: $*" >&2; exit 1; }
info() { echo "[net] $*"; }

[[ "${MODE}" == "check" ]] || [[ $EUID -eq 0 ]] || die "需要 root（写 iptables / 建 docker 网络）"

command -v docker >/dev/null 2>&1 || die "找不到 docker"
if ! command -v iptables >/dev/null 2>&1; then
    die "找不到 iptables：本方案依赖 DOCKER-USER / INPUT 链做出口白名单"
fi

# ---------------------------------------------------------------- 回滚
if [[ "${MODE}" == "remove" ]]; then
    # 循环删，直到没有匹配的钩子：旧实现只删一条（-D），跨网段漂移后残留钩子会留着，
    # 而且 `-X` 因为链还被引用而失败，脚本却仍然打印「已回滚」。
    for parent in DOCKER-USER INPUT; do
        while iptables -D "${parent}" -s "${SUBNET}" -j "${CHAIN}" 2>/dev/null; do :; done
    done
    iptables -F "${CHAIN}" 2>/dev/null || true
    iptables -X "${CHAIN}" 2>/dev/null || true
    if iptables -S "${CHAIN}" >/dev/null 2>&1; then
        echo "[net] WARN 链 ${CHAIN} 仍然存在（可能还有别的父链钩子引用它）" >&2
    fi
    docker network rm "${NETWORK}" >/dev/null 2>&1 || true
    info "已回滚：链 ${CHAIN} 与网络 ${NETWORK}"
    exit 0
fi

# ---------------------------------------------------------------- 校验（只读）
if [[ "${MODE}" == "check" ]]; then
    [[ $EUID -eq 0 ]] || die "--check 也要 root（iptables -S/-C 需要特权）"
    [[ -n "${ALLOW_HOSTS}" ]] || die "--check 需要 ALLOW_HOSTS（SANDBOX_EGRESS_ALLOW_HOSTS 或 UNI_AGENT_GATEWAY_BIND_ADDRESS）——否则无法验证放行/拒绝规则"
    rc=0
    if docker network inspect "${NETWORK}" >/dev/null 2>&1; then
        actual="$(docker network inspect -f '{{range .IPAM.Config}}{{.Subnet}}{{end}}' "${NETWORK}" 2>/dev/null || true)"
        if [[ "${actual}" == "${SUBNET}" ]]; then
            info "OK  网络 ${NETWORK} 存在且网段=${SUBNET}"
        else
            echo "[net] FAIL 网络 ${NETWORK} 网段是 ${actual:-<none>}，期望 ${SUBNET}" >&2; rc=1
        fi
        icc="$(docker network inspect -f '{{index .Options "com.docker.network.bridge.enable_icc"}}' "${NETWORK}" 2>/dev/null || true)"
        if [[ "${icc}" == "false" ]]; then
            info "OK  网络 ${NETWORK} 已关闭 inter-container communication"
        else
            echo "[net] FAIL 网络 ${NETWORK} 的 enable_icc=${icc:-<unset>}：同一 bridge 上的 64 个沙箱互相可达（docker network rm ${NETWORK} 后重跑）" >&2; rc=1
        fi
    else
        echo "[net] FAIL 网络 ${NETWORK} 不存在（先跑 setup_sandbox_network.sh）" >&2; rc=1
    fi
    for parent in DOCKER-USER INPUT; do
        if iptables -C "${parent}" -s "${SUBNET}" -j "${CHAIN}" 2>/dev/null; then
            info "OK  ${parent} -> ${CHAIN} 已挂"
        else
            echo "[net] FAIL ${parent} 未挂 ${CHAIN}（${parent} 漏挂会让容器绕过白名单）" >&2; rc=1
        fi
    done
    if iptables -S "${CHAIN}" >/dev/null 2>&1; then
        rules="$(iptables -S "${CHAIN}")"
        rule_count="$(grep -c '^-A ' <<<"${rules}" || true)"
        info "OK  链 ${CHAIN} 有 ${rule_count} 条规则"
        # 兜底 DROP 必须是链尾：ACCEPT 排在 DROP 之后 = 放行多余流量（旧 --check 只 grep
        # 「链里有没有 DROP」，DROP 被挤到中间也照样通过）。
        if ! tail -n 1 <<<"${rules}" | grep -qE -- "-j DROP$"; then
            echo "[net] FAIL 链 ${CHAIN} 的最后一条不是兜底 DROP（顺序不对会让 ACCEPT 覆盖掉 DROP）" >&2; rc=1
        fi
        if ! grep -q -- "-m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT" <<<"${rules}"; then
            echo "[net] FAIL 链 ${CHAIN} 缺少 conntrack 回包放行" >&2; rc=1
        fi
        for host in ${ALLOW_HOSTS}; do
            if ! grep -qE -- "-d ${host}(/32)? .*-j ACCEPT$" <<<"${rules}"; then
                echo "[net] FAIL 链 ${CHAIN} 未放行 Gateway 主机 ${host}" >&2; rc=1
            fi
            for port in ${DENY_PORTS}; do
                if ! grep -qE -- "-d ${host}(/32)? .*--dport ${port} -j DROP" <<<"${rules}"; then
                    echo "[net] FAIL 链 ${CHAIN} 未在 ${host} 上 DROP 端口 ${port}" >&2; rc=1
                fi
            done
        done
    else
        echo "[net] FAIL 链 ${CHAIN} 不存在" >&2; rc=1
    fi
    exit "${rc}"
fi

# ---------------------------------------------------------------- 建网
if docker network inspect "${NETWORK}" >/dev/null 2>&1; then
    actual="$(docker network inspect -f '{{range .IPAM.Config}}{{.Subnet}}{{end}}' "${NETWORK}" 2>/dev/null || true)"
    if [[ "${actual}" != "${SUBNET}" ]]; then
        die "网络 ${NETWORK} 已存在但网段是 ${actual:-<none>}，与 SANDBOX_NETWORK_SUBNET=${SUBNET} 不符；先 --remove 再重建"
    fi
    info "网络 ${NETWORK} 已存在（${SUBNET}）"
else
    # 不加 --ipv6：容器拿不到 IPv6 路由，否则可能绕过 IPv4 白名单。
    # enable_icc=false：同一 bridge 上 64 个沙箱互相可达，能摸到彼此的 /testbed 和正在跑的
    # clean-room 评测容器。Gateway 在宿主机上（不是容器），不受影响。
    docker network create --driver bridge --subnet "${SUBNET}" \
        --opt com.docker.network.bridge.enable_icc=false "${NETWORK}" >/dev/null
    info "已建网络 ${NETWORK}（${SUBNET}，icc=false）"
fi

[[ -n "${ALLOW_HOSTS}" ]] || die "SANDBOX_EGRESS_ALLOW_HOSTS / UNI_AGENT_GATEWAY_BIND_ADDRESS 都未设置：不知道该放行哪台 Gateway 主机"

# ---------------------------------------------------------------- 装规则
# 先校验输入。旧实现在 `set -e` 下把 `iptables -A` 写在循环里：一个逗号分隔的 ALLOW_HOSTS
# 或非数字端口会让脚本中途 abort，链已经被 `-F` 清空、钩子却还挂着 —— 容器得到完整外网。
for host in ${ALLOW_HOSTS}; do
    [[ "${host}" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] \
        || die "ALLOW_HOSTS 里的 ${host} 不是 IPv4 字面量（要空格分隔的 IP，不是逗号分隔或主机名）"
done
for port in ${DENY_PORTS}; do
    [[ "${port}" =~ ^[0-9]{1,5}$ ]] && (( port >= 1 && port <= 65535 )) \
        || die "DENY_PORTS 里的 ${port} 不是合法端口"
done

iptables -N "${CHAIN}" 2>/dev/null || true
# 兜底 DROP **先装**：这是 fail-closed 的关键。旧顺序是 `-F` 后逐条 `-A`，最后才挂父链钩子；
# 重跑时钩子还在、链却已被清空，中途 iptables 失败就只剩前面几条（没有兜底 DROP）。
# 现在先 -I 1 装上兜底 DROP，再把其余规则逐条 -I 1 插到它前面 —— 任何时刻链上都至少有一条
# 兜底 DROP。插错顺序也不会 fail-open，顶多是 Gateway 也够不到（preflight 立刻报）。
iptables -I "${CHAIN}" 1 -j DROP

# 下面按**反序**插入（每次 -I 1），最终顺序是：
#   1. conntrack RELATED,ESTABLISHED ACCEPT
#   2. Gateway 主机上的 DENY_PORTS DROP
#   3. Gateway 主机 ACCEPT（端口随机，无法收窄到 host:port）
#   4. 兜底 DROP（外网、DNS、其它节点一切）
for host in ${ALLOW_HOSTS}; do
    iptables -I "${CHAIN}" 1 -d "${host}" -p tcp -j ACCEPT
done
for host in ${ALLOW_HOSTS}; do
    for port in ${DENY_PORTS}; do
        iptables -I "${CHAIN}" 1 -d "${host}" -p tcp --dport "${port}" -j DROP
    done
done
iptables -I "${CHAIN}" 1 -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT

# 挂到两条父链。INPUT 漏挂 = 容器可以直连本机所有服务。
for parent in DOCKER-USER INPUT; do
    if ! iptables -C "${parent}" -s "${SUBNET}" -j "${CHAIN}" 2>/dev/null; then
        iptables -I "${parent}" 1 -s "${SUBNET}" -j "${CHAIN}"
        info "已挂 ${parent} -> ${CHAIN}"
    else
        info "${parent} -> ${CHAIN} 已存在"
    fi
done

info "OK  网络=${NETWORK} 网段=${SUBNET}"
info "OK  放行主机=${ALLOW_HOSTS}"
info "OK  在放行主机上 DROP 端口=${DENY_PORTS}"
info "其余出站（含 DNS 与外网）全部 DROP"
info "注意：规则不持久化，节点重启后需重跑本脚本；docker 重启不会清 DOCKER-USER，但会清自定义网络"

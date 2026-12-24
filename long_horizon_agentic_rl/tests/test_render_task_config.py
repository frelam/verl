"""run_args 安全门禁的反例测试。

每一组都对应一个**具体**的绕过方式，不是「看起来危险」的清单。
"""

import importlib.util
import os
import sys
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "render_task_config.py"
SPEC = importlib.util.spec_from_file_location("render_task_config", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules["render_task_config"] = MODULE
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

NETWORK = "ua-rl-isolated"


def _blocked(run_args, host_paths=()):
    try:
        MODULE._validate_run_args("t", run_args, list(host_paths), NETWORK)
    except MODULE.ConfigError:
        return True
    return False


# ---------------------------------------------------------------- --network 的值


def test_network_must_be_present():
    assert _blocked(["--pids-limit", "4096"])


def test_network_value_must_equal_the_isolated_network():
    # 只检查 --network「在不在」是不够的：bridge / default 会让容器落在 docker default
    # bridge（172.17.0.0/16），而 setup_sandbox_network.sh 只对隔离网段挂钩子——
    # 那个容器完全在防火墙之外，有完整外网。
    for value in ("bridge", "default", "host", "none", "container:helper", "", "ua-rl-isolated2"):
        assert _blocked(["--network", value]), value
        assert _blocked([f"--network={value}"]), value


def test_network_without_a_value_is_rejected():
    assert _blocked(["--network"])


def test_the_configured_network_is_accepted():
    assert not _blocked(["--network", NETWORK])
    assert not _blocked([f"--network={NETWORK}"])
    assert not _blocked(["--network", NETWORK, "--pids-limit", "4096"])


# ---------------------------------------------------------------- 挂载 / 逃逸


def test_glued_short_volume_flag_is_rejected():
    # docker 用 pflag，也接受 -fVALUE。旧实现只按 `=` / 空白切分，于是 `-v/etc:/host-etc`
    # 整个被当成 flag 名，不在 FORBIDDEN_FLAGS 里 —— 一个 token 就能把宿主 /etc 挂进容器。
    for token in ("-v/etc:/host-etc", "-v/tmp/x:/d", "-v/shared/data:/d", "-v"):
        assert _blocked(["--network", NETWORK, token]), token


def test_volumes_from_and_link_are_rejected():
    # --volumes-from 挂的是**别的容器的全部卷**，而且 token 里根本不出现路径，
    # 宿主路径子串检查也抓不到。
    assert _blocked(["--network", NETWORK, "--volumes-from", "helper"])
    assert _blocked(["--network", NETWORK, "--volumes-from=helper"])
    assert _blocked(["--network", NETWORK, "--link", "helper"])


def test_forbidden_flags_are_rejected():
    for flag in ("--privileged", "--device", "--pid", "--ipc", "--userns", "--uts", "--cgroupns"):
        assert _blocked(["--network", NETWORK, flag, "host"]), flag
    assert _blocked(["--network", NETWORK, "--volume", "/a:/b"])
    assert _blocked(["--network", NETWORK, "--mount", "type=bind,src=/a,dst=/b"])


def test_cap_add_allowlist():
    assert _blocked(["--network", NETWORK, "--cap-add", "SYS_ADMIN"])
    assert _blocked(["--network", NETWORK, "--cap-add", "ALL"])
    # 旧 _iter_flag_values 对 `--flag value` 会多吐一个 (flag, "")，让这一条恒失败。
    assert not _blocked(["--network", NETWORK, "--cap-add", "CHOWN"])


def test_security_opt_and_docker_socket():
    assert _blocked(["--network", NETWORK, "--security-opt", "seccomp=unconfined"])
    assert _blocked(["--network", NETWORK, "--security-opt", "apparmor=unconfined"])
    assert _blocked(["--network", NETWORK, "-v", "/var/run/docker.sock:/var/run/docker.sock"])


def test_host_path_reference_is_rejected():
    assert _blocked(["--network", NETWORK, "--env", "DATA_DIR=/opt/huawei/data"], ["/opt/huawei/data"])


# ---------------------------------------------------------------- 解析器本身


def test_iter_flag_values_yields_one_pair_per_flag():
    assert MODULE._iter_flag_values(["--network", "n", "--pids-limit", "4096"]) == [
        ("--network", "n"),
        ("--pids-limit", "4096"),
    ]
    assert MODULE._iter_flag_values(["--network=n", "--privileged"]) == [
        ("--network", "n"),
        ("--privileged", ""),
    ]
    assert MODULE._iter_flag_values(["--network"]) == [("--network", "")]


# ---------------------------------------------------------------- 真实模板


_PLACEHOLDER_VALUES = {
    "AGENT_RUN_TIMEOUT": "5400",
    "AUTO_COMPACT_WINDOW": "240000",
    "CLAUDE_TOOL_IMAGE": "reg/cc:1",
    "HERMES_TOOL_IMAGE": "reg/hm:1",
    "MAX_CONTEXT_TOKENS": "240000",
    "MAX_TOKENS_PER_TURN": "8192",
    "MAX_TURNS": "100",
    "R2E_GYM_IMAGE_PREFIX": "reg/r2e",
    "REGISTRY": "reg",
    "SANDBOX_CPUS": "8",
    "SANDBOX_MEMORY": "16g",
    "SANDBOX_NETWORK": NETWORK,
    "SANDBOX_NOFILE": "8192",
    "SANDBOX_PIDS_LIMIT": "4096",
    "SWE_BENCH_IMAGE_PREFIX": "reg/sb",
    "SWE_BENCH_PRO_IMAGE_PREFIX": "reg/sbp",
    "SWE_REBENCH_IMAGE_PREFIX": "reg/sr",
}


_HOST_PATH_VALUES = {
    "DATA_DIR": "/opt/huawei/dataset/lhy/agentic_long_rl/data",
    "RUNTIME_DIR": "/opt/huawei/dataset/lhy/agentic_long_rl/runtime",
    "INFRA_ROOT": "/opt/huawei/dataset/lhy/verl/long_horizon_agentic_rl",
    "UNI_AGENT_ROOT": "/opt/huawei/dataset/lhy/uni-agent",
}


def test_shipped_templates_render_and_pass_static_validation():
    import yaml

    saved = {key: os.environ.get(key) for key in _PLACEHOLDER_VALUES}
    os.environ.update(_PLACEHOLDER_VALUES)
    os.environ.update(_HOST_PATH_VALUES)
    try:
        for name in ("task_config_claude_code_docker.yaml", "task_config_hermes_docker.yaml"):
            text = (Path(__file__).parents[1] / "configs" / name).read_text(encoding="utf-8")
            entries = yaml.load(MODULE.render_text(text), Loader=MODULE._yaml_loader())
            MODULE.static_validate(entries)
            for entry in entries:
                joined = " ".join(entry["sandbox"]["sandbox_kwargs"]["run_args"])
                assert f"--network {NETWORK}" in joined or f"--network={NETWORK}" in joined, entry["name"]
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_missing_host_path_env_fails_closed():
    # 未导出宿主路径变量时，守卫会静默失效（`if host_path and ...` 恒 false）——必须报错。
    saved = {key: os.environ.pop(key, None) for key in _HOST_PATH_VALUES}
    try:
        try:
            MODULE.static_validate([], host_paths=None)
        except MODULE.ConfigError as exc:
            assert "宿主路径" in str(exc) or "HOST_PATH" in str(exc)
        else:
            raise AssertionError("宿主路径环境变量缺失时必须报错")
    finally:
        for key, value in saved.items():
            if value is not None:
                os.environ[key] = value


def test_expected_network_requires_the_env_var():
    saved = os.environ.pop("SANDBOX_NETWORK", None)
    try:
        try:
            MODULE._expected_network()
        except MODULE.ConfigError:
            pass
        else:
            raise AssertionError("SANDBOX_NETWORK 缺失时必须报错，而不是放行")
    finally:
        if saved is not None:
            os.environ["SANDBOX_NETWORK"] = saved


def test_claude_code_requires_explicit_compaction_and_subagent_disables():
    good = {
        "name": "claude_code",
        "enable_web_tools": False,
        "enable_subagents": False,
        "extra_env": {
            "DISABLE_AUTO_COMPACT": "1",
            "DISABLE_COMPACT": "1",
            "CLAUDE_CODE_DISABLE_EXPLORE_PLAN_AGENTS": "1",
            "CLAUDE_CODE_FORK_SUBAGENT": "0",
            "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "0",
            "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS": "1",
        },
    }
    MODULE._validate_agent_permissions("ok", good)
    for key in (
        "DISABLE_AUTO_COMPACT",
        "DISABLE_COMPACT",
        "CLAUDE_CODE_DISABLE_EXPLORE_PLAN_AGENTS",
        "CLAUDE_CODE_FORK_SUBAGENT",
        "CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS",
        "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS",
    ):
        bad = {**good, "extra_env": {k: v for k, v in good["extra_env"].items() if k != key}}
        try:
            MODULE._validate_agent_permissions("bad", bad)
        except MODULE.ConfigError:
            pass
        else:
            raise AssertionError(f"missing {key} must fail closed")
    bad_subagents = {**good, "enable_subagents": True}
    try:
        MODULE._validate_agent_permissions("bad", bad_subagents)
    except MODULE.ConfigError:
        pass
    else:
        raise AssertionError("enable_subagents=true must fail closed")

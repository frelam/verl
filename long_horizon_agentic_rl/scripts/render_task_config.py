#!/usr/bin/env python3
"""渲染并校验 uni-agent task config（Docker provider + 黑盒 harness）。

为什么需要这一步：
  - task config 里的镜像、轮数预算、超时都要按集群参数化，而 YAML 不支持环境变量；
  - task config 由执行 ray_task 的节点按路径读取，渲染产物必须落在共享存储；
  - TaskConfig / AgentConfig / SandboxConfig 都是 extra="forbid"，DockerSandbox 只接受
    自己的构造参数，写错字段会在 rollout 时才炸 —— 这里提前拦住。

用法：
  python scripts/render_task_config.py \
      --template configs/task_config_claude_code_docker.yaml \
      --out "$RUNTIME_DIR/configs/task_config_claude_code_docker.yaml"

占位符（__XXX__）取值来自环境变量（env/cluster.env）；缺失即报错。
"""

from __future__ import annotations

import argparse
import os
import re
import string
import sys
from pathlib import Path
from typing import Any

PLACEHOLDER_RE = re.compile(r"__([A-Z0-9_]+)__")

# 允许的占位符（值取同名环境变量）。白名单而不是「任意环境变量」，这样模板里写错占位符
# 会在渲染阶段就报错，而不是悄悄替换成空串。
KNOWN_PLACEHOLDERS = {
    "CLAUDE_TOOL_IMAGE",
    "HERMES_TOOL_IMAGE",
    "SWE_REBENCH_IMAGE_PREFIX",
    "SWE_BENCH_IMAGE_PREFIX",
    "SWE_BENCH_PRO_IMAGE_PREFIX",
    "R2E_GYM_IMAGE_PREFIX",
    "REGISTRY",
    "MAX_TURNS",
    "AGENT_RUN_TIMEOUT",
    "MAX_CONTEXT_TOKENS",
    "AUTO_COMPACT_WINDOW",
    "MAX_TOKENS_PER_TURN",
}

# DockerSandbox.__init__ 接受的参数（uni_agent/sandbox/docker.py）
DOCKER_SANDBOX_KWARGS = {
    "docker_binary",
    "container_name",
    "run_args",
    "pull_policy",
    "pull_timeout",
    "start_timeout",
}

# TaskConfig 基类字段 + 各 task 子类新增字段
TASK_BASE_KEYS = {"name", "sandbox", "agent", "prompt", "prompt_template", "metadata"}
TASK_EXTRA_KEYS = {
    "swe_bench": {"run_oracle_solution", "eval_timeout"},
    "swe_rebench": {"run_oracle_solution", "eval_timeout"},
    "swe_bench_pro": {"run_oracle_solution", "eval_timeout"},
    "swe_bench_multilingual": {"run_oracle_solution", "eval_timeout"},
    "r2e_gym": {"run_oracle_solution", "setup_timeout", "eval_timeout"},
    "terminal_bench": {"run_oracle_solution"},
}

# 各 task 的 prompt_template 允许引用的 metadata 字段（来自各自 preprocess.py）
TEMPLATE_FIELDS = {
    "swe_bench": {"problem_statement"},
    "swe_rebench": {"problem_statement"},
    "swe_bench_pro": {"problem_statement"},
    "swe_bench_multilingual": {"problem_statement"},
    "r2e_gym": {"problem_statement"},
    "terminal_bench": set(),
}

AGENT_MESSAGE_LIMITS = {
    # claude_code: 至多一条 system + 一条 user（agents/claude_code/agent.py）
    "claude_code": {"max_messages": 2, "max_user": 1, "max_system": 1},
    # hermes: 至多 2 条（system?, user），且必须恰好一条 user（agents/hermes/agent.py）
    "hermes": {"max_messages": 2, "max_user": 1, "max_system": 1},
}


class ConfigError(RuntimeError):
    pass


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(f"环境变量 {name} 未设置（task config 需要它）")
    return value


def render_text(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in KNOWN_PLACEHOLDERS:
            raise ConfigError(
                f"模板里出现未知占位符 __{key}__；可用: {sorted(KNOWN_PLACEHOLDERS)}"
            )
        return _require_env(key)

    rendered = PLACEHOLDER_RE.sub(repl, text)
    leftover = PLACEHOLDER_RE.findall(rendered)
    if leftover:
        raise ConfigError(f"仍有未替换的占位符: {sorted(set(leftover))}")
    return rendered


def _referenced_fields(prompt_template: list[dict[str, Any]]) -> set[str]:
    formatter = string.Formatter()
    fields: set[str] = set()
    for message in prompt_template:
        content = message.get("content")
        if not isinstance(content, str):
            raise ConfigError("prompt_template 的 content 必须是字符串")
        for _literal, field_name, _spec, _conv in formatter.parse(content):
            if field_name is None:
                continue
            if not field_name.isidentifier():
                raise ConfigError(f"prompt_template 只能引用 metadata 的直接字段: {field_name!r}")
            fields.add(field_name)
    return fields


def static_validate(entries: list[dict[str, Any]]) -> None:
    names: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("name"):
            raise ConfigError(f"每个条目必须是带 name 的 mapping: {entry!r}")
        name = str(entry["name"])
        if name in names:
            raise ConfigError(f"重复的 task name: {name}")
        names.add(name)

        unknown = set(entry) - TASK_BASE_KEYS - TASK_EXTRA_KEYS.get(name, set())
        if unknown:
            raise ConfigError(f"[{name}] 出现 TaskConfig 不认识的字段: {sorted(unknown)}（extra=forbid）")

        sandbox = entry.get("sandbox") or {}
        if sandbox.get("provider") != "docker":
            raise ConfigError(f"[{name}] 本方案固定使用 docker provider，当前为 {sandbox.get('provider')!r}")

        kwargs = sandbox.get("sandbox_kwargs") or {}
        if "proxy_port" in kwargs:
            raise ConfigError(
                f"[{name}] Docker provider 不支持 reverse tunnel，禁止 sandbox_kwargs.proxy_port；"
                "容器必须能直连 Gateway（UNI_AGENT_GATEWAY_BIND_ADDRESS）"
            )
        bad_kwargs = set(kwargs) - DOCKER_SANDBOX_KWARGS
        if bad_kwargs:
            raise ConfigError(
                f"[{name}] sandbox_kwargs 含 DockerSandbox 不接受的参数 {sorted(bad_kwargs)}；"
                f"可用: {sorted(DOCKER_SANDBOX_KWARGS)}（openyuanrong 的 env/add_to_path 不能搬过来）"
            )

        for mount in sandbox.get("image_mounts") or []:
            mount_path = mount.get("mount_path", "")
            if not mount_path.startswith("/") or mount_path == "/":
                raise ConfigError(f"[{name}] image_mounts.mount_path 必须是绝对非根路径: {mount_path!r}")
            if not mount.get("image"):
                raise ConfigError(f"[{name}] image_mounts.image 不能为空")

        for rule in sandbox.get("image_map") or []:
            src, dst = rule.get("from"), rule.get("to")
            if not src or not dst:
                raise ConfigError(f"[{name}] image_map 规则需要 from/to: {rule!r}")
            if src.count("**") > 1 or dst.count("**") > 1:
                raise ConfigError(f"[{name}] image_map 的 from/to 至多一个 '**': {rule!r}")
            if "**" in dst and "**" not in src:
                raise ConfigError(f"[{name}] image_map 的 to 有 '**' 但 from 没有: {rule!r}")

        agent = entry.get("agent") or {}
        agent_name = agent.get("name")
        limits = AGENT_MESSAGE_LIMITS.get(agent_name)
        if limits is None:
            raise ConfigError(f"[{name}] agent.name 必须是 claude_code 或 hermes，当前 {agent_name!r}")

        template = entry.get("prompt_template")
        if template is not None:
            if name == "terminal_bench":
                raise ConfigError("[terminal_bench] 不要写 prompt_template（会覆盖数据集自带的 system+user）")
            if len(template) > limits["max_messages"]:
                raise ConfigError(f"[{name}] {agent_name} 至多 {limits['max_messages']} 条模板消息")
            users = sum(1 for m in template if m.get("role") == "user")
            systems = sum(1 for m in template if m.get("role") == "system")
            if users != limits["max_user"]:
                raise ConfigError(f"[{name}] {agent_name} 需要恰好 {limits['max_user']} 条 user 模板消息")
            if systems > limits["max_system"]:
                raise ConfigError(f"[{name}] {agent_name} 至多 {limits['max_system']} 条 system 模板消息")
            fields = _referenced_fields(template)
            allowed = TEMPLATE_FIELDS.get(name, set())
            if not fields <= allowed:
                raise ConfigError(
                    f"[{name}] prompt_template 引用了数据集 metadata 里没有的字段 "
                    f"{sorted(fields - allowed)}；可用: {sorted(allowed)}"
                )

        if agent_name == "hermes":
            run_timeout = agent.get("run_timeout")
            if not isinstance(run_timeout, (int, float)) or run_timeout <= 600:
                raise ConfigError(f"[{name}] hermes 的 run_timeout 必须 > 600（留给 runner 收尾）")


def _synthetic_sample(name: str, fields: set[str]) -> dict[str, Any]:
    """构造一个最小 sample Task Config，模拟 parquet 行与 YAML 默认值的合并结果。

    run_task 的真实路径是：sample（带 sandbox.image / metadata / prompt）deep-merge 到
    YAML 默认值上，再交给 task 的 config_model。image_map 的校验要求合并后已有 image，
    所以不能只校验 YAML 条目本身。
    """
    sample: dict[str, Any] = {
        "name": name,
        "sandbox": {"image": "placeholder/image:latest", "runtime_timeout": 7200},
        "metadata": {field: "placeholder" for field in fields},
        "prompt": [
            {"role": "system", "content": "placeholder system"},
            {"role": "user", "content": "placeholder user"},
        ],
    }
    if name == "terminal_bench":
        # Terminal-Bench 行的 prompt 来自数据集，metadata 里是大块 archive，这里不需要
        sample["prompt"] = [
            {"role": "system", "content": "placeholder system"},
            {"role": "user", "content": "placeholder user"},
        ]
    return sample


def pydantic_validate(entries: list[dict[str, Any]], uni_agent_root: str | None) -> list[str]:
    """用 uni-agent 自己的 resolver + pydantic 模型按运行时合并路径校验一遍。"""
    if uni_agent_root:
        sys.path.insert(0, uni_agent_root)
    try:
        from uni_agent.tasks.config import TaskConfigResolver
        from uni_agent.tasks.registry import get_task_cls
    except Exception as exc:  # noqa: BLE001 - 预检阶段允许降级
        return [f"跳过 pydantic 校验（无法 import uni_agent: {exc}）"]

    notes: list[str] = []
    for entry in entries:
        name = str(entry["name"])
        template = entry.get("prompt_template")
        fields = _referenced_fields(template) if template is not None else set()
        resolver = TaskConfigResolver(defaults_by_name={name: entry})
        resolved = resolver.resolve(_synthetic_sample(name, fields))
        try:
            get_task_cls(name).config_model(**resolved)
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(f"[{name}] pydantic 校验失败: {exc}") from exc
        notes.append(f"{name}: pydantic OK（按 runtime merge 路径）")
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", required=True, help="模板 YAML 路径")
    parser.add_argument("--out", required=True, help="渲染产物路径（必须在共享存储上）")
    parser.add_argument("--uni-agent-root", default=os.environ.get("UNI_AGENT_ROOT", ""))
    parser.add_argument("--no-validate", action="store_true", help="只渲染，不做校验")
    args = parser.parse_args()

    import yaml

    template_path = Path(args.template)
    rendered_text = render_text(template_path.read_text(encoding="utf-8"))
    entries = yaml.safe_load(rendered_text)
    entries = entries if isinstance(entries, list) else [entries]

    notes: list[str] = []
    if not args.no_validate:
        static_validate(entries)
        notes = pydantic_validate(entries, args.uni_agent_root or None)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered_text, encoding="utf-8")

    print(f"[render] wrote {out_path}")
    for entry in entries:
        agent = entry.get("agent") or {}
        sandbox = entry.get("sandbox") or {}
        budget = agent.get("max_turns", agent.get("max_iterations"))
        print(
            f"[render] {entry['name']}: provider={sandbox.get('provider')} agent={agent.get('name')} "
            f"turns={budget} mounts={[m.get('mount_path') for m in sandbox.get('image_mounts') or []]}"
        )
    for note in notes:
        print(f"[render] {note}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ConfigError as error:
        print(f"[render] ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)

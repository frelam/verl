#!/usr/bin/env python3
"""S1-b 数据处理：raw -> uni-agent parquet（train / 同分布 val / 外部 eval）+ 报告 + 镜像清单。

验证设计（关键）：
  * **在线 val 必须与训练同分布**：从每个训练来源里按 repo 分层留出，组内按难度（gold patch 改动行数）
    等距抽样，数量按训练配比分配 —— 这样 val 指标才反映模型在真实训练分布上的表现。
  * **外部基准（SWE-Bench Verified / Pro / Multilingual）分布不同**：只写进 eval_files.txt 做离线评测，
    并用于训练去污染；绝不混进在线 val，否则验证曲线会被分布偏移污染。
  * Terminal-Bench 只有 89 题且 2.0/2.1 同源，无法同时做训练与独立评测：它的 val 部分属于同分布 val。

处理步骤：构建 -> 行级校验 -> 去重 -> 训练 vs 外部基准去污染 -> Terminal-Bench 专项
（剔除 allow_internet=false、按行注入 agent.run_timeout）-> 同分布分层留出 -> 配比
（repeat 抬权重、max_share 确定性截断）-> 写盘 + 分布报告。

reward 不在这里做：各数据集 verifier 由 uni-agent task 在 sandbox 内执行。

用法：
  python scripts/01_prepare_data.py --recipe configs/data_recipe.yaml --out-dir "$DATA_DIR"
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import posixpath
import random
import re
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# uni-agent preprocess 的 builder 名 -> (模块, 函数)
HF_BUILDERS = {
    "r2e_gym": ("uni_agent.tasks.r2e_gym.preprocess", "build_r2e_gym_subset"),
    "swe_rebench": ("uni_agent.tasks.swe_rebench.preprocess", "build_swe_rebench"),
    "swe_bench": ("uni_agent.tasks.swe_bench.preprocess", "build_swe_bench_verified"),
    "swe_bench_pro": ("uni_agent.tasks.swe_bench_pro.preprocess", "build_swe_bench_pro"),
    "swe_bench_multilingual": ("uni_agent.tasks.swe_bench_multilingual.preprocess", "build_swe_bench_multilingual"),
}

# hermes 需要 run_timeout > 600（RUNNER_FINALIZATION_GRACE_SECONDS），留足余量取 900
MIN_TERMINAL_BENCH_RUN_TIMEOUT = 900.0

# 难度分桶（gold patch 改动行数），用于分布对比
DIFFICULTY_BUCKETS = ((0, 10), (10, 50), (50, 200), (200, 500), (500, 10**9))


class DataError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------
# OpenThoughts-Agent-v1-RL（Harbor 任务包）转换
# ------------------------------------------------------------------------------------

#: /root and /home are deliberately NOT defaults: replaying an entire home directory
#: carries user-site startup hooks and unrelated caches into the trusted test
#: container. When the instruction explicitly names a path there, inference narrows
#: it to that exact file/directory instead of the whole home.
_OPEN_THOUGHTS_DEFAULT_SOLUTION_PATHS = ("/app", "/workspace", "/srv", "/data")
_OPEN_THOUGHTS_PROMPT_FILES = ("instruction.md", "INSTRUCTION.md", "instruction.txt")
_OPEN_THOUGHTS_TESTS_DIRS = ("tests", "__TESTS")
_OPEN_THOUGHTS_SOLUTION_DIRS = ("solution", "__SOLUTION")
_OPEN_THOUGHTS_TEST_SCRIPTS = ("test.sh", "run_tests.sh", "run.sh")
_ABS_PATH_RE = re.compile(r"(?<![\w./:-])/(?:[A-Za-z0-9_.+-]+(?:/[A-Za-z0-9_.+-]+)*)")


def _first_existing(base: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = base / name
        if candidate.is_file():
            return candidate
    return None


def _first_existing_dir(base: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = base / name
        if candidate.is_dir():
            return candidate
    return None


def _read_task_toml(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python < 3.11
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataError(f"无法解析 {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DataError(f"{path}: task.toml 必须是 mapping")
    return data


def _task_toml_timeout(data: dict[str, Any], section: str, default: float) -> float:
    block = data.get(section)
    if isinstance(block, dict):
        for key in ("timeout_sec", "timeout_seconds", "timeout"):
            value = block.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                return float(value)
    return float(default)


def _dockerfile_workdir(text: str) -> str | None:
    current = "/"
    found = False
    for match in re.finditer(r"(?im)^\s*WORKDIR\s+([^\s#]+)", text):
        value = match.group(1).strip().strip("\"'")
        if not value:
            continue
        if value.startswith("/"):
            current = posixpath.normpath(value)
        else:
            current = posixpath.normpath(posixpath.join(current, value))
        found = True
    if not found or current in {"/", "/."} or not current.startswith("/"):
        return None
    return current


def _looks_like_file_path(path: str) -> bool:
    base = posixpath.basename(path)
    return "." in base and not base.startswith(".")


def _ot_root_for_path(
    norm: str,
    *,
    protected: list[str],
    paths_overlap: Any,
) -> tuple[str, str] | None:
    if not norm.startswith("/") or norm == "/":
        return None
    if any(paths_overlap(norm, prefix) for prefix in protected):
        return None
    if norm.startswith("/etc/"):
        if (
            paths_overlap(norm, "/etc/ld.so.preload")
            or paths_overlap(norm, "/etc/ld.so.conf")
            or paths_overlap(norm, "/etc/ld.so.conf.d")
        ):
            return None
        if posixpath.dirname(norm) == "/etc":
            kind = "file" if _looks_like_file_path(norm) or norm in {
                "/etc/hosts",
                "/etc/hostname",
                "/etc/resolv.conf",
                "/etc/fstab",
                "/etc/passwd",
                "/etc/group",
                "/etc/crontab",
            } else "dir"
            return norm, kind
        parent = posixpath.dirname(norm)
        if parent in {"/etc", "/"} or any(paths_overlap(parent, prefix) for prefix in protected):
            return None
        return (parent if _looks_like_file_path(norm) else norm), "dir"
    for base in ("/root", "/home"):
        if norm == base:
            return base, "dir"
        if norm.startswith(base + "/"):
            # Narrow to the exact path the task mentions, never the whole home tree.
            name = posixpath.basename(norm)
            hidden_file = name.startswith(".") and name not in {
                ".local", ".config", ".ssh", ".cache", ".venv", ".git", ".kube", ".npm",
            }
            return norm, ("file" if _looks_like_file_path(norm) or hidden_file else "dir")
    for base in (
        "/app",
        "/workspace",
        "/srv",
        "/data",
        "/mnt",
        "/tmp",
        "/var/tmp",
        "/var/log",
        "/var/www",
    ):
        if norm == base or norm.startswith(base + "/"):
            return base, "dir"
    if norm.startswith("/var/lib/"):
        parts = norm.split("/")
        if len(parts) >= 5:
            return "/".join(parts[:4]), "dir"
        return norm, "dir"
    parent = posixpath.dirname(norm)
    if _looks_like_file_path(norm) and parent not in {"/", ""}:
        if any(paths_overlap(parent, prefix) for prefix in protected):
            return None
        return parent, "dir"
    return norm, "dir"


def _merge_solution_roots(
    candidates: list[tuple[str, str]],
    *,
    protected: list[str],
    paths_overlap: Any,
) -> list[dict[str, Any]]:
    """Coalesce inferred roots into non-overlapping declared solution_paths."""
    items = sorted(
        {item for item in candidates if item[0] and item[0] != "/"},
        key=lambda item: (item[0].count("/"), item[1] != "dir", item[0]),
    )
    kept: list[tuple[str, str]] = []
    for root, kind in items:
        if any(paths_overlap(root, prefix) for prefix in protected):
            continue
        skip = False
        replacement: list[tuple[str, str]] = []
        for existing, existing_kind in kept:
            if existing == root:
                if existing_kind == "dir" or kind == "file":
                    skip = True
                else:
                    # existing is a file and the new root is a covering directory
                    continue
                break
            if kind == "dir" and existing.startswith(root + "/"):
                continue
            if existing_kind == "dir" and root.startswith(existing + "/"):
                skip = True
                break
            replacement.append((existing, existing_kind))
        if skip:
            continue
        if kind == "dir":
            replacement = [
                (existing, existing_kind)
                for existing, existing_kind in replacement
                if not (existing_kind == "file" and existing.startswith(root + "/"))
            ]
        kept = replacement + [(root, kind)]
    kept = sorted(kept, key=lambda item: item[0])
    return [{"path": root, "kind": kind} for root, kind in kept]


def _infer_open_thoughts_solution_paths(
    task_root: Path,
    *,
    instruction: str,
    tomllib_data: dict[str, Any],
    dockerfile_text: str,
    tests_dir: Path,
    solution_dir: Path | None,
    cfg: dict[str, Any],
    protected: list[str],
    paths_overlap: Any,
) -> list[dict[str, Any]]:
    del task_root, tomllib_data  # kept in signature for future task.toml hints
    configured = cfg.get("default_solution_paths", list(_OPEN_THOUGHTS_DEFAULT_SOLUTION_PATHS))
    if configured is None:
        configured = []
    if not isinstance(configured, list) or not all(isinstance(p, str) for p in configured):
        raise DataError("open_thoughts.default_solution_paths 必须是字符串列表")
    candidates: list[tuple[str, str]] = []
    for path in configured:
        norm = posixpath.normpath(path)
        if not norm.startswith("/") or norm == "/":
            raise DataError(f"open_thoughts.default_solution_paths 含非法绝对路径: {path!r}")
        kind = "file" if _looks_like_file_path(norm) else "dir"
        candidates.append((norm, kind))
    workdir = _dockerfile_workdir(dockerfile_text)
    if workdir:
        candidates.append((workdir, "dir"))
    texts = [instruction, dockerfile_text]
    if solution_dir is not None:
        for path in sorted(solution_dir.rglob("*")):
            if path.is_file() and not path.is_symlink():
                try:
                    texts.append(path.read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError):
                    continue
    for path in sorted(tests_dir.rglob("*")):
        if path.is_file() and not path.is_symlink():
            try:
                texts.append(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError):
                continue
    for text in texts:
        for match in _ABS_PATH_RE.finditer(text):
            raw = match.group(0).rstrip(".,:;)]}'\"")
            if not raw or any(ch in raw for ch in "$*?[]{}<>|`"):
                continue
            norm = posixpath.normpath(raw)
            if not norm.startswith("/") or norm.startswith("//"):
                continue
            inferred = _ot_root_for_path(norm, protected=protected, paths_overlap=paths_overlap)
            if inferred is not None:
                candidates.append(inferred)
    merged = _merge_solution_roots(candidates, protected=protected, paths_overlap=paths_overlap)
    if not merged:
        raise DataError("无法为 OpenThoughts 任务推断任何合法的 solution_paths")
    return merged


def _collect_open_thoughts_workload_files(
    tests_dir: Path,
    *,
    max_payload_bytes: int,
) -> list[dict[str, str]]:
    files: list[dict[str, str]] = []
    total = 0
    for path in sorted(tests_dir.rglob("*")):
        if path.is_symlink():
            raise DataError(f"OpenThoughts tests 含软链（拒绝）: {path}")
        if not path.is_file():
            continue
        rel = path.relative_to(tests_dir).as_posix()
        if "__pycache__" in rel.split("/") or rel.endswith((".pyc", ".pyo")):
            continue
        content = path.read_bytes()
        if b"\x00" in content:
            raise DataError(f"OpenThoughts tests 含二进制文件（拒绝）: {rel}")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DataError(f"OpenThoughts tests 不是 UTF-8 文本: {rel}") from exc
        total += len(content)
        if total > max_payload_bytes:
            raise DataError(f"OpenThoughts tests 载荷超过上限 {max_payload_bytes} 字节")
        files.append({"path": f"tests/{rel}", "content": text})
    if not files:
        raise DataError(f"OpenThoughts tests 目录为空: {tests_dir}")
    return files


def _open_thoughts_oracle_script(solution_dir: Path | None, *, workdir: str | None) -> str | None:
    if solution_dir is None:
        return None
    solve = _first_existing(solution_dir, ("solve.sh", "run.sh", "solution.sh"))
    if solve is None:
        return None
    entries: list[tuple[str, bytes]] = []
    for path in sorted(solution_dir.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(solution_dir).as_posix()
        if rel.startswith("../") or "/../" in rel or rel.startswith("/"):
            continue
        entries.append((rel, path.read_bytes()))
    lines = [
        "set -eu",
        'OT_SOLUTION_DIR="$(mktemp -d)"',
        "export OT_SOLUTION_DIR",
    ]
    if workdir:
        lines.append(f"export OT_WORKDIR={shlex.quote(workdir)}")
    for rel, content in entries:
        parent = posixpath.dirname(rel)
        if parent:
            lines.append(f"mkdir -p $OT_SOLUTION_DIR/{shlex.quote(parent)}")
        encoded = base64.b64encode(content).decode("ascii")
        lines.append(f"printf '%s' '{encoded}' | base64 -d > $OT_SOLUTION_DIR/{shlex.quote(rel)}")
    solve_rel = solve.relative_to(solution_dir).as_posix()
    lines.append(f'/bin/bash "$OT_SOLUTION_DIR"/{shlex.quote(solve_rel)}')
    return "\n".join(lines) + "\n"


def _load_open_thoughts_base_images(cfg: dict[str, Any], infra_root: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    base_images = cfg.get("base_images")
    if isinstance(base_images, dict):
        for key, value in base_images.items():
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                mapping[key] = value.strip()
    file_value = cfg.get("base_images_file")
    if file_value:
        path = Path(str(file_value)).expanduser()
        if not path.is_absolute():
            path = infra_root / path
        if not path.is_file():
            raise DataError(f"open_thoughts.base_images_file 不存在: {path}")
        import yaml

        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise DataError(f"{path}: base_images_file 必须是 mapping")
        for key, value in loaded.items():
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                mapping[key] = value.strip()
    return mapping


def _open_thoughts_base_image(
    cfg: dict[str, Any],
    *,
    task_id: str,
    dockerfile_path: Path | None,
    image_map: dict[str, str],
) -> str:
    dockerfile_sha = ""
    if dockerfile_path is not None and dockerfile_path.is_file():
        dockerfile_sha = hashlib.sha256(dockerfile_path.read_bytes()).hexdigest()
    for key in (task_id, dockerfile_sha, f"sha256:{dockerfile_sha}" if dockerfile_sha else ""):
        if key and key in image_map:
            return image_map[key]
    base_image = cfg.get("base_image")
    if isinstance(base_image, str) and base_image.strip():
        return base_image.strip()
    raise DataError(
        f"OpenThoughts 任务 {task_id!r} 没有 base_image：请在 recipe 设置 base_image（@sha256 digest），"
        "或用 base_images / base_images_file 按 task_id / Dockerfile sha256 映射。"
    )


def _build_open_thoughts_rows(
    name: str,
    cfg: dict[str, Any],
    infra_root: Path,
    raw_root: Path,
) -> list[dict[str, Any]]:
    """Convert extracted OpenThoughts Harbor tasks into terminal_cleanroom rows."""
    episode, runtime = _terminal_cleanroom_runtime(infra_root)
    try:
        episode.verify_runtime_ready(runtime)
    except episode.IntegrityError as exc:
        raise DataError(f"{name}: terminal_cleanroom 运行时配置未就绪: {exc}") from exc
    tc = episode.tc
    verifier_id = str(cfg.get("verifier_id", "open_thoughts_workload"))
    verifier_entry = runtime.verifiers.get(verifier_id)
    if not isinstance(verifier_entry, dict) or not verifier_entry.get("version"):
        raise DataError(f"{name}: bundle 未登记 verifier_id={verifier_id!r}")
    verifier_version = str(verifier_entry["version"])
    protected = list(runtime.protected_prefixes) + list(tc.DEFAULT_RESERVED_PREFIXES)

    local_dir = cfg.get("local_dir")
    if local_dir:
        root = Path(str(local_dir)).expanduser()
        if not root.is_absolute():
            root = raw_root / root
    else:
        root = raw_root / "open_thoughts" / name / "tasks"
    if not root.is_dir():
        raise DataError(f"{name}: 找不到 OpenThoughts 任务目录 {root}（先跑 10_fetch_datasets.py）")
    instruction_files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.name in _OPEN_THOUGHTS_PROMPT_FILES
    )
    task_roots = sorted({path.parent for path in instruction_files})
    if not task_roots:
        raise DataError(f"{name}: {root} 下没有 instruction.md")

    image_map = _load_open_thoughts_base_images(cfg, infra_root)
    if not image_map and not (isinstance(cfg.get("base_image"), str) and cfg["base_image"].strip()):
        raise DataError(
            f"{name}: 未配置 base_image（必须是 @sha256 digest），也无法从 base_images/base_images_file 解析"
        )
    max_payload_bytes = int(cfg.get("max_test_payload_bytes", 1024 * 1024))
    default_verifier_timeout = float(cfg.get("verifier_timeout", 120))
    max_verifier_timeout = float(cfg.get("max_verifier_timeout", 600))
    min_agent_timeout = float(cfg.get("min_agent_timeout", 900))
    default_agent_timeout = float(cfg.get("default_agent_timeout", 1800))
    min_runtime_timeout = float(cfg.get("min_runtime_timeout", 1800))
    runtime_margin = float(cfg.get("runtime_margin", 600))

    rows: list[dict[str, Any]] = []
    skipped = 0
    skip_reasons: list[str] = []
    for task_root in task_roots:
        if cfg.get("max_instances") is not None and len(rows) >= int(cfg["max_instances"]):
            break
        task_id = task_root.relative_to(root).as_posix() or task_root.name
        prompt_file = _first_existing(task_root, _OPEN_THOUGHTS_PROMPT_FILES)
        if prompt_file is None:
            skipped += 1
            skip_reasons.append("缺少 instruction.md")
            print(f"[data] WARN {name}: {task_id} 缺少 instruction.md，跳过", flush=True)
            continue
        instruction = prompt_file.read_text(encoding="utf-8").strip()
        if not instruction:
            skipped += 1
            skip_reasons.append("instruction 为空")
            print(f"[data] WARN {name}: {task_id} instruction 为空，跳过", flush=True)
            continue
        dockerfile = _first_existing(
            task_root,
            ("environment/Dockerfile", "__ENVIRONMENT/Dockerfile", "Dockerfile"),
        )
        dockerfile_text = dockerfile.read_text(encoding="utf-8") if dockerfile and dockerfile.is_file() else ""
        tests_dir = _first_existing_dir(task_root, _OPEN_THOUGHTS_TESTS_DIRS)
        if tests_dir is None:
            skipped += 1
            skip_reasons.append("缺少 tests/ 或 __TESTS/")
            print(f"[data] WARN {name}: {task_id} 缺少 tests/ 或 __TESTS/，跳过", flush=True)
            continue
        try:
            workload_files = _collect_open_thoughts_workload_files(
                tests_dir, max_payload_bytes=max_payload_bytes
            )
            test_script_rel = next(
                (
                    f"tests/{script}"
                    for script in _OPEN_THOUGHTS_TEST_SCRIPTS
                    if (tests_dir / script).is_file()
                ),
                None,
            )
            if test_script_rel is None:
                raise DataError(f"tests 目录缺少 test.sh/run_tests.sh: {tests_dir}")
            solution_dir = _first_existing_dir(task_root, _OPEN_THOUGHTS_SOLUTION_DIRS)
            task_toml = _read_task_toml(_first_existing(task_root, ("task.toml", "TASK.toml")))
            workdir = _dockerfile_workdir(dockerfile_text)
            solution_paths = _infer_open_thoughts_solution_paths(
                task_root,
                instruction=instruction,
                tomllib_data=task_toml,
                dockerfile_text=dockerfile_text,
                tests_dir=tests_dir,
                solution_dir=solution_dir,
                cfg=cfg,
                protected=protected,
                paths_overlap=tc.paths_overlap,
            )
            base_image = _open_thoughts_base_image(
                cfg,
                task_id=task_id,
                dockerfile_path=dockerfile,
                image_map=image_map,
            )
            if cfg.get("agent_timeout") is not None:
                agent_timeout = float(cfg["agent_timeout"])
            else:
                agent_timeout = max(
                    _task_toml_timeout(task_toml, "agent", default_agent_timeout),
                    min_agent_timeout,
                )
            verifier_timeout = min(
                _task_toml_timeout(task_toml, "verifier", default_verifier_timeout),
                max_verifier_timeout,
            )
            runtime_timeout = max(
                min_runtime_timeout, agent_timeout + verifier_timeout + runtime_margin
            )
            test_path = "/" + test_script_rel
            quoted_test = shlex.quote(test_path)
            workload_script = (
                "mkdir -p /logs/verifier; "
                f"cd /tests && /bin/bash {quoted_test} > /tmp/open_thoughts_test.log 2>&1; "
                "rc=$?; "
                "printf '__OPEN_THOUGHTS_REWARD__='; "
                "if [ -f /logs/verifier/reward.txt ]; then cat /logs/verifier/reward.txt; fi; echo; "
                "echo __OPEN_THOUGHTS_RC__=$rc; "
                "tail -c 2000 /tmp/open_thoughts_test.log 2>/dev/null || true"
            )
            difficulty = None
            toml_metadata = task_toml.get("metadata")
            if isinstance(toml_metadata, dict) and toml_metadata.get("difficulty"):
                difficulty = str(toml_metadata["difficulty"])
            elif cfg.get("difficulty"):
                difficulty = str(cfg["difficulty"])
            contract: dict[str, Any] = {
                "version": 1,
                "verifier_id": verifier_id,
                "verifier_version": verifier_version,
                "difficulty": difficulty,
                "solution_paths": solution_paths,
                "workload": {
                    "argv": ["/bin/bash", "-c", workload_script],
                    "cwd": "/",
                    "timeout": verifier_timeout,
                    "files": workload_files,
                },
            }
            oracle = _open_thoughts_oracle_script(
                solution_dir, workdir=workdir or solution_paths[0]["path"]
            )
            metadata: dict[str, Any] = {
                "instance_id": task_id,
                "terminal_cleanroom": contract,
            }
            if agent_timeout > 0:
                metadata["agent_timeout"] = float(agent_timeout)
            if oracle:
                metadata["oracle_solution"] = oracle
            task_cfg: dict[str, Any] = {
                "name": "terminal_cleanroom",
                "sandbox": {
                    "image": base_image,
                    "runtime_timeout": float(runtime_timeout),
                },
                "metadata": metadata,
            }
            if metadata.get("agent_timeout"):
                task_cfg["agent"] = {"run_timeout": round(metadata["agent_timeout"])}
            row = {
                "prompt": [{"role": "user", "content": instruction}],
                "extra_info": {"tools_kwargs": {"task": task_cfg}},
            }
            validate_terminal_cleanroom_row(row, infra_root=infra_root, episode=episode, runtime=runtime)
            rows.append(row)
        except DataError as exc:
            skipped += 1
            skip_reasons.append(str(exc))
            print(f"[data] WARN {name}: {task_id} 跳过: {exc}", flush=True)
            continue
    if not rows:
        first_reason = skip_reasons[0] if skip_reasons else "unknown"
        raise DataError(
            f"{name}: 没有可转换的 OpenThoughts 任务（skipped={skipped}）；首个原因: {first_reason}"
        )
    print(
        f"[data] {name}: 转换 {len(rows)} 个 OpenThoughts 任务为 terminal_cleanroom（skipped={skipped}）",
        flush=True,
    )
    return rows


# ------------------------------------------------------------------------------------
# SWE-Gym（SWE-Bench 格式）行构建
# ------------------------------------------------------------------------------------


def _swe_gym_image(instance_id: str, cfg: dict[str, Any]) -> str:
    template = str(
        cfg.get("image_template", "xingyaoww/sweb.eval.x86_64.{instance_id}:latest")
    ).strip()
    sanitized = instance_id.lower().replace("__", "_s_")
    return template.format(instance_id=sanitized)


def _swe_gym_to_row(sample: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    instance_id = sample.get("instance_id")
    repo = sample.get("repo")
    base_commit = sample.get("base_commit")
    problem = sample.get("problem_statement")
    for key, value in (
        ("instance_id", instance_id),
        ("repo", repo),
        ("base_commit", base_commit),
        ("problem_statement", problem),
    ):
        if not isinstance(value, str) or not value.strip():
            raise DataError(f"swe_gym 行缺少 {key}: instance_id={instance_id!r}")
    metadata: dict[str, Any] = {}
    for key, value in sample.items():
        if key in {"FAIL_TO_PASS", "PASS_TO_PASS"}:
            if isinstance(value, (list, tuple)):
                metadata[key] = json.dumps(list(value), ensure_ascii=False)
            elif isinstance(value, str):
                metadata[key] = value
            elif value is None:
                metadata[key] = "[]"
            else:
                raise DataError(f"swe_gym {key} 类型非法: {type(value).__name__}")
        elif value is not None:
            metadata[key] = value
    metadata["instance_id"] = instance_id.strip()
    metadata["repo"] = repo.strip()
    metadata["base_commit"] = base_commit.strip()
    metadata["problem_statement"] = problem
    task_cfg = {
        "name": "swe_bench",
        "sandbox": {
            "image": _swe_gym_image(instance_id.strip(), cfg),
            "runtime_timeout": float(cfg.get("runtime_timeout", 7200)),
        },
        "metadata": metadata,
    }
    return {
        "prompt": [{"role": "user", "content": problem}],
        "extra_info": {"tools_kwargs": {"task": task_cfg}},
    }


def _load_hf_parquet_rows(
    repo_id: str,
    *,
    revision: str | None,
    split: str | None,
) -> list[dict[str, Any]]:
    from huggingface_hub import snapshot_download

    try:
        snapshot = Path(
            snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision)
        )
    except Exception:  # noqa: BLE001 - 离线集群回退到 fetch 已写入的 HF 缓存
        snapshot = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                local_files_only=True,
            )
        )
    parquet_files = sorted(snapshot.rglob("*.parquet"))
    if not parquet_files:
        raise DataError(f"{repo_id}: snapshot {snapshot} 下没有 parquet 文件")
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for path in parquet_files:
        table = pq.read_table(path)
        names = set(table.column_names)
        if split is not None and "split" in names:
            table = table.filter(table["split"] == str(split))
        rows.extend(table.to_pylist())
    return rows


def _build_swe_gym_rows(name: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    repo_id = cfg.get("repo_id")
    if not isinstance(repo_id, str) or not repo_id:
        raise DataError(f"{name}: 缺少 repo_id")
    max_instances = cfg.get("max_instances")
    rows = _load_hf_parquet_rows(
        repo_id,
        revision=cfg.get("revision"),
        split=cfg.get("split", "train"),
    )
    built: list[dict[str, Any]] = []
    for sample in rows:
        built.append(_swe_gym_to_row(sample, cfg))
        if max_instances is not None and len(built) >= int(max_instances):
            break
    print(f"[data] {name}: 载入 {len(built)} 个 SWE-Gym 任务（{repo_id}）", flush=True)
    return built


# ---------------------------------------------------------------- 基础工具
def _load_recipe(path: Path) -> dict[str, Any]:
    import yaml

    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(recipe, dict) or "datasets" not in recipe:
        raise DataError(f"recipe 缺少 datasets 段: {path}")
    return recipe


def _import_builder(builder: str, uni_agent_root: str | None):
    if builder == "swe_rebench_v2":
        raise DataError(
            "swe_rebench_v2 尚未适配：V2 的 schema 与 V1 不同（image_name 字段、install_config.install 从字符串变列表、"
            "多了 meta.llm_metadata）。先跑 10_fetch_datasets.py 下载并检查 schema，"
            "确认 uni_agent 的 swe_rebench task 能否直接吃；否则需要写自定义 row builder（见 README）。"
        )
    if builder not in HF_BUILDERS:
        raise DataError(f"未知 builder={builder!r}；可用: {sorted(HF_BUILDERS)}")
    if uni_agent_root:
        sys.path.insert(0, uni_agent_root)
    module_name, func_name = HF_BUILDERS[builder]
    try:
        module = __import__(module_name, fromlist=[func_name])
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"无法 import {module_name}（需要先安装 uni-agent 与 datasets）: {exc}") from exc
    return getattr(module, func_name)


def _rows(dataset) -> list[dict[str, Any]]:
    return [dict(row) for row in dataset.to_list()]


def _task_of(row: dict[str, Any]) -> dict[str, Any]:
    try:
        task = row["extra_info"]["tools_kwargs"]["task"]
    except (KeyError, TypeError) as exc:
        raise DataError(f"行缺少 extra_info.tools_kwargs.task: {exc}") from exc
    if not isinstance(task, dict) or not task.get("name"):
        raise DataError("task 必须是带 name 的 mapping")
    return task


def _instance_id(task: dict[str, Any]) -> str:
    metadata = task.get("metadata") or {}
    instance_id = metadata.get("instance_id") or metadata.get("task_id")
    if not instance_id:
        # 去重与去污染都以它为键；回退成常量会把整个来源塌成一行且不报错
        raise DataError("task.metadata 缺少 instance_id / task_id")
    return str(instance_id)


def _task_config_names(infra_root: Path) -> set[str]:
    """configs/task_config_*.yaml 里声明的条目名（占位符只出现在 image / 数值字段，不影响 name）。"""
    import yaml

    names: set[str] = set()
    config_dir = infra_root / "configs"
    for path in sorted(config_dir.glob("task_config_*.yaml")):
        entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        for entry in entries:
            if isinstance(entry, dict) and entry.get("name"):
                names.add(str(entry["name"]))
    if not names:
        raise DataError(f"{config_dir} 下没有解析到任何 task_config_*.yaml 条目")
    return names


def _even_subsample(rows: list[dict[str, Any]], keep: int) -> list[dict[str, Any]]:
    """等距取 keep 行（保持输入顺序，完全确定性，无随机数）。"""
    if keep >= len(rows):
        return list(rows)
    chosen: list[int] = []
    used: set[int] = set()
    for i in range(keep):
        idx = min(len(rows) - 1, int((i + 0.5) * len(rows) / keep))
        while idx in used and idx + 1 < len(rows):
            idx += 1
        while idx in used and idx - 1 >= 0:
            idx -= 1
        if idx in used:
            continue
        used.add(idx)
        chosen.append(idx)
    return [rows[i] for i in sorted(chosen)]


def _repo(task: dict[str, Any]) -> str | None:
    metadata = task.get("metadata") or {}
    repo = metadata.get("repo") or metadata.get("repo_name")
    return str(repo) if repo else None


def _base_commit(task: dict[str, Any]) -> str | None:
    metadata = task.get("metadata") or {}
    commit = metadata.get("base_commit") or metadata.get("commit_hash")
    return str(commit) if commit else None


def _image(task: dict[str, Any]) -> str | None:
    image = (task.get("sandbox") or {}).get("image")
    return str(image) if image else None


def _changed_lines(task: dict[str, Any]) -> int | None:
    patch = (task.get("metadata") or {}).get("patch")
    if not isinstance(patch, str) or not patch:
        return None
    count = 0
    for line in patch.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+") or line.startswith("-"):
            count += 1
    return count


def _difficulty_bucket(task: dict[str, Any]) -> str | None:
    lines = _changed_lines(task)
    if lines is None:
        return None
    for low, high in DIFFICULTY_BUCKETS:
        if low <= lines < high:
            return f"{low}-{high if high < 10**9 else 'inf'}"
    return None


def _stratum_key(task: dict[str, Any]) -> str:
    """分层键：repo（代码题）或 task 名（terminal 题没有 repo）。"""
    repo = _repo(task)
    return f"{task['name']}:{repo}" if repo else str(task["name"])


def _order_key(task: dict[str, Any]) -> tuple[float, str]:
    """组内排序键：难度（改动行数；terminal 用 agent_timeout）+ instance_id 保证确定性。"""
    lines = _changed_lines(task)
    if lines is not None:
        return (float(lines), _instance_id(task))
    timeout = (task.get("metadata") or {}).get("agent_timeout")
    return (float(timeout) if timeout else 0.0, _instance_id(task))


def _validate_row(row: dict[str, Any], allowed_names: set[str]) -> str:
    task = _task_of(row)
    name = str(task["name"])
    if name not in allowed_names:
        raise DataError(f"task.name={name!r} 不在 recipe 声明的 task 集合 {sorted(allowed_names)} 中")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt:
        raise DataError(f"[{name}] prompt 必须是非空消息列表")
    for message in prompt:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user"}:
            raise DataError(f"[{name}] 数据集 prompt 只允许 system/user 角色（黑盒 harness 限制）")
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            raise DataError(f"[{name}] prompt content 必须是非空字符串")
    if sum(1 for m in prompt if m.get("role") == "user") != 1:
        raise DataError(f"[{name}] 数据集 prompt 必须恰好一条 user 消息")
    if len(prompt) > 2:
        raise DataError(f"[{name}] 数据集 prompt 至多 system+user 两条（hermes/claude_code 限制）")
    return name


def _load_sibling_module(module_name: str, filename: str):
    """Import a sibling script even when scripts/ is not on sys.path (tests load by path)."""
    import importlib.util

    try:
        return importlib.import_module(module_name)
    except ImportError:
        path = Path(__file__).resolve().with_name(filename)
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module


def _terminal_cleanroom_runtime(infra_root: Path):
    episode = _load_sibling_module("terminal_cleanroom_episode", "terminal_cleanroom_episode.py")
    runtime = episode.load_runtime_config(infra_root)
    return episode, runtime


def validate_terminal_cleanroom_row(
    row: dict[str, Any],
    *,
    infra_root: Path,
    episode: Any | None = None,
    runtime: Any | None = None,
) -> Any:
    """Validate a terminal_cleanroom row against the trusted contract/config."""
    if episode is None or runtime is None:
        episode, runtime = _terminal_cleanroom_runtime(infra_root)
    task = _task_of(row)
    metadata = task.get("metadata") or {}
    raw_contract = metadata.get("terminal_cleanroom")
    try:
        contract = episode.tc.validate_contract(
            raw_contract,
            protected_prefixes=runtime.protected_prefixes,
            known_verifiers=runtime.verifiers,
            limits=runtime.limits,
        )
    except episode.tc.ContractError as exc:
        raise DataError(f"terminal_cleanroom 契约非法: {exc}") from exc
    image = (task.get("sandbox") or {}).get("image")
    try:
        episode._check_base_image(image, runtime)
    except episode.IntegrityError as exc:
        raise DataError(f"terminal_cleanroom base image 非法: {exc}") from exc
    try:
        version, _path, _content = episode.resolve_bundle_script(runtime, "verifiers", contract.verifier_id)
        if version != contract.verifier_version:
            raise DataError(
                f"verifier 版本不匹配: 契约 {contract.verifier_version!r} vs bundle {version!r}"
            )
        if contract.initial_setup_ref:
            episode.resolve_bundle_script(runtime, "setups", contract.initial_setup_ref)
    except episode.IntegrityError as exc:
        raise DataError(f"terminal_cleanroom bundle 引用非法: {exc}") from exc
    oracle = metadata.get("oracle_solution")
    if oracle is not None and (not isinstance(oracle, str) or not oracle.strip()):
        raise DataError("terminal_cleanroom metadata.oracle_solution 必须是非空字符串或省略")
    return contract


def _build_terminal_cleanroom_rows(name: str, cfg: dict[str, Any], infra_root: Path) -> list[dict[str, Any]]:
    """Load authored task directories (``<local_dir>/*/task.yaml``) into uni-agent rows."""
    import yaml

    episode, runtime = _terminal_cleanroom_runtime(infra_root)
    try:
        episode.verify_runtime_ready(runtime)
    except episode.IntegrityError as exc:
        raise DataError(f"{name}: terminal_cleanroom 运行时配置未就绪: {exc}") from exc

    base_dir = Path(str(cfg.get("local_dir", "terminal_cleanroom_tasks")))
    if not base_dir.is_absolute():
        base_dir = infra_root / base_dir
    if not base_dir.is_dir():
        raise DataError(f"{name}: 找不到任务目录 {base_dir}")
    task_files = sorted(base_dir.glob("*/task.yaml"))
    if not task_files:
        raise DataError(f"{name}: {base_dir} 下没有 */task.yaml")

    rows: list[dict[str, Any]] = []
    for task_file in task_files:
        spec = yaml.safe_load(task_file.read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise DataError(f"{task_file}: task.yaml 必须是 mapping")
        instance_id = spec.get("instance_id") or task_file.parent.name
        prompt_spec = spec.get("prompt") or {}
        if not isinstance(prompt_spec, dict) or not isinstance(prompt_spec.get("user"), str):
            raise DataError(f"{task_file}: prompt 需要 system? + user 文本")
        prompt: list[dict[str, str]] = []
        if prompt_spec.get("system"):
            prompt.append({"role": "system", "content": str(prompt_spec["system"])})
        prompt.append({"role": "user", "content": str(prompt_spec["user"])})
        base_image = spec.get("base_image")
        contract = spec.get("contract")
        metadata: dict[str, Any] = {
            "instance_id": str(instance_id),
            "terminal_cleanroom": contract,
        }
        if spec.get("agent_timeout") is not None:
            timeout = spec["agent_timeout"]
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
                raise DataError(f"{task_file}: agent_timeout 必须是正数")
            metadata["agent_timeout"] = float(timeout)
        if spec.get("oracle_solution") is not None:
            metadata["oracle_solution"] = str(spec["oracle_solution"])
        task_cfg: dict[str, Any] = {
            "name": "terminal_cleanroom",
            "sandbox": {
                "image": base_image,
                "runtime_timeout": float(spec.get("runtime_timeout", 7200)),
            },
            "metadata": metadata,
        }
        if metadata.get("agent_timeout"):
            task_cfg["agent"] = {"run_timeout": round(metadata["agent_timeout"])}
        row = {
            "prompt": prompt,
            "extra_info": {"tools_kwargs": {"task": task_cfg}},
        }
        validate_terminal_cleanroom_row(row, infra_root=infra_root, episode=episode, runtime=runtime)
        rows.append(row)
        if cfg.get("max_instances") is not None and len(rows) >= int(cfg["max_instances"]):
            break
    print(f"[data] {name}: 载入 {len(rows)} 个 terminal_cleanroom 任务（{base_dir}）", flush=True)
    return rows


def _terminal_bench_allows_internet(task: dict[str, Any]) -> bool:
    metadata = task.get("metadata") or {}
    raw = metadata.get("environment_json")
    if not isinstance(raw, str) or not raw:
        raise DataError("Terminal-Bench 行缺少 metadata.environment_json")
    environment = json.loads(raw)
    return bool(environment.get("allow_internet", True))


def _global_run_timeout() -> float:
    """Terminal-Bench 逐行注入的上限；必须与渲染进 task config 的 AGENT_RUN_TIMEOUT 同源。"""
    raw = os.environ.get("AGENT_RUN_TIMEOUT", "").strip()
    if not raw:
        raise DataError("未导出 AGENT_RUN_TIMEOUT（先 `set -a; . env/cluster.env; set +a`；它同时被渲染进 task config）")
    return float(raw)


def _prepare_terminal_bench_rows(
    rows: list[dict[str, Any]],
    *,
    allowed_names: set[str],
    drop_no_internet: bool,
    global_run_timeout: float,
    margin: float,
    min_agent_timeout: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]], list[float]]:
    """过滤 Terminal-Bench 行，并按行注入 agent.run_timeout。

    Terminal-Bench 行的 sandbox.runtime_timeout 来自数据集（agent_timeout + verifier_timeout + 600），
    容器到点即退出；而 YAML 里的 agent.run_timeout 是全局值。sample 的 agent 字段会 deep-merge
    覆盖 YAML 默认值，所以这里按行注入 run_timeout，保证它小于该行的 agent_timeout。

    返回 (kept, dropped_no_internet, dropped_short_timeout, agent_timeouts)。
    """
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, str]] = []
    dropped_short: list[dict[str, str]] = []
    agent_timeouts: list[float] = []

    for row in rows:
        _validate_row(row, allowed_names)
        task = _task_of(row)
        instance_id = _instance_id(task)
        if drop_no_internet and not _terminal_bench_allows_internet(task):
            dropped.append(
                {
                    "instance_id": instance_id,
                    "reason": "allow_internet=false -> docker --network none，黑盒 harness 无法访问 Gateway",
                }
            )
            continue

        agent_timeout = float((task.get("metadata") or {}).get("agent_timeout", 0) or 0)
        if agent_timeout <= 0:
            dropped_short.append({"instance_id": instance_id, "reason": "metadata.agent_timeout 缺失或非正"})
            continue
        if min_agent_timeout is not None and agent_timeout < float(min_agent_timeout):
            dropped_short.append(
                {
                    "instance_id": instance_id,
                    "reason": f"agent_timeout={agent_timeout:.0f}s 低于 filters.min_terminal_bench_agent_timeout",
                }
            )
            continue

        run_timeout = min(global_run_timeout, agent_timeout - margin)
        if run_timeout < MIN_TERMINAL_BENCH_RUN_TIMEOUT:
            dropped_short.append(
                {
                    "instance_id": instance_id,
                    "reason": f"agent_timeout={agent_timeout:.0f}s 扣掉 margin 后 run_timeout={run_timeout:.0f}s "
                    f"< {MIN_TERMINAL_BENCH_RUN_TIMEOUT:.0f}s（hermes 需要 >600s 收尾），无法跑长程",
                }
            )
            continue

        # deep-merge 语义：只覆盖 run_timeout，保留行内自带的其它 agent 字段
        agent = dict(task.get("agent") or {})
        agent["run_timeout"] = round(run_timeout)
        task["agent"] = agent
        agent_timeouts.append(agent_timeout)
        kept.append(row)

    return kept, dropped, dropped_short, agent_timeouts


def stratified_holdout(
    rows: list[dict[str, Any]], n_holdout: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按 repo 分层、组内按难度等距抽样留出 n_holdout 行（确定性，无随机数）。

    - 每层至少留 1 行给训练（cap = size - 1），层内配额按层大小比例分配（最大余数法）；
    - 层内先按难度排序再等距取点，保证留出集的难度分布与该层一致；
    - 结果完全由输入决定，可复现。
    """
    if n_holdout <= 0 or not rows:
        return list(rows), []

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_stratum_key(_task_of(row))].append(row)
    keys = sorted(groups)
    sizes = {key: len(groups[key]) for key in keys}
    total = len(rows)
    caps = {key: max(0, sizes[key] - 1) for key in keys}

    exact = {key: n_holdout * sizes[key] / total for key in keys}
    alloc = {key: min(caps[key], int(exact[key])) for key in keys}
    remainder = n_holdout - sum(alloc.values())
    for key in sorted(keys, key=lambda k: (-(exact[k] - alloc[k]), k)):
        if remainder <= 0:
            break
        if alloc[key] < caps[key]:
            alloc[key] += 1
            remainder -= 1

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for key in keys:
        group = sorted(groups[key], key=lambda row: _order_key(_task_of(row)))
        take = alloc[key]
        if take <= 0:
            train.extend(group)
            continue
        chosen: list[int] = []
        used: set[int] = set()
        for i in range(take):
            idx = min(len(group) - 1, int((i + 0.5) * len(group) / take))
            while idx in used and idx + 1 < len(group):
                idx += 1
            while idx in used and idx - 1 >= 0:
                idx -= 1
            if idx in used:
                continue
            used.add(idx)
            chosen.append(idx)
        chosen_set = set(chosen)
        val.extend(group[i] for i in sorted(chosen_set))
        train.extend(row for i, row in enumerate(group) if i not in chosen_set)
    return train, val


def _write_parquet(rows: list[dict[str, Any]], path: Path) -> str:
    from datasets import Dataset

    if not rows:
        raise DataError(f"{path.name} 为空：没有可用样本")
    Dataset.from_list(rows).to_parquet(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dedup(rows: list[dict[str, Any]], label: str) -> tuple[list[dict[str, Any]], int]:
    seen: set[tuple[str, str]] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        task = _task_of(row)
        key = (str(task["name"]), _instance_id(task))
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    dropped = len(rows) - len(kept)
    if dropped:
        print(f"[data] {label}: 去重剔除 {dropped} 行")
    return kept, dropped


def _distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """分布摘要：来源占比、repo 占比（Top10）、难度分桶占比。"""
    total = len(rows)
    if total == 0:
        return {"rows": 0}
    sources: Counter[str] = Counter()
    repos: Counter[str] = Counter()
    buckets: Counter[str] = Counter()
    with_patch = 0
    for row in rows:
        task = _task_of(row)
        sources[str(task["name"])] += 1
        repo = _repo(task)
        if repo:
            repos[repo] += 1
        bucket = _difficulty_bucket(task)
        if bucket is not None:
            buckets[bucket] += 1
            with_patch += 1
    return {
        "rows": total,
        "source_share": {name: round(count / total, 4) for name, count in sorted(sources.items())},
        "repo_top10_share": {name: round(count / total, 4) for name, count in repos.most_common(10)},
        "repo_count": len(repos),
        "difficulty_share": (
            {name: round(count / with_patch, 4) for name, count in sorted(buckets.items())} if with_patch else {}
        ),
        "rows_with_patch": with_patch,
    }


def _l1_distance(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    return round(sum(abs(a.get(key, 0.0) - b.get(key, 0.0)) for key in keys) / 2, 4)


# ---------------------------------------------------------------- 样本构建
def _build_hf_rows(name: str, cfg: dict[str, Any], uni_agent_root: str | None, raw_root: Path) -> list[dict[str, Any]]:
    builder = _import_builder(str(cfg["builder"]), uni_agent_root)
    max_instances = cfg.get("max_instances")
    kwargs: dict[str, Any] = {}
    if cfg["builder"] == "r2e_gym":
        kwargs["data_source"] = cfg["repo_id"]
    if cfg["builder"] == "swe_bench_pro":
        scripts = cfg.get("scripts") or {}
        scripts_dir = scripts.get("local_dir")
        if not scripts_dir:
            candidate = raw_root / "scripts" / name
            matches = [candidate / "run_scripts", *sorted(candidate.glob("*/run_scripts"))]
            scripts_dir = str(next((path for path in matches if path.is_dir()), ""))
        if not scripts_dir or not Path(scripts_dir).is_dir():
            raise DataError(f"{name}: 找不到 run_scripts（先跑 10_fetch_datasets.py，或在 recipe 里给 scripts.local_dir）")
        kwargs["scripts_dir"] = scripts_dir
    print(f"[data] {name}: builder={cfg['builder']} repo={cfg.get('repo_id')} max_instances={max_instances}", flush=True)
    return _rows(builder(max_instances, **kwargs))


def _build_terminal_bench_rows(
    name: str, cfg: dict[str, Any], uni_agent_root: str | None, raw_root: Path
) -> list[dict[str, Any]]:
    if uni_agent_root:
        sys.path.insert(0, uni_agent_root)
    from uni_agent.tasks.terminal_bench.preprocess import BENCHMARKS, build_task_row, discover_task_dirs

    version = str(cfg.get("version", "2.1"))
    if version not in BENCHMARKS:
        raise DataError(f"{name}: 不支持的 Terminal-Bench 版本 {version}（uni-agent 只支持 {sorted(BENCHMARKS)}）")
    benchmark = BENCHMARKS[version]

    local_dir = cfg.get("local_dir")
    if not local_dir:
        slug = str(cfg.get("harbor_ref", "")).split("@", 1)[0].rsplit("/", 1)[-1]
        github = cfg.get("github") or {}
        candidates = [
            raw_root / "harbor" / name / slug,
            raw_root / "harbor" / name / "repo" / github.get("tasks_subdir", "tasks"),
        ]
        local_dir = str(next((path for path in candidates if path.is_dir()), ""))

    if local_dir and Path(local_dir).is_dir():
        task_dirs = discover_task_dirs(local_dir, expected_task_count=benchmark.expected_tasks)
        if cfg.get("max_instances") is not None:
            task_dirs = task_dirs[: int(cfg["max_instances"])]
        print(f"[data] {name}: 使用本地任务树 {local_dir}（{len(task_dirs)} 题）", flush=True)
        return [build_task_row(task_dir, benchmark=benchmark) for task_dir in task_dirs]

    print(f"[data] {name}: 本地任务树不存在，回退到 uni-agent 的 harbor 下载（需要 harbor CLI）", flush=True)
    from uni_agent.tasks.terminal_bench.preprocess import build_terminal_bench

    return _rows(build_terminal_bench(version, max_instances=cfg.get("max_instances")))


# ---------------------------------------------------------------- 主流程
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", default=str(Path(__file__).resolve().parents[1] / "configs" / "data_recipe.yaml"))
    parser.add_argument("--out-dir", default=os.environ.get("DATA_DIR", ""))
    parser.add_argument("--uni-agent-root", default=os.environ.get("UNI_AGENT_ROOT", ""))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if not args.out_dir:
        raise DataError("需要 --out-dir 或环境变量 DATA_DIR（必须落在共享存储）")

    recipe = _load_recipe(Path(args.recipe))
    infra_root = Path(__file__).resolve().parents[1]
    seed = args.seed if args.seed is not None else int(recipe.get("seed", 0))
    rng = random.Random(seed)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = recipe.get("raw") or {}
    raw_root = out_dir / raw_cfg.get("dir", "raw")
    # 与 10_fetch_datasets.py 共用缓存；必须在 import datasets 之前设置
    os.environ.setdefault("HF_HOME", str(out_dir / raw_cfg.get("hf_home", "raw/hf_home")))

    filters = recipe.get("filters") or {}
    validation_cfg = (recipe.get("validation") or {}).get("in_distribution") or {}
    datasets_cfg: dict[str, Any] = recipe.get("datasets") or {}
    enabled = {name: cfg for name, cfg in datasets_cfg.items() if cfg.get("enabled", False)}
    if not enabled:
        raise DataError("recipe 里没有任何 enabled 的数据集")
    allowed_names = {str(cfg["task"]) for cfg in enabled.values()}
    task_config_names = _task_config_names(infra_root)
    missing_entries = sorted(allowed_names - task_config_names)
    if missing_entries:
        raise DataError(
            f"recipe 启用的 task 在 configs/task_config_*.yaml 里没有条目"
            f"（rollout 时找不到 task -> 静默 0 分）: {missing_entries}"
        )

    report: dict[str, Any] = {"seed": seed, "datasets": {}, "dropped": {}, "counts": {}, "files": {}}
    failures: dict[str, str] = {}

    # ------------------------------------------------------------ 构建 + 校验 + 去重
    raw_rows: dict[str, list[dict[str, Any]]] = {}
    for name, cfg in enabled.items():
        try:
            if cfg.get("kind") == "harbor":
                rows = _build_terminal_bench_rows(name, cfg, args.uni_agent_root or None, raw_root)
            elif cfg.get("kind") == "terminal_cleanroom":
                rows = _build_terminal_cleanroom_rows(name, cfg, infra_root)
            elif cfg.get("kind") == "open_thoughts":
                rows = _build_open_thoughts_rows(name, cfg, infra_root, raw_root)
            elif cfg.get("builder") == "swe_gym":
                rows = _build_swe_gym_rows(name, cfg)
            else:
                rows = _build_hf_rows(name, cfg, args.uni_agent_root or None, raw_root)
        except DataError:
            raise
        except Exception as exc:  # noqa: BLE001 - 汇总后统一失败
            failures[name] = f"{type(exc).__name__}: {exc}"
            print(f"[data] ERROR {name}: {exc}", file=sys.stderr)
            continue
        for row in rows:
            _validate_row(row, allowed_names)
        if filters.get("dedup", True):
            rows, dropped_dup = _dedup(rows, name)
        else:
            dropped_dup = 0
        raw_rows[name] = rows
        report["datasets"][name] = {
            "task": cfg.get("task"),
            "role": cfg.get("role"),
            "license": cfg.get("license"),
            "raw_rows": len(rows),
            "dedup_dropped": dropped_dup,
        }
    if failures:
        raise DataError(f"以下数据集构建失败（fail-closed）：{failures}")

    # ------------------------------------------------------------ 角色切分
    train_pool: dict[str, list[dict[str, Any]]] = {}
    val_pool: dict[str, list[dict[str, Any]]] = {}
    eval_pool: dict[str, list[dict[str, Any]]] = {}
    tb_agent_timeouts: list[float] = []

    for name, cfg in enabled.items():
        rows = raw_rows[name]
        role = cfg.get("role", "train")
        if role == "both":
            if cfg.get("kind") != "harbor":
                raise DataError(
                    f"{name}: role=both 只支持 terminal_bench(harbor)；terminal_cleanroom 请用 role=train/eval"
                )
            kept, dropped_net, dropped_short, timeouts = _prepare_terminal_bench_rows(
                rows,
                allowed_names=allowed_names,
                drop_no_internet=bool(filters.get("drop_terminal_bench_without_internet", True)),
                global_run_timeout=_global_run_timeout(),
                margin=float(filters.get("terminal_bench_run_timeout_margin", 60)),
                min_agent_timeout=filters.get("min_terminal_bench_agent_timeout"),
            )
            report["dropped"][f"{name}_no_internet"] = dropped_net
            report["dropped"][f"{name}_agent_timeout"] = dropped_short
            tb_agent_timeouts.extend(timeouts)
            train_size = int(cfg.get("train_size", 70))
            if len(kept) <= train_size:
                raise DataError(
                    f"{name}: 可用题数 {len(kept)} <= train_size {train_size}，无法同时留出验证集"
                    f"（剔除 no_internet {len(dropped_net)} 题、短超时 {len(dropped_short)} 题）；"
                    "调小 train_size 或放宽 filters"
                )
            indices = list(range(len(kept)))
            rng.shuffle(indices)
            train_pool[name] = [kept[i] for i in indices[:train_size]]
            val_pool[name] = [kept[i] for i in indices[train_size:]]
        elif role == "train":
            train_pool[name] = rows
        elif role == "eval":
            sample = cfg.get("sample")
            if sample is not None:
                sample = int(sample)
                if sample > len(rows):
                    raise DataError(f"{name}: eval sample={sample} 超过可用条数 {len(rows)}")
                picked = list(range(len(rows)))
                rng.shuffle(picked)
                rows = [rows[i] for i in picked[:sample]]
            eval_pool[name] = rows
        else:
            raise DataError(f"{name}: role 只能是 train / both / eval，当前 {role!r}")

    # ------------------------------------------------------------ 去污染：训练 vs 外部基准
    decontam = filters.get("decontaminate") or {}
    if decontam.get("enabled", True) and eval_pool:
        # instance 键**不能**带 task 名：训练来源名（swe_rebench / r2e_gym）与外部基准名（swe_bench）
        # 天然不同，带上名字会让 instance 级去污染永远不触发。
        eval_ids: set[str] = set()
        eval_pairs: set[tuple[str, str]] = set()
        eval_repos: set[str] = set()
        for rows in eval_pool.values():
            for row in rows:
                task = _task_of(row)
                eval_ids.add(_instance_id(task))
                repo, commit = _repo(task), _base_commit(task)
                if repo and commit:
                    eval_pairs.add((repo, commit))
                if repo:
                    eval_repos.add(repo)

        for name, rows in list(train_pool.items()):
            kept: list[dict[str, Any]] = []
            dropped_rows: list[dict[str, str]] = []
            for row in rows:
                task = _task_of(row)
                key = _instance_id(task)
                repo, commit = _repo(task), _base_commit(task)
                reason = None
                if decontam.get("drop_matching_instances", True) and (
                    key in eval_ids or (repo and commit and (repo, commit) in eval_pairs)
                ):
                    reason = "instance / (repo, base_commit) 出现在外部基准"
                if reason is None and decontam.get("drop_repos_in_eval", True) and repo and repo in eval_repos:
                    reason = f"repo={repo} 出现在外部基准"
                if reason:
                    dropped_rows.append({"instance_id": _instance_id(task), "reason": reason})
                    continue
                kept.append(row)
            if dropped_rows:
                ratio = len(dropped_rows) / max(1, len(rows))
                print(f"[data] {name}: 去污染剔除 {len(dropped_rows)} 行（占该来源 {ratio:.1%}）")
                # repo 级剔除（drop_repos_in_eval）按 repo 名整片删，可能把某个来源删掉大半；不静默
                if ratio > 0.5:
                    raise DataError(
                        f"{name}: 去污染剔除了 {ratio:.1%} 的行（多为 repo 级冲突）。"
                        "确认 drop_repos_in_eval / eval 集合是否过宽，或显式改 recipe 后重跑"
                    )
            report["dropped"][f"{name}_decontam"] = dropped_rows
            train_pool[name] = kept

    # ------------------------------------------------------------ 可选：改动行数过滤
    min_changed = filters.get("min_changed_lines")
    if min_changed is not None:
        for name, rows in list(train_pool.items()):
            kept = []
            dropped_rows = []
            for row in rows:
                lines = _changed_lines(_task_of(row))
                if lines is not None and lines < int(min_changed):
                    dropped_rows.append(
                        {"instance_id": _instance_id(_task_of(row)), "reason": f"changed_lines={lines} < {min_changed}"}
                    )
                    continue
                kept.append(row)
            if dropped_rows:
                print(f"[data] {name}: 简单题剔除 {len(dropped_rows)} 行（min_changed_lines={min_changed}）")
            report["dropped"][f"{name}_too_simple"] = dropped_rows
            train_pool[name] = kept

    # ------------------------------------------------------------ 训练配比（max_share 截断，先于留出）
    # 截断必须在留出**之前**：留出集要从最终训练池里抽，否则截断可能删掉 val 依赖的 repo，
    # 让 11 脚本的「同分布」门禁自己失败。截断按难度排序后等距取点，完全确定性（无随机数）。
    def _projected(name: str) -> int:
        return len(train_pool[name]) * int(enabled[name].get("repeat", 1))

    for _ in range(20):
        total = sum(_projected(name) for name in train_pool)
        if total == 0:
            break
        changed = False
        for name, rows in list(train_pool.items()):
            max_share = enabled[name].get("max_share")
            if max_share is None:
                continue
            repeat = int(enabled[name].get("repeat", 1))
            allowed = int(float(max_share) * total) // repeat
            if len(rows) > allowed:
                if allowed < 2:
                    raise DataError(
                        f"{name}: max_share={max_share} 只允许 {allowed} 行，无法再留出同分布验证集"
                        "（调大 max_share / repeat，或调小其它来源）"
                    )
                ordered = sorted(rows, key=lambda row: _order_key(_task_of(row)))
                train_pool[name] = _even_subsample(ordered, allowed)
                report["datasets"][name]["truncated_to"] = allowed
                changed = True
        if not changed:
            break
    else:
        raise DataError("max_share 截断 20 轮仍未收敛（各来源 max_share 与配比冲突），请调整 recipe")

    # ------------------------------------------------------------ 同分布验证：分层留出
    if validation_cfg.get("enabled", True):
        total_val = int(validation_cfg.get("total", 200))
        min_per_source = int(validation_cfg.get("min_per_source", 0))
        weights = {name: len(rows) * int(enabled[name].get("repeat", 1)) for name, rows in train_pool.items()}
        weight_sum = sum(weights.values()) or 1
        presplit = {name for name, cfg in enabled.items() if cfg.get("role") == "both"}
        for name, rows in list(train_pool.items()):
            if name in presplit:
                # role=both 的来源已按固定种子切好 train / val（见上），不再二次留出
                report["datasets"][name]["indist_val"] = len(val_pool.get(name, []))
                print(f"[data] {name}: 使用已切分的同分布 val {len(val_pool.get(name, []))} 题（role=both）")
                continue
            if len(rows) < 2:
                print(f"[data] {name}: 只有 {len(rows)} 行，无法留出同分布验证集")
                continue
            want = max(min_per_source, round(total_val * weights[name] / weight_sum))
            want = min(want, len(rows) - 1)
            if want <= 0:
                continue
            train_rows, val_rows = stratified_holdout(rows, want)
            train_pool[name] = train_rows
            val_pool.setdefault(name, []).extend(val_rows)
            report["datasets"][name]["indist_val"] = len(val_rows)
            print(f"[data] {name}: 同分布留出 {len(val_rows)} 题（分层：repo + 难度等距）")

    # ------------------------------------------------------------ 训练配比（repeat 展开）
    expanded: dict[str, list[dict[str, Any]]] = {}
    for name, rows in train_pool.items():
        repeat = int(enabled[name].get("repeat", 1))
        expanded[name] = rows * repeat
        report["datasets"][name]["train_unique"] = len(rows)
        report["datasets"][name]["repeat"] = repeat

    # 留出会让各来源占比略微偏离 max_share，这里只做告警（硬门禁在 11 脚本里）
    final_total = sum(len(rows) for rows in expanded.values()) or 1
    for name, rows in expanded.items():
        max_share = enabled[name].get("max_share")
        share = len(rows) / final_total
        if max_share is not None and share > float(max_share) + 0.02:
            print(f"[data] WARN: {name} 最终占比 {share:.2%} 超过 max_share={max_share}（留出后漂移）")
        report["datasets"][name]["final_share"] = round(share, 4)

    # ------------------------------------------------------------ 写盘
    train_files: list[Path] = []
    val_files: list[Path] = []
    eval_files: list[Path] = []
    images: set[str] = set()
    train_rows_total = val_rows_total = eval_rows_total = 0

    def _emit(prefix: str, name: str, rows: list[dict[str, Any]], sink: list[Path]) -> int:
        if not rows:
            print(f"[data] WARN: {prefix}_{name} 为空，跳过")
            return 0
        path = out_dir / f"{prefix}_{name}.parquet"
        digest = _write_parquet(rows, path)
        sink.append(path)
        report["files"][path.name] = {"rows": len(rows), "sha256": digest}
        for row in rows:
            image = _image(_task_of(row))
            if image:
                images.add(image)
        return len(rows)

    for name, rows in expanded.items():
        train_rows_total += _emit("train", name, rows, train_files)
    for name, rows in val_pool.items():
        val_rows_total += _emit("val", name, rows, val_files)
    for name, rows in eval_pool.items():
        eval_rows_total += _emit("eval", name, rows, eval_files)

    if not train_files or not val_files:
        raise DataError("必须同时产出 train 与同分布 val（检查 recipe 的 role / validation 段）")

    (out_dir / "train_files.txt").write_text("".join(f"{p}\n" for p in train_files), encoding="utf-8")
    (out_dir / "val_files.txt").write_text("".join(f"{p}\n" for p in val_files), encoding="utf-8")
    (out_dir / "eval_files.txt").write_text("".join(f"{p}\n" for p in eval_files), encoding="utf-8")
    (out_dir / "images.txt").write_text("".join(f"{image}\n" for image in sorted(images)), encoding="utf-8")

    # ------------------------------------------------------------ 分布报告（train vs 同分布 val）
    all_train = [row for rows in expanded.values() for row in rows]
    all_val = [row for rows in val_pool.values() for row in rows]
    train_dist = _distribution(all_train)
    val_dist = _distribution(all_val)
    train_repos = {_repo(_task_of(row)) for row in all_train} - {None}
    val_repo_rows = [row for row in all_val if _repo(_task_of(row))]
    repo_coverage = (
        sum(1 for row in val_repo_rows if _repo(_task_of(row)) in train_repos) / len(val_repo_rows)
        if val_repo_rows
        else 1.0
    )
    source_deviation = _l1_distance(train_dist.get("source_share", {}), val_dist.get("source_share", {}))
    difficulty_l1 = _l1_distance(train_dist.get("difficulty_share", {}), val_dist.get("difficulty_share", {}))

    report["counts"] = {
        "train_rows_total": train_rows_total,
        "val_rows_total": val_rows_total,
        "eval_rows_total": eval_rows_total,
        "train_by_source": {name: len(rows) for name, rows in expanded.items() if rows},
        "val_by_source": {name: len(rows) for name, rows in val_pool.items() if rows},
        "eval_by_source": {name: len(rows) for name, rows in eval_pool.items() if rows},
        "unique_images": len(images),
    }
    report["distribution"] = {
        "train": train_dist,
        "val_in_distribution": val_dist,
        "source_share_l1": source_deviation,
        "difficulty_share_l1": difficulty_l1,
        "val_repo_coverage": round(repo_coverage, 4),
    }
    report["validation_gates"] = {
        "max_source_share_deviation": validation_cfg.get("max_source_share_deviation", 0.05),
        "min_repo_coverage": validation_cfg.get("min_repo_coverage", 0.9),
        "max_difficulty_l1": validation_cfg.get("max_difficulty_l1", 0.25),
    }
    if tb_agent_timeouts:
        tb_agent_timeouts.sort()
        report["terminal_bench_agent_timeout"] = {
            "min": tb_agent_timeouts[0],
            "median": tb_agent_timeouts[len(tb_agent_timeouts) // 2],
            "max": tb_agent_timeouts[-1],
        }
    report["files_list"] = {
        "train": [str(p) for p in train_files],
        "val": [str(p) for p in val_files],
        "eval": [str(p) for p in eval_files],
    }

    (out_dir / "data_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[data] train rows={train_rows_total} by_source={report['counts']['train_by_source']}")
    print(f"[data] val(同分布) rows={val_rows_total} by_source={report['counts']['val_by_source']}")
    print(f"[data] eval(外部基准) rows={eval_rows_total} by_source={report['counts']['eval_by_source']}")
    print(
        f"[data] 分布匹配：来源占比 L1={source_deviation}，难度分桶 L1={difficulty_l1}，"
        f"val repo 覆盖率={repo_coverage:.2%}"
    )
    print(f"[data] 写出 data_report.json / images.txt / train_files.txt / val_files.txt / eval_files.txt")
    print("[data] 下一步：python scripts/11_check_validation.py --data-dir " + str(out_dir))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        print(f"[data] ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)

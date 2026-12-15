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
import hashlib
import json
import os
import random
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
    task_config_names = _task_config_names(Path(__file__).resolve().parents[1])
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

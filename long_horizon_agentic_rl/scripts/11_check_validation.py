#!/usr/bin/env python3
"""独立校验验证集设计是否成立（训练前门禁，CPU 即可跑）。

不复用 01 写出的结论，而是**重新读 parquet** 独立计算：
  1. train / 同分布 val / 外部 eval 三个清单存在且非空；
  2. train 与 val 无 instance 重叠（同分布 val 必须与训练互斥）；
  3. train 与外部 eval 无 instance 重叠（去污染是否真的生效）；
  4. val 的来源占比 / repo 覆盖率 / 难度分桶分布 与 train 的偏差在门禁内
     （这就是「用真实数据分布来 val」的量化定义）；
  5. val 行本身满足黑盒 harness 的消息约束。

任一硬门禁不过即非 0 退出，避免「验证曲线其实来自另一分布」被误当成训练进展。

用法：
  python scripts/11_check_validation.py --data-dir "$DATA_DIR"
  python scripts/11_check_validation.py --data-dir "$DATA_DIR" --report-only   # 只打印，不退出非 0
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HARD: list[str] = []
WARN: list[str] = []


def fail(message: str) -> None:
    HARD.append(message)
    print(f"[val] FAIL: {message}", file=sys.stderr)


def warn(message: str) -> None:
    WARN.append(message)
    print(f"[val] WARN: {message}")


def _load_prepare_module(infra_root: Path):
    path = infra_root / "scripts" / "01_prepare_data.py"
    spec = importlib.util.spec_from_file_location("prepare_data", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"[val] 无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["prepare_data"] = module
    spec.loader.exec_module(module)
    return module


def _read_list(path: Path) -> list[Path]:
    if not path.is_file():
        fail(f"缺少 {path.name}（先跑 scripts/01_prepare_data.py）")
        return []
    files = [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        fail(f"{path.name} 里的文件不存在: {missing}")
    return [f for f in files if f.is_file()]


def _read_rows(files: list[Path]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for path in files:
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def _keys(rows: list[dict[str, Any]], prep) -> set[str]:
    """instance 键只取 instance_id：带上任务名会让 train∩eval 恒为 0（swe_rebench vs swe_bench）。"""
    return {prep._instance_id(prep._task_of(row)) for row in rows}


def _task_config_names(infra_root: Path) -> set[str]:
    """独立解析 task config（不复用 01 的结论）：rollout 时找不到 task 条目会静默 0 分。"""
    import yaml

    names: set[str] = set()
    for path in sorted((infra_root / "configs").glob("task_config_*.yaml")):
        for entry in yaml.safe_load(path.read_text(encoding="utf-8")) or []:
            if isinstance(entry, dict) and entry.get("name"):
                names.add(str(entry["name"]))
    return names


def _recipe_gates(recipe_path: Path) -> dict[str, Any]:
    """门禁阈值以 recipe 为准；01 的 data_report.json 只用于交叉核对，不作为真值来源。"""
    import yaml

    if not recipe_path.is_file():
        return {}
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8")) or {}
    return (recipe.get("validation") or {}).get("in_distribution") or {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", ""))
    parser.add_argument("--infra-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--recipe", default="", help="data_recipe.yaml 路径（默认取 infra-root/configs/data_recipe.yaml）")
    parser.add_argument("--report-only", action="store_true", help="只打印结论，不因门禁失败而退出非 0")
    args = parser.parse_args()

    if not args.data_dir:
        print("[val] ERROR: 需要 --data-dir 或 DATA_DIR", file=sys.stderr)
        return 2

    data_dir = Path(args.data_dir).expanduser()
    prep = _load_prepare_module(Path(args.infra_root))

    train_files = _read_list(data_dir / "train_files.txt")
    val_files = _read_list(data_dir / "val_files.txt")
    eval_files = _read_list(data_dir / "eval_files.txt")
    if not train_files or not val_files:
        print("[val] 结果: FAILED（缺 train 或 val）", file=sys.stderr)
        return 1

    train_rows = _read_rows(train_files)
    val_rows = _read_rows(val_files)
    eval_rows = _read_rows(eval_files) if eval_files else []

    # ---------------------------------------------------------------- 互斥性
    train_keys = _keys(train_rows, prep)
    val_keys = _keys(val_rows, prep)
    eval_keys = _keys(eval_rows, prep) if eval_rows else set()

    overlap_val = train_keys & val_keys
    if overlap_val:
        fail(f"train 与同分布 val 有 {len(overlap_val)} 个 instance 重叠（示例 {sorted(overlap_val)[:3]}）")
    overlap_eval = train_keys & eval_keys
    if overlap_eval:
        fail(f"train 与外部 eval 有 {len(overlap_eval)} 个 instance 重叠（去污染未生效）")

    # ---------------------------------------------------------------- val 行合法性
    for row in val_rows:
        try:
            prep._validate_row(row, {str(prep._task_of(row)["name"])})
        except Exception as exc:  # noqa: BLE001
            fail(f"val 行不满足 harness 约束: {exc}")
            break

    # ---------------------------------------------------------------- 分布门禁
    infra_root = Path(args.infra_root)
    tc_rows = [
        row
        for row in train_rows + val_rows
        if str(prep._task_of(row)["name"]) == "terminal_cleanroom"
    ]
    if tc_rows:
        try:
            episode, runtime = prep._terminal_cleanroom_runtime(infra_root)
            episode.verify_runtime_ready(runtime)
            for row in tc_rows:
                prep.validate_terminal_cleanroom_row(
                    row, infra_root=infra_root, episode=episode, runtime=runtime
                )
        except Exception as exc:  # noqa: BLE001
            fail(f"terminal_cleanroom 受信配置/契约校验失败: {exc}")
    recipe_path = (
        Path(args.recipe).expanduser() if args.recipe else Path(args.infra_root) / "configs" / "data_recipe.yaml"
    )
    gates = _recipe_gates(recipe_path)
    if not gates:
        fail(f"无法从 {recipe_path} 读到 validation.in_distribution（门禁阈值不能由 01 的报告代劳）")
    max_source_dev = float(gates.get("max_source_share_deviation", 0.05))
    min_repo_cov = float(gates.get("min_repo_coverage", 0.9))
    max_diff_l1 = float(gates.get("max_difficulty_l1", 0.25))
    total_val = int(gates.get("total", 200))

    # ---------------------------------------------------------------- task 条目存在性
    config_names = _task_config_names(Path(args.infra_root))
    if not config_names:
        fail(f"{args.infra_root}/configs 下没有解析到任何 task_config_*.yaml 条目")
    unknown_tasks = sorted({str(prep._task_of(row)["name"]) for row in train_rows + val_rows} - config_names)
    if unknown_tasks:
        fail(f"train/val 里的 task 在 task_config_*.yaml 中没有条目（rollout 会静默 0 分）: {unknown_tasks}")

    train_dist = prep._distribution(train_rows)
    val_dist = prep._distribution(val_rows)
    source_l1 = prep._l1_distance(train_dist.get("source_share", {}), val_dist.get("source_share", {}))
    diff_l1 = prep._l1_distance(train_dist.get("difficulty_share", {}), val_dist.get("difficulty_share", {}))

    train_repos = {prep._repo(prep._task_of(row)) for row in train_rows} - {None}
    val_repo_rows = [row for row in val_rows if prep._repo(prep._task_of(row))]
    if val_repo_rows:
        repo_cov = sum(1 for row in val_repo_rows if prep._repo(prep._task_of(row)) in train_repos) / len(
            val_repo_rows
        )
    else:
        repo_cov = 0.0
        warn("val 里没有任何带 repo 的题（只有 Terminal-Bench？），repo 覆盖率门禁无意义，本次按 0 处理")

    if source_l1 > max_source_dev:
        fail(f"来源占比偏差 L1={source_l1} > 门禁 {max_source_dev}（val 与 train 不同分布）")
    if repo_cov < min_repo_cov:
        fail(f"val repo 覆盖率 {repo_cov:.2%} < 门禁 {min_repo_cov:.2%}（val 不是同分布留出）")
    if diff_l1 > max_diff_l1:
        fail(f"难度分桶分布 L1={diff_l1} > 门禁 {max_diff_l1}")
    if len(val_rows) < 0.5 * total_val or len(val_rows) > 1.5 * total_val:
        warn(f"val 题数 {len(val_rows)} 与 recipe 的 total={total_val} 偏差超过 50%（role=both 的来源会额外贡献 val）")

    # ---------------------------------------------------------------- 汇总表
    def share_table(rows: list[dict[str, Any]]) -> Counter[str]:
        counter: Counter[str] = Counter()
        for row in rows:
            counter[str(prep._task_of(row)["name"])] += 1
        return counter

    train_counter, val_counter, eval_counter = share_table(train_rows), share_table(val_rows), share_table(eval_rows)
    print("[val] 来源分布（rows / share）")
    for name in sorted(set(train_counter) | set(val_counter) | set(eval_counter)):
        tr, va, ev = train_counter.get(name, 0), val_counter.get(name, 0), eval_counter.get(name, 0)
        print(
            f"[val]   {name:<24} train={tr:>6} ({tr / max(1, len(train_rows)):>6.2%})"
            f"  val={va:>5} ({va / max(1, len(val_rows)):>6.2%})"
            f"  eval={ev:>5}"
        )
    print(
        f"[val] 分布匹配：来源 L1={source_l1}（门禁 {max_source_dev}）"
        f"，难度 L1={diff_l1}（门禁 {max_diff_l1}），val repo 覆盖率={repo_cov:.2%}（门禁 {min_repo_cov:.2%}）"
    )
    print(f"[val] 互斥：train∩val={len(overlap_val)}，train∩eval={len(overlap_eval)}")
    if not eval_rows:
        warn("没有外部 eval 集（eval_files.txt 为空）：只有同分布验证，泛化能力无法评估")

    if HARD and not args.report_only:
        print(f"[val] 结果: FAILED（{len(HARD)} 项门禁）", file=sys.stderr)
        return 1
    print(f"[val] 结果: {'PASS' if not HARD else 'FAILED(仅报告)'}（{len(WARN)} 条告警）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

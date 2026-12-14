#!/usr/bin/env python3
"""长上下文数据门禁（训练前必跑，CPU 即可）。

不复用 20 的结论，而是**重新读 parquet** 独立校验：
  1. train / probe / val 清单存在、文件存在、非空；
  2. 行级：harness 消息约束（只允许 system + 恰好 1 条 user）、ground_truth 非空、
     answer_type 合法、input_tokens 落在配方区间、chars/token 落在合理区间（防止 token 估算失真）、
     检索型答案（path / command / id）必须真的出现在上下文里；
  3. 互斥：sample_id、prompt 内容及自然语料 source ID 在三个 split 之间不重叠；
  4. 分布：train 与 val 的 subset 占比、长度桶占比偏差在门禁内；
  5. 去污染：evidence 里的素材路径不得命中 recipe 禁用模式。

任一硬门禁不过即非 0 退出。

用法：
  python scripts/21_check_long_context_data.py --data-dir "$LC_DATA_DIR"
  python scripts/21_check_long_context_data.py --data-dir "$LC_DATA_DIR" --report-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HARD: list[str] = []
WARN: list[str] = []

ALLOWED_ANSWER_TYPES = {"count", "number", "id", "path", "command", "yesno", "short_text", "symbol", "abstain"}
RETRIEVAL_ANSWER_TYPES = {"id", "path", "command", "symbol"}


def fail(message: str) -> None:
    HARD.append(message)
    print(f"[lc-val] FAIL: {message}", file=sys.stderr)


def warn(message: str) -> None:
    WARN.append(message)
    print(f"[lc-val] WARN: {message}")


def _read_list(path: Path) -> list[Path]:
    if not path.is_file():
        fail(f"缺少 {path.name}（先跑 scripts/20_build_long_context_data.py）")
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


def _prompt_text(row: dict[str, Any]) -> str:
    return "\n".join(str(message.get("content", "")) for message in row.get("prompt") or [])


def _prompt_hash(row: dict[str, Any]) -> str:
    return hashlib.sha1(_prompt_text(row).encode("utf-8", errors="ignore")).hexdigest()


def _load_tokenizer(path: str):
    if not path:
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("[lc-val] transformers is required for exact prompt-length verification") from exc
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if not getattr(tokenizer, "chat_template", None):
        raise SystemExit(f"[lc-val] tokenizer has no chat_template: {path}")
    return tokenizer


def _chat_token_count(tokenizer: Any, prompt: list[dict[str, Any]]) -> int:
    return len(tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True))


def _l1_distance(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    return round(sum(abs(a.get(key, 0.0) - b.get(key, 0.0)) for key in keys) / 2, 4)


def _group_key(row: dict[str, Any]) -> str:
    """Independently recompute the exact-context duplicate key."""
    info = row.get("extra_info") or {}
    subset = str(info.get("subset"))
    if info.get("context_group_id"):
        return f"context:{info['context_group_id']}"
    return f"{subset}:{info.get('sample_id')}"


def _share(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    total = len(rows) or 1
    counter = Counter(str((row.get("extra_info") or {}).get(field)) for row in rows)
    return {key: value / total for key, value in counter.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.environ.get("LC_DATA_DIR", ""))
    parser.add_argument("--recipe", default=str(Path(__file__).resolve().parents[1] / "configs" / "long_context_rl.yaml"))
    parser.add_argument("--tokenizer", default=os.environ.get("MODEL_PATH", ""))
    parser.add_argument("--token-recheck-per-bucket", type=int, default=32)
    parser.add_argument("--allow-approx-token-counts", action="store_true", help="Only for tests below 32K")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--allow-incomplete-data", action="store_true", help="Allow smoke artifacts for local tests. Training launcher never uses this flag.")
    args = parser.parse_args()

    if not args.data_dir:
        print("[lc-val] ERROR: 需要 --data-dir 或 LC_DATA_DIR", file=sys.stderr)
        return 2

    data_dir = Path(args.data_dir).expanduser()
    import yaml

    recipe = yaml.safe_load(Path(args.recipe).read_text(encoding="utf-8"))
    length_cfg = recipe.get("length") or {}
    min_input = int(length_cfg.get("min_input_tokens", 8192))
    max_input = int(length_cfg.get("max_input_tokens", 32768))
    gates = (recipe.get("validation") or {}).get("gates") or {}
    max_subset_l1 = float(gates.get("max_subset_share_l1", 0.05))
    max_bucket_l1 = float(gates.get("max_bucket_share_l1", 0.08))
    min_cpt = float(gates.get("min_chars_per_token", 1.5))
    max_cpt = float(gates.get("max_chars_per_token", 8.0))
    min_per_subset = int((recipe.get("validation") or {}).get("min_per_subset", 0))
    allowed_subsets = {name for name, cfg in (recipe.get("subsets") or {}).items() if cfg.get("enabled", False)}
    banned_patterns = {p.lower() for p in ((recipe.get("decontaminate") or {}).get("drop_path_patterns") or [])}
    tokenizer = None
    if not args.allow_approx_token_counts:
        tokenizer = _load_tokenizer(args.tokenizer)
        if tokenizer is None and bool(length_cfg.get("require_tokenizer", False)):
            fail("this recipe requires --tokenizer or MODEL_PATH for exact token checks")

    train_files = _read_list(data_dir / "train_files.txt")
    probe_files = _read_list(data_dir / "probe_files.txt")
    val_files = _read_list(data_dir / "val_files.txt")
    if not train_files or not probe_files or not val_files:
        print("[lc-val] 结果: FAILED（缺 train、probe 或 val）", file=sys.stderr)
        return 1

    train_rows = _read_rows(train_files)
    probe_rows = _read_rows(probe_files)
    val_rows = _read_rows(val_files)
    if not train_rows or not probe_rows or not val_rows:
        fail(f"train({len(train_rows)}) / probe({len(probe_rows)}) / val({len(val_rows)}) 行数为 0")
        return 1 if not args.report_only else 0

    # ---------------------------------------------------------------- 行级
    for split, rows in (("train", train_rows), ("probe", probe_rows), ("val", val_rows)):
        for row in rows:
            info = row.get("extra_info") or {}
            sample_id = info.get("sample_id")
            subset = str(info.get("subset", ""))
            if row.get("data_source") != f"lc_{subset}":
                fail(f"[{split}] data_source={row.get('data_source')!r} 与 subset={subset!r} 不一致（sample={sample_id}）")
            if allowed_subsets and subset not in allowed_subsets:
                fail(f"[{split}] subset={subset!r} 不在 recipe 启用列表 {sorted(allowed_subsets)}")
            prompt = row.get("prompt")
            if not isinstance(prompt, list) or not prompt:
                fail(f"[{split}] prompt 必须是非空消息列表（sample={sample_id}）")
                continue
            roles = [message.get("role") for message in prompt if isinstance(message, dict)]
            if any(role not in {"system", "user"} for role in roles):
                fail(f"[{split}] prompt 只允许 system/user 角色（sample={sample_id}, roles={roles}）")
            if roles.count("user") != 1:
                fail(f"[{split}] prompt 必须恰好一条 user 消息（sample={sample_id}, roles={roles}）")
            if len(prompt) > 2:
                fail(f"[{split}] prompt 至多 system+user 两条（sample={sample_id}, n={len(prompt)}）")
            if any(not str(message.get("content", "")).strip() for message in prompt):
                fail(f"[{split}] prompt content 不能为空（sample={sample_id}）")

            ground_truth = (row.get("reward_model") or {}).get("ground_truth")
            if not isinstance(ground_truth, str) or not ground_truth.strip():
                fail(f"[{split}] ground_truth 必须是非空字符串（sample={sample_id}）")
                continue
            answer_type = str(info.get("answer_type", ""))
            if answer_type not in ALLOWED_ANSWER_TYPES:
                fail(f"[{split}] answer_type={answer_type!r} 非法（sample={sample_id}）")
            tokens = int(info.get("input_tokens") or 0)
            if not (min_input <= tokens <= max_input):
                fail(f"[{split}] input_tokens={tokens} 超出配方区间 [{min_input}, {max_input}]（sample={sample_id}）")
            text = _prompt_text(row)
            if tokens > 0:
                cpt = len(text) / tokens
                if not (min_cpt <= cpt <= max_cpt):
                    fail(
                        f"[{split}] chars/token={cpt:.2f} 超出 [{min_cpt}, {max_cpt}]，"
                        f"token 估算不可信（sample={sample_id}）"
                    )
            if answer_type in RETRIEVAL_ANSWER_TYPES and ground_truth not in text:
                fail(f"[{split}] 检索型答案 {answer_type} 未出现在上下文中（sample={sample_id}）")
            if not str(info.get("question", "")).strip():
                fail(f"[{split}] extra_info.question 为空（sample={sample_id}）")
            try:
                evidence = json.loads(str(info.get("evidence", "{}")))
            except json.JSONDecodeError:
                evidence = {}
                fail(f"[{split}] extra_info.evidence 不是合法 JSON（sample={sample_id}）")
            needs_judge = int(info.get("needs_judge") or 0)
            if (answer_type == "short_text") != bool(needs_judge):
                fail(f"[{split}] needs_judge 与 answer_type 不一致（sample={sample_id}）")
            if int(info.get("citation_required") or 0):
                citation_ids = evidence.get("citation_doc_ids", [])
                n_docs = int(info.get("n_docs") or 0)
                if not citation_ids or any(not isinstance(value, int) or value < 1 or value > n_docs for value in citation_ids):
                    fail(f"[{split}] citation_doc_ids 缺失或超出文档编号范围（sample={sample_id}）")
                if any(f"DOCUMENT {value}:" not in text for value in citation_ids):
                    fail(f"[{split}] 目标引用文档编号不在 prompt 中（sample={sample_id}）")

    if tokenizer is not None:
        rng = random.Random(20261214)
        strata: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
        for split, rows in (("train", train_rows), ("probe", probe_rows), ("val", val_rows)):
            for row in rows:
                info = row.get("extra_info") or {}
                strata.setdefault((split, str(info.get("bucket"))), []).append((split, row))
        for (_, bucket), candidates in sorted(strata.items()):
            rng.shuffle(candidates)
            for split, row in candidates[: max(1, args.token_recheck_per_bucket)]:
                info = row.get("extra_info") or {}
                exact = _chat_token_count(tokenizer, row.get("prompt") or [])
                stored = int(info.get("input_tokens") or 0)
                if exact != stored:
                    fail(
                        f"[{split}] stored input_tokens={stored}, tokenizer recheck={exact} "
                        f"(bucket={bucket}, sample={info.get('sample_id')})"
                    )

    # ---------------------------------------------------------------- 互斥
    splits = {"train": train_rows, "probe": probe_rows, "val": val_rows}
    ids = {name: {str((row.get("extra_info") or {}).get("sample_id")) for row in rows} for name, rows in splits.items()}
    for split_name, rows in splits.items():
        if len(ids[split_name]) != len(rows):
            fail(f"{split_name} 内部 sample_id 重复或缺失：{len(rows) - len(ids[split_name])} 条")
    for left_name, right_name in (("train", "probe"), ("train", "val"), ("probe", "val")):
        overlap = ids[left_name] & ids[right_name]
        if overlap:
            fail(f"{left_name} 与 {right_name} 有 {len(overlap)} 个 sample_id 重叠（示例 {sorted(overlap)[:3]}）")
    prompt_sets = {name: {_prompt_hash(row) for row in rows} for name, rows in splits.items()}
    for split_name, rows in splits.items():
        if len(prompt_sets[split_name]) != len(rows):
            fail(f"{split_name} 内部存在重复 prompt")
    prompt_overlap: set[str] = set()
    for left_name, right_name in (("train", "probe"), ("train", "val"), ("probe", "val")):
        overlap = prompt_sets[left_name] & prompt_sets[right_name]
        prompt_overlap |= overlap
        if overlap:
            fail(f"{left_name} 与 {right_name} 有 {len(overlap)} 个相同 prompt（内容泄漏）")

    # 上下文素材组互斥：同一条轨迹 / 同一组文件出的不同题目不能分在两侧，
    # 否则 val 只是「换个问法问同一份上下文」，指标偏乐观。
    group_sets = {name: {_group_key(row) for row in rows} for name, rows in splits.items()}
    group_overlap: set[str] = set()
    for left_name, right_name in (("train", "probe"), ("train", "val"), ("probe", "val")):
        overlap = group_sets[left_name] & group_sets[right_name]
        group_overlap |= overlap
        if overlap:
            fail(f"{left_name} 与 {right_name} 共享 {len(overlap)} 个上下文素材组（示例 {sorted(overlap)[:3]}）")

    source_sets: dict[str, set[str]] = {name: set() for name in splits}
    for split, rows in splits.items():
        for row in rows:
            info = row.get("extra_info") or {}
            try:
                evidence = json.loads(str(info.get("evidence") or "{}"))
            except json.JSONDecodeError:
                continue
            ids = evidence.get("source_ids") or evidence.get("docs") or evidence.get("files") or []
            source_sets[split].update(str(value) for value in ids)
    for left_name, right_name in (("train", "probe"), ("train", "val"), ("probe", "val")):
        overlap = source_sets[left_name] & source_sets[right_name]
        if overlap:
            fail(
                f"{left_name} 与 {right_name} 共享 {len(overlap)} 个来源素材 ID "
                f"（示例 {sorted(overlap)[:3]}）"
            )

    report_path = data_dir / "lc_data_report.json"
    data_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    curriculum_stage = bool(data_report.get("curriculum_stage"))
    if not curriculum_stage and not args.allow_incomplete_data:
        if data_report.get("incomplete_mixture"):
            fail("数据构建报告标记了 incomplete_mixture，禁止用于训练")
        if data_report.get("limit_per_subset"):
            fail("数据使用了 --limit-per-subset 冒烟限制，禁止用于训练")

    # ---------------------------------------------------------------- 分布
    train_subset, val_subset = _share(train_rows, "subset"), _share(val_rows, "subset")
    train_bucket, val_bucket = _share(train_rows, "bucket"), _share(val_rows, "bucket")
    subset_l1 = _l1_distance(train_subset, val_subset)
    bucket_l1 = _l1_distance(train_bucket, val_bucket)
    if not curriculum_stage and subset_l1 > max_subset_l1:
        fail(f"subset 占比偏差 L1={subset_l1} > 门禁 {max_subset_l1}（val 与 train 不同分布）")
    if not curriculum_stage and bucket_l1 > max_bucket_l1:
        fail(f"长度桶占比偏差 L1={bucket_l1} > 门禁 {max_bucket_l1}（val 与 train 长度分布不一致）")
    if curriculum_stage:
        print("[lc-val] 课程阶段的 train/val 配比有意不同，跳过同分布分布门禁")
    val_subset_counts = Counter(str((row.get("extra_info") or {}).get("subset")) for row in val_rows)
    if min_per_subset:
        for name, count in sorted(val_subset_counts.items()):
            if count < min_per_subset:
                warn(f"val 子集 {name} 只有 {count} 条 < min_per_subset={min_per_subset}")
    if len(val_rows) < 200:
        warn(f"val 只有 {len(val_rows)} 行，分布门禁的统计噪声很大（建议 >= 400）")

    # ---------------------------------------------------------------- 配比（实际 vs 配方目标）
    max_share_dev = float(gates.get("max_subset_share_deviation", 0.05))
    if not report_path.is_file():
        warn("缺少 lc_data_report.json，无法核对实际配比与配方目标")
    else:
        report = data_report
        if report.get("curriculum_stage"):
            print(f"[lc-val] 检测到 curriculum stage={report.get('phase')}，按课程抽样豁免子集目标配比门禁")
        elif report.get("limit_per_subset"):
            warn("构建时使用了 --limit-per-subset，配比被截断，跳过配比门禁")
        else:
            targets = {
                name: float(cfg.get("target_share", 0.0))
                for name, cfg in (report.get("subsets") or {}).items()
                if cfg.get("status") == "ok"
            }
            for name, target in sorted(targets.items()):
                actual = train_subset.get(name, 0.0)
                if abs(actual - target) > max_share_dev:
                    fail(f"子集 {name} 实际占比 {actual:.3f} 偏离配方目标 {target:.3f} > 门禁 {max_share_dev}")
            expected_total = int(report.get("total_train_target") or 0)
            if expected_total and len(train_rows) < 0.8 * expected_total:
                warn(f"train 只有 {len(train_rows)} 行 < 目标 {expected_total} 的 80%（素材不足或题型不可达）")

    # ---------------------------------------------------------------- 去污染
    hits = 0
    for split, rows in splits.items():
        for row in rows:
            info = row.get("extra_info") or {}
            evidence = str(info.get("evidence", "")).lower()
            if any(pattern in evidence for pattern in banned_patterns):
                hits += 1
                fail(f"[{split}] evidence 命中禁用模式（sample={info.get('sample_id')}）")
                continue
    if not banned_patterns:
        warn("recipe.decontaminate.drop_path_patterns 为空，没有启用路径级污染排除")

    # ---------------------------------------------------------------- 汇总
    print("[lc-val] 子集分布（rows / share）")
    for name in sorted(set(train_subset) | set(val_subset)):
        tr = sum(1 for row in train_rows if (row.get("extra_info") or {}).get("subset") == name)
        va = val_subset_counts.get(name, 0)
        print(f"[lc-val]   {name:<20} train={tr:>6} ({train_subset.get(name, 0):>6.2%})  val={va:>5} ({val_subset.get(name, 0):>6.2%})")
    print("[lc-val] 长度桶分布（rows / share）")
    for name in sorted(set(train_bucket) | set(val_bucket)):
        tr = sum(1 for row in train_rows if (row.get("extra_info") or {}).get("bucket") == name)
        va = sum(1 for row in val_rows if (row.get("extra_info") or {}).get("bucket") == name)
        print(f"[lc-val]   {name:<20} train={tr:>6} ({train_bucket.get(name, 0):>6.2%})  val={va:>5} ({val_bucket.get(name, 0):>6.2%})")
    answer_types = Counter(str((row.get("extra_info") or {}).get("answer_type")) for row in train_rows)
    print(f"[lc-val] answer_type: {dict(sorted(answer_types.items()))}")
    kind_counter: Counter[str] = Counter()
    for row in train_rows:
        info = row.get("extra_info") or {}
        try:
            kind = json.loads(str(info.get("evidence") or "{}")).get("kind", "-")
        except json.JSONDecodeError:
            kind = "-"
        kind_counter[f"{info.get('subset')}/{kind}"] += 1
    print(f"[lc-val] 题型分布: {dict(sorted(kind_counter.items()))}")
    print(f"[lc-val] 分布匹配：subset L1={subset_l1}（门禁 {max_subset_l1}），bucket L1={bucket_l1}（门禁 {max_bucket_l1}）")
    print(
        f"[lc-val] train/probe/val 互斥：prompt 内容重叠={len(prompt_overlap)}，"
        f"素材组重叠={len(group_overlap)}，去污染命中={hits}"
    )

    if HARD and not args.report_only:
        print(f"[lc-val] 结果: FAILED（{len(HARD)} 项门禁）", file=sys.stderr)
        return 1
    print(f"[lc-val] 结果: {'PASS' if not HARD else 'FAILED(仅报告)'}（{len(WARN)} 条告警）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

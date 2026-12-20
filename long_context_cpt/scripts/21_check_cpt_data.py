#!/usr/bin/env python3
"""Data gate for long-context CPT parquet produced by 20_build_cpt_data.py.

Checks:
  * report/file manifest and sha256 hashes;
  * parquet schema, row counts, token totals, non-empty license;
  * message structure, loss_mode, agentic tool-call/observation validity;
  * no duplicate content across splits, no train/val group overlap;
  * sampled token recount with the exact training tokenizer;
  * mixture shares vs recipe and per-row min/max token limits;
  * rejects smoke/partial/approximate builds and budget overrides.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cpt_reward  # noqa: E402


class CheckError(RuntimeError):
    pass


def _load_builder():
    path = SCRIPT_DIR / "20_build_cpt_data.py"
    spec = importlib.util.spec_from_file_location("cpt_builder_for_check", path)
    if spec is None or spec.loader is None:
        raise CheckError(f"cannot load builder module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["cpt_builder_for_check"] = module
    spec.loader.exec_module(module)
    return module


def _required_columns() -> set[str]:
    return {
        "id", "source", "category", "source_id", "group_id", "loss_mode",
        "messages_json", "tools_json", "input_tokens", "length_bucket",
        "license", "url", "content_hash", "metadata_json",
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_data_dir(
    data_dir: Path,
    *,
    tokenizer: Any = None,
    recipe: dict[str, Any] | None = None,
    sample_per_bucket: int = 8,
    allow_nonproduction: bool = False,
) -> dict[str, Any]:
    builder = _load_builder()
    failures: list[str] = []
    warnings: list[str] = []
    data_dir = Path(data_dir)
    report_path = data_dir / "cpt_data_report.json"
    if not report_path.is_file():
        return {"ok": False, "failures": [f"missing report: {report_path}"], "warnings": [], "summary": {}}
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"ok": False, "failures": [f"invalid report JSON: {exc}"], "warnings": [], "summary": {}}

    stage = report.get("stage") or {}
    stage_name = str(stage.get("name") or "")
    max_tokens = int(stage.get("max_tokens") or 0)

    if not allow_nonproduction:
        if report.get("incomplete"):
            failures.append("report is incomplete/partial and cannot be used for training")
        if report.get("approximate_tokens"):
            failures.append("approximate token counts are not allowed for training data")
        if report.get("budget_overridden"):
            failures.append("budget override build is not allowed for training data")
    if report.get("incomplete"):
        failures.append("source mixture is incomplete: " + json.dumps(report.get("deficits") or [], ensure_ascii=False))

    if recipe is not None:
        stages = recipe.get("stages") or {}
        if stage_name not in stages:
            failures.append(f"report stage {stage_name!r} not in recipe")
        else:
            expected = stages[stage_name]
            if int(expected.get("max_tokens", -1)) != max_tokens:
                failures.append(f"stage max_tokens mismatch: report={max_tokens} recipe={expected.get('max_tokens')}")
            if not allow_nonproduction and int(report.get("stage", {}).get("total_train_tokens_target", -1)) != int(expected.get("total_train_tokens", -2)):
                failures.append("stage total_train_tokens does not match recipe (budget override?)")
        validation = recipe.get("validation") or {}
    else:
        validation = {}
    require_license = bool(validation.get("require_license", True))
    require_all = bool(validation.get("require_all_categories", True))
    min_rows_per_category = int(validation.get("min_rows_per_category", 1))
    max_dev = float(validation.get("max_category_share_deviation", 0.03))
    max_val_dev = float(validation.get("max_val_category_share_deviation", 0.05))
    order = list((recipe or {}).get("categories", {}).get("order") or (report.get("categories") or {}).get("order") or [])
    target_shares = {
        key: float(value)
        for key, value in (((recipe or {}).get("categories") or {}).get("shares") or (report.get("categories") or {}).get("target_shares") or {}).items()
    }
    drop_patterns = list((recipe or {}).get("decontamination", {}).get("drop_path_patterns") or [])
    validation_rules = (recipe or {}).get("filters") or {}

    adapter = None
    if tokenizer is not None:
        adapter = builder.TokenAdapter(tokenizer, require_tokenizer=True)
    elif not allow_nonproduction:
        failures.append("tokenizer is required to verify token counts")

    schema_columns = _required_columns()
    split_tokens: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}
    split_rows: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}
    split_buckets: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}
    split_loss: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}
    content_hashes: dict[str, set[str]] = {"train": set(), "val": set()}
    group_ids: dict[str, set[str]] = {"train": set(), "val": set()}
    samples: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    total_tokens_seen = 0
    total_rows_seen = 0

    for split in ("train", "val"):
        list_path = data_dir / f"{split}_files.txt"
        if not list_path.is_file():
            failures.append(f"missing {list_path}")
            continue
        listed = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        report_entries = (report.get("files") or {}).get(split) or []
        report_by_name = {entry.get("name"): entry for entry in report_entries}
        listed_by_name = {Path(item).name: item for item in listed}
        if set(report_by_name) != set(listed_by_name):
            failures.append(f"{split} file list differs from report: listed={sorted(listed_by_name)} report={sorted(report_by_name)}")
        for name, listed_path in listed_by_name.items():
            entry = report_by_name.get(name)
            path = Path(listed_path)
            if not path.is_file():
                path = data_dir / split / name
            if not path.is_file():
                failures.append(f"{split} parquet missing: {listed_path}")
                continue
            actual_sha = _file_sha256(path)
            if entry is None:
                failures.append(f"{split} file {name} is not in report")
            elif entry.get("sha256") != actual_sha:
                failures.append(f"{name}: sha256 mismatch")
            try:
                parquet = pq.ParquetFile(path)
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{name}: cannot read parquet: {exc}")
                continue
            columns = set(parquet.schema_arrow.names)
            missing = sorted(schema_columns - columns)
            if missing:
                failures.append(f"{name}: missing columns {missing}")
                continue
            file_rows = 0
            file_tokens = 0
            for batch in parquet.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    file_rows += 1
                    total_rows_seen += 1
                    tokens = int(row.get("input_tokens") or 0)
                    file_tokens += tokens
                    total_tokens_seen += tokens
                    category = str(row.get("category") or "")
                    split_tokens[split][category] += tokens
                    split_rows[split][category] += 1
                    split_buckets[split][str(row.get("length_bucket"))] += tokens
                    split_loss[split][str(row.get("loss_mode"))] += 1
                    if order and category not in order:
                        failures.append(f"{name}: unknown category {category!r}")
                    if max_tokens and tokens > max_tokens:
                        failures.append(f"{name}: row {row.get('id')} tokens={tokens} > stage max {max_tokens}")
                    if tokens <= 0:
                        failures.append(f"{name}: row {row.get('id')} has non-positive tokens")
                    if require_license and not str(row.get("license") or "").strip():
                        failures.append(f"{name}: row {row.get('id')} missing license metadata")
                    for pattern in drop_patterns:
                        haystack = " ".join(str(row.get(key) or "") for key in ("source_id", "url", "id")).lower()
                        if str(pattern).lower() in haystack:
                            failures.append(f"{name}: row {row.get('id')} matches decontamination pattern {pattern!r}")
                            break
                    content_hash = str(row.get("content_hash") or "")
                    if content_hash in content_hashes[split]:
                        failures.append(f"{name}: duplicate content_hash {content_hash} in {split}")
                    content_hashes[split].add(content_hash)
                    group_id = str(row.get("group_id") or "")
                    group_ids[split].add(group_id)
                    try:
                        messages = json.loads(row.get("messages_json") or "null")
                        tools = json.loads(row.get("tools_json") or "null") if row.get("tools_json") else None
                    except json.JSONDecodeError as exc:
                        failures.append(f"{name}: row {row.get('id')} invalid JSON: {exc}")
                        continue
                    if not isinstance(messages, list) or not messages:
                        failures.append(f"{name}: row {row.get('id')} messages must be a non-empty list")
                        continue
                    for message in messages:
                        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
                            failures.append(f"{name}: row {row.get('id')} invalid message role")
                            break
                    loss_mode = row.get("loss_mode")
                    if loss_mode == "full_text":
                        if len(messages) != 1 or messages[0].get("role") != "assistant":
                            failures.append(f"{name}: row {row.get('id')} full_text must be one assistant document")
                    elif loss_mode == "assistant_only":
                        if not any(message.get("role") == "assistant" for message in messages):
                            failures.append(f"{name}: row {row.get('id')} assistant_only has no assistant message")
                    else:
                        failures.append(f"{name}: row {row.get('id')} unknown loss_mode {loss_mode!r}")
                    if category == "agentic":
                        rules = validation_rules.get("agentic") or {}
                        ok, diagnostics = cpt_reward.validate_trajectory(
                            messages,
                            tools,
                            min_assistant_turns=int(rules.get("min_assistant_turns", 1)),
                            max_assistant_turns=int(rules.get("max_assistant_turns", 25)),
                            min_tool_calls=int(rules.get("min_tool_calls", 1)),
                            require_resolved=bool(rules.get("require_resolved", False)),
                            drop_error_tool_response=bool(rules.get("drop_error_tool_response", True)),
                        )
                        if not ok:
                            failures.append(f"{name}: row {row.get('id')} invalid agentic trajectory: {diagnostics['errors'][:3]}")
                    bucket = str(row.get("length_bucket") or "")
                    if len(samples[(split, bucket)]) < max(0, sample_per_bucket):
                        samples[(split, bucket)].append({
                            "name": name, "id": row.get("id"), "input_tokens": tokens,
                            "messages": messages, "tools": tools,
                        })
            if entry is not None:
                if file_rows != int(entry.get("rows", -1)):
                    failures.append(f"{name}: row count {file_rows} != report {entry.get('rows')}")
                if file_tokens != int(entry.get("tokens", -1)):
                    failures.append(f"{name}: token sum {file_tokens} != report {entry.get('tokens')}")

    overlap_hashes = content_hashes["train"] & content_hashes["val"]
    if overlap_hashes:
        failures.append(f"{len(overlap_hashes)} content hashes appear in both train and val")
    overlap_groups = group_ids["train"] & group_ids["val"]
    if overlap_groups:
        failures.append(f"{len(overlap_groups)} group_ids appear in both train and val")

    # Re-count sampled rows with the exact tokenizer and compare.
    recount_checked = 0
    if adapter is not None:
        for (split, bucket), rows in samples.items():
            for item in rows:
                recount_checked += 1
                try:
                    actual = adapter.count_messages(item["messages"], tools=item["tools"])
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{item['name']}: row {item['id']} recount failed: {exc}")
                    continue
                if actual != int(item["input_tokens"]):
                    failures.append(
                        f"{item['name']}: row {item['id']} tokens={item['input_tokens']} but tokenizer recount={actual}"
                    )

    actual_shares: dict[str, dict[str, float]] = {}
    for split in ("train", "val"):
        total = sum(split_tokens[split].values())
        shares = {category: round(split_tokens[split].get(category, 0) / total, 6) if total else 0.0 for category in order}
        actual_shares[split] = shares
        if require_all:
            for category in order:
                if split_tokens[split].get(category, 0) <= 0:
                    failures.append(f"{split}: category {category!r} has no data")
                if split_rows[split].get(category, 0) < min_rows_per_category:
                    failures.append(f"{split}: category {category!r} rows below {min_rows_per_category}")
        limit = max_dev if split == "train" else max_val_dev
        for category in order:
            target = float(target_shares.get(category, 0.0))
            deviation = abs(shares.get(category, 0.0) - target)
            if deviation > limit + 1e-9:
                failures.append(
                    f"{split}: category {category!r} share={shares.get(category, 0.0):.4f} "
                    f"target={target:.4f} deviation={deviation:.4f} > {limit}"
                )
    if report.get("totals", {}).get("train_tokens") != sum(split_tokens["train"].values()):
        failures.append("report train token total does not match parquet contents")
    if report.get("totals", {}).get("val_tokens") != sum(split_tokens["val"].values()):
        failures.append("report val token total does not match parquet contents")

    summary = {
        "stage": stage_name,
        "max_tokens": max_tokens,
        "rows_seen": total_rows_seen,
        "tokens_seen": total_tokens_seen,
        "train_shares": actual_shares["train"],
        "val_shares": actual_shares["val"],
        "loss_modes": {split: dict(split_loss[split]) for split in ("train", "val")},
        "length_buckets": {split: dict(split_buckets[split]) for split in ("train", "val")},
        "recount_checked": recount_checked,
    }
    return {"ok": not failures, "failures": failures, "warnings": warnings, "summary": summary}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--recipe", default=str(Path(__file__).resolve().parents[1] / "configs" / "cpt_recipe.yaml"))
    parser.add_argument("--sample-per-bucket", type=int, default=None)
    parser.add_argument("--allow-nonproduction", action="store_true", help="allow smoke/approximate/partial builds (never for training)")
    args = parser.parse_args()
    try:
        builder = _load_builder()
        recipe = builder.load_recipe(Path(args.recipe))
        tokenizer = builder.load_tokenizer(args.tokenizer)
        sample = args.sample_per_bucket
        if sample is None:
            sample = int((recipe.get("validation") or {}).get("sample_rows_per_bucket", 8))
        result = check_data_dir(
            Path(args.data_dir),
            tokenizer=tokenizer,
            recipe=recipe,
            sample_per_bucket=sample,
            allow_nonproduction=args.allow_nonproduction,
        )
    except (CheckError, Exception) as exc:  # noqa: BLE001 - CLI must fail closed
        print(f"[cpt-check] ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

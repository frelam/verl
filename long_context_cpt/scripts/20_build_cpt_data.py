#!/usr/bin/env python3
"""Build long-context CPT parquet shards from normalized JSONL sources.

Pipeline:
  normalized JSONL -> filter/verify/dedup/decontaminate -> token-count ->
  stage-aware mixture selection -> train/val parquet shards + report.

Loss modes consumed by scripts/cpt_dataset.py:
  * full_text:       raw math/logic/natural documents, wrapped as one assistant
                     message so the existing SFT trainer trains every content token;
  * assistant_only:  instruction-style CoT and agentic trajectories, where
                     MultiTurnSFTDataset masks system/user/tool tokens.

No self-generated replay is part of this recipe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cpt_reward  # noqa: E402

DATA_SOURCE_PREFIX = "cpt_"
ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


class BuildError(RuntimeError):
    pass


# ---------------------------------------------------------------- config helpers
def _load_yaml(path: Path, label: str) -> dict[str, Any]:
    import yaml

    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BuildError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise BuildError(f"{label} must be a mapping: {path}")
    return value


def load_recipe(path: Path) -> dict[str, Any]:
    recipe = _load_yaml(path, "recipe")
    shares = (recipe.get("categories") or {}).get("shares") or {}
    order = (recipe.get("categories") or {}).get("order") or []
    if not order or set(order) != set(shares):
        raise BuildError("categories.order and categories.shares must contain the same categories")
    total = sum(float(value) for value in shares.values())
    if abs(total - 1.0) > 1e-6:
        raise BuildError(f"category shares must sum to 1.0, got {total}")
    if "replay" in shares:
        raise BuildError("replay category is not allowed in this CPT recipe")
    if not recipe.get("stages"):
        raise BuildError("recipe needs stages")
    return recipe


def load_sources(path: Path) -> list[dict[str, Any]]:
    config = _load_yaml(path, "sources config")
    sources = config.get("sources")
    if not isinstance(sources, list):
        raise BuildError("sources config must contain a sources list")
    return sources


# ---------------------------------------------------------------- tokenizer
class TokenAdapter:
    def __init__(self, tokenizer: Any = None, chars_per_token: float = 3.6, require_tokenizer: bool = False):
        self.tokenizer = tokenizer
        self.chars_per_token = max(0.1, float(chars_per_token))
        self.require_tokenizer = bool(require_tokenizer)
        self.exact = tokenizer is not None
        if tokenizer is None and self.require_tokenizer:
            raise BuildError("recipe requires the exact training tokenizer; pass --tokenizer")

    def count_messages(self, messages: list[dict[str, Any]], tools: Any = None) -> int:
        if self.tokenizer is not None:
            try:
                encoded = self.tokenizer.apply_chat_template(
                    messages,
                    tools=tools,
                    tokenize=True,
                    add_generation_prompt=False,
                )
            except Exception as exc:  # noqa: BLE001
                raise BuildError(f"training chat template rejected a row: {exc}") from exc
            if isinstance(encoded, dict):
                encoded = encoded.get("input_ids")
            if isinstance(encoded, (list, tuple)) and encoded and isinstance(encoded[0], (list, tuple)):
                encoded = encoded[0]
            if hasattr(encoded, "tolist"):
                encoded = encoded.tolist()
            try:
                return len(encoded)
            except TypeError as exc:
                raise BuildError(f"chat template returned non-sized token ids: {type(encoded)}") from exc
        chars = 64
        for message in messages:
            chars += len(str(message.get("content") or ""))
            if message.get("tool_calls"):
                chars += len(json.dumps(message["tool_calls"], ensure_ascii=False))
        if tools:
            chars += len(json.dumps(tools, ensure_ascii=False))
        return max(1, int(round(chars / self.chars_per_token)))

    def identity(self) -> str:
        if self.tokenizer is None:
            return "approx"
        name = getattr(self.tokenizer, "name_or_path", None) or type(self.tokenizer).__name__
        return str(name)


def load_tokenizer(path: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise BuildError("install transformers to use the exact training tokenizer") from exc
    try:
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except Exception as exc:  # noqa: BLE001
        raise BuildError(f"cannot load tokenizer {path}: {exc}") from exc


# ---------------------------------------------------------------- row helpers
def canonical_messages(messages: Any) -> list[dict[str, Any]] | None:
    if not isinstance(messages, list) or not messages:
        return None
    output: list[dict[str, Any]] = []
    for item in messages:
        if not isinstance(item, dict):
            return None
        role = item.get("role")
        if role not in ALLOWED_ROLES:
            return None
        content = item.get("content")
        if content is not None and not isinstance(content, str):
            return None
        message: dict[str, Any] = {"role": role, "content": content}
        if item.get("tool_calls") is not None:
            if not isinstance(item["tool_calls"], list):
                return None
            message["tool_calls"] = item["tool_calls"]
        if item.get("tool_call_ids") is not None:
            if not isinstance(item["tool_call_ids"], list):
                return None
            message["tool_call_ids"] = [str(value) for value in item["tool_call_ids"]]
        for key in ("tool_call_id", "name", "error_tool_response"):
            if item.get(key) is not None:
                message[key] = item[key]
        output.append(message)
    return output


def _content_hash(messages: list[dict[str, Any]], loss_mode: str) -> str:
    if loss_mode == "full_text":
        text = re.sub(r"\s+", " ", str(messages[0].get("content") or "")).strip()
        payload = "text:" + text
    else:
        payload = "messages:" + json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_decontaminated(row: dict[str, Any], patterns: list[str]) -> str | None:
    haystack = " ".join(
        str(row.get(key) or "") for key in ("id", "source_id", "url", "title", "path", "instance_id")
    ).lower()
    for pattern in patterns:
        if pattern and str(pattern).lower() in haystack:
            return str(pattern)
    return None


def _bucket_for(tokens: int, buckets: list[dict[str, Any]]) -> str | None:
    for index, bucket in enumerate(buckets):
        low, high = int(bucket["min"]), int(bucket["max"])
        if index == len(buckets) - 1:
            if low <= tokens <= high:
                return str(bucket["name"])
        elif low <= tokens < high:
            return str(bucket["name"])
    return None


def prepare_row(
    raw: dict[str, Any],
    source: dict[str, Any],
    category: str,
    recipe: dict[str, Any],
    stage: dict[str, Any],
    adapter: TokenAdapter,
) -> tuple[dict[str, Any] | None, str]:
    """Return (normalized record without split, drop reason)."""
    filters = (recipe.get("filters") or {}).get(category) or {}
    patterns = (recipe.get("decontamination") or {}).get("drop_path_patterns") or []
    matched = _is_decontaminated(raw, patterns)
    if matched:
        return None, "decontaminated"

    tools = raw.get("tools")
    if tools is not None and not isinstance(tools, list):
        tools = None

    if raw.get("messages") is not None:
        messages = canonical_messages(raw.get("messages"))
        if messages is None:
            return None, "invalid_messages"
        if not any(message["role"] == "assistant" for message in messages):
            return None, "no_assistant_message"
        loss_mode = "assistant_only"
    elif raw.get("text") is not None:
        text = str(raw.get("text") or "").strip()
        if not text:
            return None, "empty_text"
        messages = [{"role": "assistant", "content": text}]
        tools = None
        loss_mode = "full_text"
    else:
        return None, "missing_text_or_messages"

    if category == "agentic":
        min_assistant = int(filters.get("min_assistant_turns", 1))
        max_assistant = int(filters.get("max_assistant_turns", 25))
        min_tool_calls = int(filters.get("min_tool_calls", 1))
        require_resolved = bool(source.get("require_resolved", filters.get("require_resolved", False)))
        ok, diagnostics = cpt_reward.validate_trajectory(
            messages,
            tools,
            min_assistant_turns=min_assistant,
            max_assistant_turns=max_assistant,
            min_tool_calls=min_tool_calls,
            require_resolved=require_resolved,
            resolved=raw.get("resolved"),
            drop_error_tool_response=bool(filters.get("drop_error_tool_response", True)),
            record=raw,
        )
        if not ok:
            return None, "agentic_invalid"

    if filters.get("verify_answers") and raw.get("answer") is not None:
        assistant_texts = [
            str(message.get("content") or "")
            for message in messages
            if message["role"] == "assistant" and message.get("content")
        ]
        if not assistant_texts:
            return None, "answer_verification_failed"
        answer_type = str(raw.get("answer_type") or "auto")
        if not cpt_reward.verify_answer(assistant_texts[-1], str(raw.get("answer")), answer_type):
            return None, "answer_verification_failed"

    tokens = adapter.count_messages(messages, tools=tools)
    min_tokens = max(int(recipe.get("min_tokens", 1)), int(filters.get("min_tokens", recipe.get("min_tokens", 1))))
    if tokens < min_tokens:
        return None, "too_short"
    if tokens > int(stage["max_tokens"]):
        return None, "too_long"

    bucket = _bucket_for(tokens, stage.get("length_buckets") or [])
    if bucket is None:
        return None, "outside_length_buckets"

    license_value = str(raw.get("license") or source.get("license") or "").strip()
    if not license_value:
        raise BuildError(f"source {source.get('name')} / row {raw.get('id')} has no license metadata")

    content_hash = _content_hash(messages, loss_mode)
    source_id = str(raw.get("source_id") or raw.get("id") or raw.get("url") or content_hash)[:512]
    group_key = f"{source.get('name')}:{source_id}"
    return {
        "id": f"{source.get('name')}-{content_hash[:16]}",
        "source": str(source.get("name")),
        "category": category,
        "source_id": source_id,
        "group_id": group_key,
        "loss_mode": loss_mode,
        "messages_json": json.dumps(messages, ensure_ascii=False),
        "tools_json": json.dumps(tools, ensure_ascii=False) if tools is not None else None,
        "input_tokens": int(tokens),
        "length_bucket": bucket,
        "license": license_value,
        "url": str(raw.get("url") or ""),
        "content_hash": content_hash,
        "metadata_json": json.dumps({
            "source_row": raw.get("source_row"),
            "resolved": raw.get("resolved"),
            "answer": raw.get("answer"),
            "answer_type": raw.get("answer_type"),
            "trajectory_family": raw.get("trajectory_family"),
            "domain": raw.get("domain"),
            "difficulty": raw.get("difficulty"),
        }, ensure_ascii=False),
    }, "ok"


def _split_for_group(group_key: str, val_ratio: float) -> str:
    val_permille = int(round(float(val_ratio) * 1000))
    if val_permille <= 0:
        return "train"
    digest = hashlib.sha256(group_key.encode("utf-8")).hexdigest()
    value = int(digest[:8], 16) % 1000
    return "val" if value < val_permille else "train"


# ---------------------------------------------------------------- output
def output_schema() -> pa.Schema:
    return pa.schema([
        ("id", pa.string()),
        ("source", pa.string()),
        ("category", pa.string()),
        ("source_id", pa.string()),
        ("group_id", pa.string()),
        ("loss_mode", pa.string()),
        ("messages_json", pa.string()),
        ("tools_json", pa.string()),
        ("input_tokens", pa.int64()),
        ("length_bucket", pa.string()),
        ("license", pa.string()),
        ("url", pa.string()),
        ("content_hash", pa.string()),
        ("metadata_json", pa.string()),
    ])


class ShardedParquetWriter:
    def __init__(self, out_dir: Path, split: str, shard_tokens: int):
        self.out_dir = out_dir / split
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.split = split
        self.shard_tokens = max(1, int(shard_tokens))
        self.buffer: list[dict[str, Any]] = []
        self.buffer_tokens = 0
        self.index = 0
        self.files: list[dict[str, Any]] = []
        self.schema = output_schema()

    def add(self, row: dict[str, Any]) -> None:
        self.buffer.append(row)
        self.buffer_tokens += int(row["input_tokens"])
        if self.buffer_tokens >= self.shard_tokens:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        path = self.out_dir / f"{self.split}-{self.index:05d}.parquet"
        table = pa.Table.from_pylist(self.buffer, schema=self.schema)
        pq.write_table(table, path, compression="zstd")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.files.append({
            "name": path.name,
            "path": str(path.resolve()),
            "rows": len(self.buffer),
            "tokens": int(self.buffer_tokens),
            "sha256": digest,
        })
        self.index += 1
        self.buffer = []
        self.buffer_tokens = 0


# ---------------------------------------------------------------- source streams
class _SourceStream:
    def __init__(self, source: dict[str, Any], path: Path):
        self.source = source
        self.path = path
        self.handle = path.open(encoding="utf-8")
        self.weight = max(0.000001, float(source.get("weight", 1.0)))
        self.current_weight = 0.0
        self.exhausted = False
        self.line_number = 0

    def next(self) -> dict[str, Any] | None:
        if self.exhausted:
            return None
        while True:
            line = self.handle.readline()
            if not line:
                self.exhausted = True
                self.close()
                return None
            self.line_number += 1
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value

    def close(self) -> None:
        try:
            self.handle.close()
        except Exception:  # noqa: BLE001
            pass


def _choose_stream(streams: list[_SourceStream]) -> _SourceStream:
    total = sum(stream.weight for stream in streams)
    for stream in streams:
        stream.current_weight += stream.weight
    chosen = max(streams, key=lambda stream: stream.current_weight)
    chosen.current_weight -= total
    return chosen


def _target_quotas(recipe: dict[str, Any], stage: dict[str, Any], target_tokens: int | None) -> tuple[int, int, bool]:
    stage_target = int(stage["total_train_tokens"])
    budget_overridden = target_tokens is not None and int(target_tokens) != stage_target
    train_total = int(target_tokens) if target_tokens is not None else stage_target
    val_total = int(round(train_total * float(recipe.get("val_ratio", 0.0))))
    return train_total, val_total, budget_overridden


def build_dataset(
    recipe: dict[str, Any],
    sources: list[dict[str, Any]],
    raw_dir: Path,
    out_dir: Path,
    stage_name: str,
    *,
    tokenizer: Any = None,
    target_tokens: int | None = None,
    allow_approx_token_counts: bool = False,
    allow_partial: bool = False,
) -> dict[str, Any]:
    stages = recipe.get("stages") or {}
    if stage_name not in stages:
        raise BuildError(f"unknown stage {stage_name!r}; available: {sorted(stages)}")
    stage = stages[stage_name]
    order = list(recipe["categories"]["order"])
    shares = {name: float(value) for name, value in recipe["categories"]["shares"].items()}
    require_tokenizer = bool(recipe.get("require_tokenizer", True))
    adapter = TokenAdapter(
        tokenizer,
        chars_per_token=float(recipe.get("chars_per_token", 3.6)),
        require_tokenizer=require_tokenizer and not allow_approx_token_counts,
    )
    train_total, val_total, budget_overridden = _target_quotas(recipe, stage, target_tokens)
    split_targets = {"train": train_total, "val": val_total}
    category_quotas: dict[str, dict[str, int]] = {"train": {}, "val": {}}
    for split, total in split_targets.items():
        allocated = 0
        for index, category in enumerate(order):
            if index == len(order) - 1:
                quota = max(0, total - allocated)
            else:
                quota = int(round(total * shares[category]))
            category_quotas[split][category] = quota
            allocated += quota

    sources_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source in sources:
        if not source.get("enabled", False):
            continue
        category = source.get("category")
        if category not in shares:
            raise BuildError(f"source {source.get('name')} has unknown category {category!r}")
        path = raw_dir / f"{source.get('name')}.jsonl"
        if not path.is_file():
            raise BuildError(
                f"missing normalized source file for enabled source {source.get('name')}: {path} "
                "(run 10_fetch_cpt_sources.py first)"
            )
        sources_by_category[category].append(source)

    out_dir.mkdir(parents=True, exist_ok=True)
    shard_tokens = int(recipe.get("shard_tokens", 20_000_000))
    writers = {
        "train": ShardedParquetWriter(out_dir, "train", shard_tokens),
        "val": ShardedParquetWriter(out_dir, "val", shard_tokens),
    }
    split_category_tokens: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}
    split_category_rows: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}
    split_bucket_tokens: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}
    split_loss_modes: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}
    source_stats: dict[str, Counter[str]] = defaultdict(Counter)
    counters: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    quotas_left = {split: dict(values) for split, values in category_quotas.items()}

    # Read sources per category with smooth weighted round-robin.  Since each
    # category owns disjoint quotas, iterating categories sequentially avoids
    # holding all category streams open at once.
    for category in order:
        streams = [
            _SourceStream(source, raw_dir / f"{source.get('name')}.jsonl")
            for source in sources_by_category.get(category, [])
        ]
        try:
            while streams and any(quotas_left[split][category] > 0 for split in ("train", "val")):
                stream = _choose_stream(streams)
                raw = stream.next()
                if raw is None:
                    streams.remove(stream)
                    continue
                counters["read_rows"] += 1
                source_stats[str(stream.source.get("name"))]["read_rows"] += 1
                record, reason = prepare_row(raw, stream.source, category, recipe, stage, adapter)
                if record is None:
                    counters["dropped_rows"] += 1
                    drop_reasons[reason] += 1
                    source_stats[str(stream.source.get("name"))][f"drop:{reason}"] += 1
                    continue
                content_hash = record["content_hash"]
                if content_hash in seen_hashes:
                    counters["duplicate_rows"] += 1
                    source_stats[str(stream.source.get("name"))]["drop:duplicate"] += 1
                    continue
                split = _split_for_group(record["group_id"], float(recipe.get("val_ratio", 0.0)))
                if quotas_left[split][category] <= 0:
                    counters["quota_full"] += 1
                    continue
                seen_hashes.add(content_hash)
                quotas_left[split][category] -= record["input_tokens"]
                record["_split"] = split
                row = {key: record[key] for key in output_schema().names}
                writers[split].add(row)
                split_category_tokens[split][category] += record["input_tokens"]
                split_category_rows[split][category] += 1
                split_bucket_tokens[split][record["length_bucket"]] += record["input_tokens"]
                split_loss_modes[split][record["loss_mode"]] += 1
                source_stats[str(stream.source.get("name"))]["kept_rows"] += 1
                source_stats[str(stream.source.get("name"))]["kept_tokens"] += record["input_tokens"]
                counters["kept_rows"] += 1
        finally:
            for stream in streams:
                stream.close()

    for writer in writers.values():
        writer.flush()

    deficits = []
    for split in ("train", "val"):
        for category in order:
            if quotas_left[split][category] > 0:
                deficits.append({
                    "split": split,
                    "category": category,
                    "unfilled_tokens": int(quotas_left[split][category]),
                    "target_tokens": int(category_quotas[split][category]),
                })

    files = {split: writers[split].files for split in ("train", "val")}
    for split in ("train", "val"):
        (out_dir / f"{split}_files.txt").write_text(
            "\n".join(entry["path"] for entry in files[split]) + ("\n" if files[split] else ""),
            encoding="utf-8",
        )

    def shares_for(tokens: Counter[str], total: int) -> dict[str, float]:
        if total <= 0:
            return {category: 0.0 for category in order}
        return {category: round(tokens.get(category, 0) / total, 6) for category in order}

    split_totals = {
        split: int(sum(split_category_tokens[split].values())) for split in ("train", "val")
    }
    report: dict[str, Any] = {
        "version": 1,
        "stage": {
            "name": stage_name,
            "max_tokens": int(stage["max_tokens"]),
            "total_train_tokens_target": train_total,
            "total_val_tokens_target": val_total,
            "length_buckets": stage.get("length_buckets") or [],
        },
        "budget_overridden": bool(budget_overridden),
        "approximate_tokens": not adapter.exact,
        "incomplete": bool(deficits),
        "deficits": deficits,
        "tokenizer": {"exact": adapter.exact, "identity": adapter.identity()},
        "categories": {
            "order": order,
            "target_shares": shares,
            "train_tokens": {category: int(split_category_tokens["train"].get(category, 0)) for category in order},
            "val_tokens": {category: int(split_category_tokens["val"].get(category, 0)) for category in order},
            "train_rows": {category: int(split_category_rows["train"].get(category, 0)) for category in order},
            "val_rows": {category: int(split_category_rows["val"].get(category, 0)) for category in order},
            "train_shares": shares_for(split_category_tokens["train"], split_totals["train"]),
            "val_shares": shares_for(split_category_tokens["val"], split_totals["val"]),
        },
        "totals": {"train_tokens": split_totals["train"], "val_tokens": split_totals["val"]},
        "counts": dict(sorted(counters.items())),
        "drop_reasons": dict(sorted(drop_reasons.items())),
        "loss_modes": {
            "train": dict(split_loss_modes["train"]),
            "val": dict(split_loss_modes["val"]),
        },
        "length_buckets": {
            "train": dict(split_bucket_tokens["train"]),
            "val": dict(split_bucket_tokens["val"]),
        },
        "sources": {name: {key: int(value) for key, value in stats.items()} for name, stats in sorted(source_stats.items())},
        "files": files,
        "filters": {
            "min_tokens": int(recipe.get("min_tokens", 1)),
            "val_ratio": float(recipe.get("val_ratio", 0.0)),
            "category_filters": recipe.get("filters") or {},
        },
        "decontamination": recipe.get("decontamination") or {},
    }
    report_path = out_dir / "cpt_data_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if deficits and not allow_partial:
        raise BuildError(
            "insufficient source tokens for the requested mixture: "
            + json.dumps(deficits, ensure_ascii=False)
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", default=str(Path(__file__).resolve().parents[1] / "configs" / "cpt_recipe.yaml"))
    parser.add_argument("--sources", default=str(Path(__file__).resolve().parents[1] / "configs" / "cpt_sources.yaml"))
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stage", default="1a")
    parser.add_argument("--tokenizer", default=None, help="training checkpoint/tokenizer path")
    parser.add_argument("--target-tokens", type=int, default=None, help="small pilot override; report is marked budget_overridden")
    parser.add_argument("--allow-approx-token-counts", action="store_true", help="only for smoke/pipeline tests")
    parser.add_argument("--allow-partial", action="store_true", help="write partial report instead of failing")
    args = parser.parse_args()
    try:
        recipe = load_recipe(Path(args.recipe))
        sources = load_sources(Path(args.sources))
        tokenizer = None
        if args.tokenizer:
            tokenizer = load_tokenizer(args.tokenizer)
        report = build_dataset(
            recipe,
            sources,
            Path(args.raw_dir),
            Path(args.out_dir),
            args.stage,
            tokenizer=tokenizer,
            target_tokens=args.target_tokens,
            allow_approx_token_counts=args.allow_approx_token_counts,
            allow_partial=args.allow_partial,
        )
    except BuildError as exc:
        print(f"[cpt-build] ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "stage": report["stage"]["name"],
        "incomplete": report["incomplete"],
        "approximate_tokens": report["approximate_tokens"],
        "budget_overridden": report["budget_overridden"],
        "totals": report["totals"],
        "train_shares": report["categories"]["train_shares"],
        "val_shares": report["categories"]["val_shares"],
        "files": report["files"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

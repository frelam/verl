#!/usr/bin/env python3
"""Filter and export long-context, multi-turn tool-use conversations for SFT.

Input is JSONL with a ``messages`` array in chat format. The exporter keeps
assistant tool calls and tool/tool-result messages in their original order. It
does not synthesize tool observations or extend short conversations by padding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


class DataError(RuntimeError):
    pass


def validate_messages(value: Any) -> tuple[list[dict[str, Any]], int, int]:
    if not isinstance(value, list) or not value:
        raise ValueError("messages must be a non-empty list")
    messages: list[dict[str, Any]] = []
    assistant_turns = tool_calls = 0
    for index, item in enumerate(value):
        if not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"messages[{index}] has an unsupported role or shape")
        if item["role"] != "assistant" and not isinstance(item.get("content"), (str, type(None))):
            raise ValueError(f"messages[{index}].content must be a string or null")
        if item["role"] == "assistant":
            assistant_turns += 1
            calls = item.get("tool_calls") or []
            if not isinstance(calls, list):
                raise ValueError(f"messages[{index}].tool_calls must be a list")
            tool_calls += len(calls)
        messages.append(dict(item))
    if not any(message["role"] == "user" for message in messages):
        raise ValueError("conversation must contain a user message")
    return messages, assistant_turns, tool_calls


def trajectory_family(row: dict[str, Any], tool_calls: int) -> str:
    family = row.get("trajectory_family")
    if family in {"tool_use", "long_reasoning", "mixed"}:
        return str(family)
    return "tool_use" if tool_calls else "long_reasoning"


def task_domain(row: dict[str, Any], family: str) -> str:
    domain = row.get("domain")
    allowed = {"code_repo", "terminal", "api_tools", "browser_search", "long_reasoning", "other"}
    if domain in allowed:
        return str(domain)
    return "long_reasoning" if family == "long_reasoning" else "unspecified_tool_domain"


def difficulty_band(row: dict[str, Any], assistant_turns: int) -> tuple[str, str]:
    supplied = row.get("difficulty")
    if supplied in {"easy", "medium", "hard"}:
        return str(supplied), "source_label"
    # An auditable length-based proxy, not a model-measured difficulty score.
    if assistant_turns <= 5:
        return "easy", "assistant_turn_proxy"
    if assistant_turns <= 12:
        return "medium", "assistant_turn_proxy"
    return "hard", "assistant_turn_proxy"


def validate_tool_links(messages: list[dict[str, Any]]) -> None:
    """Check call/result IDs when the source provides IDs on both sides."""
    pending: set[str] = set()
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            calls = message.get("tool_calls") or []
            pending.update(str(call["id"]) for call in calls if isinstance(call, dict) and call.get("id"))
        elif message["role"] == "tool" and message.get("tool_call_id"):
            call_id = str(message["tool_call_id"])
            if pending and call_id not in pending:
                raise ValueError(f"messages[{index}] has unmatched tool_call_id={call_id!r}")
            pending.discard(call_id)


def count_chat_tokens(messages: list[dict[str, Any]], tokenizer: Any) -> int:
    """Count with the exact tokenizer and chat template intended for training."""
    try:
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"training chat template rejected conversation: {exc}") from exc
    if not isinstance(encoded, list):
        raise ValueError("chat template did not return token IDs")
    return len(encoded)


def bucket_for(tokens: int, edges: list[int]) -> str:
    for low, high in zip(edges, edges[1:]):
        if low <= tokens < high:
            return f"{low}-{high}"
    return f">={edges[-1]}"


def _load_tokenizer(path: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise DataError("install transformers to count with the training tokenizer") from exc
    try:
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except Exception as exc:  # noqa: BLE001
        raise DataError(f"cannot load tokenizer {path}: {exc}") from exc


def build(input_path: Path, output_path: Path, tokenizer: Any, *, min_tokens: int,
          max_tokens: int, min_assistant_turns: int, min_tool_calls: int,
          max_assistant_turns: int, source_name: str,
          coverage_targets: dict[str, Any] | None = None) -> dict[str, Any]:
    if min_tokens < 1 or max_tokens <= min_tokens:
        raise DataError("require 1 <= min_tokens < max_tokens")
    counts: Counter[str] = Counter()
    lengths: list[int] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as source, output_path.open("w", encoding="utf-8") as sink:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            counts["input_rows"] += 1
            try:
                row = json.loads(line)
                messages, assistant_turns, tool_calls = validate_messages(row.get("messages"))
                validate_tool_links(messages)
            except (json.JSONDecodeError, AttributeError, ValueError) as exc:
                counts["invalid_rows"] += 1
                continue
            family = trajectory_family(row, tool_calls)
            domain = task_domain(row, family)
            if (assistant_turns < min_assistant_turns
                    or (family in {"tool_use", "mixed"} and tool_calls < min_tool_calls)):
                counts["short_trajectory"] += 1
                continue
            if assistant_turns > max_assistant_turns:
                counts["too_many_turns_for_pilot"] += 1
                continue
            try:
                tokens = count_chat_tokens(messages, tokenizer)
            except ValueError as exc:
                raise DataError(f"{input_path}:{line_number}: {exc}") from exc
            if tokens < min_tokens:
                counts["too_short"] += 1
                continue
            if tokens > max_tokens:
                counts["too_long"] += 1
                continue
            sample_id = str(row.get("id") or hashlib.sha256(
                json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest())
            difficulty, difficulty_source = difficulty_band(row, assistant_turns)
            result = {
                "messages": messages,
                "metadata": {
                    "sample_id": sample_id,
                    "source": source_name,
                    "input_tokens": tokens,
                    "assistant_turns": assistant_turns,
                    "tool_calls": tool_calls,
                    "trajectory_family": family,
                    "domain": domain,
                    "difficulty": difficulty,
                    "difficulty_source": difficulty_source,
                    "planning_steps": row.get("planning_steps", assistant_turns),
                    "recovery_steps": row.get("recovery_steps"),
                    "consistency_verified": row.get("consistency_verified"),
                    "constraint_count": row.get("constraint_count"),
                    "length_bucket": bucket_for(tokens, [8192, 32768, 65536, 131072, 204800, max_tokens + 1]),
                    "license": row.get("license"),
                    "source_id": row.get("source_id", row.get("id")),
                },
            }
            sink.write(json.dumps(result, ensure_ascii=False) + "\n")
            counts["kept_rows"] += 1
            lengths.append(tokens)
    report = {
        "input": str(input_path.resolve()),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "output": str(output_path.resolve()),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "source": source_name,
        "filters": {"min_tokens": min_tokens, "max_tokens": max_tokens,
                    "min_assistant_turns": min_assistant_turns, "min_tool_calls": min_tool_calls,
                    "max_assistant_turns": max_assistant_turns},
        "coverage_targets": coverage_targets or {},
        "counts": dict(sorted(counts.items())),
        "length_tokens": {"min": min(lengths), "max": max(lengths)} if lengths else None,
        "length_buckets": dict(sorted(Counter(bucket_for(
            tokens, [8192, 32768, 65536, 131072, 204800, max_tokens + 1]
        ) for tokens in lengths).items())),
        "coverage": {},
        "turn_buckets": {},
    }
    with output_path.open(encoding="utf-8") as handle:
        for line in handle:
            metadata = json.loads(line)["metadata"]
            for dimension, value in (("trajectory_family", metadata["trajectory_family"]),
                                     ("difficulty", metadata["difficulty"]),
                                     ("domain", metadata["domain"])):
                key = f"{dimension}/{value}"
                report["coverage"][key] = report["coverage"].get(key, 0) + 1
            low, high = (3, 5) if metadata["assistant_turns"] <= 5 else (
                (6, 12) if metadata["assistant_turns"] <= 12 else (13, 20)
            )
            turn_key = f"{low}-{high}"
            report["turn_buckets"][turn_key] = report["turn_buckets"].get(turn_key, 0) + 1
            cell = "/".join((metadata["length_bucket"], metadata["trajectory_family"], metadata["difficulty"]))
            report["coverage"][cell] = report["coverage"].get(cell, 0) + 1
    report_path = output_path.with_suffix(output_path.suffix + ".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "agentic_sft.yaml"))
    parser.add_argument("--input", required=True, help="JSONL with a messages array per row")
    parser.add_argument("--output", required=True, help="output JSONL")
    parser.add_argument("--tokenizer", required=True, help="training checkpoint/tokenizer path")
    parser.add_argument("--source", required=True, help="source name recorded in metadata")
    parser.add_argument("--min-tokens", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--min-assistant-turns", type=int)
    parser.add_argument("--min-tool-calls", type=int)
    parser.add_argument("--max-assistant-turns", type=int)
    args = parser.parse_args()
    try:
        import yaml

        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        filters = config["filters"]
        args.min_tokens = args.min_tokens if args.min_tokens is not None else int(filters["min_tokens"])
        args.max_tokens = args.max_tokens if args.max_tokens is not None else int(filters["max_tokens"])
        args.min_assistant_turns = (
            args.min_assistant_turns if args.min_assistant_turns is not None
            else int(filters["min_assistant_turns"])
        )
        args.min_tool_calls = args.min_tool_calls if args.min_tool_calls is not None else int(filters["min_tool_calls"])
        args.max_assistant_turns = (
            args.max_assistant_turns if args.max_assistant_turns is not None
            else int(filters["max_assistant_turns"])
        )
        report = build(Path(args.input), Path(args.output), _load_tokenizer(args.tokenizer),
                       min_tokens=args.min_tokens, max_tokens=args.max_tokens,
                       min_assistant_turns=args.min_assistant_turns,
                       min_tool_calls=args.min_tool_calls,
                       max_assistant_turns=args.max_assistant_turns, source_name=args.source,
                       coverage_targets=config.get("coverage_targets"))
    except (DataError, OSError) as exc:
        print(f"[agentic-sft] ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

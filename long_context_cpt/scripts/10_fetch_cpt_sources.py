#!/usr/bin/env python3
"""Fetch and normalize CPT source data into canonical JSONL.

Sources are declared in configs/cpt_sources.yaml.  Each enabled source becomes
<out-dir>/<name>.jsonl plus an entry in <out-dir>/raw_manifest.json.

Canonical rows:
  * text format:     {"id", "text", "title", "url", "license"}
  * messages format: {"id", "messages", "tools", "answer", "resolved",
                      "error_tool_response", "license"}

The fetcher never invents labels or observations.  It only maps source columns
and records provenance/license metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
    "observation": "tool",
    "function": "tool",
}


class FetchError(RuntimeError):
    pass


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    return value


def normalize_messages(raw: Any) -> list[dict[str, Any]]:
    value = _maybe_json(raw)
    if not isinstance(value, list) or not value:
        raise ValueError("messages must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"messages[{index}] must be an object")
        role_raw = item.get("role", item.get("from"))
        role = ROLE_ALIASES.get(str(role_raw).lower()) if role_raw is not None else None
        if role is None:
            raise ValueError(f"messages[{index}] has unsupported role {role_raw!r}")
        content = item.get("content", item.get("value"))
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
            content = "\n".join(parts)
        elif isinstance(content, dict) and isinstance(content.get("text"), str):
            content = content["text"]
        message: dict[str, Any] = {"role": role, "content": content}
        for key in ("tool_calls", "tool_call_id", "tool_call_ids", "name", "error_tool_response"):
            if key in item and item[key] is not None:
                message[key] = _maybe_json(item[key]) if key == "tool_calls" else item[key]
        normalized.append(message)
    return normalized


def _pick(row: dict[str, Any], configured: str | None, candidates: tuple[str, ...]) -> Any:
    if configured:
        if configured not in row:
            raise ValueError(f"configured field {configured!r} not in row keys {sorted(row)[:20]}")
        return row[configured]
    for key in candidates:
        if key in row and row[key] is not None:
            return row[key]
    return None


def normalize_row(row: dict[str, Any], source: dict[str, Any], row_index: int, split: str) -> dict[str, Any] | None:
    """Map one raw row to canonical text/messages shape; return None to skip."""
    fmt = str(source.get("format") or ("text" if source.get("text_field") else "messages")).lower()
    license_value = row.get(source.get("license_field") or "license") or source.get("license") or ""
    license_value = str(license_value)
    if not license_value:
        raise ValueError(f"source {source.get('name')} has no license metadata")

    if fmt == "text":
        text_value = _pick(row, source.get("text_field"), ("text", "content", "raw_content"))
        if not isinstance(text_value, str) or not text_value.strip():
            return None
        text = text_value.strip()
        row_id = _pick(row, source.get("id_field"), ("id", "doc_id", "url", "title"))
        if row_id is None:
            row_id = _sha256_text(text)[:24]
        url = _pick(row, source.get("url_field"), ("url", "source_url"))
        title = _pick(row, source.get("title_field"), ("title", "headline"))
        return {
            "id": str(row_id),
            "text": text,
            "title": None if title is None else str(title),
            "url": None if url is None else str(url),
            "license": license_value,
            "source_row": row_index,
        }

    if fmt == "messages":
        raw_messages = _pick(row, source.get("messages_field"), ("messages", "conversations"))
        try:
            messages = normalize_messages(raw_messages)
        except ValueError:
            return None
        tools = _pick(row, source.get("tools_field"), ("tools", "available_tools"))
        tools = _maybe_json(tools)
        if tools is not None and not isinstance(tools, list):
            # Some datasets store a dict of tool name -> schema; keep as list if possible.
            if isinstance(tools, dict):
                tools = [{"name": key, "schema": value} for key, value in tools.items()]
            else:
                tools = None
        answer = _pick(row, source.get("answer_field"), ("answer", "gold", "ground_truth", "solution"))
        resolved = _pick(row, source.get("resolved_field"), ("resolved", "success", "verified"))
        row_id = _pick(row, source.get("id_field"), ("id", "uuid", "trajectory_id", "instance_id", "task_id"))
        if row_id is None:
            row_id = _sha256_text(json.dumps(messages, sort_keys=True, ensure_ascii=False))[:24]
        if tools is None and source.get("tools_field"):
            # The configured tools field may be absent on some subsets.
            tools = None
        record: dict[str, Any] = {
            "id": str(row_id),
            "messages": messages,
            "license": license_value,
            "source_row": row_index,
        }
        if tools is not None:
            record["tools"] = tools
        if answer is not None:
            record["answer"] = answer
        if resolved is not None:
            if isinstance(resolved, str):
                resolved = resolved.strip().lower() in {"true", "1", "yes", "y"}
            record["resolved"] = bool(resolved)
        for key in ("error_tool_response", "trajectory_family", "domain", "difficulty"):
            if key in row and row[key] is not None:
                record[key] = row[key]
        if split:
            record["split"] = split
        return record

    raise ValueError(f"unknown format {fmt!r} for source {source.get('name')}")


def _iter_hf_rows(source: dict[str, Any], max_rows: int | None) -> Iterator[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise FetchError("install datasets (see requirements-data.txt) to fetch HF sources") from exc
    kwargs: dict[str, Any] = {"split": source.get("split") or "train", "streaming": True}
    if source.get("config"):
        kwargs["name"] = source["config"]
    if source.get("revision"):
        kwargs["revision"] = source["revision"]
    if source.get("trust_remote_code"):
        kwargs["trust_remote_code"] = True
    try:
        dataset = load_dataset(source["repo_id"], **kwargs)
    except Exception as exc:  # noqa: BLE001
        raise FetchError(f"cannot load HF dataset {source['repo_id']} ({kwargs}): {exc}") from exc
    for index, row in enumerate(dataset):
        if max_rows is not None and index >= max_rows:
            break
        yield row


def _iter_local_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        raise FetchError(f"local jsonl not found: {path}")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FetchError(f"{path}: invalid JSON line: {exc}") from exc
            if not isinstance(value, dict):
                raise FetchError(f"{path}: each line must be a JSON object")
            yield value


def _iter_local_text_dir(source: dict[str, Any]) -> Iterator[dict[str, Any]]:
    root = Path(str(source.get("path") or ""))
    if not root.is_dir():
        raise FetchError(f"local text dir not found: {root}")
    exts = {str(ext).lower() for ext in (source.get("include_exts") or [".txt", ".md", ".rst"])}
    max_bytes = int(source.get("max_file_bytes") or 2_000_000)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        if path.stat().st_size > max_bytes:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if not text:
            continue
        rel = path.relative_to(root).as_posix()
        yield {"id": rel, "text": text, "title": path.stem, "url": None}


def fetch_source(source: dict[str, Any], out_dir: Path, max_rows_override: int | None) -> dict[str, Any]:
    name = str(source.get("name") or "").strip()
    if not name:
        raise FetchError("source is missing name")
    kind = str(source.get("kind") or "hf").lower()
    max_rows = max_rows_override if max_rows_override is not None else source.get("max_rows")
    max_rows = int(max_rows) if max_rows is not None else None
    if kind == "hf":
        if not source.get("repo_id"):
            raise FetchError(f"source {name} kind=hf requires repo_id")
        rows: Iterable[dict[str, Any]] = _iter_hf_rows(source, max_rows)
    elif kind == "local_jsonl":
        rows = _iter_local_jsonl(Path(str(source.get("path") or "")))
    elif kind == "local_text_dir":
        rows = _iter_local_text_dir(source)
    else:
        raise FetchError(f"source {name} has unsupported kind {kind!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"{name}.jsonl"
    digest = hashlib.sha256()
    counts: Counter[str] = Counter()
    written = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as sink:
        for index, raw_row in enumerate(rows):
            if max_rows is not None and written >= max_rows:
                break
            counts["read_rows"] += 1
            try:
                record = normalize_row(raw_row, source, index, str(source.get("split") or "train"))
            except (ValueError, TypeError) as exc:
                counts["invalid_rows"] += 1
                print(f"[cpt-fetch] WARN {name} row {index}: {exc}", file=sys.stderr)
                continue
            if record is None:
                counts["empty_rows"] += 1
                continue
            line = json.dumps(record, ensure_ascii=False) + "\n"
            sink.write(line)
            digest.update(line.encode("utf-8"))
            written += 1
            counts["written_rows"] += 1

    manifest = {
        "name": name,
        "category": source.get("category"),
        "kind": kind,
        "license": source.get("license"),
        "source_path": str(source.get("path")) if source.get("path") else None,
        "repo_id": source.get("repo_id"),
        "config": source.get("config"),
        "split": source.get("split"),
        "revision": source.get("revision"),
        "format": source.get("format"),
        "output": output_path.name,
        "rows": written,
        "sha256": digest.hexdigest(),
        "counts": dict(sorted(counts.items())),
        "note": source.get("note"),
    }
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "cpt_sources.yaml"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-rows", type=int, default=None, help="override max_rows for every enabled source")
    parser.add_argument("--only", default="", help="comma-separated source names")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import yaml

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sources = config.get("sources") or []
    only = {item.strip() for item in args.only.split(",") if item.strip()}
    enabled = [source for source in sources if source.get("enabled", False)]
    if only:
        enabled = [source for source in enabled if source.get("name") in only]
    if not enabled:
        print("[cpt-fetch] no enabled sources (check enabled flags / --only)", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps([
            {"name": s.get("name"), "category": s.get("category"), "kind": s.get("kind"),
             "repo_id": s.get("repo_id"), "path": s.get("path"), "max_rows": s.get("max_rows"),
             "license": s.get("license")}
            for s in enabled
        ], ensure_ascii=False, indent=2))
        return 0

    out_dir = Path(args.out_dir)
    manifest_entries = []
    try:
        for source in enabled:
            entry = fetch_source(source, out_dir, args.max_rows)
            manifest_entries.append(entry)
            print(f"[cpt-fetch] {entry['name']}: {entry['rows']} rows -> {entry['output']}")
    except FetchError as exc:
        print(f"[cpt-fetch] ERROR: {exc}", file=sys.stderr)
        return 2

    manifest = {
        "version": 1,
        "sources": manifest_entries,
    }
    (out_dir / "raw_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Fetch a pinned Hugging Face text corpus and preserve per-document provenance.

Rows are written as UTF-8 text files so they can be passed directly to
``20_build_long_context_data.py --docs-dir``. Downloads stream from the Hub, are
resumable, and fail closed when the observed license metadata differs from the
source manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "long_context_sources.yaml"


class FetchError(RuntimeError):
    pass


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="strict")).hexdigest()


def _safe_name(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return value[:100] or "document"


def _license_set(value: Any) -> set[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        values = []
    return {str(item).strip().lower() for item in values if str(item).strip()}


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    try:
        import yaml
    except ImportError as exc:
        raise FetchError("PyYAML is required. Install it in the data-preparation environment.") from exc
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise FetchError(f"Cannot read manifest {path}: {exc}") from exc
    sources = raw.get("sources")
    if not isinstance(sources, list) or not sources:
        raise FetchError(f"{path} must define a non-empty `sources` list")
    names: set[str] = set()
    for source in sources:
        required = ("name", "dataset_id", "config", "split", "revision", "expected_licenses", "text_field")
        missing = [key for key in required if not source.get(key)]
        if missing:
            raise FetchError(f"Source entry is missing {missing}: {source}")
        if source["name"] in names:
            raise FetchError(f"Duplicate source name: {source['name']}")
        names.add(str(source["name"]))
        # Refuse moving refs. The commit is part of the data's reproducibility contract.
        if not re.fullmatch(r"[0-9a-fA-F]{40}", str(source["revision"])):
            raise FetchError(f"{source['name']}: revision must be a 40-character commit SHA")
        if not _license_set(source["expected_licenses"]):
            raise FetchError(f"{source['name']}: expected_licenses must be non-empty")
    return sources


def _dataset_license(dataset_id: str, revision: str) -> tuple[str, set[str]]:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise FetchError("huggingface_hub is required. Install it in the data-preparation environment.") from exc
    try:
        info = HfApi().dataset_info(dataset_id, revision=revision)
    except Exception as exc:  # noqa: BLE001
        raise FetchError(f"Failed to inspect {dataset_id}@{revision}: {type(exc).__name__}: {exc}") from exc
    card_data = getattr(info, "card_data", None)
    if card_data is None:
        observed: Any = None
    elif hasattr(card_data, "get"):
        observed = card_data.get("license")
    else:
        observed = getattr(card_data, "license", None)
    resolved_sha = str(getattr(info, "sha", "") or "")
    if resolved_sha != revision:
        raise FetchError(f"Hub resolved {dataset_id}@{revision} to unexpected commit {resolved_sha!r}")
    return resolved_sha, _license_set(observed)


def _string_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float)):
        return str(value).strip()
    return ""


def _load_stream(source: dict[str, Any]) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise FetchError("datasets is required. Install it in the data-preparation environment.") from exc
    try:
        return load_dataset(
            path=source["dataset_id"],
            name=source["config"],
            split=source["split"],
            revision=source["revision"],
            streaming=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise FetchError(
            f"Could not open {source['dataset_id']} config={source['config']} split={source['split']} "
            f"revision={source['revision']}: {type(exc).__name__}: {exc}"
        ) from exc


def fetch_source(source: dict[str, Any], output_dir: Path, *, max_rows: int | None, resume: bool) -> dict[str, Any]:
    name = str(source["name"])
    revision, observed_licenses = _dataset_license(str(source["dataset_id"]), str(source["revision"]))
    expected_licenses = _license_set(source["expected_licenses"])
    if observed_licenses != expected_licenses:
        raise FetchError(
            f"{name}: license metadata mismatch. Manifest={sorted(expected_licenses)}, "
            f"Hub={sorted(observed_licenses) or 'missing'}. Review terms and update the manifest explicitly."
        )

    source_dir = output_dir / "documents" / name
    source_dir.mkdir(parents=True, exist_ok=True)
    index_path = source_dir / "documents.jsonl"
    seen: set[str] = set()
    if resume and index_path.is_file():
        with index_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                    if (source_dir / str(record["file"])).is_file():
                        seen.add(str(record["source_id"]))
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
    count = 0
    skipped = {"missing_text": 0, "too_short": 0, "too_long": 0, "duplicate": 0}
    limit = max_rows if max_rows is not None else int(source.get("max_rows", 0))
    if limit <= 0:
        raise FetchError(f"{name}: max_rows must be positive")
    min_chars = int(source.get("min_chars", 1))
    max_chars = int(source.get("max_chars", 1_000_000))
    mode = "a" if index_path.is_file() else "w"
    with index_path.open(mode, encoding="utf-8", newline="\n") as index_file:
        for row in _load_stream(source):
            if len(seen) >= limit:
                break
            source_id = _string_value(row.get(source.get("id_field", "")))
            title = _string_value(row.get(source.get("title_field", "")))
            url = _string_value(row.get(source.get("url_field", "")))
            text = _string_value(row.get(source["text_field"]))
            if not source_id:
                source_id = url or _sha256(title + "\0" + text)
            if source_id in seen:
                skipped["duplicate"] += 1
                continue
            if not text:
                skipped["missing_text"] += 1
                continue
            if len(text) < min_chars:
                skipped["too_short"] += 1
                continue
            if len(text) > max_chars:
                skipped["too_long"] += 1
                continue

            header = f"Title: {title or source_id}\nSource URL: {url or 'not-provided'}\nSource ID: {source_id}\n\n"
            body = header + text + "\n"
            file_name = f"{_safe_name(title)}-{_sha256(source_id)[:16]}.txt"
            target = source_dir / file_name
            fd, temp_name = tempfile.mkstemp(prefix=".document-", suffix=".tmp", dir=source_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as temp_file:
                    temp_file.write(body)
                    temp_file.flush()
                    os.fsync(temp_file.fileno())
                os.replace(temp_name, target)
            except BaseException:
                try:
                    os.unlink(temp_name)
                except OSError:
                    pass
                raise
            metadata = {
                "source_name": name,
                "dataset_id": source["dataset_id"],
                "config": source["config"],
                "split": source["split"],
                "revision": revision,
                "licenses": sorted(observed_licenses),
                "source_id": source_id,
                "title": title,
                "url": url,
                "file": file_name,
                "sha256": _sha256(body),
            }
            index_file.write(json.dumps(metadata, ensure_ascii=False) + "\n")
            index_file.flush()
            seen.add(source_id)
            count += 1
            if count % 500 == 0:
                print(f"[lc-fetch] {name}: wrote {count}/{limit}", flush=True)

    return {
        "name": name,
        "dataset_id": source["dataset_id"],
        "config": source["config"],
        "split": source["split"],
        "revision": revision,
        "licenses": sorted(observed_licenses),
        "rows_written_this_run": count,
        "rows_indexed": len(seen),
        "max_rows": limit,
        "skipped": skipped,
        "index_file": str(index_path.resolve()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=os.environ.get("LC_CORPUS_DIR", ""))
    parser.add_argument("--max-rows", type=int, default=None, help="Override per-source max_rows, useful for a small trial")
    args = parser.parse_args()
    if not str(args.out_dir):
        parser.error("--out-dir or LC_CORPUS_DIR is required")
    try:
        sources = _load_manifest(args.manifest)
        out_dir = args.out_dir.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        summaries = [fetch_source(src, out_dir, max_rows=args.max_rows, resume=True) for src in sources]
        manifest = {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "manifest_source": str(args.manifest.resolve()),
            "sources": summaries,
        }
        manifest_path = out_dir / "raw_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[lc-fetch] wrote {manifest_path}")
        for source in summaries:
            print(
                f"[lc-fetch] {source['name']}: {source['rows_indexed']} indexed, "
                f"revision={source['revision']} license={source['licenses']}"
            )
        return 0
    except (FetchError, OSError) as exc:
        print(f"[lc-fetch] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Probe one length bucket through an OpenAI-compatible generation endpoint.

The output is the auditable input contract for ``22_plan_long_context_curriculum.py``.
It records per-prompt rewards from the same deterministic local verifier used in RL.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from lc_reward import compute_score


class ProbeError(RuntimeError):
    pass


def _read_files_list(path: Path) -> list[Path]:
    if not path.is_file():
        raise ProbeError(f"Missing file list {path}")
    files = [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [str(file) for file in files if not file.is_file()]
    if missing:
        raise ProbeError(f"File list has missing Parquets: {missing[:5]}")
    return files


def _sample_rows(
    files: list[Path],
    bucket: str,
    per_subset: int,
    seed: int,
    min_input_tokens: int = 0,
    max_input_tokens: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in files:
        rows.extend(pq.read_table(path).to_pylist())
    strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        info = row.get("extra_info") or {}
        input_tokens = int(info.get("input_tokens") or 0)
        if (
            (bucket == "all" or str(info.get("bucket")) == bucket)
            and input_tokens >= min_input_tokens
            and (max_input_tokens is None or input_tokens <= max_input_tokens)
        ):
            strata.setdefault((str(info.get("subset")), str(info.get("bucket"))), []).append(row)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for subset, bucket_name in sorted(strata):
        candidates = sorted(
            strata[(subset, bucket_name)], key=lambda row: str((row.get("extra_info") or {}).get("sample_id"))
        )
        if len(candidates) < per_subset:
            raise ProbeError(
                f"Probe stratum {subset}/{bucket_name} has {len(candidates)} eligible prompts, needs {per_subset}"
            )
        rng.shuffle(candidates)
        selected.extend(candidates[:per_subset])
    if not selected:
        raise ProbeError(f"No rows found in probe split for bucket {bucket!r} and requested token range")
    return selected


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ProbeError(f"Generation request failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("choices"), list):
        raise ProbeError("Generation endpoint returned no choices list")
    return result


def probe_row(
    row: dict[str, Any],
    *,
    endpoint: str,
    model: str,
    api_key: str,
    n: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: float,
) -> dict[str, Any]:
    prompt = row.get("prompt")
    if not isinstance(prompt, list):
        raise ProbeError("Parquet prompt is not a chat-message list")
    payload: dict[str, Any] = {
        "model": model,
        "messages": prompt,
        "n": n,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    response = _post_json(endpoint.rstrip("/") + "/chat/completions", payload, headers, timeout)
    choices = response["choices"]
    if len(choices) != n:
        raise ProbeError(f"Expected {n} choices, received {len(choices)}")
    reward_model = row.get("reward_model") or {}
    info = row.get("extra_info") or {}
    rewards: list[float] = []
    finish_reasons: list[str] = []
    for choice in choices:
        message = choice.get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        result = compute_score(
            data_source=str(row.get("data_source") or ""),
            solution_str=str(content),
            ground_truth=reward_model.get("ground_truth"),
            extra_info=info,
        )
        rewards.append(float(result["score"]))
        finish_reasons.append(str(choice.get("finish_reason") or "unknown"))
    mean_reward = sum(rewards) / len(rewards)
    variance = sum((value - mean_reward) ** 2 for value in rewards) / len(rewards)
    truncated = sum(reason in {"length", "max_tokens"} for reason in finish_reasons)
    return {
        "sample_id": str(info.get("sample_id") or ""),
        "subset": str(info.get("subset") or ""),
        "bucket": str(info.get("bucket") or ""),
        "input_tokens": int(info.get("input_tokens") or 0),
        "rewards": rewards,
        "mean_reward": mean_reward,
        "reward_std": variance**0.5,
        "finish_reasons": finish_reasons,
        "truncation_rate": truncated / len(finish_reasons),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files-list", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("LC_DATA_DIR", ""))
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--base-url", default=os.environ.get("LC_PROBE_BASE_URL", ""))
    parser.add_argument("--model", default=os.environ.get("LC_PROBE_MODEL", ""))
    parser.add_argument("--checkpoint-id", default=os.environ.get("LC_PROBE_CHECKPOINT_ID", ""))
    parser.add_argument("--tokenizer-id", default=os.environ.get("LC_PROBE_TOKENIZER_ID", ""))
    parser.add_argument("--api-key", default=os.environ.get("LC_PROBE_API_KEY", ""))
    parser.add_argument("--min-input-tokens", type=int, default=0)
    parser.add_argument("--max-input-tokens", type=int, default=None)
    parser.add_argument("--prompts-per-subset", type=int, default=8)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.base_url or not args.model:
        parser.error("--base-url/LC_PROBE_BASE_URL and --model/LC_PROBE_MODEL are required")
    if not args.checkpoint_id or not args.tokenizer_id:
        parser.error("--checkpoint-id and --tokenizer-id are required for auditable curriculum gates")
    if args.n < 2 or args.prompts_per_subset < 1 or args.workers < 1:
        parser.error("n must be >= 2, prompts-per-subset and workers must be positive")
    files_list = args.files_list or (args.data_dir / "probe_files.txt")
    try:
        files = _read_files_list(files_list)
        rows = _sample_rows(
            files,
            args.bucket,
            args.prompts_per_subset,
            args.seed,
            args.min_input_tokens,
            args.max_input_tokens,
        )
        print(f"[lc-probe] bucket={args.bucket} prompts={len(rows)} rollouts/prompt={args.n}", flush=True)
        futures: list[concurrent.futures.Future[dict[str, Any]]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for row in rows:
                futures.append(
                    pool.submit(
                        probe_row,
                        row,
                        endpoint=args.base_url,
                        model=args.model,
                        api_key=args.api_key,
                        n=args.n,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        timeout=args.timeout,
                    )
                )
            results = [future.result() for future in futures]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as output:
            for result in results:
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
        result_hash = hashlib.sha256(args.out.read_bytes()).hexdigest()
        manifest = {
            "format_version": 1,
            "checkpoint_id": args.checkpoint_id,
            "tokenizer_id": args.tokenizer_id,
            "model": args.model,
            "bucket": args.bucket,
            "min_input_tokens": args.min_input_tokens,
            "max_input_tokens": args.max_input_tokens,
            "n": args.n,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "judge_model": os.environ.get("LC_JUDGE_MODEL", "") or None,
            "judge_base_url": os.environ.get("LC_JUDGE_BASE_URL", "") or None,
            "sample_ids": sorted(result["sample_id"] for result in results),
            "probe_files": [
                {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in files
            ],
            "results_sha256": result_hash,
        }
        manifest_path = args.out.with_suffix(args.out.suffix + ".manifest.json")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[lc-probe] wrote {args.out} ({len(results)} prompts)")
        return 0
    except (ProbeError, OSError) as exc:
        print(f"[lc-probe] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

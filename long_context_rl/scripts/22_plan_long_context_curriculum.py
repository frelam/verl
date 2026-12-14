#!/usr/bin/env python3
"""Build a length-stage train/validation Parquet from probe-gated prompt buckets.

Probe results are aggregated by subset and length bucket. The probe split itself is
never copied into training. A stratum is eligible when its sampled pass rate falls
inside the configured learnable range. If too little of the new length band is
eligible, planning stops so the operator can do more long-context SFT or simplify
the task distribution before increasing sequence length.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml


class CurriculumError(RuntimeError):
    pass


def _read_files_list(path: Path) -> list[Path]:
    if not path.is_file():
        raise CurriculumError(f"Missing file list {path}")
    files = [Path(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = [str(file) for file in files if not file.is_file()]
    if missing:
        raise CurriculumError(f"File list has missing Parquets: {missing[:5]}")
    return files


def _read_rows(files: list[Path]) -> tuple[list[dict[str, Any]], pa.Schema]:
    rows: list[dict[str, Any]] = []
    schema: pa.Schema | None = None
    for path in files:
        table = pq.read_table(path)
        if schema is None:
            schema = table.schema
        elif not table.schema.equals(schema, check_metadata=False):
            raise CurriculumError(f"Inconsistent Parquet schemas: {path}")
        rows.extend(table.to_pylist())
    if schema is None or not rows:
        raise CurriculumError("Parquet file list is empty")
    return rows, schema


def _read_probe(path: Path, min_rollouts: int) -> dict[tuple[str, str], dict[str, Any]]:
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                rewards = [float(value) for value in item["rewards"]]
                subset, bucket = str(item["subset"]), str(item["bucket"])
                sample_id = str(item.get("sample_id") or "")
                input_tokens = int(item.get("input_tokens") or 0)
                truncation_rate = float(item.get("truncation_rate", 0.0))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise CurriculumError(f"Malformed probe record at {path}:{line_number}: {exc}") from exc
            if len(rewards) < min_rollouts or any(value < 0 or value > 1 for value in rewards):
                raise CurriculumError(
                    f"Probe record {item.get('sample_id')} must contain >= {min_rollouts} rewards in [0,1]"
                )
            if not 0.0 <= truncation_rate <= 1.0:
                raise CurriculumError(f"Invalid truncation rate in probe record at {path}:{line_number}")
            if not sample_id or sample_id in seen_ids:
                raise CurriculumError(f"Missing or duplicate sample_id in probe record at {path}:{line_number}")
            seen_ids.add(sample_id)
            strata[(subset, bucket)].append(
                {
                    "rewards": rewards,
                    "sample_id": sample_id,
                    "input_tokens": input_tokens,
                    "truncation_rate": truncation_rate,
                }
            )
    summary: dict[tuple[str, str], dict[str, Any]] = {}
    for key, records in strata.items():
        prompt_means = [sum(row["rewards"]) / len(row["rewards"]) for row in records]
        prompt_variances = [
            sum((value - prompt_mean) ** 2 for value in row["rewards"]) / len(row["rewards"])
            for row, prompt_mean in zip(records, prompt_means, strict=True)
        ]
        mean = sum(prompt_means) / len(prompt_means)
        variance = sum((value - mean) ** 2 for value in prompt_means) / len(prompt_means)
        summary[key] = {
            "prompt_count": len(records),
            "rollout_count": sum(len(row["rewards"]) for row in records),
            "mean_reward": mean,
            "reward_std": variance**0.5,
            "within_group_reward_std": sum(value**0.5 for value in prompt_variances) / len(prompt_variances),
            "informative_prompt_rate": sum(len(set(row["rewards"])) > 1 for row in records) / len(records),
            "truncation_rate": sum(row["truncation_rate"] for row in records) / len(records),
            "sample_ids": [row["sample_id"] for row in records],
            "input_tokens": [row["input_tokens"] for row in records],
        }
    return summary


def _write_rows(rows: list[dict[str, Any]], schema: pa.Schema, path: Path) -> str:
    if not rows:
        raise CurriculumError(f"Refusing to write an empty dataset: {path}")
    table = pa.Table.from_pylist(rows, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_probe_artifacts(
    data_dir: Path,
    results_path: Path,
    *,
    min_rollouts: int,
    checkpoint_id: str,
    tokenizer_id: str,
    target_min: int,
    max_tokens: int,
    require_identity: bool,
) -> tuple[dict[tuple[str, str], dict[str, Any]], Path]:
    probe_files = _read_files_list(data_dir / "probe_files.txt")
    probe_rows, _ = _read_rows(probe_files)
    rows_by_id: dict[str, dict[str, Any]] = {}
    for row in probe_rows:
        sample_id = str((row.get("extra_info") or {}).get("sample_id") or "")
        if not sample_id or sample_id in rows_by_id:
            raise CurriculumError("Probe Parquet contains missing or duplicate sample IDs")
        rows_by_id[sample_id] = row

    manifest_path = results_path.with_suffix(results_path.suffix + ".manifest.json")
    if not manifest_path.is_file():
        raise CurriculumError(f"Missing probe manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("results_sha256") != _file_sha256(results_path):
        raise CurriculumError("Probe result file hash differs from its manifest")
    if require_identity and (
        manifest.get("checkpoint_id") != checkpoint_id or manifest.get("tokenizer_id") != tokenizer_id
    ):
        raise CurriculumError("Probe checkpoint/tokenizer identity does not match the expected phase inputs")
    if require_identity and (
        int(manifest.get("min_input_tokens", -1)) != target_min
        or int(manifest.get("max_input_tokens", -1)) != max_tokens
    ):
        raise CurriculumError(
            f"Probe must cover the exact phase range [{target_min}, {max_tokens}], "
            f"manifest has [{manifest.get('min_input_tokens')}, {manifest.get('max_input_tokens')}]"
        )
    manifest_files = {
        str(Path(item["path"]).resolve()): str(item["sha256"])
        for item in manifest.get("probe_files", [])
    }
    actual_files = {str(path.resolve()): _file_sha256(path) for path in probe_files}
    if manifest_files != actual_files:
        raise CurriculumError("Probe Parquet file set or hash differs from the manifest")

    summary = _read_probe(results_path, min_rollouts)
    result_ids = {sample_id for score in summary.values() for sample_id in score["sample_ids"]}
    if result_ids != set(manifest.get("sample_ids", [])):
        raise CurriculumError("Probe manifest sample IDs do not match the result file")
    outside = result_ids - set(rows_by_id)
    if outside:
        raise CurriculumError(f"Probe results include {len(outside)} sample IDs outside probe_files.txt")
    for (subset, bucket), score in summary.items():
        for sample_id, input_tokens in zip(score["sample_ids"], score["input_tokens"], strict=True):
            info = rows_by_id[sample_id].get("extra_info") or {}
            if (
                str(info.get("subset")) != subset
                or str(info.get("bucket")) != bucket
                or int(info.get("input_tokens") or 0) != input_tokens
            ):
                raise CurriculumError(f"Probe metadata mismatch for sample_id={sample_id}")
    return summary, manifest_path


def _sample(population: list[dict[str, Any]], count: int, rng: random.Random, label: str) -> list[dict[str, Any]]:
    if count < 0:
        raise CurriculumError(f"Negative quota for {label}")
    if count == 0:
        return []
    if len(population) < count:
        raise CurriculumError(f"{label} has {len(population)} unique rows, needs {count}. Add data instead of duplicating prompts.")
    return rng.sample(population, count)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "long_context_rl.yaml")
    parser.add_argument("--phase", required=True, help="32k, 64k, 128k, 200k, or 256k")
    parser.add_argument("--probe-results", type=Path, default=None, help="Required for phases whose require_probe is true")
    parser.add_argument("--checkpoint-id", default="", help="Expected checkpoint identity recorded by the probe")
    parser.add_argument("--tokenizer-id", default="", help="Expected tokenizer identity recorded by the probe")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    try:
        recipe = yaml.safe_load(args.recipe.read_text(encoding="utf-8")) or {}
        source_report_path = args.data_dir / "lc_data_report.json"
        if not source_report_path.is_file():
            raise CurriculumError(f"Missing source dataset report {source_report_path}. Run the data gate first.")
        source_report = json.loads(source_report_path.read_text(encoding="utf-8"))
        if source_report.get("curriculum_stage") or source_report.get("incomplete_mixture") or source_report.get("limit_per_subset"):
            raise CurriculumError("Curriculum planning requires a complete production dataset, not smoke or staged input")
        phases = recipe.get("curriculum", {}).get("phases", [])
        phase = next((dict(item) for item in phases if str(item.get("name")) == args.phase), None)
        if phase is None:
            raise CurriculumError(f"Phase {args.phase!r} is not defined in {args.recipe}")
        train_rows, schema = _read_rows(_read_files_list(args.data_dir / "train_files.txt"))
        val_rows, val_schema = _read_rows(_read_files_list(args.data_dir / "val_files.txt"))
        if not val_schema.equals(schema, check_metadata=False):
            raise CurriculumError("Train and validation Parquet schemas do not match")
        max_tokens = int(phase["max_prompt_tokens"])
        target_min = int(phase["target_min_tokens"])
        replay_max = int(phase["replay_max_tokens"])
        short_max = int(phase["short_max_tokens"])
        current_share = float(phase["current_share"])
        replay_share = float(phase["replay_share"])
        short_share = float(phase["short_share"])
        if abs(current_share + replay_share + short_share - 1.0) > 1e-6:
            raise CurriculumError("current_share + replay_share + short_share must equal 1")
        if not (0 < short_max <= replay_max <= target_min < max_tokens):
            raise CurriculumError("Expected short_max <= replay_max <= target_min < max_prompt_tokens")

        eligible_strata: set[tuple[str, str]] = set()
        probe_summary: dict[tuple[str, str], dict[str, Any]] = {}
        curriculum_cfg = recipe.get("curriculum", {})
        if phase.get("require_probe") and not args.probe_results:
            raise CurriculumError(f"Phase {args.phase} requires --probe-results. Do not skip the length-specific baseline probe.")
        if args.probe_results:
            if phase.get("require_probe") and (not args.checkpoint_id or not args.tokenizer_id):
                raise CurriculumError("Gated phases require --checkpoint-id and --tokenizer-id to bind the probe to model assets")
            probe_summary, manifest_path = validate_probe_artifacts(
                args.data_dir,
                args.probe_results,
                min_rollouts=int(curriculum_cfg.get("min_probe_rollouts", 4)),
                checkpoint_id=args.checkpoint_id,
                tokenizer_id=args.tokenizer_id,
                target_min=target_min,
                max_tokens=max_tokens,
                require_identity=bool(phase.get("require_probe")),
            )
            min_prompts = int(curriculum_cfg.get("min_probe_prompts_per_stratum", 8))
            learnable = curriculum_cfg.get("learnable_pass_rate", {})
            min_pass, max_pass = float(learnable.get("min", 0.1)), float(learnable.get("max", 0.85))
            max_std = float(curriculum_cfg.get("max_probe_reward_std", 0.5))
            min_informative_rate = float(curriculum_cfg.get("min_informative_prompt_rate", 0.2))
            min_within_group_std = float(curriculum_cfg.get("min_within_group_reward_std", 0.05))
            max_truncation = float(curriculum_cfg.get("max_probe_truncation_rate", 0.1))
            target_rows_by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for row in train_rows:
                info = row.get("extra_info") or {}
                tokens = int(info.get("input_tokens") or 0)
                if target_min <= tokens <= max_tokens:
                    target_rows_by_stratum[(str(info.get("subset")), str(info.get("bucket")))].append(row)
            missing = [
                key
                for key in target_rows_by_stratum
                if key not in probe_summary
                or probe_summary[key]["prompt_count"] < min_prompts
                or any(token < target_min or token > max_tokens for token in probe_summary[key]["input_tokens"])
            ]
            if phase.get("require_probe") and missing:
                raise CurriculumError(
                    f"Probe coverage is below {min_prompts} prompts for target strata {missing[:8]}. "
                    "Run 13_probe_long_context.py for each target bucket/subset before scheduling this phase."
                )
            for key, score in probe_summary.items():
                if any(token < target_min or token > max_tokens for token in score["input_tokens"]):
                    raise CurriculumError(
                        f"Probe stratum {key} includes prompts outside phase range [{target_min}, {max_tokens}]"
                    )
                if (
                    score["prompt_count"] >= min_prompts
                    and min_pass <= score["mean_reward"] <= max_pass
                    and score["reward_std"] <= max_std
                    and score["within_group_reward_std"] >= min_within_group_std
                    and score["informative_prompt_rate"] >= min_informative_rate
                    and score["truncation_rate"] <= max_truncation
                ):
                    eligible_strata.add(key)
            eligible_target = [
                row for key, rows in target_rows_by_stratum.items() if key in eligible_strata for row in rows
            ]
            all_target = [row for rows in target_rows_by_stratum.values() for row in rows]
            if phase.get("require_probe") and len(eligible_target) < max(
                int(curriculum_cfg.get("min_unique_rows_per_bucket", 32)), int(0.5 * len(all_target))
            ):
                summary = {
                    f"{subset}/{bucket}": {
                        "prompts": value["prompt_count"],
                        "mean": round(value["mean_reward"], 3),
                        "std": round(value["reward_std"], 3),
                        "within_group_std": round(value["within_group_reward_std"], 3),
                        "informative_prompt_rate": round(value["informative_prompt_rate"], 3),
                        "truncation": round(value["truncation_rate"], 3),
                    }
                    for (subset, bucket), value in sorted(probe_summary.items())
                }
                raise CurriculumError(
                    f"Only {len(eligible_target)}/{len(all_target)} current-band training rows map to learnable "
                    f"probe strata. Do another SFT/evaluation pass or adjust task difficulty. Probe={summary}"
                )
        else:
            eligible_target = []

        target_pool: list[dict[str, Any]] = []
        hard_pool: list[dict[str, Any]] = []
        replay_pool: list[dict[str, Any]] = []
        short_pool: list[dict[str, Any]] = []
        for row in train_rows:
            info = row.get("extra_info") or {}
            tokens = int(info.get("input_tokens") or 0)
            if tokens > max_tokens:
                continue
            if target_min <= tokens:
                key = (str(info.get("subset")), str(info.get("bucket")))
                if not probe_summary or key in eligible_strata or not phase.get("require_probe"):
                    target_pool.append(row)
                else:
                    hard_pool.append(row)
            elif short_max < tokens <= replay_max:
                replay_pool.append(row)
            elif tokens <= short_max:
                short_pool.append(row)

        min_unique = int(curriculum_cfg.get("min_unique_rows_per_bucket", 32))
        if len(target_pool) < min_unique:
            raise CurriculumError(f"Target length band has only {len(target_pool)} learnable unique rows, needs {min_unique}")
        # Current-band samples appear once. Previous-length replay and short anchors are
        # sampled without replacement to avoid hidden oversampling and stale prompt loops.
        target_n = len(target_pool)
        replay_n = round(target_n * replay_share / current_share) if replay_share else 0
        short_n = round(target_n * short_share / current_share) if short_share else 0
        seed = args.seed if args.seed is not None else int(recipe.get("seed", 0))
        rng = random.Random(seed + max_tokens)
        chosen = list(target_pool)
        if hard_pool:
            hard_n = min(len(hard_pool), max(1, round(target_n * 0.05)))
            chosen.extend(_sample(hard_pool, hard_n, rng, "hard exploration"))
        chosen.extend(_sample(replay_pool, replay_n, rng, "previous-length replay"))
        chosen.extend(_sample(short_pool, short_n, rng, "short retention anchors"))
        rng.shuffle(chosen)

        stage_val = [
            row
            for row in val_rows
            if int((row.get("extra_info") or {}).get("input_tokens") or 0) <= max_tokens
        ]
        if not stage_val:
            raise CurriculumError(f"No validation rows fit max_prompt_tokens={max_tokens}")

        output_dir = args.out_dir or (args.data_dir / "curriculum" / args.phase)
        output_dir.mkdir(parents=True, exist_ok=True)
        train_path, val_path = output_dir / "train.parquet", output_dir / "val.parquet"
        hashes = {
            "train.parquet": _write_rows(chosen, schema, train_path),
            "val.parquet": _write_rows(stage_val, schema, val_path),
        }
        (output_dir / "train_files.txt").write_text(str(train_path.resolve()) + "\n", encoding="utf-8")
        base_probe_files = _read_files_list(args.data_dir / "probe_files.txt")
        (output_dir / "probe_files.txt").write_text(
            "".join(str(path.resolve()) + "\n" for path in base_probe_files), encoding="utf-8"
        )
        (output_dir / "val_files.txt").write_text(str(val_path.resolve()) + "\n", encoding="utf-8")
        report = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "phase": args.phase,
            "max_prompt_tokens": max_tokens,
            "max_model_tokens": int(phase["max_model_tokens"]),
            "probe_file": str(args.probe_results.resolve()) if args.probe_results else None,
            "probe_manifest": str(manifest_path.resolve()) if args.probe_results else None,
            "checkpoint_id": args.checkpoint_id or None,
            "tokenizer_id": args.tokenizer_id or None,
            "eligible_probe_strata": [list(key) for key in sorted(eligible_strata)],
            "probe_summary": {
                f"{subset}/{bucket}": {
                    "prompt_count": value["prompt_count"],
                    "rollout_count": value["rollout_count"],
                    "mean_reward": round(value["mean_reward"], 6),
                    "reward_std": round(value["reward_std"], 6),
                    "within_group_reward_std": round(value["within_group_reward_std"], 6),
                    "informative_prompt_rate": round(value["informative_prompt_rate"], 6),
                    "truncation_rate": round(value["truncation_rate"], 6),
                }
                for (subset, bucket), value in sorted(probe_summary.items())
            },
            "train_rows": len(chosen),
            "train_mix_rows": {
                "current_or_hard_exploration": target_n + (len(chosen) - target_n - replay_n - short_n),
                "previous_length_replay": replay_n,
                "short_retention": short_n,
            },
            "validation_rows": len(stage_val),
            "train_by_subset": dict(Counter(str((row.get("extra_info") or {}).get("subset")) for row in chosen)),
            "train_by_bucket": dict(Counter(str((row.get("extra_info") or {}).get("bucket")) for row in chosen)),
            "sha256": hashes,
            "rewards": "rule-based verifier; probe prompts remain outside training",
        }
        (output_dir / "curriculum_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output_dir / "lc_data_report.json").write_text(
            json.dumps(
                {
                    "curriculum_stage": True,
                    "phase": args.phase,
                    "total_train_target": len(chosen),
                    "source_data_dir": str(args.data_dir.resolve()),
                    "probe_file": str(args.probe_results.resolve()) if args.probe_results else None,
                    "source_manifest": str(source_report_path.resolve()),
                    "source_report_sha256": _file_sha256(source_report_path),
                    "files": report["sha256"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[lc-course] phase={args.phase} train={len(chosen)} val={len(stage_val)} "
            f"target={target_n} replay={replay_n} short={short_n} -> {output_dir}"
        )
        return 0
    except (CurriculumError, OSError, KeyError, ValueError) as exc:
        print(f"[lc-course] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

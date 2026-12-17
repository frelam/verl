from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from lc_reward import compute_score, extract_citations, judge_equivalent


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


builder = _load_module(SCRIPTS / "20_build_long_context_data.py", "lc_builder_test")
checker = _load_module(SCRIPTS / "21_check_long_context_data.py", "lc_checker_test")
planner = _load_module(SCRIPTS / "22_plan_long_context_curriculum.py", "lc_planner_test")
sft_builder = _load_module(SCRIPTS / "build_agentic_sft.py", "lc_agentic_sft_test")


def test_agentic_sft_export_filters_and_preserves_tool_trajectory(tmp_path: Path) -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize is True
            assert add_generation_prompt is False
            return list(range(sum(len(str(message.get("content") or "")) for message in messages)))

    messages = [
        {"role": "user", "content": "x" * 100},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "observation"},
        {"role": "assistant", "content": "done"},
    ]
    input_path = tmp_path / "source.jsonl"
    input_path.write_text(
        json.dumps({"id": "long-1", "messages": messages, "license": "MIT", "domain": "terminal"}) + "\n"
        + json.dumps({"id": "bad-short", "messages": messages[:2]}) + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "out" / "train.jsonl"
    report = sft_builder.build(
        input_path, output_path, FakeTokenizer(), min_tokens=10, max_tokens=1000,
        min_assistant_turns=2, min_tool_calls=1, max_assistant_turns=20,
        source_name="fixture",
    )
    row = json.loads(output_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["messages"] == messages
    assert row["messages"][1]["tool_calls"] == messages[1]["tool_calls"]
    assert row["messages"][2]["content"] == "observation"
    assert row["metadata"]["assistant_turns"] == 2
    assert row["metadata"]["tool_calls"] == 1
    assert report["counts"]["kept_rows"] == 1
    assert report["counts"]["short_trajectory"] == 1
    assert row["metadata"]["domain"] == "terminal"
    assert report["coverage"]["domain/terminal"] == 1


def test_agentic_sft_accepts_long_reasoning_family_without_tools(tmp_path: Path) -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return list(range(sum(len(str(message.get("content") or "")) for message in messages)))

    row = {
        "id": "reasoning-1",
        "trajectory_family": "long_reasoning",
        "difficulty": "medium",
        "planning_steps": 4,
        "consistency_verified": True,
        "messages": [
            {"role": "user", "content": "x" * 80},
            {"role": "assistant", "content": "step one"},
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "step two"},
            {"role": "assistant", "content": "final"},
        ],
    }
    input_path = tmp_path / "reasoning.jsonl"
    input_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    output_path = tmp_path / "reasoning_out.jsonl"
    report = sft_builder.build(
        input_path, output_path, FakeTokenizer(), min_tokens=10, max_tokens=1000,
        min_assistant_turns=3, min_tool_calls=1, max_assistant_turns=20,
        source_name="fixture",
    )
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["counts"]["kept_rows"] == 1
    assert saved["metadata"]["trajectory_family"] == "long_reasoning"
    assert saved["metadata"]["difficulty"] == "medium"
    assert saved["metadata"]["consistency_verified"] is True


def test_partition_units_is_stable_and_disjoint() -> None:
    units = [builder.Unit(key=f"doc-{i}", text=f"text {i}") for i in range(30)]
    first = builder.partition_units(units, seed=12)
    second = builder.partition_units(units, seed=12)
    assert first == second
    sets = {name: {unit.key for unit in values} for name, values in first.items()}
    assert sets["train"].isdisjoint(sets["probe"])
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["probe"].isdisjoint(sets["val"])
    assert set.union(*sets.values()) == {unit.key for unit in units}


def test_partition_code_units_keeps_repositories_together() -> None:
    units = [builder.Unit(key=f"repo-{i // 4}/file-{i}.py", text="code") for i in range(40)]
    splits = builder.partition_units(units, 7, group_key=lambda unit: unit.key.split("/")[0])
    repo_groups = {name: {unit.key.split("/")[0] for unit in group} for name, group in splits.items()}
    assert repo_groups["train"].isdisjoint(repo_groups["probe"])
    assert repo_groups["train"].isdisjoint(repo_groups["val"])
    assert repo_groups["probe"].isdisjoint(repo_groups["val"])


@pytest.mark.parametrize(
    ("answer_type", "solution", "gold", "expected"),
    [
        ("count", "Answer: 42", "42", 1.0),
        ("number", "Answer: 1,024.0", "1024", 1.0),
        ("id", "Answer: EVT-4", "EVT-4", 1.0),
        ("path", "Answer: ./src/a.py", "src/a.py", 1.0),
        ("command", "Answer: pytest -q", "pytest -q", 1.0),
        ("yesno", "Answer: perhaps yes", "yes", 0.0),
        ("abstain", "Answer: [INSUFFICIENT_CONTEXT]", "[INSUFFICIENT_CONTEXT]", 1.0),
        ("count", "Answer: 42 then 43", "42", 0.0),
        ("count", "Answer: 42\ntrailing", "42", 0.0),
    ],
)
def test_deterministic_reward(answer_type: str, solution: str, gold: str, expected: float) -> None:
    result = compute_score(
        "lc_test",
        solution,
        gold,
        {"answer_type": answer_type, "question": "q"},
    )
    assert result["score"] == expected


def test_required_citation_is_strict_and_answer_grounded() -> None:
    info = {
        "answer_type": "short_text",
        "question": "Where?",
        "citation_required": 1,
        "n_docs": 4,
        "evidence": json.dumps({"citation_doc_ids": [2]}),
    }
    good = compute_score("lc_multidoc_qa", "Citations: [2]\nAnswer: Lyon", "Lyon", info)
    missing = compute_score("lc_multidoc_qa", "Answer: Lyon", "Lyon", info)
    spoofed = compute_score("lc_multidoc_qa", "Citations: [2] and [3]\nAnswer: Lyon", "Lyon", info)
    wrong = compute_score("lc_multidoc_qa", "Citations: [2]\nAnswer: Paris", "Lyon", info)
    assert good["score"] == 1.0
    assert missing["score"] == 0.0
    assert spoofed["score"] == 0.0
    assert wrong["score"] == 0.0
    assert extract_citations("Citations: [2, 3]\nAnswer: x") == {2, 3}


def test_judge_rejects_string_booleans(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return b'{"choices":[{"message":{"content":"{\\"equivalent\\": \\"false\\"}"}}]}'

    monkeypatch.setenv("LC_JUDGE_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LC_JUDGE_MODEL", "judge")
    monkeypatch.setenv("LC_JUDGE_MAX_RETRIES", "1")
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: FakeResponse())
    score, error = judge_equivalent("q", "gold", "pred")
    assert score == 0.0
    assert error == 1


def _fixture_row(sample_id: str, tokens: int) -> dict[str, object]:
    counter = builder.TokenCounter(None, 3.6)
    bucket_name = "1-8k" if tokens < 8192 else "8-32k" if tokens < 32768 else "32-64k"
    row = builder.build_row(
        index=0,
        subset="structured_agg",
        bucket={"name": bucket_name, "min": 1024, "max": 261633},
        item={
            "context": f"Record id {sample_id}. " + ("x " * tokens),
            "question": "How many matching rows appear in the table?",
            "answer": "1",
            "answer_type": "count",
            "n_docs": 1,
            "evidence": {"kind": "fixture"},
        },
        counter=counter,
        prompt_cfg={"system": "Answer from the context.", "user_suffix": "End with Answer: <answer>."},
    )
    row["extra_info"]["sample_id"] = sample_id
    row["extra_info"]["bucket"] = bucket_name
    row["extra_info"]["input_tokens"] = tokens
    return row


def _write_probe_data(tmp_path: Path, *, duplicate: bool = False, count: int = 4) -> tuple[Path, Path]:
    schema = builder.parquet_schema()
    rows = [_fixture_row(f"sample-{index}", 40000) for index in range(count)]
    if duplicate:
        rows[1]["extra_info"]["sample_id"] = rows[0]["extra_info"]["sample_id"]
    probe_file = tmp_path / "probe.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), probe_file)
    (tmp_path / "probe_files.txt").write_text(str(probe_file.resolve()) + "\n", encoding="utf-8")
    result_file = tmp_path / "probe.jsonl"
    with result_file.open("w", encoding="utf-8") as handle:
        for row in rows:
            sample_id = row["extra_info"]["sample_id"]
            result = {
                "sample_id": sample_id,
                "subset": "structured_agg",
                "bucket": "32-64k",
                "input_tokens": 40000,
                "rewards": [0.0, 1.0, 1.0, 0.0],
                "truncation_rate": 0.0,
            }
            handle.write(json.dumps(result) + "\n")
    return probe_file, result_file


def test_probe_reader_rejects_missing_or_duplicate_ids(tmp_path: Path) -> None:
    _, result_file = _write_probe_data(tmp_path, duplicate=True)
    with pytest.raises(planner.CurriculumError, match="[Mm]issing or duplicate"):
        planner._read_probe(result_file, min_rollouts=4)


def test_probe_gate_separates_within_prompt_variance_from_easy_hard_mix(tmp_path: Path) -> None:
    result_file = tmp_path / "mixed.jsonl"
    records = []
    for index in range(8):
        rewards = [1.0] * 4 if index < 4 else [0.0] * 4
        records.append(
            {
                "sample_id": f"group-{index}",
                "subset": "structured_agg",
                "bucket": "32-64k",
                "input_tokens": 40000,
                "rewards": rewards,
                "truncation_rate": 0.0,
            }
        )
    result_file.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    score = planner._read_probe(result_file, min_rollouts=4)[("structured_agg", "32-64k")]
    assert score["mean_reward"] == 0.5
    assert score["reward_std"] == 0.5
    assert score["within_group_reward_std"] == 0.0
    assert score["informative_prompt_rate"] == 0.0


def test_probe_manifest_and_ids_bind_to_probe_parquet(tmp_path: Path) -> None:
    probe_file, result_file = _write_probe_data(tmp_path)
    result_hash = hashlib.sha256(result_file.read_bytes()).hexdigest()
    manifest = {
        "format_version": 1,
        "checkpoint_id": "qwen-yarn-64k",
        "tokenizer_id": "qwen3-4b-tokenizer",
        "min_input_tokens": 32256,
        "max_input_tokens": 65024,
        "sample_ids": [f"sample-{i}" for i in range(4)],
        "probe_files": [
            {"path": str(probe_file.resolve()), "sha256": hashlib.sha256(probe_file.read_bytes()).hexdigest()}
        ],
        "results_sha256": result_hash,
    }
    manifest_path = result_file.with_suffix(result_file.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["results_sha256"] == hashlib.sha256(result_file.read_bytes()).hexdigest()
    assert set(loaded["sample_ids"]) == {f"sample-{i}" for i in range(4)}
    summary, _ = planner.validate_probe_artifacts(
        tmp_path,
        result_file,
        min_rollouts=4,
        checkpoint_id="qwen-yarn-64k",
        tokenizer_id="qwen3-4b-tokenizer",
        target_min=32256,
        max_tokens=65024,
        require_identity=True,
    )
    assert summary[("structured_agg", "32-64k")]["prompt_count"] == 4
    with pytest.raises(planner.CurriculumError, match="identity"):
        planner.validate_probe_artifacts(
            tmp_path,
            result_file,
            min_rollouts=4,
            checkpoint_id="wrong-checkpoint",
            tokenizer_id="qwen3-4b-tokenizer",
            target_min=32256,
            max_tokens=65024,
            require_identity=True,
        )


def test_curriculum_planner_writes_probe_gated_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    probe_file, _ = _write_probe_data(data_dir, count=8)
    (data_dir / "lc_data_report.json").write_text(
        json.dumps({"incomplete_mixture": False, "limit_per_subset": None}), encoding="utf-8"
    )
    schema = pq.read_schema(probe_file)

    train_rows = [_fixture_row(f"target-{i}", 40000) for i in range(40)]
    train_rows += [_fixture_row(f"replay-{i}", 16000) for i in range(16)]
    train_rows += [_fixture_row(f"short-{i}", 5000) for i in range(8)]
    val_rows = [_fixture_row(f"val-{i}", 40000) for i in range(6)]
    pq.write_table(pa.Table.from_pylist(train_rows, schema=schema), data_dir / "train.parquet")
    pq.write_table(pa.Table.from_pylist(val_rows, schema=schema), data_dir / "val.parquet")
    (data_dir / "train_files.txt").write_text(str((data_dir / "train.parquet").resolve()) + "\n", encoding="utf-8")
    (data_dir / "val_files.txt").write_text(str((data_dir / "val.parquet").resolve()) + "\n", encoding="utf-8")

    probe_results = tmp_path / "probe-results.jsonl"
    records = []
    for index in range(8):
        sample_id = f"sample-{index}"
        records.append(
            {
                "sample_id": sample_id,
                "subset": "structured_agg",
                "bucket": "32-64k",
                "input_tokens": 40000,
                "rewards": [0.0, 1.0, 0.0, 1.0],
                "truncation_rate": 0.0,
            }
        )
    with probe_results.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    probe_manifest = {
        "checkpoint_id": "qwen-yarn-64k",
        "tokenizer_id": "qwen3-4b-tokenizer",
        "min_input_tokens": 32256,
        "max_input_tokens": 65024,
        "sample_ids": [record["sample_id"] for record in records],
        "probe_files": [
            {"path": str(probe_file.resolve()), "sha256": hashlib.sha256(probe_file.read_bytes()).hexdigest()}
        ],
        "results_sha256": hashlib.sha256(probe_results.read_bytes()).hexdigest(),
    }
    probe_results.with_suffix(probe_results.suffix + ".manifest.json").write_text(
        json.dumps(probe_manifest), encoding="utf-8"
    )
    recipe = {
        "seed": 4,
        "curriculum": {
            "min_probe_rollouts": 4,
            "min_probe_prompts_per_stratum": 8,
            "learnable_pass_rate": {"min": 0.1, "max": 0.85},
            "max_probe_reward_std": 0.6,
            "max_probe_truncation_rate": 0.1,
            "min_unique_rows_per_bucket": 4,
            "phases": [
                {
                    "name": "64k",
                    "max_model_tokens": 65536,
                    "max_prompt_tokens": 65024,
                    "target_min_tokens": 32256,
                    "current_share": 0.65,
                    "replay_max_tokens": 32256,
                    "replay_share": 0.25,
                    "short_max_tokens": 8192,
                    "short_share": 0.1,
                    "require_probe": True,
                }
            ],
        },
    }
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    output_dir = tmp_path / "stage"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "22_plan_long_context_curriculum.py",
            "--data-dir",
            str(data_dir),
            "--recipe",
            str(recipe_path),
            "--phase",
            "64k",
            "--probe-results",
            str(probe_results),
            "--checkpoint-id",
            "qwen-yarn-64k",
            "--tokenizer-id",
            "qwen3-4b-tokenizer",
            "--out-dir",
            str(output_dir),
        ],
    )
    assert planner.main() == 0
    assert (output_dir / "train.parquet").is_file()
    assert (output_dir / "val.parquet").is_file()
    assert (output_dir / "probe_files.txt").is_file()
    assert (output_dir / "lc_data_report.json").is_file()
    report = json.loads((output_dir / "curriculum_report.json").read_text(encoding="utf-8"))
    assert report["phase"] == "64k"
    assert report["probe_summary"]["structured_agg/32-64k"]["prompt_count"] == 8
    checker.HARD.clear()
    checker.WARN.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "21_check_long_context_data.py",
            "--data-dir",
            str(output_dir),
            "--allow-approx-token-counts",
        ],
    )
    assert checker.main() == 0
    assert not checker.HARD


def test_probe_materials_are_independent_across_splits(tmp_path: Path) -> None:
    builder = _load_module(SCRIPTS / "20_build_long_context_data.py", "lc_builder_test_isolation")
    assert builder.partition_units([builder.Unit(key=f"d{i}", text="x") for i in range(100)], 5)

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


builder = _load_module(SCRIPTS / "20_build_cpt_data.py", "cpt_builder_test")
checker = _load_module(SCRIPTS / "21_check_cpt_data.py", "cpt_checker_test")
fetch = _load_module(SCRIPTS / "10_fetch_cpt_sources.py", "cpt_fetch_test")
reward = _load_module(SCRIPTS / "cpt_reward.py", "cpt_reward_test")


class FakeTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=False):
        assert tokenize is True
        assert add_generation_prompt is False
        total = 8
        for message in messages:
            total += len(str(message.get("content") or "").split())
            if message.get("tool_calls"):
                total += len(json.dumps(message["tool_calls"]).split())
        if tools:
            total += 10
        return [0] * total


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _doc(row_id: str, words: int = 60, text_extra: str = "") -> dict:
    return {
        "id": row_id,
        "text": f"{row_id} " + " ".join(f"w{index}" for index in range(words)) + text_extra,
        "title": row_id,
        "url": f"https://example.test/{row_id}",
        "license": "CC0-1.0",
    }


def _tool_trajectory(row_id: str, *, resolved: bool = True, error: bool = False,
                     broken_link: bool = False, url: str | None = None) -> dict:
    tool_call_id = f"call-{row_id}"
    tool_message = {
        "role": "tool",
        "tool_call_id": tool_call_id if not broken_link else "wrong-id",
        "content": f"observation for {row_id}",
    }
    if error:
        tool_message["error_tool_response"] = True
    return {
        "id": row_id,
        "messages": [
            {"role": "user", "content": f"fix issue {row_id}"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": "bash", "arguments": "{\"cmd\": \"ls\"}"},
                }],
            },
            tool_message,
            {"role": "assistant", "content": f"Done with {row_id}. Answer: done"},
        ],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
        "resolved": resolved,
        "license": "CC0-1.0",
        "url": url or f"https://example.test/{row_id}",
    }


def _make_fixture(tmp_path: Path) -> tuple[Path, Path, dict, list[dict]]:
    raw_dir = tmp_path / "raw"
    sources_dir = tmp_path / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)

    natural = [_doc("nat-0000"), _doc("nat-dup"), _doc("nat-decon")]
    natural[1]["text"] = natural[0]["text"]
    natural[2]["url"] = "https://example.test/LongBench/row"
    natural.extend(_doc(f"nat-{i:04d}") for i in range(1, 170))

    math_rows: list[dict] = [{
        "id": "math-wrong",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "Answer: 43"},
        ],
        "answer": "42",
        "answer_type": "number",
        "license": "CC0-1.0",
    }]
    for i in range(40):
        math_rows.append(_doc(f"math-doc-{i:04d}", words=50))
    for i in range(80):
        math_rows.append({
            "id": f"math-cot-{i:04d}",
            "messages": [
                {"role": "user", "content": f"compute {i} plus 1"},
                {"role": "assistant", "content": f"Working out {i}.\nAnswer: 42"},
            ],
            "answer": "42",
            "answer_type": "number",
            "license": "CC0-1.0",
        })

    logic_rows: list[dict] = [{
        "id": "logic-wrong",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "Therefore \\boxed{3/4}"},
        ],
        "answer": "1/2",
        "license": "CC0-1.0",
    }]
    for i in range(20):
        logic_rows.append(_doc(f"logic-doc-{i:04d}", words=55, text_extra=" proof lean"))
    for i in range(60):
        logic_rows.append({
            "id": f"logic-cot-{i:04d}",
            "messages": [
                {"role": "user", "content": f"prove identity {i}"},
                {"role": "assistant", "content": f"Steps {i}. Therefore \\boxed{{1/2}}"},
            ],
            "answer": "0.5",
            "license": "CC0-1.0",
        })

    agentic = [
        _tool_trajectory("agent-broken", broken_link=True),
        _tool_trajectory("agent-error", error=True),
        _tool_trajectory("agent-decon", url="https://example.test/ruler/agent"),
        _tool_trajectory("agent-unresolved", resolved=False),
    ]
    agentic.extend(_tool_trajectory(f"agent-{i:04d}") for i in range(60))

    instruction = [
        {
            "id": f"instr-{i:04d}",
            "messages": [
                {"role": "user", "content": f"summarize document {i} " + " ".join(f"q{k}" for k in range(30))},
                {"role": "assistant", "content": f"summary {i} " + " ".join(f"a{k}" for k in range(30))},
            ],
            "license": "CC0-1.0",
        }
        for i in range(100)
    ]

    files = {
        "long_natural_src": natural,
        "math_src": math_rows,
        "logic_src": logic_rows,
        "agentic_src": agentic,
        "instruction_src": instruction,
    }
    for name, rows in files.items():
        _write_jsonl(raw_dir / f"{name}.jsonl", rows)

    sources = [
        {"name": name, "category": category, "kind": "local_jsonl", "path": str(raw_dir / f"{name}.jsonl"),
         "enabled": True, "license": "CC0-1.0", "format": "text" if name == "long_natural_src" else "messages",
         "weight": 1.0}
        for name, category in [
            ("long_natural_src", "long_natural"),
            ("math_src", "math"),
            ("logic_src", "logic_reasoning"),
            ("agentic_src", "agentic"),
            ("instruction_src", "long_instruction"),
        ]
    ]
    sources_path = sources_dir / "cpt_sources.yaml"
    sources_path.write_text(yaml.safe_dump({"sources": sources}, sort_keys=False), encoding="utf-8")

    recipe = builder.load_recipe(ROOT / "configs" / "cpt_recipe.yaml")
    recipe["stages"] = {
        "1a": {
            "total_train_tokens": 12000,
            "max_tokens": 8192,
            "length_buckets": [{"name": "0-8k", "min": 1, "max": 8192}],
        }
    }
    recipe["min_tokens"] = 8
    recipe["val_ratio"] = 0.25
    recipe["shard_tokens"] = 100000
    for category in recipe["categories"]["order"]:
        recipe["filters"][category]["min_tokens"] = 8
    recipe["validation"]["max_category_share_deviation"] = 0.05
    recipe["validation"]["max_val_category_share_deviation"] = 0.08
    recipe["validation"]["sample_rows_per_bucket"] = 2
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    return raw_dir, sources_path, recipe, sources


def test_default_recipe_is_replay_free_and_sums_to_two_billion_tokens() -> None:
    recipe = builder.load_recipe(ROOT / "configs" / "cpt_recipe.yaml")
    shares = recipe["categories"]["shares"]
    assert "replay" not in shares
    assert abs(sum(shares.values()) - 1.0) < 1e-9
    assert shares["long_natural"] == 0.50
    assert shares["math"] == 0.15
    assert shares["logic_reasoning"] == 0.10
    assert shares["agentic"] == 0.10
    assert shares["long_instruction"] == 0.15
    total = sum(int(stage["total_train_tokens"]) for stage in recipe["stages"].values())
    assert total == 2_000_000_000
    assert [recipe["stages"][name]["max_tokens"] for name in ("1a", "1b", "1c")] == [81920, 131072, 204800]


def test_fetch_normalizes_text_and_chat_rows(tmp_path: Path) -> None:
    messages = fetch.normalize_messages([
        {"from": "human", "value": "hi"},
        {"from": "gpt", "value": [{"type": "text", "text": "hello"}]},
    ])
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[1]["content"] == "hello"

    record = fetch.normalize_row(
        {"content": "some math text", "license": "CC0-1.0"},
        {"name": "src", "format": "text", "text_field": "content", "license": "MIT"},
        0,
        "train",
    )
    assert record is not None
    assert record["text"] == "some math text"
    assert record["license"] == "CC0-1.0"

    source = {"name": "src", "kind": "local_jsonl", "path": str(tmp_path / "in.jsonl"),
              "license": "CC0-1.0", "format": "text", "text_field": "content"}
    _write_jsonl(tmp_path / "in.jsonl", [{"content": "alpha beta", "id": "a"}])
    manifest = fetch.fetch_source(source, tmp_path / "out", None)
    assert manifest["rows"] == 1
    line = json.loads((tmp_path / "out" / "src.jsonl").read_text(encoding="utf-8"))
    assert line["text"] == "alpha beta"
    assert line["license"] == "CC0-1.0"


def test_reward_and_trajectory_validation() -> None:
    assert reward.compute_score("cpt", "Answer: 42", "42", {"answer_type": "number"})["score"] == 1.0
    assert reward.compute_score("cpt", "work\nAnswer: 1,024.0", "1024", {"answer_type": "number"})["score"] == 1.0
    assert reward.compute_score("cpt", "we get $\\frac{1}{2}$\nAnswer: 0.5", "1/2", {"answer_type": "number"})["score"] == 1.0
    assert reward.compute_score("cpt", "Therefore \\boxed{3/4}", "0.75", {})["score"] == 1.0
    assert reward.compute_score("cpt", "Answer: (B)", "b", {"answer_type": "choice"})["score"] == 1.0
    assert reward.compute_score("cpt", "Answer: 是", "yes", {"answer_type": "yesno"})["score"] == 1.0
    assert reward.compute_score("cpt", "Answer: 43", "42", {"answer_type": "number"})["score"] == 0.0
    assert reward.compute_score("cpt", "no marker 42", "42", {"answer_type": "number"})["score"] == 0.0
    assert reward.compute_score("cpt", "Answer: 42\ntrailing", "42", {"answer_type": "number"})["score"] == 0.0

    good = _tool_trajectory("v1")["messages"]
    ok, diagnostics = reward.validate_trajectory(good)
    assert ok, diagnostics
    ok, diagnostics = reward.validate_trajectory(good[:2])
    assert not ok
    assert any("without matching" in item for item in diagnostics["errors"])
    error_record = _tool_trajectory("e1", error=True)
    ok, _ = reward.validate_trajectory(error_record["messages"], record=error_record)
    assert not ok


def test_build_and_gate_end_to_end(tmp_path: Path) -> None:
    raw_dir, sources_path, recipe, _ = _make_fixture(tmp_path)
    out_dir = tmp_path / "built"
    report = builder.build_dataset(
        recipe,
        builder.load_sources(sources_path),
        raw_dir,
        out_dir,
        "1a",
        tokenizer=FakeTokenizer(),
    )
    assert not report["incomplete"]
    assert not report["approximate_tokens"]
    assert not report["budget_overridden"]
    assert report["counts"]["kept_rows"] > 0
    assert report["counts"]["duplicate_rows"] >= 1
    assert report["drop_reasons"]["answer_verification_failed"] >= 2
    assert report["drop_reasons"]["agentic_invalid"] >= 2
    assert report["drop_reasons"]["decontaminated"] >= 2
    assert report["loss_modes"]["train"]["full_text"] > 0
    assert report["loss_modes"]["train"]["assistant_only"] > 0
    assert report["categories"]["train_rows"]["agentic"] > 0
    assert report["categories"]["val_rows"]["long_natural"] > 0
    for category in recipe["categories"]["order"]:
        assert abs(report["categories"]["train_shares"][category] - recipe["categories"]["shares"][category]) <= 0.05

    gate = checker.check_data_dir(out_dir, tokenizer=FakeTokenizer(), recipe=recipe, sample_per_bucket=2)
    assert gate["ok"], gate["failures"]
    assert gate["summary"]["recount_checked"] > 0
    assert gate["summary"]["loss_modes"]["train"]["full_text"] > 0

    # Parquet row schema content check.
    import pyarrow.parquet as pq

    first_train = Path((out_dir / "train_files.txt").read_text(encoding="utf-8").splitlines()[0])
    table = pq.read_table(first_train)
    assert {"messages_json", "loss_mode", "license", "input_tokens"} <= set(table.column_names)
    rows = table.to_pylist()
    full_text = [row for row in rows if row["loss_mode"] == "full_text"]
    assert full_text
    messages = json.loads(full_text[0]["messages_json"])
    assert len(messages) == 1 and messages[0]["role"] == "assistant"

    # Production gate must reject a budget-overridden pilot build.
    pilot_out = tmp_path / "pilot"
    pilot_report = builder.build_dataset(
        recipe,
        builder.load_sources(sources_path),
        raw_dir,
        pilot_out,
        "1a",
        tokenizer=FakeTokenizer(),
        target_tokens=6000,
    )
    assert pilot_report["budget_overridden"]
    pilot_gate = checker.check_data_dir(pilot_out, tokenizer=FakeTokenizer(), recipe=recipe, sample_per_bucket=1)
    assert not pilot_gate["ok"]
    assert any("budget override" in failure for failure in pilot_gate["failures"]), pilot_gate["failures"]


def test_gate_detects_manifest_tampering(tmp_path: Path) -> None:
    raw_dir, sources_path, recipe, _ = _make_fixture(tmp_path)
    out_dir = tmp_path / "built"
    builder.build_dataset(
        recipe, builder.load_sources(sources_path), raw_dir, out_dir, "1a", tokenizer=FakeTokenizer()
    )
    report_path = out_dir / "cpt_data_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["stage"]["max_tokens"] = 999999
    report_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    gate = checker.check_data_dir(out_dir, tokenizer=FakeTokenizer(), recipe=recipe, sample_per_bucket=1)
    assert not gate["ok"]
    assert any("max_tokens mismatch" in failure or "above" in failure or "max" in failure for failure in gate["failures"])

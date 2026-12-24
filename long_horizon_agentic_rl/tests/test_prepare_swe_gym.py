import importlib.util
import json
import sys
from pathlib import Path

import pytest


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


PREP = _load("prepare_data_swe_gym_test", "01_prepare_data.py")


def _sample(**overrides):
    base = {
        "instance_id": "pandas-dev__pandas-55512",
        "repo": "pandas-dev/pandas",
        "base_commit": "a" * 40,
        "version": "2.2",
        "problem_statement": "Fix the thing",
        "patch": "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n",
        "test_patch": "diff --git a/tests/test_x.py b/tests/test_x.py\n--- a/tests/test_x.py\n+++ b/tests/test_x.py\n",
        "FAIL_TO_PASS": json.dumps(["tests/test_x.py::test_fix"]),
        "PASS_TO_PASS": ["tests/test_x.py::test_other"],
        "hints_text": "",
        "created_at": "2024-01-01T00:00:00",
    }
    base.update(overrides)
    return base


def test_swe_gym_row_matches_swe_bench_task_shape():
    row = PREP._swe_gym_to_row(_sample(), {})
    assert row["prompt"] == [{"role": "user", "content": "Fix the thing"}]
    task = row["extra_info"]["tools_kwargs"]["task"]
    assert task["name"] == "swe_bench"
    assert task["sandbox"]["image"] == "xingyaoww/sweb.eval.x86_64.pandas-dev_s_pandas-55512:latest"
    assert task["sandbox"]["runtime_timeout"] == 7200.0
    metadata = task["metadata"]
    assert metadata["instance_id"] == "pandas-dev__pandas-55512"
    assert metadata["repo"] == "pandas-dev/pandas"
    assert metadata["base_commit"] == "a" * 40
    assert metadata["version"] == "2.2"
    assert metadata["problem_statement"] == "Fix the thing"
    assert "test_patch" in metadata and "patch" in metadata
    assert json.loads(metadata["FAIL_TO_PASS"]) == ["tests/test_x.py::test_fix"]
    assert isinstance(metadata["PASS_TO_PASS"], str)


def test_swe_gym_row_requires_core_fields():
    with pytest.raises(PREP.DataError, match="base_commit"):
        PREP._swe_gym_to_row(_sample(base_commit=""), {})


def test_swe_gym_image_template_override():
    row = PREP._swe_gym_to_row(
        _sample(),
        {"image_template": "registry.local/swe-gym/{instance_id}:fixed"},
    )
    task = row["extra_info"]["tools_kwargs"]["task"]
    assert task["sandbox"]["image"] == "registry.local/swe-gym/pandas-dev_s_pandas-55512:fixed"

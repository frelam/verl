import hashlib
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


PREP = _load("prepare_data_tc_test", "01_prepare_data.py")
BASE_IMAGE = "registry/base@sha256:" + "b" * 64
VERIFIER_IMAGE = "registry/verifier@sha256:" + "a" * 64


def _infra(tmp_path):
    infra = tmp_path / "infra"
    (infra / "configs").mkdir(parents=True)
    bundle = infra / "terminal_cleanroom_bundle"
    (bundle / "verifiers").mkdir(parents=True)
    script = "import json; print(json.dumps({'resolved': 1}))\n"
    (bundle / "verifiers" / "v1.py").write_bytes(script.encode())
    manifest = {
        "version": 1,
        "verifiers": {
            "v1": {
                "version": "1.0.0",
                "script": "verifiers/v1.py",
                "sha256": hashlib.sha256(script.encode()).hexdigest(),
            }
        },
        "setups": {},
    }
    (bundle / "manifest.yaml").write_text(
        "version: 1\nverifiers: " + json.dumps(manifest["verifiers"]) + "\nsetups: {}\n",
        encoding="utf-8",
    )
    (infra / "configs" / "terminal_cleanroom.yaml").write_text(
        f"""
version: 1
verifier_image: "{VERIFIER_IMAGE}"
bundle_dir: ../terminal_cleanroom_bundle
bundle_manifest: manifest.yaml
allowed_base_images: ["{BASE_IMAGE}"]
protected_prefixes: ["/usr/bin", "/opt", "/bin"]
limits: {{}}
""",
        encoding="utf-8",
    )
    return infra


def _task_dir(infra, name="t1", **contract_overrides):
    path = infra / "terminal_cleanroom_tasks" / name
    path.mkdir(parents=True)
    contract = {
        "version": 1,
        "verifier_id": "v1",
        "verifier_version": "1.0.0",
        "difficulty": "medium",
        "solution_paths": [{"path": "/app", "kind": "dir"}],
    }
    contract.update(contract_overrides)
    (path / "task.yaml").write_text(
        "instance_id: inst-1\n"
        f"base_image: {BASE_IMAGE}\n"
        "prompt:\n  system: be careful\n  user: fix the app\n"
        "agent_timeout: 1800\n"
        "oracle_solution: echo fixed > /app/fix\n"
        "contract: " + json.dumps(contract) + "\n",
        encoding="utf-8",
    )
    return path


def test_build_terminal_cleanroom_rows(tmp_path):
    infra = _infra(tmp_path)
    _task_dir(infra)
    cfg = {"local_dir": "terminal_cleanroom_tasks"}
    rows = PREP._build_terminal_cleanroom_rows("terminal_cleanroom", cfg, infra)
    assert len(rows) == 1
    row = rows[0]
    assert row["prompt"][0]["role"] == "system"
    assert row["prompt"][1]["role"] == "user"
    task = row["extra_info"]["tools_kwargs"]["task"]
    assert task["name"] == "terminal_cleanroom"
    assert task["sandbox"]["image"] == BASE_IMAGE
    metadata = task["metadata"]
    assert metadata["instance_id"] == "inst-1"
    assert metadata["agent_timeout"] == 1800.0
    assert task["agent"]["run_timeout"] == 1800
    assert metadata["terminal_cleanroom"]["verifier_id"] == "v1"
    assert "oracle_solution" in metadata


def test_builder_rejects_unpinned_or_unlisted_image(tmp_path):
    infra = _infra(tmp_path)
    path = _task_dir(infra)
    text = (path / "task.yaml").read_text(encoding="utf-8").replace(BASE_IMAGE, "registry/base:latest")
    (path / "task.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(PREP.DataError):
        PREP._build_terminal_cleanroom_rows("terminal_cleanroom", {}, infra)


def test_builder_rejects_protected_solution_path(tmp_path):
    infra = _infra(tmp_path)
    _task_dir(infra, solution_paths=[{"path": "/usr/bin/python3", "kind": "file"}])
    with pytest.raises(PREP.DataError):
        PREP._build_terminal_cleanroom_rows("terminal_cleanroom", {}, infra)


def test_builder_requires_runtime_config_ready(tmp_path):
    infra = _infra(tmp_path)
    _task_dir(infra)
    config_path = infra / "configs" / "terminal_cleanroom.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(f'allowed_base_images: ["{BASE_IMAGE}"]', "allowed_base_images: []"),
        encoding="utf-8",
    )
    with pytest.raises(PREP.DataError):
        PREP._build_terminal_cleanroom_rows("terminal_cleanroom", {}, infra)

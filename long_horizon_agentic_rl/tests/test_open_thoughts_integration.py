import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


PREP = _load("prepare_data_ot_test", "01_prepare_data.py")
FETCH = _load("fetch_datasets_ot_test", "10_fetch_datasets.py")

BASE_IMAGE = "registry/openthoughts-ubuntu@sha256:" + "b" * 64
VERIFIER_IMAGE = "registry/terminal-cleanroom-verifier@sha256:" + "a" * 64
BUNDLE_VERIFIER = (
    Path(__file__).parents[1] / "terminal_cleanroom_bundle" / "verifiers" / "open_thoughts_workload.py"
)


def _make_infra(tmp_path):
    infra = tmp_path / "infra"
    (infra / "configs").mkdir(parents=True)
    bundle = infra / "terminal_cleanroom_bundle"
    (bundle / "verifiers").mkdir(parents=True)
    script_bytes = BUNDLE_VERIFIER.read_bytes()
    (bundle / "verifiers" / "open_thoughts_workload.py").write_bytes(script_bytes)
    manifest = {
        "version": 1,
        "verifiers": {
            "open_thoughts_workload": {
                "version": "1.0.0",
                "script": "verifiers/open_thoughts_workload.py",
                "sha256": hashlib.sha256(script_bytes).hexdigest(),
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
protected_prefixes: ["/bin", "/usr/bin", "/etc/ld.so.preload", "/etc/ld.so.conf", "/etc/ld.so.conf.d"]
limits: {{}}
""",
        encoding="utf-8",
    )
    return infra


def _make_task(raw_root, name="open_thoughts_agent_rl"):
    task = raw_root / "open_thoughts" / name / "tasks" / "nl2bash-0000"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "solution").mkdir()
    (task / "instruction.md").write_text(
        "Use /usr/bin/python3 to create /app/out.txt containing hello and write /etc/myapp/conf.ini.\n",
        encoding="utf-8",
    )
    (task / "task.toml").write_text(
        '[agent]\ntimeout_sec = 300.0\n\n[verifier]\ntimeout_sec = 30.0\n\n'
        '[metadata]\ndifficulty = "easy"\n',
        encoding="utf-8",
    )
    (task / "environment" / "Dockerfile").write_text(
        "FROM ubuntu:24.04\nWORKDIR /app\nRUN apt-get update && apt-get install -y python3 pytest\n",
        encoding="utf-8",
    )
    (task / "tests" / "test.sh").write_text(
        "#!/bin/bash\nset -e\npytest /tests/test_outputs.py\n",
        encoding="utf-8",
    )
    (task / "tests" / "test_outputs.py").write_text(
        'from pathlib import Path\nassert Path("/app/out.txt").read_text().strip() == "hello"\n'
        'assert Path("/etc/myapp/conf.ini").exists()\n',
        encoding="utf-8",
    )
    (task / "solution" / "solve.sh").write_text(
        "#!/bin/bash\nset -eu\nmkdir -p /app /etc/myapp\nprintf 'hello\\n' > /app/out.txt\n"
        "printf 'enabled=1\\n' > /etc/myapp/conf.ini\n",
        encoding="utf-8",
    )
    return task


def test_build_open_thoughts_rows_converts_harbor_task(tmp_path):
    infra = _make_infra(tmp_path)
    raw_root = tmp_path / "raw"
    _make_task(raw_root)
    cfg = {
        "base_image": BASE_IMAGE,
        "default_solution_paths": ["/app"],
        "min_agent_timeout": 900,
        "default_agent_timeout": 1800,
        "verifier_timeout": 120,
        "max_verifier_timeout": 600,
        "min_runtime_timeout": 1800,
        "runtime_margin": 600,
    }
    rows = PREP._build_open_thoughts_rows("open_thoughts_agent_rl", cfg, infra, raw_root)
    assert len(rows) == 1
    row = rows[0]
    assert row["prompt"][0]["role"] == "user"
    assert "create /app/out.txt" in row["prompt"][0]["content"]
    task = row["extra_info"]["tools_kwargs"]["task"]
    assert task["name"] == "terminal_cleanroom"
    assert task["sandbox"]["image"] == BASE_IMAGE
    assert task["sandbox"]["runtime_timeout"] == 1800.0
    metadata = task["metadata"]
    assert metadata["instance_id"] == "nl2bash-0000"
    assert metadata["agent_timeout"] == 900.0
    assert task["agent"]["run_timeout"] == 900
    contract = metadata["terminal_cleanroom"]
    assert contract["verifier_id"] == "open_thoughts_workload"
    assert contract["verifier_version"] == "1.0.0"
    assert contract["difficulty"] == "easy"
    paths = {item["path"]: item["kind"] for item in contract["solution_paths"]}
    assert "/app" in paths and paths["/app"] == "dir"
    assert "/etc/myapp" in paths and paths["/etc/myapp"] == "dir"
    assert "/usr/bin/python3" not in paths
    # tests 目录里出现的 /tests/... 不能变成 agent solution root（否则 conftest 可被注入）。
    assert "/tests" not in paths
    assert "/logs/verifier" not in paths
    workload = contract["workload"]
    assert "cd /tests" in workload["argv"][-1] and "/tests/test.sh" in workload["argv"][-1]
    file_map = {item["path"]: item["content"] for item in workload["files"]}
    assert "/tests/test.sh" in file_map["tests/test.sh"] or "pytest" in file_map["tests/test.sh"]
    assert 'Path("/app/out.txt")' in file_map["tests/test_outputs.py"]
    assert "base64 -d" in metadata["oracle_solution"]
    assert "solve.sh" in metadata["oracle_solution"]


def test_build_open_thoughts_requires_pinned_base_image(tmp_path):
    infra = _make_infra(tmp_path)
    raw_root = tmp_path / "raw"
    _make_task(raw_root)
    cfg = {"base_image": "", "default_solution_paths": ["/app"]}
    with pytest.raises(PREP.DataError, match="base_image"):
        PREP._build_open_thoughts_rows("open_thoughts_agent_rl", cfg, infra, raw_root)


def test_build_open_thoughts_rejects_unlisted_image(tmp_path):
    infra = _make_infra(tmp_path)
    raw_root = tmp_path / "raw"
    _make_task(raw_root)
    cfg = {
        "base_image": "registry/openthoughts-ubuntu@sha256:" + "c" * 64,
        "default_solution_paths": ["/app"],
    }
    with pytest.raises(PREP.DataError, match="allowed_base_images"):
        PREP._build_open_thoughts_rows("open_thoughts_agent_rl", cfg, infra, raw_root)


def _tar_gz(entries):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content, kind in entries:
            info = tarfile.TarInfo(name)
            if kind == "dir":
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                archive.addfile(info)
            else:
                info.mode = 0o644
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def test_extract_task_tar_gz_is_safe(tmp_path):
    blob = _tar_gz(
        [
            ("task", b"", "dir"),
            ("task/instruction.md", b"do it\n", "file"),
            ("task/tests/test.sh", b"#!/bin/bash\n", "file"),
        ]
    )
    count = FETCH._extract_task_tar_gz(blob, tmp_path / "out")
    assert count == 2
    assert (tmp_path / "out" / "task" / "instruction.md").read_text(encoding="utf-8") == "do it\n"
    assert (tmp_path / "out" / "task" / "tests" / "test.sh").is_file()
    for bad in (
        _tar_gz([("../escape", b"x", "file")]),
        _tar_gz([("task/link", b"", "symlink")]),
    ):
        with pytest.raises(FETCH.FetchError):
            FETCH._extract_task_tar_gz(bad, tmp_path / "bad")


def test_open_thoughts_workload_verifier_parses_markers(tmp_path):
    context = tmp_path / "context.json"
    context.write_text(
        json.dumps(
            {
                "workload": {
                    "exit_code": 0,
                    "timed_out": False,
                    "truncated": False,
                    "stdout": "__OPEN_THOUGHTS_REWARD__=0.75\n__OPEN_THOUGHTS_RC__=0\n",
                    "stderr": "",
                }
            }
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, str(BUNDLE_VERIFIER), "--artifacts", str(tmp_path), "--context", str(context)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["resolved"] == 0.75

    not_run = tmp_path / "not_run.json"
    not_run.write_text(
        json.dumps(
            {
                "workload": {
                    "exit_code": 1,
                    "timed_out": False,
                    "truncated": False,
                    "stdout": "",
                    "stderr": "test.sh failed",
                }
            }
        ),
        encoding="utf-8",
    )
    completed2 = subprocess.run(
        [sys.executable, str(BUNDLE_VERIFIER), "--artifacts", str(tmp_path), "--context", str(not_run)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed2.returncode == 0
    result2 = json.loads(completed2.stdout)
    assert result2["resolved"] == 0.0
    assert "reward file missing" in result2["detail"]


def test_default_solution_paths_do_not_replay_whole_home():
    assert "/root" not in PREP._OPEN_THOUGHTS_DEFAULT_SOLUTION_PATHS
    assert "/home" not in PREP._OPEN_THOUGHTS_DEFAULT_SOLUTION_PATHS


def test_root_and_home_mentions_are_narrowed_to_exact_path():
    protected = ["/bin", "/usr/bin"]
    po = lambda a, b: a == b or a.startswith(b + "/") or b.startswith(a + "/")
    assert PREP._ot_root_for_path("/root/out.txt", protected=protected, paths_overlap=po) == (
        "/root/out.txt",
        "file",
    )
    assert PREP._ot_root_for_path("/home/u/work", protected=protected, paths_overlap=po) == (
        "/home/u/work",
        "dir",
    )


def _load_verifier():
    spec = importlib.util.spec_from_file_location("open_thoughts_workload", BUNDLE_VERIFIER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_verifier_ignores_markers_in_log_tail():
    verifier = _load_verifier()
    stdout = (
        "__OPEN_THOUGHTS_REWARD__=0\n"
        "__OPEN_THOUGHTS_RC__=1\n"
        "some test log\n"
        "__OPEN_THOUGHTS_REWARD__=1.0\n"
        "__OPEN_THOUGHTS_RC__=0\n"
    )
    reward, rc, seen = verifier._parse_markers(stdout)
    assert seen is True
    assert reward == 0.0
    assert rc == 1


def test_verifier_first_reward_marker_wins():
    verifier = _load_verifier()
    stdout = "__OPEN_THOUGHTS_REWARD__=0.25\n__OPEN_THOUGHTS_REWARD__=1.0\n__OPEN_THOUGHTS_RC__=0\n"
    reward, rc, seen = verifier._parse_markers(stdout)
    assert (reward, rc, seen) == (0.25, 0, True)

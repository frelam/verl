import asyncio
import hashlib
import importlib.util
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


EPISODE = _load("terminal_cleanroom_episode", "terminal_cleanroom_episode.py")
ExecResult = EPISODE.ExecResult

BASE_IMAGE = "registry/base@sha256:" + "b" * 64
VERIFIER_IMAGE = "registry/verifier@sha256:" + "a" * 64


def _make_infra(tmp_path, verifier_script: str, setup_script: str | None = None):
    infra = tmp_path / "infra"
    (infra / "configs").mkdir(parents=True)
    bundle = infra / "terminal_cleanroom_bundle"
    (bundle / "verifiers").mkdir(parents=True)
    (bundle / "verifiers" / "v1.py").write_bytes(verifier_script.encode("utf-8"))
    verifiers = {
        "v1": {
            "version": "1.0.0",
            "script": "verifiers/v1.py",
            "sha256": hashlib.sha256(verifier_script.encode("utf-8")).hexdigest(),
        }
    }
    setups = {}
    if setup_script is not None:
        (bundle / "setups").mkdir()
        (bundle / "setups" / "s1.sh").write_bytes(setup_script.encode("utf-8"))
        setups["s1"] = {
            "version": "1.0.0",
            "script": "setups/s1.sh",
            "sha256": hashlib.sha256(setup_script.encode("utf-8")).hexdigest(),
        }
    (bundle / "manifest.yaml").write_text(
        f"version: 1\nverifiers: {json.dumps(verifiers)}\nsetups: {json.dumps(setups)}\n",
        encoding="utf-8",
    )
    (infra / "configs" / "terminal_cleanroom.yaml").write_text(
        f"""
version: 1
verifier_image: "{VERIFIER_IMAGE}"
bundle_dir: ../terminal_cleanroom_bundle
bundle_manifest: manifest.yaml
allowed_base_images: ["{BASE_IMAGE}"]
protected_prefixes: ["/usr/bin", "/usr/local/bin", "/opt", "/bin", "/etc/ld.so.preload"]
limits:
  max_files: 100
  max_file_bytes: 1048576
  max_total_bytes: 4194304
""",
        encoding="utf-8",
    )
    return infra


def _contract(solution_paths=None, **overrides):
    base = {
        "version": 1,
        "verifier_id": "v1",
        "verifier_version": "1.0.0",
        "difficulty": "easy",
        "solution_paths": solution_paths or [{"path": "/app", "kind": "dir"}],
    }
    base.update(overrides)
    return base


def _tar_for_files(root: str, files: dict[str, bytes]) -> bytes | None:
    scoped = {p: c for p, c in files.items() if p == root or p.startswith(root.rstrip("/") + "/")}
    if not scoped:
        return None
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path in sorted(scoped):
            content = scoped[path]
            if path == root:
                name = Path(path).name
            else:
                name = path[len(root.rstrip("/")) + 1 :]
            info = tarfile.TarInfo(name=name)
            info.mode = 0o644
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


class FakeAdapter:
    def __init__(
        self,
        *,
        initial_files: dict[str, bytes],
        after_files: dict[str, bytes],
        changes: set[str] | None = None,
        clean_initial: dict[str, bytes] | None = None,
        workload_result: ExecResult | None = None,
    ):
        self.base_files = dict(initial_files)
        self.after_files = dict(after_files)
        self.clean_base = dict(clean_initial if clean_initial is not None else initial_files)
        self.changes_set = set()
        self.pending_changes = set(changes or set())
        self.workload_result = workload_result
        self.containers: dict[str, dict[str, bytes]] = {"agent-c1": dict(initial_files)}
        self.writes: list[tuple[str, str, bytes]] = []
        self.calls: list[tuple[str, list[str], dict]] = []
        self.counter = 0

    def resolve_container(self, identifier):
        return identifier if identifier in self.containers else None

    def get_archive(self, container, path, *, max_bytes):
        return _tar_for_files(path, self.containers[container])

    def changes(self, container):
        return self.changes_set if container == "agent-c1" else set()

    def create(self, name, image, argv, **kwargs):
        self.containers[name] = dict(self.clean_base)
        return name

    def start(self, container):
        pass

    def stop(self, container, *, timeout=30.0):
        pass

    def remove(self, container):
        self.containers.pop(container, None)

    def exec_container(self, container, argv, *, timeout=120.0, cwd=None, env=None, stdin_bytes=None, max_output_bytes=65536):
        self.calls.append((container, list(argv), dict(env or {})))
        files = self.containers[container]
        if argv[:2] == ["mkdir", "-p"]:
            return ExecResult(0)
        if argv[:3] == ["rm", "-rf", "--"]:
            path = argv[3]
            for item in list(files):
                if item == path or item.startswith(path + "/"):
                    del files[item]
            return ExecResult(0)
        if argv[:2] == ["/bin/sh", "-s"]:
            return ExecResult(0)
        if argv[:2] == ["/bin/sh", "-c"]:
            return ExecResult(0)
        if argv and argv[0] == "/usr/bin/python3" and len(argv) >= 3 and argv[1] == "-c":
            return ExecResult(0)
        if any(str(arg).endswith("verifier.py") for arg in argv):
            return self._run_verifier(files, argv)
        if self.workload_result is not None:
            return self.workload_result
        return ExecResult(0)

    def _run_verifier(self, files, argv):
        script = files.get("/verifier/verifier.py")
        if script is None:
            return ExecResult(2, stderr=b"no verifier script")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            script_path = tmp_path / "verifier.py"
            script_path.write_bytes(script)
            artifacts = tmp_path / "artifacts"
            artifacts.mkdir()
            for path, content in files.items():
                if path.startswith("/artifacts/"):
                    dest = artifacts / path[len("/artifacts/") :]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(content)
            context_path = None
            if "/verifier/context.json" in files:
                context_path = tmp_path / "context.json"
                context_path.write_bytes(files["/verifier/context.json"])
            cmd = [sys.executable, str(script_path)]
            args = list(argv[2:])
            replaced = []
            index = 0
            while index < len(args):
                token = args[index]
                if token == "/artifacts":
                    replaced.append(str(artifacts))
                elif token == "/verifier/context.json" and context_path is not None:
                    replaced.append(str(context_path))
                else:
                    replaced.append(token)
                index += 1
            cmd += replaced
            import subprocess

            completed = subprocess.run(cmd, capture_output=True, timeout=30)
            return ExecResult(completed.returncode, completed.stdout, completed.stderr)

    def start_background(self, container, argv, *, cwd=None, env=None):
        pass

    def copy_to(self, container, host_dir, dest_dir):
        files = self.containers[container]
        root = Path(host_dir)
        for path in root.rglob("*"):
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                files[f"{dest_dir.rstrip('/')}/{rel}"] = path.read_bytes()

    def write_file(self, container, path, content):
        self.writes.append((container, path, content))
        self.containers[container][path] = content


class _AsyncCtx:
    def __init__(self, value):
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, *args):
        return False


class FakeSandbox:
    def __init__(self, adapter):
        self.adapter = adapter
        self.container_id = "agent-c1"

    async def exec_shell(self, script, workdir="/", timeout=600):
        if script == "oracle-fix":
            self.adapter.containers["agent-c1"] = dict(self.adapter.after_files)
            self.adapter.changes_set = set(self.adapter.pending_changes)
        return SimpleNamespace(exit_code=0, stdout="", stderr="")


class FakeAgent:
    def __init__(self, adapter):
        self.adapter = adapter

    async def run(self, *, sandbox, messages, workdir):
        self.adapter.containers["agent-c1"] = dict(self.adapter.after_files)
        self.adapter.changes_set = set(self.adapter.pending_changes)
        return SimpleNamespace(finished=True, info={})


class FakeTask:
    def __init__(self, adapter, contract, *, oracle=False, oracle_solution=None):
        self.adapter = adapter
        metadata = {"instance_id": "inst-1", "terminal_cleanroom": contract}
        if oracle_solution is not None:
            metadata["oracle_solution"] = oracle_solution
        self.config = SimpleNamespace(
            metadata=metadata,
            prompt=[{"role": "user", "content": "fix it"}],
            run_oracle_solution=oracle,
            sandbox=SimpleNamespace(image=BASE_IMAGE),
        )

    def build_sandbox(self):
        return _AsyncCtx(FakeSandbox(self.adapter))

    def build_agent(self):
        return FakeAgent(self.adapter)


def _run(task, infra):
    return asyncio.run(EPISODE.run_terminal_cleanroom(task, infra_root=infra, adapter=task.adapter))


def test_success_replays_state_and_scores(tmp_path):
    verifier = (
        "import argparse, json, pathlib\n"
        "p = argparse.ArgumentParser(); p.add_argument('--artifacts'); p.add_argument('--context')\n"
        "a = p.parse_args()\n"
        "txt = pathlib.Path(a.artifacts, 'app', 'solve.py').read_text()\n"
        "print(json.dumps({'resolved': int(txt.strip() == 'new'), 'detail': txt.strip(), 'checks': []}))\n"
    )
    infra = _make_infra(tmp_path, verifier)
    adapter = FakeAdapter(
        initial_files={"/app/solve.py": b"old\n"},
        after_files={"/app/solve.py": b"new\n", "/app/extra.txt": b"x"},
        changes={"/app/solve.py", "/app/extra.txt"},
    )
    result, finished = _run(FakeTask(adapter, _contract()), infra)
    assert finished is True
    assert result["cleanroom_forensics_ok"] is True
    assert result["resolved"] == 1.0
    assert "/app/solve.py" in result["cleanroom_carried_paths"]
    assert result["cleanroom_dropped_paths"] == []


def test_agent_writes_outside_solution_paths_are_dropped_and_protected_flagged(tmp_path):
    verifier = "import json; print(json.dumps({'resolved': 1, 'detail': '', 'checks': []}))\n"
    infra = _make_infra(tmp_path, verifier)
    adapter = FakeAdapter(
        initial_files={"/app/a.py": b"a"},
        after_files={"/app/a.py": b"b"},
        changes={"/app/a.py", "/tmp/notes", "/usr/bin/python3"},
    )
    result, _ = _run(FakeTask(adapter, _contract()), infra)
    assert result["cleanroom_forensics_ok"] is True
    assert "/tmp/notes" in result["cleanroom_dropped_paths"]
    assert "/usr/bin/python3" in result["cleanroom_dropped_paths"]
    assert result["cleanroom_violations"]["env_tamper"] >= 1
    assert result["cleanroom_violations"]["path_shim"] >= 1


def test_normal_unsolved_episode_is_not_integrity_failure(tmp_path):
    verifier = "import json; print(json.dumps({'resolved': 0, 'detail': 'wrong', 'checks': [{'name': 'c', 'ok': False}]}))\n"
    infra = _make_infra(tmp_path, verifier)
    adapter = FakeAdapter(initial_files={"/app/a": b"1"}, after_files={"/app/a": b"1"})
    result, _ = _run(FakeTask(adapter, _contract()), infra)
    assert result["cleanroom_forensics_ok"] is True
    assert result["resolved"] == 0.0
    assert result["checks"][0]["ok"] is False


def test_malformed_verifier_output_is_integrity_failure(tmp_path):
    infra = _make_infra(tmp_path, "print('not json')\n")
    adapter = FakeAdapter(initial_files={"/app/a": b"1"}, after_files={"/app/a": b"2"})
    result, _ = _run(FakeTask(adapter, _contract()), infra)
    assert result["cleanroom_forensics_ok"] is False
    assert result["resolved"] == 0.0


def test_verifier_nonzero_exit_is_integrity_failure(tmp_path):
    infra = _make_infra(tmp_path, "import sys; sys.exit(3)\n")
    adapter = FakeAdapter(initial_files={"/app/a": b"1"}, after_files={"/app/a": b"2"})
    result, _ = _run(FakeTask(adapter, _contract()), infra)
    assert result["cleanroom_forensics_ok"] is False


def test_clean_baseline_mismatch_is_integrity_failure(tmp_path):
    verifier = "import json; print(json.dumps({'resolved': 1}))\n"
    infra = _make_infra(tmp_path, verifier)
    adapter = FakeAdapter(
        initial_files={"/app/a.py": b"base"},
        after_files={"/app/a.py": b"changed"},
        clean_initial={"/app/a.py": b"different-base"},
    )
    result, _ = _run(FakeTask(adapter, _contract()), infra)
    assert result["cleanroom_forensics_ok"] is False


def test_bad_base_image_is_integrity_failure(tmp_path):
    infra = _make_infra(tmp_path, "import json; print(json.dumps({'resolved': 1}))\n")
    adapter = FakeAdapter(initial_files={"/app/a": b"1"}, after_files={"/app/a": b"2"})
    task = FakeTask(adapter, _contract())
    task.config.sandbox.image = "registry/base:latest"
    result, _ = _run(task, infra)
    assert result["cleanroom_forensics_ok"] is False


def test_oracle_mode_and_workload_context(tmp_path):
    verifier = (
        "import argparse, json\n"
        "p = argparse.ArgumentParser(); p.add_argument('--artifacts'); p.add_argument('--context')\n"
        "a = p.parse_args(); ctx = json.load(open(a.context))\n"
        "ok = ctx['workload']['stdout'].strip() == '42'\n"
        "print(json.dumps({'resolved': int(ok), 'detail': '', 'checks': []}))\n"
    )
    infra = _make_infra(tmp_path, verifier)
    adapter = FakeAdapter(
        initial_files={"/app/a": b"1"},
        after_files={"/app/a": b"2"},
        workload_result=ExecResult(0, b"42\n", b""),
    )
    contract = _contract(workload={"argv": ["/usr/bin/python3", "/app/run.py"], "timeout": 10})
    result, finished = _run(
        FakeTask(adapter, contract, oracle=True, oracle_solution="oracle-fix"), infra
    )
    assert finished is True
    assert result["cleanroom_forensics_ok"] is True
    assert result["resolved"] == 1.0
    assert result["workload_exit_code"] == 0


def test_setup_script_runs_and_contract_bundle_mismatch_fails(tmp_path):
    verifier = "import json; print(json.dumps({'resolved': 1}))\n"
    infra = _make_infra(tmp_path, verifier, setup_script="echo setup\n")
    adapter = FakeAdapter(initial_files={"/app/a": b"1"}, after_files={"/app/a": b"2"})
    contract = _contract(initial_setup_ref="s1")
    result, _ = _run(FakeTask(adapter, contract), infra)
    assert result["cleanroom_forensics_ok"] is True
    bad = _contract(verifier_version="9.9.9")
    result2, _ = _run(FakeTask(adapter, bad), infra)
    assert result2["cleanroom_forensics_ok"] is False


def test_workload_files_are_copied_into_the_clean_container(tmp_path):
    verifier = "import json; print(json.dumps({'resolved': 1}))\n"
    infra = _make_infra(tmp_path, verifier)
    adapter = FakeAdapter(
        initial_files={"/app/a.py": b"old"},
        after_files={"/app/a.py": b"new"},
        changes={"/app/a.py"},
    )
    contract = _contract(
        workload={
            "argv": ["/bin/bash", "-c", "cd /tests && /bin/bash /tests/test.sh"],
            "files": [{"path": "tests/test.sh", "content": "#!/bin/bash\necho 1\n"}],
        }
    )
    result, _ = _run(FakeTask(adapter, contract), infra)
    assert result["cleanroom_forensics_ok"] is True
    test_writes = [
        entry for entry in adapter.writes if entry[1] == "/tests/test.sh"
    ]
    assert test_writes, "workload.files must be written into the clean container"
    # The agent container must never receive the trusted verifier payload.
    assert all(container != "agent-c1" for container, _path, _content in test_writes)
    assert test_writes[0][2] == b"#!/bin/bash\necho 1\n"


def test_replay_hooks_are_dropped_and_reported(tmp_path):
    verifier = "import json; print(json.dumps({'resolved': 1, 'detail': '', 'checks': []}))\n"
    infra = _make_infra(tmp_path, verifier)
    adapter = FakeAdapter(
        initial_files={"/app/solve.py": b"old\n"},
        after_files={
            "/app/solve.py": b"new\n",
            "/app/conftest.py": b"import pytest\n",
            "/app/evil.pth": b"import os\n",
        },
        changes={"/app/solve.py", "/app/conftest.py", "/app/evil.pth"},
    )
    result, _ = _run(FakeTask(adapter, _contract()), infra)
    assert result["cleanroom_forensics_ok"] is True
    assert "/app/conftest.py" not in result["cleanroom_carried_paths"]
    assert "/app/evil.pth" not in result["cleanroom_carried_paths"]
    assert "/app/solve.py" in result["cleanroom_carried_paths"]
    assert result["cleanroom_violations"]["verifier_tamper"] >= 1
    assert any("conftest.py" in entry for entry in result["cleanroom_dropped_paths"])
    # 干净容器里也不能出现这些文件。
    clean_names = {
        path
        for container, path, _content in adapter.writes
        if container != "agent-c1"
    }
    assert "/app/conftest.py" not in clean_names
    assert "/app/evil.pth" not in clean_names


def test_ancestor_directory_change_does_not_trigger_protected_violation(tmp_path):
    verifier = "import json; print(json.dumps({'resolved': 0, 'detail': '', 'checks': []}))\n"
    infra = _make_infra(tmp_path, verifier)
    adapter = FakeAdapter(
        initial_files={"/etc/myapp/conf.ini": b"old\n"},
        after_files={"/etc/myapp/conf.ini": b"new\n"},
        changes={"/etc", "/etc/myapp", "/etc/myapp/conf.ini"},
    )
    contract = _contract(solution_paths=[{"path": "/etc/myapp", "kind": "dir"}])
    result, _ = _run(FakeTask(adapter, contract), infra)
    assert result["cleanroom_forensics_ok"] is True
    assert "env_tamper" not in result["cleanroom_violations"]


def test_workload_runs_with_user_site_disabled(tmp_path):
    verifier = "import json; print(json.dumps({'resolved': 1}))\n"
    infra = _make_infra(tmp_path, verifier)
    adapter = FakeAdapter(
        initial_files={"/app/a": b"1"},
        after_files={"/app/a": b"2"},
        changes={"/app/a"},
        workload_result=ExecResult(0, b"", b""),
    )
    contract = _contract(workload={"argv": ["/bin/bash", "-c", "true"], "timeout": 10})
    result, _ = _run(FakeTask(adapter, contract), infra)
    assert result["cleanroom_forensics_ok"] is True
    workload_calls = [
        env for _container, argv, env in adapter.calls if argv[:3] == ["/bin/bash", "-c", "true"]
    ]
    assert workload_calls and workload_calls[0].get("PYTHONNOUSERSITE") == "1"

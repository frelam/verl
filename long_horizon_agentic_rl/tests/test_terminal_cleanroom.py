import importlib.util
import io
import sys
import tarfile
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "terminal_cleanroom.py"
SPEC = importlib.util.spec_from_file_location("terminal_cleanroom", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules["terminal_cleanroom"] = MODULE
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def _contract(**overrides):
    base = {
        "version": 1,
        "verifier_id": "v1",
        "verifier_version": "1.0.0",
        "difficulty": "medium",
        "initial_setup_ref": None,
        "solution_paths": [{"path": "/app", "kind": "dir"}],
    }
    base.update(overrides)
    return base


def _tar(entries):
    """entries: list of (name, bytes|None) where None means directory."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, content in entries:
            info = tarfile.TarInfo(name=name)
            if content is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                archive.addfile(info)
            else:
                info.mode = 0o644
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


# ---------------------------------------------------------------- contract


def test_valid_contract_normalizes():
    contract = MODULE.validate_contract(_contract())
    assert contract.version == 1
    assert contract.solution_paths[0].path == "/app"
    assert contract.services == ()


def test_overlapping_solution_paths_rejected():
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_contract(
            _contract(solution_paths=[{"path": "/app"}, {"path": "/app/web"}])
        )


def test_protected_toolchain_path_rejected():
    for path in ("/usr/bin", "/usr/bin/python3", "/bin/sh", "/opt/venv", "/etc/ld.so.preload", "/"):
        with pytest.raises(MODULE.ContractError):
            MODULE.validate_contract(_contract(solution_paths=[{"path": path}]))


def test_reserved_eval_paths_rejected():
    for path in ("/tests", "/tests/test_a.py", "/logs", "/logs/verifier"):
        with pytest.raises(MODULE.ContractError):
            MODULE.validate_contract(_contract(solution_paths=[{"path": path}]))


def test_workload_file_may_not_overlap_solution_paths():
    base = {
        "version": 1,
        "verifier_id": "v1",
        "verifier_version": "1.0.0",
        "solution_paths": [{"path": "/app", "kind": "dir"}],
        "workload": {
            "argv": ["/bin/bash", "-c", "true"],
            "files": [{"path": "app/conftest.py", "content": "x"}],
        },
    }
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_contract(base)


def test_replay_hook_paths_are_recognised():
    for path in (
        "/app/conftest.py",
        "/root/.local/lib/python3.11/site-packages/sitecustomize.py",
        "/app/usercustomize.py",
        "/app/evil.pth",
        "/root/.bashrc",
        "/app/pytest.ini",
    ):
        assert MODULE.is_replay_hook_path(path), path
    assert not MODULE.is_replay_hook_path("/app/solution.py")


def test_non_normalized_paths_rejected():
    for path in ("relative/path", "/app/../etc", "/app/", "/", "/app//x"):
        with pytest.raises(MODULE.ContractError):
            MODULE.validate_contract(_contract(solution_paths=[{"path": path}]))


def test_unknown_contract_field_rejected():
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_contract(_contract(extra=1))


def test_verifier_allowlist_checked():
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_contract(_contract(), known_verifiers={})
    ok = MODULE.validate_contract(
        _contract(), known_verifiers={"v1": {"version": "1.0.0"}}
    )
    assert ok.verifier_id == "v1"
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_contract(
            _contract(), known_verifiers={"v1": {"version": "2.0.0"}}
        )


def test_services_and_workload_shape():
    contract = MODULE.validate_contract(
        _contract(
            services=[
                {
                    "name": "web",
                    "argv": ["/usr/bin/python3", "/app/server.py"],
                    "cwd": "/app",
                    "env": {"PORT": "8000"},
                    "timeout": 30,
                    "readiness": {"type": "tcp", "value": "127.0.0.1:8000"},
                }
            ],
            workload={"argv": ["/usr/bin/python3", "/app/run.py"], "timeout": 10},
        )
    )
    assert contract.services[0].name == "web"
    assert contract.workload is not None and contract.workload.timeout == 10
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_contract(_contract(services=[{"name": "x", "argv": []}]))
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_contract(
            _contract(services=[{"name": "x", "argv": ["/bin/x"], "readiness": {"type": "whatever", "value": "x"}}])
        )


def test_workload_files_are_validated_and_serialized():
    contract = MODULE.validate_contract(
        _contract(
            workload={
                "argv": ["/bin/bash", "-c", "cd /tests && /bin/bash /tests/test.sh"],
                "files": [
                    {"path": "tests/test.sh", "content": "#!/bin/bash\necho 1\n"},
                    {"path": "tests/test_a.py", "content": "assert True\n"},
                ],
            }
        )
    )
    assert contract.workload is not None
    assert contract.workload.files == (
        ("tests/test.sh", "#!/bin/bash\necho 1\n"),
        ("tests/test_a.py", "assert True\n"),
    )
    bad_file_sets = [
        [{"path": "/etc/passwd", "content": "x"}],
        [{"path": "../outside", "content": "x"}],
        [{"path": "tests//a", "content": "x"}],
        [{"path": "tests/a", "content": "a\x00b"}],
        [{"path": "etc/ld.so.preload", "content": "x"}],
        [{"path": "tests/a", "content": "1"}, {"path": "tests/a", "content": "2"}],
        [{"path": "tests/a", "content": "1", "mode": "755"}],
    ]
    for files in bad_file_sets:
        with pytest.raises(MODULE.ContractError, match="workload.files"):
            MODULE.validate_contract(_contract(workload={"argv": ["/bin/true"], "files": files}))
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_contract(_contract(workload={"argv": ["/bin/true"], "files": {"path": "tests/a", "content": "x"}}))


# ---------------------------------------------------------------- archives


def test_scan_archive_builds_manifest_and_contents():
    root = MODULE.SolutionPath("/app")
    data = _tar([("app", None), ("app/main.py", b"print(1)\n"), ("app/run.sh", b"#!/bin/sh\n")])
    manifest, contents = MODULE.scan_archive(data, root)
    assert manifest["/app"].kind == "dir"
    assert manifest["/app/main.py"].size == 9
    assert contents["/app/run.sh"].startswith(b"#!/bin/sh")
    assert manifest["/app/main.py"].sha256 == MODULE.hashlib.sha256(b"print(1)\n").hexdigest()


def test_scan_archive_accepts_relative_member_names():
    root = MODULE.SolutionPath("/app")
    data = _tar([("main.py", b"x=1\n")])
    manifest, _ = MODULE.scan_archive(data, root)
    assert list(manifest) == ["/app/main.py"]


def test_scan_archive_respects_include_exclude():
    root = MODULE.SolutionPath("/app", include=("*.py",), exclude=("ignore.py",))
    data = _tar([("app/a.py", b"a"), ("app/b.txt", b"b"), ("app/ignore.py", b"i")])
    manifest, _ = MODULE.scan_archive(data, root)
    assert list(manifest) == ["/app/a.py"]


def test_scan_archive_rejects_links_and_escapes():
    root = MODULE.SolutionPath("/app")
    for entries in (
        [("app/link", None)],
        [("../etc/passwd", b"x")],
    ):
        data = _tar(entries)
        if entries[0][1] is None:
            # turn the directory entry into a symlink
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w") as archive:
                info = tarfile.TarInfo("app/link")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                archive.addfile(info)
            data = buffer.getvalue()
        with pytest.raises(MODULE.ArchiveError):
            MODULE.scan_archive(data, root)


def test_scan_archive_rejects_duplicate_and_oversized():
    root = MODULE.SolutionPath("/app")
    data = _tar([("app/a", b"1"), ("app/a", b"2")])
    with pytest.raises(MODULE.ArchiveError):
        MODULE.scan_archive(data, root)
    data = _tar([("app/big", b"x" * 11)])
    with pytest.raises(MODULE.ArchiveError):
        MODULE.scan_archive(data, root, limits=MODULE.Limits(max_file_bytes=10))


def test_scan_archive_file_root():
    root = MODULE.SolutionPath("/etc/app.conf", kind="file")
    data = _tar([("app.conf", b"key=value\n")])
    manifest, contents = MODULE.scan_archive(data, root)
    assert list(manifest) == ["/etc/app.conf"]
    assert contents["/etc/app.conf"] == b"key=value\n"


# ---------------------------------------------------------------- delta


def _scan(entries):
    return MODULE.scan_archive(_tar(entries), MODULE.SolutionPath("/app"))


def test_delta_add_modify_delete_and_type_change():
    base_manifest, base_contents = _scan(
        [("app/a.py", b"a=1\n"), ("app/b.py", b"b=1\n"), ("app/old.py", b"old")]
    )
    final_manifest, final_contents = _scan(
        [("app/a.py", b"a=2\n"), ("app/b.py", b"b=1\n"), ("app/new.py", b"new")]
    )
    plan = MODULE.plan_delta(base_manifest, final_manifest, final_contents)
    assert plan.files == ("/app/a.py", "/app/new.py")
    assert plan.removed_files == ("/app/old.py",)
    assert plan.unchanged == 1
    # type change: file -> dir and dir -> file
    base3, _ = _scan([("app/a.py", b"a=1\n"), ("app/old.py", None)])
    final3, contents3 = _scan([("app/a.py", None), ("app/old.py", b"file")])
    plan3 = MODULE.plan_delta(base3, final3, contents3)
    assert "/app/a.py" in plan3.dirs and "/app/a.py" in plan3.removed_files
    assert "/app/old.py" in plan3.files and "/app/old.py" in plan3.removed_dirs


def test_build_and_extract_delta_tar(tmp_path):
    base_manifest, _ = _scan([("app/a.py", b"a=1\n")])
    final_manifest, final_contents = _scan(
        [("app/a.py", b"a=2\n"), ("app/bin/run.sh", b"#!/bin/sh\n")]
    )
    plan = MODULE.plan_delta(base_manifest, final_manifest, final_contents)
    data = MODULE.build_delta_tar(plan, final_manifest, final_contents)
    files, dirs, _ = MODULE.extract_delta_tar(data, str(tmp_path))
    extracted = {Path(p).relative_to(tmp_path).as_posix() for p in files}
    assert extracted == {"app/a.py", "app/bin/run.sh"}
    assert (tmp_path / "app" / "a.py").read_bytes() == b"a=2\n"
    assert (tmp_path / "app" / "bin").is_dir()


def test_delta_tar_rejects_missing_content():
    manifest = {"/app/a.py": MODULE.FileState("file", 0o644, 3, "x")}
    plan = MODULE.DeltaPlan(files=("/app/a.py",), dirs=(), removed_files=(), removed_dirs=(), unchanged=0)
    with pytest.raises(MODULE.ArchiveError):
        MODULE.build_delta_tar(plan, manifest, {})


def test_setuid_bit_cleared():
    assert MODULE._safe_mode(0o4755) == 0o755
    assert MODULE._safe_mode(0o2755) == 0o755


# ---------------------------------------------------------------- verifier result


def test_validate_verifier_result():
    result = MODULE.validate_verifier_result(
        {"resolved": 1, "detail": "ok", "checks": [{"name": "c1", "ok": True}]}
    )
    assert result["resolved"] == 1.0
    assert result["checks"][0]["name"] == "c1"
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_verifier_result({"resolved": 2})
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_verifier_result({"resolved": 1, "extra": "x"})
    with pytest.raises(MODULE.ContractError):
        MODULE.validate_verifier_result({"resolved": True, "checks": [{"name": 1, "ok": True}]})

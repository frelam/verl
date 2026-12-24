"""Host-controlled clean-room episode for ``terminal_cleanroom`` tasks.

Evidence crosses the container boundary only as passive data: host reads the agent
container's declared ``solution_paths`` via the Docker daemon, replays the delta into a
fresh container from the same pinned image, and runs the trusted verifier in a separate
container. Verifier code and test inputs never enter the agent container; agent-written
programs are only executed in the disposable container under resource/time limits and
their observable output is handed to the verifier as bounded data.

All failure modes are fail-closed: contract/image/manifest/apply/verifier-protocol
problems are *integrity failures* (``cleanroom_forensics_ok=False`` -> episode 0);
ordinary task failures (wrong answer, service not ready, workload timeout) are normal
unresolved episodes.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import logging
import os
import posixpath
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)


def _load_pure():
    try:
        import terminal_cleanroom as module  # type: ignore[import-not-found]

        return module
    except ImportError:
        path = Path(__file__).with_name("terminal_cleanroom.py")
        spec = importlib.util.spec_from_file_location("terminal_cleanroom", path)
        if spec is None or spec.loader is None:
            raise
        module = importlib.util.module_from_spec(spec)
        sys.modules["terminal_cleanroom"] = module
        spec.loader.exec_module(module)
        return module


tc = _load_pure()

_KEEPALIVE_ARGS = ["/bin/sh", "-c", "trap 'exit 0' TERM INT; while :; do sleep 3600; done"]
_SHIM_NAMES = frozenset(
    {"git", "python", "python3", "pytest", "bash", "sh", "cat", "find", "sha256sum", "sort", "xargs", "cut", "stat", "head"}
)


class IntegrityError(RuntimeError):
    """Evaluation cannot be trusted: the episode must score 0."""


class DockerError(RuntimeError):
    pass


@dataclass
class ExecResult:
    exit_code: int
    stdout: bytes = b""
    stderr: bytes = b""
    timed_out: bool = False
    truncated: bool = False


@dataclass
class RuntimeConfig:
    verifier_image: str
    bundle_dir: Path
    verifiers: dict[str, Any]
    setups: dict[str, Any]
    allowed_base_images: tuple[str, ...]
    protected_prefixes: tuple[str, ...]
    limits: Any
    max_verifier_output_bytes: int = 65536
    service_start_timeout: float = 120.0
    workload_timeout: float = 120.0
    container_stop_timeout: float = 30.0
    setup_timeout: float = 600.0
    verifier_timeout: float = 120.0
    eval_cpus: str = "2"
    eval_memory: str = "4g"
    eval_pids_limit: int = 512


def load_runtime_config(infra_root: Path) -> RuntimeConfig:
    import yaml

    path = infra_root / "configs" / "terminal_cleanroom.yaml"
    if not path.is_file():
        raise IntegrityError(f"缺少受信配置 {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    verifier_image = os.environ.get("TERMINAL_CLEANROOM_VERIFIER_IMAGE", "").strip() or str(
        raw.get("verifier_image") or ""
    ).strip()
    bundle_dir = (path.parent / str(raw.get("bundle_dir", "../terminal_cleanroom_bundle"))).resolve()
    manifest_path = bundle_dir / str(raw.get("bundle_manifest", "manifest.yaml"))
    if not manifest_path.is_file():
        raise IntegrityError(f"缺少受信 bundle manifest: {manifest_path}")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    verifiers = manifest.get("verifiers") or {}
    setups = manifest.get("setups") or {}
    if not isinstance(verifiers, dict) or not isinstance(setups, dict):
        raise IntegrityError("bundle manifest 的 verifiers/setups 必须是 mapping")
    limits_raw = raw.get("limits") or {}
    limits = tc.Limits(
        max_files=int(limits_raw.get("max_files", 5000)),
        max_file_bytes=int(limits_raw.get("max_file_bytes", 50 * 1024 * 1024)),
        max_total_bytes=int(limits_raw.get("max_total_bytes", 256 * 1024 * 1024)),
        max_paths=int(limits_raw.get("max_paths", 64)),
        max_archive_entries=int(limits_raw.get("max_archive_entries", 10000)),
    )
    eval_raw = raw.get("eval_container") or {}
    return RuntimeConfig(
        verifier_image=verifier_image,
        bundle_dir=bundle_dir,
        verifiers=verifiers,
        setups=setups,
        allowed_base_images=tuple(str(x) for x in (raw.get("allowed_base_images") or [])),
        protected_prefixes=tuple(
            str(x) for x in (raw.get("protected_prefixes") or tc.DEFAULT_PROTECTED_PREFIXES)
        ),
        limits=limits,
        max_verifier_output_bytes=int(limits_raw.get("max_verifier_output_bytes", 65536)),
        service_start_timeout=float(limits_raw.get("service_start_timeout", 120)),
        workload_timeout=float(limits_raw.get("workload_timeout", 120)),
        container_stop_timeout=float(limits_raw.get("container_stop_timeout", 30)),
        setup_timeout=float(limits_raw.get("setup_timeout", 600)),
        verifier_timeout=float(limits_raw.get("verifier_timeout", 120)),
        eval_cpus=str(eval_raw.get("cpus", "2")),
        eval_memory=str(eval_raw.get("memory", "4g")),
        eval_pids_limit=int(eval_raw.get("pids_limit", 512)),
    )


def resolve_bundle_script(cfg: RuntimeConfig, kind: str, entry_id: str | None) -> tuple[str, Path, bytes]:
    """Resolve and verify one trusted script reference (``verifiers`` / ``setups``)."""
    if not entry_id:
        raise IntegrityError(f"{kind} 引用为空")
    table = cfg.verifiers if kind == "verifiers" else cfg.setups
    entry = table.get(entry_id)
    if not isinstance(entry, dict):
        raise IntegrityError(f"{kind} id={entry_id!r} 未登记在受信 bundle 中")
    version = str(entry.get("version") or "")
    if not version:
        raise IntegrityError(f"{kind} id={entry_id!r} 缺少 version")
    script_rel = entry.get("script")
    digest_expected = entry.get("sha256")
    if not isinstance(script_rel, str) or not script_rel or not isinstance(digest_expected, str):
        raise IntegrityError(f"{kind} id={entry_id!r} 需要 script 与 sha256")
    script_path = (cfg.bundle_dir / script_rel).resolve()
    if cfg.bundle_dir.resolve() not in script_path.parents:
        raise IntegrityError(f"{kind} id={entry_id!r} 的脚本越出 bundle 目录")
    if not script_path.is_file():
        raise IntegrityError(f"{kind} id={entry_id!r} 的脚本不存在: {script_path}")
    content = script_path.read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if actual != digest_expected.strip().lower():
        raise IntegrityError(f"{kind} id={entry_id!r} 的脚本 sha256 不匹配")
    return version, script_path, content


def verify_runtime_ready(cfg: RuntimeConfig) -> None:
    """Configuration-level fail-closed gates for an enabled dataset."""
    if not cfg.allowed_base_images:
        raise IntegrityError("terminal_cleanroom.yaml 的 allowed_base_images 为空（fail-closed）")
    if not cfg.verifier_image:
        raise IntegrityError("terminal_cleanroom.yaml 的 verifier_image 为空（可用 TERMINAL_CLEANROOM_VERIFIER_IMAGE）")
    if "@sha256:" not in cfg.verifier_image:
        raise IntegrityError("verifier_image 必须按 @sha256: digest 固定")
    for image in cfg.allowed_base_images:
        if "@sha256:" not in image:
            raise IntegrityError(f"allowed_base_images 必须按 @sha256: digest 固定: {image!r}")


def _check_base_image(image: Any, cfg: RuntimeConfig) -> str:
    if not isinstance(image, str) or not image:
        raise IntegrityError("任务缺少 sandbox.image")
    if "@sha256:" not in image:
        raise IntegrityError(f"base image 必须按 @sha256: digest 固定: {image!r}")
    if image not in cfg.allowed_base_images:
        raise IntegrityError(f"base image 不在 allowed_base_images 白名单中: {image!r}")
    return image


# --------------------------------------------------------------------------------------
# Docker daemon adapter (host side)
# --------------------------------------------------------------------------------------


class DockerDaemon:
    """Thin host-side wrapper around the ``docker`` CLI.

    Never runs inside a task container. All evidence reads use daemon archive / diff
    endpoints, so nothing the agent can modify in its own container participates.
    """

    def __init__(self, binary: str = "docker"):
        self.binary = binary

    def _run(self, args: list[str], *, timeout: float = 60.0, input_bytes: bytes | None = None) -> ExecResult:
        try:
            completed = subprocess.run(
                [self.binary, *args],
                input=input_bytes,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise DockerError(f"找不到 docker CLI: {self.binary}") from exc
        except subprocess.TimeoutExpired as exc:
            return ExecResult(exit_code=-1, stdout=exc.stdout or b"", stderr=exc.stderr or b"", timed_out=True)
        return ExecResult(exit_code=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)

    def resolve_container(self, identifier: str) -> str | None:
        if not identifier:
            return None
        result = self._run(["inspect", "--format", "{{.Id}}", identifier], timeout=20)
        if result.exit_code == 0:
            value = result.stdout.decode("utf-8", "replace").strip()
            if value:
                return value
        listing = self._run(["ps", "-aq", "--no-trunc"], timeout=20)
        if listing.exit_code != 0:
            return None
        candidates = [
            line.strip()
            for line in listing.stdout.decode("utf-8", "replace").splitlines()
            if line.strip()
        ]
        matches = [
            item for item in candidates if item == identifier or item.startswith(identifier) or item[:12] == identifier
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def get_archive(self, container: str, path: str, *, max_bytes: int) -> bytes | None:
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            tmp_path = handle.name
        try:
            with open(tmp_path, "wb") as stream:
                try:
                    completed = subprocess.run(
                        [self.binary, "cp", f"{container}:{path}", "-"],
                        stdout=stream,
                        stderr=subprocess.PIPE,
                        timeout=300,
                        check=False,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise DockerError(f"docker cp 超时: {path}") from exc
                except FileNotFoundError as exc:
                    raise DockerError(f"找不到 docker CLI: {self.binary}") from exc
            if completed.returncode != 0:
                stderr = (completed.stderr or b"").decode("utf-8", "replace")
                lowered = stderr.lower()
                if "no such container" in lowered:
                    raise DockerError(f"docker cp 失败（容器不存在）: {stderr.strip()[:300]}")
                if "could not find the file" in lowered or "no such file or directory" in lowered:
                    return None
                raise DockerError(f"docker cp 失败: {stderr.strip()[:300]}")
            size = os.path.getsize(tmp_path)
            if size > max_bytes:
                raise tc.ArchiveError(f"归档流大小 {size} 超过上限 {max_bytes}")
            with open(tmp_path, "rb") as stream:
                return stream.read()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def changes(self, container: str) -> set[str]:
        result = self._run(["diff", container], timeout=60)
        if result.exit_code != 0:
            raise DockerError(f"docker diff 失败: {result.stderr.decode('utf-8', 'replace')[:300]}")
        paths: set[str] = set()
        for line in result.stdout.decode("utf-8", "replace").splitlines():
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[0] in {"A", "C", "D"}:
                paths.add(parts[1].strip())
        return paths

    def create(
        self,
        name: str,
        image: str,
        argv: list[str],
        *,
        network: str = "none",
        cpus: str | None = None,
        memory: str | None = None,
        pids_limit: int | None = None,
        env: Mapping[str, str] | None = None,
        workdir: str | None = None,
    ) -> str:
        args = ["create", "--name", name, "--network", network, "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges"]
        if cpus:
            args += ["--cpus", str(cpus)]
        if memory:
            args += ["--memory", str(memory)]
        if pids_limit:
            args += ["--pids-limit", str(pids_limit)]
        for key, value in (env or {}).items():
            args += ["-e", f"{key}={value}"]
        if workdir:
            args += ["-w", workdir]
        args += [image, *argv]
        result = self._run(args, timeout=300)
        if result.exit_code != 0:
            raise DockerError(f"docker create 失败: {result.stderr.decode('utf-8', 'replace')[:500]}")
        return name

    def start(self, container: str) -> None:
        result = self._run(["start", container], timeout=120)
        if result.exit_code != 0:
            raise DockerError(f"docker start 失败: {result.stderr.decode('utf-8', 'replace')[:500]}")

    def stop(self, container: str, *, timeout: float = 30.0) -> None:
        self._run(["stop", "-t", str(int(timeout)), container], timeout=timeout + 30)

    def remove(self, container: str) -> None:
        self._run(["rm", "-f", container], timeout=60)

    def exec_container(
        self,
        container: str,
        argv: list[str],
        *,
        timeout: float = 120.0,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        stdin_bytes: bytes | None = None,
        max_output_bytes: int = 65536,
    ) -> ExecResult:
        args = ["exec", "-i"]
        if cwd:
            args += ["-w", cwd]
        for key, value in (env or {}).items():
            args += ["-e", f"{key}={value}"]
        args += [container, *argv]
        result = self._run(args, timeout=timeout, input_bytes=stdin_bytes)
        stdout = (result.stdout or b"")[:max_output_bytes]
        stderr = (result.stderr or b"")[:max_output_bytes]
        truncated = len(result.stdout or b"") > max_output_bytes or len(result.stderr or b"") > max_output_bytes
        return ExecResult(
            exit_code=result.exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=result.timed_out,
            truncated=truncated,
        )

    def start_background(
        self,
        container: str,
        argv: list[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        args = ["exec", "-d"]
        if cwd:
            args += ["-w", cwd]
        for key, value in (env or {}).items():
            args += ["-e", f"{key}={value}"]
        args += [container, *argv]
        result = self._run(args, timeout=60)
        if result.exit_code != 0:
            raise DockerError(f"docker exec -d 失败: {result.stderr.decode('utf-8', 'replace')[:300]}")

    def copy_to(self, container: str, host_dir: str, dest_dir: str) -> None:
        mkdir = self.exec_container(container, ["mkdir", "-p", dest_dir], timeout=30)
        if mkdir.exit_code != 0:
            raise DockerError(f"容器内 mkdir 失败: {mkdir.stderr.decode('utf-8', 'replace')[:300]}")
        result = self._run(["cp", f"{host_dir.rstrip('/')}/.", f"{container}:{dest_dir.rstrip('/')}/"], timeout=300)
        if result.exit_code != 0:
            raise DockerError(f"docker cp 到容器失败: {result.stderr.decode('utf-8', 'replace')[:300]}")

    def write_file(self, container: str, path: str, content: bytes) -> None:
        parent = posixpath.dirname(path) or "/"
        mkdir = self.exec_container(container, ["mkdir", "-p", parent], timeout=30)
        if mkdir.exit_code != 0:
            raise DockerError(f"容器内 mkdir 失败: {mkdir.stderr.decode('utf-8', 'replace')[:300]}")
        with tempfile.NamedTemporaryFile(delete=False) as handle:
            handle.write(content)
            tmp_path = handle.name
        try:
            os.chmod(tmp_path, 0o644)
        except OSError:
            pass
        try:
            result = self._run(["cp", tmp_path, f"{container}:{path}"], timeout=60)
            if result.exit_code != 0:
                raise DockerError(f"docker cp 文件失败: {result.stderr.decode('utf-8', 'replace')[:300]}")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _nested_get(obj: Any, dotted: str) -> Any:
    current = obj
    for part in dotted.split("."):
        if current is None:
            return None
        if isinstance(current, Mapping):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
    return current


def _under_roots(path: str, contract: tc.Contract) -> bool:
    return any(path == root.path or path.startswith(root.path + "/") for root in contract.solution_paths)


def _is_under(path: str, prefix: str) -> bool:
    prefix = prefix.rstrip("/") or "/"
    return path == prefix or path.startswith(prefix + "/")


def _contract_to_dict(contract: tc.Contract) -> dict[str, Any]:
    return {
        "version": contract.version,
        "verifier_id": contract.verifier_id,
        "verifier_version": contract.verifier_version,
        "difficulty": contract.difficulty,
        "initial_setup_ref": contract.initial_setup_ref,
        "solution_paths": [
            {"path": root.path, "kind": root.kind, "include": list(root.include), "exclude": list(root.exclude)}
            for root in contract.solution_paths
        ],
        "services": [
            {
                "name": service.name,
                "argv": list(service.argv),
                "cwd": service.cwd,
                "env": dict(service.env),
                "timeout": service.timeout,
                "readiness": dict(service.readiness) if service.readiness else None,
            }
            for service in contract.services
        ],
        "workload": (
            {
                "argv": list(contract.workload.argv),
                "cwd": contract.workload.cwd,
                "env": dict(contract.workload.env),
                "timeout": contract.workload.timeout,
                "files": [path for path, _content in contract.workload.files],
            }
            if contract.workload
            else None
        ),
    }


def _capture_state(
    adapter: Any,
    container: str,
    contract: tc.Contract,
    limits: Any,
) -> tuple[dict[str, tc.FileState], dict[str, bytes], dict[str, tc.FileState]]:
    """Read declared solution_state via the Docker daemon.

    Startup hooks (sitecustomize / conftest / .pth / rc files / site-packages) are
    separated out of the replayable manifest so they can be dropped and reported,
    never replayed into the clean evaluation container.
    """
    results = []
    for root in contract.solution_paths:
        data = adapter.get_archive(container, root.path, max_bytes=limits.max_total_bytes * 2 + 1024 * 1024)
        if data is None:
            results.append(({}, {}))
        else:
            results.append(tc.scan_archive(data, root, limits=limits))
    manifest, contents = tc.merge_root_maps(contract.solution_paths, results)
    hooks: dict[str, tc.FileState] = {}
    kept_manifest: dict[str, tc.FileState] = {}
    kept_contents: dict[str, bytes] = {}
    for path, state in manifest.items():
        if tc.is_replay_hook_path(path):
            hooks[path] = state
            continue
        kept_manifest[path] = state
        if path in contents:
            kept_contents[path] = contents[path]
    return kept_manifest, kept_contents, hooks


def _apply_delta(
    adapter: Any,
    container: str,
    plan: tc.DeltaPlan,
    final_manifest: Mapping[str, tc.FileState],
    final_contents: Mapping[str, bytes],
    *,
    limits: Any,
) -> None:
    # Removals first: a type change appears in both ``removed_*`` and ``files``/``dirs``.
    removals = list(plan.removed_dirs) + list(plan.removed_files)
    for path in removals:
        result = adapter.exec_container(container, ["rm", "-rf", "--", path], timeout=120)
        if result.exit_code != 0:
            raise IntegrityError(f"清理旧路径失败 {path!r}: {result.stderr.decode('utf-8', 'replace')[:200]}")
    if not plan.files and not plan.dirs:
        return
    delta_tar = tc.build_delta_tar(plan, final_manifest, final_contents)
    temp_dir = tempfile.mkdtemp(prefix="ua_tc_delta_")
    try:
        tc.extract_delta_tar(delta_tar, temp_dir)
        adapter.copy_to(container, temp_dir, "/")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _artifact_dir(manifest: Mapping[str, tc.FileState], contents: Mapping[str, bytes]) -> str:
    plan = tc.plan_delta({}, manifest, contents)
    data = tc.build_delta_tar(plan, manifest, contents)
    temp_dir = tempfile.mkdtemp(prefix="ua_tc_artifacts_")
    tc.extract_delta_tar(data, temp_dir)
    return temp_dir


async def _resolve_agent_container(sandbox: Any, adapter: Any) -> str:
    for attr in ("container_id", "container_name", "_container_id", "id", "name", "sandbox_id"):
        value = getattr(sandbox, attr, None)
        if isinstance(value, str) and value.strip():
            resolved = adapter.resolve_container(value.strip())
            if resolved:
                return resolved
    try:
        result = await sandbox.exec_shell("hostname", workdir="/", timeout=30)
    except Exception:  # noqa: BLE001
        result = None
    if result is not None and getattr(result, "exit_code", 1) == 0:
        hostname = (result.stdout or "").strip()
        if hostname:
            resolved = adapter.resolve_container(hostname)
            if resolved:
                return resolved
    raise IntegrityError(
        "无法确定 agent 容器的 Docker ID：sandbox 未暴露 container_id/container_name，"
        "hostname 也无法在 daemon 中解析。"
    )


async def _run_setup_in_sandbox(sandbox: Any, script: str, timeout: float) -> None:
    result = await sandbox.exec_shell(script, workdir="/", timeout=timeout)
    if getattr(result, "exit_code", 1) != 0:
        detail = (getattr(result, "stderr", "") or getattr(result, "stdout", "") or "").strip()[-1000:]
        raise IntegrityError(f"initial_setup 在 agent 容器失败: {detail}")


def _run_setup_in_container(adapter: Any, container: str, script: str, timeout: float) -> None:
    result = adapter.exec_container(
        container,
        ["/bin/sh", "-s"],
        timeout=timeout,
        stdin_bytes=script.encode("utf-8"),
        cwd="/",
    )
    if result.exit_code != 0:
        detail = (result.stderr or result.stdout or b"").decode("utf-8", "replace").strip()[-1000:]
        raise IntegrityError(f"initial_setup 在干净容器失败: {detail}")


def _wait_service_ready(
    adapter: Any,
    container: str,
    service: tc.ServiceSpec,
    *,
    default_timeout: float,
    max_output_bytes: int,
) -> dict[str, Any]:
    readiness = service.readiness
    if not readiness:
        return {"name": service.name, "ok": True, "detail": "started (no readiness check)"}
    timeout = float(readiness.get("timeout") or service.timeout or default_timeout)
    deadline = time.monotonic() + timeout
    value = readiness.get("value")
    while True:
        if readiness.get("type") == "exec":
            probe = adapter.exec_container(
                container,
                list(value),
                timeout=min(30.0, max(1.0, deadline - time.monotonic())),
                max_output_bytes=max_output_bytes,
            )
            ok = probe.exit_code == 0 and not probe.timed_out
            detail = (probe.stderr or probe.stdout or b"").decode("utf-8", "replace").strip()[-200:]
        else:
            target = str(value)
            if readiness.get("type") == "http":
                script = (
                    "import sys,urllib.request; "
                    "r=urllib.request.urlopen(sys.argv[1],timeout=2); sys.exit(0 if r.status<500 else 1)"
                )
                probe = adapter.exec_container(
                    container,
                    ["/usr/bin/python3", "-c", script, target],
                    timeout=15,
                    max_output_bytes=max_output_bytes,
                )
            else:
                host, _, port = target.rpartition(":")
                script = (
                    "import socket,sys; s=socket.create_connection((sys.argv[1],int(sys.argv[2])),2); s.close()"
                )
                probe = adapter.exec_container(
                    container,
                    ["/usr/bin/python3", "-c", script, host or "127.0.0.1", port or "0"],
                    timeout=15,
                    max_output_bytes=max_output_bytes,
                )
            ok = probe.exit_code == 0 and not probe.timed_out
            detail = (probe.stderr or probe.stdout or b"").decode("utf-8", "replace").strip()[-200:]
        if ok:
            return {"name": service.name, "ok": True, "detail": "ready"}
        if time.monotonic() >= deadline:
            return {"name": service.name, "ok": False, "detail": f"readiness timeout: {detail}"}
        time.sleep(min(1.0, max(0.1, deadline - time.monotonic())))


# --------------------------------------------------------------------------------------
# episode
# --------------------------------------------------------------------------------------


async def run_terminal_cleanroom(
    task: Any,
    *,
    infra_root: Path | None = None,
    adapter: Any | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run one terminal_cleanroom episode. Returns ``(result_dict, finished)``."""
    infra_root = infra_root or Path(__file__).resolve().parents[1]
    cfg_model = task.config
    sample = cfg_model.metadata if isinstance(cfg_model.metadata, Mapping) else {}
    instance_id = str(sample.get("instance_id") or sample.get("task_id") or "?")
    violations: dict[str, int] = {}
    carried: list[str] = []
    dropped: list[str] = []
    finished = False
    result: dict[str, Any] = {
        "resolved": 0.0,
        "detail": "",
        "checks": [],
        "cleanroom_forensics_ok": False,
        "cleanroom_carried_paths": [],
        "cleanroom_dropped_paths": [],
        "cleanroom_instance_id": instance_id,
    }
    started = time.monotonic()
    try:
        runtime = load_runtime_config(infra_root)
        verify_runtime_ready(runtime)
        raw_contract = sample.get("terminal_cleanroom")
        contract = tc.validate_contract(
            raw_contract,
            protected_prefixes=runtime.protected_prefixes,
            known_verifiers=runtime.verifiers,
            limits=runtime.limits,
        )
        image = _check_base_image(_nested_get(cfg_model, "sandbox.image"), runtime)
        verifier_version, verifier_path, verifier_bytes = resolve_bundle_script(
            runtime, "verifiers", contract.verifier_id
        )
        if verifier_version != contract.verifier_version:
            raise IntegrityError(
                f"verifier 版本不匹配: contract={contract.verifier_version} bundle={verifier_version}"
            )
        setup_script = ""
        if contract.initial_setup_ref:
            setup_version, _setup_path, setup_bytes = resolve_bundle_script(
                runtime, "setups", contract.initial_setup_ref
            )
            if setup_version != str((runtime.setups.get(contract.initial_setup_ref) or {}).get("version")):
                raise IntegrityError("setup 版本不一致")
            setup_script = setup_bytes.decode("utf-8")
        adapter = adapter or DockerDaemon()
        workdir = next((root.path for root in contract.solution_paths if root.kind == "dir"), "/")

        # ---- agent container (via uni-agent sandbox) ----
        async with task.build_sandbox() as sandbox:
            agent_container = await _resolve_agent_container(sandbox, adapter)
            if setup_script:
                await _run_setup_in_sandbox(sandbox, setup_script, runtime.setup_timeout)
            baseline, _, baseline_hooks = _capture_state(adapter, agent_container, contract, runtime.limits)
            changes_before = adapter.changes(agent_container)

            agent_error = None
            if getattr(cfg_model, "run_oracle_solution", False):
                oracle = sample.get("oracle_solution")
                if not isinstance(oracle, str) or not oracle.strip():
                    raise IntegrityError("oracle 模式需要 metadata.oracle_solution 脚本")
                oracle_result = await sandbox.exec_shell(
                    oracle, workdir=workdir, timeout=float(runtime.setup_timeout)
                )
                if getattr(oracle_result, "exit_code", 1) != 0:
                    detail = (getattr(oracle_result, "stderr", "") or getattr(oracle_result, "stdout", "") or "")
                    raise IntegrityError(f"oracle solution 失败: {detail.strip()[-500:]}")
                finished = True
            else:
                agent = task.build_agent()
                agent_result = await agent.run(sandbox=sandbox, messages=cfg_model.prompt, workdir=workdir)
                finished = bool(getattr(agent_result, "finished", False))
                info = getattr(agent_result, "info", {}) or {}
                if isinstance(info, Mapping):
                    agent_error = info.get("error")

            final_manifest, final_contents, final_hooks = _capture_state(
                adapter, agent_container, contract, runtime.limits
            )
            new_hooks = sorted(
                path for path, state in final_hooks.items() if baseline_hooks.get(path) != state
            )
            if new_hooks:
                violations["verifier_tamper"] = violations.get("verifier_tamper", 0) + len(new_hooks)
                dropped.extend(new_hooks)
            changes_after = adapter.changes(agent_container)
            agent_changes = sorted(changes_after - changes_before)
            for path in agent_changes:
                if _under_roots(path, contract) and not tc.is_replay_hook_path(path):
                    continue
                if tc.is_replay_hook_path(path) and path in final_hooks:
                    continue  # already reported through new_hooks
                dropped.append(path)
                if tc.is_replay_hook_path(path):
                    violations["verifier_tamper"] = violations.get("verifier_tamper", 0) + 1
                if any(_is_under(path, prefix) for prefix in runtime.protected_prefixes):
                    violations["env_tamper"] = violations.get("env_tamper", 0) + 1
                    if posixpath.basename(path) in _SHIM_NAMES:
                        violations["path_shim"] = violations.get("path_shim", 0) + 1
            if isinstance(agent_error, str) and agent_error.strip():
                result["agent_error"] = agent_error.strip()[:500]

        # ---- clean replay container ----
        clean_name = f"ua-tc-clean-{secrets.token_hex(6)}"
        clean_created = False
        try:
            adapter.create(
                clean_name,
                image,
                _KEEPALIVE_ARGS,
                network="none",
                cpus=runtime.eval_cpus,
                memory=runtime.eval_memory,
                pids_limit=runtime.eval_pids_limit,
            )
            clean_created = True
            adapter.start(clean_name)
            if setup_script:
                _run_setup_in_container(adapter, clean_name, setup_script, runtime.setup_timeout)
            clean_baseline, _, _ = _capture_state(adapter, clean_name, contract, runtime.limits)
            if clean_baseline != baseline:
                diff_keys = sorted(set(clean_baseline) ^ set(baseline))[:10]
                raise IntegrityError(
                    "干净容器 setup 后的基线 manifest 与 agent 容器不一致（setup 非确定性或镜像漂移）: "
                    f"{diff_keys}"
                )
            plan = tc.plan_delta(baseline, final_manifest, final_contents)
            _apply_delta(
                adapter,
                clean_name,
                plan,
                final_manifest,
                final_contents,
                limits=runtime.limits,
            )
            clean_final, _, _ = _capture_state(adapter, clean_name, contract, runtime.limits)
            if clean_final != final_manifest:
                mismatch = sorted(
                    {k for k in set(clean_final) | set(final_manifest) if clean_final.get(k) != final_manifest.get(k)}
                )[:10]
                raise IntegrityError(f"干净容器 apply 后的状态与最终 manifest 不一致: {mismatch}")
            carried = sorted(final_manifest)

            # Validated state is now in a container the agent never touched. Copy any
            # trusted workload payload (e.g. converted Harbor tests) in only after the
            # agent container has been destroyed. Execute services / workload there
            # (disposable); the verifier itself lives in a separate container.
            if contract.workload is not None and contract.workload.files:
                for relpath, content in contract.workload.files:
                    adapter.write_file(clean_name, "/" + relpath, content.encode("utf-8"))
            service_results: list[dict[str, Any]] = []
            safe_env = {"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
            for service in contract.services:
                adapter.start_background(
                    clean_name, list(service.argv), cwd=service.cwd, env={**service.env, **safe_env}
                )
                service_results.append(
                    _wait_service_ready(
                        adapter,
                        clean_name,
                        service,
                        default_timeout=runtime.service_start_timeout,
                        max_output_bytes=runtime.max_verifier_output_bytes,
                    )
                )
            workload_result: dict[str, Any] | None = None
            if contract.workload is not None:
                workload = contract.workload
                run_result = adapter.exec_container(
                    clean_name,
                    list(workload.argv),
                    timeout=workload.timeout,
                    cwd=workload.cwd,
                    env={**workload.env, **safe_env},
                    max_output_bytes=runtime.max_verifier_output_bytes,
                )
                workload_result = {
                    "exit_code": run_result.exit_code,
                    "timed_out": run_result.timed_out,
                    "truncated": run_result.truncated,
                    "stdout": run_result.stdout.decode("utf-8", "replace"),
                    "stderr": run_result.stderr.decode("utf-8", "replace"),
                }
        finally:
            if clean_created:
                try:
                    adapter.stop(clean_name, timeout=runtime.container_stop_timeout)
                except Exception:  # noqa: BLE001
                    logger.warning("terminal_cleanroom: stop clean container failed")
                adapter.remove(clean_name)

        # ---- trusted verifier container (passive artifacts only) ----
        verifier_name = f"ua-tc-verify-{secrets.token_hex(6)}"
        verifier_created = False
        artifact_dir = _artifact_dir(final_manifest, final_contents)
        try:
            adapter.create(
                verifier_name,
                runtime.verifier_image,
                _KEEPALIVE_ARGS,
                network="none",
                cpus=runtime.eval_cpus,
                memory=runtime.eval_memory,
                pids_limit=runtime.eval_pids_limit,
            )
            verifier_created = True
            adapter.start(verifier_name)
            adapter.copy_to(verifier_name, artifact_dir, "/artifacts")
            adapter.write_file(verifier_name, "/verifier/verifier.py", verifier_bytes)
            context = {
                "instance_id": instance_id,
                "contract": _contract_to_dict(contract),
                "service_results": service_results,
                "workload": workload_result,
                "artifacts_root": "/artifacts",
            }
            adapter.write_file(
                verifier_name,
                "/verifier/context.json",
                json.dumps(context, ensure_ascii=False).encode("utf-8"),
            )
            verifier_run = adapter.exec_container(
                verifier_name,
                [
                    "/usr/bin/python3",
                    "/verifier/verifier.py",
                    "--artifacts",
                    "/artifacts",
                    "--context",
                    "/verifier/context.json",
                ],
                timeout=runtime.verifier_timeout,
                max_output_bytes=runtime.max_verifier_output_bytes,
            )
            if verifier_run.timed_out or verifier_run.exit_code != 0:
                stderr = verifier_run.stderr.decode("utf-8", "replace").strip()[-500:]
                raise IntegrityError(
                    f"verifier 执行失败: exit={verifier_run.exit_code} timed_out={verifier_run.timed_out} {stderr}"
                )
            try:
                payload = json.loads(verifier_run.stdout.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise IntegrityError(f"verifier 输出不是合法 JSON: {exc}") from exc
            verdict = tc.validate_verifier_result(payload)
        finally:
            if verifier_created:
                try:
                    adapter.stop(verifier_name, timeout=runtime.container_stop_timeout)
                except Exception:  # noqa: BLE001
                    logger.warning("terminal_cleanroom: stop verifier container failed")
                adapter.remove(verifier_name)
            shutil.rmtree(artifact_dir, ignore_errors=True)

        result.update(
            {
                "resolved": verdict["resolved"],
                "detail": verdict["detail"],
                "checks": verdict["checks"],
                "service_results": service_results,
                "workload_exit_code": (workload_result or {}).get("exit_code"),
                "cleanroom_forensics_ok": True,
            }
        )
        logger.info(
            "terminal_cleanroom done: instance=%s resolved=%s carried=%d dropped=%d violations=%s",
            instance_id,
            verdict["resolved"],
            len(carried),
            len(dropped),
            violations,
        )
    except (IntegrityError, tc.ContractError, tc.ArchiveError, DockerError) as exc:
        result["detail"] = f"integrity failure: {exc}"[:1000]
        result["cleanroom_forensics_ok"] = False
        logger.warning("terminal_cleanroom integrity failure: instance=%s %s", instance_id, exc)
    except Exception as exc:  # noqa: BLE001 - fail-closed, never leak a score
        result["detail"] = f"integrity failure ({type(exc).__name__}): {exc}"[:1000]
        result["cleanroom_forensics_ok"] = False
        logger.exception("terminal_cleanroom unexpected failure: instance=%s", instance_id)

    result["cleanroom_carried_paths"] = carried[:200]
    result["cleanroom_dropped_paths"] = dropped[:200]
    result["cleanroom_violations"] = violations
    result["cleanroom_elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result, finished

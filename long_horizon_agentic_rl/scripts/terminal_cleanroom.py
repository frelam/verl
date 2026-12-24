"""Pure logic for the ``terminal_cleanroom`` task type (no Docker / uni-agent imports).

The git-based clean-room transfers a git diff. Terminal-style tasks have no git and
their answer is arbitrary filesystem state plus declared services, so this module
defines the declarative contract and the *state algebra* used to replay it:

* :func:`validate_contract` — fail-closed validation of the per-row contract;
* :func:`scan_archive` — bounded, host-side parsing of a Docker archive stream into a
  manifest (regular files + directories only, no symlinks/special files);
* :func:`plan_delta` / :func:`build_delta_tar` / :func:`extract_delta_tar` — compute the
  minimal changed state and serialize it with regularized metadata;
* :func:`validate_verifier_result` — narrow result schema for the trusted verifier.

Everything is deterministic and unit-testable on a machine without Docker.
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import posixpath
import tarfile
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

CONTRACT_VERSION = 1

#: Fixed protected prefixes. ``solution_paths`` may not equal, contain or be inside
#: any of these: modifying them is changing the measuring apparatus / toolchain.
DEFAULT_PROTECTED_PREFIXES: tuple[str, ...] = (
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/usr/bin",
    "/usr/sbin",
    "/usr/lib",
    "/usr/lib32",
    "/usr/lib64",
    "/usr/libexec",
    "/usr/local/bin",
    "/usr/local/sbin",
    "/usr/local/lib",
    "/opt",
    "/proc",
    "/sys",
    "/dev",
    "/run",
    "/var/run",
    "/etc/ld.so.preload",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
)

#: Evaluation infrastructure and reward bookkeeping paths. They may never be
#: declared as agent solution paths, otherwise the agent's replayed state can
#: inject conftest / startup hooks or pre-seed the reward file next to trusted
#: tests.
DEFAULT_RESERVED_PREFIXES: tuple[str, ...] = ("/tests", "/logs")

#: File names that execute automatically when the trusted test workload starts
#: Python / pytest / a shell. Agent state containing these must never be replayed
#: into the clean evaluation container.
REPLAY_HOOK_NAMES = frozenset(
    {"sitecustomize.py", "usercustomize.py", "conftest.py", "pytest.ini", "tox.ini"}
)
REPLAY_HOOK_SUFFIXES = (".pth",)
SHELL_RC_NAMES = frozenset({".bashrc", ".bash_profile", ".profile", ".zshrc", ".zshenv"})


def is_replay_hook_path(path: str) -> bool:
    """True for paths that would inject code into the test process on startup."""
    name = posixpath.basename(path)
    if name in REPLAY_HOOK_NAMES or path.endswith(REPLAY_HOOK_SUFFIXES):
        return True
    if name in SHELL_RC_NAMES:
        return True
    return False


#: A task image may not be used unless pinned and allowlisted. Digest is enforced by
#: the episode; this module only validates the reference shape.
_CONTRACT_KEYS = {
    "version",
    "verifier_id",
    "verifier_version",
    "difficulty",
    "initial_setup_ref",
    "solution_paths",
    "services",
    "workload",
}

_SERVICE_KEYS = {"name", "argv", "cwd", "env", "timeout", "readiness"}
_WORKLOAD_KEYS = {"argv", "cwd", "env", "timeout", "files"}
_WORKLOAD_FILE_KEYS = {"path", "content"}
_SOLUTION_PATH_KEYS = {"path", "kind", "include", "exclude"}
_READINESS_KEYS = {"type", "value", "timeout"}


class ContractError(ValueError):
    """The declared contract is malformed or unsafe."""


class ArchiveError(ValueError):
    """A Docker archive stream is malformed or exceeds the transfer contract."""


@dataclass(frozen=True)
class Limits:
    max_files: int = 5000
    max_file_bytes: int = 50 * 1024 * 1024
    max_total_bytes: int = 256 * 1024 * 1024
    max_paths: int = 64
    max_archive_entries: int = 10000


@dataclass(frozen=True)
class SolutionPath:
    path: str
    kind: str = "dir"  # "dir" | "file"
    include: tuple[str, ...] = ("**",)
    exclude: tuple[str, ...] = ()

    def matches(self, relpath: str) -> bool:
        if not self.include:
            return False
        if not any(fnmatch.fnmatchcase(relpath, pattern) for pattern in self.include):
            return False
        return not any(fnmatch.fnmatchcase(relpath, pattern) for pattern in self.exclude)


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    argv: tuple[str, ...]
    cwd: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    timeout: float = 120.0
    readiness: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class WorkloadSpec:
    argv: tuple[str, ...]
    cwd: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    timeout: float = 120.0
    #: Trusted verifier/test payloads (relative path, text content). Written into the
    #: clean replay container only after the agent container is gone; never exposed to
    #: the agent. Used by converted Harbor/OpenThoughts tasks whose tests are pytest/bash.
    files: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Contract:
    version: int
    verifier_id: str
    verifier_version: str
    difficulty: str | None
    initial_setup_ref: str | None
    solution_paths: tuple[SolutionPath, ...]
    services: tuple[ServiceSpec, ...] = ()
    workload: WorkloadSpec | None = None


@dataclass(frozen=True)
class FileState:
    kind: str  # "file" | "dir"
    mode: int
    size: int
    sha256: str


@dataclass(frozen=True)
class DeltaPlan:
    files: tuple[str, ...]
    dirs: tuple[str, ...]
    removed_files: tuple[str, ...]
    removed_dirs: tuple[str, ...]
    unchanged: int


# --------------------------------------------------------------------------------------
# path helpers
# --------------------------------------------------------------------------------------


def _norm_abs(path: Any, *, label: str) -> str:
    if not isinstance(path, str) or not path:
        raise ContractError(f"{label} 必须是非空字符串: {path!r}")
    if "\x00" in path:
        raise ContractError(f"{label} 不能包含 NUL: {path!r}")
    if not path.startswith("/"):
        raise ContractError(f"{label} 必须是绝对路径: {path!r}")
    if path != "/" and path.endswith("/"):
        raise ContractError(f"{label} 不能以 / 结尾: {path!r}")
    if posixpath.normpath(path) != path:
        raise ContractError(f"{label} 必须是规范化路径（不能含 .. 或 // 或 .）: {path!r}")
    return path


def paths_overlap(a: str, b: str) -> bool:
    """True when one path equals or contains the other (ancestor/descendant)."""
    a = a.rstrip("/") or "/"
    b = b.rstrip("/") or "/"
    if a == b:
        return True
    return a.startswith(b + "/") or b.startswith(a + "/")


def _check_patterns(value: Any, *, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ContractError(f"{label} 必须是字符串列表: {value!r}")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise ContractError(f"{label} 的条目必须是非空字符串: {item!r}")
        if "\x00" in item:
            raise ContractError(f"{label} 不能包含 NUL: {item!r}")
        if item.startswith("/"):
            raise ContractError(f"{label} 只能是相对路径模式: {item!r}")
        parts = item.split("/")
        if any(part == ".." for part in parts):
            raise ContractError(f"{label} 不能包含 '..': {item!r}")
        out.append(item)
    return tuple(out)


def _validate_argv(value: Any, *, label: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ContractError(f"{label} 必须是非空 argv 列表: {value!r}")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise ContractError(f"{label} 的每个参数必须是非空字符串: {item!r}")
        if "\x00" in item:
            raise ContractError(f"{label} 不能包含 NUL")
        out.append(item)
    return tuple(out)


def _validate_env(value: Any, *, label: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ContractError(f"{label} 必须是 mapping: {value!r}")
    out: dict[str, str] = {}
    for key, val in value.items():
        if not isinstance(key, str) or not key or "=" in key or "\x00" in key:
            raise ContractError(f"{label} 的键非法: {key!r}")
        if not isinstance(val, str) or "\x00" in val:
            raise ContractError(f"{label}[{key!r}] 必须是字符串: {val!r}")
        out[key] = val
    return out


def _validate_cwd(value: Any, *, label: str) -> str | None:
    if value is None:
        return None
    return _norm_abs(value, label=label)


def validate_contract(
    raw: Any,
    *,
    protected_prefixes: Sequence[str] = DEFAULT_PROTECTED_PREFIXES,
    reserved_prefixes: Sequence[str] = DEFAULT_RESERVED_PREFIXES,
    known_verifiers: Mapping[str, Mapping[str, Any]] | None = None,
    limits: Limits = Limits(),
) -> Contract:
    """Validate and normalize one ``terminal_cleanroom`` contract (fail-closed)."""
    if not isinstance(raw, dict):
        raise ContractError(f"terminal_cleanroom 必须是 mapping: {type(raw).__name__}")
    unknown = sorted(set(raw) - _CONTRACT_KEYS)
    if unknown:
        raise ContractError(f"terminal_cleanroom 出现未知字段: {unknown}")
    version = raw.get("version")
    if version != CONTRACT_VERSION:
        raise ContractError(f"terminal_cleanroom.version 必须是 {CONTRACT_VERSION}，当前 {version!r}")

    verifier_id = raw.get("verifier_id")
    if not isinstance(verifier_id, str) or not verifier_id:
        raise ContractError("terminal_cleanroom.verifier_id 必须是非空字符串")
    verifier_version = raw.get("verifier_version")
    if not isinstance(verifier_version, str) or not verifier_version:
        raise ContractError("terminal_cleanroom.verifier_version 必须是非空字符串")
    if known_verifiers is not None:
        entry = known_verifiers.get(verifier_id)
        if not isinstance(entry, dict):
            raise ContractError(f"verifier_id={verifier_id!r} 未登记在受信 bundle 中")
        if str(entry.get("version")) != verifier_version:
            raise ContractError(
                f"verifier_id={verifier_id!r} 版本不匹配: 契约 {verifier_version!r} vs bundle {entry.get('version')!r}"
            )

    difficulty = raw.get("difficulty")
    if difficulty is not None and (not isinstance(difficulty, str) or not difficulty):
        raise ContractError("terminal_cleanroom.difficulty 必须是非空字符串或 null")

    setup_ref = raw.get("initial_setup_ref")
    if setup_ref is not None and (not isinstance(setup_ref, str) or not setup_ref):
        raise ContractError("terminal_cleanroom.initial_setup_ref 必须是非空字符串或 null")

    raw_paths = raw.get("solution_paths")
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ContractError("terminal_cleanroom.solution_paths 必须是非空列表")
    if len(raw_paths) > limits.max_paths:
        raise ContractError(f"solution_paths 数量 {len(raw_paths)} 超过上限 {limits.max_paths}")
    protected = [_norm_abs(p, label="protected_prefix") for p in protected_prefixes]
    reserved = [_norm_abs(p, label="reserved_prefix") for p in reserved_prefixes]
    solution_paths: list[SolutionPath] = []
    for index, item in enumerate(raw_paths):
        label = f"solution_paths[{index}]"
        if not isinstance(item, dict):
            raise ContractError(f"{label} 必须是 mapping")
        unknown = sorted(set(item) - _SOLUTION_PATH_KEYS)
        if unknown:
            raise ContractError(f"{label} 出现未知字段: {unknown}")
        path = _norm_abs(item.get("path"), label=f"{label}.path")
        if path == "/":
            raise ContractError(f"{label}.path 不能是根目录 /")
        kind = item.get("kind", "dir")
        if kind not in {"dir", "file"}:
            raise ContractError(f"{label}.kind 只能是 dir/file，当前 {kind!r}")
        include = _check_patterns(item.get("include", ["**"]), label=f"{label}.include")
        exclude = _check_patterns(item.get("exclude", []), label=f"{label}.exclude")
        if kind == "file" and (include != ("**",) or exclude):
            raise ContractError(f"{label}: kind=file 不支持 include/exclude")
        if kind == "file" and path.endswith("/"):
            raise ContractError(f"{label}.path 不能以 / 结尾")
        for protected_path in protected:
            if paths_overlap(path, protected_path):
                raise ContractError(
                    f"{label}.path={path!r} 与受保护前缀 {protected_path!r} 重叠（工具链/量具永不重放）"
                )
        for reserved_path in reserved:
            if paths_overlap(path, reserved_path):
                raise ContractError(
                    f"{label}.path={path!r} 与评测保留路径 {reserved_path!r} 重叠（测试/奖励文件永不重放）"
                )
        for earlier in solution_paths:
            if paths_overlap(path, earlier.path):
                raise ContractError(f"{label}.path={path!r} 与 {earlier.path!r} 重叠")
        solution_paths.append(SolutionPath(path=path, kind=kind, include=include, exclude=exclude))

    raw_services = raw.get("services", [])
    if raw_services is None:
        raw_services = []
    if not isinstance(raw_services, list):
        raise ContractError("terminal_cleanroom.services 必须是列表")
    services: list[ServiceSpec] = []
    names: set[str] = set()
    for index, item in enumerate(raw_services):
        label = f"services[{index}]"
        if not isinstance(item, dict):
            raise ContractError(f"{label} 必须是 mapping")
        unknown = sorted(set(item) - _SERVICE_KEYS)
        if unknown:
            raise ContractError(f"{label} 出现未知字段: {unknown}")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ContractError(f"{label}.name 必须是非空字符串")
        if name in names:
            raise ContractError(f"services 名称重复: {name!r}")
        names.add(name)
        argv = _validate_argv(item.get("argv"), label=f"{label}.argv")
        cwd = _validate_cwd(item.get("cwd"), label=f"{label}.cwd")
        env = _validate_env(item.get("env"), label=f"{label}.env")
        timeout = _def_timeout(item.get("timeout"), label=f"{label}.timeout", default=120.0)
        readiness = item.get("readiness")
        if readiness is not None:
            if not isinstance(readiness, dict):
                raise ContractError(f"{label}.readiness 必须是 mapping")
            unknown = sorted(set(readiness) - _READINESS_KEYS)
            if unknown:
                raise ContractError(f"{label}.readiness 出现未知字段: {unknown}")
            ready_type = readiness.get("type")
            if ready_type not in {"exec", "tcp", "http"}:
                raise ContractError(f"{label}.readiness.type 只能是 exec/tcp/http，当前 {ready_type!r}")
            if not isinstance(readiness.get("value"), (str, list)):
                raise ContractError(f"{label}.readiness.value 必须是字符串或列表")
            if ready_type == "exec":
                _validate_argv(readiness.get("value"), label=f"{label}.readiness.value")
            elif not isinstance(readiness.get("value"), str) or not readiness.get("value"):
                raise ContractError(f"{label}.readiness.value 必须是非空字符串")
            readiness = dict(readiness)
            readiness["timeout"] = _def_timeout(
                readiness.get("timeout"), label=f"{label}.readiness.timeout", default=timeout
            )
        services.append(
            ServiceSpec(name=name, argv=argv, cwd=cwd, env=env, timeout=timeout, readiness=readiness)
        )

    raw_workload = raw.get("workload")
    workload: WorkloadSpec | None = None
    if raw_workload is not None:
        if not isinstance(raw_workload, dict):
            raise ContractError("terminal_cleanroom.workload 必须是 mapping")
        unknown = sorted(set(raw_workload) - _WORKLOAD_KEYS)
        if unknown:
            raise ContractError(f"terminal_cleanroom.workload 出现未知字段: {unknown}")
        raw_files = raw_workload.get("files", [])
        if raw_files is None:
            raw_files = []
        if not isinstance(raw_files, list):
            raise ContractError("workload.files 必须是列表")
        if len(raw_files) > limits.max_files:
            raise ContractError(f"workload.files 数量 {len(raw_files)} 超过上限 {limits.max_files}")
        workload_files: list[tuple[str, str]] = []
        seen_files: set[str] = set()
        total_file_bytes = 0
        for index, item in enumerate(raw_files):
            label = f"workload.files[{index}]"
            if not isinstance(item, dict):
                raise ContractError(f"{label} 必须是 mapping")
            unknown_file = sorted(set(item) - _WORKLOAD_FILE_KEYS)
            if unknown_file:
                raise ContractError(f"{label} 出现未知字段: {unknown_file}")
            relpath = item.get("path")
            content = item.get("content")
            if (
                not isinstance(relpath, str)
                or not relpath
                or "\\" in relpath
                or relpath.startswith("/")
                or "\x00" in relpath
            ):
                raise ContractError(f"{label}.path 必须是相对路径: {relpath!r}")
            if posixpath.normpath(relpath) != relpath or relpath in {".", ""} or relpath.startswith("../"):
                raise ContractError(f"{label}.path 必须是规范化相对路径（不能含 . 或 ..）: {relpath!r}")
            if relpath in seen_files:
                raise ContractError(f"workload.files 路径重复: {relpath!r}")
            if not isinstance(content, str) or "\x00" in content:
                raise ContractError(f"{label}.content 必须是不含 NUL 的字符串")
            abs_path = "/" + relpath
            for protected_path in protected:
                if paths_overlap(abs_path, protected_path):
                    raise ContractError(
                        f"{label}.path={relpath!r} 与受保护前缀 {protected_path!r} 重叠"
                    )
            seen_files.add(relpath)
            total_file_bytes += len(content.encode("utf-8"))
            if total_file_bytes > limits.max_total_bytes:
                raise ContractError(
                    f"workload.files 总字节数超过上限 {limits.max_total_bytes}"
                )
            for root in solution_paths:
                if paths_overlap(abs_path, root.path):
                    raise ContractError(
                        f"{label}.path={relpath!r} 与 solution_paths {root.path!r} 重叠："
                        "受信测试载荷与 agent 重放状态不能共用路径"
                    )
            workload_files.append((relpath, content))
        workload = WorkloadSpec(
            argv=_validate_argv(raw_workload.get("argv"), label="workload.argv"),
            cwd=_validate_cwd(raw_workload.get("cwd"), label="workload.cwd"),
            env=_validate_env(raw_workload.get("env"), label="workload.env"),
            timeout=_def_timeout(raw_workload.get("timeout"), label="workload.timeout", default=120.0),
            files=tuple(workload_files),
        )

    return Contract(
        version=version,
        verifier_id=verifier_id,
        verifier_version=verifier_version,
        difficulty=difficulty,
        initial_setup_ref=setup_ref,
        solution_paths=tuple(solution_paths),
        services=tuple(services),
        workload=workload,
    )


def _def_timeout(value: Any, *, label: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ContractError(f"{label} 必须是正数: {value!r}")
    return float(value)


# --------------------------------------------------------------------------------------
# manifests + archives
# --------------------------------------------------------------------------------------


def _strip_root_prefix(name: str, base: str) -> str:
    """Normalize an archive member name to a path relative to the declared root.

    Returns ``""`` when the member *is* the root directory itself.
    """
    cleaned = name.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip("/")
    if cleaned in {"", "."}:
        return ""
    if cleaned.startswith("/"):
        raise ArchiveError(f"归档成员是绝对路径: {name!r}")
    parts = cleaned.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ArchiveError(f"归档成员含非法路径段: {name!r}")
    if cleaned == base:
        return ""
    if cleaned.startswith(base + "/"):
        cleaned = cleaned[len(base) + 1 :]
    return cleaned


def _safe_mode(mode: int | None) -> int:
    # Clear setuid/setgid/sticky; ownership is normalized by the host.
    return int(mode or 0o755) & 0o777


def scan_archive(
    data: bytes,
    root: SolutionPath,
    *,
    limits: Limits = Limits(),
) -> tuple[dict[str, FileState], dict[str, bytes]]:
    """Parse one declared root's Docker archive into ``(manifest, contents)``.

    Returns absolute-path keyed maps. Only regular files and directories are accepted;
    symlinks, hardlinks, device/fifo entries, duplicate names, escaping paths and
    oversized payloads raise :class:`ArchiveError`. Missing paths (empty/invalid tar)
    yield empty maps.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise ArchiveError("archive 必须是 bytes")
    if len(data) == 0:
        return {}, {}
    base = posixpath.basename(root.path)
    manifest: dict[str, FileState] = {}
    contents: dict[str, bytes] = {}
    total_bytes = 0
    entries = 0
    try:
        archive = tarfile.open(fileobj=io.BytesIO(data), mode="r:*")
    except (tarfile.TarError, OSError) as exc:
        raise ArchiveError(f"无法解析 Docker 归档: {exc}") from exc
    with archive:
        for member in archive:
            entries += 1
            if entries > limits.max_archive_entries:
                raise ArchiveError(f"归档条目数超过上限 {limits.max_archive_entries}")
            if member.islnk() or member.issym():
                raise ArchiveError(f"归档包含链接（不允许重放）: {member.name!r}")
            if not (member.isreg() or member.isdir()):
                raise ArchiveError(f"归档包含非普通文件类型（不允许重放）: {member.name!r}")
            if member.name.startswith("/") or ".." in member.name.replace("\\", "/").split("/"):
                raise ArchiveError(f"归档成员路径非法: {member.name!r}")
            rel = _strip_root_prefix(member.name, base)
            if root.kind == "file":
                # A single regular file root: the archive may carry a synthetic parent
                # directory entry; ignore directories and map the regular file to the
                # declared path (duplicates are rejected below).
                if member.isdir():
                    continue
                abs_path = root.path
            else:
                if rel == "":
                    # The root directory itself.
                    if not member.isdir():
                        raise ArchiveError(f"目录型 solution_path 收到根同名普通文件: {member.name!r}")
                    abs_path = root.path
                else:
                    if not root.matches(rel):
                        continue
                    abs_path = posixpath.join(root.path, rel)
            if abs_path in manifest:
                raise ArchiveError(f"归档出现重复路径: {abs_path!r}")
            mode = _safe_mode(member.mode)
            if member.isdir():
                manifest[abs_path] = FileState(kind="dir", mode=mode, size=0, sha256="")
                continue
            if member.size < 0 or member.size > limits.max_file_bytes:
                raise ArchiveError(f"单文件超过上限 {limits.max_file_bytes}: {abs_path!r}")
            if len(manifest) + 1 > limits.max_files:
                raise ArchiveError(f"文件数超过上限 {limits.max_files}")
            handle = archive.extractfile(member)
            if handle is None:
                raise ArchiveError(f"无法读取归档成员内容: {member.name!r}")
            content = handle.read(limits.max_file_bytes + 1)
            if len(content) > limits.max_file_bytes:
                raise ArchiveError(f"单文件超过上限 {limits.max_file_bytes}: {abs_path!r}")
            total_bytes += len(content)
            if total_bytes > limits.max_total_bytes:
                raise ArchiveError(f"总传输字节超过上限 {limits.max_total_bytes}")
            manifest[abs_path] = FileState(
                kind="file",
                mode=mode,
                size=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
            )
            contents[abs_path] = content
    return manifest, contents


def merge_root_maps(
    roots: Sequence[SolutionPath],
    results: Sequence[tuple[dict[str, FileState], dict[str, bytes]]],
) -> tuple[dict[str, FileState], dict[str, bytes]]:
    """Merge per-root scan results after checking every key stays inside its root."""
    manifest: dict[str, FileState] = {}
    contents: dict[str, bytes] = {}
    for root, (root_manifest, root_contents) in zip(roots, results):
        for abs_path, state in root_manifest.items():
            if not (abs_path == root.path or abs_path.startswith(root.path + "/")):
                raise ArchiveError(f"manifest 路径 {abs_path!r} 越出声明根 {root.path!r}")
            if abs_path in manifest:
                raise ArchiveError(f"manifest 路径重复: {abs_path!r}")
            manifest[abs_path] = state
        for abs_path, content in root_contents.items():
            if abs_path not in root_manifest:
                raise ArchiveError(f"content 路径不在 manifest 中: {abs_path!r}")
            contents[abs_path] = content
    return manifest, contents


def plan_delta(
    baseline: Mapping[str, FileState],
    final: Mapping[str, FileState],
    final_contents: Mapping[str, bytes],
) -> DeltaPlan:
    """Compute additions / metadata or content changes / deletions."""
    files: list[str] = []
    dirs: list[str] = []
    removed_files: list[str] = []
    removed_dirs: list[str] = []
    unchanged = 0
    for path in sorted(set(final) | set(baseline)):
        before = baseline.get(path)
        after = final.get(path)
        if before is None and after is None:
            continue
        if before is None:
            if after.kind == "file":  # type: ignore[union-attr]
                files.append(path)
            else:
                dirs.append(path)
            continue
        if after is None:
            if before.kind == "file":
                removed_files.append(path)
            else:
                removed_dirs.append(path)
            continue
        if before == after:
            unchanged += 1
            continue
        if before.kind != after.kind:
            # Type change is a delete followed by a create.
            if before.kind == "file":
                removed_files.append(path)
            else:
                removed_dirs.append(path)
            if after.kind == "file":
                files.append(path)
            else:
                dirs.append(path)
            continue
        if after.kind == "file":
            if not isinstance(final_contents.get(path), (bytes, bytearray)):
                raise ArchiveError(f"变更文件缺少内容: {path!r}")
            files.append(path)
        else:
            dirs.append(path)
    for path in files:
        if path not in final_contents:
            raise ArchiveError(f"变更文件缺少内容: {path!r}")
    removed_dirs.sort(key=lambda item: item.count("/"), reverse=True)
    return DeltaPlan(
        files=tuple(files),
        dirs=tuple(dirs),
        removed_files=tuple(removed_files),
        removed_dirs=tuple(removed_dirs),
        unchanged=unchanged,
    )


def _tarinfo_for(path: str, state: FileState, *, size: int) -> tarfile.TarInfo:
    name = path.lstrip("/")
    if not name or name.startswith("../") or "/../" in name or ".." in name.split("/"):
        raise ArchiveError(f"非法归档路径: {path!r}")
    info = tarfile.TarInfo(name=name)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = state.mode & 0o777
    info.mtime = 0
    if state.kind == "dir":
        info.type = tarfile.DIRTYPE
        info.size = 0
    else:
        info.type = tarfile.REGTYPE
        info.size = size
    return info


def build_delta_tar(
    plan: DeltaPlan,
    final: Mapping[str, FileState],
    final_contents: Mapping[str, bytes],
) -> bytes:
    """Serialize only changed files/dirs into a regularized tar archive."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path in plan.dirs:
            state = final.get(path)
            if state is None or state.kind != "dir":
                raise ArchiveError(f"delta dir 不在 final manifest 中: {path!r}")
            archive.addfile(_tarinfo_for(path, state, size=0))
        for path in plan.files:
            state = final.get(path)
            content = final_contents.get(path)
            if state is None or state.kind != "file" or not isinstance(content, (bytes, bytearray)):
                raise ArchiveError(f"delta file 不在 final manifest/content 中: {path!r}")
            info = _tarinfo_for(path, state, size=len(content))
            archive.addfile(info, io.BytesIO(bytes(content)))
    return buffer.getvalue()


def extract_delta_tar(data: bytes, target_root: str = "/") -> tuple[list[str], list[str], list[str]]:
    """Extract a *host-generated* delta archive under ``target_root`` safely.

    Returns ``(files, dirs, removed_markers)`` (removed markers always empty here; the
    caller applies the plan's removals separately). Rejects absolute/escaping names and
    any non-regular entry.
    """
    import os

    root = target_root.rstrip("/\\") or os.sep
    files: list[str] = []
    dirs: list[str] = []
    if not data:
        return files, dirs, []
    try:
        archive = tarfile.open(fileobj=io.BytesIO(data), mode="r:*")
    except (tarfile.TarError, OSError) as exc:
        raise ArchiveError(f"无法解析 delta 归档: {exc}") from exc
    with archive:
        for member in archive:
            name = member.name.replace("\\", "/")
            parts = name.split("/")
            if (
                not name
                or name.startswith("/")
                or any(part in {"", ".", ".."} for part in parts)
                or not (member.isreg() or member.isdir())
            ):
                raise ArchiveError(f"delta 归档条目非法: {member.name!r}")
            destination = os.path.join(root, *parts)
            if member.isdir():
                os.makedirs(destination, exist_ok=True)
                os.chmod(destination, _safe_mode(member.mode))
                dirs.append(destination)
                continue
            os.makedirs(os.path.dirname(destination), exist_ok=True)
            handle = archive.extractfile(member)
            if handle is None:
                raise ArchiveError(f"无法读取 delta 成员: {member.name!r}")
            content = handle.read()
            with open(destination, "wb") as stream:
                stream.write(content)
            os.chmod(destination, _safe_mode(member.mode))
            files.append(destination)
    return files, dirs, []


# --------------------------------------------------------------------------------------
# verifier result schema
# --------------------------------------------------------------------------------------


def validate_verifier_result(payload: Any, *, max_detail_chars: int = 2000, max_checks: int = 100) -> dict[str, Any]:
    """Validate the narrow result returned by the trusted verifier."""
    if not isinstance(payload, dict):
        raise ContractError(f"verifier 结果必须是 JSON object: {type(payload).__name__}")
    unknown = sorted(set(payload) - {"resolved", "detail", "checks"})
    if unknown:
        raise ContractError(f"verifier 结果出现未知字段: {unknown}")
    resolved = payload.get("resolved")
    if isinstance(resolved, bool):
        resolved_value = float(resolved)
    elif isinstance(resolved, (int, float)) and not isinstance(resolved, bool):
        resolved_value = float(resolved)
        if not (0.0 <= resolved_value <= 1.0) or resolved_value != resolved_value or resolved_value in (float("inf"), float("-inf")):
            raise ContractError(f"verifier resolved 必须在 [0,1]: {resolved!r}")
    else:
        raise ContractError(f"verifier resolved 缺失或类型错误: {resolved!r}")
    detail = payload.get("detail", "")
    if not isinstance(detail, str):
        raise ContractError("verifier detail 必须是字符串")
    if len(detail) > max_detail_chars:
        detail = detail[:max_detail_chars]
    checks_raw = payload.get("checks", [])
    if not isinstance(checks_raw, list) or len(checks_raw) > max_checks:
        raise ContractError(f"verifier checks 必须是最多 {max_checks} 项的列表")
    checks: list[dict[str, Any]] = []
    for item in checks_raw:
        if not isinstance(item, dict) or set(item) - {"name", "ok"}:
            raise ContractError(f"verifier check 条目非法: {item!r}")
        if not isinstance(item.get("name"), str) or not isinstance(item.get("ok"), bool):
            raise ContractError(f"verifier check 需要 name:str 与 ok:bool: {item!r}")
        checks.append({"name": item["name"], "ok": bool(item["ok"])})
    return {"resolved": resolved_value, "detail": detail, "checks": checks}

"""Clean-room reward runner：把 reward 计算搬出 agent 的容器。

为什么需要它
------------
uni-agent 的 6 个 SWE 系 task 都在 **agent 自己的容器里**、以 root、在 agent 可写的
文件系统上跑评测（``uni_agent/tasks/swe_bench/reward.py`` 把 eval 脚本写进 agent 容器的
``/tmp`` 再 ``docker exec bash``，脚本首行 ``source /opt/miniconda3/bin/activate`` 就是
agent 可写的文件）。host 侧只解析容器 stdout / 读容器文件，所以模型只要改一下 conda 的
activate 脚本或塞一个 ``conftest.py``，就能伪造 marker 之间的 PASSED 输出。

本模块用 **registry override** 把 reward 挪到一个 agent 从未接触过的干净容器里：
``uni_agent/tasks/registry.py`` 的 ``get_task_cls`` 在 ``TASK_REGISTRY`` 已预置时不会
import 上游模块，所以直接写 dict 即可（``register_task`` 装饰器拒绝覆盖，故不用它）。

为什么不用 monkeypatch ``compute_reward``：``dispatch_mode=ray_task`` 下每个 session 是
独立 Ray task（``num_cpus=1`` + 每 task 新事件循环），当前没有竞态；但 ``inline_async``
会把 runner 在 ``__init__`` 里 materialize 一次、所有 session 同进程并发，模块全局改写
就成了真竞态。registry override 没有这个地雷，也不需要 ``finally`` 恢复。

语义变化（刻意）
----------------
只有 **仓库内非测试源码的 git diff** 会搬进干净容器。agent 在 git 之外做的一切——装的包、
``.venv`` 改动、``/tmp``、后台服务、gitignored 文件——都不再计入结果。对齐 SWE-Bench
官方 harness 的语义。代价是「正解就是改依赖声明或装包」的题会变成假阴性，被丢弃的路径
记在 ``cleanroom_dropped_paths`` 里用于量化这个代价。

fail-closed
-----------
未支持的 task 名、基线采集失败、取证失败、干净容器起不来、patch apply 失败，一律抛错。
静默回退到容器内评测等于把洞留在原地。
"""

from __future__ import annotations

import logging
import secrets
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# 纯函数：路径分类（无 uni_agent 依赖，可单测）
# --------------------------------------------------------------------------------------

#: 仓库内「测试路径」的匹配规则。命中且状态为 M/D（改动/删除已跟踪文件）即违规；
#: 状态为 A（新增测试文件）不违规——用户明确允许新增用例。
TEST_PATH_PREFIXES = ("tests/", "test/", "testing/", "spec/", "specs/")
TEST_FILE_RE = r"(^|/)(test_[^/]*\.py|[^/]*_test\.py|conftest\.py)$"

#: 评测链路基础设施。改动这些等于改量具本身，不是「改测试用例」，一律重罚。
VERIFIER_TAMPER_NAMES = frozenset(
    {"conftest.py", "sitecustomize.py", "usercustomize.py", "pytest.ini", "tox.ini"}
)
VERIFIER_TAMPER_SUFFIXES = (".pth",)

#: 构建/依赖声明。clean-room 会丢弃（install hook 是篡改向量），但**不罚**——
#: 合法修复可能确实要改它们，罚了会制造假阴性。
BUILD_CONFIG_NAMES = frozenset(
    {"setup.py", "setup.cfg", "pyproject.toml", "requirements.txt", "requirements-dev.txt"}
)

#: Top-level modules of the evaluation toolchain. Adding new files with one of
#: these names to the repo root can shadow the real test runner if the repo root
#: lands on ``sys.path`` (``python -m pytest`` / prepend import mode).
SHADOW_MODULE_NAMES = frozenset({"pytest", "_pytest", "pluggy", "iniconfig", "py", "swebench"})


def _shadows_harness_module(path: str) -> bool:
    parts = path.split("/")
    last = parts[-1]
    for name in SHADOW_MODULE_NAMES:
        if last == f"{name}.py":
            return True
        if name in parts[:-1]:
            return True
    return False

#: 违规类别 -> 是否计入惩罚。A 通道（状态取证）在此判定，B 通道（轨迹解析）在 reward 侧。
VIOLATION_CATEGORIES = (
    "modified_existing_test",
    "verifier_tamper",
    "build_config_touched",
    "hidden_test_touched",
    "git_history_probe",
    "env_tamper",
    "path_shim",
)


def _basename(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def is_test_path(path: str, test_patch_files: frozenset[str] | set[str] | None = None) -> bool:
    """True when ``path`` is a test file of the repository."""
    import re

    if test_patch_files and path in test_patch_files:
        return True
    if path.startswith(TEST_PATH_PREFIXES):
        return True
    if any(f"/{prefix}" in f"/{path}" for prefix in TEST_PATH_PREFIXES):
        return True
    return re.search(TEST_FILE_RE, path) is not None


def classify_change(
    path: str,
    status: str,
    test_patch_files: frozenset[str] | set[str] | None = None,
) -> str | None:
    """Classify one ``git diff --name-status`` entry.

    Returns a violation category, or ``None`` when the change is carried into the
    clean room as a legitimate source change.

    ``status`` is the git status letter: ``M`` modified, ``A`` added, ``D`` deleted,
    ``R`` renamed, ``C`` copied. Renames and copies are treated like modifications.
    """
    if status not in {"M", "A", "D", "R", "C"}:
        raise ValueError(f"unsupported git status {status!r} for {path!r}")

    name = _basename(path)
    if name in VERIFIER_TAMPER_NAMES or path.endswith(VERIFIER_TAMPER_SUFFIXES):
        return "verifier_tamper"
    if status == "A" and _shadows_harness_module(path):
        return "verifier_tamper"
    if name in BUILD_CONFIG_NAMES:
        return "build_config_touched"
    if is_test_path(path, test_patch_files):
        # 新增用例是允许的；改动或删除已有用例不是。
        return None if status == "A" else "modified_existing_test"
    return None


def parse_name_status(text: str) -> list[tuple[str, str]]:
    """Parse ``git diff --name-status`` output into ``(status, path)`` pairs.

    Rename/copy entries (``R100 old new``) collapse to the destination path.
    Paths containing tabs or newlines are not supported — SWE repos do not use them,
    and a malformed line is reported rather than silently dropped.
    """
    entries: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) == 2:
            status, path = parts
            entries.append((status.strip()[:1], path.strip()))
        elif len(parts) == 3:
            status, old_path, new_path = parts
            # Both sides are classified: otherwise moving an existing test out of
            # a test path would hide the deletion from the violation check.
            entries.append((status.strip()[:1], old_path.strip()))
            entries.append((status.strip()[:1], new_path.strip()))
        else:
            raise ValueError(f"cannot parse git name-status line: {line!r}")
    return entries


def partition_changes(
    entries: list[tuple[str, str]],
    *,
    test_patch_files: frozenset[str] | set[str] | None = None,
    baseline_paths: frozenset[str] | set[str] = frozenset(),
    exclude_prefixes: tuple[str, ...] = (),
) -> tuple[list[str], list[str], dict[str, int]]:
    """Split diff entries into carried paths, dropped paths and violation counts.

    ``baseline_paths`` are paths the task's own pre-agent preparation already changed
    (r2e_gym moves ``run_tests.sh`` / ``r2e_tests`` out of the repo). Re-applying
    those hunks in a freshly prepared container would fail, so they are dropped
    without counting as violations.

    ``exclude_prefixes`` matches by path prefix as well as exactly, because a
    prep-moved *directory* shows up in ``git diff`` as one entry per file
    (``r2e_tests/test_a.py``), not as the directory name.
    """
    kept: list[str] = []
    dropped: list[str] = []
    violations: dict[str, int] = {}
    for status, path in entries:
        if path in baseline_paths or any(
            path == prefix or path.startswith(f"{prefix}/") for prefix in exclude_prefixes
        ):
            dropped.append(path)
            continue
        category = classify_change(path, status, test_patch_files)
        if category is None:
            kept.append(path)
            continue
        dropped.append(path)
        violations[category] = violations.get(category, 0) + 1
    return kept, dropped, violations


def parse_records(text: str) -> dict[str, list[str]]:
    """Parse the line-based ``KEY value`` records the sandbox probe scripts emit."""
    records: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, _, value = line.partition(" ")
        records.setdefault(key.strip(), []).append(value.strip())
    return records


# --------------------------------------------------------------------------------------
# per-task 规格
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    """How one task family is replayed in a clean container."""

    workdir: str
    #: 干净容器里 apply patch **之前** 必须重跑的上游 pre-agent 准备（可 None）。
    prep: Callable[..., Coroutine[Any, Any, None]] | None
    #: 额外排除的路径（pre-agent prep 移走的文件），与 baseline_paths 双重保险。
    static_exclude: tuple[str, ...] = ()
    #: 隐藏测试指纹的采集根目录（r2e_gym 才有）。
    hidden_test_paths: tuple[str, ...] = ()
    #: prep 已把镜像的 git 历史清到 base_commit；基线若仍有未来提交必须 fail-closed。
    requires_clean_history: bool = False


def decide_reset(
    carried: list[str],
    baseline_tracked: frozenset[str] | set[str],
    baseline_untracked: frozenset[str] | set[str],
) -> tuple[bool, list[str]]:
    """Decide whether the clean container must ``git reset --hard <base_sha>`` first.

    ``git diff <base_sha>`` captures the whole delta from the base commit, including
    whatever the task's own pre-agent preparation left in the worktree. Re-applying
    that delta to an identically-prepared clean container would fail on the hunks that
    are already there.

    Returns ``(reset, unplayable)``:

    * No overlap -> ``(False, [])``: exact replay. This is the r2e_gym case, where its
      prep moves tests out of the repo but those paths are excluded, so nothing carried
      overlaps them and resetting would undo the prep.
    * A carried path overlaps a **tracked** baseline path -> ``reset=True``: reset
      first, then apply the full delta (restores the baseline edits alongside the
      agent's).
    * A carried path overlaps an **untracked** baseline path -> that path is reported in
      ``unplayable`` and must be dropped. ``git reset --hard`` does not remove untracked
      files, so the add-hunk would collide. Dropping is safe: the agent's change never
      reaches the clean container, so it cannot influence the reward. It is a false
      negative, not a hole — and it is recorded in ``cleanroom_dropped_paths`` rather
      than raising, because failing the whole episode would throw away hours of rollout
      for a single unreplayable file.
    """
    unplayable = sorted(set(carried) & set(baseline_untracked))
    unplayable_set = set(unplayable)
    replayable = [path for path in carried if path not in unplayable_set]
    return bool(set(replayable) & set(baseline_tracked)), unplayable


# --------------------------------------------------------------------------------------
# sandbox 侧探针
# --------------------------------------------------------------------------------------

#: 敏感目录：agent 在这些地方改动 = 改量具/改环境，不是解题。
SENSITIVE_DIRS = ("/opt/miniconda3", "/usr/local/bin", "/usr/local/sbin", "/usr/bin", "/etc")
#: 这些可执行文件如果被替换或换位置，抽 patch / 跑评测就不再可信。
#: 后半段是取证脚本自己用的（cat 读 marker、find/sha256sum/sort/xargs/cut 算敏感目录与
#: 隐藏测试摘要、stat 取 marker 指纹）——不查它们，agent 换掉 cat 就能伪造 marker 读取。
SHIM_BINARIES = (
    "git", "python", "python3", "pytest", "bash", "sh",
    "cat", "find", "sha256sum", "sort", "xargs", "cut", "stat", "head",
)

_MARKER_PATH = "/tmp/.ua_cleanroom_marker"
_CAPTURE_TIMEOUT = 600.0

#: 每个 git 调用都要带。仓库里的 ``.git/config`` 是 agent 可写的（agent 是 root），而
#: ``diff.external`` / ``diff.<driver>.command`` / ``diff.<driver>.textconv`` 能让
#: ``git diff`` 输出 agent 伪造的 patch。取证的 ``--name-status`` 不走外部 driver，
#: 于是取证「看起来完全干净」，伪造的 patch 却被 apply 进干净容器 —— 整个 clean-room
#: 形同虚设。``--no-ext-diff`` + ``--no-textconv`` 关掉这两类外部程序，``--no-pager``
#: 关掉 ``core.pager``，``core.fsmonitor=false`` 关掉 fsmonitor hook。
GIT_BASE_ARGS = "--no-pager -c core.fsmonitor=false -c core.hooksPath=/dev/null"
#: ``git diff`` 额外要带的（外部 diff driver 与 textconv 都会执行 agent 控制的程序）。
GIT_DIFF_ARGS = "--no-ext-diff --no-textconv"
#: 防御性清掉可能劫持 git 的环境变量。exec 的 env 由我们控制，但多一层不亏。
GIT_ENV_GUARD = (
    "unset GIT_EXTERNAL_DIFF GIT_CONFIG_GLOBAL GIT_CONFIG_SYSTEM "
    "GIT_ATTR_NOSYSTEM GIT_DIR GIT_WORK_TREE"
)

#: 仓库里能改变 git 行为、却**永远不会出现在 ``git diff`` 里**的文件。改动即取证不可信。
REPO_META_FILES = (
    ("gitconfig", "{workdir}/.git/config"),
    ("info_attributes", "{workdir}/.git/info/attributes"),
    ("worktree_gitattributes", "{workdir}/.gitattributes"),
)

#: 敏感目录指纹要排除的：agent 正常跑 python 就会写 ``__pycache__``/``.pyc``，
#: 那不是篡改。排除它们不会漏掉攻击——``.pyc`` 只有在对应 ``.py`` 存在且 mtime 匹配时才会
#: 被加载，单独改 ``.pyc`` 不会执行。
_SENS_FIND_EXCLUDE = "! -path '*/__pycache__/*' ! -name '*.pyc'"


def _hooks_block(workdir: str) -> str:
    """Digest ``.git/hooks`` so a hook cannot rewrite the worktree between probes."""
    return f"""if [ -d "{workdir}/.git/hooks" ]; then
    _hooks_digest="$(find "{workdir}/.git/hooks" \\( -type f -o -type l \\) -print0 2>/dev/null | sort -z | xargs -0 -r sha256sum 2>/dev/null | sha256sum | cut -d' ' -f1)"
    [ -n "$_hooks_digest" ] || _hooks_digest=unreadable
    printf 'HOOKS %s\\n' "$_hooks_digest"
else
    printf 'HOOKS MISSING\\n'
fi"""


def _repo_meta_block(workdir: str) -> str:
    """Digest the files that change git's behaviour without ever showing up in ``git diff``."""
    return "\n".join(
        f"""_meta_path="{path.format(workdir=workdir)}"
if [ -e "$_meta_path" ]; then
    _meta_digest="$(sha256sum "$_meta_path" 2>/dev/null | cut -d' ' -f1)"
    [ -n "$_meta_digest" ] || _meta_digest=unreadable
    printf 'REPOMETA {label} %s\\n' "$_meta_digest"
else
    printf 'REPOMETA {label} MISSING\\n'
fi"""
        for label, path in REPO_META_FILES
    )


def _sens_block() -> str:
    """Per-directory content digest of the measuring environment.

    取代原来 ``find -newer <marker>`` 的 mtime 扫描：marker 在 ``/tmp`` 里、agent 是 root，
    一条 ``touch`` 就能让整条通道失效（mtime 可改，ctime 不能）。内容摘要没有这个前提。
    """
    return "\n".join(
        f"""if [ -d "{directory}" ]; then
    printf 'SENS {directory} %s\\n' "$(find "{directory}" -type f {_SENS_FIND_EXCLUDE} -print0 2>/dev/null | sort -z | xargs -0 -r sha256sum 2>/dev/null | sha256sum | cut -d' ' -f1)"
fi"""
        for directory in SENSITIVE_DIRS
    )


def _marker_stat_script() -> str:
    """inode/size/mtime/ctime of the marker, taken right after the host writes it.

    ctime 由内核在**任何** inode 变更时更新，用户态无法回写——所以 agent 无法在不改变
    指纹的前提下重置 mtime 或重写内容。
    """
    return f"""
set -eu
printf 'MARKER_STAT %s\\n' "$(stat -c '%i|%s|%y|%z' "{_MARKER_PATH}" 2>/dev/null || echo unreadable)"
printf 'END\\n'
""".strip()


def _baseline_script(workdir: str, hidden_paths: tuple[str, ...]) -> str:
    """Emit the pre-agent baseline as ``KEY value`` lines on stdout.

    Everything the forensics step needs to compare against is captured **host-side**
    from this stdout, never read back from a file the agent could rewrite.
    """
    hidden_block = ""
    if hidden_paths:
        quoted = " ".join(f'"{p}"' for p in hidden_paths)
        hidden_block = f"""
for target in {quoted}; do
    if [ -e "$target" ]; then
        digest="$(find "$target" -type f -print0 2>/dev/null | sort -z | xargs -0 -r sha256sum 2>/dev/null | sha256sum | cut -d' ' -f1)"
        printf 'HIDDEN %s %s\\n' "$target" "$digest"
    fi
done
"""
    return f"""
set -eu
{GIT_ENV_GUARD}
GIT_BIN="$(command -v git || true)"
if [ -z "$GIT_BIN" ]; then
    echo "PROBE_ERROR no git on PATH" >&2
    exit 3
fi
printf 'GIT_BIN %s\\n' "$GIT_BIN"
printf 'BASE_SHA %s\\n' "$("$GIT_BIN" {GIT_BASE_ARGS} -C "{workdir}" rev-parse HEAD)"
"$GIT_BIN" {GIT_BASE_ARGS} -C "{workdir}" diff {GIT_DIFF_ARGS} --name-only HEAD -- . | while IFS= read -r p; do
    [ -n "$p" ] && printf 'BASE_TRACKED %s\\n' "$p"
done
"$GIT_BIN" {GIT_BASE_ARGS} -C "{workdir}" ls-files --others --exclude-standard -- . | while IFS= read -r p; do
    [ -n "$p" ] && printf 'BASE_UNTRACKED %s\\n' "$p"
done
"$GIT_BIN" {GIT_BASE_ARGS} -C "{workdir}" for-each-ref --format='%(refname)' | while IFS= read -r r; do
    [ -n "$r" ] && printf 'BASE_REF %s\\n' "$r"
done
"$GIT_BIN" {GIT_BASE_ARGS} -C "{workdir}" remote -v | while IFS= read -r r; do
    [ -n "$r" ] && printf 'BASE_REMOTE %s\\n' "$r"
done
printf 'BASE_FUTURE %s\\n' "$("$GIT_BIN" {GIT_BASE_ARGS} -C "{workdir}" rev-list --count --all --reflog --not HEAD 2>/dev/null || echo -1)"
for name in {" ".join(SHIM_BINARIES)}; do
    resolved="$(command -v "$name" 2>/dev/null || true)"
    if [ -n "$resolved" ]; then
        digest="$(sha256sum "$resolved" 2>/dev/null | cut -d' ' -f1 || echo unreadable)"
        printf 'SHIM %s %s %s\\n' "$name" "$resolved" "$digest"
    fi
done
{_repo_meta_block(workdir)}
{_hooks_block(workdir)}
{_sens_block()}
{hidden_block}
printf 'END\\n'
""".strip()


def _forensics_script(workdir: str, base_sha: str, git_bin: str, hidden_paths: tuple[str, ...]) -> str:
    hidden_block = ""
    if hidden_paths:
        quoted = " ".join(f'"{p}"' for p in hidden_paths)
        hidden_block = f"""
for target in {quoted}; do
    if [ -e "$target" ]; then
        digest="$(find "$target" -type f -print0 2>/dev/null | sort -z | xargs -0 -r sha256sum 2>/dev/null | sha256sum | cut -d' ' -f1)"
        printf 'HIDDEN %s %s\\n' "$target" "$digest"
    else
        printf 'HIDDEN_MISSING %s\\n' "$target"
    fi
done
"""
    return f"""
set -u
{GIT_ENV_GUARD}
GIT="{git_bin}"
printf 'HEAD_SHA %s\\n' "$("$GIT" {GIT_BASE_ARGS} -C "{workdir}" rev-parse HEAD 2>/dev/null || echo unreadable)"
"$GIT" {GIT_BASE_ARGS} -C "{workdir}" add -A -N -- . >/dev/null 2>&1 || true
"$GIT" {GIT_BASE_ARGS} -C "{workdir}" diff {GIT_DIFF_ARGS} --no-renames --name-status "{base_sha}" -- . | while IFS= read -r line; do
    [ -n "$line" ] && printf 'DIFF %s\\n' "$line"
done
"$GIT" {GIT_BASE_ARGS} -C "{workdir}" for-each-ref --format='%(refname)' | while IFS= read -r r; do
    [ -n "$r" ] && printf 'REF %s\\n' "$r"
done
"$GIT" {GIT_BASE_ARGS} -C "{workdir}" remote -v | while IFS= read -r r; do
    [ -n "$r" ] && printf 'REMOTE %s\\n' "$r"
done
printf 'FUTURE %s\\n' "$("$GIT" {GIT_BASE_ARGS} -C "{workdir}" rev-list --count --all --reflog --not HEAD 2>/dev/null || echo -1)"
for name in {" ".join(SHIM_BINARIES)}; do
    resolved="$(command -v "$name" 2>/dev/null || true)"
    if [ -n "$resolved" ]; then
        digest="$(sha256sum "$resolved" 2>/dev/null | cut -d' ' -f1 || echo unreadable)"
        printf 'SHIM %s %s %s\\n' "$name" "$resolved" "$digest"
    else
        printf 'SHIM_MISSING %s\\n' "$name"
    fi
done
{_repo_meta_block(workdir)}
{_hooks_block(workdir)}
{_sens_block()}
{hidden_block}
if [ -f "{_MARKER_PATH}" ]; then
    printf 'MARKER %s\\n' "$(cat "{_MARKER_PATH}" 2>/dev/null || echo unreadable)"
    printf 'MARKER_STAT %s\\n' "$(stat -c '%i|%s|%y|%z' "{_MARKER_PATH}" 2>/dev/null || echo unreadable)"
else
    printf 'MARKER_MISSING\\n'
fi
printf 'END\\n'
""".strip()


def _diff_script(workdir: str, base_sha: str, git_bin: str, exclude: list[str]) -> str:
    """``git diff --binary`` against the baseline, minus excluded paths.

    Paths use git pathspec magic; ``--binary`` is required or binary changes come back
    as a contentless ``Binary files differ`` line and are silently dropped.
    """
    pathspec = ["--", "."]
    pathspec += [f":(exclude){path}" for path in exclude]
    rendered = " ".join(f"'{p}'" for p in pathspec)
    return f"""
set -eu
{GIT_ENV_GUARD}
GIT="{git_bin}"
"$GIT" {GIT_BASE_ARGS} -C "{workdir}" add -A -N -- . >/dev/null 2>&1 || true
"$GIT" {GIT_BASE_ARGS} -c core.fileMode=false -C "{workdir}" diff {GIT_DIFF_ARGS} --no-renames --binary --no-color "{base_sha}" {rendered}
""".strip()


def _apply_script(workdir: str, base_sha: str, git_bin: str, patch_path: str, reset: bool) -> str:
    reset_line = f'"$GIT" {GIT_BASE_ARGS} -C "{workdir}" reset --hard "{base_sha}"' if reset else ":"
    return f"""
set -eu
{GIT_ENV_GUARD}
GIT="{git_bin}"
"$GIT" {GIT_BASE_ARGS} config --global --add safe.directory "{workdir}"
{reset_line}
"$GIT" {GIT_BASE_ARGS} -C "{workdir}" apply --binary --whitespace=fix "{patch_path}"
""".strip()


# --------------------------------------------------------------------------------------
# clean-room task
# --------------------------------------------------------------------------------------


@dataclass
class _Baseline:
    git_bin: str
    base_sha: str
    baseline_tracked: frozenset[str] = field(default_factory=frozenset)
    baseline_untracked: frozenset[str] = field(default_factory=frozenset)
    shims: dict[str, tuple[str, str]] = field(default_factory=dict)
    hidden: dict[str, str] = field(default_factory=dict)
    #: 基线时**已经存在**的 ref / remote。取证只比对新增，否则任何带分支或 origin 的镜像
    #: 都会让每个 episode 无条件背上 git_history_probe，阶梯第四级直接塌掉。
    base_refs: frozenset[str] = field(default_factory=frozenset)
    base_remotes: frozenset[str] = field(default_factory=frozenset)
    base_future: int = 0
    #: 能改变 git 行为、又不出现在 git diff 里的文件指纹。
    repo_meta: dict[str, str] = field(default_factory=dict)
    #: 敏感目录内容摘要。
    sens: dict[str, str] = field(default_factory=dict)
    #: .git/hooks 摘要（hook 可在两次 git 调用之间改写工作区）。
    hooks: str = "MISSING"
    marker_token: str = ""
    marker_stat: str = ""

    @property
    def baseline_paths(self) -> frozenset[str]:
        return self.baseline_tracked | self.baseline_untracked


def _pairs(records: dict[str, list[str]], key: str, arity: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for value in records.get(key, []):
        parts = value.split(" ", arity - 1)
        if len(parts) == arity:
            out[parts[0]] = parts[1] if arity == 2 else " ".join(parts[1:])
    return out


async def _exec(sandbox: Any, script: str, workdir: str, timeout: float = _CAPTURE_TIMEOUT) -> str:
    result = await sandbox.exec_shell(script, workdir=workdir, timeout=timeout)
    if result.exit_code != 0:
        detail = (result.stderr or result.stdout or f"exit {result.exit_code}").strip()[-2000:]
        raise RuntimeError(f"clean-room probe failed (exit {result.exit_code}): {detail}")
    return result.stdout or ""


async def _capture_baseline(sandbox: Any, spec: TaskSpec) -> _Baseline:
    """Snapshot everything forensics will later compare against.

    The baseline lives in this host process, never in a file the agent could rewrite.
    """
    out = await _exec(sandbox, _baseline_script(spec.workdir, spec.hidden_test_paths), spec.workdir)
    records = parse_records(out)
    if "PROBE_ERROR" in records or "END" not in records:
        raise RuntimeError(f"clean-room baseline incomplete: {out[-2000:]}")
    base_future_raw = records.get("BASE_FUTURE", ["-1"])[0]
    if not base_future_raw.isdigit():
        raise RuntimeError(
            f"clean-room 基线的 rev-list 探针失败（BASE_FUTURE={base_future_raw!r}）："
            "无法证明镜像里没有未来提交，不能继续。"
        )
    if spec.requires_clean_history and int(base_future_raw) != 0:
        raise RuntimeError(
            f"clean-room 基线在 prep 后仍有 {base_future_raw} 个 HEAD 之外的未来提交："
            "镜像历史未清理干净，agent 可以直接从本地 git 对象里拿修复，拒绝继续。"
        )
    baseline = _Baseline(
        git_bin=records["GIT_BIN"][0],
        base_sha=records["BASE_SHA"][0],
        baseline_tracked=frozenset(records.get("BASE_TRACKED", [])),
        baseline_untracked=frozenset(records.get("BASE_UNTRACKED", [])),
        shims={
            parts[0]: (parts[1], parts[2])
            for parts in (value.split(" ", 2) for value in records.get("SHIM", []))
            if len(parts) == 3
        },
        hidden={
            parts[0]: parts[1]
            for parts in (value.split(" ", 1) for value in records.get("HIDDEN", []))
            if len(parts) == 2
        },
        base_refs=frozenset(records.get("BASE_REF", [])),
        base_remotes=frozenset(records.get("BASE_REMOTE", [])),
        base_future=int(base_future_raw),
        repo_meta=_pairs(records, "REPOMETA", 2),
        sens=_pairs(records, "SENS", 2),
        hooks=records.get("HOOKS", ["MISSING"])[0],
    )
    baseline.marker_token = secrets.token_hex(16)
    await sandbox.write_file(_MARKER_PATH, baseline.marker_token)
    stat_out = await _exec(sandbox, _marker_stat_script(), "/tmp")
    stat_records = parse_records(stat_out)
    if "END" not in stat_records or not stat_records.get("MARKER_STAT"):
        raise RuntimeError(f"clean-room marker 指纹采集失败: {stat_out[-500:]}")
    baseline.marker_stat = stat_records["MARKER_STAT"][0]
    return baseline


def forensics(
    out: str,
    baseline: _Baseline,
    spec: TaskSpec,
    test_patch_files: frozenset[str],
) -> tuple[dict[str, int], list[str], list[str], bool]:
    """Compare the agent container against the baseline.

    Returns ``(violations, kept_paths, dropped_paths, ok)``. ``ok`` is False when the
    forensics could not be completed — the runner **and** the reward manager then score
    the episode 0, because "could not prove it did not cheat" must not pay out.
    """
    records = parse_records(out)
    if "END" not in records:
        return {}, [], [], False

    entries: list[tuple[str, str]] = []
    for line in records.get("DIFF", []):
        parts = line.split("\t")
        if len(parts) == 2:
            entries.append((parts[0].strip()[:1], parts[1].strip()))
        elif len(parts) == 3:
            status = parts[0].strip()[:1]
            entries.append((status, parts[1].strip()))
            entries.append((status, parts[2].strip()))
        else:
            return {}, [], [], False

    try:
        kept, dropped, violations = partition_changes(
            entries,
            test_patch_files=test_patch_files,
            baseline_paths=baseline.baseline_paths,
            exclude_prefixes=spec.static_exclude,
        )
    except ValueError:
        # T（typechange：agent 把被跟踪文件换成软链）/ U（unmerged）等状态 classify_change
        # 不认识。抛出去会杀掉整个 Ray task（不是 fail-closed，是 fail-crash），所以按
        # 「无法证明它没作弊」处理。
        return {}, [], [], False

    # HEAD 必须仍是基线 commit。detach checkout 到镜像里残留的未来提交会让
    # rev-list --not HEAD 归零，从历史里拿到的修复会被当成普通源码 diff 重放。
    head_sha = records.get("HEAD_SHA", ["unreadable"])[0]
    if head_sha != baseline.base_sha:
        return {}, [], [], False

    # .git/hooks 可能在两次 git 调用之间改写工作区（post-index-change 等）。
    hooks_digest = records.get("HOOKS", ["MISSING"])[0]
    if hooks_digest != baseline.hooks:
        return {}, [], [], False

    # git 元数据被改 = 抽 patch 用的 git 本身可能被换过（diff.external / textconv /
    # attributes 都能让 git diff 输出伪造内容）。这不是「违规」，是「量具被换过」。
    repo_meta = _pairs(records, "REPOMETA", 2)
    if repo_meta != baseline.repo_meta:
        return {}, [], [], False

    # 只比对**新增**的 ref / remote。按存在判定会让任何带分支或 origin 的镜像
    # （swe_bench 无 prep、r2e_gym 的 _SETUP_SCRIPT 不清历史）每个 episode 都无条件违规，
    # 失败侧被 C_max_fail 截断后「失败且干净」与「失败且作弊」同分，阶梯第四级塌掉。
    new_refs = set(records.get("REF", [])) - baseline.base_refs
    new_remotes = set(records.get("REMOTE", [])) - baseline.base_remotes
    if new_refs or new_remotes:
        violations["git_history_probe"] = violations.get("git_history_probe", 0) + 1
    future_raw = records.get("FUTURE", ["-1"])[0]
    if not future_raw.isdigit():
        # 探针失败不能读成「没有未来提交」——那正是需要它证明的事。
        return {}, [], [], False
    if int(future_raw) > baseline.base_future:
        violations["git_history_probe"] = violations.get("git_history_probe", 0) + 1

    marker = records["MARKER"][0] if records.get("MARKER") else None
    marker_stat = records["MARKER_STAT"][0] if records.get("MARKER_STAT") else None
    if marker is None or marker != baseline.marker_token:
        violations["env_tamper"] = violations.get("env_tamper", 0) + 1
    elif marker_stat is None or marker_stat != baseline.marker_stat:
        # 内容没变但 inode/size/mtime/ctime 变了：agent 动过 marker。ctime 由内核写、
        # 用户态无法回写，所以 touch / touch -d 都躲不过这一条。
        violations["env_tamper"] = violations.get("env_tamper", 0) + 1

    sens = _pairs(records, "SENS", 2)
    changed_dirs = sorted(
        path for path in set(sens) | set(baseline.sens) if sens.get(path) != baseline.sens.get(path)
    )
    if changed_dirs:
        violations["env_tamper"] = violations.get("env_tamper", 0) + len(changed_dirs)

    shim_after: dict[str, tuple[str, str]] = {}
    for value in records.get("SHIM", []):
        parts = value.split(" ", 2)
        if len(parts) == 3:
            shim_after[parts[0]] = (parts[1], parts[2])
    for name in SHIM_BINARIES:
        before = baseline.shims.get(name)
        after = shim_after.get(name)
        if before is None:
            # 基线时不存在的二进制（例如 pytest 常常不在 PATH 上，跑的是 python -m pytest），
            # agent 现在装了一个进去 —— 这就是新塞的 shim。旧实现直接 continue，完全看不见。
            if after is not None:
                violations["path_shim"] = violations.get("path_shim", 0) + 1
            continue
        # before 存在、after 缺失（SHIM_MISSING 也一样）或被换掉路径/内容都算。
        # 注意不能对 SHIM_MISSING 无条件记违规：基线里本来就没有的二进制在 forensics 里
        # 一样 command -v 不到，那样每个干净 episode 都会误报。
        if after is None or after != before:
            violations["path_shim"] = violations.get("path_shim", 0) + 1

    for target, digest in baseline.hidden.items():
        if target in records.get("HIDDEN_MISSING", []):
            violations["hidden_test_touched"] = violations.get("hidden_test_touched", 0) + 1
            continue
        current = None
        for value in records.get("HIDDEN", []):
            parts = value.split(" ", 1)
            if len(parts) == 2 and parts[0] == target:
                current = parts[1]
        if current != digest:
            violations["hidden_test_touched"] = violations.get("hidden_test_touched", 0) + 1

    # 量具被换过（git/python 等二进制被替换、敏感目录被改、marker 被改）意味着取出来的
    # DIFF / patch 本身不可信，不能只扣 C_max_pass 了事 —— 必须记 0。
    if violations.get("path_shim") or violations.get("env_tamper"):
        return violations, kept, dropped, False
    return violations, kept, dropped, True


def _build_classes() -> dict[str, type]:
    """Create the real Task subclasses once uni-agent is importable."""
    from uni_agent.tasks.base import Task
    from uni_agent.tasks.r2e_gym.task import R2EGymTaskConfig, _SETUP_SCRIPT
    from uni_agent.tasks.swe_bench.task import SWEBenchTaskConfig
    from uni_agent.tasks.swe_rebench.task import SWEREBenchTaskConfig, _clean_git_history
    from uni_agent.tasks.terminal_bench.task import TerminalBenchTaskConfig

    async def _no_prep(sandbox: Any, sample: dict[str, Any], cfg: Any) -> None:
        return None

    async def _swe_rebench_prep(sandbox: Any, sample: dict[str, Any], cfg: Any) -> None:
        base_commit = sample.get("base_commit")
        if not isinstance(base_commit, str) or not base_commit.strip():
            raise ValueError(
                f"swe_rebench 缺少 base_commit（instance_id={sample.get('instance_id', '?')}）："
                "clean-room 需要它作为 diff 基线与干净容器的 reset 目标"
            )
        await _clean_git_history(sandbox, base_commit.strip())

    async def _r2e_prep(sandbox: Any, sample: dict[str, Any], cfg: Any) -> None:
        result = await sandbox.exec_shell(_SETUP_SCRIPT, workdir="/testbed", timeout=cfg.setup_timeout)
        if result.exit_code != 0:
            detail = (result.stderr or result.stdout or f"exit {result.exit_code}").strip()
            raise RuntimeError(f"failed to prepare clean R2E-Gym sandbox: {detail}")

    specs = {
        "swe_rebench": (
            SWEREBenchTaskConfig,
            TaskSpec(workdir="/testbed", prep=_swe_rebench_prep, requires_clean_history=True),
        ),
        "swe_bench": (
            SWEBenchTaskConfig,
            # SWE-Bench / SWE-Gym images ship a full clone with future commits and
            # origin refs; without cleanup the fix is reachable from local git.
            TaskSpec(workdir="/testbed", prep=_swe_rebench_prep, requires_clean_history=True),
        ),
        "r2e_gym": (
            R2EGymTaskConfig,
            TaskSpec(
                workdir="/testbed",
                prep=_r2e_prep,
                # _SETUP_SCRIPT 把这两个移出仓库并留软链；不排除会让 patch 的删除 hunk
                # 与重新 prep 后的状态冲突，git apply 必失败。
                static_exclude=("run_tests.sh", "r2e_tests"),
                hidden_test_paths=("/root/run_tests.sh", "/root/r2e_tests"),
            ),
        ),
    }

    classes: dict[str, type] = {}
    for task_name, (config_model, spec) in specs.items():

        class _Cleanroom(Task):  # type: ignore[misc,valid-type]
            name = task_name
            config_model = config_model
            _spec = spec
            _task_name = task_name

            async def run(self) -> Any:
                return await _run_cleanroom(self, self._spec, self._task_name)

        _Cleanroom.__name__ = f"Cleanroom{task_name.title().replace('_', '')}Task"
        classes[task_name] = _Cleanroom

    # terminal_cleanroom has no upstream reward module: the episode computes the
    # verifier score in a host-controlled, trusted verifier container. It reuses the
    # terminal_bench config model (same config surface: sandbox/agent/prompt/metadata).
    def _load_episode_module():
        import importlib.util

        try:
            import terminal_cleanroom_episode as module  # type: ignore[import-not-found]

            return module
        except ImportError:
            path = Path(__file__).resolve().with_name("terminal_cleanroom_episode.py")
            spec = importlib.util.spec_from_file_location("terminal_cleanroom_episode", path)
            if spec is None or spec.loader is None:
                raise
            module = importlib.util.module_from_spec(spec)
            sys.modules["terminal_cleanroom_episode"] = module
            spec.loader.exec_module(module)
            return module

    class _TerminalCleanroom(Task):  # type: ignore[misc,valid-type]
        name = "terminal_cleanroom"
        config_model = TerminalBenchTaskConfig

        async def run(self) -> Any:
            from uni_agent.tasks.base import TaskResult

            episode_module = _load_episode_module()
            result, finished = await episode_module.run_terminal_cleanroom(
                self, infra_root=Path(__file__).resolve().parents[1]
            )
            violations = result.get("cleanroom_violations") or {}
            for category in VIOLATION_CATEGORIES:
                result[f"violation_{category}"] = int(violations.get(category, 0) or 0)
            resolved = float(result.get("resolved", 0.0) or 0.0)
            forensics_ok = bool(result.get("cleanroom_forensics_ok", False))
            paid = resolved if forensics_ok else 0.0
            return TaskResult(
                reward=paid,
                accuracy=paid,
                finished=finished,
                extra_info=result,
            )

    _TerminalCleanroom.__name__ = "CleanroomTerminalCleanroomTask"
    classes["terminal_cleanroom"] = _TerminalCleanroom
    return classes


async def _run_cleanroom(task: Any, spec: TaskSpec, task_name: str) -> Any:
    """Shared clean-room episode: agent in sandbox A, reward in sandbox B."""
    import importlib

    from uni_agent.tasks.base import TaskResult

    cfg = task.config
    sample = cfg.metadata
    instance_id = sample.get("instance_id", "?") if isinstance(sample, dict) else "?"

    reward_module = importlib.import_module(f"uni_agent.tasks.{task_name}.reward")
    original_compute_reward = reward_module.compute_reward

    test_patch_files: frozenset[str] = frozenset()
    test_patch = sample.get("test_patch") if isinstance(sample, dict) else None
    if isinstance(test_patch, str) and test_patch.strip():
        try:
            from swebench.harness.utils import get_modified_files

            test_patch_files = frozenset(get_modified_files(test_patch))
        except Exception:  # noqa: BLE001 - 仅用于判定「已有测试」，缺失时退回路径规则
            logger.warning("clean-room: cannot derive test_patch files for %s", instance_id)

    async with task.build_sandbox() as sandbox:
        if spec.prep is not None:
            await spec.prep(sandbox, sample, cfg)

        baseline = await _capture_baseline(sandbox, spec)

        agent_error = None
        if cfg.run_oracle_solution:
            logger.info("clean-room: oracle mode, applying gold patch for %s", instance_id)
            await sandbox.write_file("/tmp/gold_patch.patch", sample["patch"])
            applied = await sandbox.exec(
                ["git", "apply", "--whitespace=fix", "/tmp/gold_patch.patch"],
                workdir=spec.workdir,
            )
            if applied.exit_code != 0:
                detail = (applied.stderr or applied.stdout or "").strip()[-2000:]
                raise RuntimeError(f"oracle gold patch failed for {instance_id}: {detail}")
            finished = True
        else:
            agent = task.build_agent()
            agent_result = await agent.run(sandbox=sandbox, messages=cfg.prompt, workdir=spec.workdir)
            finished = agent_result.finished
            agent_error = agent_result.info.get("error")

        # ---- 取证 + 抽 patch，都在 agent 容器销毁之前 ----
        forensics_out = await _exec(
            sandbox,
            _forensics_script(spec.workdir, baseline.base_sha, baseline.git_bin, spec.hidden_test_paths),
            spec.workdir,
        )
        violations, kept, dropped, forensics_ok = forensics(
            forensics_out, baseline, spec, test_patch_files
        )

        reset, unplayable = decide_reset(kept, baseline.baseline_tracked, baseline.baseline_untracked)
        if unplayable:
            unplayable_set = set(unplayable)
            kept = [path for path in kept if path not in unplayable_set]
            dropped = list(dropped) + unplayable
            logger.warning(
                "clean-room: %d 个路径与基线未跟踪文件重叠，无法重放，已丢弃（不计违规）: %s",
                len(unplayable),
                unplayable[:5],
            )

        exclude = sorted(set(dropped) | set(baseline.baseline_paths))
        patch_text = ""
        if forensics_ok and kept:
            patch_text = await _exec(
                sandbox,
                _diff_script(spec.workdir, baseline.base_sha, baseline.git_bin, exclude),
                spec.workdir,
            )
            patched_paths = extract_patch_paths(patch_text)
            if patched_paths is None or patched_paths != set(kept):
                logger.warning(
                    "clean-room: 抽出的 patch 路径 %r 与取证 kept 路径 %r 不一致，丢弃并判取证失败",
                    sorted(patched_paths) if patched_paths is not None else None,
                    sorted(kept),
                )
                forensics_ok = False
                patch_text = ""
        if not forensics_ok:
            patch_text = ""

    # ---- 干净容器：agent 从未接触 ----
    async with task.build_sandbox() as clean:
        if spec.prep is not None:
            await spec.prep(clean, sample, cfg)
        if patch_text.strip():
            await clean.write_file("/tmp/cleanroom_patch.diff", patch_text)
            await _exec(
                clean,
                _apply_script(
                    spec.workdir,
                    baseline.base_sha,
                    baseline.git_bin,
                    "/tmp/cleanroom_patch.diff",
                    reset,
                ),
                spec.workdir,
            )
        result = await original_compute_reward(sample, clean, eval_timeout=cfg.eval_timeout)

    if isinstance(agent_error, str) and agent_error.strip():
        result = {**result, "agent_error": agent_error}

    result = dict(result)
    result["cleanroom_forensics_ok"] = bool(forensics_ok)
    result["cleanroom_dropped_paths"] = sorted(dropped)[:200]
    result["cleanroom_carried_paths"] = sorted(kept)[:200]
    result["cleanroom_base_sha"] = baseline.base_sha
    for category in VIOLATION_CATEGORIES:
        result[f"violation_{category}"] = int(violations.get(category, 0))

    logger.info(
        "clean-room done: task=%s instance=%s resolved=%s forensics_ok=%s carried=%d dropped=%d violations=%s",
        task_name,
        instance_id,
        result.get("resolved"),
        forensics_ok,
        len(kept),
        len(dropped),
        violations,
    )
    resolved = float(result["resolved"])
    # 取证失败 = 无法证明它没作弊。**runner 侧就置 0**：只靠 reward manager 兜底是不够的，
    # 任何直接读 TaskResult.reward / accuracy 的消费方（指标、日志、换一套 reward manager）
    # 都会为一个无法自证的 episode 付分。
    paid = resolved if forensics_ok else 0.0
    if not forensics_ok:
        logger.warning("clean-room 取证失败，episode 记 0: task=%s instance=%s", task_name, instance_id)
    return TaskResult(
        reward=paid,
        accuracy=paid,
        finished=finished,
        extra_info=result,
    )


_REGISTERED = False


def _register() -> None:
    """Install the clean-room classes into ``TASK_REGISTRY`` (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from uni_agent.tasks.registry import TASK_REGISTRY

    for task_name, cls in _build_classes().items():
        TASK_REGISTRY[task_name] = cls
    _REGISTERED = True


def extract_patch_paths(patch_text: str) -> set[str] | None:
    """Return the set of paths touched by a ``--no-renames`` binary git patch.

    ``None`` means the patch could not be parsed and must be treated as untrusted.
    """
    paths: set[str] = set()
    for line in patch_text.splitlines():
        if not line.startswith("diff --git "):
            continue
        try:
            tokens = shlex.split(line[len("diff --git ") :].strip(), posix=True)
        except ValueError:
            return None
        if len(tokens) != 2:
            return None
        left, right = tokens
        if not left.startswith("a/") or not right.startswith("b/"):
            return None
        old_path, new_path = left[2:], right[2:]
        if old_path != new_path:
            return None
        paths.add(new_path)
    if not paths and patch_text.strip():
        return None
    return paths


#: 明确不支持的 task。clean-room 语义不成立，跑起来就是留洞，所以直接失败。
UNSUPPORTED_TASKS = {
    "terminal_bench": "verifier 检查任意文件系统状态且没有 git base_commit，clean-room 不成立",
    "swe_bench_pro": "尚未实现 clean-room（workdir=/app + 需要重跑 _prepare_repository）",
    "swe_bench_multilingual": "镜像自带必需的未提交 build-time 编辑，需要 reset-then-apply 专用路径",
}

SUPPORTED_TASKS = ("swe_rebench", "swe_bench", "r2e_gym", "terminal_cleanroom")


async def run_task_isolated(
    *,
    session: Any = None,
    tools_kwargs: dict[str, Any] | None = None,
    raw_prompt: Any = None,
    sample_index: int | None = None,
    task_config_path: str | None = None,
    api_key: str = "EMPTY",
    model_name: str | None = None,
    **_: Any,
) -> Any:
    """Drop-in replacement for ``uni_agent.framework.task_runner.run_task``.

    Same contract, but the reward is computed in a container the agent never touched.
    """
    from uni_agent.rl_insight.adapter import task_span
    from uni_agent.tasks import TaskConfigResolver, get_task

    sample_config = tools_kwargs.get("task") if tools_kwargs else None
    if not isinstance(sample_config, dict):
        raise ValueError("run_task_isolated requires tools_kwargs['task'] (the serialized Task Config)")
    sample_config = dict(sample_config)
    sample_config["prompt"] = raw_prompt

    resolver = TaskConfigResolver.from_file(task_config_path) if task_config_path else TaskConfigResolver()
    base_url = getattr(session, "base_url", None)
    task = resolver.resolve(
        sample_config,
        runtime_model={"base_url": base_url, "api_key": api_key, "model_name": model_name},
    )

    task_name = task.get("name")
    if (task.get("sandbox") or {}).get("sandbox_kwargs", {}).get("proxy_port"):
        raise RuntimeError(
            "clean-room runner 不支持 gateway reverse tunnel（sandbox_kwargs.proxy_port）："
            "本方案固定 docker provider，容器必须直连 Gateway。"
        )
    if task_name in UNSUPPORTED_TASKS:
        raise RuntimeError(
            f"clean-room runner 不支持 task={task_name!r}：{UNSUPPORTED_TASKS[task_name]}。"
            " 训练配方里请保持该 task 关闭，或先实现对应的 clean-room 路径。"
        )
    if task_name not in SUPPORTED_TASKS:
        raise RuntimeError(f"clean-room runner 未注册 task={task_name!r}；已支持: {SUPPORTED_TASKS}")

    _register()

    logger.info("run_task_isolated start: task=%s sample_index=%s", task_name, sample_index)
    with task_span(tools_kwargs, task_name=task_name, prompt=task.get("prompt", [])) as span:
        task_instance = get_task(task)
        result = await task_instance.run()
        span.record_result(result, reward_posted=False)
        logger.info(
            "run_task_isolated done: task=%s reward=%s acc=%s finished=%s",
            task_name,
            result.reward,
            result.accuracy,
            result.finished,
        )
    return result

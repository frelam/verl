#!/usr/bin/env python3
"""S1-a 下载数据集原始文件到 $DATA_DIR/raw/，并写 raw_manifest.json（版本/大小/许可）。

为什么单独一个下载脚本：
  - 固定 revision/commit + 记录 manifest，数据可复现（不然后面训练用的到底是哪一版说不清）；
  - HF 缓存放到共享存储（raw/hf_home），fetch 与 build 共用，构建阶段可以离线重跑；
  - Terminal-Bench 优先用 harbor CLI 导出任务树，不可用时回退到 GitHub 固定 commit；
  - SWE-bench Pro 需要额外的 run_scripts（GitHub 归档），一并拉下来。

用法：
  python scripts/10_fetch_datasets.py --recipe configs/data_recipe.yaml --data-dir "$DATA_DIR"
  python scripts/10_fetch_datasets.py --only r2e_gym,terminal_bench
  python scripts/10_fetch_datasets.py --dry-run

镜像（每题一个数 GB）不在这里拉：build 之后看 <DATA_DIR>/images.txt 再按需预拉。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any


class FetchError(RuntimeError):
    pass


def _load_recipe(path: Path) -> dict[str, Any]:
    import yaml

    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(recipe, dict) or "datasets" not in recipe:
        raise FetchError(f"recipe 缺少 datasets 段: {path}")
    return recipe


def _dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            file_path = Path(root) / name
            if file_path.is_symlink():
                continue
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
    return total


def _count_files(path: Path) -> int:
    return sum(len(files) for _root, _dirs, files in os.walk(path))


def _task_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("task.toml"))


def fetch_hf(name: str, cfg: dict[str, Any], raw_root: Path) -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download

    repo_id = cfg["repo_id"]
    revision = cfg.get("revision")
    api = HfApi()
    info = api.dataset_info(repo_id, revision=revision)
    resolved = info.sha
    path = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=resolved,
            # HF_HOME 已指向 raw/hf_home，缓存落在共享存储
        )
    )
    card = getattr(info, "card_data", None) or {}
    license_value = cfg.get("license") or (card.get("license") if isinstance(card, dict) else None)
    return {
        "kind": "hf",
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_revision": resolved,
        "split": cfg.get("split"),
        "local_path": str(path),
        "files": _count_files(path),
        "bytes": _dir_bytes(path),
        "license": license_value,
    }


def fetch_harbor(name: str, cfg: dict[str, Any], harbor_root: Path) -> dict[str, Any]:
    version = str(cfg.get("version", "2.1"))
    out_dir = harbor_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = cfg["harbor_ref"]
    slug = ref.split("@", 1)[0].rsplit("/", 1)[-1]
    exported = out_dir / slug

    record: dict[str, Any] = {
        "kind": "harbor",
        "version": version,
        "harbor_ref": ref,
        "local_path": str(exported),
    }

    harbor_bin = shutil.which("harbor")
    if harbor_bin:
        cmd = [harbor_bin, "download", ref, "--export", "--output-dir", str(out_dir)]
        print(f"[fetch] {name}: {' '.join(cmd)}", flush=True)
        completed = subprocess.run(cmd, check=False)
        if completed.returncode == 0 and exported.is_dir():
            record["source"] = "harbor-cli"
        else:
            print(f"[fetch] {name}: harbor CLI 失败（exit={completed.returncode}），回退 GitHub", flush=True)
            record["source"] = "github-fallback"
    else:
        print(f"[fetch] {name}: 找不到 harbor CLI，回退 GitHub", flush=True)
        record["source"] = "github-fallback"

    if record["source"] == "github-fallback":
        github = cfg.get("github") or {}
        repo = github.get("repo")
        commit = github.get("commit")
        if not repo or not commit:
            raise FetchError(f"{name}: harbor 不可用且 recipe 未配置 github 回退")
        clone_dir = out_dir / "repo"
        if not clone_dir.is_dir():
            subprocess.run(["git", "clone", "--no-checkout", repo, str(clone_dir)], check=True)
        subprocess.run(["git", "-C", str(clone_dir), "fetch", "--depth", "1", "origin", commit], check=True)
        subprocess.run(["git", "-C", str(clone_dir), "checkout", "--detach", commit], check=True)
        exported = clone_dir / github.get("tasks_subdir", "tasks")
        record["local_path"] = str(exported)
        record["github_repo"] = repo
        record["github_commit"] = commit

    task_dirs = _task_dirs(exported)
    if not task_dirs:
        raise FetchError(f"{name}: {exported} 下没有 task.toml，导出失败")
    record["tasks"] = len(task_dirs)
    record["bytes"] = _dir_bytes(exported)
    return record


def _extract_task_tar_gz(blob: bytes, dest: Path) -> int:
    """Safely extract one gzip-compressed Harbor task directory.

    Only regular files/dirs are accepted; absolute paths, ``..`` escapes, symlinks,
    hardlinks and special entries fail loudly (the tar came from a remote dataset
    bundle and must not be able to write outside ``dest``).
    """
    if not isinstance(blob, (bytes, bytearray)) or not blob:
        raise FetchError("task_binary 为空或不是 bytes")
    try:
        archive = tarfile.open(fileobj=io.BytesIO(bytes(blob)), mode="r:gz")
    except (tarfile.TarError, OSError) as exc:
        raise FetchError(f"task_binary 不是合法 gzip tar: {exc}") from exc
    extracted = 0
    total_bytes = 0
    with archive:
        for member in archive:
            name = member.name.replace("\\", "/")
            while name.startswith("./"):
                name = name[2:]
            name = name.rstrip("/")
            if not name or name == ".":
                continue
            parts = name.split("/")
            if (
                name.startswith("/")
                or any(part in {"", ".", ".."} for part in parts)
                or member.issym()
                or member.islnk()
                or not (member.isreg() or member.isdir())
            ):
                raise FetchError(f"task_binary 包含非法条目: {member.name!r}")
            target = dest.joinpath(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            handle = archive.extractfile(member)
            if handle is None:
                raise FetchError(f"无法读取 task_binary 条目: {member.name!r}")
            content = handle.read()
            total_bytes += len(content)
            if total_bytes > 512 * 1024 * 1024:
                raise FetchError("单个 task_binary 解压后超过 512MiB 上限")
            target.write_bytes(content)
            os.chmod(target, int(member.mode or 0o644) & 0o777)
            extracted += 1
    return extracted


def _open_thoughts_task_root(extracted: Path) -> Path | None:
    """Find the directory that holds instruction.md (bundle may wrap it in a top dir)."""
    if (extracted / "instruction.md").is_file():
        return extracted
    matches = sorted(path.parent for path in extracted.rglob("instruction.md"))
    if len(matches) == 1:
        return matches[0]
    return None


def fetch_open_thoughts(name: str, cfg: dict[str, Any], raw_root: Path) -> dict[str, Any]:
    """Download open-thoughts/OpenThoughts-Agent-v1-RL and unpack task bundles.

    The HF parquet stores one row per task (``path`` + gzip-compressed Harbor task
    directory in ``task_binary``). We materialize plain directories under
    ``raw/open_thoughts/<dataset>/tasks/<path>/`` so the prepare step can convert
    each into a clean-room ``terminal_cleanroom`` row.
    """
    from huggingface_hub import HfApi, snapshot_download

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment issue
        raise FetchError("读取 OpenThoughts parquet 需要 pyarrow（pip install pyarrow）") from exc

    repo_id = cfg["repo_id"]
    revision = cfg.get("revision")
    api = HfApi()
    info = api.dataset_info(repo_id, revision=revision)
    resolved = info.sha
    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=resolved,
        )
    )
    parquet_files = sorted(snapshot.rglob("*.parquet"))
    if not parquet_files:
        raise FetchError(f"{name}: snapshot {snapshot} 下没有 parquet 文件")

    out_base = raw_root / "open_thoughts" / name
    stage = out_base / f".tasks.tmp-{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    task_count = 0
    dockerfile_hashes: dict[str, str] = {}
    try:
        for parquet_path in parquet_files:
            table = pq.read_table(parquet_path, columns=["path", "task_binary"])
            rows = table.to_pylist()
            for row in rows:
                rel = row.get("path")
                if not isinstance(rel, str) or not rel.strip():
                    raise FetchError(f"{name}: 行缺少 path: {parquet_path.name}")
                rel = rel.strip().replace("\\", "/").rstrip("/")
                parts = rel.split("/")
                if rel.startswith("/") or any(part in {"", ".", ".."} for part in parts):
                    raise FetchError(f"{name}: path 非法: {rel!r}")
                dest = stage.joinpath(*parts)
                dest.mkdir(parents=True, exist_ok=True)
                _extract_task_tar_gz(row.get("task_binary"), dest)
                task_root = _open_thoughts_task_root(dest)
                if task_root is None:
                    raise FetchError(f"{name}: {rel} 中找不到唯一的 instruction.md")
                for candidate in (
                    task_root / "environment" / "Dockerfile",
                    task_root / "__ENVIRONMENT" / "Dockerfile",
                    task_root / "Dockerfile",
                ):
                    if candidate.is_file():
                        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
                        dockerfile_hashes.setdefault(
                            digest, candidate.relative_to(stage).as_posix()
                        )
                        break
                task_count += 1
        if task_count == 0:
            raise FetchError(f"{name}: parquet 里没有任务")
        tasks_dir = out_base / "tasks"
        if tasks_dir.exists():
            shutil.rmtree(tasks_dir)
        stage.rename(tasks_dir)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    card = getattr(info, "card_data", None) or {}
    license_value = cfg.get("license") or (card.get("license") if isinstance(card, dict) else None)
    return {
        "kind": "open_thoughts",
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_revision": resolved,
        "local_path": str(out_base / "tasks"),
        "tasks": task_count,
        "bytes": _dir_bytes(out_base / "tasks"),
        "license": license_value,
        # sha256 -> 一个使用该 Dockerfile 的任务内相对路径，供集群构建并 pin base_image
        "dockerfiles": dict(sorted(dockerfile_hashes.items())),
    }


def fetch_scripts(name: str, cfg: dict[str, Any], scripts_root: Path) -> dict[str, Any]:
    scripts = cfg.get("scripts") or {}
    archive_url = scripts.get("archive")
    if not archive_url:
        raise FetchError(f"{name}: recipe 缺少 scripts.archive")
    target = scripts_root / name
    target.mkdir(parents=True, exist_ok=True)
    archive_path = target / "archive.tar.gz"
    if not archive_path.is_file():
        print(f"[fetch] {name}: 下载 run_scripts 归档 {archive_url}", flush=True)
        urllib.request.urlretrieve(archive_url, archive_path)  # noqa: S310 - 固定 GitHub 归档地址
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(target)  # noqa: S202 - 上游固定 commit 的归档
    subdir = scripts.get("subdir", "run_scripts")
    candidates = [target / subdir, *sorted(target.glob(f"*/{subdir}"))]
    run_scripts = next((path for path in candidates if path.is_dir()), None)
    if run_scripts is None:
        raise FetchError(f"{name}: 归档里找不到 {subdir}/")
    return {
        "kind": "scripts",
        "archive": archive_url,
        "local_path": str(run_scripts),
        "instances": len([p for p in run_scripts.iterdir() if p.is_dir()]),
        "bytes": _dir_bytes(run_scripts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", default=str(Path(__file__).resolve().parents[1] / "configs" / "data_recipe.yaml"))
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", ""))
    parser.add_argument("--only", default="", help="逗号分隔的数据集名；默认全部 enabled")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不下载")
    args = parser.parse_args()

    if not args.data_dir:
        raise FetchError("需要 --data-dir 或环境变量 DATA_DIR（共享存储）")

    recipe = _load_recipe(Path(args.recipe))
    data_dir = Path(args.data_dir).expanduser()
    raw_cfg = recipe.get("raw") or {}
    raw_root = data_dir / raw_cfg.get("dir", "raw")
    hf_home = data_dir / raw_cfg.get("hf_home", "raw/hf_home")
    harbor_root = data_dir / raw_cfg.get("harbor_dir", "raw/harbor")
    scripts_root = data_dir / raw_cfg.get("scripts_dir", "raw/scripts")

    # 必须在 import huggingface_hub / datasets 之前设置
    os.environ.setdefault("HF_HOME", str(hf_home))
    if args.dry_run:
        print(f"[fetch] dry-run: HF_HOME={os.environ['HF_HOME']} HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '<default>')}")

    only = {item.strip() for item in args.only.split(",") if item.strip()}
    manifest: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hf_endpoint": os.environ.get("HF_ENDPOINT"),
        "data_dir": str(data_dir),
        "datasets": {},
        "failures": {},
    }

    for name, cfg in (recipe.get("datasets") or {}).items():
        if not cfg.get("enabled", False):
            continue
        if only and name not in only:
            continue
        kind = cfg.get("kind")
        print(f"[fetch] === {name} ({kind}) ===", flush=True)
        if args.dry_run:
            print(f"[fetch]   repo/ref: {cfg.get('repo_id') or cfg.get('harbor_ref')}")
            continue
        try:
            if kind == "hf":
                manifest["datasets"][name] = fetch_hf(name, cfg, raw_root)
            elif kind == "harbor":
                manifest["datasets"][name] = fetch_harbor(name, cfg, harbor_root)
            elif kind == "open_thoughts":
                manifest["datasets"][name] = fetch_open_thoughts(name, cfg, raw_root)
            elif kind == "terminal_cleanroom":
                local_dir = Path(str(cfg.get("local_dir", "terminal_cleanroom_tasks")))
                if not local_dir.is_absolute():
                    local_dir = Path(__file__).resolve().parents[1] / local_dir
                task_files = sorted(local_dir.glob("*/task.yaml"))
                if not task_files:
                    raise FetchError(f"{name}: 找不到 authored 任务 {local_dir}/*/task.yaml")
                manifest["datasets"][name] = {
                    "kind": "terminal_cleanroom",
                    "source": "local",
                    "local_path": str(local_dir),
                    "tasks": len(task_files),
                    "bytes": _dir_bytes(local_dir),
                }
            else:
                raise FetchError(f"{name}: 不支持的 kind={kind!r}")
            if cfg.get("scripts"):
                manifest["datasets"][name]["scripts"] = fetch_scripts(name, cfg, scripts_root)
        except Exception as exc:  # noqa: BLE001 - 汇总失败，最后统一非 0 退出
            manifest["failures"][name] = f"{type(exc).__name__}: {exc}"
            print(f"[fetch] ERROR {name}: {exc}", file=sys.stderr)

    if not args.dry_run:
        raw_root.mkdir(parents=True, exist_ok=True)
        manifest_path = raw_root / "raw_manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[fetch] 写出 {manifest_path}")
        for name, record in manifest["datasets"].items():
            size_gb = record.get("bytes", 0) / (1024**3)
            print(
                f"[fetch] {name}: {record.get('resolved_revision') or record.get('github_commit') or record.get('harbor_ref')} "
                f"files={record.get('files', record.get('tasks', '-'))} size={size_gb:.2f}GiB license={record.get('license')}"
            )

    if manifest["failures"]:
        print(f"[fetch] 失败 {len(manifest['failures'])} 个数据集：{sorted(manifest['failures'])}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FetchError as error:
        print(f"[fetch] ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)

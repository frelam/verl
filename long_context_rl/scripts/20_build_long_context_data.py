#!/usr/bin/env python3
"""长上下文 RL 数据构建：合成 prompt -> verl parquet（train / probe / val）+ 报告。

依据 Nemotron-Cascade 2 §4.6 / Nemotron 3 Nano §3.2.1：
  * 只产出长上下文数据（阶段内不混其他域）；
  * 主子集是「>= 5 篇文档的综合 QA」，输入长度按目标 tokenizer 严格计数；
  * 论文数据未开源，这里使用经核验许可的自然语料并补充可程序化验证子集。

子集（配比见 configs/long_context_rl.yaml）：
  multidoc_qa       多文档综合 QA（需要 docs 语料 + 教师模型；缺任一则跳过）
  repo_qa           长代码仓库理解（AST/正则出答案：定义位置 / 出现次数 / 涉及文件数）
  structured_agg    长表 / 日志聚合（完全自合成，空环境也能跑）
  niah              RULER 式 needle-in-a-haystack（少量正则项）

答案约定：prompt 强制「最后一行 Answer: <answer>」，reward 侧（scripts/lc_reward.py）
按 answer_type 做精确匹配；截断的 rollout 拿不到 Answer 行 -> 0 分。

用法：
  python scripts/20_build_long_context_data.py --out-dir "$LC_DATA_DIR" \
      --docs-dir /data/corpus/docs --code-dir /data/corpus/repos --tokenizer "$MODEL_PATH"

  # 空环境冒烟（只用自合成子集）
  python scripts/20_build_long_context_data.py --out-dir /tmp/lc_smoke --total-train 60 --limit-per-subset 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

DATA_SOURCE_PREFIX = "lc_"

# system prompt + question + user_suffix 的 token 开销预留（生成器只控制 context 长度）
PROMPT_OVERHEAD_TOKENS = 256

# 仓库 / 文档路径里出现即视为污染的默认模式（recipe 可覆盖）
DEFAULT_DROP_PATTERNS = (
    "swe-bench",
    "swebench",
    "swe_rebench",
    "terminal-bench",
    "terminal_bench",
    "r2e-gym",
    "r2e_gym",
    "aa-lcr",
    "longbench",
    "ruler",
    "cl-bench",
)


class BuildError(RuntimeError):
    pass


# 每个子集的题型池：main 里按「当前最少的题型优先」轮转，避免单一题型吃掉全部配额。
SUBSET_KINDS: dict[str, tuple[str, ...]] = {
    "multidoc_qa": ("multidoc_qa",),
    "repo_qa": ("def_location", "occ_count", "file_count"),
    "structured_agg": (
        "count_level_service",
        "count_status_5xx",
        "sum_bytes_5xx",
        "max_latency_id",
        "distinct_users",
        "status_of_id",
        "count_latency_over",
        "last_warn_id",
        "max_bytes",
        "missing_id",
    ),
    "niah": ("niah_1", "niah_2"),
}


# ---------------------------------------------------------------- 基础工具
def _load_recipe(path: Path) -> dict[str, Any]:
    import yaml

    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(recipe, dict) or "subsets" not in recipe:
        raise BuildError(f"recipe 缺少 subsets 段: {path}")
    return recipe


class TokenCounter:
    """Count exact tokens when required, with estimates limited to small smoke tests."""

    def __init__(self, tokenizer_path: str | None, chars_per_token: float, *, require_tokenizer: bool = False) -> None:
        self.chars_per_token = float(chars_per_token)
        self.tokenizer = None
        if tokenizer_path:
            try:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
            except Exception as exc:  # noqa: BLE001
                if require_tokenizer:
                    raise BuildError(f"Could not load tokenizer {tokenizer_path}: {exc}") from exc
                print(f"[lc] WARN: 无法加载 tokenizer {tokenizer_path}（{exc}），退回 chars/{self.chars_per_token} 估算")
        if self.tokenizer is None and require_tokenizer:
            raise BuildError("The recipe requires the exact training tokenizer. Set --tokenizer or MODEL_PATH.")

    def count(self, text: str) -> int:
        if self.tokenizer is not None:
            return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        return max(1, int(len(text) / self.chars_per_token))

    def count_prompt(self, messages: list[dict[str, str]]) -> int:
        if self.tokenizer is not None:
            if not getattr(self.tokenizer, "chat_template", None):
                raise BuildError("The target tokenizer has no chat_template. Refusing approximate chat prompt lengths.")
            encoded = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
            return len(encoded)
        return self.count("\n".join(message["content"] for message in messages))


def _sha(*parts: str) -> str:
    digest = hashlib.sha1()
    for part in parts:
        digest.update(part.encode("utf-8", errors="ignore"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def partition_units(
    units: list[Unit], seed: int, group_key: Callable[[Unit], str] | None = None
) -> dict[str, list[Unit]]:
    """Create deterministic 80/10/10 source-disjoint pools before sample generation."""
    names = ("train", "probe", "val")
    key_of = group_key or (lambda unit: unit.key)
    groups: dict[str, list[Unit]] = defaultdict(list)
    for unit in units:
        groups[key_of(unit)].append(unit)
    ordered_keys = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).digest())
    if len(ordered_keys) < len(names):
        return {name: [] for name in names}
    train_end = max(1, min(len(ordered_keys) - 2, int(0.8 * len(ordered_keys))))
    probe_end = max(train_end + 1, min(len(ordered_keys) - 1, int(0.9 * len(ordered_keys))))
    return {
        "train": [unit for key in ordered_keys[:train_end] for unit in groups[key]],
        "probe": [unit for key in ordered_keys[train_end:probe_end] for unit in groups[key]],
        "val": [unit for key in ordered_keys[probe_end:] for unit in groups[key]],
    }


# ---------------------------------------------------------------- 语料
@dataclass
class Unit:
    """一段可拼进上下文的素材。"""

    key: str
    text: str
    tokens: int = 0


@dataclass
class CodeUnit(Unit):
    symbols: dict[str, int] = field(default_factory=dict)  # symbol -> 该文件内出现次数
    defs: set[str] = field(default_factory=set)


# 线性可扫的正则（整篇 finditer 安全）
SAFE_DEF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", re.M),
    re.compile(r"^\s*class\s+([A-Za-z_]\w*)\s*[(:]", re.M),
    re.compile(r"(?:^|\s)function\s+([A-Za-z_$][\w$]*)\s*\(", re.M),
    re.compile(r"(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\(", re.M),
    re.compile(r"(?:^|\s)class\s+([A-Za-z_$][\w$]*)\s*[{<]", re.M),
    re.compile(r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(", re.M),
    re.compile(r"^\s*(?:pub\s+)?fn\s+([A-Za-z_]\w*)\s*[(<]", re.M),
)
# C/C++/Java 风格：嵌套量词有回溯爆炸风险，只在「短行 + 含括号和花括号」上逐行匹配
C_DEF_PATTERN = re.compile(r"^[A-Za-z_][\w:<>,\s\*&]{0,60}?([A-Za-z_]\w{3,})\s*\([^;{}]{0,160}\)\s*\{")
MAX_SYMBOL_LINE = 300
MAX_SYMBOL_FILE_BYTES = 400_000

STOP_SYMBOLS = {
    "if", "for", "while", "switch", "return", "catch", "main", "self", "this", "new", "delete",
    "print", "len", "str", "int", "float", "list", "dict", "set", "get", "put", "post", "log",
    "test", "init", "run", "open", "close", "read", "write", "append", "update", "value", "data",
}


def _extract_symbols(text: str) -> tuple[set[str], dict[str, int]]:
    defs: set[str] = set()
    for pattern in SAFE_DEF_PATTERNS:
        for match in pattern.finditer(text):
            name = match.group(1)
            if len(name) >= 4 and name.lower() not in STOP_SYMBOLS:
                defs.add(name)
    if len(text) <= MAX_SYMBOL_FILE_BYTES:
        for line in text.splitlines():
            if len(line) > MAX_SYMBOL_LINE or "(" not in line or "{" not in line:
                continue
            match = C_DEF_PATTERN.search(line)
            if match:
                name = match.group(1)
                if len(name) >= 4 and name.lower() not in STOP_SYMBOLS:
                    defs.add(name)
    if not defs:
        return defs, {}
    # 一次分词统计所有标识符出现次数，避免「每个符号扫一遍全文」
    counts = Counter(re.findall(r"[A-Za-z_$][\w$]*", text))
    occurrences = {name: counts[name] for name in defs if counts.get(name)}
    return defs, occurrences


def _iter_files(root: Path, exts: set[str], max_bytes: int, limit: int) -> Iterable[Path]:
    count = 0
    for path in sorted(root.rglob("*")):
        if count >= limit:
            return
        if not path.is_file():
            continue
        if exts and path.suffix.lower() not in exts:
            continue
        try:
            if path.stat().st_size > max_bytes:
                continue
        except OSError:
            continue
        count += 1
        yield path


def _is_banned(rel: str, banned_patterns: set[str], banned_segments: set[str]) -> bool:
    """路径级去污染：banned_patterns 做子串匹配（少而固定），banned_segments 做路径段精确匹配（repo 名，可能很多）。"""
    lowered = rel.lower()
    if any(pattern in lowered for pattern in banned_patterns):
        return True
    if banned_segments:
        return bool(set(re.split(r"[/\\]", lowered)) & banned_segments)
    return False


def load_corpus(
    root: Path | None,
    *,
    exts: set[str],
    max_bytes: int,
    min_tokens: int,
    max_files: int,
    counter: TokenCounter,
    banned_patterns: set[str],
    banned_segments: set[str],
    label: str,
) -> tuple[list[Unit], dict[str, int]]:
    stats = {"files": 0, "dropped_banned": 0, "dropped_duplicate": 0, "dropped_short": 0, "dropped_unreadable": 0}
    units: list[Unit] = []
    seen_content: set[str] = set()
    if root is None:
        return units, stats
    if not root.is_dir():
        raise BuildError(f"{label} 目录不存在: {root}")
    for path in _iter_files(root, exts, max_bytes, max_files):
        rel = path.relative_to(root).as_posix()
        if _is_banned(rel, banned_patterns, banned_segments):
            stats["dropped_banned"] += 1
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            stats["dropped_unreadable"] += 1
            continue
        if not text.strip():
            stats["dropped_short"] += 1
            continue
        fingerprint = hashlib.sha256(" ".join(text.split()).casefold().encode("utf-8")).hexdigest()
        if fingerprint in seen_content:
            stats["dropped_duplicate"] += 1
            continue
        tokens = counter.count(text)
        if tokens < min_tokens:
            stats["dropped_short"] += 1
            continue
        units.append(Unit(key=rel, text=text, tokens=tokens))
        seen_content.add(fingerprint)
        stats["files"] += 1
    return units, stats


def load_code_corpus(
    root: Path | None,
    *,
    exts: set[str],
    max_bytes: int,
    min_tokens: int,
    max_files: int,
    counter: TokenCounter,
    banned_patterns: set[str],
    banned_segments: set[str],
) -> tuple[list[CodeUnit], dict[str, int]]:
    stats = {"files": 0, "dropped_banned": 0, "dropped_duplicate": 0, "dropped_short": 0, "dropped_unreadable": 0, "symbols": 0}
    units: list[CodeUnit] = []
    seen_content: set[str] = set()
    if root is None:
        return units, stats
    if not root.is_dir():
        raise BuildError(f"code_dir 目录不存在: {root}")
    for path in _iter_files(root, exts, max_bytes, max_files):
        rel = path.relative_to(root).as_posix()
        if _is_banned(rel, banned_patterns, banned_segments):
            stats["dropped_banned"] += 1
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            stats["dropped_unreadable"] += 1
            continue
        if not text.strip():
            stats["dropped_short"] += 1
            continue
        fingerprint = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
        if fingerprint in seen_content:
            stats["dropped_duplicate"] += 1
            continue
        tokens = counter.count(text)
        if tokens < min_tokens:
            stats["dropped_short"] += 1
            continue
        defs, occurrences = _extract_symbols(text)
        if not defs:
            stats["dropped_short"] += 1
            continue
        units.append(CodeUnit(key=rel, text=text, tokens=tokens, symbols=occurrences, defs=defs))
        seen_content.add(fingerprint)
        stats["files"] += 1
        stats["symbols"] += len(defs)
    return units, stats


# ---------------------------------------------------------------- 教师模型（OpenAI 兼容）
class Teacher:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.base_url = os.environ.get(cfg.get("base_url_env", "LC_TEACHER_BASE_URL"), "").rstrip("/")
        self.model = os.environ.get(cfg.get("model_env", "LC_TEACHER_MODEL"), "")
        self.api_key = os.environ.get(cfg.get("api_key_env", "LC_TEACHER_API_KEY"), "")
        self.temperature = float(cfg.get("temperature", 0.6))
        self.max_tokens = int(cfg.get("max_tokens", 2048))
        self.timeout = float(cfg.get("timeout", 300))
        self.max_retries = int(cfg.get("max_retries", 3))
        self.calls = 0
        self.errors = 0

    @property
    def available(self) -> bool:
        return bool(self.base_url and self.model)

    def chat(self, system: str, user: str) -> str | None:
        if not self.available:
            return None
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.base_url}/chat/completions"
        for attempt in range(self.max_retries):
            self.calls += 1
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                self.errors += 1
                if attempt + 1 == self.max_retries:
                    print(f"[lc] WARN: teacher 调用失败（{type(exc).__name__}: {exc}）", file=sys.stderr)
                    return None
                time.sleep(2 * (attempt + 1))
        return None


def _extract_json(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        candidate = text[start : end + 1] if start != -1 and end > start else None
    if candidate is None:
        return None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


# ---------------------------------------------------------------- 生成器
def _fill_units(
    rng: random.Random,
    units: list[Unit],
    *,
    target_tokens: int,
    hard_max: int,
    must_include: list[Unit],
    render: Callable[[Unit], str],
    counter: TokenCounter,
) -> tuple[list[Unit], int] | None:
    """贪心拼素材到 target_tokens；必须包含 must_include；超 hard_max 的素材跳过。"""
    chosen: list[Unit] = list(must_include)
    chosen_keys = {unit.key for unit in chosen}
    tokens = sum(counter.count(render(unit)) for unit in chosen)
    if tokens > hard_max:
        return None
    pool = [unit for unit in units if unit.key not in chosen_keys]
    rng.shuffle(pool)
    for unit in pool:
        if tokens >= target_tokens:
            break
        cost = counter.count(render(unit))
        if tokens + cost > hard_max:
            continue
        chosen.append(unit)
        tokens += cost
    if tokens < target_tokens:
        return None
    return chosen, tokens


def _render_doc(index: int, unit: Unit) -> str:
    return f"===== DOCUMENT {index}: {unit.key} =====\n{unit.text}\n"


def _render_file(index: int, unit: Unit) -> str:
    return f"===== FILE {index}: {unit.key} =====\n{unit.text}\n"


# ---- structured_agg -------------------------------------------------------
SERVICES = ("auth", "billing", "search", "gateway", "ingest", "notify", "scheduler", "storage")
LEVELS = ("DEBUG", "INFO", "WARN", "ERROR")
HEADER = "id,timestamp,service,level,status_code,latency_ms,user_id,bytes"


def _make_rows(rng: random.Random, count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = 1_700_000_000
    for i in range(count):
        rows.append(
            {
                "id": f"evt-{i:06d}",
                "timestamp": base + i * rng.randint(1, 9),
                "service": rng.choice(SERVICES),
                "level": rng.choices(LEVELS, weights=(4, 5, 2, 2))[0],
                "status_code": rng.choices((200, 201, 204, 301, 400, 404, 429, 500, 502, 503), weights=(10, 2, 2, 1, 2, 2, 1, 1, 1, 1))[0],
                "latency_ms": rng.randint(1, 5000),
                "user_id": f"u{rng.randint(1, max(8, count // 6)):05d}",
                "bytes": rng.randint(64, 2_000_000),
            }
        )
    return rows


def _render_rows(rows: list[dict[str, Any]]) -> str:
    lines = [HEADER]
    for row in rows:
        lines.append(
            f"{row['id']},{row['timestamp']},{row['service']},{row['level']},"
            f"{row['status_code']},{row['latency_ms']},{row['user_id']},{row['bytes']}"
        )
    return "\n".join(lines)


def _structured_question(
    rng: random.Random, rows: list[dict[str, Any]], preferred_kind: str | None = None
) -> tuple[str, str, str, str] | None:
    kinds = [
        "count_level_service",
        "count_status_5xx",
        "sum_bytes_5xx",
        "max_latency_id",
        "distinct_users",
        "status_of_id",
        "count_latency_over",
        "last_warn_id",
        "max_bytes",
    ]
    rng.shuffle(kinds)
    if preferred_kind in kinds:
        kinds = [preferred_kind] + [k for k in kinds if k != preferred_kind]
    for kind in kinds:
        if kind == "count_level_service":
            level, service = rng.choice(LEVELS), rng.choice(SERVICES)
            answer = sum(1 for row in rows if row["level"] == level and row["service"] == service)
            if answer < 2:
                continue
            return (
                f"How many rows have level={level} and service={service}?",
                str(answer),
                "count",
                kind,
            )
        if kind == "count_status_5xx":
            answer = sum(1 for row in rows if row["status_code"] >= 500)
            if answer < 2:
                continue
            return ("How many rows have status_code >= 500?", str(answer), "count", kind)
        if kind == "sum_bytes_5xx":
            answer = sum(row["bytes"] for row in rows if row["status_code"] >= 500)
            if answer <= 0:
                continue
            return (
                "What is the sum of the bytes column over all rows with status_code >= 500?",
                str(answer),
                "number",
                kind,
            )
        if kind == "max_latency_id":
            best = max(rows, key=lambda row: (row["latency_ms"], row["id"]))
            ties = sum(1 for row in rows if row["latency_ms"] == best["latency_ms"])
            if ties > 1:
                continue
            return (
                "What is the id of the row with the largest latency_ms value?",
                best["id"],
                "id",
                kind,
            )
        if kind == "distinct_users":
            answer = len({row["user_id"] for row in rows})
            if answer < 2:
                continue
            return ("How many distinct user_id values appear in the table?", str(answer), "count", kind)
        if kind == "status_of_id":
            target = rng.choice(rows)
            return (
                f"What is the status_code of the row whose id is {target['id']}?",
                str(target["status_code"]),
                "number",
                kind,
            )
        if kind == "count_latency_over":
            threshold = rng.choice((100, 500, 1000, 2000, 4000))
            answer = sum(1 for row in rows if row["latency_ms"] > threshold)
            if answer < 2:
                continue
            return (
                f"How many rows have latency_ms greater than {threshold}?",
                str(answer),
                "count",
                kind,
            )
        if kind == "last_warn_id":
            warns = [row for row in rows if row["level"] == "WARN"]
            if not warns:
                continue
            return (
                "What is the id of the last row (largest timestamp) whose level is WARN?",
                warns[-1]["id"],
                "id",
                kind,
            )
        if kind == "max_bytes":
            answer = max(row["bytes"] for row in rows)
            return ("What is the largest value in the bytes column?", str(answer), "number", kind)
        if kind == "missing_id":
            ids = {row["id"] for row in rows}
            missing = f"evt-{rng.randint(10000, 999999):06d}"
            while missing in ids:
                missing = f"evt-{rng.randint(10000, 999999):06d}"
            return (
                f"What is the status_code of the row whose id is {missing}? "
                "If that row is absent, return [INSUFFICIENT_CONTEXT].",
                "[INSUFFICIENT_CONTEXT]",
                "abstain",
                kind,
            )
    return None


def gen_structured_agg(
    rng: random.Random,
    bucket: dict[str, Any],
    counter: TokenCounter,
    cfg: dict[str, Any],
    preferred_kind: str | None = None,
) -> dict[str, Any] | None:
    target = rng.uniform(bucket["min"], bucket["max"])
    calibration = _render_rows(_make_rows(rng, 40))
    tokens_per_row = max(1.0, counter.count(calibration) / 40)
    for _ in range(4):
        count = max(60, int(target / tokens_per_row))
        rows = _make_rows(rng, count)
        table = _render_rows(rows)
        question = _structured_question(rng, rows, preferred_kind)
        if question is None:
            continue
        context = "===== TABLE (csv) =====\n" + table + "\n"
        tokens = counter.count(context)
        if bucket["min"] <= tokens < bucket["max"]:
            text, answer, answer_type, kind = question
            return {
                "context": context,
                "question": text,
                "answer": answer,
                "answer_type": answer_type,
                "n_docs": 1,
                "evidence": {"rows": count, "kind": kind},
            }
        target *= (bucket["min"] + bucket["max"]) / 2 / max(1, tokens)
    return None


# ---- repo_qa --------------------------------------------------------------
def _build_symbol_index(units: list[CodeUnit]) -> tuple[dict[str, list[str]], dict[str, dict[str, int]]]:
    """symbol -> 定义所在文件列表；symbol -> {文件: 出现次数}。"""
    defs: dict[str, list[str]] = defaultdict(list)
    occurrences: dict[str, dict[str, int]] = defaultdict(dict)
    for unit in units:
        for symbol in unit.defs:
            defs[symbol].append(unit.key)
        for symbol, count in unit.symbols.items():
            occurrences[symbol][unit.key] = count
    return defs, occurrences


def gen_repo_qa(
    rng: random.Random,
    bucket: dict[str, Any],
    counter: TokenCounter,
    cfg: dict[str, Any],
    units: list[CodeUnit],
    defs: dict[str, list[str]],
    occurrences: dict[str, dict[str, int]],
    preferred_kind: str | None = None,
) -> dict[str, Any] | None:
    if not units or not occurrences:
        return None
    by_key = {unit.key: unit for unit in units}
    min_occ = int(cfg.get("min_symbol_occurrences", 2))
    max_files = int(cfg.get("max_files", 400))

    # 按题型分池：只在一个文件里出现的符号做不了 count 题，必须分开采样，
    # 否则 def_location 会吃掉几乎全部配额（实测 96%）。
    single_def = sorted(s for s, files in defs.items() if len(files) == 1 and s in occurrences)
    multi_file = sorted(
        s for s, files in occurrences.items() if len(files) >= 2 and sum(files.values()) >= min_occ
    )
    pools = {"def_location": single_def, "occ_count": multi_file, "file_count": multi_file}
    order = ["def_location", "occ_count", "file_count"]
    if preferred_kind in pools and pools[preferred_kind]:
        order = [preferred_kind] + [k for k in order if k != preferred_kind]

    for _ in range(4):
        for kind in order:
            pool = pools[kind]
            if not pool:
                continue
            symbol = rng.choice(pool)
            files_with_symbol = occurrences[symbol]
            defining = defs.get(symbol, [])

            must: list[Unit] = []
            if kind == "def_location":
                must.append(by_key[defining[0]])
            else:
                keys = sorted(files_with_symbol)
                must.extend(by_key[key] for key in rng.sample(keys, k=min(3, len(keys))))
            if len(must) > max_files:
                continue

            target = rng.uniform(bucket["min"], bucket["max"])
            filled = _fill_units(
                rng,
                units,
                target_tokens=target,
                hard_max=bucket["max"],
                must_include=must,
                render=lambda unit: _render_file(1, unit),
                counter=counter,
            )
            if filled is None:
                continue
            chosen, _ = filled
            if len(chosen) > max_files:
                chosen = chosen[:max_files]
            chosen_keys = {unit.key for unit in chosen}
            if not {unit.key for unit in must} <= chosen_keys:
                continue

            context = "".join(_render_file(index, unit) for index, unit in enumerate(chosen, start=1))
            tokens = counter.count(context)
            if not (bucket["min"] <= tokens < bucket["max"]):
                continue

            if kind == "def_location":
                defining_in_context = [key for key in defining if key in chosen_keys]
                if len(defining_in_context) != 1:
                    continue
                answer, answer_type = defining_in_context[0], "path"
                question = (
                    f"In which file is the function or class `{symbol}` defined? "
                    "Answer with the file path exactly as it appears in the FILE header."
                )
            elif kind == "occ_count":
                total = sum(count for key, count in files_with_symbol.items() if key in chosen_keys)
                if total < min_occ:
                    continue
                answer, answer_type = str(total), "count"
                question = (
                    f"How many times does the identifier `{symbol}` appear in the files shown above? "
                    "Count every occurrence, including the definition line and occurrences inside strings or comments."
                )
            else:
                files_count = sum(1 for key in files_with_symbol if key in chosen_keys)
                if files_count < 2:
                    continue
                answer, answer_type = str(files_count), "count"
                question = f"In how many of the files shown above does the identifier `{symbol}` appear at least once?"

            return {
                "context": context,
                "question": question,
                "answer": answer,
                "answer_type": answer_type,
                "n_docs": len(chosen),
                "evidence": {
                    "symbol": symbol,
                    "kind": kind,
                    "must_files": sorted(unit.key for unit in must),
                    "files": sorted(chosen_keys)[:20],
                    "source_ids": sorted(chosen_keys),
                },
            }
    return None


# ---- niah -----------------------------------------------------------------
FILLER_WORDS = (
    "system", "request", "response", "buffer", "cache", "index", "record", "policy", "session", "token",
    "worker", "queue", "shard", "replica", "ledger", "metric", "trace", "schema", "column", "offset",
)
NEEDLE_TEMPLATE = "The secret access code for vault {vault} is {code}."


def _filler_text(
    rng: random.Random, tokens: int, counter: TokenCounter, docs: list[Unit]
) -> tuple[str, list[str]]:
    if docs:
        chunks: list[str] = []
        source_ids: list[str] = []
        total = 0
        pool = list(docs)
        rng.shuffle(pool)
        for unit in pool:
            chunks.append(unit.text)
            source_ids.append(unit.key)
            total += unit.tokens
            if total >= tokens:
                break
        text = "\n\n".join(chunks)
    else:
        if counter.tokenizer is not None:
            raise BuildError("No natural corpus was loaded. Refusing long needle tasks over synthetic word soup.")
        # 仅给估算模式下的管线测试提供伪文本
        words = [rng.choice(FILLER_WORDS) for _ in range(max(200, int(tokens * 2)))]
        sentences = [" ".join(words[start : start + 14]).capitalize() + "." for start in range(0, len(words), 14)]
        text = " ".join(sentences)
        source_ids = []
    for _ in range(4):
        count = counter.count(text)
        if count <= 0 or 0.85 * tokens <= count <= 1.12 * tokens:
            break
        text = text[: max(400, int(len(text) * tokens / count))]
    return text, source_ids


def gen_niah(
    rng: random.Random,
    bucket: dict[str, Any],
    counter: TokenCounter,
    cfg: dict[str, Any],
    docs: list[Unit],
    preferred_kind: str | None = None,
) -> dict[str, Any] | None:
    target = rng.uniform(bucket["min"], bucket["max"])
    haystack, source_ids = _filler_text(rng, int(target), counter, docs)
    allowed = [int(n) for n in cfg.get("needles", [1, 2])]
    needles = int(rng.choice(allowed))
    if preferred_kind and preferred_kind.startswith("niah_"):
        try:
            needles = int(preferred_kind.split("_", 1)[1])
        except ValueError:
            pass
    needles = needles if needles in allowed else allowed[0]
    codes: dict[str, str] = {}
    for i in range(needles):
        vault = f"{rng.randint(10, 99)}"
        code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(8))
        codes[vault] = code
    lines = haystack.split("\n")
    if len(lines) < needles + 2:
        lines = [haystack]
    for vault, code in codes.items():
        position = rng.randint(0, max(0, len(lines) - 1))
        lines.insert(position, NEEDLE_TEMPLATE.format(vault=vault, code=code))
    context = "\n".join(lines)
    tokens = counter.count(context)
    if not (bucket["min"] <= tokens < bucket["max"]):
        return None
    vault = rng.choice(sorted(codes))
    return {
        "context": context,
        "question": f"What is the secret access code for vault {vault}?",
        "answer": codes[vault],
        "answer_type": "id",
        "n_docs": 1,
        "evidence": {
            "needles": needles,
            "vaults": sorted(codes),
            "kind": f"niah_{needles}",
            "source_ids": source_ids,
        },
    }


# ---- multidoc_qa（需要教师模型）-------------------------------------------
TEACHER_SYSTEM = (
    "You design long-context reading comprehension questions for RL training. "
    "You always answer with a single JSON object and nothing else."
)


def _teacher_question_prompt(doc_blocks: list[tuple[int, str]], min_docs: int, max_answer_tokens: int) -> str:
    body = "\n\n".join(f"[DOC {doc_id}]\n{text[:6000]}" for doc_id, text in doc_blocks)
    return (
        f"{body}\n\n"
        f"Write ONE question that can only be answered by combining information from at least {min_docs} "
        "of the documents above.\n"
        "Hard requirements:\n"
        f"  * the answer must be a short phrase of at most {max_answer_tokens} tokens (a name, a number, a date, an identifier);\n"
        "  * the answer must NOT be guessable from world knowledge or from any single document;\n"
        "  * do not reference document ids in the question.\n"
        "  * include all supporting document IDs in evidence_doc_ids.\n"
        'Return JSON only: {"question": "...", "answer": "...", "evidence_doc_ids": [1, 2, ...], '
        '"answer_type": "short_text|number|id"}'
    )


def _teacher_answerable_prompt(question: str, doc_blocks: list[tuple[int, str]]) -> str:
    body = "\n\n".join(f"[DOC {doc_id}]\n{text[:6000]}" for doc_id, text in doc_blocks)
    prefix = f"{body}\n\n" if doc_blocks else ""
    return (
        f"{prefix}Question: {question}\n"
        'Return JSON only: {"answerable": true/false, "answer": "..."}\n'
        "Set answerable=false if the provided documents are insufficient to answer the question."
    )


def _teacher_answer_key(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))


def _hard_distractor_score(question: str, document: str) -> float:
    question_terms = {term for term in re.findall(r"\w+", question.casefold(), flags=re.UNICODE) if len(term) >= 3}
    if not question_terms:
        return 0.0
    document_terms = {term for term in re.findall(r"\w+", document.casefold(), flags=re.UNICODE) if len(term) >= 3}
    return len(question_terms & document_terms) / len(question_terms)


def _truncate_text_to_tokens(text: str, max_tokens: int, counter: TokenCounter) -> str:
    if max_tokens <= 0:
        return ""
    if counter.tokenizer is not None:
        token_ids = counter.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(token_ids) <= max_tokens:
            return text
        return counter.tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=True)
    return text[: max(1, int(max_tokens * counter.chars_per_token))]


def gen_multidoc_qa(
    rng: random.Random,
    bucket: dict[str, Any],
    counter: TokenCounter,
    cfg: dict[str, Any],
    docs: list[Unit],
    teacher: Teacher,
    teacher_cfg: dict[str, Any],
) -> dict[str, Any] | None:
    if not docs or not teacher.available:
        return None
    min_docs = int(cfg.get("min_docs", 5))
    max_docs = int(cfg.get("max_docs", 8))
    max_context_docs = int(cfg.get("max_context_docs", 128))
    max_distractor_doc_tokens = int(cfg.get("max_distractor_doc_tokens", 4096))
    max_answer_tokens = int(cfg.get("max_answer_tokens", 32))
    hard_distractor_share = min(1.0, max(0.0, float(cfg.get("hard_distractor_share", 0.5))))

    pool = list(docs)
    rng.shuffle(pool)
    n_docs = rng.randint(min_docs, max_docs)
    if len(pool) < n_docs + 1:
        return None
    raw_evidence_units = pool[:n_docs]
    max_evidence_doc_tokens = int(cfg.get("max_evidence_doc_tokens", 2048))
    clipped_evidence: list[Unit] = []
    for unit in raw_evidence_units:
        text = _truncate_text_to_tokens(unit.text, max_evidence_doc_tokens, counter)
        clipped_evidence.append(Unit(key=unit.key, text=text, tokens=counter.count(text)))
    evidence_units = clipped_evidence
    doc_blocks = [(index, unit.text) for index, unit in enumerate(evidence_units, start=1)]

    raw = teacher.chat(TEACHER_SYSTEM, _teacher_question_prompt(doc_blocks[:n_docs], min_docs, max_answer_tokens))
    parsed = _extract_json(raw or "")
    if not parsed:
        return None
    question = str(parsed.get("question", "")).strip()
    answer = str(parsed.get("answer", "")).strip()
    answer_type = str(parsed.get("answer_type", ""))
    evidence_ids = parsed.get("evidence_doc_ids") or []
    if not question or not answer or not isinstance(evidence_ids, list):
        return None
    evidence_ids = [
        int(value)
        for value in evidence_ids
        if (isinstance(value, int) and not isinstance(value, bool))
        or (isinstance(value, str) and value.isdigit())
    ]
    if len(set(evidence_ids)) < min_docs or not set(evidence_ids) <= set(range(1, n_docs + 1)):
        return None
    if answer_type not in set(cfg.get("answer_types", ["short_text"])):
        return None
    if len(answer.split()) > max_answer_tokens:
        return None

    # 门禁 1：不给文档也能答 -> 考的是参数知识
    if (teacher_cfg.get("no_context_check") or {}).get("enabled", True):
        verdict = _extract_json(teacher.chat(TEACHER_SYSTEM, _teacher_answerable_prompt(question, [])) or "")
        if verdict is None or verdict.get("answerable") is not False:
            return None

    full_context_verdict = _extract_json(
        teacher.chat(TEACHER_SYSTEM, _teacher_answerable_prompt(question, doc_blocks)) or ""
    )
    if (
        full_context_verdict is None
        or full_context_verdict.get("answerable") is not True
        or _teacher_answer_key(str(full_context_verdict.get("answer", ""))) != _teacher_answer_key(answer)
    ):
        return None

    # 门禁 2：抽掉证据文档仍能答 -> 该文档不必要
    necessity = teacher_cfg.get("necessity_check") or {}
    if necessity.get("enabled", True):
        sample = list(dict.fromkeys(evidence_ids))
        rng.shuffle(sample)
        for doc_id in sample[: int(necessity.get("sample_docs", 2))]:
            kept = [(i, text) for i, text in doc_blocks if i != doc_id]
            verdict = _extract_json(teacher.chat(TEACHER_SYSTEM, _teacher_answerable_prompt(question, kept)) or "")
            if verdict is None or verdict.get("answerable") is not False:
                return None

    target_tokens = rng.uniform(bucket["min"], bucket["max"] - 1)
    evidence_source_keys = {unit.key for unit in evidence_units}
    distractor_pool = [unit for unit in pool[n_docs:] if unit.key not in evidence_source_keys]
    rng.shuffle(distractor_pool)
    distractor_slots = max(0, max_context_docs - len(evidence_units))
    hard_count = min(distractor_slots, int(round(distractor_slots * hard_distractor_share)))
    candidate_window = distractor_pool[: min(len(distractor_pool), 256)]
    ranked = sorted(
        candidate_window,
        key=lambda unit: (-_hard_distractor_score(question, unit.text[:2000]), unit.key),
    )
    hard_distractors = ranked[:hard_count]
    hard_keys = {unit.key for unit in hard_distractors}
    random_distractors = [unit for unit in distractor_pool if unit.key not in hard_keys]
    candidates = evidence_units + hard_distractors + random_distractors[: max(0, distractor_slots - len(hard_distractors))]
    # Hide evidence position from the model by shuffling after teacher validation.
    ordered = list(candidates)
    rng.shuffle(ordered)
    rendered: list[str] = []
    used_docs: list[str] = []
    current_tokens = 0
    for unit in ordered:
        if len(rendered) >= max_context_docs:
            break
        remaining = int(target_tokens - current_tokens)
        if remaining < 128:
            break
        is_evidence = unit.key in evidence_source_keys
        content_budget = min(counter.count(unit.text) if is_evidence else max_distractor_doc_tokens, remaining - 32)
        clipped_text = unit.text if is_evidence and counter.count(unit.text) <= content_budget else _truncate_text_to_tokens(
            unit.text,
            content_budget,
            counter,
        )
        if not clipped_text.strip():
            continue
        block = _render_doc(len(rendered) + 1, Unit(key=unit.key, text=clipped_text, tokens=counter.count(clipped_text)))
        rendered.append(block)
        current_tokens += counter.count(block)
        used_docs.append(unit.key)
        if current_tokens >= target_tokens:
            break
    context = "".join(rendered)
    tokens = counter.count(context)
    if not (bucket["min"] <= tokens < bucket["max"]):
        return None
    evidence_keys = {evidence_units[index - 1].key for index in set(evidence_ids)}
    key_to_context_id = {key: index for index, key in enumerate(used_docs, start=1)}
    citation_doc_ids = sorted(key_to_context_id[key] for key in evidence_keys if key in key_to_context_id)
    if len(citation_doc_ids) < min_docs:
        return None
    return {
        "context": context,
        "question": question + " Cite the supporting DOCUMENT numbers.",
        "answer": answer,
        "answer_type": answer_type,
        "citation_required": True,
        "n_docs": len(used_docs),
        "evidence": {
            "kind": "multidoc_qa",
            "evidence_docs": sorted(evidence_keys),
            "citation_doc_ids": citation_doc_ids,
            "docs": sorted(used_docs),
            "source_ids": sorted(used_docs),
        },
    }


# ---------------------------------------------------------------- 行构建 / 切分 / 写盘
def build_row(
    *,
    index: int,
    subset: str,
    bucket: dict[str, Any],
    item: dict[str, Any],
    counter: TokenCounter,
    prompt_cfg: dict[str, Any],
) -> dict[str, Any]:
    system = prompt_cfg["system"].strip()
    user = (
        f"{item['context']}\n"
        "=== QUESTION ===\n"
        f"{item['question']}\n\n"
        f"{prompt_cfg['user_suffix'].strip()}"
    )
    prompt = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    input_tokens = counter.count_prompt(prompt)
    sample_id = f"{subset}-{bucket['name']}-{_sha(item['context'], item['question'], item['answer'])}"
    return {
        "data_source": f"{DATA_SOURCE_PREFIX}{subset}",
        "prompt": prompt,
        "reward_model": {"style": "lc_exact", "ground_truth": str(item["answer"])},
        "extra_info": {
            "index": index,
            "sample_id": sample_id,
            "context_group_id": _sha(item["context"]),
            "subset": subset,
            "bucket": bucket["name"],
            "input_tokens": int(input_tokens),
            "n_docs": int(item.get("n_docs", 1)),
            "answer_type": str(item["answer_type"]),
            "question": str(item["question"]),
            "evidence": json.dumps(item.get("evidence", {}), ensure_ascii=False),
            "needs_judge": 1 if item["answer_type"] == "short_text" else 0,
            "citation_required": int(bool(item.get("citation_required", False))),
        },
    }


def parquet_schema() -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            ("data_source", pa.string()),
            ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
            ("reward_model", pa.struct([("style", pa.string()), ("ground_truth", pa.string())])),
            (
                "extra_info",
                pa.struct(
                    [
                        ("index", pa.int64()),
                        ("sample_id", pa.string()),
                        ("context_group_id", pa.string()),
                        ("subset", pa.string()),
                        ("bucket", pa.string()),
                        ("input_tokens", pa.int64()),
                        ("n_docs", pa.int64()),
                        ("answer_type", pa.string()),
                        ("question", pa.string()),
                        ("evidence", pa.string()),
                        ("needs_judge", pa.int64()),
                        ("citation_required", pa.int64()),
                    ]
                ),
            ),
        ]
    )


def write_parquet(rows: list[dict[str, Any]], path: Path) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        raise BuildError(f"{path.name} 为空：没有可用样本")
    table = pa.Table.from_pylist(rows, schema=parquet_schema())
    pq.write_table(table, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_group_key(row: dict[str, Any]) -> str:
    """Group exact context duplicates. Natural source IDs are audited separately."""
    info = row["extra_info"]
    subset = str(info["subset"])
    if info.get("context_group_id"):
        return f"context:{info['context_group_id']}"
    return f"{subset}:{info['sample_id']}"


def _percentiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {}
    ordered = sorted(values)
    def at(q: float) -> int:
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]
    return {"min": ordered[0], "p50": at(0.5), "p90": at(0.9), "max": ordered[-1]}


# ---------------------------------------------------------------- 主流程

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", default=str(Path(__file__).resolve().parents[1] / "configs" / "long_context_rl.yaml"))
    parser.add_argument("--out-dir", default=os.environ.get("LC_DATA_DIR", ""))
    parser.add_argument("--docs-dir", default=None)
    parser.add_argument("--code-dir", default=None)
    parser.add_argument("--source-manifest", default=None, help="raw_manifest.json emitted by 12_fetch_long_context_corpus.py")
    parser.add_argument("--tokenizer", default=os.environ.get("MODEL_PATH", "") or None)
    parser.add_argument("--total-train", type=int, default=None)
    parser.add_argument("--limit-per-subset", type=int, default=None, help="冒烟用：每个子集最多生成多少条")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-teacher", action="store_true", help="强制跳过 multidoc_qa（不调教师模型）")
    parser.add_argument("--allow-approx-token-counts", action="store_true", help="Only for small pipeline tests. Never use for training data.")
    parser.add_argument("--allow-incomplete-mixture", action="store_true", help="Permit smoke data without multidoc_qa. Never use for training.")
    args = parser.parse_args()

    if not args.out_dir:
        raise BuildError("需要 --out-dir 或环境变量 LC_DATA_DIR")

    recipe = _load_recipe(Path(args.recipe))
    seed = args.seed if args.seed is not None else int(recipe.get("seed", 0))
    rng = random.Random(seed)
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    length_cfg = recipe.get("length") or {}
    buckets = [dict(b) for b in (length_cfg.get("buckets") or [])]
    if not buckets:
        raise BuildError("recipe.length.buckets 为空")
    min_input = int(length_cfg.get("min_input_tokens", 8192))
    max_input = int(length_cfg.get("max_input_tokens", 32768))
    for bucket in buckets:
        bucket["min"] = max(int(bucket["min"]), min_input)
        bucket["max"] = min(int(bucket["max"]), max_input)
        if bucket["max"] <= bucket["min"]:
            raise BuildError(f"bucket {bucket['name']} 区间非法: {bucket}")

    require_tokenizer = bool(length_cfg.get("require_tokenizer", False)) and not args.allow_approx_token_counts
    counter = TokenCounter(
        args.tokenizer,
        float(length_cfg.get("chars_per_token", 3.6)),
        require_tokenizer=require_tokenizer,
    )
    total_train = args.total_train if args.total_train is not None else int(recipe.get("total_train", 10000))

    # ------------------------------------------------------------ 去污染名单
    corpus_cfg = recipe.get("corpus") or {}
    decontam_cfg = recipe.get("decontaminate") or {}
    banned_patterns = {p.lower() for p in (decontam_cfg.get("drop_path_patterns") or DEFAULT_DROP_PATTERNS)}
    print(f"[lc] benchmark/path contamination patterns={len(banned_patterns)}")

    # ------------------------------------------------------------ 语料 / 教师
    exts = {e.lower() for e in (corpus_cfg.get("include_exts") or [])}
    docs_dir = Path(args.docs_dir) if args.docs_dir else (Path(corpus_cfg["docs_dir"]) if corpus_cfg.get("docs_dir") else None)
    code_dir = Path(args.code_dir) if args.code_dir else (Path(corpus_cfg["code_dir"]) if corpus_cfg.get("code_dir") else None)
    docs, docs_stats = load_corpus(
        docs_dir,
        exts=exts,
        max_bytes=int(corpus_cfg.get("max_file_bytes", 2_000_000)),
        min_tokens=int(corpus_cfg.get("min_file_tokens", 300)),
        max_files=int(corpus_cfg.get("max_files", 20000)),
        counter=counter,
        banned_patterns=banned_patterns,
        banned_segments=set(),
        label="docs_dir",
    )
    code_units, code_stats = load_code_corpus(
        code_dir,
        exts=exts,
        max_bytes=int(corpus_cfg.get("max_file_bytes", 2_000_000)),
        min_tokens=int(corpus_cfg.get("min_file_tokens", 300)),
        max_files=int(corpus_cfg.get("max_files", 20000)),
        counter=counter,
        banned_patterns=banned_patterns,
        banned_segments=set(),
    )
    docs_by_split = partition_units(docs, seed)
    repo_depth = max(0, int(corpus_cfg.get("code_repo_depth", 0)))
    code_by_split = partition_units(
        code_units,
        seed + 1,
        group_key=lambda unit: "/".join(unit.key.split("/")[:repo_depth]) if repo_depth else "__repo_root__",
    )
    print(f"[lc] docs={docs_stats} code={code_stats}")

    teacher_cfg = recipe.get("teacher") or {}
    teacher = Teacher(teacher_cfg)
    if args.no_teacher:
        teacher.base_url = ""

    # ------------------------------------------------------------ 可用子集与配比
    subsets_cfg = {name: dict(cfg) for name, cfg in (recipe.get("subsets") or {}).items() if cfg.get("enabled", False)}
    available: dict[str, str] = {}
    for name, cfg in subsets_cfg.items():
        if name == "multidoc_qa":
            if not docs:
                available[name] = "skip: 没有 docs 语料（--docs-dir）"
                continue
            if not teacher.available:
                available[name] = f"skip: 未配置教师模型（{teacher_cfg.get('base_url_env')}/{teacher_cfg.get('model_env')}）"
                continue
        if name == "repo_qa" and not code_units:
            available[name] = "skip: 没有代码语料（--code-dir）"
            continue
        if name == "niah" and not docs and cfg.get("require_natural_corpus", False):
            available[name] = "skip: recipe requires natural documents (--docs-dir)"
            continue
        available[name] = "ok"
    active = {name: cfg for name, cfg in subsets_cfg.items() if available[name] == "ok"}
    for name, reason in available.items():
        if reason != "ok":
            print(f"[lc] 子集 {name}: {reason}")
    if not active:
        raise BuildError("没有任何可用子集（至少需要 structured_agg 或 niah）")
    if "multidoc_qa" not in active and not args.allow_incomplete_mixture:
        raise BuildError(
            "Production data requires multidoc_qa with natural documents and a configured teacher. "
            "For a pipeline-only smoke test, pass --allow-incomplete-mixture explicitly."
        )

    for name, cfg in active.items():
        if name == "multidoc_qa":
            required = int(cfg.get("min_docs", 5)) + 1
            insufficient = {split: len(docs_by_split[split]) for split in docs_by_split if len(docs_by_split[split]) < required}
            if insufficient:
                raise BuildError(f"multidoc_qa needs at least {required} source documents in each split: {insufficient}")
        if name == "niah" and cfg.get("require_natural_corpus", False):
            empty = [split for split, pool in docs_by_split.items() if not pool]
            if empty:
                raise BuildError(f"niah requires natural documents in every split; empty pools: {empty}")
        if name == "repo_qa":
            empty = [split for split, pool in code_by_split.items() if not pool]
            if empty:
                raise BuildError(f"repo_qa requires code files in every split; empty pools: {empty}")

    share_sum = sum(float(cfg.get("share", 0.0)) for cfg in active.values()) or 1.0
    quotas: dict[str, int] = {}
    target_shares: dict[str, float] = {}
    for name, cfg in active.items():
        target_shares[name] = float(cfg.get("share", 0.0)) / share_sum
        quota = int(round(total_train * target_shares[name]))
        if args.limit_per_subset is not None:
            quota = min(quota, int(args.limit_per_subset))
        quotas[name] = max(quota, 1)

    bucket_share_sum = sum(float(b.get("share", 0.0)) for b in buckets) or 1.0
    prompt_cfg = recipe.get("prompt") or {}
    if "system" not in prompt_cfg or "user_suffix" not in prompt_cfg:
        raise BuildError("recipe.prompt 缺少 system / user_suffix")

    report: dict[str, Any] = {
        "seed": seed,
        "total_train_target": total_train,
        "limit_per_subset": args.limit_per_subset,
        "tokenizer": args.tokenizer,
        "chars_per_token": counter.chars_per_token,
        "incomplete_mixture": "multidoc_qa" not in active or args.allow_incomplete_mixture,
        "decontaminate": {"path_patterns": sorted(banned_patterns)},
        "corpus": {"docs": docs_stats, "code": code_stats},
        "source_manifest": None,
        "subsets": {
            name: {
                "status": available[name],
                "quota": quotas.get(name, 0),
                "target_share": round(target_shares.get(name, 0.0), 4),
            }
            for name in subsets_cfg
        },
        "dropped": {},
        "counts": {},
        "files": {},
    }
    if args.source_manifest:
        source_manifest = Path(args.source_manifest).expanduser().resolve()
        if not source_manifest.is_file():
            raise BuildError(f"source manifest does not exist: {source_manifest}")
        report["source_manifest"] = {
            "path": str(source_manifest),
            "sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        }

    # ------------------------------------------------------------ 独立来源池与样本生成
    val_cfg = recipe.get("validation") or {}
    probe_total = int(val_cfg.get("probe_total", 400))
    val_total = int(val_cfg.get("total", 400))
    curriculum_cfg = recipe.get("curriculum") or {}
    min_probe_prompts = int(curriculum_cfg.get("min_probe_prompts_per_stratum", 8))
    split_targets = {"train": total_train, "probe": probe_total, "val": val_total}
    rows_by_split: dict[str, list[dict[str, Any]]] = {name: [] for name in split_targets}
    stats_by_split: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in split_targets}
    quotas_by_split: dict[str, dict[str, int]] = {name: {} for name in split_targets}
    index = 0

    def _allocate_bucket_quotas(quota: int, minimum: int) -> dict[str, int]:
        if quota < minimum * len(buckets):
            raise BuildError(f"quota={quota} cannot provide {minimum} prompts in each of {len(buckets)} buckets")
        remaining = quota - minimum * len(buckets)
        raw = {str(b["name"]): remaining * float(b.get("share", 0.0)) / bucket_share_sum for b in buckets}
        allocated = {str(b["name"]): minimum + int(raw[str(b["name"])]) for b in buckets}
        leftover = quota - sum(allocated.values())
        order = sorted(buckets, key=lambda b: (-(raw[str(b["name"])] % 1), str(b["name"])))
        for bucket in order[:leftover]:
            allocated[str(bucket["name"])] += 1
        return allocated

    for split, requested_total in split_targets.items():
        minimum_per_stratum = (
            min_probe_prompts
            if split == "probe" and args.limit_per_subset is None
            else 1
        )
        minimum_per_subset = minimum_per_stratum * len(buckets)
        for name in active:
            quota = max(minimum_per_subset, int(round(requested_total * target_shares[name])))
            if args.limit_per_subset is not None:
                quota = min(quota, int(args.limit_per_subset))
            if quota < len(buckets):
                raise BuildError(
                    f"{split}/{name} quota {quota} is too small for {len(buckets)} length buckets. "
                    "Increase the split size or --limit-per-subset."
                )
            quotas_by_split[split][name] = quota

        seen_ids: set[str] = set()
        split_docs = docs_by_split[split]
        split_code = code_by_split[split]
        defs_index, occ_index = _build_symbol_index(split_code)
        generators: dict[str, Callable[[dict[str, Any], str | None], dict[str, Any] | None]] = {
            "multidoc_qa": lambda bucket, kind: gen_multidoc_qa(
                rng, bucket, counter, subsets_cfg["multidoc_qa"], split_docs, teacher, teacher_cfg
            ),
            "repo_qa": lambda bucket, kind: gen_repo_qa(
                rng, bucket, counter, subsets_cfg["repo_qa"], split_code, defs_index, occ_index, kind
            ),
            "structured_agg": lambda bucket, kind: gen_structured_agg(
                rng, bucket, counter, subsets_cfg["structured_agg"], kind
            ),
            "niah": lambda bucket, kind: gen_niah(rng, bucket, counter, subsets_cfg["niah"], split_docs, kind),
        }

        for name in sorted(active):
            quota = quotas_by_split[split][name]
            cfg = subsets_cfg[name]
            bucket_quotas = _allocate_bucket_quotas(quota, minimum_per_stratum)
            got: Counter[str] = Counter()
            kind_counts: Counter[str] = Counter()
            kinds = list(SUBSET_KINDS.get(name, []))
            attempts = 0
            dropped = Counter()
            consecutive_dup = 0
            max_attempts = sum(bucket_quotas.values()) * int(cfg.get("max_attempts_factor", 12))
            while attempts < max_attempts and sum(got.values()) < quota:
                attempts += 1
                open_buckets = [b for b in buckets if got[str(b["name"])] < bucket_quotas[str(b["name"])]]
                if not open_buckets:
                    break
                bucket = open_buckets[attempts % len(open_buckets)]
                gen_bucket = {
                    "name": bucket["name"],
                    "min": max(1, int(bucket["min"]) - PROMPT_OVERHEAD_TOKENS),
                    "max": max(2, int(bucket["max"]) - PROMPT_OVERHEAD_TOKENS),
                }
                preferred = min(kinds, key=lambda kind: (kind_counts.get(kind, 0), kinds.index(kind))) if kinds else None
                item = generators[name](gen_bucket, preferred)
                if item is None:
                    dropped["generator_returned_none"] += 1
                    continue
                row = build_row(
                    index=index, subset=name, bucket=bucket, item=item, counter=counter, prompt_cfg=prompt_cfg
                )
                info = row["extra_info"]
                if not (int(bucket["min"]) <= info["input_tokens"] < int(bucket["max"])):
                    dropped["out_of_bucket"] += 1
                    continue
                if info["sample_id"] in seen_ids:
                    dropped["duplicate"] += 1
                    consecutive_dup += 1
                    if consecutive_dup >= 60:
                        dropped["duplicate_fuse"] += 1
                        break
                    continue
                consecutive_dup = 0
                seen_ids.add(info["sample_id"])
                rows_by_split[split].append(row)
                got[str(bucket["name"])] += 1
                try:
                    kind_counts[str(json.loads(info["evidence"]).get("kind", "-"))] += 1
                except json.JSONDecodeError:
                    kind_counts["-"] += 1
                index += 1
            stats_by_split[split][name] = {
                "generated": sum(got.values()),
                "by_bucket": dict(got),
                "by_kind": dict(kind_counts),
                "attempts": attempts,
                "dropped": dict(dropped),
            }
            print(
                f"[lc] {split}/{name}: {sum(got.values())}/{quota} by_bucket={dict(got)} "
                f"attempts={attempts} dropped={dict(dropped)}",
                flush=True,
            )

    for name in sorted(active):
        train_stats = stats_by_split["train"][name]
        report["subsets"][name].update(
            {
                "quota": quotas_by_split["train"][name],
                "generated": train_stats["generated"],
                "by_bucket": train_stats["by_bucket"],
                "by_kind": train_stats["by_kind"],
            }
        )
        report["dropped"][name] = {
            split: stats_by_split[split][name]["dropped"] for split in split_targets
        }
    report["source_pools"] = {
        split: {"documents": len(docs_by_split[split]), "code_files": len(code_by_split[split])}
        for split in split_targets
    }
    report["split_quotas"] = quotas_by_split
    report["teacher"] = {"calls": teacher.calls, "errors": teacher.errors, "model": teacher.model}
    train_rows, probe_rows, val_rows = (rows_by_split[name] for name in ("train", "probe", "val"))
    if not train_rows or not probe_rows or not val_rows:
        raise BuildError(
            f"A required split is empty: train={len(train_rows)} probe={len(probe_rows)} val={len(val_rows)}"
        )

    # ------------------------------------------------------------ 写盘
    train_files: list[Path] = []
    probe_files: list[Path] = []
    val_files: list[Path] = []
    for split, split_rows, sink in (("train", train_rows, train_files), ("probe", probe_rows, probe_files), ("val", val_rows, val_files)):
        by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in split_rows:
            by_subset[row["extra_info"]["subset"]].append(row)
        for name in sorted(by_subset):
            path = out_dir / f"{split}_{name}.parquet"
            digest = write_parquet(by_subset[name], path)
            sink.append(path)
            report["files"][path.name] = {"rows": len(by_subset[name]), "sha256": digest}

    (out_dir / "train_files.txt").write_text("".join(f"{p}\n" for p in train_files), encoding="utf-8")
    (out_dir / "probe_files.txt").write_text("".join(f"{p}\n" for p in probe_files), encoding="utf-8")
    (out_dir / "val_files.txt").write_text("".join(f"{p}\n" for p in val_files), encoding="utf-8")

    def _dist(split_rows: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(split_rows) or 1
        subset_counter = Counter(row["extra_info"]["subset"] for row in split_rows)
        bucket_counter = Counter(row["extra_info"]["bucket"] for row in split_rows)
        answer_counter = Counter(row["extra_info"]["answer_type"] for row in split_rows)
        kind_counter: Counter[str] = Counter()
        for row in split_rows:
            try:
                kind_counter[f"{row['extra_info']['subset']}/{json.loads(row['extra_info']['evidence']).get('kind', '-')}"] += 1
            except json.JSONDecodeError:
                kind_counter[f"{row['extra_info']['subset']}/-"] += 1
        return {
            "rows": len(split_rows),
            "subset_share": {k: round(v / total, 4) for k, v in sorted(subset_counter.items())},
            "bucket_share": {k: round(v / total, 4) for k, v in sorted(bucket_counter.items())},
            "answer_type_share": {k: round(v / total, 4) for k, v in sorted(answer_counter.items())},
            "kind_share": {k: round(v / total, 4) for k, v in sorted(kind_counter.items())},
            "context_groups": len({row_group_key(row) for row in split_rows}),
            "input_tokens": _percentiles([int(row["extra_info"]["input_tokens"]) for row in split_rows]),
        }

    train_groups = {row_group_key(row) for row in train_rows}
    val_groups = {row_group_key(row) for row in val_rows}

    def _source_ids(split_rows: list[dict[str, Any]]) -> set[str]:
        result: set[str] = set()
        for row in split_rows:
            try:
                evidence = json.loads(str(row["extra_info"].get("evidence") or "{}"))
            except json.JSONDecodeError:
                continue
            ids = evidence.get("source_ids") or evidence.get("docs") or evidence.get("files") or []
            if isinstance(ids, list):
                result.update(str(value) for value in ids)
        return result

    source_sets = {name: _source_ids(split_rows) for name, split_rows in rows_by_split.items()}
    source_overlap = {
        f"{left}_{right}": len(source_sets[left] & source_sets[right])
        for left, right in (("train", "probe"), ("train", "val"), ("probe", "val"))
    }
    report["counts"] = {
        "train_rows": len(train_rows),
        "probe_rows": len(probe_rows),
        "val_rows": len(val_rows),
        "train_by_subset": dict(Counter(row["extra_info"]["subset"] for row in train_rows)),
        "probe_by_subset": dict(Counter(row["extra_info"]["subset"] for row in probe_rows)),
        "val_by_subset": dict(Counter(row["extra_info"]["subset"] for row in val_rows)),
        "train_context_groups": len(train_groups),
        "probe_context_groups": len({row_group_key(row) for row in probe_rows}),
        "val_context_groups": len(val_groups),
        "context_group_overlap": len(train_groups & val_groups),
        "source_id_overlap": source_overlap,
    }
    report["distribution"] = {"train": _dist(train_rows), "probe": _dist(probe_rows), "val": _dist(val_rows)}
    report["validation_gates"] = val_cfg.get("gates") or {}
    report["files_list"] = {"train": [str(p) for p in train_files], "probe": [str(p) for p in probe_files], "val": [str(p) for p in val_files]}

    (out_dir / "lc_data_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[lc] train={len(train_rows)} probe={len(probe_rows)} val={len(val_rows)} -> {out_dir}")
    print(f"[lc] train_files.txt / probe_files.txt / val_files.txt / lc_data_report.json 已写出")
    print("[lc] 下一步：python scripts/21_check_long_context_data.py --data-dir " + str(out_dir))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BuildError as error:
        print(f"[lc] ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)

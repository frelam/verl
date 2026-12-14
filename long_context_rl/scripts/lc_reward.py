#!/usr/bin/env python3
"""长上下文 RL 的 reward 函数（verl `reward.custom_reward_function`）。

约定（与 scripts/20_build_long_context_data.py 配套）：
  * prompt 强制「最后一行 Answer: <answer>」；
  * 抽不到 Answer 行 -> format_ok=0 -> **0 分**。这条同时承担「截断惩罚」：
    被 max_response_length 截断的 rollout 几乎不可能以完整 Answer 行结尾
    （DAPO reward manager 的 overlong_buffer 再叠加一层软惩罚）。
  * 按 answer_type 做**精确匹配**（count/number/id/path/command/yesno/symbol），
    避免 reward hacking；只有 short_text（多文档 QA）走等价判定：
      - 配置 LC_JUDGE_BASE_URL / LC_JUDGE_MODEL 时用 LLM judge 判二值等价（论文做法）；
      - 未配置时退化为归一化 F1 >= LC_F1_THRESHOLD（默认 1.0，即归一化 EM，严格二值），并打印一次告警。
  * judge 超时 / 报错 -> 记 0 分并置 judge_error=1，**绝不静默吞错**。

verl 调用签名（naive / dapo / reward_loop 都一样）：
  compute_score(data_source=..., solution_str=..., ground_truth=..., extra_info=..., **kwargs)
返回 dict：score + 诊断字段（acc / em / f1 / format_ok / judge_used / judge_error）。
"""

from __future__ import annotations

import json
import os
import re
import string
import sys
import urllib.request
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any

ANSWER_LINE = re.compile(
    r"^\s*\**\s*(?:the\s+)?(?:final\s+)?(?:answer|答案)\s*\**\s*[:：]\s*(.+?)\s*\**\s*$",
    re.IGNORECASE,
)
EVIDENCE_LINE = re.compile(r"^\s*(?:evidence|citations?)\s*[:：]\s*(.*?)\s*$", re.IGNORECASE)
CITATION_ID = re.compile(r"\d{1,4}")
CITATION_LIST = re.compile(r"^\[\s*\d{1,4}(?:\s*,\s*\d{1,4})*\s*\]$")
NUMBER = re.compile(r"^[+-]?(?:\d{1,3}(?:[, _]\d{3})+|\d+)(?:\.\d+)?$")
ARTICLES = {"a", "an", "the"}
TRAILING_PUNCT = " \t.,;:。；："

_JUDGE_WARNED = False


# ---------------------------------------------------------------- 抽取与归一化
def extract_answer(solution: str) -> str | None:
    """只认**最后一个非空行**上的 `Answer: xxx`；否则 None（=format 失败 -> 0 分）。

    只认最后一行是刻意的：被 max_response_length 截断的 rollout 几乎不可能以完整的
    Answer 行收尾，这样截断惩罚不依赖 reward 侧拿到的 response 长度。
    """
    if not solution:
        return None
    lines = [line for line in solution.splitlines() if line.strip()]
    if not lines:
        return None
    match = ANSWER_LINE.match(lines[-1])
    if not match:
        return None
    candidate = match.group(1).strip()
    return candidate or None


def extract_citations(solution: str) -> set[int]:
    citations: set[int] = set()
    for line in (solution or "").splitlines():
        match = EVIDENCE_LINE.match(line)
        if match and CITATION_LIST.fullmatch(match.group(1)):
            citations.update(int(value) for value in CITATION_ID.findall(match.group(1)))
    return citations


def citation_metrics(predicted: set[int], expected: set[int], n_docs: int) -> tuple[float, float, float, float]:
    valid = float(bool(predicted) and all(1 <= value <= n_docs for value in predicted))
    if not expected:
        return 0.0, 0.0, 0.0, 0.0
    overlap = len(predicted & expected)
    precision = overlap / len(predicted) if predicted else 0.0
    recall = overlap / len(expected)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1 * valid, valid


def _strip_wrappers(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^`+|`+$", "", text).strip()
    text = re.sub(r'^["\'“‘]+|["\'”’]+$', "", text).strip()
    # 只去**尾部**标点（str.strip 会两端都剥，会把 "./x" 的前导点吃掉）
    return text.rstrip(TRAILING_PUNCT).strip()


def norm_text(text: str) -> str:
    text = _strip_wrappers(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    tokens = [tok for tok in text.split() if tok not in ARTICLES]
    return " ".join(tokens)


def norm_path(text: str) -> str:
    text = _strip_wrappers(text).replace("\\", "/")
    text = re.sub(r"/{2,}", "/", text)
    # 只剥掉重复的 "./" 前缀；不能用 lstrip("./")，那会把 "../" 和 ".hidden/" 的前导字符吃掉
    while text.startswith("./"):
        text = text[2:]
    return text.rstrip("/").strip()


def norm_command(text: str) -> str:
    text = _strip_wrappers(text)
    return re.sub(r"\s+", " ", text).strip()


def norm_yesno(text: str) -> str:
    cleaned = _strip_wrappers(text).lower().strip("!?。！？，, ")
    if cleaned in {"yes", "true", "y", "是", "有"}:
        return "yes"
    if cleaned in {"no", "false", "n", "否", "没有"}:
        return "no"
    return cleaned


def parse_number(text: str) -> str | None:
    """Parse the entire answer as a number. Extra prose or numbers earn no credit."""
    cleaned = _strip_wrappers(text)
    if not NUMBER.fullmatch(cleaned):
        return None
    return cleaned.replace(",", "").replace("_", "").replace(" ", "")


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = norm_text(pred).split()
    gold_tokens = norm_text(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, gold: str, answer_type: str) -> float:
    if answer_type in {"count", "number"}:
        pred_raw, gold_raw = parse_number(pred), parse_number(gold)
        if pred_raw is None or gold_raw is None:
            return 0.0
        if "." in pred_raw or "." in gold_raw:
            try:
                return float(Decimal(pred_raw) == Decimal(gold_raw))
            except InvalidOperation:
                return 0.0
        try:
            return float(int(pred_raw) == int(gold_raw))
        except ValueError:
            return 0.0
    if answer_type == "path":
        return float(norm_path(pred) == norm_path(gold))
    if answer_type == "command":
        return float(norm_command(pred) == norm_command(gold))
    if answer_type == "yesno":
        return float(norm_yesno(pred) == norm_yesno(gold))
    if answer_type == "abstain":
        return float(norm_text(pred) == norm_text(gold))
    if answer_type in {"id", "symbol"}:
        return float(_strip_wrappers(pred) == _strip_wrappers(gold))
    return float(norm_text(pred) == norm_text(gold))


# ---------------------------------------------------------------- judge
def _judge_config() -> tuple[str, str, str, float, int]:
    return (
        os.environ.get("LC_JUDGE_BASE_URL", "").rstrip("/"),
        os.environ.get("LC_JUDGE_MODEL", ""),
        os.environ.get("LC_JUDGE_API_KEY", ""),
        float(os.environ.get("LC_JUDGE_TIMEOUT", "120")),
        int(os.environ.get("LC_JUDGE_MAX_RETRIES", "3")),
    )


def judge_equivalent(question: str, gold: str, pred: str) -> tuple[float, int]:
    """返回 (score, judge_error)。judge 未配置时返回 (-1, 0)。"""
    base_url, model, api_key, timeout, max_retries = _judge_config()
    if not base_url or not model:
        return -1.0, 0
    system = (
        "You grade short answers to reading comprehension questions. "
        "Two answers are equivalent if they convey the same fact, even with different wording, "
        "formatting, casing or extra punctuation. Reply with JSON only."
    )
    user = (
        f"Question: {question}\n"
        f"Reference answer: {gold}\n"
        f"Model answer: {pred}\n\n"
        'Return JSON only: {"equivalent": true/false}'
    )
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.0,
        "max_tokens": 64,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = f"{base_url}/chat/completions"
    for attempt in range(max_retries):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("judge response content must be a string")
            match = re.search(r"\{.*?\}", content, re.S)
            parsed = json.loads(match.group(0)) if match else {}
            equivalent = parsed.get("equivalent")
            if not isinstance(equivalent, bool):
                raise ValueError("judge must return a JSON boolean field 'equivalent'")
            return float(equivalent), 0
        except Exception as exc:  # noqa: BLE001 - malformed judge responses fail closed
            if attempt + 1 == max_retries:
                print(f"[lc_reward] judge 失败（{type(exc).__name__}: {exc}）-> 记 0 分", file=sys.stderr)
                return 0.0, 1
    return 0.0, 1


# ---------------------------------------------------------------- 入口
def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    global _JUDGE_WARNED

    try:
        info = dict(extra_info) if extra_info else {}
    except (TypeError, ValueError):
        # numpy 0-d array / struct 等非 mapping 形态：退化成空 dict，不让 reward 崩掉整个 step
        info = {}
    gold = "" if ground_truth is None else str(ground_truth)
    answer_type = str(info.get("answer_type") or "")
    question = str(info.get("question") or "")

    pred = extract_answer(solution_str or "")
    if pred is None:
        # 截断 / 格式失败：0 分，但把诊断字段带出去便于排查
        return {
            "score": 0.0,
            "acc": 0.0,
            "em": 0.0,
            "f1": 0.0,
            "format_ok": 0.0,
            "judge_used": 0.0,
            "judge_error": 0.0,
            "pred_chars": 0.0,
            "answer_acc": 0.0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "citation_f1": 0.0,
            "citation_valid": 0.0,
        }

    em = exact_match(pred, gold, answer_type)
    f1 = token_f1(pred, gold)
    judge_used = 0.0
    judge_error = 0.0

    if em >= 1.0:
        score = 1.0
    elif answer_type == "short_text":
        judged, error = judge_equivalent(question, gold, pred)
        judge_error = float(error)
        if judged < 0:
            threshold = float(os.environ.get("LC_F1_THRESHOLD", "1.0"))
            if not _JUDGE_WARNED:
                _JUDGE_WARNED = True
                print(
                    "[lc_reward] 未配置 LC_JUDGE_BASE_URL/LC_JUDGE_MODEL：short_text 退化为 "
                    f"F1 >= {threshold}（默认 1.0 即归一化 EM，严格二值）；"
                    "建议训练时配 judge，否则多文档 QA 的 reward 会偏稀疏",
                    file=sys.stderr,
                )
            score = 1.0 if f1 >= threshold else 0.0
        else:
            judge_used = 1.0
            score = judged
    else:
        # 可程序化验证的答案类型：严格二值，不给部分分（防 reward hacking）
        score = 0.0

    citation_required_value = info.get("citation_required", 0)
    citation_required = citation_required_value is True or citation_required_value == 1 or citation_required_value == "1"
    citation_precision = citation_recall = citation_f1 = citation_valid = 0.0
    if citation_required:
        try:
            evidence = json.loads(str(info.get("evidence") or "{}"))
            expected = {int(value) for value in evidence.get("citation_doc_ids", [])}
        except (json.JSONDecodeError, TypeError, ValueError):
            expected = set()
        citation_precision, citation_recall, citation_f1, citation_valid = citation_metrics(
            extract_citations(solution_str or ""), expected, int(info.get("n_docs") or 0)
        )
        # A correct answer and valid evidence are both required for full reward.
        score *= citation_f1

    return {
        "score": float(score),
        "acc": float(score),
        "answer_acc": float(em),
        "em": float(em),
        "f1": float(f1),
        "format_ok": 1.0,
        "judge_used": judge_used,
        "judge_error": judge_error,
        "pred_chars": float(len(pred)),
        "citation_precision": float(citation_precision),
        "citation_recall": float(citation_recall),
        "citation_f1": float(citation_f1),
        "citation_valid": float(citation_valid),
    }


if __name__ == "__main__":  # 手动自测：python scripts/lc_reward.py
    cases = [
        # (solution, gold, answer_type, expected_score, 说明)
        ("The answer is 42.\nAnswer: 1,204", "1204", "count", 1.0, "千分位"),
        ("Answer: 1204", "1204", "count", 1.0, "基础"),
        ("Answer: 1204.0", "1204", "number", 1.0, "小数形式等价"),
        ("Answer: 1205", "1204", "count", 0.0, "数值不等"),
        ("Answer: 1234568500", "1234567890", "number", 0.0, "大数近似不得分（旧容差 bug 回归测试）"),
        ("Answer: ./src/app/main.py", "src/app/main.py", "path", 1.0, "./ 前缀"),
        ("Answer: ../src/app/main.py", "src/app/main.py", "path", 0.0, "../ 不能被吃掉（旧 lstrip bug 回归测试）"),
        ("Answer: `pytest -q tests/`", "pytest -q tests/", "command", 1.0, "反引号"),
        ("Answer: yes", "yes", "yesno", 1.0, "strict yes/no"),
        ("Answer: The answer is yes.", "yes", "yesno", 0.0, "extra text cannot game yes/no"),
        ("Answer: 5, because 17 rows matched", "5", "count", 0.0, "extra numbers cannot game count"),
        ("Answer: [INSUFFICIENT_CONTEXT]", "[INSUFFICIENT_CONTEXT]", "abstain", 1.0, "abstention"),
        ("Answer: no", "no", "yesno", 1.0, "no"),
        ("thinking...\n(no answer line)", "1204", "count", 0.0, "无 Answer 行 -> 0"),
        ("Answer: 1204\n然后继续解释…", "1204", "count", 0.0, "Answer 行不在最后一行 -> 0（截断保护）"),
        ("Final Answer: 1204", "1204", "count", 1.0, "final answer 变体"),
        ("答案：1204", "1204", "count", 1.0, "中文前缀"),
        ("Answer: 1204.", "1204", "count", 1.0, "句末标点"),
    ]
    failures = 0
    for solution, gold, answer_type, expected, note in cases:
        result = compute_score(
            data_source=f"lc_{answer_type}",
            solution_str=solution,
            ground_truth=gold,
            extra_info={"answer_type": answer_type, "question": "q"},
        )
        ok = abs(result["score"] - expected) < 1e-6
        failures += 0 if ok else 1
        print(f"{'OK ' if ok else 'BAD'} score={result['score']} em={result['em']} f1={result['f1']:.2f} [{note}] {solution!r}")
    citation_cases = [
        ("Citations: [2]\nAnswer: Lyon", {"citation_doc_ids": [2]}, 1.0, "gold citation"),
        ("Citations: [2, 3]\nAnswer: Lyon", {"citation_doc_ids": [2]}, 2 / 3, "extra citation precision"),
        ("Citations: [99]\nAnswer: Lyon", {"citation_doc_ids": [2]}, 0.0, "out-of-range citation cannot score"),
        ("Citations: [2] and maybe 3\nAnswer: Lyon", {"citation_doc_ids": [2]}, 0.0, "citation syntax is strict"),
        ("Answer: Lyon", {"citation_doc_ids": [2]}, 0.0, "required citation cannot be skipped"),
    ]
    for solution, evidence, expected, note in citation_cases:
        result = compute_score(
            data_source="lc_multidoc_qa",
            solution_str=solution,
            ground_truth="Lyon",
            extra_info={"answer_type": "short_text", "question": "Where?", "n_docs": 3,
                        "citation_required": 1, "evidence": json.dumps(evidence)},
        )
        ok = abs(result["score"] - expected) < 1e-6
        failures += 0 if ok else 1
        print(f"{'OK ' if ok else 'BAD'} score={result['score']:.4f} citation_f1={result['citation_f1']:.3f} [{note}]")
    print(f"self-test: {len(cases) + len(citation_cases) - failures}/{len(cases) + len(citation_cases)} passed")
    raise SystemExit(1 if failures else 0)

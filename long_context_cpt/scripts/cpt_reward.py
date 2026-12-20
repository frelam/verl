#!/usr/bin/env python3
"""Verification and reward helpers for long-context CPT data.

Two roles:
  * data filtering in 20_build_cpt_data.py: verify math/logic final answers
    when a gold answer is provided, and structurally validate agentic
    trajectories (tool call / observation pairing, turn counts, resolved flag);
  * reward/offline scoring with the same compute_score signature used by verl
    RL reward functions, so these verifiers can be reused for later evaluation
    or RL without changing the data contract.

The reward is deterministic and stdlib-only.  It never rewards reasoning length
or verbosity: only the final answer is parsed and compared.
"""

from __future__ import annotations

import json
import re
import string
from fractions import Fraction
from typing import Any

ANSWER_LINE = re.compile(
    r"^\s*\**\s*(?:the\s+)?(?:final\s+)?(?:answer|答案)\s*\**\s*[:：]\s*(.+?)\s*\**\s*$",
    re.IGNORECASE,
)
BOXED_PREFIX = r"\boxed{"
CHOICE = re.compile(r"^\(?([A-Za-z])\)?$")


# ---------------------------------------------------------------- answer extraction
def _extract_boxed(text: str) -> str | None:
    start = text.rfind(BOXED_PREFIX)
    while start != -1:
        depth = 0
        for index in range(start + len(BOXED_PREFIX) - 1, len(text)):
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start + len(BOXED_PREFIX) : index].strip()
                    if candidate:
                        return candidate
                    break
        start = text.rfind(BOXED_PREFIX, 0, start)
    return None


def extract_final_answer(solution: str, *, allow_direct: bool = False) -> str | None:
    """Extract the declared final answer.

    Priority: last non-empty line matching Answer:/Final Answer:/答案：, then
    the last \\boxed{...} expression.  Direct short single-line answers are
    accepted only when allow_direct=True.
    """
    if not solution:
        return None
    lines = [line for line in solution.splitlines() if line.strip()]
    if not lines:
        return None
    match = ANSWER_LINE.match(lines[-1])
    if match:
        candidate = match.group(1).strip()
        if candidate:
            return candidate
    boxed = _extract_boxed(solution)
    if boxed:
        return boxed
    if allow_direct and len(lines) == 1 and len(lines[0].strip()) <= 200:
        return lines[0].strip()
    return None


# ---------------------------------------------------------------- normalisation
def _strip_wrappers(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^\$+|\$+$", "", text).strip()
    text = re.sub(r"^\*+|\*+$", "", text).strip()
    text = text.strip("`")
    return text.strip()


def _parse_math_number(text: str) -> Fraction | None:
    cleaned = _strip_wrappers(text)
    if not cleaned:
        return None
    percent = cleaned.endswith("%")
    if percent:
        cleaned = cleaned[:-1].strip()
    cleaned = cleaned.replace("\\,", "").replace("\\!", "").replace(" ", "")
    cleaned = cleaned.replace("\\left", "").replace("\\right", "")
    cleaned = re.sub(r"^(?:\$+)|(?:\$+)$", "", cleaned)
    frac = re.fullmatch(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", cleaned)
    if frac:
        numerator = _parse_math_number(frac.group(1))
        denominator = _parse_math_number(frac.group(2))
        if numerator is None or denominator in (None, 0):
            return None
        value = numerator / denominator
        return value / 100 if percent else value
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", cleaned):
        cleaned = cleaned.replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\d+\s*/\s*\d+|\.\d+)", cleaned.replace(" ", "")):
        return None
    try:
        value = Fraction(cleaned.replace(" ", ""))
    except (ValueError, ZeroDivisionError):
        return None
    return value / 100 if percent else value


def _normalize_text(text: str) -> str:
    text = _strip_wrappers(text).lower()
    text = text.replace("。", " ").replace("，", " ").replace("；", " ").replace("：", " ")
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    tokens = [token for token in text.split() if token not in {"a", "an", "the"}]
    return " ".join(tokens)


def _normalize_yesno(text: str) -> str:
    cleaned = _strip_wrappers(text).lower().strip("!?。！？，, ")
    if cleaned in {"yes", "true", "y", "是", "正确", "对"}:
        return "yes"
    if cleaned in {"no", "false", "n", "否", "错误", "错", "不正确"}:
        return "no"
    return cleaned


def normalize_choice(text: str) -> str | None:
    match = CHOICE.fullmatch(_strip_wrappers(text).strip("()"))
    return match.group(1).upper() if match else None


def answers_equal(pred: str, gold: str, answer_type: str = "auto") -> bool:
    kind = (answer_type or "auto").lower()
    if kind in {"number", "numeric", "integer", "float"}:
        pred_num, gold_num = _parse_math_number(pred), _parse_math_number(gold)
        if pred_num is not None and gold_num is not None:
            return pred_num == gold_num
        return _normalize_text(pred) == _normalize_text(gold)
    if kind in {"choice", "mcq"}:
        pred_choice, gold_choice = normalize_choice(pred), normalize_choice(gold)
        if pred_choice is not None and gold_choice is not None:
            return pred_choice == gold_choice
        return _normalize_text(pred) == _normalize_text(gold)
    if kind in {"yesno", "bool", "boolean"}:
        return _normalize_yesno(pred) == _normalize_yesno(gold)
    if kind in {"short_text", "text", "exact"}:
        return _normalize_text(pred) == _normalize_text(gold)
    # auto: numeric equivalence first, then strict normalised text.
    pred_num, gold_num = _parse_math_number(pred), _parse_math_number(gold)
    if pred_num is not None and gold_num is not None:
        return pred_num == gold_num
    pred_choice, gold_choice = normalize_choice(pred), normalize_choice(gold)
    if pred_choice is not None and gold_choice is not None and kind == "auto":
        return pred_choice == gold_choice
    return _normalize_text(pred) == _normalize_text(gold)


def verify_answer(solution: str, gold: str, answer_type: str = "auto") -> bool:
    if gold is None:
        return False
    pred = extract_final_answer(solution or "", allow_direct=answer_type in {"choice", "yesno"})
    if pred is None:
        return False
    return answers_equal(pred, str(gold), answer_type)


# ---------------------------------------------------------------- verl-compatible reward
def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Deterministic score compatible with verl reward.custom_reward_function."""
    try:
        info = dict(extra_info) if extra_info else {}
    except (TypeError, ValueError):
        info = {}
    answer_type = str(info.get("answer_type") or "auto")
    gold = "" if ground_truth is None else str(ground_truth)
    pred = extract_final_answer(solution_str or "", allow_direct=answer_type in {"choice", "yesno"})
    if pred is None:
        return {
            "score": 0.0,
            "acc": 0.0,
            "em": 0.0,
            "format_ok": 0.0,
            "answer_type": answer_type,
            "pred_chars": 0.0,
            "reason": "missing_final_answer",
        }
    em = 1.0 if answers_equal(pred, gold, answer_type) else 0.0
    return {
        "score": em,
        "acc": em,
        "em": em,
        "format_ok": 1.0,
        "answer_type": answer_type,
        "pred_chars": float(len(pred)),
        "reason": "ok" if em else "answer_mismatch",
    }


# ---------------------------------------------------------------- agentic validation
ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


def validate_trajectory(
    messages: Any,
    tools: Any = None,
    *,
    min_assistant_turns: int = 1,
    max_assistant_turns: int = 25,
    min_tool_calls: int = 1,
    require_resolved: bool = False,
    resolved: Any = None,
    drop_error_tool_response: bool = True,
    record: dict[str, Any] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Validate an agentic trajectory's structure and tool call / observation links."""
    errors: list[str] = []
    assistant_turns = 0
    tool_calls = 0
    tool_messages = 0
    pending_ids: set[str] = set()
    pending_anonymous = 0

    if not isinstance(messages, list) or not messages:
        return False, {
            "valid": False,
            "errors": ["messages must be a non-empty list"],
            "assistant_turns": 0,
            "tool_calls": 0,
            "tool_messages": 0,
        }

    if drop_error_tool_response and isinstance(record, dict) and record.get("error_tool_response"):
        errors.append("record marked error_tool_response")

    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in ALLOWED_ROLES:
            errors.append(f"messages[{index}] has unsupported role or shape")
            continue
        role = message["role"]
        if drop_error_tool_response and message.get("error_tool_response"):
            errors.append(f"messages[{index}] marked error_tool_response")
        content = message.get("content")
        if role != "assistant" and content is not None and not isinstance(content, str):
            errors.append(f"messages[{index}].content must be a string or null")

        if role == "assistant":
            assistant_turns += 1
            calls = message.get("tool_calls")
            if calls is None:
                continue
            if not isinstance(calls, list):
                errors.append(f"messages[{index}].tool_calls must be a list")
                continue
            for call_index, call in enumerate(calls):
                tool_calls += 1
                where = f"messages[{index}].tool_calls[{call_index}]"
                if not isinstance(call, dict):
                    errors.append(f"{where} must be an object")
                    continue
                function = call.get("function") if isinstance(call.get("function"), dict) else call
                name = function.get("name") if isinstance(function, dict) else None
                if not name or not isinstance(name, str):
                    errors.append(f"{where} is missing function name")
                arguments = function.get("arguments") if isinstance(function, dict) else None
                if isinstance(arguments, str):
                    try:
                        json.loads(arguments)
                    except json.JSONDecodeError:
                        errors.append(f"{where} has non-JSON arguments")
                call_id = call.get("id")
                if call_id is not None and str(call_id):
                    pending_ids.add(str(call_id))
                else:
                    pending_anonymous += 1
        elif role == "tool":
            tool_messages += 1
            if content is None or (isinstance(content, str) and not content.strip()):
                errors.append(f"messages[{index}] has empty tool observation")
            call_ids: list[str] = []
            if message.get("tool_call_id") is not None and str(message.get("tool_call_id")):
                call_ids.append(str(message["tool_call_id"]))
            if isinstance(message.get("tool_call_ids"), list):
                call_ids.extend(str(value) for value in message["tool_call_ids"] if value)
            if call_ids:
                for call_id in call_ids:
                    if call_id in pending_ids:
                        pending_ids.discard(call_id)
                    else:
                        errors.append(f"messages[{index}] has unmatched tool_call_id={call_id!r}")
            elif pending_anonymous > 0:
                pending_anonymous -= 1
            elif pending_ids:
                errors.append(f"messages[{index}] tool message is missing tool_call_id")
            else:
                errors.append(f"messages[{index}] has tool message without a preceding tool call")

    if pending_ids or pending_anonymous:
        errors.append("tool calls without matching tool observations")
    if assistant_turns < min_assistant_turns:
        errors.append(f"assistant_turns={assistant_turns} < {min_assistant_turns}")
    if assistant_turns > max_assistant_turns:
        errors.append(f"assistant_turns={assistant_turns} > {max_assistant_turns}")
    if tool_calls < min_tool_calls:
        errors.append(f"tool_calls={tool_calls} < {min_tool_calls}")
    if tool_messages < min_tool_calls:
        errors.append(f"tool_messages={tool_messages} < {min_tool_calls}")
    if require_resolved and resolved is not True:
        errors.append("trajectory is not resolved/verified")

    diagnostics = {
        "valid": not errors,
        "errors": errors,
        "assistant_turns": assistant_turns,
        "tool_calls": tool_calls,
        "tool_messages": tool_messages,
        "has_tools": bool(tools),
    }
    return not errors, diagnostics


def trajectory_reward(record: dict[str, Any], **criteria: Any) -> dict[str, Any]:
    """Structural reward (1.0/0.0) for an agentic trajectory record."""
    ok, diagnostics = validate_trajectory(
        record.get("messages"),
        record.get("tools"),
        resolved=record.get("resolved"),
        record=record,
        **criteria,
    )
    return {"score": 1.0 if ok else 0.0, **diagnostics}


if __name__ == "__main__":  # manual self-test: python scripts/cpt_reward.py
    cases = [
        ("Answer: 42", "42", "number", 1.0, "plain number"),
        ("work\nAnswer: 1,024.0", "1024", "number", 1.0, "thousands + decimal"),
        (r"We get $\frac{1}{2}$." + "\nAnswer: 0.5", "1/2", "number", 1.0, "fraction equality"),
        (r"Therefore \boxed{3/4}", "0.75", "auto", 1.0, "boxed fraction"),
        ("Answer: (B)", "b", "choice", 1.0, "choice letter"),
        ("Answer: 是", "yes", "yesno", 1.0, "Chinese yes"),
        ("Answer: 43", "42", "number", 0.0, "wrong number"),
        ("no marker 42", "42", "number", 0.0, "missing declarative answer"),
        ("Answer: 42\ntrailing", "42", "number", 0.0, "answer not last line"),
    ]
    failures = 0
    for solution, gold, answer_type, expected, note in cases:
        result = compute_score("cpt_eval", solution, gold, {"answer_type": answer_type})
        ok = abs(result["score"] - expected) < 1e-9
        failures += 0 if ok else 1
        print(f"{'OK ' if ok else 'BAD'} score={result['score']} [{note}] {solution!r}")

    good_messages = [
        {"role": "user", "content": "fix bug"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\": \"ls\"}"}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "file.py"},
        {"role": "assistant", "content": "Answer: done"},
    ]
    ok, diag = validate_trajectory(good_messages)
    failures += 0 if ok else 1
    print(f"{'OK ' if ok else 'BAD'} valid trajectory {diag}")

    bad_messages = good_messages[:2]  # tool call without observation
    ok, diag = validate_trajectory(bad_messages)
    failures += 0 if not ok else 1
    print(f"{'OK ' if not ok else 'BAD'} unmatched tool call rejected: {diag['errors']}")
    print(f"self-test: {len(cases) + 2 - failures}/{len(cases) + 2} passed")
    raise SystemExit(1 if failures else 0)

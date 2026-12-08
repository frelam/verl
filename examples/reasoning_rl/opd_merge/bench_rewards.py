"""Benchmark graders for the capability-tracking validation sets.

HumanEval is call-based (``def check(candidate)``), which ``prime_code.compute_score`` cannot
score (it indexes ``inputs``/``outputs`` directly), so the solution + test file + ``check(entry)``
is executed in a throwaway subprocess with a hard timeout. BFCL single-turn is scored by
comparing the generated call against the dataset's ``ground_truth`` call string (name equality +
loose argument equality), which is a trend metric rather than the official AST score.

Both return a plain float so ``reward_mixed`` can hand them straight to the reward manager.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile

_PY = sys.executable or "python3"
_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.S)


def _extract_python(text: str) -> str:
    blocks = _FENCE.findall(text or "")
    if blocks:
        return max(blocks, key=len)
    return text or ""


def humaneval_score(solution_str: str, ground_truth: str, timeout: int = 10) -> float:
    """1.0 when ``check(entry_point)`` passes every assert, else 0.0."""
    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
        entry = gt["entry_point"]
        test_code = gt["test"]
    except Exception:
        return 0.0
    code = _extract_python(solution_str)
    if not code.strip():
        return 0.0
    script = (
        "import sys, math, itertools, collections, re, json, string, bisect, heapq, functools\n"
        f"{code}\n\n{test_code}\n\ncheck({entry})\n"
    )
    fd, path = tempfile.mkstemp(suffix=".py")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(script)
        proc = subprocess.run([_PY, "-I", path], timeout=timeout,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return 1.0 if proc.returncode == 0 else 0.0
    except Exception:
        return 0.0
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


_CALL = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*\((.*)\)\s*$", re.S)


def _literal(v):
    """Best-effort literal for one call-string argument: list/dict/bool/number, else the string.

    BFCL ground truths are call strings, so ``coordinates=[90.00, 0.00]`` is a *list* argument and
    ``adjust_for_inflation=true`` a bool. Leaving them as raw strings made every list/bool-valued
    call a false negative (model emits ``[90.0, 0.0]``, gt kept ``'[90.00, 0.00]'``).
    """
    s = str(v).strip().strip("'\" ")
    if not s:
        return s
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(s)
        except Exception:
            pass
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        return float(s)
    except Exception:
        return s


def _split_args(argstr: str) -> dict:
    """Parse ``a=1, b='x', c=[1,2]`` into a dict (best effort, no nested-call support)."""
    out, depth, cur, key = {}, 0, "", None
    for ch in argstr:
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth -= 1
        if ch == "," and depth == 0:
            if key is not None:
                out[key] = _literal(cur)
            key, cur = None, ""
            continue
        if ch == "=" and depth == 0 and key is None:
            key, cur = cur.strip(), ""
            continue
        cur += ch
    if key is not None:
        out[key] = _literal(cur)
    return out


def _parse_expected(gt: str) -> tuple[str, dict]:
    s = str(gt).strip()
    # BFCL stores a python list of call strings
    try:
        parsed = json.loads(s.replace("'", '"')) if s.startswith("[") else None
    except Exception:
        parsed = None
    if isinstance(parsed, list) and parsed:
        s = str(parsed[0])
    s = s.strip("[]'\" ")
    m = _CALL.match(s)
    if not m:
        return "", {}
    return m.group(1), _split_args(m.group(2))


def _loose_eq(a, b) -> bool:
    # numeric first: covers '42' vs 42.0 and '90.00' vs '90.0'
    try:
        fa, fb = float(str(a).strip().strip("'\" ")), float(str(b).strip().strip("'\" "))
        return abs(fa - fb) <= max(1e-3, 1e-3 * max(abs(fa), abs(fb)))
    except Exception:
        pass
    la, lb = _literal(a), _literal(b)
    if isinstance(la, (list, tuple)) and isinstance(lb, (list, tuple)):
        return len(la) == len(lb) and all(_loose_eq(x, y) for x, y in zip(la, lb))
    if isinstance(la, dict) and isinstance(lb, dict):
        return set(la) == set(lb) and all(_loose_eq(la[k], lb[k]) for k in la)
    if isinstance(la, bool) or isinstance(lb, bool):
        return bool(la) == bool(lb)
    if isinstance(la, (int, float)) and isinstance(lb, (int, float)):
        return abs(la - lb) <= max(1e-3, 1e-3 * max(abs(la), abs(lb)))
    sa, sb = str(a).strip().strip("'\" "), str(b).strip().strip("'\" ")
    return re.sub(r"\s+", "", sa).lower() == re.sub(r"\s+", "", sb).lower()


def _json_objects(text: str):
    """Yield every balanced-brace JSON object in ``text`` (handles nested arguments)."""
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth, j = 1, i + 1
        while j < n and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            blob = text[i:j]
            try:
                obj = json.loads(blob)
            except Exception:
                obj = None
            if isinstance(obj, dict):
                yield obj
            i = j
        else:
            break


def bfcl_score(solution_str: str, ground_truth: str) -> float:
    """1.0 when the emitted call matches the expected function name and every argument.

    ``ground_truth == "NO_CALL"`` marks a BFCL irrelevance case: the provided schema does not
    fit the request, so the correct behaviour is to emit no call at all.
    """
    s = str(ground_truth or "").strip()
    if s in ("NO_CALL", "[]", ""):
        return 0.0 if any("name" in o for o in _json_objects(solution_str or "")) else 1.0
    exp_name, exp_args = _parse_expected(ground_truth)
    if not exp_name:
        return 0.0
    for call in _json_objects(solution_str or ""):
        if "name" not in call:
            continue
        name = str(call.get("name", "")).strip()
        args = call.get("arguments") or call.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                continue
        if not isinstance(args, dict):
            continue
        if name.split(".")[-1] != exp_name.split(".")[-1]:
            continue
        if set(args) != set(exp_args):
            continue
        if all(_loose_eq(v, args[k]) for k, v in exp_args.items()):
            return 1.0
    return 0.0

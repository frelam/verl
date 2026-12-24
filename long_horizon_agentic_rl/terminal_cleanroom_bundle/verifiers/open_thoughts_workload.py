#!/usr/bin/env python3
"""Trusted verifier for converted OpenThoughts Harbor-style tasks.

The task graph was replayed into a clean container; the converted contract's
``workload`` writes the task's trusted test payload into that container and runs
``/tests/test.sh``. The wrapper prints two marker lines on stdout:

    __OPEN_THOUGHTS_REWARD__=<value from /logs/verifier/reward.txt>
    __OPEN_THOUGHTS_RC__=<shell exit code of test.sh>

This verifier reads only the bounded workload result from ``context.json`` and
returns the narrow verifier JSON schema. Missing reward output or malformed
values are ordinary unresolved episodes (0.0), never a forged pass.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

_REWARD_MARKER = "__OPEN_THOUGHTS_REWARD__="
_RC_MARKER = "__OPEN_THOUGHTS_RC__="


def _parse_markers(stdout: str) -> tuple[float | None, int | None, bool]:
    """Parse only the wrapper's own marker section.

    The wrapper prints the reward marker, then the rc marker, then up to 2 KiB of the
    test log. The log contains agent-influenced output, so parsing must stop at the
    first rc marker: nothing after it (the log) may override the wrapper's verdict,
    and the first reward marker wins instead of the last.
    """
    reward: float | None = None
    rc: int | None = None
    reward_seen = False
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith(_REWARD_MARKER):
            if not reward_seen:
                reward_seen = True
                raw = line[len(_REWARD_MARKER) :].strip()
                try:
                    reward = float(raw)
                except ValueError:
                    reward = None
        elif line.startswith(_RC_MARKER):
            try:
                rc = int(line[len(_RC_MARKER) :].strip())
            except ValueError:
                rc = None
            break
    return reward, rc, reward_seen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="/artifacts")
    parser.add_argument("--context", required=True)
    args = parser.parse_args()

    try:
        with open(args.context, "r", encoding="utf-8") as handle:
            context = json.load(handle)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"resolved": 0, "detail": f"invalid context: {exc}", "checks": []}))
        return 0

    workload = context.get("workload") or {}
    if not isinstance(workload, dict):
        print(json.dumps({"resolved": 0, "detail": "missing workload result", "checks": []}))
        return 0

    stdout = workload.get("stdout") or ""
    if not isinstance(stdout, str):
        stdout = ""
    reward, rc, reward_seen = _parse_markers(stdout)
    timed_out = bool(workload.get("timed_out"))
    truncated = bool(workload.get("truncated"))
    exit_code = workload.get("exit_code")

    detail = ""
    checks = [
        {"name": "workload_completed", "ok": not timed_out and exit_code is not None},
        {"name": "reward_file_reported", "ok": reward_seen},
    ]
    if timed_out:
        resolved = 0.0
        detail = f"workload timed out; rc={rc}"
    elif not reward_seen:
        resolved = 0.0
        tail = (workload.get("stderr") or "")[-500:]
        detail = f"reward file missing (test.sh exit={exit_code}, marker_rc={rc}) {tail}".strip()
    elif reward is None or not math.isfinite(reward) or reward < 0.0 or reward > 1.0:
        resolved = 0.0
        detail = f"invalid reward value; exit={exit_code} marker_rc={rc}"
    else:
        resolved = float(reward)
        detail = f"reward={resolved:g} test_rc={rc} workload_exit={exit_code}"
        if truncated:
            detail += " (output truncated)"

    print(
        json.dumps(
            {
                "resolved": resolved,
                "detail": detail[:1000],
                "checks": checks,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

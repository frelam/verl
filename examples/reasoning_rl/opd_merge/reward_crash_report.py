#!/usr/bin/env python3
"""Aggregate the reward-worker verifier-health counters.

Every reward worker writes ``logs/reward_crash/reward_crash_<pid>.json`` (see
``_reward_health`` in ``verl/examples/reasoning_rl/reward/compute_score.py``). This script merges
those files so a verifier bug shows up as a number instead of a lost answer.

    python3 opd_merge/reward_crash_report.py            # pretty table
    python3 opd_merge/reward_crash_report.py --json     # machine readable
    python3 opd_merge/reward_crash_report.py --csv logs/reward_health.csv   # append a row

Exit code 1 when any *crash* (not format) event exists, so a cron can alert on it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(os.path.dirname(HERE), "logs", "reward_crash")


def load(directory: str) -> tuple[dict[str, int], dict[str, float], list[dict]]:
    counts: dict[str, int] = {}
    first: dict[str, float] = {}
    files = []
    for path in sorted(glob.glob(os.path.join(directory, "reward_crash_*.json"))):
        try:
            with open(path) as fh:
                blob = json.load(fh)
        except Exception:
            continue
        pid = blob.get("pid")
        files.append({"path": path, "pid": pid, "updated": blob.get("updated"),
                      "alive": bool(pid) and os.path.exists(f"/proc/{pid}")})
        for key, val in (blob.get("counts") or {}).items():
            counts[key] = max(counts.get(key, 0), 0) + int(val)
        for key, val in (blob.get("first_seen") or {}).items():
            first[key] = min(first.get(key, val), val)
    return counts, first, files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.environ.get("VERL_CRASH_LOG_DIR", DEFAULT_DIR))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--csv", default=None, help="append one summary row to this CSV")
    args = ap.parse_args()

    counts, first, files = load(args.dir)
    total = sum(counts.values())
    crash_total = sum(v for k, v in counts.items() if k.startswith("crash:"))
    if args.json:
        print(json.dumps({"dir": args.dir, "updated": time.time(), "counts": counts,
                          "first_seen": first, "files": files}, indent=1))
    else:
        print(f"reward-health  dir={args.dir}  workers={len(files)}  events={total}")
        if not counts:
            print("  (no events yet — the counters only appear after the patched module is loaded)")
        for key in sorted(counts):
            age = (time.time() - first[key]) / 60 if key in first else 0.0
            print(f"  {key:24s} {counts[key]:6d}   first seen {age:6.1f} min ago")
        for f in files:
            state = "alive" if f["alive"] else "exited"
            print(f"  worker pid={f['pid']:<8} {state}  last update "
                  f"{time.strftime('%H:%M:%S', time.localtime(f['updated'] or 0))}")
    if args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a") as fh:
            if new:
                fh.write("ts,key,count\n")
            for key in sorted(counts):
                fh.write(f"{int(time.time())},{key},{counts[key]}\n")
    return 1 if crash_total else 0


if __name__ == "__main__":
    raise SystemExit(main())

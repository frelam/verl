"""Build the small capability-tracking validation sets for exp2.

  data/opd_merge_c/val_code.parquet  -- 40 code rows moved OUT of training (stdin/stdout style,
                                        deepcoder / apps / codecontests, graded by prime_code
                                        exactly like the training rows)
  data/opd_merge_c/val_tool.parquet  -- 24 agentic/tool rows moved OUT of training
                                        (same env, same tools, same reward as training)

Held-out instead of external benchmarks for two reasons: (a) the reward path is the one the
run already uses (prime_code standard-input mode; env reward for tool rows), so the metric is
comparable over steps with no harness work; (b) HumanEval/MBPP are call-based (`fn_name` +
`inputs`/`outputs`), which prime_code.compute_score does not score (it indexes inputs/outputs
directly), so they would need a separate grader.

    python opd_merge/build_val_code_tool.py
"""
from __future__ import annotations

import glob
import json
import os

import pandas as pd

ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"
OUT = f"{ROOT}/data/opd_merge_c"
N_CODE = 40
N_TOOL = 24
CODE_SOURCES = ("deepcoder", "apps", "codecontests")
TOOL_SOURCES = ("toolace", "hammer", "apigen", "procedural_mt", "multihop_local")


def pick_round_robin(df: pd.DataFrame, sources: tuple[str, ...], n: int) -> list[pd.Series]:
    by_src: dict[str, list[pd.Series]] = {}
    for _, r in df.iterrows():
        src = str(r["extra_info"].get("source", ""))
        if src in sources:
            by_src.setdefault(src, []).append(r)
    picked, i = [], 0
    while len(picked) < n and any(len(v) > i for v in by_src.values()):
        for src in sources:
            if len(picked) >= n:
                break
            items = by_src.get(src, [])
            if len(items) > i:
                picked.append(items[i])
        i += 1
    return picked


def held_out(df: pd.DataFrame, rows: list[pd.Series], tag: str) -> list[dict]:
    out, ids = [], []
    for r in rows:
        row = dict(r)
        row["prompt"] = list(r["prompt"]) if not isinstance(r["prompt"], str) else r["prompt"]
        ei = dict(r["extra_info"])
        ei["split"] = "val"
        ei["held_out"] = tag
        row["extra_info"] = ei
        if tag == "code":
            # distinct val-core key; reward_mixed still routes on the "reason" prefix and
            # the real grader is chosen from extra_info.orig_data_source ("code_...").
            row["data_source"] = "reason_code"
        out.append(row)
        ids.append(str(ei.get("task_id", "")))
    return out, ids


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    frames = [pd.read_parquet(p) for p in sorted(glob.glob(f"{ROOT}/data/opd_merge_c/shard/part-*.parquet"))]
    df = pd.concat(frames, ignore_index=True)

    code_rows = pick_round_robin(df[df["data_source"] == "reason"], CODE_SOURCES, N_CODE)
    code, code_ids = held_out(df, code_rows, "code")
    pd.DataFrame(code).to_parquet(f"{OUT}/val_code.parquet", index=False)
    print(f"val_code.parquet: {len(code)} held-out rows",
          pd.Series([r['extra_info']['source'] for r in code]).value_counts().to_dict())

    tool_rows = pick_round_robin(df[df["data_source"] == "tool"], TOOL_SOURCES, N_TOOL)
    tool, tool_ids = held_out(df, tool_rows, "tool")
    pd.DataFrame(tool).to_parquet(f"{OUT}/val_tool.parquet", index=False)
    print(f"val_tool.parquet: {len(tool)} held-out rows",
          pd.Series([r['extra_info']['source'] for r in tool]).value_counts().to_dict())

    with open(f"{OUT}/val_holdout_taskids.json", "w") as fh:
        json.dump({"code": code_ids, "tool": tool_ids}, fh, indent=2)
    print(f"held-out task_ids saved to {OUT}/val_holdout_taskids.json "
          f"({len(code_ids)} code, {len(tool_ids)} tool) — the next train build must drop them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

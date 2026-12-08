#!/usr/bin/env python3
"""Option-B mixed RL set: dedup union of the tool pools (v6 priority, then v5)
plus a 3:1 random slice of the stage-6 reasoning pool.

Differs from build_mix.py in two ways:
  * tool side is a DEDUPED UNION over several rounds (key = extra_info.task_id,
    first occurrence wins, so v6_stage6 beats v5),
  * output goes to its own directory so a running job reading
    data/opd_merge/train.parquet is never disturbed.
"""
import argparse, json
import numpy as np
import pandas as pd

REASONING = "/opt/huawei/dataset/lhy/reasoning_RL/data/reasoning_rl/final_halluc_stage6/train.parquet"
TOOL_POOLS = [
    "/opt/huawei/dataset/lhy/tool_rl/verl/agentic_rl_data/data/verl_v6_stage6/train.parquet",
    "/opt/huawei/dataset/lhy/tool_rl/verl/agentic_rl_data/data/verl_v5/train.parquet",
]


def as_obj(x):
    return x.tolist() if isinstance(x, np.ndarray) else x


def load_tools(paths):
    frames = []
    for p in paths:
        d = pd.read_parquet(p)
        d["_src"] = p
        frames.append(d)
        print(f"  read {len(d):>6d} rows from {p.split('/')[-2]}")
    tool = pd.concat(frames, ignore_index=True)
    tool["_tid"] = tool["extra_info"].apply(lambda x: (x or {}).get("task_id"))
    before = len(tool)
    tool = tool.drop_duplicates(subset=["_tid"], keep="first").reset_index(drop=True)
    print(f"  tool dedupe: {before} -> {len(tool)} unique task_id")
    return tool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason-per-tool", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_b")
    ap.add_argument("--tool-pools", nargs="*", default=TOOL_POOLS)
    args = ap.parse_args()

    tool = load_tools(args.tool_pools)
    reason = pd.read_parquet(REASONING)
    rng = np.random.default_rng(args.seed)

    n_reason = min(len(reason), int(round(len(tool) * args.reason_per_tool)))
    keep = np.sort(rng.choice(len(reason), size=n_reason, replace=False))
    print(f"  reason: {len(reason)} available -> sampling {n_reason}")

    rows = []
    pool_stats = {}
    for _, r in tool.iterrows():
        ei = dict(r["extra_info"]) if r["extra_info"] is not None else {}
        ei.pop("_tid", None)
        ei["orig_data_source"] = r["data_source"]
        pool_stats[r["_tid"]] = r["_src"].split("/")[-2]
        rows.append({
            "data_source": "tool",
            "prompt": as_obj(r["prompt"]),
            "ability": "agentic",
            "tools": as_obj(r["tools"]),
            "reward_model": dict(r["reward_model"]),
            "extra_info": ei,
        })
    for i in keep:
        r = reason.iloc[int(i)]
        ei = dict(r["extra_info"]) if r["extra_info"] is not None else {}
        ei["orig_data_source"] = r["data_source"]
        rows.append({
            "data_source": "reason",
            "prompt": as_obj(r["prompt"]),
            "ability": r["ability"],
            "tools": [],
            "reward_model": dict(r["reward_model"]),
            "extra_info": ei,
        })

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    import os
    os.makedirs(args.out_dir, exist_ok=True)
    out = f"{args.out_dir}/train.parquet"
    out_val = f"{args.out_dir}/val.parquet"

    # NOTE: write through pandas like the reference mix (data/opd_merge/train.parquet) does.
    # Do NOT build the table with an explicit pyarrow schema here: a schema-forced struct with
    # many all-null nested children produces a parquet file that pyarrow itself cannot read back
    # ("ArrowNotImplementedError: Nested data conversions not implemented for chunked array
    # outputs"), which is exactly how datasets.load_dataset fails inside verl.
    df.to_parquet(out, row_group_size=len(df))
    val = df.groupby("data_source", group_keys=False).head(4).reset_index(drop=True)
    val.to_parquet(out_val, row_group_size=len(val))
    with open(f"{args.out_dir}/tool_pool_of_task.json", "w") as fh:
        json.dump(pool_stats, fh)

    stats = {
        "out": out, "rows": len(df),
        "tool": int((df.data_source == "tool").sum()),
        "reason": int((df.data_source == "reason").sum()),
        "tool_pool_mix": {p: sum(1 for v in pool_stats.values() if v == p) for p in set(pool_stats.values())},
        "steps_per_epoch_bs256": (len(df) + 255) // 256,
        "steps_per_epoch_bs1024": (len(df) + 1023) // 1024,
        "val_rows": len(val),
    }
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

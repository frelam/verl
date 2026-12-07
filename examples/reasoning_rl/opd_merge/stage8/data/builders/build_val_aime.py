"""Build a small validation parquet for the mixed-RL runs: AIME24 + AIME25.

Rows are shaped exactly like the `reason` rows of data/opd_merge_b/train.parquet
(schema copied from that file), so the training loop, the agentic loop and
reward_mixed.py consume them without special-casing:

    data_source            "reason_aime24" / "reason_aime25"   <- routing key,
                            distinct so _validate() reports per-set val-core
                            metrics; reward_mixed accepts any "reason*" key
    prompt                 [{"role": "user", "content": <problem> + boxed instr}]
    ability                "math"
    tools                  []                                  <- single turn
    reward_model           {"style": "rule", "ground_truth": "<answer>"}
    extra_info.orig_data_source  "math_aime24" / "math_aime25" <- what the
                            four-domain dispatcher scores on (math prefix)

Usage: python opd_merge/build_val_aime.py [--out DIR]
"""
from __future__ import annotations

import argparse
import collections

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"
AIME_SRC = f"{ROOT}/data/reasoning_rl/val/aime_2024_2025.parquet"
TRAIN_REF = f"{ROOT}/data/opd_merge_b/train.parquet"
INSTRUCTION = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/data/opd_merge_b/val_aime.parquet")
    args = ap.parse_args()

    schema = pq.ParquetFile(TRAIN_REF).schema_arrow
    aime = pq.read_table(AIME_SRC)
    rows = []
    seen = collections.Counter()
    for rec in aime.to_pylist():
        year = int(rec["year"])
        tag = f"aime{str(year)[2:]}"
        seen[tag] += 1
        rows.append(
            {
                "data_source": f"reason_{tag}",
                "prompt": [{"role": "user", "content": str(rec["problem"]).strip() + INSTRUCTION}],
                "ability": "math",
                "tools": [],
                "reward_model": {"style": "rule", "ground_truth": str(rec["answer"]).strip()},
                "extra_info": {
                    "orig_data_source": f"math_{tag}",
                    "domain": "math",
                    "split": "val",
                    "source": "aime",
                    "index": int(rec["id"]) if str(rec["id"]).isdigit() else 0,
                    "task_id": f"{tag}-{rec['id']}",
                },
            }
        )

    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, args.out)
    print(f"wrote {args.out}: {table.num_rows} rows {dict(seen)}")
    print("columns:", table.schema.names)


if __name__ == "__main__":
    main()

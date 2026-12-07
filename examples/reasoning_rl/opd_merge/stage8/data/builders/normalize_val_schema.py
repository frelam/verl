#!/usr/bin/env python
"""Normalise the three validation parquets to one identical Arrow schema.

`datasets.concatenate_datasets` refuses to merge files whose `extra_info` structs differ.
val_aime was originally built from a much richer source schema (options, distractor_labels,
canonical_solution, ...), while val_humaneval / val_bfcl carry a small one, so the multi-file
`data.val_files=[a,b,c]` launch died in _read_files_and_tokenize.

We keep only the keys the runtime actually reads or that make the dumps debuggable, and give
every file the same struct type. reward dispatch needs `orig_data_source` (and optionally
`domain`); `bench_rewards` reads only reward_model.ground_truth.

Usage:  python opd_merge/normalize_val_schema.py data/opd_merge_c/val_{aime,humaneval,bfcl}.parquet
"""
from __future__ import annotations

import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

CANON: list[tuple[str, pa.DataType]] = [
    ("split", pa.string()),
    ("index", pa.int64()),
    ("task_id", pa.string()),
    ("benchmark", pa.string()),
    ("domain", pa.string()),
    ("source", pa.string()),
    ("subtask", pa.string()),
    ("difficulty", pa.string()),
    ("orig_data_source", pa.string()),
    ("prior_solve_rate", pa.float64()),
    ("pass_rate", pa.float64()),
    ("seed", pa.int64()),
]
STRUCT = pa.struct([pa.field(k, t) for k, t in CANON])


def _coerce(v, ty):
    if ty == pa.string():
        return "" if v is None else str(v)
    if ty == pa.int64():
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def rebuild(path: str, benchmark: str) -> pa.Table:
    t = pq.read_table(path)
    raws = t.column("extra_info").to_pylist()
    out = []
    for d in raws:
        d = d or {}
        row = {k: _coerce(d.get(k), ty) for k, ty in CANON}
        if not row["benchmark"]:
            row["benchmark"] = benchmark
        out.append(row)
    tbl = t.set_column(t.schema.get_field_index("extra_info"), pa.field("extra_info", STRUCT),
                       pa.array(out, type=STRUCT))
    # harmonise string widths: large_string vs string blocks concatenation too
    for i, f in enumerate(tbl.schema):
        if pa.types.is_large_string(f.type):
            tbl = tbl.set_column(i, pa.field(f.name, pa.string()), tbl.column(i).cast(pa.string()))
        elif pa.types.is_large_list(f.type):
            tbl = tbl.set_column(i, pa.field(f.name, f.type.value_type and pa.list_(f.type.value_type)),
                                 tbl.column(i).cast(pa.list_(f.type.value_type)))
    return tbl


def main(paths: list[str]) -> int:
    tables = []
    for p in paths:
        name = os.path.basename(p).replace("val_", "").replace(".parquet", "")
        t = rebuild(p, name)
        tmp = p + ".tmp"
        pq.write_table(t, tmp)
        os.replace(tmp, p)
        print(f"{p}: {t.num_rows} rows -> {t.schema.field('extra_info').type}")
        tables.append(t)
    # prove they align now
    from datasets import Dataset, concatenate_datasets

    ds = concatenate_datasets([Dataset(pa.table(t)) for t in tables])
    print(f"concatenate OK: {len(ds)} rows, keys={sorted(ds.column_names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""Add a small capability-focused increment to the stage8 mix (dataset D).

Rationale (from the s70 failure analysis): the dominant AIME failure is not missing knowledge but
(a) not converting the derived object into the answer the question asks for ("m+n", "mod 1000",
"m/n reduces to p/q"), and (b) geometry configurations that need a re-check. Both are cheap to
exercise with *moderate* competition problems, so this script adds ~2.6k such rows instead of
another bulk topic boost.

Output: data/opd_merge_d/shard/ — part-00..04 copied verbatim from opd_merge_c plus part-05 with the
new rows. Nothing in opd_merge_c is touched (the trainer may still be reading it).

    python3 opd_merge/build_capability_boost.py [--dry-run]
"""
from __future__ import annotations

import argparse
import collections
import copy
import glob
import json
import os
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_math_boost import (INSTRUCTION, _clean_numina_answer, norm_key,  # noqa: E402
                              prompt_text, topic_of)

ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"
SRC = f"{ROOT}/data/opd_merge_c/shard"
OUT = f"{ROOT}/data/opd_merge_d/shard"
NUMINA = sorted(glob.glob("/root/.hermes/cache/scratch/numina_hf/data/*.parquet"))
COMP_SRC = re.compile(r"^(amc_aime|aops_forum)$", re.I)
# proof / "for all" olympiad problems carry an integer answer but are not "compute the number"
PROOF = re.compile(r"\b(prove|show that|demonstrate|find all|determine all|for all|holds for|prove that)\b", re.I)
ASK = re.compile(r"\b(find|compute|calculate|what is|how many|determine|evaluate)\b", re.I)
# multiple-choice rows teach "pick a letter" more than "produce the number" — drop them
MCQ = re.compile(r"\\mathrm\{\s*\(A\)|\\textbf\{\s*\(A\)|\\text\{\s*\(A\)")

# "answer the thing the question asked for": composite answers the model must assemble itself
FORM = re.compile(
    r"m\s*\+\s*n|m\s*\+\s*n\s*\+\s*p|a\s*\+\s*b|p\s*\+\s*q"
    r"|relatively prime|square of (?:any |a )?prime|mod(?:ulo)?\s*1000"
    r"|remainder|written (?:in|as)\s+the\s+form|in\s+the\s+form\s+\$?\\?frac",
    re.I,
)
CAP_FORM, CAP_GEO = 1400, 1200


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(f"{SRC}/part-*.parquet"))
    tabs = [pq.read_table(p) for p in files]
    # the shards do not share one schema: the newest one carries an extra ``topic`` field, so pick
    # the richest schema as the target and copy every shard untouched.
    schema = max((t.schema for t in tabs), key=lambda s: len(s.field("extra_info").type))
    c_rows = [r for t in tabs for r in t.to_pylist()]
    print(f"existing C rows: {len(c_rows)} across {len(tabs)} shards")
    seen = {norm_key(prompt_text(r["prompt"])) for r in c_rows}
    print(f"unique prompts: {len(seen)}")

    val_keys = set()
    for f in ["val_aime.parquet", "val_humaneval.parquet", "val_bfcl.parquet"]:
        t = pq.read_table(f"{ROOT}/data/opd_merge_c/{f}", columns=["prompt"])
        val_keys |= {norm_key(prompt_text(p)) for p in t.column("prompt").to_pylist()}
    print(f"held-out val prompts: {len(val_keys)}")

    # schema-complete template per topic, cloned so every extra_info field exists
    tmpl: dict[str, dict] = {}
    for r in c_rows:
        ei = r["extra_info"] or {}
        if ei.get("domain") == "math" and ei.get("topic"):
            tmpl.setdefault(str(ei["topic"]), r)
        if len(tmpl) >= 5:
            break
    if not tmpl:
        print("no math template row found in C; aborting", file=sys.stderr)
        return 1
    print("templates:", sorted(tmpl))

    picked: dict[str, list[dict]] = {"form": [], "geometry": []}
    stats = collections.Counter()
    for path in NUMINA:
        if len(picked["form"]) >= CAP_FORM and len(picked["geometry"]) >= CAP_GEO:
            break
        t = pq.read_table(path)
        df = t.to_pandas()
        df = df[df["source"].astype(str).str.strip().str.match(COMP_SRC)]
        df = df[(df["problem_is_valid"].astype(str).str.lower() == "yes")
                & (df["solution_is_valid"].astype(str).str.lower() == "yes")]
        df["ansv"] = df["answer"].map(_clean_numina_answer)
        df = df[df["ansv"].astype(str).str.fullmatch(r"-?\d+")]
        df["plen"] = df["problem"].astype(str).str.len()
        df = df[(df["plen"] >= 80) & (df["plen"] <= 600)]
        stats["candidates"] += len(df)
        for r in df.itertuples(index=False):
            q = str(r.problem).strip()
            if PROOF.search(q) or MCQ.search(q) or not ASK.search(q):
                continue
            key = norm_key(q)
            if key in seen or key in val_keys:
                continue
            topic = topic_of(q)
            bucket = None
            if topic == "geometry" and len(picked["geometry"]) < CAP_GEO:
                bucket = "geometry"
            elif FORM.search(q) and len(picked["form"]) < CAP_FORM:
                bucket = "form"
            if bucket is None:
                continue
            seen.add(key)
            picked[bucket].append({"q": q, "a": str(r.ansv), "src": str(r.source),
                                   "topic": topic, "bucket": bucket})

    print("picked:", {k: len(v) for k, v in picked.items()})
    rows = []
    base_idx = max(int((r["extra_info"] or {}).get("index") or 0) for r in c_rows) + 1
    for bi, bucket in enumerate(("form", "geometry")):
        for i, item in enumerate(picked[bucket]):
            tpl = tmpl.get(item["topic"]) or tmpl.get("other") or next(iter(tmpl.values()))
            row = copy.deepcopy(tpl)
            q = item["q"]
            if INSTRUCTION.split(",")[0].lower() not in q.lower():
                q = q + "\n\n" + INSTRUCTION
            row["data_source"] = "reason"
            row["ability"] = "math"
            row["tools"] = []
            row["prompt"] = [{"role": "user", "content": q}]
            row["reward_model"] = {"style": "rule", "ground_truth": item["a"]}
            ei = row["extra_info"] or {}
            ei.update({
                "split": "train",
                "index": base_idx + len(rows),
                "task_id": f"cap-{bucket}-{i:05d}",
                "domain": "math",
                "source": f"numina:{item['src']}",
                "topic": item["topic"],
                "difficulty": "medium",
                "prior_solve_rate": -1.0,
                "pass_rate": -1.0,
                "seed": -1.0,
                "orig_data_source": "math_" + re.sub(r"[^a-z0-9]+", "_", item["topic"]).strip("_"),
            })
            row["extra_info"] = ei
            rows.append(row)

    new_tab = pa.Table.from_pylist(rows).cast(schema)
    by_topic = collections.Counter((r["extra_info"] or {}).get("topic") for r in rows)
    by_bucket = collections.Counter(re.match(r"cap-([a-z]+)-", r["extra_info"]["task_id"]).group(1) for r in rows)
    print(f"new rows: {new_tab.num_rows}  by bucket {dict(by_bucket)}  by topic {dict(by_topic)}")
    if args.dry_run:
        return 0

    os.makedirs(OUT, exist_ok=True)
    for p in sorted(glob.glob(f"{SRC}/part-*.parquet")):
        dst = os.path.join(OUT, os.path.basename(p))
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(p):
            with open(p, "rb") as fi, open(dst, "wb") as fo:
                while chunk := fi.read(1 << 24):
                    fo.write(chunk)
    pq.write_table(new_tab, f"{OUT}/part-05.parquet")
    tot = sum(pq.read_metadata(p).num_rows for p in sorted(glob.glob(f"{OUT}/part-*.parquet")))
    math_rows = sum(1 for r in rows) + sum(
        1 for r in c_rows if (r["extra_info"] or {}).get("domain") == "math")
    mix = {
        "c_rows": len(c_rows), "d_rows": tot, "added": new_tab.num_rows,
        "added_by_bucket": dict(by_bucket), "added_by_topic": dict(by_topic),
        "math_rows": math_rows, "math_share": round(math_rows / tot, 4),
    }
    with open(f"{ROOT}/data/opd_merge_d/mix_stats_d.json", "w") as fh:
        json.dump(mix, fh, indent=1)
    print(f"wrote {OUT}: total {tot} rows, math {math_rows} ({mix['math_share']*100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

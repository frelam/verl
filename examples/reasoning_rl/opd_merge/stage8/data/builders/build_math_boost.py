"""Add competition geometry / number-theory / combinatorics rows to the exp2 training mix.

Sources
  Omni-MATH (KbsdJames/Omni-MATH, 4428 competition problems, domain-level labels)
  NuminaMath-1.5 (project-numina/NuminaMath-1.5, source labels: aops_forum/olympiads/...)

Only AIME-style verifiable rows are taken: a final answer that is a plain integer, because the
run's reward routes `orig_data_source` starting with "math" to `_math_score` (math_verify +
DAPO matcher) and an integer ground truth is the case both handle without ambiguity.

Output: data/opd_merge_c/shard/part-*.parquet (existing rows untouched, new rows appended)
plus a JSON stats file used for the mix report.

    python opd_merge/build_math_boost.py [--numina-dir DIR] [--dry-run]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"
EXISTING = sorted(glob.glob(f"{ROOT}/data/opd_merge_b/shard/part-*.parquet"))
OUT_DIR = f"{ROOT}/data/opd_merge_c/shard"
OMNI = "/root/.hermes/cache/scratch/omni_test.jsonl"
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

TOPICS = [
    ("geometry", r"triangle|circle|area|volume|angle|perpendicular|tangent|sphere|plane|cube|polygon|circum|cone|cylinder|tetrahedr|arc|radius|diameter|parallelogram|rectangle|hexagon"),
    ("number_theory", r"\bmod\b|modulo|divisible|prime|digits?\b|remainder|gcd|lcm|base[- ]?\d|congruent|units digit|factor"),
    ("combinatorics", r"probability|number of ways|in how many|permutation|choose|arrange|subsets?\b|committee|handshake|distinct (?:ways|arrangements)|expected|"
                     r"how many (?:numbers|integers|pairs|subsets|sequences|values|ways|digits|multiples|ordered|arrangements)|multiples? of|"
                     r"inclusion[- ]exclusion|stars and bars|binomial coefficient|\\binom"),
    ("algebra", r"polynomial|roots?\b|equation|function|sequence|series|inequalit|logarithm|coefficients?|quadratic|progression"),
]
TOPIC_RE = [(n, re.compile(p, re.I)) for n, p in TOPICS]


def topic_of(text: str) -> str:
    for name, rx in TOPIC_RE:
        if rx.search(text):
            return name
    return "other"


def norm_key(text: str) -> str:
    """Dedupe key: lowercase, collapse whitespace/punctuation noise."""
    t = re.sub(r"\s+", " ", text.lower()).strip()
    t = re.sub(r"[。.,，、；;:：!?！？]+$", "", t)
    return t[:400]


def prompt_text(p) -> str:
    if isinstance(p, str):
        return p
    if isinstance(p, np.ndarray):
        p = list(p)
    return " ".join(m.get("content", "") for m in p if isinstance(m, dict))


def make_row(question: str, answer: str, source: str, task_id: str, idx: int,
             difficulty: str = "", topic: str = "") -> dict:
    q = question.strip()
    if INSTRUCTION.split(",")[0].lower() not in q.lower():
        q = q + "\n\n" + INSTRUCTION
    return {
        "data_source": "reason",
        "ability": "math",
        "tools": [],
        "prompt": [{"role": "user", "content": q}],
        "reward_model": {"style": "rule", "ground_truth": str(answer).strip()},
        "extra_info": {
            "split": "train",
            "index": idx,
            "task_id": task_id,
            "domain": "math",
            "source": source,
            "topic": topic,
            "difficulty": difficulty,
            "prior_solve_rate": -1.0,
            "pass_rate": -1.0,
            "seed": -1.0,
            "orig_data_source": "math_" + re.sub(r"[^a-z0-9]+", "_", (topic or source).lower()).strip("_"),
        },
    }


OMNI_BUCKETS = {
    "geometry": "geometry",
    "number theory": "number_theory",
    "number_theory": "number_theory",
    "combinatorics": "combinatorics",
    "counting": "combinatorics",
    "discrete": "combinatorics",
    "probability": "combinatorics",
}


def omni_rows(seen: set[str]) -> list[dict]:
    rows = []
    for line in open(OMNI):
        r = json.loads(line)
        dom = r["domain"]
        dom = " ".join(dom) if isinstance(dom, list) else str(dom)
        low = dom.lower()
        topic = next((v for k, v in OMNI_BUCKETS.items() if k in low), None)
        if topic is None:
            continue
        ans = str(r["answer"]).strip()
        if not re.fullmatch(r"-?\d+", ans):  # integer answers only (AIME-style verifiable)
            continue
        key = norm_key(r["problem"])
        if key in seen:
            continue
        seen.add(key)
        rows.append(make_row(r["problem"], ans, "Omni-MATH", f"omni-{len(rows)}", len(rows),
                             difficulty=str(r.get("difficulty", "")), topic=topic))
    return rows


def _clean_numina_answer(ans: str) -> str:
    a = str(ans).strip()
    a = re.sub(r"^\\\(|\\\)$", "", a).strip()
    a = a.strip("$").strip()
    m = re.search(r"\\boxed\{(.*)\}\s*$", a)
    if m:
        a = m.group(1).strip()
    return a.strip().rstrip(".").strip()


def numina_rows(paths: list[str], seen: set[str], caps: dict | None = None) -> list[dict]:
    """Collect competition rows, then take at most ``caps[topic]`` per topic, round-robin
    across sources so no single origin (olympiads is 194k) floods the mix."""
    CAPPED = caps or {"geometry": 3200, "number_theory": 2200, "combinatorics": 1100}
    SRC_ORDER = ["aops_forum", "amc_aime", "olympiads", "olympiads_ref", "cn_contest", "number_theory"]
    keep_src = re.compile(r"^(aops_forum|amc_aime|olympiads|olympiads_ref|cn_contest|number_theory)$", re.I)
    topic_map = {"geometry": "geometry", "number theory": "number_theory",
                 "combinatorics": "combinatorics", "counting": "combinatorics",
                 "discrete": "combinatorics", "probability": "combinatorics"}
    cand: dict[str, dict[str, list[tuple]]] = {}
    for path in paths:
        df = pd.read_parquet(path)
        cols = set(df.columns)
        qcol = next((c for c in ("problem", "question", "prompt") if c in cols), None)
        acol = next((c for c in ("answer", "final_answer", "gt") if c in cols), None)
        scol = next((c for c in ("source", "origin", "dataset") if c in cols), None)
        tcol = next((c for c in ("problem_type", "domain", "subject", "type") if c in cols), None)
        if not (qcol and acol):
            print(f"  !! {path}: cannot find question/answer columns in {sorted(cols)}", file=sys.stderr)
            continue
        # vectorised pre-filter so 300k-row shards of off-target sources are not iterated at all
        if scol:
            m = df[scol].astype(str).str.strip().str.match(
                r"(aops_forum|amc_aime|olympiads|olympiads_ref|cn_contest|number_theory)$", case=False)
            df = df[m]
        if "problem_is_valid" in cols:
            df = df[df["problem_is_valid"].astype(str).str.lower() == "yes"]
        if "solution_is_valid" in cols:
            df = df[df["solution_is_valid"].astype(str).str.lower() == "yes"]
        if not len(df):
            print(f"  {path}: 0 rows after source/validity filter")
            continue
        df = df.assign(_ans=df[acol].map(_clean_numina_answer))
        df = df[df["_ans"].astype(str).str.fullmatch(r"-?\d+")]
        print(f"  {path}: {len(df)} integer-answer competition rows")
        for _, r in df.iterrows():
            src = str(r[scol]).strip() if scol else "numina"
            if not keep_src.match(src):
                continue
            ans = str(r["_ans"]).strip()
            q = str(r[qcol])
            raw_topic = str(r[tcol]).lower() if tcol else ""
            topic = next((v for k, v in topic_map.items() if k in raw_topic), None) or topic_of(q)
            if topic not in CAPPED:
                continue
            key = norm_key(q)
            if key in seen:
                continue
            seen.add(key)
            cand.setdefault(topic, {}).setdefault(src.lower(), []).append((q, ans, src, topic))

    rows = []
    for topic, cap in CAPPED.items():
        buckets = cand.get(topic, {})
        order = [s for s in SRC_ORDER if s in buckets] + [s for s in buckets if s not in SRC_ORDER]
        taken, i = [], 0
        while len(taken) < cap and any(len(buckets[s]) > i for s in order):
            for s in order:
                if len(taken) >= cap:
                    break
                if len(buckets[s]) > i:
                    taken.append(buckets[s][i])
            i += 1
        for q, ans, src, tp in taken:
            rows.append(make_row(q, ans, "NuminaMath-1.5:" + src, f"numina-{len(rows)}",
                                 len(rows), difficulty="", topic=tp))
        print(f"  {topic}: kept {len(taken)}/{cap} (candidates {sum(len(v) for v in buckets.values())})")
    return rows


def mix_table(df: pd.DataFrame, label: str) -> dict:
    math = df[df["extra_info"].map(lambda e: isinstance(e, dict) and e.get("domain") == "math")]

    def label_of(row) -> str:
        ei = row["extra_info"]
        if isinstance(ei, dict) and ei.get("topic"):      # curated rows carry their own label
            return str(ei["topic"])
        return topic_of(prompt_text(row["prompt"]))

    topics = collections.Counter(label_of(r) for _, r in math.iterrows())
    total = len(df)
    out = {
        "label": label,
        "total_rows": total,
        "math_rows": len(math),
        "math_share": round(len(math) / total, 4),
        "topics": {k: {"rows": v, "share_of_math": round(v / len(math), 4),
                       "share_of_all": round(v / total, 4)} for k, v in topics.most_common()},
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--numina-dir", default="/root/.hermes/cache/scratch/numina")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    frames = [pd.read_parquet(p) for p in EXISTING]
    df = pd.concat(frames, ignore_index=True)
    print(f"existing rows: {len(df)}")
    seen = {norm_key(prompt_text(p)) for p in df["prompt"]}
    # never let a validation problem leak into training (AIME24/25 are the val sets)
    val = pd.read_parquet(f"{ROOT}/data/opd_merge_b/val_aime.parquet")
    val_keys = {norm_key(prompt_text(p)) for p in val["prompt"]}
    seen |= val_keys
    # code / tool capability sets are held out of training
    holdout = f"{ROOT}/data/opd_merge_c/val_holdout_taskids.json"
    if os.path.exists(holdout):
        ids = json.load(open(holdout))
        drop = set(ids.get("code", [])) | set(ids.get("tool", []))
        before = len(df)
        df = df[~df["extra_info"].map(
            lambda e: isinstance(e, dict) and str(e.get("task_id", "")) in drop)].reset_index(drop=True)
        print(f"held-out val rows removed from train: {before - len(df)}")
    print(f"existing math rows: {int(df['extra_info'].map(lambda e: isinstance(e, dict) and e.get('domain') == 'math').sum())}"
          f"; val prompts excluded: {len(val_keys)}")

    new = omni_rows(seen)
    print(f"omni rows kept (geo/NT/comb, integer answer, deduped): {len(new)}")
    print("  by topic:", collections.Counter(r["extra_info"]["topic"] for r in new))

    numina_paths = sorted(glob.glob(os.path.join(args.numina_dir, "*.parquet")))
    if numina_paths:
        extra = numina_rows(numina_paths, seen)
        print(f"numina rows kept: {len(extra)}  by topic: {collections.Counter(r['extra_info']['topic'] for r in extra)}")
        new += extra

    before = mix_table(df, "before")
    if new:
        add = pd.DataFrame(new)
        # keep the existing column order / dtypes
        add = add[list(df.columns)]
        for c in df.columns:
            if df[c].dtype == object and isinstance(df[c].iloc[0], np.ndarray):
                add[c] = add[c].map(lambda v: np.array(v, dtype=object))
        out = pd.concat([df, add], ignore_index=True)
    else:
        out = df
    after = mix_table(out, "after")

    print("\n=== math mix BEFORE")
    for k, v in before["topics"].items():
        print(f"  {k:14s} {v['rows']:6d}  of math {v['share_of_math']:5.1%}  of all {v['share_of_all']:5.1%}")
    print(f"  math {before['math_rows']} / {before['total_rows']} = {before['math_share']:.1%}")
    print("=== math mix AFTER")
    for k, v in after["topics"].items():
        print(f"  {k:14s} {v['rows']:6d}  of math {v['share_of_math']:5.1%}  of all {v['share_of_all']:5.1%}")
    print(f"  math {after['math_rows']} / {after['total_rows']} = {after['math_share']:.1%}")

    stats = {"before": before, "after": after, "added": len(new)}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{ROOT}/data/opd_merge_c/mix_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)

    if args.dry_run:
        print("\n[dry-run] not writing shards")
        return 0

    # write in 12k-row shards (the loader chokes on very large nested files)
    chunk = 12000
    for i in range(0, len(out), chunk):
        part = out.iloc[i:i + chunk]
        path = f"{OUT_DIR}/part-{i // chunk:02d}.parquet"
        part.to_parquet(path, index=False)
        print(f"wrote {path} rows={len(part)}")
    print(f"\ntotal written: {len(out)} rows in {-(-len(out)//chunk)} shards -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

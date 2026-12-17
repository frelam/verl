"""Drop every all-correct / all-wrong task from the math-only pool.

Keeps only rows whose task verdict (from the n=4 row probe, same classifier as
build_filtered_mix.py) is `signal` (0 < p <= 0.70) or `mid` (p = 0.75), i.e.
every kept prompt has a real chance of producing a mixed-reward group at n=8.

  SRC   = data/opd_merge_m_math/shard
  OUT   = data/opd_merge_m_math_inf/shard
"""
import collections, glob, json, os
import pandas as pd

ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"
PROBE = f"{ROOT}/rft/full_probe_n4.jsonl"
SRC = f"{ROOT}/data/opd_merge_m_math/shard"
OUT = f"{ROOT}/data/opd_merge_m_math_inf/shard"
N = 4
SIGNAL_MAX = 0.70

per, tid_of = collections.defaultdict(list), {}
for line in open(PROBE):
    r = json.loads(line)
    if "score" not in r or r.get("domain") == "?":
        continue
    tid = r.get("task_id", "")
    if not tid:
        continue
    tid_of[r["prompt_i"]] = tid
    per[r["prompt_i"]].append(bool(r["ok"]))

def classify(n_ok, n):
    rate = n_ok / n
    if rate <= 0.0: return "hard"
    if rate <= SIGNAL_MAX: return "signal"
    return "mid" if rate < 1.0 else "easy"

verdict = {tid_of[i]: classify(sum(v), len(v)) for i, v in per.items() if len(v) >= N}

os.makedirs(OUT, exist_ok=True)
stat = collections.Counter()
ability = collections.Counter()
for path in sorted(glob.glob(f"{SRC}/part-*.parquet")):
    df = pd.read_parquet(path)
    keep = []
    for _, row in df.iterrows():
        e = row["extra_info"]
        v = verdict.get(e.get("task_id", ""))
        if v in ("signal", "mid"):
            keep.append(row)
            stat[v] += 1
            ability[row.get("ability", "?")] += 1
        else:
            stat[v or "unmeasured"] += 1
    (pd.DataFrame(keep) if keep else df.iloc[:0]).to_parquet(f"{OUT}/{os.path.basename(path)}", index=False)
    print(f"{os.path.basename(path)}: {len(df)} -> {len(keep)}")

tot = sum(stat.values())
kept = stat["signal"] + stat["mid"]
print("dropped:", {k: v for k, v in stat.items() if k not in ("signal", "mid")})
print(f"kept {kept}/{tot}; signal={stat['signal']} mid={stat['mid']}")
print("ability:", dict(ability))

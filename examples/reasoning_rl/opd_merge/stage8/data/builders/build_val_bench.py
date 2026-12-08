"""Build the real-benchmark validation sets (small, diverse, cheap).

  data/opd_merge_c/val_humaneval.parquet -- 60 HumanEval problems, call-based, graded by
                                            bench_rewards.humaneval_score
  data/opd_merge_c/val_bfcl.parquet      -- 60 BFCL v3 single-turn cases (45 positive + 15
                                            irrelevance), graded by bench_rewards.bfcl_score

Diversity instead of "the first N rows":
  * HumanEval: sort by reference-solution length (proxy for algorithmic complexity) and take 60
    evenly spaced rows, so short list/string tasks and long combinatorial ones both appear.
  * BFCL: round-robin over distinct function signatures (50 in exec_simple) so the set does not
    collapse onto one or two APIs, plus 15 irrelevance cases where the correct answer is to call
    nothing.

    python opd_merge/build_val_bench.py
"""
from __future__ import annotations

import json
import os

import pandas as pd

ROOT = "/opt/huawei/dataset/lhy/reasoning_RL"
OUT = f"{ROOT}/data/opd_merge_c"
HE = "/root/.hermes/cache/scratch/humaneval.parquet"
BFCL = "/root/.hermes/cache/scratch/bfcl/BFCL_v3_exec_simple.json"
BFCL_IRR = "/root/.hermes/cache/scratch/bfcl/BFCL_v3_irrelevance.json"
N_HE = 60
N_BFCL_POS = 45
N_BFCL_IRR = 15


def _schemas(raw) -> list:
    if isinstance(raw, list):
        return raw
    try:
        return json.loads(str(raw).replace("'", '"'))
    except Exception:
        return []


def _user_text(raw) -> str:
    try:
        msgs = json.loads(str(raw).replace("'", '"'))
        return "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
    except Exception:
        return str(raw)


def human_eval() -> pd.DataFrame:
    he = pd.read_parquet(HE)
    he["_size"] = he["canonical_solution"].astype(str).str.len() + he["prompt"].astype(str).str.len()
    he = he.sort_values("_size").reset_index(drop=True)
    idx = sorted({round(i * (len(he) - 1) / (N_HE - 1)) for i in range(N_HE)})
    he = he.iloc[idx].reset_index(drop=True)
    rows = []
    for i, (_, r) in enumerate(he.iterrows()):
        prompt = (
            "Solve the following coding problem using the programming language python:\n\n"
            + str(r["prompt"]).rstrip()
            + "\n\nComplete the function above.\n\nWrap your code in ```python and ```."
        )
        rows.append({
            "data_source": "bench_code_humaneval",
            "ability": "code",
            "tools": [],
            "prompt": [{"role": "user", "content": prompt}],
            "reward_model": {"style": "rule",
                             "ground_truth": json.dumps({"entry_point": r["entry_point"],
                                                         "test": str(r["test"])})},
            "extra_info": {"split": "val", "index": i, "task_id": str(r["task_id"]),
                           "domain": "code", "source": "HumanEval", "difficulty": "",
                           "orig_data_source": "bench_code_humaneval",
                           "prior_solve_rate": -1.0, "pass_rate": -1.0, "seed": -1.0},
        })
    return pd.DataFrame(rows)


def _bfcl_row(item: dict, i: int, irrelevance: bool) -> dict:
    fns = _schemas(item.get("function"))
    user = _user_text(item.get("question"))
    instruction = ("If none of the functions fits the request, reply with exactly: NO_CALL"
                   if irrelevance else
                   "Reply with exactly one JSON object and nothing else, in the form\n"
                   '{"name": "<function name>", "arguments": {<argument>: <value>, ...}}\n'
                   "Use the argument names from the schema and fill only what the request specifies.")
    prompt = ("You can call the following functions:\n\n"
              + json.dumps(fns, indent=1, ensure_ascii=False)
              + "\n\nUser request:\n" + user + "\n\n" + instruction)
    return {
        "data_source": "bench_toolcall_bfcl",
        "ability": "agentic",
        "tools": [],
        "prompt": [{"role": "user", "content": prompt}],
        "reward_model": {"style": "rule",
                         "ground_truth": "NO_CALL" if irrelevance else str(item["ground_truth"])},
        "extra_info": {"split": "val", "index": i, "task_id": str(item["id"]),
                       "domain": "tool", "source": "BFCL-v3",
                       "subtask": "irrelevance" if irrelevance else "exec_simple", "difficulty": "",
                       "orig_data_source": "bench_toolcall_bfcl",
                       "prior_solve_rate": -1.0, "pass_rate": -1.0, "seed": -1.0},
    }


def bfcl() -> pd.DataFrame:
    pos = [json.loads(line) for line in open(BFCL) if line.strip()]
    groups: dict[str, list] = {}
    for it in pos:
        fns = _schemas(it.get("function"))
        key = ",".join(sorted(str(f.get("name", "")) for f in fns if isinstance(f, dict)))
        groups.setdefault(key, []).append(it)
    picked, rnd = [], 0
    while len(picked) < N_BFCL_POS and any(len(v) > rnd for v in groups.values()):
        for v in groups.values():
            if len(picked) >= N_BFCL_POS:
                break
            if len(v) > rnd:
                picked.append(v[rnd])
        rnd += 1

    irr = [json.loads(line) for line in open(BFCL_IRR) if line.strip()][:N_BFCL_IRR]
    rows = [_bfcl_row(it, i, False) for i, it in enumerate(picked)]
    rows += [_bfcl_row(it, len(rows) + i, True) for i, it in enumerate(irr)]
    return pd.DataFrame(rows)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    he, bf = human_eval(), bfcl()
    he.to_parquet(f"{OUT}/val_humaneval.parquet", index=False)
    bf.to_parquet(f"{OUT}/val_bfcl.parquet", index=False)
    n_pos = int(bf["extra_info"].map(lambda e: e["subtask"] == "exec_simple").sum())
    print(f"val_humaneval.parquet: {len(he)} rows (stratified by reference-solution size)")
    print(f"val_bfcl.parquet:      {len(bf)} rows ({n_pos} exec_simple + {len(bf) - n_pos} irrelevance)")
    print(f"generations at n=4: {(len(he) + len(bf)) * 4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

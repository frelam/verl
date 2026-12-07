# stage8 data strategy

> The parquet/json artifacts described below are **not** shipped in this patch (they live on the
> shared dataset volume); the builders in `stage8/data/builders/` regenerate them.

Two datasets are produced here: the **training mix (dataset "C")** and the **validation suite**.
Both live on the shared dataset volume and are rebuilt by scripts in `stage8/data/builders/`.

```
data/opd_merge_c/
  shard/part-00..04.parquet     56,938 rows, 1.8 GB   (train)
  val_aime.parquet                   60 rows          (AIME24 30 + AIME25 30)
  val_humaneval.parquet              60 rows
  val_bfcl.parquet                   60 rows
  val_holdout_taskids.json  val_tool_taskids.json     (leak guards)
  mix_stats.json                                      (before/after mix, machine readable)
```

---

## 1. Why the mix was changed

The OPD-phase mix ("B", 49,186 rows) was dominated by math of the *wrong* kind. Measured on the
AIME validation set at step ≤45 the failures were concentrated in geometry and number theory,
while the mix put the most math mass into an unlabelled "other" bucket:

| topic | rows in B | % of math in B | AIME weight (target) |
|---|---|---|---|
| other | 5,061 | 43.5% | – |
| geometry | 2,227 | 19.2% | 38.3% |
| algebra | 2,035 | 17.5% | 11.7% |
| number_theory | 1,433 | 12.3% | 31.7% |
| combinatorics | 865 | 7.4% | 6.7% |
| **math total** | **11,621** | **23.6% of all** | |

Geometry was under-weighted by ~2x and number theory by ~2.5x relative to their AIME share, and
math as a whole was only 23.6% of the mix.

## 2. What was added (7,752 rows)

`stage8/data/stage8/data/builders/build_math_boost.py` — competition-only, **integer-answer-only** (AIME-style verifiable),
topic-labelled, deduplicated against the existing mix, held-out val prompts removed (66 rows).

**NuminaMath-1.5 → 6,500 rows**
* sources kept: `aops_forum, amc_aime, olympiads, olympiads_ref, cn_contest, number_theory`
* caps, filled round-robin across sources so `olympiads` (194k rows) cannot flood the mix:
  geometry 3,200 / number_theory 2,200 / combinatorics 1,100
* topic from the dataset's own label when present, else the keyword classifier in the script

**Omni-MATH → 1,252 rows**
* only the three target topics, integer answers only, deduplicated: geometry 324 / number_theory
  392 / combinatorics 536

The script pre-filters with vectorised regex + validity checks before touching per-row logic —
the raw shards are ~300k rows and a naive `iterrows` pass was too slow to iterate on.

## 3. Dataset C (the stage8 mix)

| | rows | share |
|---|---|---|
| **reasoning rows** | **44,649** | **78.4%** |
| of which math | 19,373 | 34.0% of all |
| tool / agentic rows | 12,289 | 21.6% |
| **total** | **56,938** | 5 shards: 12,000×4 + 8,938 |

Math mix after the boost:

| topic | rows | % of math (before → after) | % of all |
|---|---|---|---|
| geometry | 5,751 | 19.2% → **29.7%** | 10.1% |
| other | 5,061 | 43.5% → 26.1% | 8.9% |
| number_theory | 4,025 | 12.3% → **20.8%** | 7.1% |
| combinatorics | 2,501 | 7.4% → **12.9%** | 4.4% |
| algebra | 2,035 | 17.5% → 10.5% | 3.6% |

Deliberate limits: algebra was left untouched (it already matched its AIME weight once the mix
grew), and "other" was not split further in this pass — 5,061 rows (26.1% of math) remain
unclassified, to be resolved by an incremental write to `opd_merge_d` rather than by rebuilding
the shards in place (`opd_merge_c/shard` is the live training directory).

## 4. Validation suite (180 prompts, n=4)

Built because the old AIME-only val could not see code or tool regressions — a run could improve
AIME while quietly breaking HumanEval/BFCL.

| set | prompts | data_source | scoring |
|---|---|---|---|
| AIME24 + AIME25 | 30 + 30 | `reason_aime24` / `reason_aime25` | `compute_score` (integer match, loop-aware) |
| HumanEval | 60 (sampled for diversity, not the first 60) | `bench_code_humaneval` | `bench_rewards.humaneval_score` |
| BFCL | 60 (exec + irrelevance/no-call cases) | `bench_toolcall_bfcl` | `bench_rewards.bfcl_score` |

* **n=4 per prompt** (720 samples per validation pass) — enough to see a 5-pt move, cheap enough to
  run every 5 steps.
* sampling aligned with the evaluation harness: `temperature=0.6, top_p=0.95, top_k=20`
  (training rollouts stay at `T=1.0, top_p=1.0, top_k=-1`).
* all three files share a canonical 12-key `extra_info` schema
  (`split/index/task_id/benchmark/domain/source/subtask/difficulty/orig_data_source/
  prior_solve_rate/pass_rate/seed`) because `datasets.concatenate_datasets` refuses mismatched
  structs — `stage8/data/stage8/data/builders/normalize_val_schema.py` enforces it (originals backed up).
* leak guards: every val prompt and every code/tool capability prompt is removed from the training
  mix by task id (`val_holdout_taskids.json`, `val_tool_taskids.json`).

Reward routing lives in `opd_merge/reward_mixed.py`: it imports `bench_rewards` from its own
directory (`_HERE` on `sys.path`) and dispatches on `data_source`. A silent import failure there
once made every HumanEval/BFCL val row score 0.0 — if the bench scores ever go flat at 0, check
that import first.

## 5. Rebuild

```bash
cd /opt/huawei/dataset/lhy/reasoning_RL
python3 opd_merge/build_math_boost.py --numina-dir /root/.hermes/cache/scratch/numina_hf/data
python3 opd_merge/build_val_aime.py
python3 opd_merge/build_val_bench.py          # HumanEval + BFCL sampling
python3 opd_merge/normalize_val_schema.py      # unify extra_info, verify concatenation
```

`build_math_boost.py` writes `opd_merge_c/shard/part-*.parquet` and `mix_stats.json`; do **not**
rebuild into a directory that a running trainer has open — write the next mix to `opd_merge_d`.

# stage8 data strategy

> The parquet/json artifacts described below are **not** shipped in this patch (they live on the
> shared dataset volume); the builders in `stage8/data/builders/` regenerate them.

Three artifacts are produced here: the **training mix ("C")**, the **capability increment ("D")**
and the **validation suite**. All live on the shared dataset volume and are rebuilt by scripts in
`stage8/data/builders/`.

```
data/opd_merge_c/
  shard/part-00..04.parquet     56,938 rows, 1.9 GB   (train, math-boosted)
  val_aime.parquet                   60 rows          (AIME24 30 + AIME25 30)
  val_humaneval.parquet              60 rows
  val_bfcl.parquet                   60 rows
  val_holdout_taskids.json  val_tool_taskids.json     (leak guards)
  mix_stats.json                                      (before/after mix, machine readable)
data/opd_merge_d/
  shard/part-00..04.parquet     copied verbatim from C
  shard/part-05.parquet         1,873 rows           (capability increment)
  mix_stats_d.json                                     (58,811 rows, math 36.1%)
```

---

## 1. Why the mix was changed

The OPD-phase mix ("B", 49,186 rows after the 66 held-out val prompts were removed) was dominated
by math of the *wrong* kind. Measured on the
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

## 2. Stage C — the math boost (+7,752 rows)

`stage8/data/builders/build_math_boost.py` — competition-only, **integer-answer-only**
(AIME-style verifiable), topic-labelled, deduplicated against the existing mix, held-out val
prompts removed (66 rows).

**NuminaMath-1.5 → 6,500 rows**
* sources kept: `aops_forum, amc_aime, olympiads, olympiads_ref, cn_contest, number_theory`
* caps, filled round-robin across sources so `olympiads` (194k rows) cannot flood the mix:
  geometry 3,200 / number_theory 2,200 / combinatorics 1,100
* topic from the dataset's own label when present, else the keyword classifier in the script

**Omni-MATH → 1,252 rows**
* only the three target topics, integer answers only, deduplicated: geometry 324 /
  number_theory 392 / combinatorics 536

The script pre-filters with vectorised regex + validity checks before touching per-row logic —
the raw shards are ~300k rows and a naive `iterrows` pass was too slow to iterate on.

## 3. Dataset C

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

Algebra was left untouched (it already matched its AIME weight once the mix grew), and "other"
was not split further in this pass.

## 4. Stage D — the capability increment (+1,873 rows)

`stage8/data/builders/build_capability_boost.py` (supports `--dry-run`). Built from the step-70
failure analysis: the dominant AIME failure was not missing knowledge but

* (a) not converting the derived quantity into the object the question asks for
  ("m+n", "mod 1000", "reduced p/q") — 1,400 rows from `amc_aime` / `aops_forum`, prompt length
  80–600 chars, integer answer, must contain an explicit "find/compute/how many" ask;
* (b) geometry configurations that need a re-check — 1,200 rows.

Filters: `problem_is_valid`/`solution_is_valid` must both be "yes", integer answers only, no
proof/"find all" wording, no multiple choice, prompt deduplicated against C **and** against every
val prompt. The new rows clone a schema-complete math row per topic, so every `extra_info` field
exists; `orig_data_source` becomes `math_<topic>` so the reward router treats them like any other
math row.

Dataset D = C's five shards copied **verbatim** + `part-05.parquet`:

| | rows | share |
|---|---|---|
| math | 21,246 | **36.1%** |
| agentic (tool) | 12,289 | 20.9% |
| code | 10,930 | 18.6% |
| logic / bbh / if / stem / commonsense | 4,082 / 3,631 / 3,580 / 2,548 / 505 | 24.4% |
| **total** | **58,811** | 6 shards |

Math topics in D (C's labelled mix + what part-05 added):

| topic | rows | % of math |
|---|---|---|
| geometry | 6,959 (5,751 + 1,208) | 32.8% |
| other | 5,163 (5,061 + 102) | 24.3% |
| number_theory | 4,518 (4,025 + 493) | 21.3% |
| combinatorics | 2,534 (2,501 + 33) | 11.9% |
| algebra | 2,072 (2,035 + 37) | 9.8% |

Schema caveat: the C shards do **not** share one schema (`part-04` alone carries
`extra_info.topic`), so `datasets.concatenate_datasets` raises `ArrowInvalid` unless the reader
takes the union. The builder copies the shard files untouched and takes the richest schema only
for the new part — do not rebuild C in place while a trainer has it open; write the next mix to a
new directory (that is why D exists).

## 5. Validation suite (180 prompts, n=4)

Built because the old AIME-only val could not see code or tool regressions — a run could improve
AIME while quietly breaking HumanEval/BFCL.

| set | prompts | data_source | scoring |
|---|---|---|---|
| AIME24 + AIME25 | 30 + 30 | `reason_aime24` / `reason_aime25` | `compute_score` (integer match, loop-aware) |
| HumanEval | 60 (stratified by reference-solution size, not the first 60) | `bench_code_humaneval` | `bench_rewards.humaneval_score` (call-based `check()`) |
| BFCL | 60 (45 exec_simple cases over 45 distinct signatures + 15 irrelevance/no-call) | `bench_toolcall_bfcl` | `bench_rewards.bfcl_score` |

* **n=4 per prompt** (720 samples per pass) — enough to see a 5-pt move, cheap enough every 5 steps.
* sampling aligned with the evaluation harness: `temperature=0.6, top_p=0.95, top_k=20`
  (training rollouts stay at `T=1.0, top_p=1.0, top_k=-1`).
* all three files share a canonical 12-key `extra_info` schema
  (`split/index/task_id/benchmark/domain/source/subtask/difficulty/orig_data_source/
  prior_solve_rate/pass_rate/seed`) because `datasets.concatenate_datasets` refuses mismatched
  structs — `normalize_val_schema.py` enforces it (originals backed up).
* leak guards: every val prompt and every code/tool capability prompt is removed from the training
  mix by task id (`val_holdout_taskids.json`, `val_tool_taskids.json`).
* **BFCL grader (2026-12-07):** `_split_args` kept list/dict/bool arguments as raw strings, so a
  call with `coordinates=[90.00, 0.00]` was a false negative. `_literal`/`_loose_eq` now compare
  structurally (numeric → list/dict → bool → normalised string): 223 → 231/240 on the s70 dump,
  0 regressions. **BFCL numbers before/after this fix are not comparable.**

Reward routing lives in `opd_merge/reward_mixed.py`: it imports `bench_rewards` from its own
directory (`_HERE` on `sys.path`) and dispatches on `data_source`. A silent import failure there
once made every HumanEval/BFCL row score 0.0 — if bench scores go flat at 0, check that import
first. Every row also carries `length_chars/length_target/length_penalty` (0 for tool/bench), so a
mixed batch never drops the aux keys.

## 6. Rebuild

```bash
cd /opt/huawei/dataset/lhy/reasoning_RL
python3 opd_merge/build_math_boost.py --numina-dir /root/.hermes/cache/scratch/numina_hf/data
python3 opd_merge/build_capability_boost.py --dry-run     # then without --dry-run
python3 opd_merge/build_val_aime.py
python3 opd_merge/build_val_bench.py          # HumanEval + BFCL sampling
python3 opd_merge/normalize_val_schema.py      # unify extra_info, verify concatenation
```

`build_math_boost.py` writes `opd_merge_c/shard/part-*.parquet` + `mix_stats.json`;
`build_capability_boost.py` writes `opd_merge_d/shard/` + `mix_stats_d.json`. Both are idempotent
in the sense that they rebuild from the raw NuminaMath shards, but neither is safe to run into a
directory a trainer currently has open.

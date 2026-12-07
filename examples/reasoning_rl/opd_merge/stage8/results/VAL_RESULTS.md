# stage8 validation results (through step 60)

Source data: `stage8/results/val_summary.csv` (generated from `eval_runs/mixed_rl_b_512_lr35/val_generations/`)
and `stage8/results/metrics_history.csv`. Each point = the same 180 prompts × n=4 = **240 AIME samples**,
60 HumanEval, 60 BFCL. `loop` = share of AIME outputs where `_find_loop_start` fires.

| step | AIME acc | AIME mean | HumanEval | BFCL exec | AIME loop rate | AIME chars |
|---|---|---|---|---|---|---|
| 20 | 49.2% | 0.481 | – | – | 4.2% | 26,655 |
| 25 | 54.2% | 0.534 | – | – | 1.3% | 26,171 |
| 30 | 48.3% | 0.474 | 96.3% | 90.6% | 5.0% | 26,808 |
| 35 | 50.4% | 0.485 | 93.8% | 89.4% | 5.4% | 30,262 |
| 40 | 52.1% | 0.515 | 95.0% | 90.6% | 5.8% | 29,112 |
| 45 | 50.0% | 0.457 | 94.6% | 92.2% | 12.9% | 30,864 |
| 50 | 51.3% | 0.495 | 95.4% | 91.1% | 8.3% | 29,681 |
| 55 | 52.1% | 0.495 | 93.8% | 90.0% | 11.7% | 30,597 |
| **60** | **53.8%** | **0.501** | **95.0%** | 90.0% | **17.1%** | 28,712 |
| 65* | 50.8% | 0.416 | 94.6% | 91.7% | 21.2% | 32,742 |

\* step 65 belongs to the **pre-fix lineage** (saved before the 12-07 restart); it is the last point
produced by the old unbounded repetition penalty and is kept here as the "before" reference.

## How to read this

1. **No capability regression.** From 55 → 60 (the only same-lineage pair, both after the length and
   data changes): AIME +1.7 pt, HumanEval +1.25 pt, BFCL flat, length −6%. With 240 AIME samples the
   noise band is roughly ±3 pt, so the honest statement is "60 is at least as good as 55".
2. **AIME mean score** at 65 collapsed to 0.416 while accuracy only fell 3 pt — the signature of the
   old penalty: partly-correct long answers were being driven to strongly negative scores.
3. **Loop rate is the open problem.** It climbs from 5% (steps 30–40) to 17% (step 60) and 21%
   (step 65). The stage8 reward only started acting at step 56, so step 60 has had 5 steps of it.
   Decision point is the step 65 val: if the rate does not turn, escalate `VERL_LOOP_PENALTY`
   0.2 → 0.5 (correct+loop then scores 0.5, still above a clean wrong answer, so the ordering that
   stage8 fixed is preserved).
4. **Caveat on step 55's numbers.** `55.jsonl` was overwritten at 10:37 by a fresh validation draw of
   the same weights; an earlier draw read 55.4% AIME. Same checkpoint, different samples — quote
   only same-draw comparisons.
5. **BFCL/HumanEval are 60-prompt sets**; a single point can move ±5 pt on 3–4 tasks. Treat
   direction over 2–3 checkpoints, not single readings.

## What the val suite is for

The old AIME-only validation could not see code/tool regressions; this suite was built so a stage8
checkpoint can be judged on three axes at once. The step-55 analysis of the AIME drop (geometry and
number-theory misses plus a loop surge) is what drove both the dataset C boost and the reward patch
in this archive.

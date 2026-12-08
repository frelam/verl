# stage8 — measured results (snapshot 2026-12-08 16:00 CST)

This file records **what was measured and under which protocol**, not a claim of a broken-out win.
The headline is honest: across the reward and data changes AIME stayed inside its noise band while
the *failure composition* moved (fewer death loops, shorter correct answers), and the code/tool
axes were preserved. Read the protocol before comparing any two columns.

---

## 1. Protocol

| item | value |
|---|---|
| val prompts | 180: AIME24 30 + AIME25 30 (both `reason_*`), HumanEval 60 (`bench_code_humaneval`), BFCL v3 60 (`bench_toolcall_bfcl`) |
| sampling | `temperature=0.6, top_p=0.95, top_k=20`, `n=4` per prompt (720 samples per pass) |
| cadence | every 5 steps; `val_before_train` gives the step-0 point |
| source | `val-core/<set>/reward/mean@4` from the trainer log = the mean over all n=4×prompts samples, **not** pass@4 |
| dumps | `eval_runs/<run>/val_generations/<step>.jsonl` (recompute from here if in doubt) |
| noise | ±0.03 on the 240-sample AIME mean at n=4; ±0.01 on HumanEval/BFCL (60 prompts × 4) |

Two comparability traps:

* **BFCL grader changed on 2026-12-07.** Steps ≤75 were graded by the substring arg comparator;
  the structural comparator scores the *same* s70 dump 231/240 instead of 223/240. A +3-pt jump at
  s80 is the grader, not the policy.
* **Two run names, two step numberings.** Steps ≤91 belong to `mixed_rl_b_512_lr35` (32 NPU);
  the 16-NPU continuation `mixed_rl_s90_16c` restarts at step 1 = old step 91.

## 2. Validation curve (`mixed_rl_b_512_lr35`, 32 NPU)

| step | AIME24+25 | HumanEval | BFCL | mean chars (all sets) |
|---|---|---|---|---|
| 20 | 0.481 | – | – | 26,655 |
| 25 | 0.534 | – | – | 26,171 (AIME-only pass) |
| 30 | 0.474 | 0.963 | 0.929 | 11,317 |
| 35 | 0.485 | 0.938 | 0.921 | 12,460 |
| 40 | 0.515 | 0.950 | 0.929 | 12,296 |
| 45 | 0.457 | 0.946 | 0.942 | 12,974 |
| 50 | 0.495 | 0.954 | 0.933 | 12,526 |
| 55 | 0.495 | 0.938 | 0.925 | 13,005 |
| 60 | 0.501 | 0.950 | 0.925 | 12,151 |
| 65 | 0.514 | 0.938 | 0.929 | 11,303 |
| 70 | 0.523 | 0.938 | 0.929 | 11,393 |
| 75 | 0.522 | 0.946 | 0.958 | 12,527 |
| 80 (data D) | 0.503 | 0.946 | 0.963* | 11,168 |
| 85 | 0.459 | 0.967 | 0.958* | 13,901 |
| 90 | 0.502 | 0.942 | 0.975* | 11,290 |

\* structural BFCL grader.

Reading it: AIME is flat at ~0.50 ± 0.03 from step 50 to step 90 — no accuracy gain to claim from
data C→D inside that window. What did change is measurable only in the failure analysis:

* **loop rate** on AIME samples: 13.8% (s55) → 21.2% (s65) → 16.7% (s70) → **27.5% (s75)**;
  this is what drove `VERL_LOOP_PENALTY 0.2 → 0.5` and then the split `correct 0.15 / wrong 0.5`.
* **loops are recoveries, not just waste:** at s80, 26/240 samples fixed a wrong first `\boxed{}`
  later (net +25 samples ≈ +10 pt pass@1) while 1/240 lost a correct first box. That is why a
  looped-but-correct answer pays a small toll (0.15) instead of the full charge.
* **loops start early:** p50 loop start 19.4k chars = 4,092 tokens vs a training mean of 4,118 —
  the 24,576 cap is not where the behaviour lives (`clip_ratio` 0.0015). Lowering the cap would
  not have fixed it.
* **length vs correctness** (s70, 120 generations): <20k chars 88% correct, 20–40k 39%, 40–60k
  12%, >60k 0%. Length shaping targets sit at the p70 of *correct* answers, not at the mean.

## 3. Training-side trace (selected steps, `mixed_rl_b_512_lr35`)

| step | entropy | grad_norm | reward | resp len | step time |
|---|---|---|---|---|---|
| 25 | 1.279 | 0.111 | 0.654 | 3,254 | 2,490 s |
| 50 | 1.275 | 0.092 | 0.716 | 3,860 | 1,651 s |
| 65 | 1.299 | 0.073 | 0.681 | 3,708 | 1,486 s |
| 80 | 1.242 | 0.111 | 0.698 | 3,858 | 1,552 s |
| 90 | 1.222 | 0.061 | 0.696 | 3,934 | 1,812 s |
| 91 | 1.234 | 0.067 | 0.710 | 4,095 | 1,875 s |

Steps 25–45 ran under different data/bs/lr settings (bs 1024, lr 3.5e-6→1.75e-6); only 50+ is the
final recipe. `critic/rewards/mean` here is the mixed scalar (75% reason + 25% tool) and is not
comparable across data switches.

## 4. 16-NPU continuation (`mixed_rl_s90_16c`)

| point | AIME24+25 | HumanEval | BFCL | note |
|---|---|---|---|---|
| step 0 (merged s90 HF) | 0.514 | – | – | `val_before_train`; own baseline for this run |
| step 1 | – | – | – | lr 3.5e-7 (warmup), reward 0.677, len 4,040, entropy 1.232, 3,112 s/step |

The step-0 AIME number (0.534 / 0.494 per set) differs from the s90 dump (0.515 / 0.490) by ~0.02
— re-merged HF weights plus a fresh sampling seed, inside the stated noise band. Use step 0 of the
new run as its baseline, never the old dump.

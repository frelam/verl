# stage8 — post-OPD post-training recipe (reasoning_rl + tool_rl)

`stage8` is the post-training stage that runs **after** the OPD distillation checkpoint
(`eval_ckpts/opd_merge_step160_*`). It is one mixed GRPO run over reasoning rows and agentic
tool-use rows together, with

* a re-balanced **data plan** (math topic boost → dataset "C", capability increment → "D"),
* a re-designed **reward** (order-preserving loop penalty, per-topic length shaping,
  verifier-health accounting),
* a specific **recipe** (24k responses, Ulysses SP=4, n=16, dual-clip, lr 1.75e-6 + warmup,
  16-NPU cold start),
* seven **verl code fixes** without which the run stalls, silently scores 0, or mis-ranks answers.

"stage8" names the *scheme*, not a single step: OPD (stage ≤7) → **stage8 (this)**.

```
OPD ckpt (step160) ──► stage8 mixed GRPO ──► stage8 ckpt series ──► (next stage)
                       ▲ data C → D        ▲ reward patch
                       ▲ recipe (this dir) ▲ verl code patches
```

Archive **v2, 2026-12-08 16:00 CST**. Supersedes `stage8_20261207.patch` (v1, 2026-12-07 22:11).
Everything here lives on the shared dataset volume (`/opt/huawei/dataset/lhy/...`) and survives
`schedule-train` job restarts.

---

## 1. What v2 changes vs v1

| Area | v1 (2026-12-07) | v2 (2026-12-08) |
|---|---|---|
| Data | dataset C, 56,938 rows, math 34.0% | **dataset D, 58,811 rows, math 36.1%** (`part-05` = 1,873 answer-form + geometry rows) |
| Loop penalty | one fixed −0.2 for any loop (correct 0.8 / wrong −0.2) | **split**: correct-but-looping −0.15 (→0.85), wrong+loop −0.5; floor 0.05 on positive scores |
| Length shaping | wired, targets from stage-6 (never bind) | **per-topic p70 targets from this run's own correct answers**, coef 0.18, max 0.3 |
| Reward auditing | — | `_reward_health` counters (crash/format/unrouted per domain) + `reward_crash_report.py` |
| BFCL grader | substring arg compare (false negatives) | **structural** list/dict/bool compare: 223 → 231/240 on the s70 dump |
| Geometry verifier | one sympy exception class zeroed the row | catch-all → `None` (score 0, counted), 1.0/0.8/0.0/−0.2 ordering unchanged |
| Recipe | 32 NPU, 2 nodes, lr 3.5e-6 | **16 NPU, 1 node, lr 1.75e-6, 10-step warmup, TOTAL_STEPS 52** (cold start from HF, step N == old 90+N) |
| Verl hunks | 7 files (incl. a trainer_base warning removal that is no longer in the tree) | 7 files: the same set **minus trainer_base**, **plus** `torch_functional.py` (1-indexed warmup) |

## 2. What changed vs the OPD-era baseline

| Area | Baseline (OPD phase B / early mixed) | stage8 |
|---|---|---|
| Data mix | 49,186 rows, math 23.6%, geometry 19.2% of math | **58,811 rows, math 36.1%** (of math: geo 32.8% / NT 21.3% / comb 11.9% / algebra 9.8% / other 24.3%) |
| Validation | AIME only, 60 prompts, n=1..4 | **180 prompts**: AIME24+25 (60), HumanEval (60), BFCL (60), n=4 |
| Reward | unbounded n-gram penalty; a correct-but-looping answer could score −1, i.e. below a clean wrong answer | **fixed, split loop penalty + positive floor** (1.0 / 0.85 / 0.0 / −0.5) and a length term that can never invert the ordering |
| Recipe | lr 3.5e-6, n=32, seq-mean-token-mean | **lr 1.75e-6 + 10-step warmup, n=16, token-mean, dual clip 0.2/0.28** |
| Code | — | 7 verl/reward hunks (see §5) |
| Ops | — | guardian, LR-halving cron, resume-from-step, stall watchdog |

## 3. Contents

```
README.md                     this file
DATA_STRATEGY.md              data plan: sources, mix tables, val suite, how to rebuild
recipe.md                     hyperparameters, reward composition, ops schedule, rationale
results/VAL_SUMMARY.md        measurement protocol + the val curve this recipe produced
data/builders/                build_math_boost.py, build_capability_boost.py, build_val_*.py,
                              normalize_val_schema.py, switch_to_c.sh, build_mix_b.py
baseline/                     exp2_env.sh snapshots (pre-n16, 2026-12-05)
opd_merge/ (parent dir)       exp2_env.sh, launch_mixed_rl.sh, relaunch_exp2.sh, reward_mixed.py,
                              bench_rewards.py, length_targets_stage8.json, reward_crash_report.py,
                              watch_exp2.sh, guard_exp2.sh, stall_watchdog.sh, switch_to_*.sh, ...
verl hunks                    the seven code changes, applied by this patch itself
```

**Not shipped on purpose:** the datasets (`opd_merge_c/d/shard`, val parquet, ~1.9 GB), the raw
val dumps and the checkpoints. They live on the shared dataset volume; the builders regenerate
the data, and the numbers are recorded (with their protocol) in `results/VAL_SUMMARY.md`.

## 4. Reproduce

Data is not in this patch; rebuild it first (see `DATA_STRATEGY.md` §6).

```bash
cd /opt/huawei/dataset/lhy/reasoning_RL

# 0) patch: git apply -p1 from the dataset root, or `git apply --stat` to inspect first
#    reasoning_RL/verl        -> git-tracked, applies with git apply
#    tool_rl/verl             -> git-tracked, applies with git apply
#    reasoning_RL/opd_merge/* -> new/updated files, no VCS needed

# 1) data: C (math boost) then D (capability increment) + the 180-prompt val suite
python3 opd_merge/build_math_boost.py --numina-dir <numina_hf/data>
python3 opd_merge/build_capability_boost.py            # --dry-run first
python3 opd_merge/build_val_aime.py
python3 opd_merge/build_val_bench.py
python3 opd_merge/normalize_val_schema.py

# 2) run (canonical config is exp2_env.sh; relaunch_exp2.sh is what the guardian calls)
source opd_merge/exp2_env.sh
bash opd_merge/launch_mixed_rl.sh "$PPO_TOK"
```

## 5. The seven code hunks

| # | file | why |
|---|---|---|
| 1 | `reasoning_RL/verl/examples/reasoning_rl/reward/compute_score.py` | loop-aware, order-preserving repetition penalty; split correct/wrong loop charge; verifier-health counters; `_safe_float_expr` must not abort a geometry row |
| 2 | `tool_rl/verl/verl/trainer/ppo/metric_utils.py` | mixed val sets leave keys absent → all-None `np.mean` killed validation |
| 3 | `tool_rl/verl/verl/trainer/ppo/padding_utils.py` | synthesised padding rows lost `loss_mask` (`KeyError`) → trim the shortfall instead |
| 4 | `tool_rl/verl/verl/trainer/ppo/v1/replay_buffer.py` | DAPO filter must keep agent-loop groups that have no metric key, not raise |
| 5 | `tool_rl/verl/verl/utils/reward_score/prime_code/__init__.py` | `success`/`metadata_list` unbound for wrong solutions → `UnboundLocalError` per wrong rollout |
| 6 | `tool_rl/verl/verl/workers/rollout/llm_server.py` | bounded abort retries: an unsalvageable request used to spin forever and stall a whole step |
| 7 | `tool_rl/verl/verl/utils/torch_functional.py` | 1-indexed warmup lambda: upstream leaves the first update at lr=0 (a wasted 512-prompt step) |

## 6. Where the run and its measurements live

| thing | path |
|---|---|
| training log | `reasoning_RL/logs/mixed_rl_s90_16c.log` (and `...b_512_lr35.log` for steps ≤90) |
| validation dumps | `reasoning_RL/eval_runs/<run>/val_generations/<step>.jsonl` |
| checkpoints (weights + bookkeeping, no optimizer) | `reasoning_RL/checkpoints_mixed_rl/<run>/global_step_*` |
| validated backup | `reasoning_RL/checkpoints_mixed_rl/best_so_far/` |
| LR history / restart bookkeeping | `reasoning_RL/logs/lr_schedule.log`, `logs/.exp2_restart_count` |

## 7. Naming

| Name | Meaning |
|---|---|
| OPD | on-policy distillation that produces the `opd_merge_step160_*` base model |
| **stage8** | this post-OPD scheme: mixed reasoning + tool RL, data D, loop-aware reward, 24k/SP4/n16 + warmup |
| dataset B / C / D | pre-boost (49,186 rows after the 66 held-out val prompts are removed), math-boosted (56,938), capability increment (58,811) |
| `mixed_rl_b_512_lr35` | historical run name (batch 512, lr 3.5e-6 before halving), steps ≤90 on 32 NPU |
| `mixed_rl_s90_16c` | 16-NPU continuation, cold-started from the step-90 HF merge; new step N == old 90+N |

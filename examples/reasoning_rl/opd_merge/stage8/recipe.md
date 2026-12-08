# stage8 recipe

Everything below is the **live, verified** configuration, read back from the trainer's own command
line (`ps -eo args`), not a proposal. Carrier files: `opd_merge/exp2_env.sh` (the only place values
are edited) and `opd_merge/launch_mixed_rl.sh` (translates env into verl overrides).
`relaunch_exp2.sh` is what the guardian executes.

---

## 1. Hardware / parallelism

| item | value | note |
|---|---|---|
| NPUs | **1 node × 16 Ascend910** | 32-card cluster no longer available as of 2026-12-08 |
| trainer | FSDP2 (`actor.strategy=fsdp2`), 1 NPU/rank | |
| sequence parallel | `ulysses_sequence_parallel_size=4` | required by 24k responses |
| `ppo_max_token_len_per_gpu` | **20,480** | = 81,920 / 4 for SP=4; wrong values here OOM or silently drop tokens |
| `log_prob_max_token_len_per_gpu` | 20,480 | same rule |
| rollout engine | vLLM 0.28, `mode=async`, TP=1, `gpu_memory_utilization=0.55` | |
| `max_num_seqs` / `max_num_batched_tokens` | 128 / 32,768 | |
| `max_model_len` | 32,768 | 8k prompt + 24k response |
| grad checkpointing | on, `use_dynamic_bsz=True` | |
| torch compile | `False` in **both** `actor` and `actor.fsdp_config` | the FSDP config has its own flag |

## 2. Batch, length, optimiser

| param | value | Δ vs OPD-era | why |
|---|---|---|---|
| `train_batch_size` | 512 prompts | – | 16 rollouts × 512 = 8,192 trajectories/step |
| `ppo_mini_batch_size` | 128 | – | 4 mini-batches (verl multiplies by `rollout.n`: 2,048 seqs each) |
| `rollout.n` | **16** | 32 → 16 | ~2× speed; GRPO group baseline halves, gradient noise up |
| `max_response_length` | **24,576** | 12k → 24k | at 12k a large share of rollouts was truncated; observed `clip_ratio` now 0.0015 |
| `max_prompt_length` | 8,192 | – | |
| `actor.optim.lr` | **1.75e-6** | 3.5e-6 → 1.75e-6 at step 40 | keep `lr × grad_norm` in 1.5e-7–4.5e-7 |
| `actor.optim.lr_warmup_steps` | **10** | 0 → 10 | see §2.1; needed because no optimizer state is checkpointed, so every resume restarts Adam |
| `weight_decay` | 0.01 | – | |
| `ppo_epochs` | 1 | – | |
| `clip_ratio_low/high` | 0.2 / **0.28** | 0.5 → 0.28 | dual-clip (clip-higher), but 0.5 let the tail drift |
| `loss_agg_mode` | **token-mean** | seq-mean-token-mean → token-mean | see §5 |
| `entropy_coeff` | 0 | – | unregularised; entropy 2.5 → 1.2 over ~90 steps |
| `use_kl_loss` / `use_kl_in_reward` | False / False | – | pure GRPO, no reference model |
| `adv_estimator` | grpo | – | |
| `total_training_steps` | **52** (new numbering) | 142 old | new step N == old 90+N, so 52 covers old 91→142 |

Step time, measured: **3,112 s** at 8,192 trajectories on 16 chips (`gen` 2,257 s, `update_actor`
609 s, `old_log_prob` 207 s). On 32 chips the same shape ran ~1,800 s. Budget ~44 h for the
52-step continuation, of which ~1.3 h/step is generation.

### 2.1 LR warmup

`lr_warmup_steps=10` ramps 0.1×…1.0× of 1.75e-6 over the first 10 training steps (verl steps the
scheduler once per training step, on the last mini-batch). Two reasons it is not optional:
`save_contents=["model","extra"]` means every resume re-initialises Adam's moments, and upstream
`get_constant_schedule_with_warmup` is **0-indexed**, so the first update of a fresh optimizer runs
at `lr = 0` — a fully wasted 512-prompt step with no ramp. Patch 7 makes the lambda 1-indexed;
verified 0.1×…1.0× over updates 1..10, constant after (step 1 logs `actor/lr=3.5e-7`).

## 3. Rollout / agent loop

| param | value |
|---|---|
| `default_agent_loop` | `agentic_agent`, 16 workers |
| `multi_turn.enable` / `format` | True / `hermes` |
| `max_assistant_turns` / `max_user_turns` | 24 / 25 |
| `max_parallel_calls` | 4 |
| `max_tool_response_length` | 2,048, truncated `middle` |
| train sampling | `temperature=1.0, top_p=1.0, top_k=-1` |
| val sampling | `temperature=0.6, top_p=0.95, top_k=20, n=4` |

## 4. Reward (`opd_merge/reward_mixed.py` → `compute_score`)

Router by `data_source`:

* `reason_*` → `verl/examples/reasoning_rl/reward/compute_score.py` (integer/expression
  verification, loop adjustment, length term)
* `bench_code_humaneval` → `bench_rewards.humaneval_score` (execution, `continuous=False`)
* `bench_toolcall_bfcl` → `bench_rewards.bfcl_score` (call-list match / irrelevance = no call)
* agentic tool rows → reward comes from the agent loop (`rm_scores`), no DAPO metric; the wrapper
  returns 0 and never overrides it

## 5. Repetition and length — the two reward changes

**Loop handling.** Old behaviour was an unbounded n-gram penalty: a *correct* answer ending in a
"Wait… Wait…" death loop scored about **−1.0**, i.e. **below a clean wrong answer (0.0)** — the
reward literally taught "commit early, even if wrong". `_find_loop_start` (a token repeated ≥12×
or an n-gram repeated ≥6×) detects the loop and replaces the sum with **one fixed deduction**:

| outcome | score | note |
|---|---|---|
| clean correct | 1.00 | |
| correct + loop | **0.85** | `VERL_LOOP_PENALTY_CORRECT=0.15` — 26/240 samples recovered a wrong first `\boxed{}` into a correct one at s80, 1/240 lost a correct one; the full charge taught early commitment |
| clean wrong | 0.00 | |
| wrong + loop | **−0.50** | `VERL_LOOP_PENALTY=0.5` — loop rate went 16.7% → 27.5% between s70 and s75 |

Positive scores are floored at `VERL_LOOP_POS_FLOOR=0.05`, so a long correct answer can never rank
below a clean wrong one. Detection has 0 false positives on 240 HumanEval outputs.

**Length shaping.** `penalty = min(max, coef × (chars/target − 1))`, applied **only when score > 0**
and floored at `score × (1 − max)` — ordering never inverts and a wrong answer is never rewarded
for stopping early. Targets are per-topic **p70 of the run's own correct answers** at s70
(`opd_merge/length_targets_stage8.json`: geometry 23,415 / number_theory 18,500 / combinatorics
19,118 / algebra 18,711 / other 19,115 chars), `coef 0.18`, `max 0.3`. The stage-6 fallback target
(math 28,683) never bound because correct AIME answers are p50 15.1k chars. Measured with coef 0.18:
correct 15k → 1.00; correct 43k on the 23.4k geometry target → 0.85; wrong at any length → no
penalty. Watch `solved-under-15k` together with
AIME accuracy: length down + accuracy down ⇒ drop `LEN_COEF` to 0.12 or move the target to p80.

**`loss_agg_mode=token-mean`** makes long tails carry proportionally more of the gradient — the
user-chosen substitute for a per-token loop penalty. `seq-mean-token-mean` was tried first
(2026-12-05) and reversed: with failures ~2.6× longer than successes it down-weighted exactly the
trajectories that needed fixing.

**Verifier health.** Every crash/format/unrouted event is counted per domain
(`_reward_health` → `logs/reward_crash/reward_crash_<pid>.json`, one throttled
`[reward-health] …` line every 10 min). Before this, a verifier bug was indistinguishable from a
wrong answer. `reward_crash_report.py` is the reader; the geometry `KeyError: 'cot'` silent-zero
bug was found this way.

## 6. Validation & checkpoints

| param | value |
|---|---|
| `test_freq` / `save_freq` | 5 / 5 |
| `val_before_train` | True |
| `val_kwargs` | `n=4`, `top_k=20`, `temperature=0.6`, `top_p=0.95` |
| `log_val_generations` | 2 (dumps to `eval_runs/<run>/val_generations/<step>.jsonl`) |
| `checkpoint.save_contents` | **`["model", "extra"]`** — weights + bookkeeping, **no optimizer state** |
| `max_actor_ckpt_to_keep` | 3 (does not prune inherited dirs after `resume_path`; prune by hand) |
| `resume_mode` | `resume_path`, or `disable` for a cold start |

## 7. Cold start on 16 NPU (why the run restarted at step 91)

A 32-rank FSDP checkpoint cannot be loaded by a 16-rank world: `load_checkpoint` builds
`model_world_size_16_rank_*.pt` from the *current* world size and this build has no resharding
path, so the run dies with `FileNotFoundError`. The fix is to merge to HF first
(`python -m verl.model_merger merge --backend fsdp`, which reads the mesh from the shards) and
cold-start from that `MODEL_PATH` with `resume_mode=disable`. Tokenizer sha256 of the merge matches
`opd_merge_step160_hf`, so the data/reward stack is unchanged. **Step numbering restarts**: new
step N == old step 90+N; checkpoints and val dumps start at 5, 10, …

## 8. Things tried in stage8 that did NOT survive

| attempt | outcome |
|---|---|
| DAPO `algorithm.filter_groups` (`metric=score`, `max_inflight_gen_batches=2`) | conceptually right — 42% of groups are zero-variance and were refilled (512 → 1,488 prompts) — but the TransferQueue dies on the enlarged batch: `get_data failed … num_samples=1488 … RuntimeError`. Disabled (`FILTER_GROUPS=0`); the block stays in `launch_mixed_rl.sh`. |
| `replay_buffer` raising on groups without the DAPO metric | replaced by "keep the group" (patch 4) — mixed batches legitimately contain agent-loop rows without that metric. |
| synthesised padding rows for a short batch | replaced by trimming the tail (patch 3); the template lost `loss_mask`. Root cause still open upstream. |
| unbounded n-gram penalty | replaced by the fixed split loop penalty (§5); it inverted the correctness ordering. |
| `seq-mean-token-mean` | reversed to `token-mean`; it down-weighted long failing trajectories. |
| lr 3.5e-6 / clip_high 0.5 at bs 1024 | entropy drifted up (1.64 → 2.25) and length +27% with flat reward; came back to bs 512, lr 1.75e-6, clip 0.28. |

## 9. Ops schedule

| when | what | how |
|---|---|---|
| every 3 min | guardian: restart trainer if gone, resume from **newest** ckpt, circuit-break after 3 failures | `watch_exp2.sh` (canonical config from `exp2_env.sh`) |
| every 15 min | revive the guardian itself | cron `exp2_guard_supervisor` (silent when healthy) |
| step 40 (historical) | LR halved 3.5e-6 → 1.75e-6 | `halve_lr_at_step.sh` |
| step 30 / 80 (historical) | switch data C / D | `switch_to_c.sh`, `switch_to_d.sh` |
| on demand | replay from a specific step | put `RESUME_FROM=<ckpt>` into `exp2_env.sh`, then `clear_resume_from.sh` (cron) removes it once a newer ckpt exists |
| stall watch | kill + resume if a step's rollout stops progressing (bounded aborts notwithstanding) | `stall_watchdog.sh` |

Restart bookkeeping lives in `logs/.exp2_restart_count`, LR history in `logs/lr_schedule.log`.

## 10. Reproduce the launch

```bash
cd /opt/huawei/dataset/lhy/reasoning_RL
source opd_merge/exp2_env.sh
bash opd_merge/launch_mixed_rl.sh "$PPO_TOK"        # or relaunch_exp2.sh, which picks the resume path
```

Verify with:

```bash
ps -eo args | grep -o 'loss_agg_mode=[^ ]*\|rollout.n=[^ ]*\|optim.lr=[^ ]*\|lr_warmup_steps=[^ ]*\|length_penalty_coef=[^ ]*\|resume_from_path=[^ ]*'
```

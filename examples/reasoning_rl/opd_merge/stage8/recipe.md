# stage8 recipe

Everything below is the **live, verified** configuration (read back from the trainer's own command
line, see `stage8/stage8_recipe.flat.txt`), not a proposal. Carrier files: `opd_merge/exp2_env.sh` (the only
place values are edited) and `opd_merge/launch_mixed_rl.sh` (translates the env into verl overrides).
Patches: the `opd_merge/exp2_env.sh` hunk in this patch (delta vs the OPD-phase env),
same hunk, second change (delta vs the env just before n=16),
`opd_merge/launch_mixed_rl.sh` (the full launch script; no earlier baseline existed).

---

## 1. Hardware / parallelism

| item | value | note |
|---|---|---|
| NPUs | 2 nodes × 16 Ascend910 = 32 | Ray is told `--resources='{"NPU": 16}'` per node |
| trainer | FSDP2 (`actor.strategy=fsdp2`), 1 NPU/rank | |
| sequence parallel | `ulysses_sequence_parallel_size=4` | required by 24k responses |
| `ppo_max_token_len_per_gpu` | **20,480** | = 81,920 / 4 for SP=4; this is the value that was wrong before |
| `log_prob_max_token_len_per_gpu` | 20,480 | same rule |
| rollout engine | vLLM 0.28, `mode=async`, TP=1, `gpu_memory_utilization=0.55` | |
| `max_num_seqs` / `max_num_batched_tokens` | 128 / 32,768 | |
| `max_model_len` | 32,768 | 8k prompt + 24k response |
| grad checkpointing | on, `use_dynamic_bsz=True` | |

## 2. Batch, length, optimiser

| param | value | Δ vs OPD-era | why |
|---|---|---|---|
| `train_batch_size` | 512 prompts | – | 16 rollouts × 512 = 8,192 trajectories/step |
| `ppo_mini_batch_size` | 128 | – | 4 mini-batches/step |
| `rollout.n` | **16** | 32 → 16 | ~2× speed; GRPO group baseline halves, gradient noise up |
| `max_response_length` | **24,576** | 12k → 24k | 12k truncated 27.5% of rollouts, 24k only 1.7%; AIME 0.3977 → 0.4904 |
| `max_prompt_length` | 8,192 | – | |
| `actor.optim.lr` | **1.75e-6** | 3.5e-6 → 1.75e-6 at step 40 | keep `lr × grad_norm` ≈ 1.5e-7–4.5e-7 |
| `weight_decay` | 0.01 | – | |
| `ppo_epochs` | 1 | – | |
| `clip_ratio_low/high` | 0.2 / 0.28 | – | dual-clip (clip-higher) to keep exploration |
| `loss_agg_mode` | **token-mean** | seq-mean-token-mean → token-mean | see §5 |
| `entropy_coeff` | 0 | – | |
| `use_kl_loss` / `use_kl_in_reward` | False / False | – | pure GRPO, no reference model |
| `adv_estimator` | grpo | – | |
| `total_training_steps` | 142 | derived | 1 epoch = 56,938 rows / 512 ≈ 112, + 30 to cover ramps |

Step time on 32 NPUs: **31–33 min** (n=16, no group filtering). With n=32 it was 57 min.

## 3. Rollout / agent loop

| param | value |
|---|---|
| `default_agent_loop` | `agentic_agent`, 32 workers |
| `multi_turn.enable` / `format` | True / `hermes` |
| `max_assistant_turns` / `max_user_turns` | 24 / 25 |
| `max_parallel_calls` | 4 |
| `max_tool_response_length` | 2,048, truncated `middle` |
| train sampling | `temperature=1.0, top_p=1.0, top_k=-1` |
| val sampling | `temperature=0.6, top_p=0.95, top_k=20, n=4` |

## 4. Reward (`opd_merge/reward_mixed.py` → `compute_score`)

Router by `data_source`:

* `reason_*` / math → `verl/examples/reasoning_rl/reward/compute_score.py`
  (integer/expression verification, plus the loop-aware repetition adjustment in §5)
* `bench_code_humaneval` → `bench_rewards.humaneval_score` (execution, `continuous=False`)
* `bench_toolcall_bfcl` → `bench_rewards.bfcl_score` (call-list match / irrelevance = no call)
* agentic tool rows → reward comes from the agent loop (`rm_scores`), no DAPO metric

## 5. Repetition handling — the stage8 reward change

Old behaviour: an unbounded n-gram penalty. A *correct* answer that ended in a death loop scored
about **−1.0**, i.e. **below a clean wrong answer (0.0)** — the reward literally taught "commit
early, even if wrong". Measured loop incidence on AIME val: 13.8% at step 55, 21.2% at step 65.

stage8 behaviour (`compute_score.py`, patch 01):

* `_find_loop_start` — a token repeated ≥12× consecutively, or an n-gram repeated ≥6×
  (240 HumanEval outputs: 0 false positives).
* when a loop is detected: one **fixed** penalty `VERL_LOOP_PENALTY` (0.2) instead of an unbounded
  sum; a positive score can never drop below `VERL_LOOP_POS_FLOOR` (0.05).
* resulting ordering: clean correct **1.0** > correct+loop **0.8** > clean wrong **0.0** >
  wrong+loop **−0.2**.

Length control: `loss_agg_mode=token-mean` makes long tails carry proportionally more of the
gradient — the user-chosen substitute for a token-level repetition penalty. Watch for length
inflation (it was the reason `seq-mean-token-mean` was adopted earlier); at steps 56–60 length held
at 4.0–4.3k with no drift.

## 6. Validation & checkpoints

| param | value |
|---|---|
| `test_freq` / `save_freq` | 5 / 5 |
| `val_before_train` | True |
| `val_kwargs.n` | 4 |
| `log_val_generations` | 2 (dumps to `eval_runs/<run>/val_generations/<step>.jsonl`) |
| `checkpoint.save_contents` | **`["model", "extra"]`** — weights + bookkeeping, **no optimizer state** |
| `max_actor_ckpt_to_keep` | 3 |
| `resume_mode` | `resume_path` |

Checkpoint rotation deletes the oldest kept checkpoint's shards; a checkpoint that will be resumed
from must be copied outside the rotation set first (`checkpoints_mixed_rl/best_so_far/`).

## 7. Things tried in stage8 that did NOT survive

| attempt | outcome |
|---|---|
| DAPO `algorithm.filter_groups` (`metric=score`, `max_inflight_gen_batches=2`) | works conceptually — 42% of groups are zero-variance and were refilled (512 → 1,488 prompts) — but the TransferQueue crashes on the enlarged batch: `get_data failed … num_samples=1488 … RuntimeError`. Disabled (`FILTER_GROUPS=0` default); the block stays in `launch_mixed_rl.sh` for when the storage path is fixed. |
| `replay_buffer` raising on groups without the DAPO metric | replaced by "keep the group" (patch 02) — mixed batches legitimately contain agent-loop rows without that metric. |
| padding fix for `KeyError: 'loss_mask'` | mitigated (patch 05), root cause still open. |

## 8. Ops schedule

| when | what | how |
|---|---|---|
| every 15 min | guardian: restart trainer if gone, resume from **newest** ckpt | `watch_exp2.sh` + cron `exp2_guard_supervisor` |
| step 40 | LR halved 3.5e-6 → 1.75e-6 | `halve_lr_at_step.sh` (cron, done 11:30) |
| on demand | replay from a specific step | put `RESUME_FROM=<ckpt>` into `exp2_env.sh` (the guardian sources it), then `clear_resume_from.sh` (cron `exp2_clear_resume_from`) removes it once that run saves a fresh ckpt |
| every 60 min | 24k-length sanity monitor | cron `exp2_24k_monitor` |

Restart bookkeeping lives in `logs/.exp2_restart_count`, LR history in `logs/lr_schedule.log`.

## 9. Reproduce the launch

```bash
cd /opt/huawei/dataset/lhy/reasoning_RL
source opd_merge/exp2_env.sh
bash opd_merge/launch_mixed_rl.sh "$PPO_TOK"        # or relaunch_exp2.sh, which picks the resume path
```

Verify with:

```bash
ps -eo args | grep -o 'loss_agg_mode=[^ ]*\|rollout.n=[^ ]*\|optim.lr=[^ ]*\|resume_from_path=[^ ]*'
```

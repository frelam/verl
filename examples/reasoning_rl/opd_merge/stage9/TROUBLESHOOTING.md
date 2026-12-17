# stage9 — diagnosis notes (how each problem was located, and the fix)

Companion to `README.md`. Schematically, no measured numbers (those live with the run:
`logs/mixed_rl_bs512_n16.out`, `checkpoints_mixed_rl/`, `eval_runs/`).

## 1. Config looked right in the launch command but workers ran old values

**Symptom.** Reward-side loop penalty behaved like an old setting; changing env vars in the launch
script had no effect.

**How it was located.** Read `/proc/<pid>/environ` for every process whose cmdline matched
`verl.trainer.main_ppo`, the Ray worker actors (`TaskRunnerV1`, `AgentLoopWorker`, `vLLMHttpServer`,
`RewardLoopWorker`) and compared values. The driver (main_ppo) had the new values, every worker had
the values the Ray cluster's `gcs_server` was started with days earlier. Ray actors do not inherit
the driver's shell env unless it is in `runtime_env`.

**Fix.** Pass reward-affecting env vars through
`+ray_kwargs.ray_init.runtime_env.env_vars.<NAME>=...` in `opd_merge/launch_mixed_rl.sh`
(`VERL_LOOP_PENALTY*`, `VERL_SHORT_CHARS`, and later `VERL_GROUP_LEN_PENALTY*`). Verify by
re-reading `/proc/<worker>/environ` after a restart, not by trusting the launcher's echo.

**Pitfall.** The same class of bug repeated for the group-relative length penalty: it is applied in
`trainer_base._compute_advantage`, which executes inside `TaskRunnerV1`, so its four env vars also
need the `runtime_env` forwarding — otherwise the metrics (`group_len_pen/*`) never appear at all.
Use "metric absent" as the detector: an env-gated feature that should print metrics and prints none
is almost always this bug.

## 2. "We filtered difficulty before, why are there still many all-0 / all-1 groups?"

**How it was located.**
1. Re-read the filter builder: `build_filtered_mix.py` keeps `signal` (0 < p_hat <= 0.70) 100 %,
   `mid` (p_hat = 0.75) 100 %, but intentionally keeps `REPLAY_EASY` / `REPLAY_HARD` ≈ 7.5 % of the
   all-correct / all-wrong prompts as replay data (the scheme the user asked for).
2. Recomputed the verdict distribution of the *current* pool by joining `rft/full_probe_n4.jsonl`
   (`task_id` per prompt, n=4 binary outcomes) against the dataset rows' `extra_info.task_id`.
   Result: ~75 % of the rows were signal/mid (100 % kept) and ~25 % were easy/hard that the 7.5 %
   rule could not remove. The pool had gotten worse because the earlier step was: keep all
   `reason` rows when dropping the `tool` rows — the tool share had been ~25 %, so easy/hard became
   ~18 % of the remaining pool, not the 13 % originally designed.
3. Predicted the group-level zero-variance rate from `p_hat`: at n=8 a prompt with p=1.0 or p=0.0 is
   always constant, a p=0.75 prompt is constant ≈ 10 % of the time, a signal prompt ≈ 5 %. Expected
   ~30 % constant groups vs the evicted-group metric in `logs/...out` (`filter_groups/evicted_samples`
   / 256): consistent.

**Fix.** `opd_merge/build_math_inf.py` rebuilds the pool dropping every easy/hard row:
`data/opd_merge_m_math_inf` (same 9 shard names/schema as the source). `exp2_env.sh` points
`DATA_DIR/SH/TRAIN_FILES/DATA_ROWS` at it and `TOTAL_STEPS` at resume + one epoch.
Runtime filter stays on as the backstop: `DAPO_REFILL_FRAC=1.0` lets the bounded sampler evict and
refill up to one batch worth of constant groups per step.

## 3. "Why does rollout count more than batch size?"

**How it was located.** Read `verl/trainer/ppo/v1/replay_buffer.py` and `agent_loop_tq.py`:
the `pending / running / finished / failure` line counts **prompt groups (uid)**, and each prompt
spawns `rollout.n` trajectories. With DAPO group filtering enabled, the bounded sampler evicts
zero-variance groups and refills up to `DAPO_REFILL_FRAC * train_batch_size` per step, so the
number of prompt groups touched per step is up to ≈ 1.5× batch size. `filter_groups/evicted_samples`
and `filter_groups/discarded_surplus_samples` in the metrics line are the evicted/refilled counts.

**Fix / guard.** `opd_merge/bounded_filter_sampler.py` (`BoundedFilterReplayBuffer`) caps the
evictions (an unbounded refill had blown up TransferQueue storage earlier). It reads the filter env
vars itself because `trainer_base._build_replay_buffer` only forwards the filter config when the
sampler class is the built-in `ReplayBuffer`.

## 4. Resume after swapping the dataset: `StopIteration` in the dataloader, 3 crashes in a row

**Symptom.** After pointing `TRAIN_FILES` at the new smaller pool and restarting from the last
checkpoint, the trainer died immediately, three times; the guardian then slept in a "circuit
break after 3 restarts without a healthy hour".

**How it was located.**
1. Read the guardian log: "trainer not running", attempt count, circuit-break message.
2. `grep` the trainer log for the failure: `StopIteration` raised while restoring
   `torchdata.stateful_dataloader` iterator state from `<ckpt>/global_step_25/data.pt`.
3. Inspected `data.pt`: `_sampler_iter_yielded = 10846` (old pool 13,734 rows) while the new pool has
   10,276 rows — restoring a sampler position beyond the end of the new pool raises on the next batch.

**Fix.** `SKIP_DATALOADER_RESUME=1` (env) is honoured by `trainer_base.py` and
`fully_async_rollouter.py`: skips loading `data.pt` and starts the new pool from the top. For the
already-committed checkpoint the stale `data.pt` was moved aside (`data.pt.bak_old_dataset`);
existing resume checkpoints saved without `data.pt` print "No dataloader state found … start from
scratch". Also reset the guardian's restart counter file (`logs/.exp2_restart_count`) and re-launch
`watch_exp2.sh` after the circuit break instead of waiting out its 30-minute sleep.

## 5. Validation answers truncated at 24,576 tokens

**How it was located.** Measured the validation token distribution from a previous val dump: a
non-trivial fraction of AIME responses ended exactly at `response_length=24576`, i.e. truncated.
The trained model's max positions is 262144 (YaRN), so the cap was a recipe choice, not a model
limit.

**Fix (val only, training stays 24k).** `SamplingConfig.response_length` (default 0 = use training
value); `VAL_RESPONSE_LENGTH=32768`. Three places had to agree or vLLM still clamped to 24k:
1. agent-loop worker passes `_validate` to the loop instance (attribute, not kwargs, so it does not
   leak into stored sample fields);
2. the loop widens `self.response_length` and passes an explicit per-turn `max_tokens`;
3. `_agent_loop_postprocess` pads the validation batch to `max(train_len, val_len)` — padded
   response tensors must be as wide as the longest validation answer;
4. `rollout.max_model_len = max(prompt+resp, prompt+val_resp)` so the engine context covers 32k.
`max_num_batched_tokens` stays at the training value; vLLM chunks the prefill, which is slower but
valid (verified by a completed val run).

**Pitfall.** Updating only `val_kwargs.response_length` is not enough: `_pad_token_ids` would
truncate and the server's `max_tokens` stays at the training `response_length`.

## 6. Length penalty design Q&A (kept as-is)

**Question.** rho = 0.25 quantile as baseline, yet `frac_positive = 0.75` — why not 50 %? Is it
using the mean?

**Answer.** `q = torch.quantile(g_len, rho)` is the 25th percentile by design (Eq. 29, MiniMax-M4
Sec 6.2.3). With 8 samples per group exactly 6/8 lie above q_0.25, so `frac_positive` (a fraction
of *rows*) is ~0.75. A median baseline would need rho=0.5.

**Decision.** Penalty applies to both correct and wrong over-long trajectories, with ordering
preserved: correct rows get `min(pen, score)` (never below 0), wrong rows go negative
(`score - pen`). Only the correct-row floor matters for ranking; the extra negative on wrong rows
is intended ("if you're wrong, be wrong quickly"). Rejected: penalising only correct rows.

## 7. Style/loop penalty must not differentiate all-wrong groups

**Symptom (previous lineage).** Long-band accuracy fell while the fraction of floored (>25k)
rollouts grew; the policy was learning "stop thinking".

**How it was located.** GRPO normalises advantage inside the group (`(r - mean)/std`). If wrong
answers carry different rewards (clean wrong 0.0 vs looping wrong -0.08), an all-wrong group has
non-zero variance and emits full-strength gradient: clean wrong gets positive advantage, looping
wrong negative. So unsolvable prompts teach "commit early and stop".

**Fix.** `compute_score.py`: base score == 0 returns exactly 0.0 regardless of text (all-wrong
groups become constant → zero advantage); negative bases (abstention rows = -1) keep their signal;
correct rows still get the loop deduction floored at `_LOOP_POS_FLOOR`. The tightened detector
(markup-normalised word runs, n-gram repeats) replaces the earlier 12x raw-repeat rule that the
model evaded with bold-marked repeats; a 20-word shingle coverage rule was tried and rejected
(flagged too many correct samples that legitimately repeat "Final Answer: \\boxed{}" boilerplate).

**Related length-shaped reward.** `VERL_LOOP_PENALTY` (wrong, short) vs `VERL_LOOP_PENALTY_LONG`
(wrong, long) + `VERL_LOOP_SHORT_CHARS`: a long wrong attempt is usually grinding on a hard
problem, not degenerate repetition; charging both equally suppressed thinking.

## 8. Sign-aware clip instrumentation

**Why.** Asymmetric clip (0.2 low / 0.6 high) means the two advantage signs hit different clip
walls; `actor/pg_clipfrac_lower` alone cannot say which side is clipping. Added
`clip_high_frac / clip_low_frac / adv_{pos,neg,zero}_frac / adv_{pos,neg}_mass /
ratio_{pos,neg}_mean` in `verl/trainer/ppo/core_algos.py`.

## 9. Diagnostics used repeatedly (reusable)

- `check_glp_env2.py`-style script: scan `/proc/*/cmdline` + `/proc/*/environ` for
  `verl.trainer.main_ppo` / `ray::TaskRunnerV1`, print selected env keys; catches stale Ray env.
- `check_zero_var.py`-style script: join `rft/full_probe_n4.jsonl` verdicts onto `extra_info.task_id`
  of the current shards and print the verdict mix + predicted n=8 zero-variance rate.
- `step_table.py`-style script: parse per-step metric lines from the log for a compact table
  (be careful: the log is append-only across restarts, filter by TaskRunner pid or tail offset).
- `inspect_data_pt.py`: `torch.load(ckpt/data.pt, weights_only=False)` prints
  `_sampler_iter_yielded` etc. — quick check before a dataset-swap resume.

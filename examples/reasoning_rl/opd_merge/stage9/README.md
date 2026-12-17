# stage9 — math-only mixed GRPO on 16 NPU (incremental on stage8)

Delta on top of `opd_merge/stage8_20261208.patch` (apply that first, then this patch).
Baseline for the diff: `git HEAD` + stage8 hunks for `tool_rl/verl` and `reasoning_RL/verl`;
`opd_merge/*` files that stage8 created are taken from the stage8 patch itself.

Apply at `/opt/huawei/dataset/lhy`:

    git apply reasoning_RL/opd_merge/stage8_20261208.patch      # if not already applied
    git apply reasoning_RL/opd_merge/stage9_20261217.patch

Docs for the diagnosis section live beside this file: `stage9/TROUBLESHOOTING.md`.

## What changed vs stage8

| Area | stage8 | stage9 |
|---|---|---|
| data | dataset D (58,811 rows, mixed math/code/logic/tool share) | `data/opd_merge_m_math_inf` (10,276 rows): reasoning-only, then row-probe filtered to drop every all-correct / all-wrong prompt |
| reward | loop penalty split correct/wrong; absolute per-source length target | length-aware loop penalty; absolute length penalty off (`LEN_COEF=0`); group-relative over-length penalty on |
| recipe | lr 1.75e-6, bs 512/n16/mini128, warmup 10 | lr 1e-6, betas [0.7, 0.999], warmup 0, bs 256 / n8 / mini 64, top_p 1.0, `raw_logprobs`, token-mean, clip 0.2/0.6 |
| validation | 24k response cap | 24k train, **32k val only** (`val_kwargs.response_length`, engine `max_model_len` 40960) |
| checkpoint | model+extra only | `SAVE_OPTIMIZER=1` (weights + optimizer + extra), `LOAD_OPTIMIZER=0` for a deliberate fresh-moment resume |
| code | — | group-relative length penalty, val-only response budget, bounded DAPO refill sampler, dataloader-resume skip, sign-aware clip metrics, abort retry bound, val metric None guard |

## Features (code)

1. **Group-relative length penalty** — `tool_rl/verl/verl/trainer/ppo/v1/utils.py`
   (`apply_group_relative_length_penalty`) hooked in `trainer_base._compute_advantage`.
   Per prompt group: `pen = min(max_penalty, coef * [len - q_rho(len)]_+ / q_rho(len))`
   with `rho=0.25, coef=0.18, max_penalty=0.3` (env: `VERL_GROUP_LEN_PENALTY*`).
   Applied to the scalar reward at the last valid token; a positive row is floored at 0
   (`min(pen, score)`) so a correct-long row can never rank below a wrong-short row, while a
   wrong-long row goes negative. Metrics `group_len_pen/{mean,max,frac_positive,frac_capped,q_mean}`.
   Because it runs in the `TaskRunnerV1` Ray actor, the launcher forwards the four env vars via
   `ray_kwargs.ray_init.runtime_env.env_vars.*`.
2. **Validation-only response budget** — `SamplingConfig.response_length`
   (`verl/workers/config/rollout.py`, default 0 = use training's). The agent-loop worker tags the
   loop with `_validate`; `single_turn_agent_loop` and `agent_loop_agentic` widen
   `response_length`, pass an explicit per-turn `max_tokens`, and `_agent_loop_postprocess` pads
   the validation tensors to `max(train_len, val_len)`. The launcher sets
   `rollout.max_model_len = max(prompt+resp, prompt+val_resp)`.
3. **Bounded DAPO refill sampler** — `opd_merge/bounded_filter_sampler.py`
   (`BoundedFilterReplayBuffer`): custom sampler that reads the filter env vars itself (the
   built-in buffer forwards them only to its own class) and caps evictions per step at
   `refill_frac * train_batch_size` so TransferQueue storage cannot grow without bound.
4. **Dataloader resume skip** — `SKIP_DATALOADER_RESUME=1` in both
   `verl/trainer/ppo/v1/trainer_base.py` and `fully_async_policy/fully_async_rollouter.py` so a
   resume with a changed train file starts the new pool from the top instead of restoring a
   sampler position beyond the new length.
5. **Sign-aware clip instrumentation** — `verl/trainer/ppo/core_algos.py`
   `actor/clip_high_frac`, `clip_low_frac`, `adv_pos/neg/zero_frac`, `adv_pos/neg_mass`,
   `ratio_pos/neg_mean`.
6. **Stability fixes carried in this patch** (already validated on stage8 runs):
   `metric_utils` None-filter for mixed validation sets, `padding_utils` trim instead of
   synthesising padding rows, `prime_code` `success` initialisation, `llm_server` abort retry cap
   (`VERL_MAX_ABORT_RETRIES`), 1-indexed LR warmup lambda in `torch_functional.py`.
7. **Row-level score logs** — `opd_merge/reward_mixed.py` appends `{task_id, score}` to
   `RFT_SCORE_LOG` for `reason` rows; `agent_loop_agentic.py` appends
   `{task_id, task_type, score}` to `AGENTIC_SCORE_LOG`. Path defaults are fixed (Ray actors do
   not inherit the driver env). `opd_merge/build_math_inf.py` reads the n=4 row probe
   (`rft/full_probe_n4.jsonl`) and rebuilds the dataset without easy/hard prompts.

## Recipe (`opd_merge/exp2_env.sh`, canonical)

- model `eval_ckpts/s90_b65_rft` (RFT merge of step-25 best ckpt), 16 NPU (1 node), SP=4,
  PPO_TOK 20480, prompt 8192 / response 24576 / engine max_model_len 40960.
- lr 1e-6, betas `[0.7, 0.999]`, warmup 0, weight decay 0.01, GRPO, token-mean,
  clip 0.2 (low) / 0.6 (high), temperature 1.0, top_p 1.0, `raw_logprobs`, top_k -1.
- batch: `TRAIN_BATCH_SIZE=256`, `PPO_MINI_BATCH_SIZE=64`, `ROLLOUT_N=8`.
- loop penalty: `VERL_LOOP_PENALTY=0.25`, `_CORRECT=0.08`, `_LONG=0.08`,
  `VERL_LOOP_SHORT_CHARS=10000`; style penalty never applies to a zero base score
  (`VERL_STYLE_PENALTY_ON_WRONG=0`).
- length: absolute `LEN_COEF=0`; group relative `RHO=0.25 / COEF=0.18 / MAX=0.3`.
- filter: `FILTER_GROUPS=1`, `FILTER_GROUPS_METRIC=score`, `FILTER_GROUPS_INFLIGHT=1`,
  `BOUNDED_FILTER=1`, `DAPO_REFILL_FRAC=1.0` (`refill_budget = 256` prompts/step).
- val: `VAL_N=4`, `VAL_TOP_K=20`, `VAL_RESPONSE_LENGTH=32768`, `TEST_FREQ=5`.
- steps: `TOTAL_STEPS=66` (resume at 25 + one epoch over 10,276 rows at bs 256 = 41 steps),
  `SAVE_FREQ=5`, `SAVE_OPTIMIZER=1`, `LOAD_OPTIMIZER=0`.
- guardian: `watch_exp2.sh` with `STALE_MIN=90` (kill threshold 2 ticks), circuit break after 3
  restart attempts without a healthy hour; `DAPO_REFILL_FRAC`/`BOUNDED_FILTER` via launch shell.

## Data

`opd_merge/build_math_inf.py` — reads the n=4 row probe (`rft/full_probe_n4.jsonl`), keeps a
prompt only when its probe verdict is `signal` (0 < p <= 0.70) or `mid` (p = 0.75); drops all
`easy` (all correct) and `hard` (all wrong) prompts. Applied to `opd_merge_m_math`
(reasoning-only rows) → `opd_merge_m_math_inf` (10,276 rows, same 9 shard names and schema).
At n=8 a kept prompt still yields a constant group with low probability; the residual
zero-variance groups are handled by the bounded DAPO filter at runtime.

Not shipped on purpose: the datasets/parquet/row-probe jsonl, checkpoints, val dumps,
`STATE_mixed_rl.md`. Where the run's measurements live:
`logs/mixed_rl_bs512_n16.out`, `checkpoints_mixed_rl/mixed_rl_bs512_n16/`,
`eval_runs/`, `rft/rollout_scores.jsonl`, `rft/agentic_scores.jsonl`.

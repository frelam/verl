# Canonical config for exp2 (mixed-data GRPO).
# 2026-12-10 20:20 — fresh lineage r2n32 after the first RL pass produced no AIME gain:
#   * cold start again from the OPD checkpoint `eval_ckpts/mixed_rl_s90_hf` (step counter back to 0)
#   * rollout n 16 -> 32 (bigger GRPO baseline per prompt), rollout top_p 1.0 -> 0.95
#   * sub-capability increment share 24 % -> 9.6 % (part-06 repeated twice over D: 65,021 rows)
#   * loop penalty is length-aware: wrong+loop costs 0.25 only below 10k chars, 0.08 above
#     (charging long grinding at 0.5 taught the policy to stop thinking; >25k band accuracy fell)
# TOTAL_STEPS 104 = half of the previous 208, which keeps the wall clock near the old plan because
# n=32 doubles generation time per step (128 prompts x 32 = 4096 trajectories per step).
# 2026-12-16 00:05 — top_p 0.95 -> 1.0 for TRAINING rollout: processed_logprobs with top_p<1 returns
# logprobs of a truncated-but-renormalised distribution, i.e. the sampling distribution q != policy p.
# That both injected a definitional train/infer mismatch (-log Z up to 0.051 nats/tok) and, more
# importantly, biased the state-visitation distribution (low-prob tails never sampled) which token-level
# IS cannot correct. Restarting the run cold from MODEL_PATH (old lineage reached AIME 0.506 at step 25).
export RUN_NAME=mixed_rl_bs512_n16
export NNODES=1
export TOTAL_NPUS=16
export MODEL_PATH=/opt/huawei/dataset/lhy/reasoning_RL/eval_ckpts/s90_b65_rft
export ACTOR_LR=1e-6
export OPTIM_BETAS="[0.7,0.999]"
export LR_WARMUP_STEPS=0
# 2026-12-12 (user): asymmetric clipping that favours positive advantages, plus a smaller mini-batch.
# Hypothesis: negative-advantage samples were also suppressing the probability of tokens that were
# correct earlier in the sequence, so the update cancels itself out; a smaller mini-batch with a wider
# positive clip range lets the good tokens move more per step.
export CLIP_LOW=0.2
export CLIP_HIGH=0.6
export POLICY_LOSS_MODE=vanilla
export LOSS_AGG_MODE=token-mean
export TRAIN_BATCH_SIZE=256
export PPO_MINI_BATCH_SIZE=64
export ROLLOUT_N=8
export ROLLOUT_TEMPERATURE=1.0
export ROLLOUT_TOP_P=1.0
export LOGPROBS_MODE=raw_logprobs
# train/infer consistency switches (2026-12-16): defaults = current behaviour. For the A/B test set
# BATCH_INVARIANT=1 (turns on vllm-ascend rl_config.enable_batch_invariant + PIECEWISE cudagraph)
# and/or ENABLE_PREFIX_CACHING=False / ENABLE_CHUNKED_PREFILL=False. ${VAR:-default} form so the
# caller's environment can override.
export BATCH_INVARIANT="${BATCH_INVARIANT:-0}"
export ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-True}"
export ENABLE_CHUNKED_PREFILL="${ENABLE_CHUNKED_PREFILL:-True}"
export ROLLOUT_TOP_K=-1
# DAPO group filtering with a *bounded* refill (see opd_merge/bounded_filter_sampler.py): at most
# DAPO_REFILL_FRAC x batch zero-variance groups are replaced per step; the rest stay in the batch and
# contribute zero advantage. An unbounded refill blew the TransferQueue storage up on 2026-12-04.
export FILTER_GROUPS=1
export FILTER_GROUPS_METRIC=score
export FILTER_GROUPS_INFLIGHT=1
export BOUNDED_FILTER=1
export DAPO_REFILL_FRAC=1.0
# Per-sample (task_id, score) log for data filtering: the rollouts already measure each prompt's
# pass rate, so the dataset can be filtered from what the run has actually seen instead of paying
# for an offline 73k-prompt probe.
export RFT_SCORE_LOG=/opt/huawei/dataset/lhy/reasoning_RL/rft/rollout_scores.jsonl
export VAL_N=4
export VAL_TOP_K=20
export VAL_RESPONSE_LENGTH=32768
export MAX_RESPONSE_LENGTH=24576
export ULYSSES_SP=4
export PPO_TOK=20480
export DATA_SEED=20261215
export DATA_ROWS='10276'
export DATA_DIR=/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf
export SH=/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard
export TRAIN_FILES=/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard/part-00.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard/part-01.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard/part-02.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard/part-03.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard/part-04.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard/part-05.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard/part-06.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard/part-07.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_m_math_inf/shard/part-08.parquet
export VAL_FILES=/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_c/val_aime.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_c/val_humaneval.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_c/val_bfcl.parquet
export TOTAL_STEPS=66
export SAVE_FREQ=5
export SAVE_OPTIMIZER=1
export LOAD_OPTIMIZER=0
export TEST_FREQ=5
export ROLLOUT_GPU_MEM_UTIL=0.55
export ROLLOUT_MAX_SEQS=128
export ROLLOUT_MAX_BATCHED_TOKENS=32768
export AGENT_WORKERS=16
export VERL_LOOP_PENALTY=0.25
export VERL_LOOP_PENALTY_CORRECT=0.08
export VERL_LOOP_PENALTY_LONG=0.08
export VERL_LOOP_SHORT_CHARS=10000
# Group-relative over-length penalty (MiniMax-M4 report Sec 6.2.3 Eq. 29): penalise
# [len - q_rho(len)]_+ within each prompt group instead of an absolute per-source target.
# Applied in trainer_base._compute_advantage, which runs in the TaskRunnerV1 Ray actor: env must
# also be forwarded via ray_kwargs.ray_init.runtime_env.env_vars in launch_mixed_rl.sh.
export VERL_GROUP_LEN_PENALTY=1
export VERL_GROUP_LEN_PENALTY_RHO=0.25
export VERL_GROUP_LEN_PENALTY_COEF=0.18
export VERL_GROUP_LEN_PENALTY_MAX=0.3
# Disable the old absolute per-source length penalty (LEN_COEF=0 -> penalty=0).
export LEN_COEF=0
# Guardian: a stale log is only killed after 2 ticks, so this is the real kill threshold (2x).
export STALE_MIN=90

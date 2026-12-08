# Canonical config for exp2 (mixed-data GRPO, option-B shards). Source this before any
# manual relaunch or guardian restart so the run always comes back with identical settings.
#   source opd_merge/exp2_env.sh && bash opd_merge/relaunch_exp2.sh "$PPO_TOK"
# RESUME_FROM is deliberately NOT set: relaunch_exp2.sh then resumes from the newest
# checkpoint of $RUN_NAME (falling back to the step-20 seed ckpt on the first launch).
export RUN_NAME=mixed_rl_b_512_lr35
export ACTOR_LR=3.5e-6
export CLIP_LOW=0.2
export CLIP_HIGH=0.28
export LOSS_AGG_MODE=seq-mean-token-mean
export TRAIN_BATCH_SIZE=512
export PPO_MINI_BATCH_SIZE=128
export ROLLOUT_N=32
export VAL_N=4
export VAL_TOP_K=20
export MAX_RESPONSE_LENGTH=24576
export ULYSSES_SP=4
export PPO_TOK=20480
export TOTAL_STEPS=117
export SAVE_FREQ=5
export TEST_FREQ=5
export ROLLOUT_GPU_MEM_UTIL=0.55
export ROLLOUT_MAX_SEQS=128
export ROLLOUT_MAX_BATCHED_TOKENS=32768
export AGENT_WORKERS=32

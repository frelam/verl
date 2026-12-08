# Canonical config for exp2 (mixed-data GRPO). Written by switch_to_c/d.sh at steps 30/80.
# Dataset D = C's shards + part-05 (capability increment), 58,811 rows.
# 2026-12-08: single node, 16 NPUs only (the 32-card cluster is no longer available).
# The 32-rank ckpt of global_step_90 cannot be loaded by a 16-rank FSDP (per-rank shard files
# are named model_world_size_32_rank_*.pt and there is no resharding path), so step 90 was
# merged to HF and this run cold-starts from it: new step N == old step (90 + N).
export RUN_NAME=mixed_rl_s90_16c
export NNODES=1
export TOTAL_NPUS=16
export MODEL_PATH=/opt/huawei/dataset/lhy/reasoning_RL/eval_ckpts/mixed_rl_s90_hf
export ACTOR_LR=1.75e-6
export LR_WARMUP_STEPS=10
export CLIP_LOW=0.2
export CLIP_HIGH=0.28
export LOSS_AGG_MODE=token-mean
export TRAIN_BATCH_SIZE=512
export PPO_MINI_BATCH_SIZE=128
export ROLLOUT_N=16
export VAL_N=4
export VAL_TOP_K=20
export MAX_RESPONSE_LENGTH=24576
export ULYSSES_SP=4
export PPO_TOK=20480
export DATA_SEED=20261208
export DATA_ROWS='58811'
export DATA_DIR=/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_d
export SH=/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_d/shard
export TRAIN_FILES=/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_d/shard/part-00.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_d/shard/part-01.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_d/shard/part-02.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_d/shard/part-03.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_d/shard/part-04.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_d/shard/part-05.parquet
export VAL_FILES=/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_c/val_aime.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_c/val_humaneval.parquet,/opt/huawei/dataset/lhy/reasoning_RL/data/opd_merge_c/val_bfcl.parquet
export TOTAL_STEPS=52
export SAVE_FREQ=5
export TEST_FREQ=5
export ROLLOUT_GPU_MEM_UTIL=0.55
export ROLLOUT_MAX_SEQS=128
export ROLLOUT_MAX_BATCHED_TOKENS=32768
export AGENT_WORKERS=16
export VERL_LOOP_PENALTY=0.5
export VERL_LOOP_PENALTY_CORRECT=0.15

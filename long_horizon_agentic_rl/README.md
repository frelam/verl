# 长程 Agentic RL（uni-agent + 黑盒 harness + 昇腾 NPU + Docker sandbox）

在 OPD-merge 后的稠密 4–9B 模型上继续训练 **50–100 轮** 的 agentic 能力（写代码 + terminal 操作）。

本方案的配置审查、数据/奖励取舍和 256K 分阶段运行建议见
[DESIGN_REVIEW.md](DESIGN_REVIEW.md)。其中明确了一个重要边界：`max_turns=100` 是
上限，不等于数据已经覆盖 50 轮任务，正式训练前必须用 pilot rollout 检查真实轮数。

- 框架：[uni-agent](https://github.com/verl-project/uni-agent)（verl 官方长程 agent 训练框架，pinned verl `2bc6ac46`）
- 黑盒 harness：`claude_code`（Claude Code CLI，Anthropic Messages 协议）、`hermes`（NousResearch hermes-agent，OpenAI Chat Completions 协议）——都跑在 sandbox 里，通过 **uni-agent Gateway** 驱动**你自己的模型**，产出 token 级轨迹用于 RL
- 数据：**SWE-reBench**（代码）+ **Terminal-Bench 2.1**（terminal）；reward 用数据集自带 verifier（sandbox 内执行），不加 judge、不加过程奖励
- 环境：昇腾 NPU 集群训练 + 集群自建 Docker sandbox

> 本目录只放我们自己的配置与脚本，**不修改** 仓库既有 `verl/`、`agentic_rl_data/`、`examples/`，也不改 uni-agent 上游代码。

## 目录

```
env/cluster.env.example                     # 所有集群参数占位（复制成 env/cluster.env 后填写）
env/npu_env.sh                              # 昇腾/HCCL/vLLM + Gateway bind（每节点 ray start 前 source）
configs/runtime_env.yaml                    # Ray runtime env（working_dir ./ + pinned verl + swebench）
configs/task_config_claude_code_docker.yaml # claude_code + docker（模板，含 __占位符__）
configs/task_config_hermes_docker.yaml      # hermes + docker（模板）
configs/data_recipe.yaml                    # 数据集 / 划分 / 配比 / 过滤
scripts/render_task_config.py               # 渲染占位符 + 静态/pydantic 校验
scripts/00_preflight.sh                     # S0 预检（fail-closed）
scripts/10_fetch_datasets.py                # S1-a 下载原始数据 + raw_manifest.json（版本/大小/许可）
scripts/01_prepare_data.py                  # S1-b 处理：构建/校验/去重/去污染/同分布留出/配比 + 报告 + images.txt
scripts/11_check_validation.py              # 训练前门禁：重读 parquet 独立校验「val 与 train 同分布」
scripts/02_build_sidecars.sh                # S1 sidecar 镜像
scripts/03_smoke_infer.sh                   # S2 推理冒烟（+ smoke_infer_entry.py 补 NPU device）
scripts/launch_train.sh                     # S3/S4 训练（reasoning_rl 风格：直连已有 Ray 集群）
scripts/04_train_npu_dense.sh               # S3/S4 训练（备选：ray job submit，自带 runtime env）
scripts/05_check_run.py                     # 校验 result.json / trajectory.{json,npz}
```

## 数据集

只收 uni-agent **原生支持**（自带 task + verifier）的数据集，reward 不用自己写。全部在
[configs/data_recipe.yaml](configs/data_recipe.yaml) 里注册，改 `enabled` 即可开关。

| 名称 | 规模 | 场景 | uni-agent task | 默认 | 备注 |
|---|---|---|---|---|---|
| `r2e_gym` | ~4.6K（全集 8.1K / 13 repo） | 代码 | `r2e_gym` | ✅ 训练 | 与 SWE-Bench repo 不重叠；DeepSWE 用它 + 100 轮上限做 RL；镜像 `namanjain12/<repo>_final:<commit>` |
| `swe_rebench` | `nebius/SWE-rebench` filtered | 代码(Python) | `swe_rebench` | ✅ 训练 | CC-BY-4.0；镜像 `swerebench/sweb.eval.x86_64.<id>` |
| `terminal_bench` | 89（2.1） | terminal | `terminal_bench` | ✅ 训练+验证 | **2.0 是同一批 89 题的旧版，别同时启用**；Apache-2.0 |
| `swe_bench_verified` | 500 | 代码 | `swe_bench` | ✅ 离线评测（全量 500，`sample: null`） | 标准评测 |
| `swe_bench_pro` | 731 public | 代码(长程硬) | `swe_bench_pro` | ⬜ 默认关 | 平均改 107 行 / 4.1 文件，最贴近 50–100 轮；需额外 run_scripts；镜像 `jefzda/sweap-images:<tag>` |
| `swe_bench_multilingual` | — | 代码(多语言) | `swe_bench_multilingual` | ⬜ 默认关 | OOD 评测 |
| `swe_rebench_v2` | 32,079（20 语言） | 代码(多语言) | 未适配 | ⬜ 默认关 | schema 与 V1 不同（`image_name`、`install` 变列表、`meta.llm_metadata`），脚本会明确报错 |

**不推荐**：Terminal-Bench 3.0 / 4.0 —— 3.0 起 agent 与 verifier 容器分离、含 GPU/多容器任务，uni-agent 的
`terminal_bench` task（同一 sandbox 内跑 verifier）不支持；4.0 被 Epoch AI 指出约 45% 题目有评分缺陷，不适合当 RL reward。

### 下载与处理

```bash
# 1) 下载原始数据（HF 缓存 / Terminal-Bench 任务树 / Pro run_scripts 都落在 $DATA_DIR/raw/）
python scripts/10_fetch_datasets.py --recipe configs/data_recipe.yaml --data-dir "$DATA_DIR"
#    -> raw/raw_manifest.json：每个数据集的 resolved revision / commit、大小、许可
#    -> Terminal-Bench 优先 harbor CLI，不可用自动回退 GitHub 固定 commit

# 2) 处理
python scripts/01_prepare_data.py --recipe configs/data_recipe.yaml --out-dir "$DATA_DIR"
#    -> train_<name>.parquet / val_<name>.parquet、train_files.txt、val_files.txt
#    -> images.txt（实际用到的 sandbox 镜像，先按需预拉）
#    -> data_report.json（条数、剔除原因与清单、配比、改动行数分布、sha256）
```

处理阶段做的事：行级校验（黑盒 harness 消息约束、task name 必须能在 task config 命中）→ 去重（task+instance_id）
→ **去污染**（训练行与**外部基准**的 instance_id / (repo, base_commit) / repo 冲突即剔除；instance_id 不带任务名，
跨数据集比较 —— 训练来源名 `swe_rebench`/`r2e_gym` 与基准名 `swe_bench` 不同，带名字会让去污染永不触发）→ Terminal-Bench 专项
（剔除 `allow_internet=false`、按行注入 `agent.run_timeout`）→ 配比（`max_share` 确定性截断，**先于留出**）→ **同分布验证留出** → `repeat` 展开。

产物三个清单，含义不同，别混：

| 清单 | 内容 | 用途 |
|---|---|---|
| `train_files.txt` | 训练集 | `data.train_files` |
| `val_files.txt` | **同分布 val**（从训练来源里分层留出） | `data.val_files`（在线验证） |
| `eval_files.txt` | **外部基准**（SWE-Bench Verified / Pro / Multilingual） | 离线评测，分布不同，单独报告（本目录暂未提供离线评测脚本，需自行用 uni-agent 推理入口跑） |

## 验证设计：用真实训练分布来 val

在线验证必须与训练**同分布**，否则验证曲线反映的是分布偏移而不是训练进展。实现方式（[01_prepare_data.py](scripts/01_prepare_data.py) 的 `stratified_holdout`）：

1. **按 repo 分层**：每层配额按层大小比例分配（最大余数法），每层至少留 1 行给训练；
2. **层内按难度等距抽样**：先按 gold patch 改动行数排序，再等距取点，保证留出集的难度分布与该层一致；
3. **按训练配比分配总量**：`validation.in_distribution.total`（默认 96）按各来源 `unique × repeat` 的权重分配，`min_per_source` 保证小来源不会在 val 里消失；`role: both` 的来源（Terminal-Bench）已按固定种子切好 train/val，**不再二次留出**；
4. **确定性**：留出与 `max_share` 截断均无随机数（等距取点），结果完全由输入决定，可复现；只有 Terminal-Bench 的 70/19 切分和外部基准抽样用固定种子 `random.Random(0)`。

外部基准（SWE-Bench Verified 等）**不进在线 val**：它们分布不同，只用于离线评测 + 训练去污染。

门禁（[11_check_validation.py](scripts/11_check_validation.py) 会**重读 parquet 独立复算**，阈值取自 `configs/data_recipe.yaml` 的 `validation.in_distribution`，不信任 01 的报告）：

```bash
python scripts/11_check_validation.py --data-dir "$DATA_DIR"     # 任一门禁不过即非 0 退出
```

| 门禁 | 默认 | 含义 |
|---|---|---|
| `train ∩ val` instance 重叠 | 必须为 0 | 同分布 val 与训练互斥 |
| `train ∩ eval` instance 重叠 | 必须为 0 | 去污染真的生效 |
| train/val 里的 task 名 | 必须在 `task_config_*.yaml` 有条目 | rollout 时找不到 task 会静默 0 分 |
| 来源占比 L1 距离 | ≤ 0.05 | val 的来源配比与 train 一致 |
| val repo 覆盖率 | ≥ 0.90 | val 的题所在 repo 在 train 里出现过（同分布的定义） |
| 难度分桶 L1 距离 | ≤ 0.25 | val 的难度分布与 train 一致 |

**Terminal-Bench 的限制**：只有 89 题且 2.0/2.1 同源，无法同时做训练与独立评测 —— 它的 val 部分属于同分布 val，terminal 能力没有独立基准。要独立 terminal 评测需引入 TB 3.0/4.0（uni-agent 不支持）或自建任务。

镜像预拉：`images.txt` 每行一个镜像（每题数 GB），建议按训练子集挑着拉：

```bash
head -n 50 "$DATA_DIR/images.txt" | xargs -P 4 -I{} docker pull {}
```

版本固定：跑完 fetch 后把 `raw_manifest.json` 里的 `resolved_revision` / `github_commit` 填回 recipe 的
`revision` 字段，后续构建就不会随上游漂移。

## 两个训练启动器怎么选

| | [launch_train.sh](scripts/launch_train.sh)（推荐，reasoning_rl 风格） | [04_train_npu_dense.sh](scripts/04_train_npu_dense.sh) |
|---|---|---|
| 提交方式 | 直接 `python3 -m verl.trainer.main_ppo` + `+ray_kwargs.ray_init.address=auto`，连**已有** Ray 集群 | `ray job submit --working-dir . --runtime-env ...` |
| 依赖注入 | 无：uni-agent / pinned verl / swebench 必须已装在**各节点**环境 | runtime env 里 `pip: swebench==4.1.0` + `PYTHONPATH: verl` |
| 日志 | `tee -a $LOG_DIR/${RUN_NAME}.log`（`PYTHONUNBUFFERED=1`） | Ray job 日志 |
| 适合 | 集群已按 reasoning_rl 的方式跑起来、想沿用同一套习惯 | 需要把依赖随 job 一起分发 |

两者 framework 接线一致，但 **hydra 参数不完全相同**：`launch_train.sh` 额外设了 HF 导出（`save_contents` 含 `hf_model`）、`session_timeout_seconds`、vLLM `weight_nz_mode=0`、`trainer.max_actor_ckpt_to_keep`、`trainer.validation_data_dir`、`use_rollout_log_probs`；env 变量名也不同（`TOTAL_STEPS` / `RUN_NAME` vs `TOTAL_TRAINING_STEPS` / `EXP_NAME`）。
`04_train_npu_dense.sh` 只支持 colocate；**fully async 用 `launch_train.sh`**（见下）。

## Fully async 实验（separate_async）

`launch_train.sh` 支持 `TRAINER_MODE`：

| 模式 | 含义 |
|---|---|
| `colocate_async`（默认） | 训练与 rollout 共用同一批卡，rollout 在 train step 期间 sleep |
| `separate_async` | **fully async**：训练池与 rollout 池物理分开，rollout 持续生成、训练异步消费 |
| `sync` | 同步，调试用 |

```bash
# fully async：训练池 2x16，rollout 池 2x16，权重每 2 个 train step 同步一次
# PARAMETER_SYNC_STEP 必须满足 train_batch_size == PARAMETER_SYNC_STEP * PPO_MINI_BATCH_SIZE（32 == 2 * 16），
# 否则 verl 断言失败；脚本会在启动前 fail-fast
TRAINER_MODE=separate_async \
ROLLOUT_NNODES=2 ROLLOUT_NGPUS_PER_NODE=16 \
PARAMETER_SYNC_STEP=2 \
SESSION_TIMEOUT_SECONDS=6600 \
CONCURRENCY=512 GATEWAY_COUNT=16 \
bash scripts/launch_train.sh
# 注：CONCURRENCY=512 是 4 节点 64 卡的取值；只有 32 卡（训练 16 + rollout 16）时用 64 左右，
# 256 就会 KV 缓存排队 + 沙箱容器过载

# 冒烟（2 step / bsz8 x n2 / 20 轮）
TRAINER_MODE=separate_async ROLLOUT_NNODES=1 ROLLOUT_NGPUS_PER_NODE=8 SMOKE=1 bash scripts/launch_train.sh
```

fully async 相对 colocate 的差异（脚本已自动处理）：

- `trainer.v1.trainer_mode=separate_async` + `separate_async.num_warmup_batches` / `parameter_sync_step`；
- 显式设置 `actor_rollout_ref.rollout.nnodes` / `n_gpus_per_node`（rollout 池），训练池仍是 `trainer.nnodes` / `n_gpus_per_node`；
- `bypass_mode=True` 时额外加 `+actor_rollout_ref.actor.use_rollout_log_probs=True`（官方 dsh recipe 同款）；
- 建议设 `SESSION_TIMEOUT_SECONDS`（> `AGENT_RUN_TIMEOUT` + 评测时间）：不设的话卡死的 session 会一直占并发槽位拖住 batch；
- 并发上限：`max_concurrent_sessions ≤ train_bsz × n × (1 + num_warmup_batches)`，脚本启动时会打印在飞上限；超过只会排队，低于则 rollout 被限流；
- Ray 资源：`AUTO_START_RAY=1` 时若没集群会按**本节点**卡数起 head（`--resources={"NPU": NGPUS_PER_NODE}`，GPU 设 `RAY_RESOURCE_KEY=GPU`）；**其余节点必须手动组网**（`AUTO_START_RAY` 不会自动加入）：
  `ray start --address=<head_ip>:6379 --resources='{"NPU": 16}'`；
- 关键开关通过 `ray_kwargs.ray_init.runtime_env.env_vars.*` 注入每个 actor（`SANDBOX_*`、`TQ_*`、多节点 NPU 的 `NCCL_P2P_DISABLE/SHM_DISABLE`，以及 `HCCL_*` / `VLLM_USE_V1` / `TASK_QUEUE_ENABLE` 等 NPU 开关，避免 worker 节点漏 source `env/npu_env.sh`），并按官方 recipe 的坑预先放好 `TRANSFER_QUEUE_ENABLE=""` 占位、不设 `PYTHONPATH`。设 `RAY_INIT_ENV_VARS=0` 可关闭（退回依赖节点环境）。

## 已验证的约束（改配置前必读）

| 约束 | 说明 |
|---|---|
| 必须用 uni-agent 自带 pinned verl | 本仓库 fork 的 verl 没有 `agent_framework`；用独立 venv，`pip install --no-deps -e ./verl` |
| `separate_async` 断言 | `train_batch_size == PARAMETER_SYNC_STEP × PPO_MINI_BATCH_SIZE`（verl `trainer_separate_async.py`），不满足直接 AssertionError；`launch_train.sh` 启动前会 fail-fast |
| Docker provider **无 reverse tunnel** | 禁止 `sandbox.sandbox_kwargs.proxy_port`（会直接报错）；容器必须能**直连** Gateway，所以每节点要设 `UNI_AGENT_GATEWAY_BIND_ADDRESS`（裸 IP，`ray start` 之前） |
| `sandbox_kwargs` 只吃 DockerSandbox 参数 | `run_args / pull_policy / pull_timeout / start_timeout / docker_binary / container_name`；openyuanrong 的 `env` / `add_to_path` 搬过来会 TypeError |
| `image_mounts` 需要 containerd image store | sidecar 用 `docker run --mount type=image` 挂载；不可用时降级为 `run_args: ["-v", "<共享目录>:/opt/claude-code"]` |
| task config 必须是共享存储绝对路径 | worker 在各自节点 `Path(path).read_text()`，相对路径不可靠 |
| Terminal-Bench 只支持 docker/modal | docker 分支自动追加 `--platform linux/amd64 --cpus --memory --gpus --env`；`allow_internet=false` 的任务会被加 `--network none`，黑盒 harness 无法访问 Gateway → **数据侧剔除** |
| TaskConfig / AgentConfig / SandboxConfig 都是 `extra="forbid"` | 字段拼错会在 rollout 时才炸；`scripts/render_task_config.py` 提前拦住 |
| claude_code / hermes 的消息限制 | claude_code：至多 1 system + 1 user；hermes：至多 system+user 且恰好 1 条 user。`terminal_bench` 条目**不能**写 `prompt_template`（会覆盖数据集提示） |
| hermes 官方只有推理脚本 | 训练启动器由 `launch_train.sh` / `04_train_npu_dense.sh` 提供（framework 接线与 claude_code 相同，只有 task config 不同） |
| tool parser 必须匹配 chat template | `<tool_call>` JSON → `hermes`；`<function=` XML → `qwen3_coder`。不匹配则解析不到工具调用、reward 全 0 |
| reward 链路 | Task 返回 `TaskResult(reward/accuracy/finished)` → `score_from_runner_result` → sparse `rm_scores`；正式默认 `mask_unfinished_episode=False`，让 timeout 轨迹以低 reward 参与学习 |

### 效率与行为惩罚

`scripts/efficiency_reward.py` 在保留 verifier 分数的基础上实现 MiniMax M4 §6.2.3 的联合长度/轮数惩罚。自定义 DAPO reward manager 向 scorer 传入精确的 response token 数和 episode turn 数。惩罚按 task profile 的低分位数基线计算，并受 `C_max` 限幅。对于 `acc < 1` 的样本不施加效率惩罚，以保留二值任务的成功/失败顺序。

profile 位于 `configs/efficiency_penalty.yaml`。默认关闭，需先用 pilot rollout 按任务族和难度校准 `q_length`、`L_norm`、`q_turns`、`N_norm`，再启用。代码会从 patch 改动行数映射到与数据构建一致的难度桶，可用 `task_name:bucket`（例如 `swe_rebench:50-200`）覆盖该任务的默认 profile。Terminal-Bench 没有 patch 时按 task profile 配置。惩罚系数与归一化尺度没有跨任务通用默认值，不应在未看 pilot 分布时直接打开。

行为惩罚接口也接受 `TaskResult.extra_info` 中的 `duplicate_tool_calls`、`invalid_tool_calls`、`broad_search_actions` 和 `repeated_actions` 计数。当前内置任务并非都产出这些计数，缺失字段按 0 处理。因此要启用相应权重前，需在对应 harness/task 增加可验证的事件计数，避免从 assistant 文本猜测调用失败或搜索范围。

## 快速开始（S0 → S4）

```bash
# 0) 一次性准备（集群上）
git clone https://github.com/verl-project/uni-agent.git "$UNI_AGENT_ROOT"
cd "$UNI_AGENT_ROOT" && git submodule update --init --recursive
pip install -e . && pip install --no-deps -e ./verl
pip install swebench==4.1.0 harbor        # harbor CLI 用于下载 Terminal-Bench

# 1) 参数
cd <本目录>
cp env/cluster.env.example env/cluster.env   # 填 MODEL_PATH / REGISTRY / 镜像 / 并行等
set -a; . env/cluster.env; set +a

# 2) 每台节点（ray start 之前）
. env/npu_env.sh                            # 导出 ASCEND/HCCL/VLLM + UNI_AGENT_GATEWAY_BIND_ADDRESS

# 3) S0 预检：全 PASS 才继续
bash scripts/00_preflight.sh

# 4) S1 数据 + 镜像
python scripts/10_fetch_datasets.py --recipe configs/data_recipe.yaml --data-dir "$DATA_DIR"
python scripts/01_prepare_data.py --recipe configs/data_recipe.yaml --out-dir "$DATA_DIR"
python scripts/11_check_validation.py --data-dir "$DATA_DIR"        # 门禁：val 与 train 同分布
head -n 50 "$DATA_DIR/images.txt" | xargs -P 4 -I{} docker pull {}   # 按需预拉任务镜像
bash scripts/02_build_sidecars.sh --only all

# 5) S2 推理冒烟（先 claude_code，再 hermes）
AGENT=claude_code LIMIT=2 bash scripts/03_smoke_infer.sh
AGENT=hermes     LIMIT=2 bash scripts/03_smoke_infer.sh

# pilot 通过后才进入 50+ 轮训练。这里要求至少 30% 的轨迹实际达到 50 轮，
# 避免把 max_turns 上限误当成数据覆盖。
python scripts/05_check_run.py --log-dir "$RUNTIME_DIR/logs/pilot" \
  --min-turns 50 --min-turn-fraction 0.30

# 6) S3 训练冒烟
SMOKE=1 bash scripts/launch_train.sh

# 7) S4 正式训练
bash scripts/launch_train.sh
# 断点续训
RESUME_MODE=resume_path RESUME_FROM_PATH=<ckpt>/global_step_N bash scripts/launch_train.sh
```

### 各阶段验收

| 阶段 | 验收标准 |
|---|---|
| S0 预检 | `00_preflight.sh` 全 PASS（pinned verl、containerd image store、容器可达 Gateway、sidecar 可拉、tool parser 匹配、task config 校验通过） |
| S1 数据 + 镜像 | `raw/raw_manifest.json` 里每个数据集都有 resolved revision/commit；`data_report.json` 的条数/配比/剔除清单符合预期（去污染、`allow_internet=false`、短 `agent_timeout`）；**`11_check_validation.py` 全部门禁 PASS**；`images.txt` 能成功 pull 抽样；sidecar 推送成功。**建议再做一步**：把 `configs/task_config_*` 里某条目的 `run_oracle_solution` 临时置 true 跑 2 题（`terminal_bench` / `r2e_gym` / `swe_rebench` 各试一次），确认 docker 环境与 verifier 有效 |
| S2 推理冒烟 | `05_check_run.py` PASS：scored session 数达标、`trajectory.json` 有 `finished=true`、`trajectory.npz` 里 `prompt_ids/response_ids/response_mask` 非空且 mask 求和等于 `model_token_count` |
| S3 训练冒烟 | 2 step、bsz 8 × n 2、20 轮：无 OOM、梯度正常、`rm_scores` 非全零 |
| S4 正式 | 50–100 轮、先 128K 后 256K：盯 reward 均值（按 `swe_rebench` / `terminal_bench` 拆开）、`num_turns`、达到 50 轮的比例、timeout 比例、`finished=false` 比例、parse error |

## 关键参数在哪改

| 想改什么 | 改哪里 |
|---|---|
| 轮数预算（50–100）、agent 超时 | `env/cluster.env` 的 `MAX_TURNS` / `AGENT_RUN_TIMEOUT`（渲染进 task config） |
| claude 上下文与自动压缩 | `MAX_CONTEXT_TOKENS` / `AUTO_COMPACT_WINDOW`（需 ≤ `MAX_MODEL_LEN`） |
| 训练容量与分阶段长度 | `MAX_MODEL_LEN`、`MAX_PROMPT_LENGTH`、`MAX_RESPONSE_LENGTH`。先 131072 pilot，再 262144 |
| hermes 单轮输出上限 | `MAX_TOKENS_PER_TURN` |
| 镜像 / registry / image_map | `REGISTRY`、`CLAUDE_TOOL_IMAGE`、`HERMES_TOOL_IMAGE`、`SWE_*_IMAGE_PREFIX` |
| 并行与显存 | `TP` / `PP` / `CP` / `GEN_TP` / `ROLLOUT_GPU_MEM_UTIL` / `ROLLOUT_MAX_NUM_SEQS` |
| 并发 | `CONCURRENCY`（≤ `TRAIN_PROMPT_BSZ × N_RESP_PER_PROMPT × (1 + NUM_WARMUP_BATCHES)`）、`GATEWAY_COUNT`、`NUM_AGENT_WORKERS`、`SANDBOX_STARTUP_CONCURRENCY` |
| 数据配比 | `configs/data_recipe.yaml`（`repeat`、`terminal_bench.train_size`、`sample`、`terminal_bench_run_timeout_margin`、`filters.min_terminal_bench_agent_timeout`） |
| 算法 | `ADV_ESTIMATOR` / `LOSS_MODE` / `CLIP_RATIO_*` / `FILTER_GROUPS_METRIC` / `USE_KL_LOSS` / `KL_LOSS_COEF` / `MASK_UNFINISHED_EPISODE` / `TRAJECTORY_SELECTION` |
| 续训 / 导出 HF | `RESUME_MODE` + `RESUME_FROM_PATH`（`RESUME_LOAD_MODEL_ONLY=1` 只加载模型）、`SAVE_HF_MODEL`（默认 1，额外存 `hf_model`） |

## 风险与应对

1. **CPU 架构**：SWE 镜像与 TB 的 `--platform linux/amd64` 在 aarch64 NPU 节点上需要 qemu/binfmt（极慢）。优先让 sandbox 跑在 x86 节点；hermes sidecar 的 Dockerfile 硬编码 x86_64，也必须在 x86 上构建。
2. **containerd image store 不可用** → 用 `run_args: ["-v", "<共享目录>:/opt/claude-code"]`（或 `/opt/hermes`）绑定挂载替代 `image_mounts`，并去掉 `executable_paths`（改为在镜像里预置或用 run_args 里的 `--env PATH=...`）。
3. **Gateway 可达性**：Gateway actor 可能落在任意节点，要求节点间扁平互通；`UNI_AGENT_GATEWAY_BIND_ADDRESS` 必须**每节点各自**设置，且不能写进 Ray runtime_env（本目录脚本已避免）。
4. **`--network none`**：Terminal-Bench 中 `allow_internet=false` 的任务已在 `01_prepare_data.py` 里剔除（配置层无法覆盖 docker 的 `--network none`）。
5. **tool parser / chat template 不匹配** → 全 0 分；`00_preflight.sh` 会从 `tokenizer_config.json` 推断并强校验。
6. **verl 冲突**：独立 venv 只装 uni-agent pinned verl；本仓库 fork 不要装进同一环境。
7. **显存 / CP**：128K 到 256K × 4–9B 需要 `CP ≥ 8` + 全重算 + param/optimizer offload；`OVERRIDE_MAX_POSITION_EMBEDDINGS` 默认开启（把 `max_position_embeddings` 覆盖到 `max_model_len`），若模型已用 rope_scaling 扩过上下文请设为 0。
8. **磁盘与镜像体积**：SWE 镜像单实例数 GB → 预拉子集、定期 `docker system prune`、`SANDBOX_STARTUP_CONCURRENCY` 限流。
9. **超时链**：`sandbox.runtime_timeout` > `agent.run_timeout` + verifier。Terminal-Bench 的 `runtime_timeout` 来自 parquet 行、容器到点即退出，所以 `01_prepare_data.py` 会**按行注入** `agent.run_timeout = min(AGENT_RUN_TIMEOUT, agent_timeout - margin)`，并剔除扣完 margin 仍 < 900s 的题（hermes 需要 >600s 收尾）。
10. **未完成 episode**：正式默认 `MASK_UNFINISHED_EPISODE=False`，timeout 会作为低 reward 参与相对优势。若基础设施失败比例过高，先降并发/加超时或修复镜像，确认环境稳定后再训练。
11. **sidecar 必须挂进每一个 task 条目**（含 `terminal_bench`）：任务镜像里没有 `claude` / `/opt/hermes`，漏挂会退化成安装失败或退出码 127，然后被 task 吞掉 → **静默 0 分**。
12. **image_map 的 tag**：`to` 不带 tag 时 docker 按 `:latest` 解析。私有镜像必须与源镜像同名同 tag 约定；若镜像按官方 openyuanrong 约定打成了 `:v2`，需要把模板里的 `to` 改成 `"<prefix>/**:v2"`。
13. **hermes 的 PATH 覆盖**：Docker 不展开 `$PATH`，`run_args --env PATH=...` 是整体覆盖，所以模板把常见 conda 路径都列全了；SWE 的 reward 评测不受影响（它自己 `source /opt/miniconda3/bin/activate`）。

## 待办 / 未验证

- **尚未在集群上执行过**（开发机是 Windows，无 GPU / Docker / bash）。本机已做的静态验证：
  - `render_task_config.py`：两份 task config 渲染后通过静态校验，并**用真实 uni-agent 的 pydantic 模型按 `run_task` 的 runtime merge 路径校验通过**（swe_rebench / swe_bench / terminal_bench × claude_code / hermes，三个条目都含 sidecar 挂载）；
  - 负面用例已验证会 fail-closed：`proxy_port`、openyuanrong 专用 kwargs、未知 task 字段、`terminal_bench` 写 `prompt_template`、hermes `run_timeout<=600`、未知占位符；
  - `01_prepare_data.py` 的行级校验、`allow_internet=false` 识别、**Terminal-Bench 逐行 `run_timeout` 注入与短超时剔除**，`05_check_run.py` 的正例/负例（mask 求和不一致、缺 npz、scored session 不足）均已用临时脚本跑通；
  - `configs/*.yaml` 结构解析通过；Python 脚本 `py_compile` 通过；
  - 两个训练脚本的 hydra 键已对照 **pinned verl 的 `_generated_ppo_megatron_trainer.yaml`** 与 uni-agent 官方 NPU recipe 逐项核对（`trainer.v1.*` / `transfer_queue.*` / `agent_framework.*` / `rollout_correction.*` / `megatron.*` / `max_actor_ckpt_to_keep` / `validation_data_dir` / `save_contents` 均存在）。
  - **shell 脚本未做 `bash -n`**（本机没有可用 bash），首次在集群上执行请按 S0 → S1 顺序逐步跑。
- 已做过一轮交叉审查并修掉 4 个会导致「静默 0 分 / 参数失效」的问题：`terminal_bench` 条目漏挂 sidecar、`TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT` 导出顺序、训练侧缺 `allowed_request_sampling_param_keys`、Terminal-Bench 行级 `run_timeout` 超过容器寿命。
- `smoke_infer_entry.py` 是对上游 `parallel_infer_verl.py` 的薄包装，只为显式设 `trainer.device=npu`（推理路径主要靠 verl 平台自动探测）；若上游后续暴露该参数，可直接换回上游脚本。
- `10_fetch_datasets.py` / 新版 `01_prepare_data.py` / `11_check_validation.py` **尚未在集群上跑过**（本机无 HF/harbor/docker）。已验证的是：脚本编译通过、recipe 解析通过、纯函数单测通过（行级校验、TB 逐行 `run_timeout` 注入与剔除、`changed_lines`、去重、**分层留出的确定性/配额/互斥/难度分布**），`11_check_validation.py` 用真实 parquet 跑通正例（PASS）与两个反例（`train∩val`、`train∩eval` 重叠均被拦下），以及两份 task config 的 **6 个条目**全部通过真实 uni-agent pydantic 校验。
- 许可待核实：R2E-Gym subset、SWE-bench Multilingual 的 license 字段在 recipe 里是 `null`（`[UNVERIFIED]`），正式使用前请自行确认；Terminal-Bench 2.1 的任务内容带 canary，官方声明不应进入训练语料——用作 RL 环境（不把题面当语料）一般可接受，但请按你们合规要求确认。
- Terminal-Bench 只有 89 题：当前 70 题进训练（repeat 10，目标约 8--12%，最终比例以 `data_report.json` 为准）、19 题进验证（`role: both`，不再二次留出）。不要继续无上限增大 repeat，重复题会过拟合，后续应引入自建 terminal 任务扩量。
- 若需要 process reward / token-level reward，需要按 uni-agent 文档另做 token 对齐的 reward 契约（当前只支持 scalar episode reward）。

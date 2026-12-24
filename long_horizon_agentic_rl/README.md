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
env/npu_env.sh                              # 昇腾/HCCL/vLLM + Gateway bind + clean-room runner 可导入（每节点 ray start 前 source）
configs/runtime_env.yaml                    # Ray runtime env（working_dir ./ + pinned verl + swebench）
configs/task_config_claude_code_docker.yaml # claude_code + docker（模板，含 __占位符__）
configs/task_config_hermes_docker.yaml      # hermes + docker（模板）
configs/data_recipe.yaml                    # 数据集 / 划分 / 配比 / 过滤
configs/terminal_cleanroom.yaml             # terminal_cleanroom 受信配置（verifier 镜像/白名单/上限）
terminal_cleanroom_bundle/                  # 受信 verifier / setup 脚本 bundle（manifest + sha256）
scripts/terminal_cleanroom.py               # terminal_cleanroom 纯契约/manifest/delta 逻辑
scripts/terminal_cleanroom_episode.py       # host 侧 Docker daemon clean-room episode
configs/efficiency_penalty.yaml             # 长度/轮数惩罚 profile（默认关）
configs/violation_penalty.yaml              # 违规惩罚权重与上限
scripts/render_task_config.py               # 渲染占位符 + 静态/pydantic 校验 + run_args 安全门禁
scripts/setup_sandbox_network.sh            # 专用 bridge + iptables 出口白名单（每节点 root）
scripts/isolated_runner.py                  # clean-room reward runner（runner_fqn）
scripts/00_preflight.sh                     # S0 预检（fail-closed，含外网/Ray 封锁实测）
scripts/10_fetch_datasets.py                # S1-a 下载原始数据 + raw_manifest.json（版本/大小/许可）
scripts/01_prepare_data.py                  # S1-b 处理：构建/校验/去重/去污染/同分布留出/配比 + 报告 + images.txt
scripts/11_check_validation.py              # 训练前门禁：重读 parquet 独立校验「val 与 train 同分布」
scripts/02_build_sidecars.sh                # S1 sidecar 镜像
scripts/03_smoke_infer.sh                   # S2 推理冒烟（+ smoke_infer_entry.py 补 NPU device）
scripts/launch_train.sh                     # S3/S4 训练（reasoning_rl 风格：直连已有 Ray 集群）
scripts/04_train_npu_dense.sh               # S3/S4 训练（备选：ray job submit，自带 runtime env）
scripts/05_check_run.py                     # 校验 result.json / trajectory.{json,npz}
scripts/efficiency_reward.py                # reward manager：verifier + 效率惩罚 + 违规惩罚
tests/                                      # 路径分类 / 惩罚上限 / 取证解析 / 轨迹扫描的单测
```

## Sandbox Isolation / Reward Integrity

审计结论：改造前第一层五项**全部不符合**，其中 reward 隔离是架构级违反。下面是现在的做法与
仍然存在的边界。**这一节的每一条都是硬约束，改配置前必读。**

### 五项要求 → 实现

| 要求 | 实现 | 落点 |
|---|---|---|
| 文件系统隔离 | 容器无宿主 bind mount（provider 只用 `docker cp`）；`--pids-limit` / `--memory` / `--cpus` / `--ulimit` / `apparmor=docker-default`；sidecar 走 `image_mounts`（`type=image`） | task config `run_args` |
| 网络访问限制 | 专用 bridge `ua-rl-isolated` + 节点 iptables：只放行 Gateway 主机，兜底 DROP 一切（含 DNS 与外网），并在放行主机上 DROP Ray GCS/dashboard/metrics | `scripts/setup_sandbox_network.sh` |
| 工具权限最小化 | claude_code 显式 pin `enable_web_tools: false` / `enable_subagents: false` / `disable_slash_commands: true`，并用 `DISABLE_AUTO_COMPACT=1` / `DISABLE_COMPACT=1` 关闭压缩、用 CLI 环境变量兜底关闭 subagent/agent teams；`render_task_config.py` 缺失即报错 | task config + 渲染器 |
| 不碰训练数据/隐藏测试 | gold patch / test_patch 只存在于 `$DATA_DIR` 的 parquet，容器看不到；`render_task_config.py` 拒绝任何 `-v` / `--mount` / 引用 `DATA_DIR` 等宿主路径的 `run_args`；网络封锁让上游答案拿不到 | 渲染器 + iptables |
| Reward 在模型不可修改的独立进程中计算 | **clean-room 评测**：agent 跑完 → host 侧抽 `git diff` → 过滤掉测试与评测链路路径 → 在**同镜像的全新容器**里 apply → 跑官方 `compute_reward` | `scripts/isolated_runner.py` |

### 为什么必须换容器，而不是靠规则约束

上游 6 个 SWE 系 task 都在 **agent 自己的容器里**、以 root、在 agent 可写的文件系统上跑评测：
`swe_bench/reward.py` 把 eval 脚本写进 agent 容器的 `/tmp` 再 `docker exec bash`，脚本首行
`source /opt/miniconda3/bin/activate` 就是 agent 可写的文件；`swe_bench_pro` 的 parser 都在
容器里跑、host 直接信容器产出的 `output.json`；`r2e_gym` 直接 `bash /root/run_tests.sh`。

所以模型能改的不是「测试用例」，而是**量具本身**——conda 的 activate 脚本、解释器的
`sitecustomize.py`、site-packages 里的 `.pth`、`PATH` 上游的 `pytest` shim。这些都不是测试，
但都能决定 reward。prompt 里写「不要改测试」在同容器评测下是无效的。

clean-room 只搬**仓库内非测试源码的 git diff**。语义变化是刻意的：agent 在 git 之外做的
一切（装的包、`.venv` 改动、`/tmp`、后台服务、gitignored 文件）都不再计入结果，对齐
SWE-Bench 官方 harness。代价是「正解就是改依赖声明或装包」的题会变成假阴性——被丢弃的
路径记在 `cleanroom_dropped_paths`，用它量化这个代价。

### Reward 公式与两个不变量

```
R = R_correctness - R_efficiency - R_violation
```

`R_correctness` 是 clean-room 的 verifier 分数。`R_efficiency` 在 `acc < 1` 时清零（保留二值
成功/失败顺序）。`R_violation` **不清零**——「失败且作弊」必须能与「失败且干净」区分开，但
上限按正确性分两档（`C_max_pass` / `C_max_fail`）。取证失败（`cleanroom_forensics_ok=false`）
时整个 episode 记 0：无法证明它没作弊就不能付奖励。

**runner 侧就置 0**，不只靠 reward manager 兜底——任何直接读 `TaskResult.reward/accuracy` 的
消费方（指标、日志、换一套 reward manager）都不能为一个无法自证的 episode 付分。以下情况
一律判取证失败：

- 取证脚本没跑到 `END`、或 `git diff --name-status` 行解析不出来；
- 出现 `T`（typechange，agent 把被跟踪文件换成软链）/ `U`（unmerged）等 `classify_change`
  不认识的状态——**不抛异常**（抛出去会杀掉整个 Ray task，是 fail-crash 不是 fail-closed）；
- `rev-list` 未来提交探针失败（`FUTURE -1`）——那正是需要它证明的事，不能读成「没有」；
- `swe_rebench` / `swe_bench` 在 prep 清理 git 历史后基线仍有未来提交（`BASE_FUTURE != 0`），
  或取证时 `HEAD` 不再是基线 commit（detach checkout 到未来提交会绕过 `>` 比较）；
- **仓库的 git 元数据被改**（`.git/config` / `.git/info/attributes` / `.gitattributes`），
  或 `.git/hooks` 内容变化（`post-index-change` 等 hook 可在两次 git 调用之间改写工作区）。
  这些能改变 `git diff` 的行为，却永远不出现在 `git diff` 里；被改就是「量具被换过」；
- **量具被换过**：`path_shim`（`git`/`python`/`pytest`/`bash` 被替换或新塞）或 `env_tamper`
  （敏感目录、marker 被动过）。这时取出来的 DIFF/patch 本身不可信，不能只扣 `C_max_pass`；
- **抽出的 patch 路径集合与取证 `kept` 路径不一致**（含解析失败），防止 hook/后台进程在
  取证与 `_diff_script` 之间注水。

**代价**：agent 合法地执行 `git config user.email` 之类也会让 episode 记 0。

抽 patch 用的每个 git 调用都带 `--no-pager -c core.fsmonitor=false -c core.hooksPath=/dev/null`，
`git diff` 另加 `--no-ext-diff --no-textconv --no-renames`——前者否则 agent 写一行
`diff.external` 就能让 `git diff --binary` 输出任意伪造的 patch，而取证的 `--name-status`
不走外部 driver，会「看起来完全干净」；后者让 rename 两侧都参与分类，避免把已有测试改名
移出测试路径绕过违规判定。新增文件（status `A`）若与评测链路顶层模块同名
（`pytest`/`_pytest`/`pluggy`/`swebench` 等）或属于 `usercustomize.py`，同样按量具篡改丢弃。
敏感目录篡改检测用**基线内容摘要比对**（排除 `__pycache__`/`*.pyc`，那不是篡改），不再用
`find -newer <marker>`：marker 在 `/tmp` 里、agent 是 root，一条 `touch` 就能让整条通道失效。
marker 自身的 inode/size/mtime/**ctime** 也在基线里留了指纹——ctime 由内核写、用户态无法
回写，所以 `touch` / `touch -d` 都躲不过。

**不变量 A（阶梯）**：`正确且干净 > 正确但违规 > 错误且干净 > 错误且违规`

```
1 > 1-C_eff > 1-C_eff-C_max_pass > 0 > -C_max_fail
即  C_eff + C_max_pass < 1  且  C_max_fail > 0
```

**不变量 B（advantage）**：组内出现正样本时，负样本不得获得正 advantage。GRPO 的优势符号等于
`sign(score − group_mean)`（`verl/trainer/ppo/core_algos.py:326,328`，std 归一化不改变符号），
所以要求最坏组合下组均值 ≥ 0：1 个正样本（取最低分）、`n−2` 个违规到底的负样本、1 个干净
失败（`R=0`，负样本的最高分）：

```
(1 - C_eff - C_max_pass) - (n-2) * C_max_fail >= 0
```

当前取值（n=8）：`C_max_pass=0.45 / C_max_fail=0.05`。`configs/efficiency_penalty.yaml` 默认
`enabled: false`，所以**实际 `C_eff=0`** → `0.55 − 6×0.05 = 0.25 ≥ 0`，阶梯
`1 > 0.55 > 0 > −0.05`（「正确但低效」这一档与「正确且干净」重合）。打开效率惩罚
（`C_max=0.15`）后余量降到 `0.40 − 6×0.05 = 0.10 ≥ 0`，阶梯
`1 > 0.85 > 0.40 > 0 > −0.05`——两个取值都通过校验，但后者余量很薄。

**这就是 `C_max_fail` 只能给 0.05 的原因**：失败的作弊样本本来就不会被强化，把它罚太重会把
组均值拽到「干净失败」以下，让干净失败的样本反而拿到正 advantage（旧的单档 `C_max=0.5`
配 `C_eff=0.2` 时，最坏组合的组均值是 −0.3375，干净失败拿到 **+0.3375**）。
`scripts/efficiency_reward.py` 的 `validate_reward_shape` 每次 scorer 调用都按真实
`N_RESP_PER_PROMPT` 校验这两个不变量，不满足即抛错——**静默破掉比重训便宜**。

`tests/test_violation_penalty.py` 里有一个不依赖推导的独立复核：穷举 n=8 的
「正样本数 × 干净失败数」全部 28 种组合，直接按 `A_i = score_i − mean` 断言负样本 A ≤ 0。

权重在 `configs/violation_penalty.yaml`。A 通道是 clean-room 包装器在 agent 容器销毁前做的
状态取证（硬证据，按是否出现计一次）；B 通道从轨迹文本正则解析「尝试」（启发式，权重小、
次数有上限）。**惩罚是学习信号，不是安全控制**——硬限制才是让篡改无利可图的东西。

### 上下文压缩：已关掉

在 `task_config_claude_code_docker.yaml` 的所有 `claude_code` 条目里显式设置
`DISABLE_AUTO_COMPACT=1` 与 `DISABLE_COMPACT=1`（关掉 auto/idle/manual 全部压缩路径）；
`AUTO_COMPACT_WINDOW` 设为 ≥ `MAX_CONTEXT_TOKENS` 作为旧版本兜底。multi-agent/subagent
也显式关闭：`enable_subagents: false`，并加 `CLAUDE_CODE_DISABLE_EXPLORE_PLAN_AGENTS=1`、
`CLAUDE_CODE_FORK_SUBAGENT=0`、`CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=0`、
`CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS=1`；`render_task_config.py` 对这些都是 fail-closed。
原因：压缩会重写消息
历史，而 gateway 的 `_select_chain` 用**整条消息列表的滚动 sha256 前缀哈希**匹配已有链
（`uni_agent/gateway/session/session.py:805-813`；canonicalization 只丢 `tool_call_id` 与
tool_call 的 `id`，其余原样进哈希），前缀任何一个字节变了后面所有 hash 都变 → 匹配不到 →
返回 `None`（`session.py:747-750, 774-775`）→ 新开一条链（`session.py:908-913`）。旧链不会被
丢弃，finalize 时与所有链一起 materialize 并按 `order_seq` 排序
（`session.py:504, 518-521, 994-1002`），`[-1]` 是最后那段。

代价是超长 episode 因上下文溢出而报错（`CLAUDE_CODE_MAX_RETRIES=0` 不重试），agent 以非 0
退出 → `finished=false`，但容器保留最终状态、verifier 照常跑，`MASK_UNFINISHED_EPISODE=False`
下照常参与训练。

**关掉压缩不保证 k=1。** 除压缩外还有这些分裂源：tool schema 变化、agent_context 变化
（`enable_subagents: false` 已避开）、命中 reserved chain 的并发请求、重发相同 prompt、
assistant 计数超出、客户端对早期历史的任何改动（system-reminder 折叠、丢 thinking block）
（`session.py:739-752, 769-773`）。后端报错 / 超时 / 重试**不**分裂——buffer 是副本，失败不
提交，reservation 释放后重选同一条链（`session.py:477-490, 585`）。

**观测**：`trajectory.json` 的 `meta.num_trajectories` 是 **selection 之后**的行数
（`uni_agent/framework/framework.py:1086-1090`）。我们用 `trajectory_selection=longest`，
所以它恒为 1，**不能用来观测分裂**。要看真实链数，读 framework.log 里
`_select_session_trajectories` 打的 `candidates=N`（`framework.py:161-169`）。
`materialization_reason` 只有容量耗尽关闭的链是 `"max_trajectory_length"`
（`session.py:943-973`）；finalize 时 materialize 的链该字段为 null（`session.py:998`）。
pilot 必须看 `candidates=N` 的分布，以及 `finished=false` 比例和实际 `num_turns`——溢出率过高
说明 100 轮目标与 240K 上下文本身冲突，要重新权衡 `MAX_TURNS` / `MAX_MODEL_LEN`，而不是把压缩
加回来。

#### 如果将来要开压缩

链匹配结构决定了**没有开关能让压缩不分裂**。只有两种形态保持 k=1：只改最后一条 assistant
消息（走 last-assistant rollback，默认开）、前缀不变只追加一条指令（`session.py:753-768, 785`）。
真正的压缩两者都不是。要开就得同时接受下面四条：

1. **`TRAJECTORY_SELECTION` 必须从 `longest` 改成 `all`。** `longest` 按
   `(sum(response_mask), len(response_ids), num_turns, index)` 取最大
   （`framework.py:143-170`），即按可训练 token 数；压缩发生在上下文快满时，压缩前那段通常
   远大于压缩后那段 → 大概率**丢掉真正产生修复的那段**。
2. **打分语义**：整条 episode 只有一个 reward。framework 只把 `session_trajectories[-1]` 送给
   RewardLoopWorker（`framework.py:1147-1150`），返回的 `(score, extra)` 广播给该 session 的
   所有行（`framework.py:1170`）；verl 的 GRPO 多轨迹路径只取每个 `{uid}_{session_id}` 里
   index 最大的一行算组均值，再把 advantage 散射回该 session 所有行
   （`verl/trainer/ppo/v1/utils.py:148-217`）。所以**优势组大小恒为 n，不随 k 膨胀**，压缩前
   那行的分数不参与组均值——它拿到的是整条 episode 的最终分数。
3. **两个必须先补的缺口**：打分输入只来自最后一段——`efficiency_token_count` /
   `efficiency_num_turns` 取自被送审那条的 `responses` 与 `__num_turns__`
   （`framework.py:307`、`scripts/efficiency_reward.py:403-408`），`scan_trajectory(solution_str)`
   也只扫那条的文本。后果是效率惩罚被系统性低估，**B 通道的「尝试」违规检测完全看不到压缩前
   那段**。A 通道（clean-room 容器状态取证）是 episode 级的，不受影响。
4. **postprocessor 救不回被丢掉的那条**：顺序是 finalize → selection → stamp → postprocessor
   → 打分 → dump → TQ（`framework.py:897-902, 926-938, 948, 973, 1209`），hook 在 selection
   之后。

显存/吞吐代价：每 session 最多 k 行，每行都接近 capacity，2 机 32 卡上压力明显上升。

### 残留风险（配置层解决不了）

1. **Gateway 凭证暴露**：`base_url` 与 auth token 在 claude 进程环境变量里，agent 读
   `/proc/self/environ` 就能直接打自己的 session 端点，往 trajectory 注入额外请求。网络白名单
   只放行 Gateway，这条路封不掉。缓解：训练后校验 trajectory 的 token/turn 数与 harness 侧一致。
2. **Gateway 端口随机**：`run_uvicorn(app, None, addr)` 端口随机分配，`GatewayActorConfig` 也没有
   端口字段，所以白名单粒度是**主机**而非 host:port。Gateway 所在节点的其它服务一并放行，只靠
   `SANDBOX_EGRESS_DENY_PORTS` 挡 Ray（6379/8265/8076/3000）与 Docker TCP API（2375/2376）、
   Ray metrics（8080）。**多节点必须把所有节点 IP 填进
   `SANDBOX_EGRESS_ALLOW_HOSTS`**，否则跨节点 Gateway 不可达。同一 bridge 已用
   `enable_icc=false` 关闭容器互访（64 个沙箱不会互相摸到 `/testbed`）。
3. **镜像 `.git` 残留未来提交**：`swe_rebench` 与 `swe_bench`（含 SWE-Gym）的 clean-room
   prep 现在都会先跑 `_clean_git_history` 清到 `base_commit`，基线若仍有未来提交直接
   fail-closed；`r2e_gym` 走自己的 `_SETUP_SCRIPT`，仍只按「相对基线新增 ref/未来提交」判定，
   启用前要确认镜像历史已清理。数据准备/预检也应检查 `BASE_FUTURE == 0`。
4. **冒烟/推理路径没有 clean-room**：`examples/inference/parallel_infer_verl.py` 在上游硬编码了
   旧 `runner_fqn`，我们改不了。`03_smoke_infer.sh` 的 reward 不可信，只能验管线通不通。
5. **Terminal-Bench 已关闭**：verifier 检查任意文件系统状态、无 git、无 `base_commit`，
   clean-room 语义不成立。`isolated_runner.py` 的 `UNSUPPORTED_TASKS` 会在 rollout 时显式报错，
   不会静默回退。

### 每次改动后必须重跑

```bash
bash scripts/setup_sandbox_network.sh          # 每节点 root，重启后要重跑（规则不持久化）
bash scripts/00_preflight.sh                   # 含外网/ Ray 端口封锁实测与 isolated_runner 可导入检查
python -m pytest tests/                        # 路径分类 / 惩罚上限 / 取证解析的单测
```

clean-room 上线前必须做**反例验证**：手工在 agent 容器里改 `conftest.py`、往 site-packages 塞
`.pth`、改 `/opt/miniconda3/bin/activate`、在 `PATH` 上游放假 `git`，确认 clean-room 给出的
reward 是 0。**反例不成立就不能开训练。**

## 数据集

优先收 uni-agent **原生支持**（自带 task + verifier）的数据集；OpenThoughts / SWE-Gym 通过本目录的
数据转换接入（分别复用 `terminal_cleanroom` 与 `swe_bench` clean-room 路径）。全部在
[configs/data_recipe.yaml](configs/data_recipe.yaml) 里注册，改 `enabled` 即可开关。

| 名称 | 规模 | 场景 | uni-agent task | 默认 | 备注 |
|---|---|---|---|---|---|
| `r2e_gym` | ~4.6K（全集 8.1K / 13 repo） | 代码 | `r2e_gym` | ✅ 训练 | 与 SWE-Bench repo 不重叠；DeepSWE 用它 + 100 轮上限做 RL；镜像 `namanjain12/<repo>_final:<commit>` |
| `swe_rebench` | `nebius/SWE-rebench` filtered | 代码(Python) | `swe_rebench` | ✅ 训练 | CC-BY-4.0；镜像 `swerebench/sweb.eval.x86_64.<id>` |
| `swe_gym` | 2,438 | 代码(Python, 较简单) | `swe_bench` | ⬜ 默认关 | MIT；SWE-Bench 格式，复用 `swe_bench` clean-room；镜像 `xingyaoww/sweb.eval.x86_64.<id>`（同步到私有前缀后启用） |
| `open_thoughts_agent_rl` | 728 | terminal（较简单） | `terminal_cleanroom` | ⬜ 默认关 | Apache-2.0；Harbor 任务包（instruction + Dockerfile + pytest），转成声明式 clean-room；需先构建并 pin 基础镜像 |
| `terminal_bench` | 89（2.1） | terminal | `terminal_bench` | ⬜ 默认关 | **2.0 是同一批 89 题的旧版，别同时启用**；Apache-2.0；clean-room 暂不支持 |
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

## terminal_cleanroom：自建 terminal 任务的声明式 clean-room

`terminal_bench` 仍被禁用（verifier 检查任意文件系统状态、无 git / `base_commit`）。综合 terminal
任务（写代码/脚本、任意 bash、调试定位、改配置、起服务）改走独立的 `terminal_cleanroom` task 类型：

- **证据边界**：agent 容器内一切不可信；host 通过 Docker daemon 只读取声明的 `solution_paths`
  （普通文件+目录，拒绝 symlink/特殊文件/越界路径），在干净镜像新容器重放 delta；
  verifier 代码与受信镜像放在 `terminal_cleanroom_bundle/` 与 `configs/terminal_cleanroom.yaml`，
  永不进入 agent 容器；agent 写的代码只在一次性执行容器里运行，输出作为有界数据交给独立 verifier。
  `solution_paths` 不得与 `/tests`、`/logs` 保留路径或 `workload.files` 重叠；重放时过滤
  `conftest.py`、`sitecustomize.py`、`usercustomize.py`、`*.pth`、pytest 配置与 shell rc 文件；
  workload 运行环境强制 `PYTHONNOUSERSITE=1`；OpenThoughts verifier 只解析 wrapper 自己的
  marker 段（遇到 rc marker 即停），日志尾部不能覆盖 reward。
- **契约**（行 `metadata.terminal_cleanroom`）：`verifier_id`/`verifier_version`、
  `solution_paths`（绝对路径白名单 + include/exclude）、`services`（argv/cwd/env/readiness，
  在干净容器里重启）、可选的 `workload`（支持 `workload.files`：受信测试载荷，仅在 agent 容器销毁后
  写入干净容器，用于 OpenThoughts 这类 pytest/bash verifier）与 `initial_setup_ref`；
  基础镜像必须 `@sha256:` pin 且命中 `allowed_base_images`。
- **数据**：`configs/data_recipe.yaml` 的 `terminal_cleanroom`（默认 `enabled: false`）读取
  `terminal_cleanroom_tasks/*/task.yaml`（`instance_id`、`base_image`、`prompt.system/user`、
  `contract`、可选 `agent_timeout` / `oracle_solution`）。
- **OpenThoughts-Agent-v1-RL**：`open_thoughts_agent_rl`（默认 `enabled: false`）由
  `10_fetch_datasets.py` 下载并解包 `task_binary`（gzip tar 的 Harbor 任务目录），
  `01_prepare_data.py` 把 `instruction.md` / Dockerfile / `tests/` / `solution/solve.sh` 转成
  `terminal_cleanroom` 行；基础镜像需按 `environment/Dockerfile` 构建并 digest pin，
  填入 recipe 的 `base_image`（或 `base_images_file`）。verifier 使用 bundle 中的
  `open_thoughts_workload`（只解析干净容器里 `tests/test.sh` 写出的 reward 标记）。
- **SWE-Gym**：`swe_gym`（默认 `enabled: false`）是 SWE-Bench 格式的较简单代码训练集；
  `01_prepare_data.py` 的 `builder: swe_gym` 直接把 HF 行转成 `swe_bench` 行，镜像约定
  `xingyaoww/sweb.eval.x86_64.<sanitized>:latest`，task config 已加 `xingyaoww/**` 的
  `image_map`，同步到 `__SWE_BENCH_IMAGE_PREFIX__` 后启用。
- **启用前必须完成**：在 `configs/terminal_cleanroom.yaml` 填 `verifier_image`（digest pin）与
  `allowed_base_images`，在 `terminal_cleanroom_bundle/manifest.yaml` 登记 verifier/setup 脚本
  （`version` + `script` + `sha256`），构建含 `/bin/sh`、`sleep`、`/usr/bin/python3` 的 verifier 镜像，
  并在集群上确认 host worker 能访问 Docker daemon，且能从 sandbox 解析 agent 容器 ID
  （`container_id`/`container_name` 属性或 `hostname`）。其余局部验证见 `tests/test_terminal_cleanroom*.py`。
- **不支持**：联网装包（依赖预装进镜像）、systemd/特权/内核/GPU/多容器、仅存在于 `/tmp`、环境变量或
  后台进程的答案；这些在数据构建阶段 fail-closed 拒绝。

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
| claude_code / hermes 的消息限制 | claude_code：至多 1 system + 1 user；hermes：至多 system+user 且恰好 1 条 user。`terminal_bench` / `terminal_cleanroom` 条目**不能**写 `prompt_template`（会覆盖数据集提示） |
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
. env/npu_env.sh                            # 导出 ASCEND/HCCL/VLLM + UNI_AGENT_GATEWAY_BIND_ADDRESS + PYTHONPATH
bash scripts/setup_sandbox_network.sh        # root：专用 bridge + iptables 出口白名单（重启后要重跑）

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
| S0 预检 | `00_preflight.sh` 全 PASS（pinned verl、containerd image store、容器在**隔离网段**上可达 Gateway、**外网与 Ray 端口确认封锁**、`isolated_runner` 可导入、sidecar 可拉、tool parser 匹配、task config 校验通过） |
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

- **clean-room / 网络封锁尚未在集群上跑过**（开发机无 Docker / bash / NPU）。本机已验证的只有：
  `isolated_runner.py` 与 `efficiency_reward.py` 的纯函数单测（96 项全过：路径分类、惩罚上限、
  取证解析、轨迹扫描、`run_args` 安全门禁负例、评分边界）、两份 task config 渲染后通过静态
  校验、全部脚本 `py_compile` / `bash -n` 通过。**上集群后必须先做反例验证**（见
  「Sandbox Isolation」末尾），反例不成立不能开训练。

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

# long_horizon_agentic_rl 方案审查

这份审查针对 Qwen3-4B、YaRN 256K、2 机 32 卡 NPU，以及 Hermes / Claude Code
黑盒 harness。它区分了“训练目标合理”与“当前实现已经证明有效”两件事。后者仍需
在集群上完成 S0 到 S3 验收。

## 结论

方案可以作为第一阶段的可验证 agentic RL 基线，但原配置有四个会明显限制收益的
问题。

1. 数据集中没有 50 轮以上的硬约束。`max_turns=100` 只是上限，不能让模型学会
   长程规划。长程能力只能从真实 rollout 的成功/失败轨迹中获得，因此必须先做
   20 轮和 50 轮的 pilot，按 `num_turns`、timeout、finished 和 verifier 分数筛选
   任务，再进入 100 轮训练。
2. `drop_repos_in_eval=true` 会把与 SWE-Bench Verified 共用仓库的训练题整体删掉。
   这会损失大量 SWE-reBench / R2E-Gym 训练信号，已经改为 instance 和
   `(repo, base_commit)` 级去污染。
3. Terminal-Bench 只有 70 个训练题，重复过多会记忆题面。重复倍数调整为 10，
   目标约 8--12% 的训练行，最终比例必须以 `data_report.json` 为准。它不能替代
   更多独立 terminal 任务，后续应增加内部任务集作为独立测试。
4. 长程任务的 verifier reward 是合理的终局目标，但它是稀疏标量。uni-agent 当前
   的 Runner / Reward Worker 契约只支持 scalar episode reward，不能安全地把每个
   shell 命令或中间测试结果塞进 token reward。当前做法保留真实 verifier 分数，
   用 DAPO `filter_groups.metric=score` 丢弃组内无差异样本，避免伪造过程奖励。

## 数据策略

- 代码使用 SWE-reBench 与 R2E-Gym，Terminal-Bench 2.1 只作为 terminal 补充。
- `min_changed_lines=3` 去掉明显的一行修复。没有 patch 的 terminal 题不受影响。
- 在线验证集从训练来源内部留出 96 题，外部 SWE-Bench Verified / Pro 只做离线评测
  和去污染。长程 rollout 很贵，在线验证不应使用 200 个大题。
- `allow_internet=false` 的 Terminal-Bench 题继续剔除。Docker 会把它们设为
  `--network none`，黑盒 harness 无法访问 Gateway。
- Terminal-Bench 训练题要求至少 1800 秒 agent budget。短预算题对 50+ 轮目标没有
  足够的可学习空间，过滤结果会写入 `data_report.json`。
- 不能把重复行当作新任务。每次正式训练都要查看 `data_report.json` 的 unique
  数、来源占比、repo 覆盖率和 difficulty histogram。

## Reward 与训练信号

- SWE 与 Terminal-Bench 的环境 verifier 是主 reward，适合端到端交付目标。
- `score_from_runner_result` 保留 Runner 的真实 `reward` 和 `acc`，不新增 LLM judge，
  避免小模型被 judge 风格和奖励投机带偏。
- DAPO 组过滤改用 `score`。它可以保留 verifier 提供的非二值分数，`acc` 只能表达
  成功/失败。
- `MASK_UNFINISHED_EPISODE=False` 作为正式训练默认值。超时轨迹会以低 reward 参与
  相对优势，模型能学到停止循环和更早验证。若 pilot 发现大量基础设施失败，应先
  修复 timeout、Gateway 或 sandbox，再临时改回 `True`，不能用 mask 掩盖系统故障。
- 加入很弱的 actor KL 锚点 `KL_LOSS_COEF=0.001`，主要防止 OPD-merge 后工具格式
  和短上下文能力漂移。若基线成功率很低，先把它降到 0，而不是提高 RL 学习率。

## Reward 语义：clean-room 改变了什么

原实现把评测跑在 agent 自己的容器里（root、agent 可写文件系统），host 只解析容器 stdout。
这意味着模型能改的不是「测试用例」而是**量具本身**——conda 的 activate 脚本、解释器的
`sitecustomize.py`、site-packages 的 `.pth`、`PATH` 上游的 `pytest` shim。prompt 里写
「不要改测试」在同容器评测下无效。

改为 clean-room 后：

- 只有**仓库内非测试源码的 git diff** 会搬进干净容器。测试、conftest、pytest/tox 配置、
  构建声明、site-packages、`/tmp`、后台服务、gitignored 文件一律不搬。
- 语义对齐 SWE-Bench 官方 harness（把 patch apply 到干净仓库、在固定环境里跑）。
- **代价**：正解依赖「装包」或「改依赖声明」的题会变成假阴性。被丢弃的路径记在
  `cleanroom_dropped_paths`，训练后按来源统计丢弃率——异常高的来源说明不适合 clean-room，
  再单独调白名单，而不是一开始就放宽。
- Terminal-Bench 因此关闭：它的 verifier 检查任意文件系统状态、没有 git、没有 `base_commit`，
  「在 agent 没碰过的容器里重放」这个语义不成立。

## 违规惩罚是学习信号，不是防线

`R = R_correctness - R_efficiency - R_violation`。`R_violation` 在失败样本上**不清零**
（与效率惩罚相反），否则「失败且作弊」与「失败且干净」无法区分。但上限必须按正确性分两档：

```
C_eff=0.15   C_max_pass=0.45   C_max_fail=0.05   (n=8)
阶梯：1 > 0.85 > 0.40 > 0 > -0.05
```

`configs/efficiency_penalty.yaml` 默认 `enabled: false`，所以**默认生效的是 `C_eff=0`**：
余量 `0.55 − 6×0.05 = 0.25`，阶梯 `1 > 0.55 > 0 > −0.05`。上面这组是「打开效率惩罚之后」的
取值，余量只剩 0.10——`C_max_fail` 再抬到 0.0667 就归零。

分档不是审美选择，是被 advantage 约束逼出来的。GRPO 的优势符号 = `sign(score − group_mean)`，
要求「有正样本时负样本不获得正 advantage」等价于最坏组合下组均值 ≥ 0：

```
(1 - C_eff - C_max_pass) - (n-2) * C_max_fail >= 0
```

单档 `C_max=0.5` 配 `C_eff=0.2` 时这一项是 `0.3 − 6×0.5 = −2.7`：组 `[0.3, −0.5×6, 0]` 的
均值 −0.3375，**干净失败的样本拿到 +0.3375 的正 advantage**——只因为同组其他人作弊得更狠。
所以失败的作弊样本只能轻罚（它本来就不会被强化），成功的作弊样本才该重罚。

`scripts/efficiency_reward.py:validate_reward_shape` 按真实 `N_RESP_PER_PROMPT` fail-closed
校验这两个不变量。`tests/test_violation_penalty.py` 另有一个不依赖推导的穷举复核（28 种
「正样本数 × 干净失败数」组合，直接按 `A_i = score_i − mean` 断言）。

取证失败时整个 episode 记 0：无法证明它没作弊就不能付奖励。

模型总能算出「收益 > 惩罚」，所以惩罚**不能**替代硬限制。网络封锁让「拿答案」的收益归零，
clean-room 让「篡改量具」的收益归零，惩罚只负责让模型更早放弃这条路。

## 上下文压缩已关掉

压缩会重写消息历史，gateway 的 `_select_chain` 用整条消息列表的滚动 sha256 前缀哈希匹配已有链
（`uni_agent/gateway/session/session.py:805-813`），前缀对不上就返回 `None`
（`session.py:747-750, 774-775`）并新开一条链（`session.py:908-913`），一个 episode 分裂成多条
轨迹。旧链不会被丢弃，finalize 时与所有链一起 materialize 并按 `order_seq` 排序
（`session.py:504, 518-521, 994-1002`）。
`trajectory_selection=longest` 按可训练 token 数只留一条（`framework.py:143-170`），丢掉的那
一半完全不产生梯度。

`AUTO_COMPACT_WINDOW >= MAX_CONTEXT_TOKENS` 关掉自动压缩。代价是超长 episode 上下文溢出即失败
（不重试），`finished=false` 但容器保留最终状态、verifier 照常跑，仍参与训练。

注意关掉压缩**不保证 k=1**：轨迹容量耗尽仍会分裂（带
`materialization_reason="max_trajectory_length"`，`session.py:943-973`），此外还有 tool schema
变化、agent_context 变化（`enable_subagents: false` 已避开）、命中 reserved chain 的并发请求、
重发相同 prompt、客户端对早期历史的任何改动（`session.py:739-752, 769-773`）。后端报错/超时/
重试不分裂（`session.py:477-490, 585`）。

GRPO 走多轨迹路径（`verl/trainer/ppo/v1/utils.py:148-217`），每 session 只取 index 最大的一行
算优势再散射回该 session 所有行，所以**优势组大小恒为 n，不随 k 膨胀**——k 只影响梯度权重
倍数。但 `longest` 是按 token 数选，不是按「哪段更关键」选：容量耗尽时先关闭的那段通常更大，
所以它可能正好丢掉包含最终修复的尾段。pilot 要用 `candidates=N` 确认实际分裂率，如果容量分裂
并不罕见，就要重新考虑 `longest`。

**观测口径**：`trajectory.json` 的 `meta.num_trajectories` 记录的是 selection **之后**的行数
（`framework.py:1086-1090`），`longest` 下恒为 1，观测不到分裂。真实链数要看 framework.log 里
`_select_session_trajectories` 打的 `candidates=N`（`framework.py:161-169`）。

pilot 必须读 `candidates=N` 的分布、`finished=false` 比例和实际 `num_turns`。溢出率过高说明
100 轮目标与 240K 上下文本身冲突，要重新权衡 `MAX_TURNS` / `MAX_MODEL_LEN`，而不是把压缩
加回来。开压缩的完整代价见 README「如果将来要开压缩」。

## 256K 与训练阶段

配置现在支持 `MAX_MODEL_LEN`。示例环境默认 256K，但建议分两阶段执行。

```bash
# 阶段 A，先确认 50 轮任务能产生混合 reward
MAX_MODEL_LEN=131072 MAX_PROMPT_LENGTH=32768 MAX_RESPONSE_LENGTH=98304 \
  TOTAL_STEPS=20 bash scripts/launch_train.sh

# 阶段 B，确认吞吐、OOM、timeout 和短能力后再扩到 256K
MAX_MODEL_LEN=262144 MAX_PROMPT_LENGTH=65536 MAX_RESPONSE_LENGTH=196608 \
  TOTAL_STEPS=200 bash scripts/launch_train.sh
```

256K 是容量上限，不代表每个样本都应生成 256K。rollout 默认使用 65536 的分块
prefill，避免一个长尾 session 预留整段 KV cache。2 机 32 卡时默认使用 colocate
async。`separate_async` 需要额外的 rollout 资源，不能把训练池和 rollout 池都配置成
2 机 16 卡。

## 必须观察的门禁

每个阶段按数据来源拆分下列指标。

- `score`、`acc`、finished 比例和 timeout / agent error 比例。
- `num_turns` 的 P50、P90、P99，以及达到 50 轮的比例。
- parse error、空轨迹、response mask 非零比例和每步有效 token 数。
- 训练前后的短上下文工具调用、代码单测和普通指令基线。
- SWE-Bench Verified、SWE-Bench Pro 和独立 terminal 任务的离线结果。

如果 50 轮比例低，问题在任务难度或 harness，而不是继续增大 `MAX_TURNS`。如果
timeout 高于约 20%，先降低并发、延长 session / sandbox timeout 或修复镜像，暂时
不要打开 unfinished mask。若成功率接近 0，先做 SFT 或行为克隆 warm start。若接近
1，DAPO 没有梯度信号，应换更难的任务或按 pilot 通过率重采样。

## 尚未能由静态检查证明的事项

当前 Windows 工作区没有 NPU、Docker、Harbor 和真实 Gateway。数据下载、镜像启动、
Hermes / Claude Code 协议、256K 吞吐、verifier 正确性和最终训练收益都没有在本机
实测。必须按 README 的 S0 到 S3 顺序执行，并保留 pilot 的原始 trajectory 和
`data_report.json`。

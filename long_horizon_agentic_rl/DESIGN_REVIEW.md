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

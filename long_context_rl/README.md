# Qwen3-4B long-context RL

这个目录实现独立的 long-context RL 阶段，训练单轮长上下文检索和整合策略。它不包含工具调用、多轮执行或 long-agentic RL 逻辑。后者继续留在仓库中的 `long_horizon_agentic_rl/`。

另外提供一个独立的长上下文 agentic SFT 数据筛选与导出脚本，见下文。它不会接入 RL launcher，也不会下载或重新分发第三方数据。

## 开始前

本阶段假设已有一个上下文扩展 checkpoint，且训练与推理使用完全一致的 YaRN / RoPE 配置。RL 优化模型如何使用长上下文，不负责把短上下文模型扩展到 256K。先确认 checkpoint 配置、tokenizer 与 chat template，在 32K 做正确率和显存基线。若 64K 以上接近随机，先补长序列继续训练或长上下文 SFT。

运行分为数据准备和 Ascend 训练。数据准备可在 Windows、Linux 或 CPU 环境执行。训练 launcher 使用 Linux Bash、verl、Ray、PyTorch、torch_npu 和 vLLM-Ascend。

## 数据准备环境

在 `long_context_rl` 外部创建专用环境，避免与集群训练依赖冲突。

PowerShell 示例

```powershell
cd D:\lhy\verl\verl-agentic\long_context_rl
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements-data.txt
```

Linux 示例

```bash
cd /path/to/verl-agentic/long_context_rl
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-data.txt
```

需要能访问 Hugging Face Hub。配置 `HF_TOKEN` 可减少匿名下载限流。首次下载小样本检查网络、revision 和许可 metadata。

后续下载、构建、probe 和训练命令均以 Linux Bash 为例。Windows 可以运行 Python 下载和预处理脚本，但需把 `export NAME=value` 改为 PowerShell 的 `$env:NAME="value"` 形式。Ascend 训练命令只支持 Linux 集群。

## 下载语料

下载器使用 [`configs/long_context_sources.yaml`](configs/long_context_sources.yaml) 中固定版本的 Wikimedia 英文和中文 Wikipedia。每个来源默认最多读取 5,000 篇文档。先输出到仓库之外的存储位置。

```bash
export LC_CORPUS_DIR=/mnt/data/qwen3_lc/corpus
python scripts/12_fetch_long_context_corpus.py \
  --out-dir "$LC_CORPUS_DIR" \
  --max-rows 100
```

`--max-rows 100` 是下载连通性 smoke test。生产构建时去掉它，并保留 `raw_manifest.json`、来源 JSONL 和下载文件。Downloader 会记录数据集 ID、config、revision、license、来源 ID、标题、URL 和文件 hash。Wikimedia 数据涉及 attribution 与 share-alike 条款，训练及衍生数据再分发前需走内部许可审查。

## 构建 train、probe、val

设置目标 Qwen tokenizer 所在目录。必须使用训练同一 tokenizer 和 chat template。

```bash
export MODEL_PATH=/mnt/models/Qwen3-4B-YaRN-256K
export LC_DATA_DIR=/mnt/data/qwen3_lc/data_v1
export LC_TEACHER_BASE_URL=http://teacher-host:8000/v1
export LC_TEACHER_MODEL=teacher-model-name
# 如果教师服务启用鉴权，再设置 LC_TEACHER_API_KEY

python scripts/20_build_long_context_data.py \
  --out-dir "$LC_DATA_DIR" \
  --docs-dir "$LC_CORPUS_DIR/documents" \
  --source-manifest "$LC_CORPUS_DIR/raw_manifest.json" \
  --tokenizer "$MODEL_PATH"
```

`LC_TEACHER_MODEL` 和 `LC_PROBE_MODEL` 应填各自服务 endpoint 接受的模型 ID 或别名。不可变 checkpoint identity 单独填入 `LC_PROBE_CHECKPOINT_ID`。教师模型用于生成多文档问题和短答案。Builder 会过滤无上下文也可回答的题目，核对完整证据是否支持答案，并抽查证据文档移除后是否变成不可回答。生成器还会选择词面相似和随机干扰文档。教师模型质量、语言能力和服务输出格式会影响构建成功率。保存教师模型、API、recipe、语料 manifest 与 builder 日志。

生产命令禁止加入 `--allow-approx-token-counts`、`--allow-incomplete-mixture` 或 `--limit-per-subset`。这些参数只服务本地管线测试，生成报告会被标记，数据门禁和课程规划器会拒绝用它们训练。完整构建至少要提供多文档 QA 的自然语料和教师 endpoint。

运行独立数据门禁。任何 hard failure 都要先修复，不能通过 `--report-only` 绕过。

```bash
python scripts/21_check_long_context_data.py \
  --data-dir "$LC_DATA_DIR" \
  --tokenizer "$MODEL_PATH"
```

门禁重新读取所有 parquet，核对 schema、答案标签、长度分布、引用编号、重复样本、train/probe/val 素材交叉、source ID 重叠和 recipe 分布。它会对每个 split、每个长度桶抽样重新计算 chat-template token 数。训练 launcher 会再次运行这个门禁。

## 基线 probe 和课程阶段

需要有 OpenAI 兼容的推理 endpoint。为当前准备升档的 checkpoint 执行 probe。`--bucket all` 会选择指定 token 范围内每个实际存在的子集和长度桶。

64K 阶段示例

```bash
export LC_PROBE_BASE_URL=http://probe-host:8000/v1
export LC_PROBE_MODEL=qwen3-after-32k-served-id
export LC_PROBE_CHECKPOINT_ID=qwen3-after-32k-immutable-id
export LC_PROBE_TOKENIZER_ID=qwen3-tokenizer-revision
export LC_DATA_DIR=/mnt/data/qwen3_lc/data_v1
export PROBE_DIR=/mnt/data/qwen3_lc/probes

python scripts/13_probe_long_context.py \
  --data-dir "$LC_DATA_DIR" \
  --bucket all \
  --min-input-tokens 32768 \
  --max-input-tokens 65024 \
  --checkpoint-id "$LC_PROBE_CHECKPOINT_ID" \
  --tokenizer-id "$LC_PROBE_TOKENIZER_ID" \
  --prompts-per-subset 8 \
  --n 8 \
  --max-tokens 512 \
  --out "$PROBE_DIR/64k.jsonl"

python scripts/22_plan_long_context_curriculum.py \
  --data-dir "$LC_DATA_DIR" \
  --phase 64k \
  --probe-results "$PROBE_DIR/64k.jsonl" \
  --checkpoint-id "$LC_PROBE_CHECKPOINT_ID" \
  --tokenizer-id "$LC_PROBE_TOKENIZER_ID" \
  --out-dir "$LC_DATA_DIR/curriculum/64k"
```

对于其余阶段，使用 recipe 中的 `target_min_tokens` 与 `max_prompt_tokens` 作为 probe 长度范围。

| 阶段 | `--min-input-tokens` | `--max-input-tokens` |
| --- | ---: | ---: |
| 32K | 8,192 | 32,256 |
| 64K | 32,768 | 65,024 |
| 128K | 65,536 | 130,560 |
| 200K | 131,072 | 204,288 |
| 256K | 204,800 | 261,632 |

64K 及以上的 probe 必须绑定到即将继续训练的 checkpoint 与 tokenizer identity。探测结果的输入长度、checkpoint、tokenizer、样本 ID 或 parquet hash 不匹配时，规划器会拒绝升档。Gate 会检查 prompt 平均通过率、不同 prompt 之间的难度变化、同一 prompt 的 rollout reward 是否有变化以及截断率。仅靠一半全对 prompt 和一半全错 prompt 拼出的中间平均分不会通过。失败时应继续改进当前长度能力、任务难度或模型 checkpoint，再重新 probe。

阶段 32K 不强制 probe gate，但建议仍对初始 YaRN checkpoint 跑一次 32K probe 作为基线。创建首阶段数据时可以直接规划，不传 `--probe-results`。

```bash
python scripts/22_plan_long_context_curriculum.py \
  --data-dir "$LC_DATA_DIR" \
  --phase 32k \
  --out-dir "$LC_DATA_DIR/curriculum/32k"
```

每个新阶段由上一阶段已评估的 checkpoint 初始化。阶段输出中的 `train_files.txt`、`probe_files.txt`、`val_files.txt`、`lc_data_report.json` 和 `curriculum_report.json` 可直接交给训练 launcher。Launcher 会从 `curriculum_report.json` 读取并校验 prompt 与总序列长度。不要给阶段数据传入与课程计划不同的 `MAX_PROMPT_LENGTH` 或 response budget。验证集只作为在线诊断，最终封存评测另行维护。

## 在 Ascend 集群启动训练

训练脚本从 `MODEL_PATH` 读取当前阶段的 HF checkpoint。32K 阶段指向已验证的 YaRN checkpoint。后续阶段将它指向上阶段输出中实际保存的 HF 权重目录。不要把上阶段优化器恢复参数与新阶段模型初始化混为一谈。

`RUNTIME_DIR`、节点数、每节点 NPU 数、Ray 地址和 NPU 环境文件按集群设置。脚本默认 2 节点、每节点 16 卡、TP=2、CP=8，需按实际可用 NPU 和集群已验证的配置覆盖。200K 以上先单独做小 batch 显存和吞吐测试。Launcher 要求显式指定 `TOTAL_STEPS` 或 `TOTAL_EPOCHS` 之一，裸启动会在提交训练前报错。

32K 阶段预算试跑示例

```bash
export RUNTIME_DIR=/mnt/shared/verl_runs
export MODEL_PATH=/mnt/models/Qwen3-4B-YaRN-256K
export LC_DATA_DIR=/mnt/data/qwen3_lc/data_v1/curriculum/32k
export MAX_PROMPT_LENGTH=32256
export TOTAL_STEPS=20
export NNODES=2
export NGPUS_PER_NODE=16
export TP=2
export CP=8

bash scripts/30_train_long_context.sh
```

训练必须显式选择 `TOTAL_STEPS` 或 `TOTAL_EPOCHS` 之一。先用少量 steps 测量实际 rollout、吞吐、reward、长短基准和显存，再按预算增加训练量。默认启用较小的 KL loss 系数 `0.001` 来限制策略漂移。应同时看 `answer_acc`、最终 `score`、引用 precision/recall、judge error、response 长度、截断率、短基准退化和长长度按桶结果。连续全对或全错的 reward 组会失去 GRPO 学习信号。

Linux launcher 无法在 Windows 上运行。它需要已安装并启动的 verl 与 Ray/NPU 环境，不会代替用户初始化集群。

## 测试与限制

在仓库根目录运行

```bash
python -m compileall -q long_context_rl/scripts
python -m pytest -q long_context_rl/tests
python long_context_rl/scripts/lc_reward.py
bash -n long_context_rl/scripts/30_train_long_context.sh
```

CPU 测试覆盖 reward、citation、source split、probe manifest 和 curriculum stage 到 checker 的接口。它们不验证真实 tokenizer 构建、Ascend 内核、vLLM 256K 支持、真实 rollout 质量、收敛或训练吞吐。200K 和 256K 是否值得训练必须在目标集群上实测。

完整推荐、数据来源取舍、split 规则、许可提醒、reward 风险和升档门槛见 [`DATA_PLAN.md`](DATA_PLAN.md)。

## 长上下文 agentic SFT 数据

当前 RL 语料不含 agentic 长轨迹。需要把多轮工具调用和工具返回加入长上下文训练时，优先用于 SFT。SFT 能对 assistant 的工具调用及最终答复做 next-token imitation。CPT 可以继续训练原始轨迹文本，但没有明确的 user 任务和目标回答时，工具策略监督较弱。

`scripts/build_agentic_sft.py` 接受已完成许可审查并标准化为 JSONL 的对话。每行需有 OpenAI chat 格式的 `messages` 数组，允许 `system`、`user`、`assistant`、`tool` 角色。assistant 的 `tool_calls` 以及后续工具返回会原样保留。默认至少 8K tokenizer tokens、3 条 assistant 消息，agentic 样本至少 1 次工具调用，最长 20 条 assistant 消息、200K tokens。脚本会拒绝超过上限的轨迹，不会截断一轮工具交互或用无关文本填充长度。

数据覆盖规划应同时检查长度桶、轨迹家族和难度。初始目标为 easy/medium/hard 约 30/50/20%，工具使用、工具与长推理混合、长程推理一致性约 65/20/15%。3–5、6–12、13–20 条 assistant 消息仅是 Qwen3-4B 的轮数代理分层，不代表样本已通过模型能力校准。长程规划样本应保留逐步目标、观察、计划修订、失败恢复与最终完成；一致性样本应包含跨轮约束、状态更新或多阶段推理，并记录来源的验证信息。优先用目标 Qwen3-4B checkpoint 试跑，按通过率、格式正确率、工具调用合理性和人工抽样调整难度比例。超出 20 轮的原始轨迹可以留在源池，先用短子轨迹或独立 pilot 验证，再决定是否提高上限。

```bash
python scripts/build_agentic_sft.py \
  --input /data/approved_agentic_trajectories.jsonl \
  --output /data/qwen3_lc/agentic_sft/train.jsonl \
  --tokenizer /models/Qwen3-4B-YaRN-256K \
  --source toucan
```

输出为逐条保留 `messages` 的 JSONL，并附带 tokenizer 长度、轮数、工具调用数、轨迹家族、难度来源、source ID 和许可字段。输入可提供 `trajectory_family`（`tool_use`、`long_reasoning`、`mixed`）、`difficulty`（`easy`、`medium`、`hard`）、`planning_steps`、`recovery_steps`、`consistency_verified`、`constraint_count` 等审计字段。未提供难度时脚本按轮数给出明确标记为 proxy 的分层。相邻的 `.report.json` 记录输入与输出 hash、过滤数量、长度分桶和覆盖计数。此数据导出格式尚未绑定具体 CPT/SFT trainer。接入训练前要确认 trainer 正确 mask user/tool 输入，只对 assistant 目标计算 loss，并抽查工具调用序列化与 chat template。

候选源包括 Toucan、APIGen-MT 和 FunReason-MT。Toucan 仓库描述支持其包含真实 MCP 工具轨迹，但目前工作区记录的 HF 数据卡许可尚未核实。APIGen-MT 与 FunReason-MT 的许可、工具返回覆盖率也需先核实。`configs/agentic_sft.yaml` 默认关闭这些来源，需先准备获准使用的标准化 JSONL，再运行导出。短轨迹可留给一般 agentic SFT，不应靠拼接无关长文伪造成长上下文轨迹。

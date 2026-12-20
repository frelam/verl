# Long-context CPT (mid-training) stage

本目录实现 long-context CPT/mid-training 数据与训练链路，承接
`Qwen3-4B 长上下文扩展方案（40K→200K）.md` 的阶段 1（mid-training），
但按新的数据决策去掉了原方案中 35% 的自生成短数据回放，加入数学、
逻辑推理和 agentic 轨迹。

## 配方（`configs/cpt_recipe.yaml`）

按 token 占比：长自然文档 50%、数学 15%、逻辑推理 10%、agentic 轨迹 10%、
长指令格式 15%。阶段总 train token 为 2B：1a 0.8B（最大 80K）、
1b 0.7B（最大 128K）、1c 0.5B（最大 200K）；val_ratio 默认 2%。

## 数据格式

`10_fetch_cpt_sources.py` 把每个启用来源归一化为 `<raw-dir>/<name>.jsonl`：

- 纯文本行（数学/逻辑原文、长自然文档）：
  `{"id": ..., "text": ..., "title": ..., "url": ..., "license": ...}`
- 对话行（CoT / 长指令 / agentic 轨迹）：
  `{"id": ..., "messages": [...], "tools": [...], "answer": ..., "resolved": true/false, "license": ...}`
  允许 `system`、`user`、`assistant`、`tool` 角色；assistant 的
  `tool_calls` 与 tool 的 `tool_call_id` 必须配对。

`20_build_cpt_data.py` 输出 `train/*.parquet`、`val/*.parquet`、
`train_files.txt`、`val_files.txt` 和 `cpt_data_report.json`。parquet 列：

`id, source, category, source_id, group_id, loss_mode, messages_json, tools_json,
input_tokens, length_bucket, license, url, content_hash, metadata_json`

loss 约定：
- `full_text`：数学/逻辑/自然文档原文，包装为单条 assistant 消息，训练整段内容；
- `assistant_only`：指令式 CoT、长指令和 agentic 轨迹，只对 assistant token 计 loss，
  system/user/tool observation 被 mask；agentic 轨迹不会训练模型伪造工具返回。

## 流程

```bash
export MODEL_PATH=/mnt/models/Qwen3-4B-YaRN-256K
export CPT_RAW_DIR=/mnt/data/cpt/raw
export CPT_DATA_DIR=/mnt/data/cpt/stage_1a

python scripts/10_fetch_cpt_sources.py \
  --config configs/cpt_sources.yaml --out-dir "$CPT_RAW_DIR"

python scripts/20_build_cpt_data.py \
  --stage 1a --raw-dir "$CPT_RAW_DIR" --out-dir "$CPT_DATA_DIR" \
  --tokenizer "$MODEL_PATH"

python scripts/21_check_cpt_data.py \
  --data-dir "$CPT_DATA_DIR" --tokenizer "$MODEL_PATH"

python scripts/cpt_reward.py

RUNTIME_DIR=/mnt/shared/cpt MODEL_PATH="$MODEL_PATH" \
CPT_DATA_DIR="$CPT_DATA_DIR" TOTAL_STEPS=20 \
bash scripts/30_train_cpt.sh
```

训练复用 `verl.trainer.sft_trainer` + FSDP，并通过 `data.custom_cls` 使用
`scripts/cpt_dataset.py:CPTMultiTurnSFTDataset`，不需要修改 verl 内核。
默认学习率 3e-6、cosine 衰减到 10%、warmup ratio 0.03、weight decay 0.1；
训练前 launcher 强制运行数据门禁并检查模型上下文容量。

## Reward / 校验

`scripts/cpt_reward.py` 提供两个能力，并在数据构建阶段实际调用：

- `compute_score(...)`：与 verl reward 相同签名的确定性打分，解析最后一行
  `Answer:` / `Final Answer:` / `答案：` 或最后一个 `\\boxed{...}`，
  支持 number/fraction/choice/yesno/short_text 的归一化等价判断；
  可用于后续离线评测或 RL。
- `verify_answer(...)`：builder 对有 gold answer 的数学/逻辑 CoT 行做正确性过滤。
- `validate_trajectory(...)`：agentic 轨迹结构校验——role、assistant 轮数、
  tool call 参数 JSON、tool_call_id 配对、observation 非空、resolved 标记、
  error_tool_response 过滤；不符合的轨迹在构建阶段丢弃。

## 数据源与许可

`configs/cpt_sources.yaml` 记录了推荐的源与已核实的元数据许可，默认启用：
Wikipedia 中英文（cc-by-sa-3.0）、FineMath-4+ / OpenWebMath（odc-by）、
OpenThoughts3（apache-2.0，conversations 自动映射为 user/assistant）、
Toucan（apache-2.0，Qwen3 配置）、SWE-smith-trajectories（mit，tool split，
仅保留 resolved=true）。长指令数据是组织自备的本地 JSONL
（`enabled: false` 占位），长自然文档也可通过 `local_text_dir` 追加本地语料；
需提供 `license` 字段，所有行必须带许可元数据，否则数据门禁失败，
且在完整配比下缺少任一类别会报 mixture deficit。上游生成模型输出条款、
底层仓库/MCP 条款和 attribution/share-alike 义务仍需单独合规审查。

## 测试

```bash
python -m compileall -q long_context_cpt/scripts
python -m pytest -q long_context_cpt/tests
python long_context_cpt/scripts/cpt_reward.py
```

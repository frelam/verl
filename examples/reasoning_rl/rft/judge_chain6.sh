#!/usr/bin/env bash
# Resume at phase2b with TWO judge35b servers: head :8301 (16 NPU) + worker :8302 (16 NPU).
# rewrite_failed.py takes a comma-separated RFT_LLM_BASE and round-robins each request.
# Then phase3 filter + phase4 build (outputs in WD).
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
WD=/opt/huawei/schedule-train/rft_work
PY=/usr/local/python3.12.13/bin/python
LOG=$ROOT/rft/judge_chain.log
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

ok=0
for i in $(seq 1 60); do
    a=$(curl -sf -m 5 http://127.0.0.1:8301/v1/models 2>/dev/null | grep -c judge35b)
    b=$(curl -sf -m 5 http://172.16.18.116:8302/v1/models 2>/dev/null | grep -c judge35b)
    if [ "$a" = "1" ] && [ "$b" = "1" ]; then ok=1; break; fi
    sleep 10
done
if [ "$ok" != 1 ]; then say "ERROR: judge35b endpoints not ready a=$a b=$b — abort"; exit 1; fi

export RFT_LLM_BASE="http://127.0.0.1:8301/v1/chat/completions,http://172.16.18.116:8302/v1/chat/completions"
say "phase2b(resume, 2 servers, workers=384): rewrite hard no-success prompts"
$PY $WD/rewrite_failed.py \
    --samples $ROOT/rft/hard_round1.jsonl $ROOT/rft/hard_round2.jsonl \
    --prompt-ids $ROOT/rft/hard_no_success.json --top 4 --workers 384 \
    --out $WD/rewrite_hard_traces.jsonl --summary $WD/rewrite_hard_summary.json \
    >> $WD/rewrite_hard.log 2>&1
say "phase2b rc=$? ; lines=$(wc -l < $WD/rewrite_hard_traces.jsonl 2>/dev/null)"

say "phase3: filter hard + rewritten traces"
$PY $ROOT/rft/filter_selected.py --out $WD/filter_reasoning_all.jsonl \
    --samples $ROOT/rft/s70_samples_n16.jsonl \
    --extra-samples $ROOT/rft/c_le2_roundB.jsonl $ROOT/rft/c_le2_roundC.jsonl \
        $ROOT/rft/rewrite_failed_traces.jsonl $WD/rewrite_retry_traces.jsonl \
        $ROOT/rft/hard_round1.jsonl $ROOT/rft/hard_round2.jsonl $WD/rewrite_hard_traces.jsonl \
    --extra-ids $ROOT/rft/all_extra_ids.json --extra-cap 6 \
    --workers 64 --max-tokens 8000 >> $WD/filter_reasoning.log 2>&1
say "phase3 rc=$?"

say "phase4: build SFT parquet"
$PY $ROOT/rft/build_sft_data2.py \
    --samples $ROOT/rft/s70_samples_n16.jsonl \
    --extra-samples $ROOT/rft/c_le2_roundB.jsonl $ROOT/rft/c_le2_roundC.jsonl \
        $ROOT/rft/rewrite_failed_traces.jsonl $WD/rewrite_retry_traces.jsonl \
        $ROOT/rft/hard_round1.jsonl $ROOT/rft/hard_round2.jsonl $WD/rewrite_hard_traces.jsonl \
    --extra-ids $ROOT/rft/all_extra_ids.json --extra-cap 6 \
    --filter-log $WD/filter_reasoning_all.jsonl \
    --out-train $WD/s70_sft_train.parquet --out-val $WD/s70_sft_val.parquet \
    >> $WD/build_sft.log 2>&1
say "phase4 build rc=$?"
say "JUDGE CHAIN DONE"

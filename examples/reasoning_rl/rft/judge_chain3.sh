#!/usr/bin/env bash
# Continuation of the local-judge chain from phase1, with working outputs on the
# /opt/huawei/schedule-train/rft_work volume (the shared 162T dataset volume is FULL, writes there
# hang with EDQUOT).  judge35b server on :8301 and hard_no_success.json already exist.
#   phase1: resume reasoning filter (PASS/REJECT) for the remaining selected traces
#   phase2a: rewrite the 68 c<=2 no-success prompts with no verified rewrite (top 4)
#   phase2b: rewrite the hard no-success prompts (top 4)
#   phase3: filter hard + rewritten traces
#   phase4: rebuild SFT parquet
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
WD=/opt/huawei/schedule-train/rft_work
PY=/usr/local/python3.12.13/bin/python
LOG=$ROOT/rft/judge_chain.log
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

if ! curl -sf -m 5 http://127.0.0.1:8301/v1/models 2>/dev/null | grep -q judge35b; then
    say "ERROR: judge35b not healthy on :8301 — abort"; exit 1
fi

say "phase1: filter remaining selected traces with local judge (no-think, out=$WD)"
$PY $ROOT/rft/filter_selected.py --out $WD/filter_reasoning_all.jsonl \
    --workers 64 --max-tokens 8000 >> $ROOT/rft/filter_reasoning.log 2>&1
say "phase1 filter rc=$? lines=$(wc -l < $WD/filter_reasoning_all.jsonl)"

say "phase2a: rewrite 68 uncovered c<=2 prompts"
$PY $ROOT/rft/rewrite_failed.py \
    --samples $ROOT/rft/s70_samples_n16.jsonl $ROOT/rft/c_le2_roundB.jsonl $ROOT/rft/c_le2_roundC.jsonl \
    --prompt-ids $ROOT/rft/c_le2_rewrite_gap_ids.json --top 4 --workers 32 \
    --out $WD/rewrite_retry_traces.jsonl --summary $WD/rewrite_retry_summary.json \
    >> $ROOT/rft/rewrite_retry.log 2>&1
say "phase2a rc=$?"

say "phase2b: rewrite hard no-success prompts"
$PY $ROOT/rft/rewrite_failed.py \
    --samples $ROOT/rft/hard_round1.jsonl $ROOT/rft/hard_round2.jsonl \
    --prompt-ids $ROOT/rft/hard_no_success.json --top 4 --workers 32 \
    --out $WD/rewrite_hard_traces.jsonl --summary $WD/rewrite_hard_summary.json \
    >> $ROOT/rft/rewrite_hard.log 2>&1
say "phase2b rc=$?"

say "phase3: filter hard + rewritten traces"
$PY $ROOT/rft/filter_selected.py --out $WD/filter_reasoning_all.jsonl \
    --samples $ROOT/rft/s70_samples_n16.jsonl \
    --extra-samples $ROOT/rft/c_le2_roundB.jsonl $ROOT/rft/c_le2_roundC.jsonl \
        $ROOT/rft/rewrite_failed_traces.jsonl $WD/rewrite_retry_traces.jsonl \
        $ROOT/rft/hard_round1.jsonl $ROOT/rft/hard_round2.jsonl $WD/rewrite_hard_traces.jsonl \
    --extra-ids $ROOT/rft/all_extra_ids.json --extra-cap 6 \
    --workers 64 --max-tokens 8000 >> $ROOT/rft/filter_reasoning.log 2>&1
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
    >> "$LOG" 2>&1
say "phase4 build rc=$?"
say "JUDGE CHAIN DONE"

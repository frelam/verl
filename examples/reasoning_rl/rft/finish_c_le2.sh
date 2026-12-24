#!/usr/bin/env bash
# Finish the c<=2 chain: verify the rewrite checkpoint (fork-safe, resumable), then reasoning
# filter on the selected correct traces, then rebuild the final SFT parquet.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
export PATH=/usr/local/python3.12.13/bin:$PATH
LOG=$ROOT/rft/c_le2_chain.log
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
PY=/usr/local/python3.12.13/bin/python
cd "$ROOT" || exit 1

say "resuming rewrite verification (rewrite_verify.py)"
$PY rft/rewrite_verify.py --workers 16 --chunk 96 >> rft/rewrite_verify.log 2>&1
say "rewrite_verify rc=$? ; traces=$(wc -l < rft/rewrite_failed_traces.jsonl)"

say "reasoning filter on selected traces (filter_selected.py, workers=48)"
$PY rft/filter_selected.py --out $ROOT/rft/filter_reasoning_all.jsonl \
    --workers 48 --max-tokens 8000 >> $ROOT/rft/filter_reasoning.log 2>&1 || true
say "filter rc=$? ; verdicts=$(wc -l < rft/filter_reasoning_all.jsonl 2>/dev/null)"

say "building final SFT parquet (build_sft_data2)"
$PY rft/build_sft_data2.py \
    --samples $ROOT/rft/s70_samples_n16.jsonl \
    --extra-samples $ROOT/rft/c_le2_roundB.jsonl $ROOT/rft/c_le2_roundC.jsonl $ROOT/rft/rewrite_failed_traces.jsonl \
    --extra-ids $ROOT/rft/c_le2_incl0_ids.json --extra-cap 6 \
    --filter-log $ROOT/rft/filter_reasoning_all.jsonl >> "$LOG" 2>&1
say "build_sft_data2 rc=$?"
say "CHAIN DONE"

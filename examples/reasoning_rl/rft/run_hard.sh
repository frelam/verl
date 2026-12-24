#!/usr/bin/env bash
# Hard-dataset (opd_merge_hard: prompts the model could not solve in the earlier n=4 probe) chain,
# run AFTER the c<=2 chain finishes (it needs the 32-card vLLM on :8300):
#   round 1: n=16 (samples 0..15) for the 12,226 novel hard prompts -> rft/hard_round1.jsonl
#   prompts still with no correct trace -> round 2: n=48 (samples 16..63) -> rft/hard_round2.jsonl
#   still none -> recorded in rft/hard_no_success.json
#   then strong-model rewrite (top 6, verified+retry) and final SFT parquet rebuild that includes
#   the hard correct traces (cap 6 per prompt for hard ids too).
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
export PATH=/usr/local/python3.12.13/bin:$PATH
LOG=$ROOT/rft/hard_chain.log
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
PY=/usr/local/python3.12.13/bin/python
IDS=$ROOT/rft/hard_ids_novel.json
PROMPTS=$ROOT/rft/hard_prompts.jsonl

kill_sampler() {
    for p in $(ps -eo pid,comm | awk '$2=="python" || $2=="python3.12"{print $1}'); do
        (cat /proc/$p/cmdline 2>/dev/null | tr '\0' ' ') | grep -q "sample_rft2.py" && kill -9 $p 2>/dev/null
    done
    sleep 2
}
pgrep_sampler() {
    for p in $(ps -eo pid,comm | awk '$2=="python" || $2=="python3.12"{print $1}'); do
        (cat /proc/$p/cmdline 2>/dev/null | tr '\0' ' ') | grep -q "sample_rft2.py" && return 0
    done
    return 1
}

wait_round() {  # OUT TARGET_IDS_FILE N_OFFSET N_PER LOGFILE
    local out=$1 ids=$2 soff=$3 nper=$4 rlog=$5
    local n_id target
    n_id=$($PY -c "import json; print(len(json.load(open('$ids'))))")
    target=$((n_id * nper))
    local last_change last_n now
    last_change=$(date +%s); last_n=-1
    while true; do
        now=$(date +%s)
        local n
        n=$(wc -l < "$out" 2>/dev/null || echo 0)
        if [ "$n" -ge "$target" ]; then
            say "round $(basename $out) reached $n/$target"
            return 0
        fi
        if [ "$n" != "$last_n" ]; then last_n=$n; last_change=$now; fi
        if ! pgrep_sampler; then
            say "sampler not running at $n/$target — starting"
            $PY $ROOT/rft/sample_rft2.py --prompts-file "$PROMPTS" --out "$out" --prompt-ids "$ids" \
                --n "$nper" --sample-offset "$soff" --concurrency 1000 --scorers 64 >> "$rlog" 2>&1 &
        elif [ $((now - last_change)) -ge 900 ]; then
            say "STALL: $out unchanged for $(( (now-last_change)/60 ))m at $n/$target — restart sampler"
            kill_sampler
            sleep 3
            $PY $ROOT/rft/sample_rft2.py --prompts-file "$PROMPTS" --out "$out" --prompt-ids "$ids" \
                --n "$nper" --sample-offset "$soff" --concurrency 1000 --scorers 64 >> "$rlog" 2>&1 &
        fi
        if ! curl -sf -m 5 http://127.0.0.1:8300/v1/models 2>/dev/null | grep -q '"s70"'; then
            say "WARN: vllm :8300 s70 not healthy at $n/$target"
        fi
        sleep 60
    done
}

say "hard chain armed (ids=$IDS)"
wait_round $ROOT/rft/hard_round1.jsonl "$IDS" 0 16 $ROOT/rft/hard_round1.log
$PY $ROOT/rft/hard_remaining.py --stage 1 >> "$LOG" 2>&1
REMAIN=$ROOT/rft/hard_remaining_ids.json
NR=$($PY -c "import json; print(len(json.load(open('$REMAIN'))))")
say "hard remaining after round1: $NR"
if [ "$NR" -gt 0 ]; then
    # round 2: n=16 more (samples 16..31) for prompts still without a correct trace.
    # (n=48 would be ~20h on ~6-10k prompts; n=16 keeps the whole hard stage inside ~a day)
    $PY $ROOT/rft/sample_rft2.py --prompts-file "$PROMPTS" --out $ROOT/rft/hard_round2.jsonl --prompt-ids "$REMAIN" \
        --n 16 --sample-offset 16 --concurrency 1000 --scorers 64 >> $ROOT/rft/hard_round2.log 2>&1 &
    wait_round $ROOT/rft/hard_round2.jsonl "$REMAIN" 16 16 $ROOT/rft/hard_round2.log
    $PY $ROOT/rft/hard_remaining.py --stage 2 >> "$LOG" 2>&1
    NS=$ROOT/rft/hard_no_success.json
    NNS=$($PY -c "import json; print(len(json.load(open('$NS'))))")
    if [ "$NNS" -gt 0 ]; then
        say "starting strong-model rewrite for $NNS hard no-success prompts"
        $PY $ROOT/rft/rewrite_failed.py \
            --samples $ROOT/rft/hard_round1.jsonl $ROOT/rft/hard_round2.jsonl \
            --prompt-ids "$NS" --top 4 --workers 16 \
            --out $ROOT/rft/rewrite_hard_traces.jsonl --summary $ROOT/rft/rewrite_hard_summary.json \
            >> $ROOT/rft/rewrite_hard.log 2>&1
        say "hard rewrite rc=$? ; $(cat $ROOT/rft/rewrite_hard_summary.json 2>/dev/null | tr -d '\n' | cut -c1-300)"
    fi
fi
# reasoning filter + rebuild (hard prompts: cap 6 per prompt like the c<=2 rounds)
if ! (ps -eo args | grep -v grep | grep -q "filter_selected.py"); then
    $PY $ROOT/rft/filter_selected.py --out $ROOT/rft/filter_reasoning_hard.jsonl \
        --extra-samples $ROOT/rft/c_le2_roundB.jsonl $ROOT/rft/c_le2_roundC.jsonl $ROOT/rft/rewrite_failed_traces.jsonl \
            $ROOT/rft/hard_round1.jsonl $ROOT/rft/hard_round2.jsonl $ROOT/rft/rewrite_hard_traces.jsonl \
        --extra-ids $ROOT/rft/all_extra_ids.json --extra-cap 6 \
        --workers 24 --max-tokens 8000 >> $ROOT/rft/filter_reasoning_hard.log 2>&1 || true
fi
$PY $ROOT/rft/build_sft_data2.py \
    --samples $ROOT/rft/s70_samples_n16.jsonl \
    --extra-samples $ROOT/rft/c_le2_roundB.jsonl $ROOT/rft/c_le2_roundC.jsonl $ROOT/rft/rewrite_failed_traces.jsonl \
        $ROOT/rft/hard_round1.jsonl $ROOT/rft/hard_round2.jsonl $ROOT/rft/rewrite_hard_traces.jsonl \
    --extra-ids $ROOT/rft/all_extra_ids.json --extra-cap 6 \
    --filter-log $ROOT/rft/filter_reasoning_all.jsonl,$ROOT/rft/filter_reasoning_hard.jsonl \
    >> "$LOG" 2>&1
say "hard chain build_sft_data2 rc=$?"
say "HARD CHAIN DONE"

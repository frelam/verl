#!/usr/bin/env bash
# c<=2 prompts (including c=0) special RFT sampling chain (user request 2026-12-22):
#   round B: n=64 (sample 16..79) for all 2747 c<=2 prompts  -> rft/c_le2_roundB.jsonl
#   prompts with NO correct trace in 0..79  -> round C: n=64 (sample 80..143) -> rft/c_le2_roundC.jsonl
#   still no correct after both rounds      -> recorded in rft/c_le2_no_success.json
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
export PATH=/usr/local/python3.12.13/bin:$PATH
LOG=$ROOT/rft/c_le2_chain.log
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
PY=/usr/local/python3.12.13/bin/python
IDS=$ROOT/rft/c_le2_incl0_ids.json

kill_sampler() {
    for p in $(ps -eo pid,comm | awk '$2=="python" || $2=="python3.12"{print $1}'); do
        (cat /proc/$p/cmdline 2>/dev/null | tr '\0' ' ') | grep -q "sample_rft2.py" && kill -9 $p 2>/dev/null
    done
    sleep 2
}

# NOTE: the chain script itself has "sample_rft2.py" in its cmdline? no — but a `bash -c` wrapper
# from Hermes DOES contain the script text; matching cmdline with plain pgrep -f produced false
# positives and left the sampler dead. Match on real python processes only.
pgrep_sampler() {
    for p in $(ps -eo pid,comm | awk '$2=="python" || $2=="python3.12"{print $1}'); do
        (cat /proc/$p/cmdline 2>/dev/null | tr '\0' ' ') | grep -q "sample_rft2.py" && return 0
    done
    return 1
}

wait_round() {  # OUT_FILE TARGET_IDS_FILE N_OFFSET N_PER
    local out=$1 ids=$2 soff=$3 nper=$4
    local n_id target
    n_id=$($PY -c "import json,sys; print(len(json.load(open('$ids'))))")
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
            $PY $ROOT/rft/sample_rft2.py --out "$out" --prompt-ids "$ids"  \
                --n "$nper" --sample-offset "$soff" --concurrency 1000 --scorers 64 >> $ROOT/rft/c_le2_roundB.log 2>&1 &
        elif [ $((now - last_change)) -ge 900 ]; then
            say "STALL: $out unchanged for $(( (now-last_change)/60 ))m at $n/$target — restart sampler"
            kill_sampler
            sleep 3
            $PY $ROOT/rft/sample_rft2.py --out "$out" --prompt-ids "$ids"  \
                --n "$nper" --sample-offset "$soff" --concurrency 1000 --scorers 64 >> $ROOT/rft/c_le2_roundB.log 2>&1 &
        fi
        if ! curl -sf -m 5 http://127.0.0.1:8300/v1/models 2>/dev/null | grep -q '"s70"'; then
            say "WARN: vllm :8300 s70 not healthy at $n/$target"
        fi
        sleep 60
    done
}

say "c_le2 chain armed (ids=$IDS)"
wait_round $ROOT/rft/c_le2_roundB.jsonl "$IDS" 16 64

# compute prompts still without any correct trace (0..79)
$PY $ROOT/rft/c_le2_remaining.py --stage B >> "$LOG" 2>&1
REMAIN=$ROOT/rft/c_le2_remaining_ids.json
NR=$($PY -c "import json; print(len(json.load(open('$REMAIN'))))")
say "remaining prompts after round B: $NR"
if [ "$NR" -gt 0 ]; then
    $PY $ROOT/rft/sample_rft2.py --out $ROOT/rft/c_le2_roundC.jsonl --prompt-ids "$REMAIN"  \
        --n 64 --sample-offset 80 --concurrency 1000 --scorers 64 >> $ROOT/rft/c_le2_roundC.log 2>&1 &
    wait_round $ROOT/rft/c_le2_roundC.jsonl "$REMAIN" 80 64
    $PY $ROOT/rft/c_le2_remaining.py --stage C >> "$LOG" 2>&1
    # final stage: strong-model rewrite of the 4 best failed traces per still-unsolved prompt
    NS=$ROOT/rft/c_le2_no_success.json
    NNS=$($PY -c "import json; print(len(json.load(open('$NS'))))")
    if [ "$NNS" -gt 0 ]; then
        say "starting strong-model rewrite for $NNS no-success prompts (deepseek-flash via minimax)"
        $PY $ROOT/rft/rewrite_failed.py \
            --samples $ROOT/rft/s70_samples_n16.jsonl $ROOT/rft/c_le2_roundB.jsonl $ROOT/rft/c_le2_roundC.jsonl \
            --prompt-ids "$NS" --top 4 --workers 16 >> $ROOT/rft/rewrite_failed.log 2>&1
        say "rewrite stage rc=$? ; summary: $(cat $ROOT/rft/rewrite_summary.json 2>/dev/null | tr -d '\n' | cut -c1-300)"
    fi
fi
# final: rebuild RFT SFT data from original + roundB + roundC + verified rewrites,
# c<=2 prompts keep up to 6 distinct correct traces (user request 2026-12-22)
say "building final SFT parquet (build_sft_data2)"
# strong-model reasoning FILTER on the selected correct traces (reject obviously-wrong reasoning;
# never rewrite). Runs on exactly the traces build_sft_data2 will pick, so the filter list can be
# applied by (prompt_i, sample) to drop those rows. Resumable — if an earlier pass is still
# running, wait for it instead of starting a second writer on the same jsonl.
if ! (ps -eo args | grep -v grep | grep -q "filter_selected.py"); then
    $PY $ROOT/rft/filter_selected.py --out $ROOT/rft/filter_reasoning_all.jsonl \
        --workers 24 --max-tokens 8000 >> $ROOT/rft/filter_reasoning.log 2>&1 || true
else
    say "filter_selected.py already running — waiting"
    while ps -eo args | grep -v grep | grep -q "filter_selected.py"; do sleep 30; done
    $PY $ROOT/rft/filter_selected.py --out $ROOT/rft/filter_reasoning_all.jsonl \
        --workers 24 --max-tokens 8000 >> $ROOT/rft/filter_reasoning.log 2>&1 || true
fi
$PY $ROOT/rft/build_sft_data2.py \
    --samples $ROOT/rft/s70_samples_n16.jsonl \
    --extra-samples $ROOT/rft/c_le2_roundB.jsonl $ROOT/rft/c_le2_roundC.jsonl $ROOT/rft/rewrite_failed_traces.jsonl \
    --extra-ids $ROOT/rft/c_le2_incl0_ids.json --extra-cap 6 \
    --filter-log $ROOT/rft/filter_reasoning_all.jsonl >> "$LOG" 2>&1
say "build_sft_data2 rc=$?"
say "CHAIN DONE"

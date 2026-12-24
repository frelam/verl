#!/usr/bin/env bash
# Tail of the hard-dataset chain: wait for hard round2 sampling to finish, then compute the
# no-success prompt list (stage 2) and STOP.  The OpenAI-compatible API (minimax / yibuapi) is
# rate-limited / out of quota as of 2026-12-23, so the strong-model rewrite + reasoning filter
# steps are deferred until the user notifies that the API is available again.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
export PATH=/usr/local/python3.12.13/bin:$PATH
LOG=$ROOT/rft/hard_chain.log
PY=/usr/local/python3.12.13/bin/python
IDS=$ROOT/rft/hard_remaining_ids.json
PROMPTS=$ROOT/rft/hard_prompts.jsonl
OUT=$ROOT/rft/hard_round2.jsonl
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

pgrep_sampler() {
    for p in $(ps -eo pid,comm | awk '$2=="python" || $2=="python3.12"{print $1}'); do
        (cat /proc/$p/cmdline 2>/dev/null | tr '\0' ' ') | grep -q "sample_rft2.py" && return 0
    done
    return 1
}
kill_sampler() {
    for p in $(ps -eo pid,comm | awk '$2=="python" || $2=="python3.12"{print $1}'); do
        (cat /proc/$p/cmdline 2>/dev/null | tr '\0' ' ') | grep -q "sample_rft2.py" && kill -9 $p 2>/dev/null
    done
    sleep 2
}

NR=$($PY -c "import json; print(len(json.load(open('$IDS'))))")
TARGET=$((NR * 16))
say "hard tail watcher armed (round2 target=$TARGET)"
last_change=$(date +%s); last_n=-1
while true; do
    now=$(date +%s)
    n=$(wc -l < "$OUT" 2>/dev/null || echo 0)
    if [ "$n" -ge "$TARGET" ]; then
        say "round hard_round2.jsonl reached $n/$TARGET"
        break
    fi
    if [ "$n" != "$last_n" ]; then last_n=$n; last_change=$now; fi
    if ! pgrep_sampler; then
        say "sampler not running at $n/$TARGET — restarting"
        $PY $ROOT/rft/sample_rft2.py --prompts-file "$PROMPTS" --out "$OUT" --prompt-ids "$IDS" \
            --n 16 --sample-offset 16 --concurrency 1000 --scorers 64 >> $ROOT/rft/hard_round2.log 2>&1 &
    elif [ $((now - last_change)) -ge 900 ]; then
        say "STALL: $OUT unchanged for $(( (now-last_change)/60 ))m at $n/$TARGET — restart sampler"
        kill_sampler
        $PY $ROOT/rft/sample_rft2.py --prompts-file "$PROMPTS" --out "$OUT" --prompt-ids "$IDS" \
            --n 16 --sample-offset 16 --concurrency 1000 --scorers 64 >> $ROOT/rft/hard_round2.log 2>&1 &
    fi
    sleep 60
done

# wait a moment for the sampler to flush/exit, then compute stage-2 remaining
sleep 15
$PY $ROOT/rft/hard_remaining.py --stage 2 >> "$LOG" 2>&1
say "HARD SAMPLING DONE — rewrite/filter deferred until API quota is restored"

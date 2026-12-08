#!/bin/bash
# Stall/crash watchdog for mixed_rl_b_512_lr35.
#
# Replaces the old watch_exp2.sh, which keyed on log freshness and therefore never fired: during a
# stall the log keeps growing (TransferQueue perf lines + "running: 6" heartbeats), so a stall looks
# exactly like a healthy run. This watches the *rollout* counters instead: if (step, finished) has not
# advanced for FREEZE_S seconds, the step is dead and the trainer is killed + relaunched.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
RUN=mixed_rl_b_512_lr35
LOG=$ROOT/logs/$RUN.out
ST=$ROOT/logs/.stall_state
XLOG=$ROOT/logs/stall_watchdog.log
FREEZE_S=${FREEZE_S:-2400}      # 40 min without a new finished sample => dead
MIN_UPTIME_S=${MIN_UPTIME_S:-1500}  # never judge a trainer that is still loading weights
COOLDOWN_S=900

cd "$ROOT" || exit 1
say() { echo "$(date '+%F %T') $*" >> "$XLOG"; }

trainer_pid() { ps -eo pid,args | grep -E "python[0-9.]* -m verl\.trainer\.main_ppo" | grep -v grep | awk '{print $1}' | head -1; }

P=$(trainer_pid)
now=$(date +%s)

if [ -z "$P" ]; then
  last=$(cat "$ROOT/logs/.stall_last_restart" 2>/dev/null || echo 0)
  if [ $(( now - last )) -lt $COOLDOWN_S ]; then say "no trainer, cooldown $(( COOLDOWN_S - (now-last) ))s left"; exit 0; fi
  say "trainer absent -> relaunch (resume from newest ckpt)"
  echo "$now" > "$ROOT/logs/.stall_last_restart"
  source opd_merge/exp2_env.sh
  setsid nohup bash opd_merge/relaunch_exp2.sh "${PPO_TOK:-2048}" >> "$ROOT/logs/stall_restart.out" 2>&1 &
  exit 0
fi

# uptime guard
up=$(ps -o etimes= -p "$P" 2>/dev/null | tr -d ' ')
[ -z "${up:-}" ] && exit 0
if [ "$up" -lt "$MIN_UPTIME_S" ]; then exit 0; fi

cur_line=$(grep -a "finished:" "$LOG" | tail -1)
finished=$(echo "$cur_line" | grep -oE "finished: [0-9]+" | awk '{print $2}')
step=$(grep -a -oE "step:[0-9]+ - " "$LOG" | tail -1 | tr -dc '0-9')
[ -z "${finished:-}" ] && exit 0
[ -z "${step:-}" ] && step=0

read -r s_pid s_fin s_step s_ts < "$ST" 2>/dev/null || true
if [ "${s_pid:-}" != "$P" ] || [ "${s_fin:-}" != "$finished" ] || [ "${s_step:-}" != "$step" ]; then
  echo "$P $finished $step $now" > "$ST"; exit 0
fi

frozen=$(( now - ${s_ts:-$now} ))
if [ "$frozen" -lt "$FREEZE_S" ]; then exit 0; fi

say "FROZEN ${frozen}s at step=$step finished=$finished (pid $P) -> kill + relaunch"
echo "$now" > "$ROOT/logs/.stall_last_restart"
kill -TERM "$P" 2>/dev/null
for _ in $(seq 1 24); do sleep 5; [ -z "$(trainer_pid)" ] && break; done
[ -n "$(trainer_pid)" ] && kill -KILL "$(trainer_pid)" 2>/dev/null
sleep 10
source opd_merge/exp2_env.sh
setsid nohup bash opd_merge/relaunch_exp2.sh "${PPO_TOK:-2048}" >> "$ROOT/logs/stall_restart.out" 2>&1 &
say "relaunched"
echo "$(date +%s) 0 0 $(date +%s)" > "$ST"

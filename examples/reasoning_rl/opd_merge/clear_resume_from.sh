#!/usr/bin/env bash
# Drop the forced RESUME_FROM only once THIS resumed run has saved a fresh checkpoint, so later
# guardian restarts go back to newest-ckpt behaviour instead of replaying from the old step.
#
#   bash opd_merge/clear_resume_from.sh
#
# A ckpt holding a file newer than the marker written when RESUME_FROM was installed counts as
# "this run saved something"; the pre-existing old-lineage checkpoints do not. Directory mtime is
# useless here: the writer overwrites files in place, so the dir timestamp stays at creation time.
set -uo pipefail
ROOT=/opt/huawei/dataset/lhy/reasoning_RL
cd "$ROOT" || exit 1
# shellcheck disable=SC1091
source opd_merge/exp2_env.sh 2>/dev/null || true
RUN_NAME=${RUN_NAME:-mixed_rl_b_512_lr35}
ENVF=opd_merge/exp2_env.sh
MARK=$ROOT/logs/.resume_from_set_at

grep -q '^export RESUME_FROM=' "$ENVF" || exit 0
[ -f "$MARK" ] || { date +%s > "$MARK"; exit 0; }

FRESH=""
for d in "$ROOT"/checkpoints_mixed_rl/"$RUN_NAME"/global_step_*; do
    [ -d "$d" ] || continue
    [ "$(find "$d" -type f | wc -l)" -ge 60 ] || continue      # ignore rotation stubs
    if [ -n "$(find "$d" -maxdepth 2 -type f -newer "$MARK" -print -quit)" ]; then
        FRESH=$(basename "$d"); break
    fi
done
[ -n "$FRESH" ] || exit 0

sed -i '/^export RESUME_FROM=/d' "$ENVF"
rm -f "$MARK"
echo "[$(date '+%F %T')] $FRESH saved by the resumed run — cleared RESUME_FROM" \
    >> "$ROOT/logs/lr_schedule.log"
echo "cleared RESUME_FROM after $FRESH"

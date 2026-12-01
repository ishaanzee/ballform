#!/bin/bash
# The full RF-DETR-M fine-tune on this Mac, safe to interrupt: run it again and it continues from the
# last finished epoch. See docs/detector-finetune.md ("resuming after a restart").
#
#   nohup scripts/run_detector_finetune.sh </dev/null >/dev/null 2>&1 &
#
# Log: <output>/train.log. PID of this loop: <output>/run.pid (kill it to stop; the trainer goes with it).
set -u

# Keep the Mac from idle-sleeping for as long as this script runs.
if [ -z "${BALLFORM_FINETUNE_AWAKE:-}" ]; then
    BALLFORM_FINETUNE_AWAKE=1 exec caffeinate -i "$0" "$@"
fi

REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${BALLFORM_FINETUNE_OUTPUT:-$HOME/Documents/ballform-detector-data/runs/m640}"
# The first run's settings are the defaults; a later run (scripts/run_detector_finetune_v2.sh) sets these.
DATASET="${BALLFORM_FINETUNE_DATA:-$HOME/Documents/ballform-detector-data/dataset}"
EPOCHS="${BALLFORM_FINETUNE_EPOCHS:-40}"
EXTRA=()
[ -n "${BALLFORM_FINETUNE_EARLY_STOP:-}" ] && EXTRA+=(--early-stop "$BALLFORM_FINETUNE_EARLY_STOP")
[ -n "${BALLFORM_FINETUNE_WARM_START:-}" ] && EXTRA+=(--warm-start "$BALLFORM_FINETUNE_WARM_START")
LOG="$OUT/train.log"
PIDFILE="$OUT/run.pid"
MAX_FAILURES=5
RETRY_SECONDS="${BALLFORM_FINETUNE_RETRY_SECONDS:-60}"
# The versions the run started with (2026-11-29). A restart days later must load the same code, so
# they are pinned here and not left to whatever is newest then.
PACKAGES=(--with "rfdetr[train,loggers]==1.12.1" --with "torch==2.14.0" --with "torchvision==0.29.0"
          --with "pytorch-lightning==2.6.6" --with "wandb==0.31.2" --with onnx --with onnxsim)
# MPS may hold at most 0.8 x 28 GB (the recommended maximum on this 36 GB Mac) = 22.5 GB. Training peaks
# at about 16.5 GB; if it ever grows past the limit it fails with an out-of-memory error and the loop
# below resumes it, where the default (1.7) lets it swap until the machine stalls.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.65

mkdir -p "$OUT"
say() { echo "[launcher $(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG"; }

if [ -f "$PIDFILE" ]; then
    other="$(cat "$PIDFILE")"
    if [ -n "$other" ] && [ "$other" != "$$" ] && ps -o command= -p "$other" 2>/dev/null | grep -q run_detector_finetune; then
        echo "already running as PID $other (see $LOG)" >&2
        exit 1
    fi
fi
if ! command -v uv >/dev/null; then
    say "uv is not on PATH; cannot start"
    exit 1
fi
echo $$ > "$PIDFILE"

# Everything below a process, deepest first (uv -> python -> its data workers).
tree() {
    local kid
    for kid in $(pgrep -P "$1"); do tree "$kid"; done
    echo "$1"
}

child=""
watcher=""
stop() {
    say "stopped by a signal"
    [ -n "$watcher" ] && kill "$watcher" 2>/dev/null
    if [ -n "$child" ]; then
        pids="$(tree "$child")"
        kill $pids 2>/dev/null
        sleep 10
        kill -9 $pids 2>/dev/null   # a trainer stuck swapping does not answer the first signal
    fi
    rm -f "$PIDFILE"
    exit 143
}
trap stop TERM INT HUP

# Once a minute, look for a run that is alive but not training, and say so in the log (at most every
# ten minutes). It never kills anything. The trainer rewrites <output>/heartbeat after every batch.
watch() {
    local last=0 now age typical slow_since level reason
    while sleep 60; do
        now=$(date +%s)
        reason=""
        level=$(sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null)
        [ "${level:-1}" -ge 4 ] && reason="system memory is critically low (pressure level $level, $(sysctl -n vm.swapusage | sed 's/  */ /g'))"
        if [ -f "$OUT/heartbeat" ] && [ -z "$(find "$OUT/heartbeat" -newer "$PIDFILE" 2>/dev/null)" ]; then
            :   # left by an earlier start; this one has not finished a batch yet
        elif [ -f "$OUT/heartbeat" ]; then
            read -r typical slow_since < "$OUT/heartbeat"
            age=$((now - $(stat -f %m "$OUT/heartbeat")))
            if [ "$age" -ge 300 ]; then
                reason="${reason:+$reason; }no batch has finished for $age s (typical step ${typical} s)"
            elif [ "${slow_since:-0}" -gt 0 ] && [ $((now - slow_since)) -ge 300 ]; then
                reason="${reason:+$reason; }steps have taken over 10x the typical ${typical} s for $((now - slow_since)) s"
            fi
        fi
        if [ -n "$reason" ] && [ $((now - last)) -ge 600 ]; then
            say "WARNING: $reason"
            last=$now
        fi
    done
}

# Changes whenever an epoch finishes: the per-epoch checkpoint's timestamp and the epochs logged.
progress() {
    echo "$(stat -f %m "$OUT/last.ckpt" 2>/dev/null) $(cat "$OUT/epochs.jsonl" 2>/dev/null | wc -l | tr -d ' ')"
}

cd "$REPO" || exit 1
watch &
watcher=$!
failures=0
while true; do
    before="$(progress)"
    say "starting train --resume (attempt after $failures failures without progress), repository $REPO"
    PYTHONUNBUFFERED=1 uv run "${PACKAGES[@]}" python scripts/train_detector.py train \
        --data "$DATASET" --output "$OUT" \
        --epochs "$EPOCHS" --batch-size 4 --grad-accum 4 --device mps --quiet --resume --wandb \
        ${EXTRA[@]+"${EXTRA[@]}"} \
        </dev/null >> "$LOG" 2>&1 &
    child=$!
    wait "$child"
    status=$?
    child=""
    if [ "$status" -eq 0 ]; then
        say "finished: $OUT/basketball-rfdetr-ballform.onnx"
        kill "$watcher" 2>/dev/null
        rm -f "$PIDFILE"
        exit 0
    fi
    if [ "$(progress)" != "$before" ]; then
        failures=0
    else
        failures=$((failures + 1))
    fi
    say "train exited with status $status; failures without progress: $failures of $MAX_FAILURES"
    if [ "$failures" -ge "$MAX_FAILURES" ]; then
        say "giving up"
        kill "$watcher" 2>/dev/null
        rm -f "$PIDFILE"
        exit 1
    fi
    sleep "$RETRY_SECONDS"
done

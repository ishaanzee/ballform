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
LOG="$OUT/train.log"
PIDFILE="$OUT/run.pid"
MAX_FAILURES=5
RETRY_SECONDS="${BALLFORM_FINETUNE_RETRY_SECONDS:-60}"
# The versions the run started with (2026-11-29). A restart days later must load the same code, so
# they are pinned here and not left to whatever is newest then.
PACKAGES=(--with "rfdetr[train,loggers]==1.12.1" --with "torch==2.14.0" --with "torchvision==0.29.0"
          --with "pytorch-lightning==2.6.6" --with onnx --with onnxsim)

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

child=""
stop() {
    say "stopped by a signal"
    [ -n "$child" ] && kill "$child" 2>/dev/null
    rm -f "$PIDFILE"
    exit 143
}
trap stop TERM INT HUP

# Changes whenever an epoch finishes: the per-epoch checkpoint's timestamp and the epochs logged.
progress() {
    echo "$(stat -f %m "$OUT/last.ckpt" 2>/dev/null) $(cat "$OUT/epochs.jsonl" 2>/dev/null | wc -l | tr -d ' ')"
}

cd "$REPO" || exit 1
failures=0
while true; do
    before="$(progress)"
    say "starting train --resume (attempt after $failures failures without progress), repository $REPO"
    PYTHONUNBUFFERED=1 uv run "${PACKAGES[@]}" python scripts/train_detector.py train \
        --data "$HOME/Documents/ballform-detector-data/dataset" --output "$OUT" \
        --epochs 40 --batch-size 4 --grad-accum 4 --device mps --quiet --resume \
        </dev/null >> "$LOG" 2>&1 &
    child=$!
    wait "$child"
    status=$?
    child=""
    if [ "$status" -eq 0 ]; then
        say "finished: $OUT/basketball-rfdetr-ballform.onnx"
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
        rm -f "$PIDFILE"
        exit 1
    fi
    sleep "$RETRY_SECONDS"
done

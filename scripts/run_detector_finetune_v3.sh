#!/bin/bash
# The third fine-tune (dataset-v3, run m640-v3) and what follows it, safe to interrupt: run it again
# and it continues where it was. See docs/detector-finetune.md ("version 3").
#
#   cd ~/Documents/ballform/.claude/worktrees/finetune && nohup scripts/run_detector_finetune_v3.sh </dev/null >/dev/null 2>&1 &
#
# Training: scripts/run_detector_finetune.sh with the settings below (log: <output>/train.log).
# Afterwards (log: <output>/after-training.log): the test-split comparisons (dataset-v3 and dataset-v2),
# the broadcast and fixed-camera dev sets end to end with the new export (dev labels only), and the
# leave-one-game-out refit of the outcome model on the new broadcast runs.
set -u
if [ -z "${BALLFORM_FINETUNE_AWAKE:-}" ]; then
    BALLFORM_FINETUNE_AWAKE=1 exec caffeinate -i "$0" "$@"
fi
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA_ROOT="$HOME/Documents/ballform-detector-data"
export BALLFORM_FINETUNE_OUTPUT="$DATA_ROOT/runs/m640-v3"
export BALLFORM_FINETUNE_DATA="$DATA_ROOT/dataset-v3"
export BALLFORM_FINETUNE_EPOCHS=30
export BALLFORM_FINETUNE_EARLY_STOP=6
# Warm start from the second fine-tune's best weights (same ten classes, head checked at load).
export BALLFORM_FINETUNE_WARM_START="$DATA_ROOT/runs/m640-v2/checkpoint_best_ema.pth"
OUT="$BALLFORM_FINETUNE_OUTPUT"
mkdir -p "$OUT"
if [ ! -f "$OUT/basketball-rfdetr-ballform.onnx" ] || [ -f "$OUT/run.pid" ]; then
    "$HERE/run_detector_finetune.sh" || exit 1
fi

MAIN="$HOME/Documents/ballform"
PY="$MAIN/.venv/bin/python"
NEW="$OUT/basketball-rfdetr-ballform.onnx"
LOG="$OUT/after-training.log"
ARM="$MAIN/eval/staging/speed/detector-precision/v3-model"
say() { echo "[after-training $(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG"; }
cd "$HERE/.." || exit 1
export PYTHONPATH=.
say "start"
if [ ! -s "$OUT/compare-test.json" ]; then
    "$PY" scripts/train_detector.py compare --old "$MAIN/models/basketball-rfdetr.onnx" --new "$NEW" \
        --data "$BALLFORM_FINETUNE_DATA" --split test --report "$OUT/compare-test.json" > "$OUT/compare.log" 2>> "$LOG"
    say "compare on the dataset-v3 test split: exit $?"
fi
if [ ! -s "$OUT/compare-test-v2-dataset.json" ]; then
    "$PY" scripts/train_detector.py compare --old "$MAIN/models/basketball-rfdetr.onnx" --new "$NEW" \
        --data "$DATA_ROOT/dataset-v2" --split test --report "$OUT/compare-test-v2-dataset.json" \
        > "$OUT/compare-v2-dataset.log" 2>> "$LOG"
    say "compare on the dataset-v2 test split: exit $?"
fi
if [ ! -s "$ARM/report.json" ]; then
    "$PY" scripts/detector_diagnosis/dev_arm.py v3-model "$NEW" >> "$LOG" 2>&1
    say "broadcast dev set end to end: exit $?"
fi
FIXED="$MAIN/eval/staging/speed/detector-precision/fixed-v3"
if [ ! -s "$FIXED/report.json" ]; then
    "$PY" scripts/detector_diagnosis/dev_arm.py fixed-v3 "$NEW" eval/fixed.csv fixed-shipped >> "$LOG" 2>&1
    say "fixed-camera dev set end to end: exit $?"
fi
if [ -s "$FIXED/report.json" ] && [ ! -s "$FIXED/against-fixed-v2.log" ]; then
    "$PY" -m app.evaluation --labels "$MAIN/eval/fixed.csv" --replay --jobs "$MAIN/data/jobs" --runs "$FIXED/runs" \
        --court-landmarks eval/court_landmarks.json --out "$FIXED/report-against-v2.json" \
        --compare "$MAIN/eval/staging/speed/detector-precision/fixed-v2/report.json" > "$FIXED/against-fixed-v2.log" 2>> "$LOG"
    say "fixed-camera dev set against the second retrain: exit $?"
fi
if [ -s "$ARM/report.json" ] && [ ! -s "$ARM/outcome-logo/outcome_model-v3-model.json" ]; then
    "$PY" scripts/detector_diagnosis/outcome_logo_arms.py "$ARM/outcome-logo" v3-model \
        > "$ARM/outcome-logo.log" 2>> "$LOG"
    say "outcome model refit on the new broadcast runs: exit $?"
fi
say "done"

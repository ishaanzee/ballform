"""Leave-one-game-out make/miss accuracy of the learned outcome model refit on each arm's own
measurements (dev labels only), so both detectors are judged by a model that never saw the game.

    PYTHONPATH=. python scripts/detector_diagnosis/outcome_logo.py
Writes the refit models under OUT/outcome-logo/ only (app/outcome_model.json is untouched).
"""
from __future__ import annotations

import sys
from pathlib import Path

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"
OUT = MAIN / "eval" / "staging" / "detector-diagnosis" / "outcome-logo"


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import train_outcome_model as T
    OUT.mkdir(parents=True, exist_ok=True)
    for arm, folder in (("B", "fp32-main"), ("N", "epoch10-model")):
        print(f"\n===== {arm}: outcome model refit on {folder} =====", flush=True)
        T.main(["--runs", str(ARMS / folder / "runs"), "--jobs", str(MAIN / "data" / "jobs"),
                "--labels", str(MAIN / "eval" / "labels.csv"), "--fixed", str(OUT / "none.csv"),
                "--rows", str(OUT / f"rows-{arm}.json"), "--out", str(OUT / f"outcome_model-{arm}.json"),
                "--workers", "7"])


if __name__ == "__main__":
    main()

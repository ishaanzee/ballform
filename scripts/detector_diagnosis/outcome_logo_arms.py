"""Leave-one-game-out make/miss accuracy of the outcome model refit on an arm's own measurements
(dev labels only), as outcome_logo.py does, for any arm folder under detector-precision.

    PYTHONPATH=. python scripts/detector_diagnosis/outcome_logo_arms.py <out dir> <arm folder> [<arm folder> ...]

Writes the refit models under <out dir> only (app/outcome_model.json is untouched).
"""
from __future__ import annotations

import sys
from pathlib import Path

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import train_outcome_model as T
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for folder in sys.argv[2:]:
        print(f"\n===== outcome model refit on {folder} =====", flush=True)
        T.main(["--runs", str(ARMS / folder / "runs"), "--jobs", str(MAIN / "data" / "jobs"),
                "--labels", str(MAIN / "eval" / "labels.csv"), "--fixed", str(out / "none.csv"),
                "--rows", str(out / f"rows-{folder}.json"), "--out", str(out / f"outcome_model-{folder}.json"),
                "--workers", "7"])


if __name__ == "__main__":
    main()

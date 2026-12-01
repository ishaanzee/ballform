"""Is the shooter still a detector "player" for the retrained model? For each baseline role box
(jump-shot or layup-dunk, 0.5 or more) within 0.4 s of a labeled release, look on the same frame
of each arm for a kept pose or an unposed player box over it (IoU 0.5), and count poses overall.

    PYTHONPATH=. python scripts/detector_diagnosis/shooter_boxes.py
"""
from __future__ import annotations

import collections
from pathlib import Path

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"
DIRS = {"B": ARMS / "fp32-main", "N": ARMS / "epoch10-model"}


def iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def main() -> None:
    from app import evaluation as EV
    from app.analyzer import load_scoring_inputs
    by_job = collections.defaultdict(list)
    for label in EV.read_labels(MAIN / "eval" / "labels.csv"):
        if label.release_s is not None:
            by_job[label.job_id].append(label.release_s)
    c = collections.Counter()
    for job, releases in by_job.items():
        arms = {arm: load_scoring_inputs(d / "runs" / job / "scoring_inputs.pkl.gz") for arm, d in DIRS.items()}
        fps = arms["B"]["fps"]
        frames = {arm: {f["frame"]: f for f in inputs["player_frames"]} for arm, inputs in arms.items()}
        for arm in arms:
            for f in frames[arm].values():
                c[arm, "frames"] += 1
                c[arm, "poses"] += len(f["players"])
                c[arm, "unposed boxes"] += len(f["unposed"])
                near = any(abs(f["frame"] - r * fps) <= .4 * fps for r in releases)
                if near:
                    c[arm, "release frames"] += 1
                    c[arm, "release poses"] += len(f["players"])
                    c[arm, "release unposed"] += len(f["unposed"])
        for number, f in frames["B"].items():
            if not any(abs(number - r * fps) <= .4 * fps for r in releases):
                continue
            for kind, conf, box in f["events"]:
                if kind not in ("jump_shot", "layup_dunk") or conf < .5:
                    continue
                c["baseline shooter boxes"] += 1
                for arm in arms:
                    g = frames[arm].get(number)
                    if g is None:
                        continue
                    posed = any(p.box is not None and iou(p.box, box) >= .5 for p in g["players"])
                    unposed = any(iou(b, box) >= .5 for _, b in g["unposed"])
                    role = any(k in ("jump_shot", "layup_dunk") and iou(b, box) >= .5 for k, _, b in g["events"])
                    c[arm, "shooter box has a kept pose"] += posed
                    c[arm, "shooter box is an unposed player"] += (not posed) and unposed
                    c[arm, "shooter box has neither"] += (not posed) and (not unposed)
                    c[arm, "shooter box has a role event >= .3"] += role
    for key, value in sorted(c.items(), key=str):
        print(key, value)


if __name__ == "__main__":
    main()

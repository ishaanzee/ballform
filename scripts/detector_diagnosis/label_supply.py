"""How many frames the baseline runs offer for distilling ball-in-basket and role-class labels
on the dev clips, and how the two arms' class confidences compare around labeled releases.

    PYTHONPATH=. python scripts/detector_diagnosis/label_supply.py
"""
from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"
DIRS = {"B": ARMS / "fp32-main", "N": ARMS / "epoch10-model"}
OUT = MAIN / "eval" / "staging" / "detector-diagnosis"


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from app import evaluation as EV
    from app.analyzer import load_scoring_inputs
    by_job = collections.defaultdict(list)
    for label in EV.read_labels(MAIN / "eval" / "labels.csv"):
        if label.release_s is not None:
            by_job[label.job_id].append(label)
    c = collections.Counter()
    peaks = collections.defaultdict(list)
    widths = []
    supply = []
    for job, labels in by_job.items():
        arms = {arm: load_scoring_inputs(d / "runs" / job / "scoring_inputs.pkl.gz") for arm, d in DIRS.items()}
        fps = arms["B"]["fps"]
        c["clips"] += 1
        for arm, inputs in arms.items():
            for f in inputs["player_frames"]:
                kinds = {k for k, conf, _ in f["events"]}
                for k in kinds:
                    c[arm, "frames with", k] += 1
                c[arm, "frames with possession"] += bool(f["possession"])
        for label in labels:
            c["shots", label.outcome] += 1
            for arm, inputs in arms.items():
                # class 2 in the two seconds after release (arrival is 0.3-1.8 s after it)
                frames = [(f["frame"], conf, box) for f in inputs["player_frames"]
                          if label.release_s * fps <= f["frame"] <= (label.release_s + 2.5) * fps
                          for k, conf, box in f["events"] if k == "ball_in_basket"]
                strong = [x for x in frames if x[1] >= .5]
                c[arm, label.outcome, "shots with class 2 >= .3"] += bool(frames)
                c[arm, label.outcome, "shots with class 2 >= .5"] += bool(strong)
                c[arm, label.outcome, "class-2 frames >= .3"] += len({x[0] for x in frames})
                c[arm, label.outcome, "class-2 frames >= .5"] += len({x[0] for x in strong})
                if arm == "B" and frames:
                    supply.append({"job": job, "release_s": label.release_s, "outcome": label.outcome,
                                   "frames": [[x[0], round(x[1], 3), [round(v, 4) for v in x[2]]] for x in frames]})
                    for _, conf, (x1, y1, x2, y2) in frames:
                        rims = [r for f in inputs["player_frames"] if f["frame"] == _ for _c, r in f["rims"]]
                        if rims:
                            r = min(rims, key=lambda r: abs((r[0] + r[2]) - (x1 + x2)))
                            widths.append(((x2 - x1) / (r[2] - r[0]), (y2 - y1) * inputs["height"] / ((r[2] - r[0]) * inputs["width"])))
                around = [f for f in inputs["player_frames"]
                          if (label.release_s - .4) * fps <= f["frame"] <= (label.release_s + .4) * fps]
                for kind in ("jump_shot", "layup_dunk", "shot_block"):
                    peak = max((conf for f in around for k, conf, _ in f["events"] if k == kind), default=0.)
                    peaks[arm, label.shot_type, kind].append(peak)
                    c[arm, "release frames with", kind] += sum(any(k == kind and conf >= .5 for k, conf, _ in f["events"]) for f in around)
                peaks[arm, label.shot_type, "possession"].append(
                    max((conf for f in around for conf, _ in f["possession"]), default=0.))
    for key, value in sorted(c.items(), key=lambda kv: str(kv[0])):
        print(key, value)
    print("\nclass-2 box size in rim widths (wide, tall): median",
          [round(statistics.median(x), 2) for x in zip(*widths)], "n", len(widths))
    print("\npeak class confidence within 0.4 s of the labeled release, by labeled type: median B -> N, share >= 0.5 B -> N")
    for (arm, shot_type, kind), values in sorted(peaks.items()):
        if arm == "B":
            other = peaks["N", shot_type, kind]
            print(f"  {shot_type or '(none)':10} {kind:11} n={len(values):3} median {statistics.median(values):.2f} -> "
                  f"{statistics.median(other):.2f}   >=0.5: {sum(v >= .5 for v in values)} -> {sum(v >= .5 for v in other)}")
    (OUT / "class2_supply.json").write_text(json.dumps(supply))


if __name__ == "__main__":
    main()

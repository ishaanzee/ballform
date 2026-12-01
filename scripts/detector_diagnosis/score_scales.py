"""Are the two detectors on the same score scale? For every role, possession, ball-in-basket and rim
box one arm's saved run holds (the app keeps them from 0.3; rims from rim.MIN_CONFIDENCE), find the
other arm's box of the same kind on the same frame (IoU 0.5) and compare the two scores. No inference.

    PYTHONPATH=. python scripts/detector_diagnosis/score_scales.py <new arm folder> [<labels csv>]

Prints, per kind: boxes of each arm, the share the other arm also has, the score quantiles of matched
pairs, and how many of the shipped arm's boxes at 0.5 or more the new arm has at each lower cut.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"


def iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def boxes(frame):
    found = collections.defaultdict(list)
    for kind, conf, box in frame.get("events", []):
        found[kind].append((conf, box))
    for conf, box in frame.get("possession") or []:
        found["possession"].append((conf, box))
    for conf, box in frame.get("rims") or []:
        found["rim"].append((conf, box))
    return found


def main() -> None:
    from app import evaluation as EV
    from app.analyzer import load_scoring_inputs
    new = sys.argv[1]
    labels = Path(sys.argv[2]) if len(sys.argv) > 2 else MAIN / "eval" / "labels.csv"
    old = "fixed-shipped" if "fixed" in labels.name else "fp32-main"
    releases = collections.defaultdict(list)
    for label in EV.read_labels(labels):
        if label.release_s is not None:
            releases[label.job_id].append(label.release_s)
    pairs = collections.defaultdict(list)      # kind -> (old score, new score or 0)
    reverse = collections.defaultdict(list)    # kind -> (new score, old score or 0)
    near_pairs = collections.defaultdict(list)
    for job, times in releases.items():
        try:
            runs = [load_scoring_inputs(ARMS / arm / "runs" / job / "scoring_inputs.pkl.gz") for arm in (old, new)]
        except FileNotFoundError:
            continue
        fps = runs[0]["fps"]
        frames = [{f["frame"]: f for f in run["player_frames"]} for run in runs]
        for number in set(frames[0]) & set(frames[1]):
            a, b = boxes(frames[0][number]), boxes(frames[1][number])
            near = any(-.4 * fps <= number - t * fps <= .4 * fps for t in times)
            for kind in set(a) | set(b):
                for conf, box in a.get(kind, []):
                    other = max((c for c, x in b.get(kind, []) if iou(box, x) >= .5), default=0.)
                    pairs[kind].append((conf, other))
                    if near:
                        near_pairs[kind].append((conf, other))
                for conf, box in b.get(kind, []):
                    other = max((c for c, x in a.get(kind, []) if iou(box, x) >= .5), default=0.)
                    reverse[kind].append((conf, other))
    for title, table in (("all frames", pairs), ("within 0.4 s of a labeled release", near_pairs)):
        print(f"\n== shipped boxes and the new arm's score for the same box ({title})")
        for kind in sorted(table):
            p = np.asarray(table[kind])
            matched = p[p[:, 1] > 0]
            sure = p[p[:, 0] >= .5]
            q = lambda v: "/".join(f"{x:.2f}" for x in np.quantile(v, [.25, .5, .75])) if len(v) else "-"
            print(f"{kind:15} shipped {len(p):6}  also in new {len(matched) / len(p):5.0%}  shipped q {q(matched[:, 0])}  "
                  f"new q {q(matched[:, 1])}  median(new-shipped) {np.median(matched[:, 1] - matched[:, 0]) if len(matched) else 0:+.2f}")
            if len(sure):
                print(f"{'':15} shipped >=0.5: {len(sure):6}; new arm has it at >=0.5 {np.mean(sure[:, 1] >= .5):4.0%}, "
                      f">=0.4 {np.mean(sure[:, 1] >= .4):4.0%}, >=0.3 {np.mean(sure[:, 1] >= .3):4.0%}, not at all {np.mean(sure[:, 1] == 0):4.0%}")
    print("\n== new arm's boxes and the shipped score for the same box (all frames)")
    for kind in sorted(reverse):
        p = np.asarray(reverse[kind])
        print(f"{kind:15} new {len(p):6}  also in shipped {np.mean(p[:, 1] > 0):5.0%}  new-only at >=0.5: {int(np.sum((p[:, 1] == 0) & (p[:, 0] >= .5)))}")


if __name__ == "__main__":
    main()

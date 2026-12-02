"""What the two arms' saved runs hold around each labeled dev shot, summed by the label's outcome and
by the cause the swap attribution gave (no inference): balls before the release, in flight and at
the rim, ball-in-basket firings on makes and on misses, shooter poses, and rim box geometry.

    DIAGNOSIS_OUT=<folder> PYTHONPATH=. python scripts/detector_diagnosis/window_compare.py <new arm folder>
"""
from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"
OUT = Path(os.environ.get("DIAGNOSIS_OUT", MAIN / "eval" / "staging" / "detector-diagnosis"))


def iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def main() -> None:
    from app import evaluation as EV
    from app.analyzer import load_scoring_inputs
    new = sys.argv[1]
    attribution = json.loads((OUT / "attribution.json").read_text()) if (OUT / "attribution.json").exists() else {}
    cause = {}
    for title, items in attribution.items():
        if title.startswith(("shots lost", "make/miss calls lost", "type calls lost")):
            for key, d in items.items():
                for piece, undone in d["by"].items():
                    if undone and piece in ("balls", "bibev", "players", "rims", "roles"):
                        cause.setdefault(key, set()).add(piece)
    by_job = collections.defaultdict(list)
    for label in EV.read_labels(MAIN / "eval" / "labels.csv"):
        if label.release_s is not None:
            by_job[label.job_id].append(label)
    total = collections.defaultdict(lambda: collections.Counter())
    rim_shift = []
    bib = collections.defaultdict(list)
    for job, labels in by_job.items():
        runs = {arm: load_scoring_inputs(ARMS / folder / "runs" / job / "scoring_inputs.pkl.gz")
                for arm, folder in (("B", "fp32-main"), ("N", new))}
        fps, width, height = runs["B"]["fps"], runs["B"]["width"], runs["B"]["height"]
        frames = {arm: {f["frame"]: f for f in run["player_frames"]} for arm, run in runs.items()}
        common = sorted(set(frames["B"]) & set(frames["N"]))
        for number in common:
            a, b = frames["B"][number].get("rims") or [], frames["N"][number].get("rims") or []
            for _, box in a:
                other = max(b, key=lambda r: iou(box, r[1]), default=None)
                if other and iou(box, other[1]) >= .3:
                    w = box[2] - box[0]
                    o = other[1]
                    rim_shift.append(((o[2] - o[0]) / w, (o[3] - o[1]) / (box[3] - box[1]), ((o[0] + o[2]) - (box[0] + box[2])) / 2 / w,
                                      (o[1] - box[1]) * height / (w * width), (o[3] - box[3]) * height / (w * width), iou(box, o)))
        for label in labels:
            r = label.release_s * fps
            groups = ["all", "label " + label.outcome] + ["cause " + c for c in cause.get(f"{job}@{label.release_s}", ())]
            window = [n for n in common if r - .6 * fps <= n <= r + 3 * fps]
            peaks = {}
            for arm in ("B", "N"):
                c = collections.Counter()
                best_bib, bib_frames = 0., 0
                for n in window:
                    f = frames[arm][n]
                    ball = f.get("ball")
                    phase = "before release" if n < r else "flight (to +1 s)" if n <= r + fps else "after +1 s"
                    c["frames " + phase] += 1
                    if ball is not None:
                        c["ball " + phase] += 1
                        other = frames["B" if arm == "N" else "N"][n].get("ball")
                        if other is None:
                            c["ball only this arm " + phase] += 1
                        elif np.hypot((ball.x - other.x) * width, (ball.y - other.y) * height) > 3 * max(ball.radius, other.radius) * max(width, height):
                            c["ball elsewhere than the other arm " + phase] += 1
                        rims = f.get("rims") or []
                        if n >= r and any(abs(ball.x - (x1 + x2) / 2) <= 1.5 * (x2 - x1)
                                          and y1 - 1.5 * (x2 - x1) * width / height <= ball.y <= y2 + 1.5 * (x2 - x1) * width / height
                                          for _, (x1, y1, x2, y2) in rims):
                            c["ball by the rim after release"] += 1
                    if n >= r:
                        confs = [conf for kind, conf, _ in f.get("events", []) if kind == "ball_in_basket"]
                        if confs:
                            bib_frames += 1
                            best_bib = max(best_bib, max(confs))
                    if abs(n - r) <= .4 * fps:
                        c["poses near release"] += len(f["players"])
                        c["frames near release"] += 1
                c["shots with ball-in-basket >= .3"] += best_bib >= .3
                c["shots with ball-in-basket >= .5"] += best_bib >= .5
                c["ball-in-basket frames"] += bib_frames
                c["shots"] += 1
                peaks[arm] = (best_bib, bib_frames)
                for g in groups:
                    total[(g, arm)].update(c)
            bib[label.outcome].append((*peaks["B"], *peaks["N"]))
    keys = ["shots", "ball before release", "ball flight (to +1 s)", "ball after +1 s", "ball by the rim after release",
            "ball only this arm before release", "ball only this arm flight (to +1 s)", "ball only this arm after +1 s",
            "ball elsewhere than the other arm flight (to +1 s)", "ball elsewhere than the other arm after +1 s",
            "poses near release", "shots with ball-in-basket >= .3", "shots with ball-in-basket >= .5", "ball-in-basket frames"]
    for g in sorted({g for g, _ in total}):
        print(f"\n== {g}")
        for k in keys:
            print(f"  {k:52} shipped {total[(g, 'B')][k]:7}   new {total[(g, 'N')][k]:7}")
    for outcome, rows in bib.items():
        p = np.asarray(rows)
        print(f"\nball-in-basket after the release, label {outcome} ({len(p)} shots): frames per shot mean shipped {p[:, 1].mean():.1f} "
              f"new {p[:, 3].mean():.1f}; fires at .5: shipped {np.mean(p[:, 0] >= .5):.0%} new {np.mean(p[:, 2] >= .5):.0%}; "
              f"5+ frames: shipped {np.mean(p[:, 1] >= 5):.0%} new {np.mean(p[:, 3] >= 5):.0%}")
    s = np.asarray(rim_shift)
    names = ["width ratio", "height ratio", "centre x shift / width", "top shift / width", "bottom shift / width", "IoU"]
    print("\nrim boxes of the new arm against the shipped arm's on the same frame (median, 5%-95%):", len(s))
    for i, name in enumerate(names):
        print(f"  {name:24} {np.median(s[:, i]):+.3f}  ({np.quantile(s[:, i], .05):+.3f} to {np.quantile(s[:, i], .95):+.3f})")


if __name__ == "__main__":
    main()

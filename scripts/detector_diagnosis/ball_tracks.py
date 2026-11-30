"""Frame-by-frame comparison of the two arms' chosen ball, over all dev clips and inside the
flight window of each labeled shot (release to release + 1.5 s).

    PYTHONPATH=. python scripts/detector_diagnosis/ball_tracks.py
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"
DIRS = {"B": ARMS / "fp32-main", "N": ARMS / "epoch10-model"}
OUT = MAIN / "eval" / "staging" / "detector-diagnosis"


def near_rim(ball, frame, width, height, reach=1.5):
    for _, (x1, y1, x2, y2) in frame.get("rims") or []:
        w = x2 - x1
        if abs(ball.x - (x1 + x2) / 2) <= reach * w and y1 - reach * w * width / height <= ball.y <= y2 + reach * w * width / height:
            return True
    return False


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from replay_swaps import is_bib_ball
    from app import evaluation as EV
    from app.analyzer import load_scoring_inputs
    labels = collections.defaultdict(list)
    for label in EV.read_labels(MAIN / "eval" / "labels.csv"):
        if label.release_s is not None:
            labels[label.job_id].append(label.release_s)
    total = collections.Counter()
    per_shot = []
    for job, releases in labels.items():
        b = load_scoring_inputs(DIRS["B"] / "runs" / job / "scoring_inputs.pkl.gz")
        n = load_scoring_inputs(DIRS["N"] / "runs" / job / "scoring_inputs.pkl.gz")
        width, height, fps = b["width"], b["height"], b["fps"]
        nf = {f["frame"]: f for f in n["player_frames"]}
        shot_counts = [collections.Counter() for _ in releases]
        for f in b["player_frames"]:
            g = nf.get(f["frame"])
            if g is None:
                total["frame only in B"] += 1
                continue
            bb, nb = f.get("ball"), g.get("ball")
            zone = "rim" if (bb is not None and near_rim(bb, f, width, height)) or (
                nb is not None and near_rim(nb, g, width, height)) else "open"
            if bb is None and nb is None:
                kind = "neither"
            elif bb is not None and nb is None:
                kind = "B only (class-2 box)" if is_bib_ball(bb, f, width, height) else "B only"
                # Did the new detector offer any candidate near the baseline's ball?
                if kind == "B only":
                    cands = n.get("ball_candidates", {}).get(f["frame"], [])
                    seen = any(math.hypot((c[0] - bb.x) * width, (c[1] - bb.y) * height) <= 3 * bb.radius * max(width, height)
                               for c in cands)
                    kind += ", N had a candidate there" if seen else ", N had no candidate there"
            elif bb is None:
                kind = "N only"
                cands = b.get("ball_candidates", {}).get(f["frame"], [])
                seen = any(math.hypot((c[0] - nb.x) * width, (c[1] - nb.y) * height) <= 3 * nb.radius * max(width, height)
                           for c in cands)
                kind += ", B had a candidate there" if seen else ", B had no candidate there"
            else:
                dist = math.hypot((bb.x - nb.x) * width, (bb.y - nb.y) * height)
                radius = max(bb.radius, nb.radius) * max(width, height)
                if dist <= 2 * radius:
                    kind = "same"
                elif is_bib_ball(bb, f, width, height):
                    kind = "differ, B on a class-2 box"
                else:
                    kind = "differ"
            total[zone, kind] += 1
            for k, release in enumerate(releases):
                if release * fps <= f["frame"] <= (release + 1.5) * fps:
                    shot_counts[k][zone, kind] += 1
                    total["flight", zone, kind] += 1
        for release, counts in zip(releases, shot_counts):
            per_shot.append({"job": job, "label_release_s": release,
                             "counts": {" / ".join(k): v for k, v in counts.items()}})
    for key, value in sorted(total.items(), key=lambda kv: str(kv[0])):
        print(key, value)
    (OUT / "ball_tracks.json").write_text(json.dumps(
        {"total": {" / ".join(k) if isinstance(k, tuple) else k: v for k, v in total.items()}, "per_shot": per_shot}, indent=1))


if __name__ == "__main__":
    main()

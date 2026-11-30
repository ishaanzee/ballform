"""Baseline balls at the rim that the retrained detector does not offer at all, in the 2.5 s
after each labeled release: how big they are against the rim, and contact sheets to check by
eye whether a real ball is there (plus decoys: the same spot a second before the release).

    PYTHONPATH=. python scripts/detector_diagnosis/net_balls.py
"""
from __future__ import annotations

import collections
import json
import math
import random
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"
DIRS = {"B": ARMS / "fp32-main", "N": ARMS / "epoch10-model"}
OUT = MAIN / "eval" / "staging" / "detector-diagnosis" / "net-balls"
SAMPLE, DECOYS, PER_SHEET = 48, 8, 4


def rim_of(frame):
    return max(frame["rims"], key=lambda r: r[0])[1] if frame.get("rims") else None


def tile(image, ball, rim, width, height, number):
    x1, y1, x2, y2 = rim
    w = (x2 - x1) * width
    cx, cy = (x1 + x2) / 2 * width, (y1 + y2) / 2 * height
    half = 1.7 * w
    a, b, c, d = int(max(0, cx - half)), int(max(0, cy - half * .8)), int(min(width, cx + half)), int(min(height, cy + half * .8))
    crop = image[b:d, a:c]
    scale = 440 / max(crop.shape[1], 1)
    plain = cv2.resize(crop, (440, max(1, round(crop.shape[0] * scale))), interpolation=cv2.INTER_CUBIC)
    marked = plain.copy()
    bx, by = (ball.x * width - a) * scale, (ball.y * height - b) * scale
    r = max(6., ball.radius * max(width, height) * scale) + 4
    # Corner ticks around the claimed ball, so the marker hides nothing.
    for sx in (-1, 1):
        for sy in (-1, 1):
            p = (round(bx + sx * r), round(by + sy * r))
            cv2.line(marked, p, (round(p[0] - sx * 6), p[1]), (0, 0, 255), 1)
            cv2.line(marked, p, (p[0], round(p[1] - sy * 6)), (0, 0, 255), 1)
    canvas = np.zeros((356, 890, 3), np.uint8)
    for k, img in enumerate((plain, marked)):
        img = img[:356]
        canvas[:img.shape[0], k * 450:k * 450 + img.shape[1]] = img
    cv2.rectangle(canvas, (0, 0), (70, 30), (0, 0, 0), -1)
    cv2.putText(canvas, str(number), (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
    return canvas


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from replay_swaps import is_bib_ball
    from app import evaluation as EV
    from app.analyzer import load_scoring_inputs
    OUT.mkdir(parents=True, exist_ok=True)
    found, ratios = [], collections.defaultdict(list)
    counts = collections.Counter()
    by_job = collections.defaultdict(list)
    for label in EV.read_labels(MAIN / "eval" / "labels.csv"):
        if label.release_s is not None:
            by_job[label.job_id].append(label)
    for job, labels in by_job.items():
        b = load_scoring_inputs(DIRS["B"] / "runs" / job / "scoring_inputs.pkl.gz")
        n = load_scoring_inputs(DIRS["N"] / "runs" / job / "scoring_inputs.pkl.gz")
        width, height, fps = b["width"], b["height"], b["fps"]
        nf = {f["frame"]: f for f in n["player_frames"]}
        for label in labels:
            shot_frames = 0
            for f in b["player_frames"]:
                if not label.release_s * fps <= f["frame"] <= (label.release_s + 2.5) * fps:
                    continue
                ball, rim, g = f.get("ball"), rim_of(f), nf.get(f["frame"])
                if ball is None or rim is None or g is None:
                    continue
                x1, y1, x2, y2 = rim
                w = x2 - x1
                at_net = abs(ball.x - (x1 + x2) / 2) <= .75 * w and y1 - .5 * w * width / height <= ball.y <= y2 + 1.3 * w * width / height
                if not at_net:
                    continue
                counts[label.outcome, "B ball at the net"] += 1
                ratio = 2 * ball.radius * max(width, height) / (w * width)
                if is_bib_ball(ball, f, width, height):
                    counts[label.outcome, "class-2 box"] += 1
                    ratios["class-2 box"].append(ratio)
                    continue
                nb = g.get("ball")
                near = lambda x, y: math.hypot((x - ball.x) * width, (y - ball.y) * height) <= 3 * ball.radius * max(width, height)
                if nb is not None and near(nb.x, nb.y):
                    counts[label.outcome, "N has it too"] += 1
                    ratios["both"].append(ratio)
                    continue
                offered = any(near(c[0], c[1]) for c in n.get("ball_candidates", {}).get(f["frame"], []))
                counts[label.outcome, "N lacks it, candidate there" if offered else "N lacks it, no candidate"] += 1
                ratios["N lacks"].append(ratio)
                if not offered:
                    shot_frames += 1
                    found.append({"job": job, "release_s": label.release_s, "outcome": label.outcome, "frame": f["frame"],
                                  "ball": [ball.x, ball.y, ball.radius, ball.confidence], "rim": list(rim), "ratio": round(ratio, 2)})
            counts[label.outcome, "shots with such frames"] += bool(shot_frames)
    for key, value in sorted(counts.items()):
        print(key, value)
    for key, values in ratios.items():
        q = statistics.quantiles(values, n=10)
        print("ball diameter / rim width,", key, "n", len(values), "p10 %.2f median %.2f p90 %.2f" % (q[0], statistics.median(values), q[-1]))
    (OUT / "frames.json").write_text(json.dumps(found))
    rng = random.Random(11)
    made = [x for x in found if x["outcome"] == "made"]
    missed = [x for x in found if x["outcome"] == "missed"]
    rng.shuffle(made)
    rng.shuffle(missed)
    # One frame per shot first, so the sample spans clips.
    def spread(rows, k):
        seen, out = set(), []
        for x in rows:
            if (x["job"], x["release_s"]) not in seen:
                seen.add((x["job"], x["release_s"]))
                out.append(x)
        return out[:k]
    items = [{**x, "kind": "net_ball"} for x in spread(made, SAMPLE * 2 // 3) + spread(missed, SAMPLE // 3)]
    for x in spread(made[::-1], DECOYS):
        items.append({**x, "kind": "decoy", "frame": max(0, x["frame"] - round(1.6 * 60))})
    rng.shuffle(items)
    from types import SimpleNamespace
    for start in range(0, len(items), PER_SHEET):
        tiles = []
        for number, item in enumerate(items[start:start + PER_SHEET], start + 1):
            source = next(iter(sorted((MAIN / "data" / "jobs" / item["job"]).glob("input.*"))))
            video = cv2.VideoCapture(str(source))
            video.set(cv2.CAP_PROP_POS_FRAMES, item["frame"])
            ok, image = video.read()
            video.release()
            if not ok:
                item["kind"] += " (unreadable)"
                continue
            height, width = image.shape[:2]
            item["item"], item["sheet"] = number, start // PER_SHEET + 1
            tiles.append(tile(image, SimpleNamespace(x=item["ball"][0], y=item["ball"][1], radius=item["ball"][2]),
                              item["rim"], width, height, number))
        cv2.imwrite(str(OUT / f"sheet-{start // PER_SHEET + 1:02d}.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (OUT / "key.json").write_text(json.dumps(items, indent=1))
    print(len(items), "items")


if __name__ == "__main__":
    main()

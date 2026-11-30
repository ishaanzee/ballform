"""Build the box-labeled detector dataset from Ballform's own dev clips (pseudo-labels).

Stages, each cached under the data root (default ~/Documents/ballform-detector-data):

    plan     list the usable clips, their game/video group and split; refuses blind clips
    dense    current detector over every analyzed frame of the fixed-camera clips
    crops    native-resolution re-detections around the predicted ball and the rim
    label    turn tracks, interpolation and re-detections into per-frame boxes
    sheets   contact sheets of a random sample for checking by eye (with planted decoys)
    review   fold the reviewers' verdicts into measured error rates per source and class
    export   write the COCO dataset (train/valid/test, split by game or video)

See docs/detector-finetune.md. Run with `uv run python scripts/build_detector_dataset.py <stage>`.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import gzip
import json
import os
import pickle
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.basketball import BasketballDetector, preprocess  # noqa: E402

SOURCE = Path(os.environ.get("BALLFORM_SOURCE", Path.home() / "Documents/ballform"))
DATA = Path(os.environ.get("BALLFORM_DETECTOR_DATA", Path.home() / "Documents/ballform-detector-data"))
EVAL = SOURCE / "eval"

# Output index = Roboflow COCO category id, as in the published model (0 is its unused supercategory).
CLASS_NAMES = {1: "ball", 2: "ball-in-basket", 3: "number", 4: "player", 5: "player-in-possession",
               6: "player-jump-shot", 7: "player-layup-dunk", 8: "player-shot-block", 9: "referee", 10: "rim"}
BALL, BALL_IN_BASKET, NUMBER, REFEREE, RIM = 1, 2, 3, 9, 10
BALLS = {1, 2}
PLAYERS = {4, 5, 6, 7, 8}

BLIND_FILES = ("holdout.csv", "holdout2.csv", "holdout3.csv", "holdout4.csv", "fixed-holdout.csv")
BLIND_STAGING = ("holdout4", "fixed-holdout")
SEED = 20261126


# ---------------------------------------------------------------- clips and splits

def _rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def group_of(notes: str):
    """Game or video a clip was cut from: the unit that must not straddle a split."""
    video = re.search(r"FIXED youtube:([\w-]{11})", notes)
    if video:
        return "yt:" + video.group(1)
    game = re.search(r"\b([A-Z]{2,3}@[A-Z]{2,3} \d{4}-\d\d-\d\d)", notes)
    if game:
        return "game:" + game.group(1)
    event = re.search(r"ESPN event (\d+)", notes) or re.search(r"game (\d{10})", notes)
    return "event:" + event.group(1) if event else None


def blind_sets():
    """Job ids and game/video groups of every blind set. Only ids and source notes are read."""
    jobs, groups = set(), set()
    files = [EVAL / name for name in BLIND_FILES if (EVAL / name).exists()]
    for sub in BLIND_STAGING:
        staged = sorted(glob.glob(str(EVAL / "staging" / sub / "*.csv")))
        files += [Path(p) for p in staged]
        for path in staged:
            stem = Path(path).name.split(".")[0]
            groups.add(("yt:" if sub == "fixed-holdout" else "event:") + stem)
    for path in files:
        for row in _rows(path):
            if row.get("job_id"):
                jobs.add(row["job_id"])
            notes = row.get("notes", "")
            for pattern, prefix in ((r"youtube:([\w-]{11})", "yt:"), (r"ESPN event (\d+)", "event:"),
                                    (r"game (\d{10})", "event:"),
                                    (r"\b([A-Z]{2,3}@[A-Z]{2,3} \d{4}-\d\d-\d\d)", "game:")):
                groups.update(prefix + found for found in re.findall(pattern, notes))
    return jobs, groups


def plan(include_staged=True):
    """Clips by job id: source kind, group, labeled release times. Blind clips raise."""
    blind_jobs, blind_groups = blind_sets()
    sources = [("broadcast", EVAL / "labels.csv"), ("fixed", EVAL / "fixed.csv")]
    if include_staged:
        # Fixed-camera dev clips staged for fixed.csv but not committed yet (not the blind fixed-holdout).
        sources += [("fixed_staged", Path(p)) for p in sorted(glob.glob(str(EVAL / "staging/fixed/*.csv")))
                    if ".first." not in p]
    clips = {}
    for kind, path in sources:
        for row in _rows(path):
            job = row["job_id"]
            if not job:
                continue
            clip = clips.setdefault(job, {"job": job, "kind": kind, "group": None, "releases": [], "ids": set()})
            clip["group"] = clip["group"] or group_of(row["notes"])
            clip["ids"].update("event:" + e for e in re.findall(r"ESPN event (\d+)", row["notes"]))
            clip["ids"].update("event:" + e for e in re.findall(r"game (\d{10})", row["notes"]))
            if row["release_s"]:
                clip["releases"].append(float(row["release_s"]))
    usable = {}
    for job, clip in clips.items():
        if job in blind_jobs or clip["group"] in blind_groups or clip["ids"] & blind_groups:
            raise SystemExit(f"{job} ({clip['group']}) belongs to a blind set; refusing to build")
        if clip["group"] is None or not (SOURCE / "data/jobs" / job / "input.mp4").exists():
            continue
        clip["ids"] = sorted(clip["ids"])
        clip["fixed"] = clip["kind"] != "broadcast"
        usable[job] = clip
    assign_splits(usable)
    return usable


def assign_splits(clips):
    """Whole games/videos go to one split. Fixed videos are few, so they are placed by hand-free
    seeded draw within camera type: one to valid and two to test, the rest to train."""
    rng = random.Random(SEED)
    fixed = sorted({c["group"] for c in clips.values() if c["fixed"]})
    games = sorted({c["group"] for c in clips.values() if not c["fixed"]})
    rng.shuffle(fixed)
    rng.shuffle(games)
    split = {}
    for index, group in enumerate(fixed):
        split[group] = "test" if index < 2 else "valid" if index == 2 else "train"
    n_test, n_valid = round(len(games) * .15), round(len(games) * .10)
    for index, group in enumerate(games):
        split[group] = "test" if index < n_test else "valid" if index < n_test + n_valid else "train"
    for clip in clips.values():
        clip["split"] = split[clip["group"]]


# ---------------------------------------------------------------- detector

class Detector:
    """The shipped ONNX detector with every class kept and a low threshold, for labeling."""

    def __init__(self, path=None, backend=None):
        # "auto" takes the MLX port when fast_rfdetr is importable (same outputs, faster), else Core ML.
        self.inner = BasketballDetector(path or SOURCE / "models/basketball-rfdetr.onnx",
                                        backend=backend or os.environ.get("BALLFORM_LABEL_BACKEND", "auto"))
        self.session = self.inner.session
        self.input = self.session.get_inputs()[0].name if self.session is not None else None

    def __call__(self, image, threshold=.15):
        """[(class, score, x1, y1, x2, y2)] in pixels of `image`."""
        if self.session is None:
            outputs = [np.asarray(v) for v in self.inner._fast.raw(image)]
        else:
            outputs = self.session.run(None, {self.input: preprocess(image)})
        boxes = next(v for v in outputs if v.shape[-1] == 4)[0]
        logits = next(v for v in outputs if v.shape[-1] == 11)[0]
        scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        height, width = image.shape[:2]
        found = []
        for query, category in zip(*np.nonzero(scores >= threshold)):
            if category == 0:
                continue
            cx, cy, w, h = boxes[query]
            found.append((int(category), float(scores[query, category]),
                          float(np.clip(cx - w / 2, 0, 1) * width), float(np.clip(cy - h / 2, 0, 1) * height),
                          float(np.clip(cx + w / 2, 0, 1) * width), float(np.clip(cy + h / 2, 0, 1) * height)))
        return found

    def region(self, frame, box, threshold=.15):
        """Detections inside frame[y1:y2, x1:x2], in full-frame pixels."""
        x1, y1, x2, y2 = box
        return [(c, s, a + x1, b + y1, cc + x1, d + y1) for c, s, a, b, cc, d in self(frame[y1:y2, x1:x2], threshold)]


def side_regions(width, height):
    crop = round(width * .60)
    return [(0, 0, crop, height), (width - crop, 0, width, height)]


def native_crop(center, width, height, size=640):
    """A size x size window (clamped to the frame) around a point: the detector sees native pixels."""
    size_w, size_h = min(size, width), min(size, height)
    x1 = int(np.clip(round(center[0] - size_w / 2), 0, width - size_w))
    y1 = int(np.clip(round(center[1] - size_h / 2), 0, height - size_h))
    return x1, y1, x1 + size_w, y1 + size_h


def frames_of(job, wanted=None, stride=1):
    """Yield (index, frame) for the wanted frame numbers (or every `stride`-th), decoded in order."""
    capture = cv2.VideoCapture(str(SOURCE / "data/jobs" / job / "input.mp4"))
    wanted = None if wanted is None else set(wanted)
    last = max(wanted) if wanted else None
    index = 0
    while True:
        if last is not None and index > last:
            break
        if (wanted is None and index % stride == 0) or (wanted is not None and index in wanted):
            ok, frame = capture.read()
            if not ok:
                break
            yield index, frame
        elif not capture.grab():
            break
        index += 1
    capture.release()


def video_info(job):
    capture = cv2.VideoCapture(str(SOURCE / "data/jobs" / job / "input.mp4"))
    info = {"width": int(capture.get(3)), "height": int(capture.get(4)), "fps": capture.get(5),
            "frames": int(capture.get(7))}
    capture.release()
    # The dense pass samples about 15 frames a second: enough to track the ball, half the inference.
    info["stride"] = max(1, round(info["fps"] / 15))
    return info


def saved_run(job):
    """Frame-loop measurements of the last eval rerun of a dev clip, or None."""
    path = EVAL / "runs" / job / "scoring_inputs.pkl.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


def _round(dets):
    return [[c, round(s, 4), round(a, 1), round(b, 1), round(cc, 1), round(d, 1)] for c, s, a, b, cc, d in dets]


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(temporary, "wt") as handle:
        json.dump(value, handle)
    temporary.replace(path)


def _load(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


# ---------------------------------------------------------------- stage: dense

def stage_dense(args):
    """Fixed clips with no saved eval run get their ball timeline here: the full view about 15
    times a second, plus the app's two side crops when the full view has no ball at 0.65 (what the
    app itself runs), all classes at 0.15. Clips with a saved run reuse its ball track instead."""
    import time
    clips = [c for c in plan(not args.no_staged).values()
             if c["fixed"] and not (EVAL / "runs" / c["job"] / "scoring_inputs.pkl.gz").exists()]
    detector = None
    for number, clip in enumerate(sorted(clips, key=lambda c: c["job"])):
        out = DATA / "cache/dense" / f"{clip['job']}.json.gz"
        if out.exists():
            continue
        detector = detector or Detector()
        info = video_info(clip["job"])
        frames, calls, started = {}, 0, time.time()
        for index, frame in frames_of(clip["job"], stride=info["stride"]):
            full = detector(frame)
            side = []
            calls += 1
            if not any(c in BALLS and s >= .65 for c, s, *_ in full):
                for region in side_regions(info["width"], info["height"]):
                    side += detector.region(frame, region)
                    calls += 1
            frames[index] = {"full": _round(full), "side": _round(side)}
        _save(out, {**info, "job": clip["job"], "frames": frames})
        print(f"dense {number + 1}/{len(clips)} {clip['job']} {len(frames)} frames "
              f"{calls} calls {(time.time() - started) / calls * 1000:.0f} ms/call", flush=True)


# ---------------------------------------------------------------- timelines, tracks, rims

ANCHOR = .6          # a detection this sure can anchor a track or bracket an interpolation
MAX_BRACKET = 8      # analyzed frames between the two anchors an interpolated ball sits between
QUOTAS = {True: {"release": 6, "rim": 12, "interp": 12, "net_fp": 6, "hand": 4, "no_ball": 4, "random": 16},
          False: {"release": 2, "rim": 2, "interp": 2, "net_fp": 2, "hand": 1, "no_ball": 0, "random": 1}}


def box_iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1e-9)


def as_ball(det):
    c, s, x1, y1, x2, y2 = det
    return {"x": (x1 + x2) / 2, "y": (y1 + y2) / 2, "r": max(x2 - x1, y2 - y1) / 2, "score": s, "cls": c,
            "box": [x1, y1, x2, y2]}


def merge_balls(dets, threshold=.25):
    """Ball detections of one frame, duplicates across views merged.

    Only class 1: the detector's ball-in-basket class boxes the whole hoop and net with a ball in
    it (as wide as the rim), so it says where a make is, not where the ball is."""
    kept = []
    for det in sorted((d for d in dets if d[0] == BALL and d[1] >= threshold), key=lambda d: -d[1]):
        ball = as_ball(det)
        if not any(np.hypot(ball["x"] - k["x"], ball["y"] - k["y"]) < max(ball["r"], k["r"]) for k in kept):
            kept.append(ball)
    return kept


def whole_view(side, width):
    """Side-crop detections without those cut by a crop's inner edge: they are fragments of
    objects the full view or the other crop covers (the app drops them the same way)."""
    left_edge, right_edge = round(width * .60), width - round(width * .60)
    return [d for d in side if not (abs(d[4] - left_edge) < 4 or abs(d[2] - right_edge) < 4)]


def timeline_of(clip):
    """Per analyzed frame: ball candidates, rim boxes, wrists and ball-in-basket boxes, in pixels.

    Comes from the dense pass where there is one, else from the saved eval run (its tracked ball
    only, one per frame)."""
    job = clip["job"]
    info = video_info(job)
    width, height = info["width"], info["height"]
    balls, rims, wrists, basket, players = {}, {}, {}, {}, {}
    dense_path = DATA / "cache/dense" / f"{job}.json.gz"
    if dense_path.exists():
        dense = _load(dense_path)
        info["stride"] = dense["stride"]
        info["dense"] = {int(f): v for f, v in dense["frames"].items()}
        for f, v in info["dense"].items():
            dets = v["full"] + v["side"]
            balls[f] = merge_balls(dets)
            rims[f] = [(d[1], d[2:6]) for d in dets if d[0] == RIM and d[1] >= .4]
            players[f] = [d[2:6] for d in dets if d[0] in PLAYERS and d[1] >= .5]
            basket[f] = [d[2:6] for d in dets if d[0] == BALL_IN_BASKET and d[1] >= .3]
    else:
        run = saved_run(job)
        if run is None:
            return None
        info["stride"], info["dense"] = run["stride"], {}
        for pf in run["player_frames"]:
            f = pf["frame"]
            balls[f] = []
            rims[f] = [(c, [b[0] * width, b[1] * height, b[2] * width, b[3] * height]) for c, b in pf["rims"] if c >= .4]
            basket[f] = [[b[0] * width, b[1] * height, b[2] * width, b[3] * height]
                         for name, c, b in pf["events"] if name == "ball_in_basket"]
        for b in run["balls"]:
            r = b.radius * max(width, height)
            x, y = b.x * width, b.y * height
            balls.setdefault(b.frame, []).append({"x": x, "y": y, "r": r, "score": b.confidence, "cls": BALL,
                                                  "box": [x - r, y - r, x + r, y + r]})
        for pose in run["poses"]:
            for name in ("left_wrist", "right_wrist"):
                x, y, c = pose.landmarks[name]
                if c >= .5:
                    wrists.setdefault(pose.frame, []).append((x * width, y * height))
    info["analyzed"] = sorted(balls)
    return info, balls, rims, wrists, basket, players


def static_clusters(balls, info, zones=None):
    """Spots where a 'ball' sits still for a second or more: a held or resting ball, or a false one
    (crowd, referee, stanchion). They are kept out of the tracks and settled by eye.

    `zones(f)` gives the net zones at frame f. Candidates there are left alone: balls come and go
    through a net, so the spot has no single answer; the approach rule in label_frame covers it."""
    second = info["fps"] / info["stride"]
    points = sorted(((c["score"], f, c) for f, cs in balls.items() for c in cs if c["score"] >= .3
                     and not (zones and any(inside((c["x"], c["y"]), zone) for zone in zones(f)))),
                    key=lambda p: -p[0])
    clusters, used = [], set()
    for _, _, seed in points:
        if id(seed) in used:
            continue
        reach = max(1.2 * seed["r"], 5 * info["height"] / 1080)
        members = [(f, c) for _, f, c in points
                   if id(c) not in used and np.hypot(c["x"] - seed["x"], c["y"] - seed["y"]) <= reach]
        frames = sorted({f for f, _ in members})
        if len(frames) >= max(8, .6 * second) and (frames[-1] - frames[0]) / info["fps"] >= 1.:
            used.update(id(c) for _, c in members)
            clusters.append({"x": float(np.median([c["x"] for _, c in members])),
                             "y": float(np.median([c["y"] for _, c in members])),
                             "r": float(np.median([c["r"] for _, c in members])),
                             "score": float(np.median([c["score"] for _, c in members])),
                             "frames": frames})
    return clusters, used


def build_tracks(balls, info, skip=()):
    """Greedy constant-velocity linking of ball candidates; returns the confident moving tracks."""
    scale, stride = info["height"] / 1080, info["stride"]
    active, finished = [], []
    for f in info["analyzed"]:
        cands = [c for c in balls.get(f, []) if id(c) not in skip]
        pairs = []
        for t, track in enumerate(active):
            gap = (f - track["last"]) / stride
            px, py = track["x"] + track["vx"] * gap, track["y"] + track["vy"] * gap
            gate = (25 * scale + .6 * np.hypot(track["vx"], track["vy"])) * gap + 2 * track["r"] + 10 * scale
            for c, cand in enumerate(cands):
                distance = np.hypot(cand["x"] - px, cand["y"] - py)
                if distance <= gate:
                    pairs.append((distance, t, c))
        taken_t, taken_c = set(), set()
        for _, t, c in sorted(pairs):
            if t in taken_t or c in taken_c:
                continue
            taken_t.add(t)
            taken_c.add(c)
            track, cand = active[t], cands[c]
            gap = (f - track["last"]) / stride
            vx, vy = (cand["x"] - track["x"]) / gap, (cand["y"] - track["y"]) / gap
            blend = .5 if len(track["dets"]) > 1 else 1.
            track.update(x=cand["x"], y=cand["y"], r=cand["r"], last=f,
                         vx=blend * vx + (1 - blend) * track["vx"], vy=blend * vy + (1 - blend) * track["vy"])
            track["dets"][f] = cand
        for c, cand in enumerate(cands):
            if c not in taken_c and cand["score"] >= .4:
                active.append({"x": cand["x"], "y": cand["y"], "r": cand["r"], "vx": 0., "vy": 0., "last": f,
                               "dets": {f: cand}})
        keep = []
        for track in active:
            (keep if (f - track["last"]) / stride < MAX_BRACKET else finished).append(track)
        active = keep
    tracks = []
    for track in finished + active:
        anchors = [c for c in track["dets"].values() if c["score"] >= ANCHOR]
        if len(anchors) < 5:
            continue
        extent = max(np.ptp([c["x"] for c in anchors]), np.ptp([c["y"] for c in anchors]))
        if extent < 1.5 * np.median([c["r"] for c in anchors]):
            continue
        tracks.append(track["dets"])
    return tracks


def predictions(tracks, f, stride):
    """Where each confident track puts the ball at frame f: on a sure detection ('track'),
    between two sure detections ('interp'), or unknown (covered by the track but not bracketed)."""
    found = []
    for number, dets in enumerate(tracks):
        frames = sorted(dets)
        if not frames[0] <= f <= frames[-1]:
            continue
        here = dets.get(f)
        if here and here["score"] >= ANCHOR:
            found.append({"track": number, "kind": "track", "x": here["x"], "y": here["y"], "r": here["r"],
                          "score": here["score"], "span": 0.})
            continue
        before = [g for g in frames if g < f and dets[g]["score"] >= ANCHOR]
        after = [g for g in frames if g > f and dets[g]["score"] >= ANCHOR]
        if not before or not after or (after[0] - before[-1]) / stride > MAX_BRACKET:
            found.append({"track": number, "kind": "unknown"})
            continue
        a, b = dets[before[-1]], dets[after[0]]
        w = (f - before[-1]) / (after[0] - before[-1])
        found.append({"track": number, "kind": "interp", "x": a["x"] + w * (b["x"] - a["x"]),
                      "y": a["y"] + w * (b["y"] - a["y"]), "r": a["r"] + w * (b["r"] - a["r"]),
                      "score": here["score"] if here else 0.,
                      "span": float(np.hypot(b["x"] - a["x"], b["y"] - a["y"]))})
    return found


def rim_clusters(rims, analyzed):
    """Rim boxes that stay put through a clip (a fixed camera's hoops)."""
    clusters = []
    for f, score, box in sorted(((f, s, b) for f, found in rims.items() for s, b in found), key=lambda r: -r[1]):
        for cluster in clusters:
            if box_iou(cluster["seed"], box) >= .4:
                cluster["members"].append((f, box))
                break
        else:
            clusters.append({"seed": box, "members": [(f, box)]})
    kept = []
    for cluster in clusters:
        boxes = np.asarray([b for _, b in cluster["members"]])
        frac = len({f for f, _ in cluster["members"]}) / max(len(analyzed), 1)
        if frac < .05:
            continue
        box = np.median(boxes, axis=0)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        kept.append({"box": [float(v) for v in box], "frac": round(frac, 3),
                     "spread": round(float(np.hypot(*centers.std(axis=0)) / max(box[2] - box[0], 1)), 3)})
    return kept


def net_zone(rim):
    """The hoop and the net under it (the rim class boxes the ring only)."""
    x1, y1, x2, y2 = rim
    w = x2 - x1
    return [x1 - .15 * w, y1 - .3 * (y2 - y1), x2 + .15 * w, y2 + w]


def under_net(rim):
    x1, y1, x2, y2 = rim
    w = x2 - x1
    return [x1 - .3 * w, y2, x2 + .3 * w, y2 + 1.6 * w]


def inside(point, box):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def far_from(ball, rim, widths=2.5):
    return np.hypot(ball["x"] - (rim[0] + rim[2]) / 2, ball["y"] - (rim[1] + rim[3]) / 2) > widths * (rim[2] - rim[0])


# ---------------------------------------------------------------- stage: select

def select_clip(clip):
    timeline = timeline_of(clip)
    if timeline is None:
        return None
    info, balls, rims, wrists, basket, players = timeline
    fixed, stride, fps = clip["fixed"], info["stride"], info["fps"]
    rng = random.Random(f"{SEED}:{clip['job']}")
    hoops = rim_clusters(rims, info["analyzed"]) if fixed else []
    marked = manual_hoops().get(clip["group"]) if fixed else None
    static_camera = fixed and (marked is not None or (bool(hoops) and all(h["spread"] < .25 for h in hoops)))
    still_rims = marked if marked is not None else [h["box"] for h in hoops]

    def rims_at(f):
        return still_rims if static_camera else [b for s, b in rims.get(f, []) if s >= .5]

    clusters, used = static_clusters(balls, info, lambda f: [net_zone(rim) for rim in rims_at(f)])
    tracks = build_tracks(balls, info, skip=used)
    tracked = {id(c) for dets in tracks for c in dets.values()}
    per_frame, pools = {}, collections.defaultdict(list)
    for index, f in enumerate(info["analyzed"]):
        preds = predictions(tracks, f, stride)
        known = [p for p in preds if p["kind"] != "unknown"]
        rim_boxes = rims_at(f)
        record = {"balls": known, "why": [], "static": [i for i, c in enumerate(clusters) if f in c["frames"]]}
        per_frame[f] = record
        ok = bool(known) and len(known) == len(preds)
        ball = known[0] if ok else None
        if ok:
            pools["random"].append(f)
            if any(abs(f / fps - release) <= (.2 if fixed else .07) for release in clip["releases"]):
                pools["release"].append(f)
            if any(not far_from(ball, rim, 3) for rim in rim_boxes):
                pools["rim"].append(f)
            if any(p["kind"] == "interp" for p in known):
                pools["interp"].append(f)
            loose = [c["box"] for c in balls.get(f, []) if id(c) not in tracked and id(c) not in used]
            for rim in rim_boxes:
                if not far_from(ball, rim):
                    continue
                zone = net_zone(rim)
                if any(inside(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), zone) for b in loose + basket.get(f, [])):
                    pools["net_fp"].append(f)
                under = under_net(rim)
                if (any(inside(w, under) for w in wrists.get(f, []))
                        or any(inside(((b[0] + b[2]) / 2, b[1]), under) for b in players.get(f, []))):
                    pools["hand"].append(f)
        elif fixed and rim_boxes and not preds:
            window = info["analyzed"][max(0, index - 3):index + 4]
            if not any(c["score"] >= .2 for g in window for c in balls.get(g, [])):
                pools["no_ball"].append(f)
    chosen = {}
    for why, quota in QUOTAS[fixed].items():
        pool = sorted(set(pools[why]))
        rng.shuffle(pool)
        picked = []
        for f in pool:
            if len(picked) >= quota:
                break
            if all(abs(f - g) >= 2 * stride for g in picked):
                picked.append(f)
        for f in picked:
            chosen.setdefault(f, []).append(why)
    for number, cluster in enumerate(clusters):
        # Three frames across each still spot, for the reviewer and as hard negatives if it is false.
        for f in sorted({cluster["frames"][round(q * (len(cluster["frames"]) - 1))] for q in (.1, .5, .9)}):
            chosen.setdefault(f, []).append(f"static{number}")
    frames = {}
    hoop_frames = set(sorted(chosen)[::max(1, len(chosen) // 6)])
    for f, why in sorted(chosen.items()):
        record = per_frame[f]
        record["why"] = why
        if static_camera:
            record["rims"] = [h["box"] for h in hoops] if f in hoop_frames else []
        else:
            record["rims"] = None        # per-frame rims: targets come from this frame's detections
        record["sweep"] = "no_ball" in why
        record["wrists"] = [list(w) for w in wrists.get(f, [])]
        frames[f] = record
    return {"job": clip["job"], "width": info["width"], "height": info["height"], "fps": fps, "stride": stride,
            "static_camera": static_camera, "hoops": hoops, "clusters": clusters,
            "tracks": [{str(f): [round(c["x"], 1), round(c["y"], 1), round(c["r"], 1), round(c["score"], 3)]
                        for f, c in dets.items()} for dets in tracks],
            "frames": frames}


def stage_select(args):
    clips = plan(not args.no_staged)
    summary = collections.Counter()
    for clip in sorted(clips.values(), key=lambda c: c["job"]):
        selected = select_clip(clip)
        if selected is None:
            summary["no timeline"] += 1
            continue
        _save(DATA / "cache/select" / f"{clip['job']}.json.gz", selected)
        summary[("clips", clip["kind"])] += 1
        summary[("clusters", clip["kind"])] += len(selected["clusters"])
        for record in selected["frames"].values():
            summary[("frames", clip["kind"])] += 1
            for why in record["why"]:
                summary[(clip["kind"], re.sub(r"\d+", "", why))] += 1
    for key in sorted(summary, key=str):
        print(key, summary[key])


# ---------------------------------------------------------------- stage: crops

def tiles(width, height, size=640):
    xs = sorted({round(v) for v in np.linspace(0, max(width - size, 0), int(np.ceil(width / size * 1.25)))})
    ys = sorted({round(v) for v in np.linspace(0, max(height - size, 0), int(np.ceil(height / size * 1.25)))})
    return [(x, y, min(x + size, width), min(y + size, height)) for y in ys for x in xs]


def stage_crops(args):
    """Detector passes for the selected frames: the full view and side crops where the dense pass
    did not already run them, and native-resolution crops at each predicted ball, each loose ball
    candidate, each rim and each still spot."""
    import time
    detector, calls, started = None, 0, time.time()
    paths = sorted(glob.glob(str(DATA / "cache/select/*.json.gz")))
    for number, path in enumerate(paths):
        selected = _load(path)
        job = selected["job"]
        out = DATA / "cache/crops" / f"{job}.json.gz"
        if out.exists():
            continue
        detector = detector or Detector()
        width, height = selected["width"], selected["height"]
        dense_path = DATA / "cache/dense" / f"{job}.json.gz"
        dense = _load(dense_path)["frames"] if dense_path.exists() else {}
        results = {}
        wanted = {int(f) for f in selected["frames"]}
        for f, frame in frames_of(job, wanted):
            record = selected["frames"][str(f)]

            def crop_at(x, y):
                nonlocal calls
                calls += 1
                region = native_crop((x, y), width, height)
                return {"region": list(region), "dets": _round(detector.region(frame, region))}

            if str(f) in dense:
                full, side = dense[str(f)]["full"], dense[str(f)]["side"]
            else:
                full, side = detector(frame), []
                calls += 1
                if not any(c in BALLS and s >= .65 for c, s, *_ in full):
                    for region in side_regions(width, height):
                        side += [d for d in detector.region(frame, region)
                                 if not ((region[0] > 0 and d[2] < region[0] + 4)
                                         or (region[2] < width and d[4] > region[2] - 4))]
                        calls += 1
                full, side = _round(full), _round(side)
            result = {"full": full, "side": side, "ball": [], "loose": [], "rim": [], "static": {}, "sweep": []}
            for pred in record["balls"]:
                result["ball"].append(crop_at(pred["x"], pred["y"]))
            spots = [selected["clusters"][i] for i in record["static"]]
            for index in record["static"]:
                cluster = selected["clusters"][index]
                result["static"][str(index)] = crop_at(cluster["x"], cluster["y"])
            for cand in merge_balls(full + side, .5):
                near = record["balls"] + spots
                if not any(np.hypot(cand["x"] - p["x"], cand["y"] - p["y"]) <= 2 * max(cand["r"], p["r"]) for p in near):
                    result["loose"].append({"cand": cand, **crop_at(cand["x"], cand["y"])})
            targets = record["rims"]
            if targets is None:
                targets = []
                for det in sorted((d for d in full + side if d[0] == RIM and d[1] >= .2), key=lambda d: -d[1]):
                    if not any(box_iou(det[2:6], t) >= .4 for t in targets):
                        targets.append(det[2:6])
            for target in targets:
                result["rim"].append({"target": target,
                                      **crop_at((target[0] + target[2]) / 2, (target[1] + target[3]) / 2)})
            if record["sweep"]:
                for region in tiles(width, height):
                    result["sweep"] += detector.region(frame, region)
                    calls += 1
                result["sweep"] = _round([d for d in result["sweep"] if d[0] in BALLS])
            results[f] = result
        _save(out, {"job": job, "frames": results})
        if calls:
            print(f"crops {number + 1}/{len(paths)} {job} {len(results)} frames, "
                  f"{calls} calls so far, {(time.time() - started) / calls * 1000:.0f} ms/call", flush=True)


# ---------------------------------------------------------------- stage: label

def load_verdicts():
    """Reviewed still spots: {"<job>:<cluster>": "ball" | "false:<kind>" | "unclear"}."""
    path = DATA / "review/static_verdicts.json"
    return json.loads(path.read_text()) if path.exists() else {}


def net_ball_checks():
    """Balls the pseudo-labels put inside a net, each checked by eye: {"<job>:<frame>": "yes" | "no" | "unsure"}.

    The first review found the net is where the labels fail: the current detector fires 'ball' on an
    empty net for many frames after a real ball went through, so a track into the net proves nothing."""
    path = DATA / "review/net_balls.json"
    return json.loads(path.read_text()) if path.exists() else {}


def confirm(pred, dets, kind):
    """The native-resolution re-detection that agrees with a predicted ball, or None."""
    gate = max(pred["r"], 4.) if kind != "interp" else max(2.5 * pred["r"], .35 * pred.get("span", 0.), 6.)
    need = .3 if kind == "interp" else .5
    agreeing = [c for c in merge_balls(dets, .15)
                if np.hypot(c["x"] - pred["x"], c["y"] - pred["y"]) <= gate and c["score"] >= need
                and .35 <= c["r"] / max(pred["r"], 1.) <= 2.5]
    return max(agreeing, key=lambda c: c["score"], default=None)


def distilled(dets):
    """Players (by role), referees and jersey numbers as the current detector sees them at 0.5."""
    kept = []
    for group in (PLAYERS | {REFEREE}, {NUMBER}):
        chosen = []
        for det in sorted((d for d in dets if d[0] in group and d[1] >= .5), key=lambda d: -d[1]):
            if not any(box_iou(det[2:6], other[2:6]) > .6 for other in chosen):
                chosen.append(det)
        kept += chosen
    return [{"cls": d[0], "box": [float(v) for v in d[2:6]], "src": "distill", "score": d[1]} for d in kept]


def fixed_hoops(selected, crops):
    """A fixed camera's hoops: each still rim cluster re-detected at native resolution.
    Returns (boxes, every cluster confirmed)."""
    boxes, sure = [], True
    for hoop in selected["hoops"]:
        seen, matches = 0, []
        for result in crops["frames"].values():
            for item in result["rim"]:
                if box_iou(item["target"], hoop["box"]) < .9:
                    continue
                seen += 1
                best = max((d for d in item["dets"] if d[0] == RIM and box_iou(d[2:6], hoop["box"]) >= .4),
                           key=lambda d: d[1], default=None)
                # A hoop the full view finds in a third of the frames only needs the native crop
                # to agree on where it is (large rims score lower there); a rarer one needs 0.5.
                if best and best[1] >= (.25 if hoop["frac"] >= .3 else .5):
                    matches.append(best[2:6])
        if len(matches) >= max(3, .6 * seen):
            boxes.append([float(v) for v in np.median(np.asarray(matches), axis=0)])
        else:
            sure = False
    return boxes, sure


def frame_rims(result):
    """A moving camera's rims in one frame: the full-view detection and its native-resolution
    re-detection must agree. Returns (boxes, nothing left uncertain)."""
    boxes, sure = [], True
    for item in result["rim"]:
        target = item["target"]
        seen = max((d[1] for d in result["full"] + result["side"] if d[0] == RIM and box_iou(d[2:6], target) >= .4),
                   default=0.)
        best = max((d for d in item["dets"] if d[0] == RIM and box_iou(d[2:6], target) >= .4),
                   key=lambda d: d[1], default=None)
        if best and ((seen >= .5 and best[1] >= .3) or best[1] >= .7):
            if not any(box_iou(best[2:6], b) >= .4 for b in boxes):
                boxes.append([float(v) for v in best[2:6]])
        elif seen >= .3 or (best and best[1] >= .3):
            sure = False
    return boxes, sure


def manual_hoops():
    """Hoops of the fixed-camera videos marked by hand: {"<group>": [[x1, y1, x2, y2], ...]}.

    A fixed camera's hoops do not move, and the current detector misses some of them outright
    (far hoops, side baskets, a backboard seen edge-on), so no pseudo-label can supply them. Where
    a video is listed here, the list says which hoops exist; a re-detected cluster refines each box."""
    path = DATA / "review/manual_hoops.json"
    return json.loads(path.read_text()) if path.exists() else {}


def hoops_of(clip, selected, crops, manual):
    """(rim boxes, source per box, all sure) for a fixed-camera clip."""
    found, sure = fixed_hoops(selected, crops) if selected["static_camera"] else ([], True)
    marked = manual.get(clip["group"])
    if marked is None:
        return found, ["rim_fixed"] * len(found), sure and bool(found)
    def centre(box):
        return np.asarray([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])

    matched, shifts = {}, []
    for index, box in enumerate(marked):
        width = box[2] - box[0]
        near = [f for f in found if np.hypot(*(centre(f) - centre(box))) <= 1.5 * width
                and .6 <= (f[2] - f[0]) / width <= 1.6]
        if near:
            matched[index] = min(near, key=lambda f: np.hypot(*(centre(f) - centre(box))))
            shifts.append(centre(matched[index]) - centre(box))
    # A tripod nudged between clips moves every hoop together: hoops with no re-detection of
    # their own follow the ones that have one, when those moved by more than marking error.
    shift = np.median(shifts, axis=0) if shifts else np.zeros(2)
    if np.hypot(*shift) <= 8:
        shift = np.zeros(2)
    boxes, sources = [], []
    for index, box in enumerate(marked):
        if index in matched:
            boxes.append(matched[index])
            sources.append("rim_fixed")
        else:
            boxes.append([float(box[0] + shift[0]), float(box[1] + shift[1]),
                          float(box[2] + shift[0]), float(box[3] + shift[1])])
            sources.append("rim_manual")
    return boxes, sources, True


def label_frame(clip, selected, f, record, result, hoops, verdicts, net_checks=None):
    job, fps = clip["job"], selected["fps"]
    out = {"job": job, "frame": f, "kind": clip["kind"], "group": clip["group"], "split": clip["split"],
           "why": record["why"], "boxes": [], "tags": [], "usable": False, "reject": None}

    def reject(reason):
        out["reject"] = reason
        return out

    dets = result["full"] + whole_view(result["side"], selected["width"])
    every = dets + [d for item in result["ball"] + result["rim"] for d in item["dets"]]
    if clip["fixed"]:
        rims, rim_sources, sure = hoops
    else:
        rims, sure = frame_rims(result)
        rim_sources = ["rim_frame"] * len(rims)
    if not sure:
        return reject("rim uncertain")
    zones = [net_zone(rim) for rim in rims]
    balls = []
    for pred, item in zip(record["balls"], result["ball"]):
        found = confirm(pred, item["dets"], pred["kind"])
        if found is None:
            return reject(f"{pred['kind']} ball not re-detected")
        if any(inside((found["x"], found["y"]), zone) for zone in zones):
            # A ball passes through a net in well under half a second; a 'ball' that sits in one
            # with no approach from outside is the empty-net false positive.
            track = selected["tracks"][pred["track"]]
            recent = [v for g, v in track.items() if f - .6 * fps <= int(g) < f and v[3] >= ANCHOR]
            if not any(not any(inside((v[0], v[1]), zone) for zone in zones) for v in recent):
                return reject("ball in net without approach")
            checked = (net_checks or {}).get(f"{job}:{f}")
            if checked is None:
                out["net_ball"] = [round(float(v), 1) for v in found["box"]]
                return reject("ball in net not checked by eye")
            if checked != "yes":
                return reject("ball in net not confirmed by eye")
        balls.append({"cls": BALL, "box": found["box"], "src": pred["kind"], "score": found["score"],
                      "x": found["x"], "y": found["y"], "r": found["r"]})
    spots = selected["clusters"]
    for cand in merge_balls(dets, .4):
        if any(np.hypot(cand["x"] - b["x"], cand["y"] - b["y"]) <= 1.5 * max(cand["r"], b["r"]) for b in balls):
            continue
        spot = next((i for i, c in enumerate(spots)
                     if np.hypot(cand["x"] - c["x"], cand["y"] - c["y"]) <= 1.5 * max(cand["r"], c["r"])
                     and (clip["fixed"] or c["frames"][0] <= f <= c["frames"][-1])), None)
        if spot is not None and verdicts.get(f"{job}:{spot}") != "false:net":
            verdict = verdicts.get(f"{job}:{spot}")
            if verdict is None:
                return reject("still spot not reviewed")
            if verdict.startswith("false"):
                out["tags"].append("still_" + verdict)
                continue
            crop = result["static"].get(str(spot))
            found = crop and verdict == "ball" and cand["score"] >= .5 and confirm(cand, crop["dets"], "track")
            if not found:
                return reject("still spot unclear")
            balls.append({"cls": BALL, "box": found["box"], "score": found["score"], "src": "static",
                          "x": found["x"], "y": found["y"], "r": found["r"]})
            continue
        if balls and any(inside((cand["x"], cand["y"]), zone) and all(far_from(b, rim) for b in balls)
                         for zone, rim in zip(zones, rims)):
            continue            # counted as a net false positive below
        # A lone detection with no track behind it is not labeled, however sure: the first review
        # found 2 of 16 such balls (confirmed again at native resolution) were faces or arms.
        return reject("unexplained ball candidate")
    for index, spot in enumerate(spots):
        if (verdicts.get(f"{job}:{index}") == "ball" and spot["frames"][0] <= f <= spot["frames"][-1]
                and not any(np.hypot(b["x"] - spot["x"], b["y"] - spot["y"]) <= 2 * spot["r"] for b in balls)):
            return reject("still ball not detected here")
    if not balls:
        # No ball anywhere: nothing at 0.2 in the full view, the side crops or a native-resolution
        # sweep of the whole frame. (The review found a ball in play in 10 of 60 such frames, so
        # the tag is listed in review/dropped_sources.json and these frames are not exported.)
        clean = record.get("sweep") and not any(d[0] in BALLS and d[1] >= .2 for d in dets + result["sweep"])
        if not (clean and rims):
            return reject("ball state unknown")
        out["tags"].append("rim_no_ball")
    baskets = []
    for rim, zone in zip(rims, zones):
        fired = [d for d in every if d[0] == BALL_IN_BASKET and box_iou(d[2:6], zone) >= .2]
        in_net = [b for b in balls if inside((b["x"], b["y"]), zone)]
        if in_net:
            # Ball-in-basket boxes the hoop and net with a ball in it. It is labeled only where a
            # ball confirmed by eye sits inside the net itself (between the ring's sides, from just
            # under the top of the ring to 0.95 ring widths below it) and the current detector
            # also fires the class there; the box is the detector's. One without the other is a
            # ball on the ring or under the net, or a make the detector missed: frame left out.
            w, centre = rim[2] - rim[0], (rim[0] + rim[2]) / 2
            inside_net = any(abs(b["x"] - centre) <= .4 * w and .05 * w <= b["y"] - rim[1] <= .95 * w for b in in_net)
            best = max((d for d in fired if d[1] >= .4), key=lambda d: d[1], default=None)
            if inside_net and best:
                baskets.append({"cls": BALL_IN_BASKET, "box": [float(v) for v in best[2:6]],
                                "src": "basket_checked", "score": best[1]})
            elif inside_net:
                return reject("ball inside the net, detector silent")
            elif best:
                return reject("ball at the rim, basket unclear")
            continue
        if balls and not all(far_from(b, rim) for b in balls):
            if any(d[1] >= .4 for d in fired):
                return reject("ball at the rim, basket unclear")
            continue
        under = under_net(rim)
        if any(d[1] >= .25 for d in fired) or any(
                d[0] == BALL and d[1] >= .25 and inside(((d[2] + d[4]) / 2, (d[3] + d[5]) / 2), zone) for d in every):
            out["tags"].append("net_fp")
        if (any(inside(w, under) for w in record.get("wrists", []))
                or any(d[0] in PLAYERS and d[1] >= .5 and inside(((d[2] + d[4]) / 2, d[3]), under) for d in dets)):
            out["tags"].append("hand_under_net")
        out["tags"].append("empty_net")
    out["tags"] = sorted(set(out["tags"]))
    out["boxes"] = ([{k: v for k, v in b.items() if k in ("cls", "box", "src", "score")} for b in balls] + baskets
                    + [{"cls": RIM, "box": rim, "src": source, "score": 1.} for rim, source in zip(rims, rim_sources)]
                    + distilled(dets))
    for box in out["boxes"]:
        box["score"] = round(float(box["score"]), 3)
        box["box"] = [round(float(np.clip(v, 0, limit)), 1) for v, limit in
                      zip(box["box"], (selected["width"], selected["height"]) * 2)]
    out["usable"] = True
    return out


def stage_label(args):
    clips, verdicts, manual = plan(not args.no_staged), load_verdicts(), manual_hoops()
    net_checks = net_ball_checks()
    summary = collections.Counter()
    for path in sorted(glob.glob(str(DATA / "cache/crops/*.json.gz"))):
        crops = _load(path)
        clip = clips[crops["job"]]
        selected = _load(DATA / "cache/select" / f"{clip['job']}.json.gz")
        hoops = hoops_of(clip, selected, crops, manual) if clip["fixed"] else None
        records = []
        for f, record in selected["frames"].items():
            if f not in crops["frames"]:
                continue
            labeled = label_frame(clip, selected, int(f), record, crops["frames"][f], hoops, verdicts, net_checks)
            records.append(labeled)
            fixed = "fixed" if clip["fixed"] else "broadcast"
            summary[(fixed, "usable" if labeled["usable"] else "rejected: " + labeled["reject"])] += 1
            if labeled["usable"]:
                for box in labeled["boxes"]:
                    summary[(fixed, "box", CLASS_NAMES[box["cls"]], box["src"])] += 1
                for tag in labeled["tags"]:
                    summary[(fixed, "tag", tag)] += 1
        _save(DATA / "labels" / f"{clip['job']}.json.gz", records)
    for key in sorted(summary, key=str):
        print(key, summary[key])


# ---------------------------------------------------------------- final frame choice

HARD = ("net_fp", "hand_under_net", "rim_no_ball", "still_false")
CAP = {True: 36, False: 5}     # frames kept per fixed / broadcast clip, hard negatives first
PRIORITY = ("interp", "rim", "release", "net_fp", "hand", "no_ball", "random")


def dropped_sources():
    """Label sources the review found too unreliable: {"<kind>/<class>/<src>": reason}."""
    path = DATA / "review/dropped_sources.json"
    return json.loads(path.read_text()) if path.exists() else {}


def final_records(clips):
    """The labeled frames that make the dataset: per clip, every hard negative, then the other
    usable frames up to the cap. Frames carrying a box from a dropped source are left out."""
    dropped, chosen = dropped_sources(), []
    for path in sorted(glob.glob(str(DATA / "labels/*.json.gz"))):
        records = [r for r in _load(path) if r["usable"]]
        if not records or records[0]["job"] not in clips:
            continue
        fixed = clips[records[0]["job"]]["fixed"]
        kind = "fixed" if fixed else "broadcast"
        records = [r for r in records
                   if not any(f"{kind}/{CLASS_NAMES[b['cls']]}/{b['src']}" in dropped for b in r["boxes"])
                   and not any(f"{kind}/tag/{t.split(':')[0]}" in dropped for t in r["tags"])]
        rng = random.Random(f"{SEED}:final:{records[0]['job']}" if records else SEED)
        rng.shuffle(records)

        def rank(record):
            hard = any(tag.startswith(HARD) for tag in record["tags"])
            order = min((PRIORITY.index(w) for w in record["why"] if w in PRIORITY), default=len(PRIORITY))
            return (not hard, order)

        records.sort(key=rank)
        hard = [r for r in records if any(tag.startswith(HARD) for tag in r["tags"])]
        chosen += hard + [r for r in records if r not in hard][:max(0, CAP[fixed] - len(hard))]
    return chosen


# ---------------------------------------------------------------- stage: sheets

SAMPLE = {"ball": 50, "ball-in-basket": 40, "rim": 40, "player": 30, "referee": 15, "number": 15}
TILE = 300


def _cut(frame, center, side, size=TILE):
    """A square window around a point (padded with black past the frame edge), resized."""
    height, width = frame.shape[:2]
    half = side / 2
    x1, y1 = int(round(center[0] - half)), int(round(center[1] - half))
    side = int(round(side))
    canvas = np.zeros((side, side, 3), np.uint8)
    sx1, sy1, sx2, sy2 = max(x1, 0), max(y1, 0), min(x1 + side, width), min(y1 + side, height)
    if sx2 > sx1 and sy2 > sy1:
        canvas[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = frame[sy1:sy2, sx1:sx2]
    scale = size / side
    image = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    return image, (x1, y1, scale)


def _outline(image, box, origin, color=(0, 255, 255), corners=False):
    x0, y0, scale = origin
    x1, y1, x2, y2 = [int(round((v - o) * scale)) for v, o in zip(box, (x0, y0, x0, y0))]
    x1, y1, x2, y2 = x1 - 2, y1 - 2, x2 + 2, y2 + 2
    if not corners:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
        return
    arm = max(6, (x2 - x1) // 4)
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(image, (cx, cy), (cx + dx * arm, cy), color, 1)
        cv2.line(image, (cx, cy), (cx, cy + dy * arm), color, 1)


def box_tile(frame, box, caption, person=False):
    """Context (box outlined) beside a zoom (corner ticks only, so the object is not hidden)."""
    size = max(box[2] - box[0], box[3] - box[1])
    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    wide, origin = _cut(frame, center, min(max(size * (1.8 if person else 10), 150 if person else 300), 1200))
    _outline(wide, box, origin)
    zoom, origin = _cut(frame, center, max(size * (1.2 if person else 3), 48))
    _outline(zoom, box, origin, corners=True)
    return _captioned(np.hstack([wide, zoom]), caption)


def net_tile(frame, rim, caption):
    """The hoop in context beside a clean zoom on the net and the space under it."""
    w = rim[2] - rim[0]
    center = ((rim[0] + rim[2]) / 2, (rim[1] + rim[3]) / 2)
    wide, origin = _cut(frame, center, max(8 * w, 200))
    _outline(wide, rim, origin, (0, 255, 0))
    zoom, _ = _cut(frame, (center[0], center[1] + .9 * w), max(3.6 * w, 64))
    return _captioned(np.hstack([wide, zoom]), caption)


def _captioned(image, caption):
    bar = np.full((22, image.shape[1], 3), 40, np.uint8)
    cv2.putText(bar, caption, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def stage_sheets(args):
    """Contact sheets of a seeded random sample of the final dataset, by label source and class,
    plus planted decoys (boxes moved off their object) that measure whether the reviewer looks."""
    clips = plan(not args.no_staged)
    rng = random.Random(SEED + 1)
    records = final_records(clips)
    out = DATA / "review" / (args.extra[0] if args.extra else "round1")
    out.mkdir(parents=True, exist_ok=True)
    # Optional second word: "netball" (only the balls in a net awaiting a check) or "frames"
    # (only the whole-frame completeness checks and the ball-in-basket boxes); default is the full sample.
    only = args.extra[1] if len(args.extra) > 1 else "all"
    items = []
    strata = collections.defaultdict(list)
    for record in records:
        kind = "fixed" if clips[record["job"]]["fixed"] else "broadcast"
        for index, box in enumerate(record["boxes"]):
            name = CLASS_NAMES[box["cls"]]
            strata[(kind, name, box["src"])].append((record, index))
    for (kind, name, src), found in sorted(strata.items()):
        rng.shuffle(found)
        quota = SAMPLE.get(name, 15 if name.startswith("player-") else 30)
        for record, index in found[:quota]:
            box = record["boxes"][index]
            sheet = ("ball" if box["cls"] == BALL else "basket" if box["cls"] == BALL_IN_BASKET else
                     "rim" if box["cls"] == RIM else "number" if box["cls"] == NUMBER else "person")
            items.append({"sheet": sheet, "kind": kind, "cls": name, "src": src, "job": record["job"],
                          "frame": record["frame"], "box": box["box"], "decoy": False})
            if box["cls"] in (BALL, RIM) and rng.random() < .12:
                clip = _load(DATA / "cache/select" / f"{record['job']}.json.gz")
                w, h = box["box"][2] - box["box"][0], box["box"][3] - box["box"][1]
                for _ in range(20):
                    x, y = rng.uniform(0, clip["width"] - w), rng.uniform(0, clip["height"] - h)
                    moved = [x, y, x + w, y + h]
                    if not any(box_iou(moved, [b["box"][0] - 2 * w, b["box"][1] - 2 * h, b["box"][2] + 2 * w,
                                               b["box"][3] + 2 * h]) > 0 for b in record["boxes"] if b["cls"] in (BALL, BALL_IN_BASKET, RIM)):
                        items.append({**items[-1], "box": [round(v, 1) for v in moved], "decoy": True})
                        break
    tagged = collections.defaultdict(list)
    for record in records:
        kind = "fixed" if clips[record["job"]]["fixed"] else "broadcast"
        for tag in record["tags"]:
            tagged[(kind, tag.split(":")[0])].append(record)
    for (kind, tag), found in sorted(tagged.items()):
        rng.shuffle(found)
        if tag == "still_false":
            continue
        for record in found[:30 if tag == "empty_net" else 60]:
            if tag == "rim_no_ball":
                items.append({"sheet": "frame", "kind": kind, "cls": "frame", "src": tag, "job": record["job"],
                              "frame": record["frame"], "decoy": False})
                continue
            for box in record["boxes"]:
                if box["cls"] == RIM:
                    items.append({"sheet": "net", "kind": kind, "cls": "net", "src": tag, "job": record["job"],
                                  "frame": record["frame"], "box": box["box"], "decoy": False})
    by_kind = collections.defaultdict(list)
    for record in records:
        if "rim_no_ball" not in record["tags"]:
            by_kind["fixed" if clips[record["job"]]["fixed"] else "broadcast"].append(record)
    for kind, found in sorted(by_kind.items()):
        rng.shuffle(found)
        for record in found[:30]:
            items.append({"sheet": "frame", "kind": kind, "cls": "frame", "src": "complete", "job": record["job"],
                          "frame": record["frame"], "decoy": False})
    reviewed = load_verdicts()
    for path in sorted(glob.glob(str(DATA / "cache/select/*.json.gz"))):
        selected = _load(path)
        if selected["job"] not in clips:
            continue
        for number, cluster in enumerate(selected["clusters"]):
            if f"{selected['job']}:{number}" in reviewed:
                continue
            r = cluster["r"]
            for f, record in selected["frames"].items():
                if f"static{number}" in record["why"]:
                    items.append({"sheet": "still", "kind": "fixed" if clips[selected["job"]]["fixed"] else "broadcast",
                                  "cls": "still", "src": f"{selected['job']}:{number}", "job": selected["job"],
                                  "frame": int(f), "decoy": False,
                                  "box": [cluster["x"] - r, cluster["y"] - r, cluster["x"] + r, cluster["y"] + r]})
    items = [i for i in items if only == "all" or (only == "frames" and i["sheet"] in ("frame", "basket"))]
    if only in ("all", "netball"):
        for path in sorted(glob.glob(str(DATA / "labels/*.json.gz"))):
            for record in _load(path):
                if record.get("net_ball") and record["job"] in clips:
                    items.append({"sheet": "ball", "kind": "fixed" if clips[record["job"]]["fixed"] else "broadcast",
                                  "cls": "ball", "src": "netball", "job": record["job"], "frame": record["frame"],
                                  "box": record["net_ball"], "decoy": False})
    order = list(range(len(items)))
    rng.shuffle(order)
    for number, index in enumerate(order):
        items[index]["id"] = f"{number + 1:04d}"
    by_job = collections.defaultdict(list)
    for item in items:
        by_job[item["job"]].append(item)
    labels = {(r["job"], r["frame"]): r for r in records}
    tiles_by_sheet = collections.defaultdict(list)
    for job, wanted in sorted(by_job.items()):
        for f, frame in frames_of(job, {item["frame"] for item in wanted}):
            for item in (i for i in wanted if i["frame"] == f):
                if item["sheet"] == "frame":
                    shown = frame.copy()
                    for box in labels.get((job, f), {"boxes": []})["boxes"]:
                        if box["cls"] in (BALL, BALL_IN_BASKET, RIM):
                            x1, y1, x2, y2 = [int(round(v)) for v in box["box"]]
                            cv2.rectangle(shown, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4),
                                          (0, 255, 0) if box["cls"] == RIM else (0, 255, 255), 1)
                    width = shown.shape[1]
                    halves = [shown] if width <= 1300 else [shown[:, :width // 2 + 100], shown[:, width // 2 - 100:]]
                    item["files"] = []
                    for side, half in zip("LR", halves):
                        name = f"frame_{item['id']}_{side}.jpg"
                        cv2.imwrite(str(out / name), _captioned(half, f"#{item['id']} {side}"), [cv2.IMWRITE_JPEG_QUALITY, 92])
                        item["files"].append(name)
                elif item["sheet"] == "net":
                    tiles_by_sheet[("net", item["src"])].append((item, net_tile(frame, item["box"], f"#{item['id']}")))
                else:
                    tile = box_tile(frame, item["box"], f"#{item['id']}  labeled: {item['cls']}"
                                    if item["sheet"] in ("person", "basket") else f"#{item['id']}",
                                    person=item["sheet"] == "person")
                    key = (item["sheet"], item["src"]) if item["sheet"] == "still" else (item["sheet"], "")
                    tiles_by_sheet[key].append((item, tile))
    for (sheet, group), found in sorted(tiles_by_sheet.items()):
        found.sort(key=lambda pair: (pair[0]["frame"] if sheet == "still" else pair[0]["id"]))
        if sheet == "still":
            name = f"still_{group.replace(':', '_')}.jpg"
            while len(found) < 3:
                found.append((None, np.zeros_like(found[0][1])))
            cv2.imwrite(str(out / name), np.hstack([tile for _, tile in found[:3]]), [cv2.IMWRITE_JPEG_QUALITY, 90])
            for item, _ in found:
                if item:
                    item["files"] = [name]
            continue
        for page in range(0, len(found), 12):
            chunk = found[page:page + 12]
            name = f"{sheet}{'_' + group if group else ''}_{page // 12 + 1:02d}.jpg"
            blank = np.zeros_like(chunk[0][1])
            cells = [tile for _, tile in chunk] + [blank] * (-len(chunk) % 3)
            rows = [np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)]
            cv2.imwrite(str(out / name), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
            for item, _ in chunk:
                item["files"] = [name]
    (out / "manifest.json").write_text(json.dumps(items, indent=1))
    counts = collections.Counter((i["sheet"], i["kind"], i["cls"], i["src"] if i["sheet"] != "still" else "", i["decoy"])
                                 for i in items)
    for key in sorted(counts):
        print(key, counts[key])
    print("items", len(items), "files", len({f for i in items for f in i.get("files", [])}), "in", out)


# ---------------------------------------------------------------- stage: review

# A ball lying unattended (floor, rack, bench) is background by convention: the app wants the ball in
# play, such balls cannot be labeled completely (most are never detected), and mixed labels are worse.
STILL = {"ball_in_play": "ball", "ball_held": "ball", "ball_resting": "false:floor_ball", "head_or_crowd": "false:crowd",
         "referee": "false:referee", "stanchion_or_padding": "false:stanchion", "net_or_rim": "false:net",
         "logo_or_sign": "false:sign", "other_object": "false:other", "unsure": "unclear"}


def wilson(bad, n, z=1.96):
    if not n:
        return (0., 1.)
    p, d = bad / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0., centre - half), min(1., centre + half))


def stage_review(args):
    """Fold the reviewers' verdicts (JSON lines in <round>/verdicts/) into error rates per label
    source and class, the decoy catch rate, and the verdict on each still spot."""
    folder = DATA / "review" / (args.extra[0] if args.extra else "round1")
    items = {item["id"]: item for item in json.loads((folder / "manifest.json").read_text())}
    verdicts = {}
    for path in sorted(glob.glob(str(folder / "verdicts/*.jsonl"))):
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                verdicts[str(row["id"])] = row
    table = collections.defaultdict(collections.Counter)
    still, notes, net_checks = load_verdicts(), [], net_ball_checks()
    # Fixes made after a round remove boxes and frames; the rates below count what is still in the
    # dataset, and what was removed is tallied apart.
    current = {(r["job"], r["frame"]): r for r in final_records(plan(not args.no_staged))}

    def kept(item):
        record = current.get((item["job"], item["frame"]))
        if record is None:
            return False
        if item["sheet"] == "frame":
            return item["src"] == "complete" or item["src"] in record["tags"]
        if item["sheet"] == "net":
            return any(tag == item["src"] for tag in record["tags"])
        return any(CLASS_NAMES[box["cls"]] == item["cls"] and box["src"] == item["src"]
                   and box_iou(box["box"], item["box"]) > .9 for box in record["boxes"])

    for key, row in verdicts.items():
        if key.startswith("still_"):
            job, number = key[len("still_"):].rsplit("_", 1)
            still[f"{job}:{number}"] = STILL.get(row["v"], "unclear")
            table[("still spots", row["v"])]["n"] += 1
            continue
        item = items.get(key)
        if item is None:
            continue
        if item["src"] != "netball" and not item["decoy"] and not kept(item):
            table[("removed by later fixes", item["sheet"], item["kind"], item["src"])]["n"] += 1
            continue
        if item["sheet"] == "net":
            row_key = ("negative", item["kind"], item["src"])
            table[row_key]["n"] += 1
            table[row_key]["bad"] += row.get("ball") == "yes"
            table[row_key]["unsure"] += row.get("ball") == "unsure"
            table[row_key]["hand seen"] += row.get("hand") == "yes"
            if row.get("ball") == "yes":
                notes.append((key, item["job"], item["frame"], item["src"], "ball at the net"))
        elif item["sheet"] == "frame":
            row_key = ("frame", item["kind"], item["src"])
            table[row_key]["n"] += 1
            table[row_key]["bad"] += row.get("ball") == "yes"
            table[row_key]["unsure"] += row.get("ball") == "unsure"
            table[row_key]["rim missing"] += row.get("rim") == "yes"
            if row.get("ball") == "yes" or row.get("rim") == "yes":
                notes.append((key, item["job"], item["frame"], item["src"], row.get("note", "")))
        elif item["src"] == "netball":
            answer = {"ok": "yes", "loose": "yes", "not_ball": "no"}.get(row["v"], "unsure")
            net_checks[f"{item['job']}:{item['frame']}"] = answer
            table[("ball in a net, checked by eye", item["kind"], answer)]["n"] += 1
        elif item["decoy"]:
            row_key = ("decoy", item["sheet"], "")
            table[row_key]["n"] += 1
            table[row_key]["caught"] += row["v"] not in ("ok", "loose")
        else:
            row_key = ("box", item["kind"], item["cls"], item["src"])
            table[row_key]["n"] += 1
            table[row_key]["bad"] += row["v"] not in ("ok", "loose", "unsure")
            table[row_key]["loose"] += row["v"] == "loose"
            table[row_key]["unsure"] += row["v"] == "unsure"
            if row["v"] != "ok":
                notes.append((key, item["job"], item["frame"], f"{item['cls']}/{item['src']}", row["v"] + " " + row.get("note", "")))
    (DATA / "review/static_verdicts.json").write_text(json.dumps(still, indent=1))
    (DATA / "review/net_balls.json").write_text(json.dumps(net_checks, indent=1))
    summary = {}
    for key in sorted(table, key=str):
        row = dict(table[key])
        if "bad" in row:
            low, high = wilson(row["bad"], row["n"])
            row["error_rate"] = round(row["bad"] / row["n"], 3)
            row["interval"] = [round(float(low), 3), round(float(high), 3)]
        summary[" / ".join(map(str, key))] = row
        print(" / ".join(map(str, key)), row)
    (folder / "summary.json").write_text(json.dumps({"table": summary, "notes": notes}, indent=1))
    print("reviewed", len(verdicts), "of", len(items), "items;", len(notes), "notes; still spots settled:", len(still))


# ---------------------------------------------------------------- stage: export

def stage_export(args):
    """COCO dataset in the layout rfdetr reads: <split>/_annotations.coco.json beside the images."""
    clips = plan(not args.no_staged)
    export_records(final_records(clips), clips, DATA / "dataset")


def export_records(records, clips, root, extra_images=None):
    """Write `records` as the COCO dataset under `root`. `extra_images(record, frame)` may yield
    further (file name suffix, image, boxes, tags) cut from a record's frame (version 2's hoop crops)."""
    categories = [{"id": i, "name": name, "supercategory": "none"} for i, name in CLASS_NAMES.items()]
    splits = {name: {"info": {"description": "Ballform detector pseudo-labels; see docs/detector-finetune.md"},
                     "licenses": [], "categories": categories, "images": [], "annotations": []}
              for name in ("train", "valid", "test")}
    for split in splits:
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.jpg"):
            old.unlink()
    by_job = collections.defaultdict(list)
    for record in records:
        by_job[record["job"]].append(record)
    counts = collections.Counter()
    for job, found in sorted(by_job.items()):
        wanted = {r["frame"]: r for r in found}
        for f, frame in frames_of(job, set(wanted)):
            record = wanted[f]
            coco = splits[record["split"]]
            name = f"{job}_{f:05d}.jpg"
            cv2.imwrite(str(root / record["split"] / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            image_id = len(coco["images"]) + 1
            kind = "fixed" if clips[job]["fixed"] else "broadcast"
            coco["images"].append({"id": image_id, "file_name": name, "width": frame.shape[1], "height": frame.shape[0],
                                   "job": job, "frame": f, "kind": kind, "source_set": record["kind"],
                                   "group": record["group"], "tags": record["tags"], "why": record["why"]})
            counts[(record["split"], kind, "images")] += 1
            for tag in record["tags"]:
                counts[(record["split"], kind, "tag", tag.split(":")[0])] += 1
            def annotate(image_id, boxes):
                for box in boxes:
                    x1, y1, x2, y2 = box["box"]
                    if x2 - x1 < 1 or y2 - y1 < 1:
                        continue
                    coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": image_id,
                                                "category_id": box["cls"], "bbox": [x1, y1, x2 - x1, y2 - y1],
                                                "area": (x2 - x1) * (y2 - y1), "iscrowd": 0, "source": box["src"]})
                    counts[(record["split"], kind, "box", CLASS_NAMES[box["cls"]], box["src"])] += 1

            annotate(image_id, record["boxes"])
            for suffix, image, boxes, tags in (extra_images(record, frame) if extra_images else ()):
                name = f"{job}_{f:05d}_{suffix}.jpg"
                cv2.imwrite(str(root / record["split"] / name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                image_id = len(coco["images"]) + 1
                coco["images"].append({"id": image_id, "file_name": name, "width": image.shape[1],
                                       "height": image.shape[0], "job": job, "frame": f, "kind": kind,
                                       "source_set": record["kind"], "group": record["group"], "tags": tags,
                                       "why": [suffix]})
                counts[(record["split"], kind, "images")] += 1
                counts[(record["split"], kind, "tag", suffix)] += 1
                annotate(image_id, boxes)
    for split, coco in splits.items():
        (root / split / "_annotations.coco.json").write_text(json.dumps(coco))
    groups = collections.defaultdict(set)
    for record in records:
        groups[record["split"]].add(record["group"])
    assert not (groups["train"] & groups["valid"] or groups["train"] & groups["test"] or groups["valid"] & groups["test"])
    blind_jobs, blind_groups = blind_sets()
    assert not ({r["job"] for r in records} & blind_jobs) and not ({r["group"] for r in records} & blind_groups)
    summary = {"counts": {" / ".join(map(str, k)): v for k, v in sorted(counts.items(), key=str)},
               "groups": {k: sorted(v) for k, v in groups.items()}, "classes": CLASS_NAMES, "seed": SEED}
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    for key, value in summary["counts"].items():
        print(key, value)
    print({k: len(v) for k, v in groups.items()}, "groups per split")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--no-staged", action="store_true", help="leave out the staged (uncommitted) fixed clips")
    args, extra = parser.parse_known_args()
    args.extra = extra
    STAGES[args.stage](args)


def stage_plan(args):
    clips = plan(not args.no_staged)
    counts = collections.Counter((c["kind"], c["split"]) for c in clips.values())
    groups = collections.defaultdict(set)
    for clip in clips.values():
        groups[(clip["kind"], clip["split"])].add(clip["group"])
    for key in sorted(counts):
        print(key, "clips", counts[key], "groups", len(groups[key]),
              sorted(groups[key]) if key[0] != "broadcast" else "")
    blind_jobs, blind_groups = blind_sets()
    print("blind jobs excluded:", len(blind_jobs), "blind groups:", len(blind_groups))


STAGES = {"plan": stage_plan, "dense": stage_dense, "select": stage_select, "crops": stage_crops,
          "label": stage_label, "sheets": stage_sheets, "review": stage_review,
          "export": stage_export}

if __name__ == "__main__":
    main()

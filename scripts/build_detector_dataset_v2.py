"""Version 2 of the detector dataset: the first dataset plus what the diagnosis of the first retrain
asked for (docs/detector-finetune.md, "version 2"). Broadcast dev clips only (eval/labels.csv); every
clip goes through build_detector_dataset.plan(), so the blind-set refusal and the split by game hold.

    candidates  frames to add: ball-in-basket firings after labeled releases, the diagnosis's balls at
                the net, frames around labeled releases, and decoys for the reviewers
    detect      the shipped detector on those frames (full view, side crops, native crops); resumable,
                stops after --minutes so it fits a GPU-lock turn
    sheets      contact sheets: `sheets a` (is a ball on the rim or in the net, is the tight box on it),
                `sheets b` (the ball of each empty-net negative, plus a sample of release-frame balls)
    apply       fold the reviewers' verdicts of a round (`apply a`, `apply b`)
    label       per-frame boxes for the new frames
    export      dataset-v2: the first dataset's frames (hoop marks corrected), the new frames, and
                native-resolution crops around hand-marked far hoops (train only)
    summary     composition table of an exported dataset

The shipped detector is the label source throughout; nothing here reads a retrained model.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_detector_dataset as B  # noqa: E402

V2 = B.DATA / "v2"
ROOT = B.DATA / "dataset-v2"
BASELINE = B.EVAL / "staging/speed/detector-precision/fp32-main/runs"
DIAGNOSIS = B.EVAL / "staging/detector-diagnosis"
SEED = 20261130
RELEASE_OFFSETS = (-.2, -.07, .07, .2)
BASKET_FIRES = .3          # the ball-in-basket score that makes a candidate frame, and a label
PER_SHOT = 3
DECOY_SHARE = .12
# Hand-marked hoops corrected in review/manual_hoops.json on 2026-11-30 (old mark -> new mark). The
# first dataset's cached labels carry the old marks; export maps them.
HOOP_FIXES = {"yt:jzIBSgQpt-Q": {(20, 220, 52, 234): [21, 223, 51, 234], (1213, 250, 1247, 264): [1219, 251, 1250, 265]}}
FAR_HOOP = 60              # a hand-marked hoop at most this many pixels wide gets native crops
CROPS_PER_VIDEO = 60


def baseline_run(job):
    from app.analyzer import load_scoring_inputs
    return load_scoring_inputs(BASELINE / job / "scoring_inputs.pkl.gz")


def pixels(box, width, height):
    return [box[0] * width, box[1] * height, box[2] * width, box[3] * height]


def best_rim(frame, width, height, near=None):
    """The baseline's rim box on one sampled frame, in pixels (the one nearest `near`, else the surest)."""
    rims = [pixels(box, width, height) for _, box in frame.get("rims", [])]
    if not rims:
        return None
    if near is None:
        return pixels(max(frame["rims"], key=lambda r: r[0])[1], width, height)
    return min(rims, key=lambda r: abs((r[0] + r[2]) / 2 - near[0]) + abs((r[1] + r[3]) / 2 - near[1]))


# ---------------------------------------------------------------- stage: candidates

def stage_candidates(args):
    clips = B.plan()
    existing = {(r["job"], r["frame"]) for r in B.final_records(clips)}
    supply = json.loads((DIAGNOSIS / "class2_supply.json").read_text())
    net_balls = json.loads((DIAGNOSIS / "net-balls/frames.json").read_text())
    rng = random.Random(SEED)
    items, counts = {}, collections.Counter()
    runs = {}

    def run_of(job):
        if job not in runs:
            if len(runs) > 6:
                runs.clear()
            runs[job] = baseline_run(job)
        return runs[job]

    def item(job, frame, kind, **more):
        if (job, frame) in existing:
            counts[(kind, "already in the first dataset")] += 1
            return None
        found = items.setdefault((job, frame), {"job": job, "frame": frame, "types": []})
        if kind not in found["types"]:
            found["types"].append(kind)
        found.update(more)
        return found

    jobs = sorted({x["job"] for x in supply} | {x["job"] for x in net_balls}
                  | {j for j, c in clips.items() if not c["fixed"] and c["releases"]})
    by_job_supply, by_job_net = collections.defaultdict(list), collections.defaultdict(list)
    for shot in supply:
        by_job_supply[shot["job"]].append(shot)
    for row in net_balls:
        by_job_net[row["job"]].append(row)
    for job in jobs:
        clip = clips.get(job)
        if clip is None or clip["fixed"]:     # plan() has refused blind clips; anything else unknown is skipped
            counts["skipped: not a broadcast dev clip"] += 1
            continue
        if not (BASELINE / job / "scoring_inputs.pkl.gz").exists():
            counts["skipped: no baseline run"] += 1
            continue
        run = run_of(job)
        width, height, fps = run["width"], run["height"], run["fps"]
        frames = {f["frame"]: f for f in run["player_frames"]}
        analyzed = sorted(frames)
        shots = []
        for shot in by_job_supply[job]:
            # Ball-in-basket fires for many frames after a make; the ball is there in the first ones.
            fired = {}
            for number, score, box in shot["frames"]:
                if score >= BASKET_FIRES and score > fired.get(number, (0,))[0]:
                    fired[number] = (score, box)
            picked = []
            for number in sorted(fired):
                if len(picked) < PER_SHOT and (not picked or number - picked[-1] >= 2 * run["stride"]):
                    picked.append(number)
            for number in picked:
                score, box = fired[number]
                box = pixels(box, width, height)
                rim = best_rim(frames[number], width, height, ((box[0] + box[2]) / 2, box[1]))
                if rim is None:
                    counts[("class2", "no baseline rim on the frame")] += 1
                    continue
                if item(job, number, "class2", basket=[round(v, 1) for v in box], basket_score=score,
                        rim=[round(v, 1) for v in rim], release_s=shot["release_s"], outcome=shot["outcome"]):
                    counts[("class2", "frames")] += 1
                    shots.append((shot["release_s"], number))
        for row in by_job_net[job]:
            x, y, radius, score = row["ball"]
            ball = [round(x * width, 1), round(y * height, 1), round(radius * max(width, height), 1), round(score, 3)]
            if item(job, row["frame"], "netball", ball=ball, rim=[round(v, 1) for v in pixels(row["rim"], width, height)],
                    release_s=row["release_s"], outcome=row["outcome"]):
                counts[("netball", "frames")] += 1
                shots.append((row["release_s"], row["frame"]))
        # Decoys: the same hoop a second before the release, when the ball is nowhere near it.
        for release, number in shots:
            if rng.random() >= DECOY_SHARE:
                continue
            source = items[(job, number)]
            early = min(analyzed, key=lambda f: abs(f - (release - 1.) * fps))
            frame = frames[early]
            rim = best_rim(frame, width, height, ((source["rim"][0] + source["rim"][2]) / 2, source["rim"][1]))
            ball = frame.get("ball")
            if rim is None or ball is None or (job, early) in existing or (job, early) in items:
                continue
            w = rim[2] - rim[0]
            if np.hypot(ball.x * width - (rim[0] + rim[2]) / 2, ball.y * height - (rim[1] + rim[3]) / 2) < 4 * w:
                continue
            if any(k == "ball_in_basket" for k, _, _ in frame["events"]):
                continue
            dx, dy = rim[0] - source["rim"][0], rim[1] - source["rim"][1]
            decoy = {"job": job, "frame": early, "types": ["decoy"], "rim": [round(v, 1) for v in rim],
                     "of": number, "release_s": release}
            if "basket" in source:
                decoy["basket"] = [round(v + d, 1) for v, d in zip(source["basket"], (dx, dy, dx, dy))]
            if "ball" in source:
                decoy["ball"] = [round(source["ball"][0] + dx, 1), round(source["ball"][1] + dy, 1), *source["ball"][2:]]
            items[(job, early)] = decoy
            counts[("decoy", "frames")] += 1
        # Frames around each labeled release, for the shooter's player and role boxes.
        if (B.DATA / "cache/select" / f"{job}.json.gz").exists():
            for release in clip["releases"]:
                for offset in RELEASE_OFFSETS:
                    number = min(analyzed, key=lambda f: abs(f - (release + offset) * fps))
                    if abs(number / fps - (release + offset)) > .05 or (job, number) in items:
                        continue
                    if item(job, number, "shooter", release_s=release, offset=offset):
                        counts[("shooter", "frames")] += 1
        else:
            counts[("shooter", "clips without a first-dataset track cache")] += 1
    V2.mkdir(parents=True, exist_ok=True)
    (V2 / "candidates.json").write_text(json.dumps(sorted(items.values(), key=lambda i: (i["job"], i["frame"]))))
    for key in sorted(counts, key=str):
        print(key, counts[key])
    print("frames", len(items), "clips", len({job for job, _ in items}))


def candidates():
    return json.loads((V2 / "candidates.json").read_text())


# ---------------------------------------------------------------- stage: detect

def tracks_of(selected):
    return [{int(f): {"x": v[0], "y": v[1], "r": v[2], "score": v[3]} for f, v in track.items()}
            for track in selected["tracks"]]


def release_balls(selected, run, number):
    """The ball(s) a release frame should hold, and whether the first dataset's rule had to be relaxed.

    Rule of the first dataset: every confident moving track that covers the frame puts the ball on a
    sure detection or between two. Where that says nothing (no such track, or the track is not
    bracketed here), the frame may still be used if the baseline run's own tracker holds a ball on
    this very frame at 0.5 or more; label() then wants it found again in the app's views and at
    native resolution, both at 0.5. No ball established: the frame is left out."""
    preds = B.predictions(tracks_of(selected), number, selected["stride"])
    known = [p for p in preds if p["kind"] != "unknown"]
    if known and len(known) == len(preds):
        return known, False
    frame = next((f for f in run["player_frames"] if f["frame"] == number), None)
    ball = frame.get("ball") if frame else None
    if ball is None or ball.confidence < .5:
        return [], True
    size = max(run["width"], run["height"])
    return [{"track": len(selected["tracks"]), "kind": "track", "x": ball.x * run["width"], "y": ball.y * run["height"],
             "r": ball.radius * size, "score": ball.confidence, "span": 0., "relaxed": True}], True


def stage_detect(args):
    """Full view, side crops (when the full view has no ball at 0.65, as the app does) and native
    640 crops at each rim, each ball candidate of 0.4 or more, each predicted ball and each still spot."""
    by_job = collections.defaultdict(list)
    for item in candidates():
        by_job[item["job"]].append(item)
    detector, calls, started = None, 0, time.time()
    out_dir = V2 / "detect"
    done = 0
    for job, found in sorted(by_job.items()):
        out = out_dir / f"{job}.json.gz"
        if out.exists():
            done += 1
            continue
        if time.time() - started > args.minutes * 60:
            break
        detector = detector or B.Detector()
        info = B.video_info(job)
        width, height = info["width"], info["height"]
        select_path = B.DATA / "cache/select" / f"{job}.json.gz"
        selected = B._load(select_path) if select_path.exists() else None
        run = baseline_run(job) if any("shooter" in i["types"] for i in found) else None
        wanted = {i["frame"]: i for i in found}
        results = {}
        for number, frame in B.frames_of(job, set(wanted)):
            item = wanted[number]

            def crop_at(x, y):
                nonlocal calls
                calls += 1
                region = B.native_crop((x, y), width, height)
                return {"region": list(region), "dets": B._round(detector.region(frame, region))}

            full, side = detector(frame), []
            calls += 1
            if not any(c in B.BALLS and s >= .65 for c, s, *_ in full):
                for region in B.side_regions(width, height):
                    side += [d for d in detector.region(frame, region)
                             if not ((region[0] > 0 and d[2] < region[0] + 4)
                                     or (region[2] < width and d[4] > region[2] - 4))]
                    calls += 1
            full, side = B._round(full), B._round(side)
            result = {"full": full, "side": side, "ball": [], "loose": [], "rim": [], "static": {}, "sweep": [],
                      "cand": [], "preds": [], "relaxed": False, "active": []}
            if "shooter" in item["types"] and selected is not None:
                preds, relaxed = release_balls(selected, run, number)
                result["preds"], result["relaxed"] = preds, relaxed
                for pred in preds:
                    result["ball"].append(crop_at(pred["x"], pred["y"]))
                result["active"] = [i for i, c in enumerate(selected["clusters"]) if number in c["frames"]]
                for index in result["active"]:
                    cluster = selected["clusters"][index]
                    result["static"][str(index)] = crop_at(cluster["x"], cluster["y"])
            for cand in B.merge_balls(full + side, .4):
                result["cand"].append({"cand": cand, **crop_at(cand["x"], cand["y"])})
            targets = []
            for det in sorted((d for d in full + side if d[0] == B.RIM and d[1] >= .2), key=lambda d: -d[1]):
                if not any(B.box_iou(det[2:6], t) >= .4 for t in targets):
                    targets.append(det[2:6])
            for target in targets:
                result["rim"].append({"target": target,
                                      **crop_at((target[0] + target[2]) / 2, (target[1] + target[3]) / 2)})
            results[number] = result
        B._save(out, {"job": job, "frames": results})
        done += 1
        print(f"detect {done}/{len(by_job)} {job} {len(results)} frames, {calls} calls, "
              f"{(time.time() - started) / max(calls, 1) * 1000:.0f} ms/call", flush=True)
    print("clips done", done, "of", len(by_job), flush=True)
    return done == len(by_job)


def detections():
    found = {}
    for path in glob.glob(str(V2 / "detect/*.json.gz")):
        data = B._load(path)
        for number, result in data["frames"].items():
            found[(data["job"], int(number))] = result
    return found


# ---------------------------------------------------------------- the net, as the detector sees it

def extended(rim):
    """Where a ball counts as being at this hoop: from above the ring to under the net."""
    x1, y1, x2, y2 = rim
    w = x2 - x1
    return [x1 - .5 * w, y1 - .75 * w, x2 + .5 * w, y2 + 1.4 * w]


def net_view(item, result, width):
    """What the shipped detector offers at the item's hoop: the rim, its ball-in-basket box, the
    tight ball box to show the reviewer, and any other ball candidate at the hoop. None if the rim
    is not found again or is uncertain (frame left out)."""
    rims, sure = B.frame_rims(result)
    if not sure or not rims:
        return None
    target = item["rim"]
    centre = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    w = target[2] - target[0]
    near = [r for r in rims if B.box_iou(r, target) >= .3 or np.hypot(*np.subtract(centre(r), centre(target))) <= .6 * w]
    if not near:
        return None
    rim = max(near, key=lambda r: B.box_iou(r, target))
    dets = result["full"] + B.whole_view(result["side"], width)
    every = dets + [d for part in result["rim"] + result["cand"] for d in part["dets"]]
    zone, reach = B.net_zone(rim), extended(rim)
    basket = max((d for d in every if d[0] == B.BALL_IN_BASKET and d[1] >= BASKET_FIRES
                  and B.box_iou(d[2:6], zone) >= .2), key=lambda d: d[1], default=None)
    balls = [b for b in B.merge_balls(every, .25) if B.inside((b["x"], b["y"]), reach)]
    tick = None
    if balls:
        if "ball" in item:
            x, y, r = item["ball"][:3]
            close = [b for b in balls if np.hypot(b["x"] - x, b["y"] - y) <= max(2.5 * r, 8.)]
            tick = min(close, key=lambda b: np.hypot(b["x"] - x, b["y"] - y), default=None)
        else:
            tick = max(balls, key=lambda b: b["score"])
    extra = [b for b in balls if b is not tick and b["score"] >= .4]
    return {"rims": rims, "rim": rim, "dets": dets, "every": every, "basket": basket, "tick": tick, "extra": extra,
            "fired": bool(basket) or any(b["score"] >= .25 for b in balls)
            or any(d[0] == B.BALL_IN_BASKET and d[1] >= .25 and B.box_iou(d[2:6], zone) >= .2 for d in every)}


# ---------------------------------------------------------------- stage: sheets

def _ticks(image, box, origin, color, grow=3):
    x0, y0, scale = origin
    x1, y1, x2, y2 = [int(round((v - o) * scale)) for v, o in zip(box, (x0, y0, x0, y0))]
    x1, y1, x2, y2 = x1 - grow, y1 - grow, x2 + grow, y2 + grow
    arm = max(5, (x2 - x1) // 4)
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(image, (cx, cy), (cx + dx * arm, cy), color, 1)
        cv2.line(image, (cx, cy), (cx, cy + dy * arm), color, 1)


def net_tile(frame, rim, basket, ball, caption):
    """Context, a clean zoom on the hoop and net, and the same zoom with the detector's boxes as
    corner ticks: yellow for ball-in-basket, red for the tight ball box."""
    w = rim[2] - rim[0]
    cx, cy = (rim[0] + rim[2]) / 2, (rim[1] + rim[3]) / 2
    wide, origin = B._cut(frame, (cx, cy), max(8 * w, 220))
    B._outline(wide, rim, origin, (0, 255, 0))
    plain, origin = B._cut(frame, (cx, cy + .45 * w), max(3.4 * w, 72))
    marked = plain.copy()
    if basket is not None:
        _ticks(marked, basket, origin, (0, 255, 255), 2)
    if ball is not None:
        _ticks(marked, ball, origin, (0, 0, 255), 3)
    return B._captioned(np.hstack([wide, plain, marked]), caption)


def write_sheets(tiles, folder, prefix, per_sheet=10, columns=2):
    """tiles: [(item, image)] -> numbered sheets; each item gets its file name."""
    for page in range(0, len(tiles), per_sheet):
        chunk = tiles[page:page + per_sheet]
        name = f"{prefix}_{page // per_sheet + 1:03d}.jpg"
        blank = np.zeros_like(chunk[0][1])
        cells = [tile for _, tile in chunk] + [blank] * (-len(chunk) % columns)
        rows = [np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)]
        cv2.imwrite(str(folder / name), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        for item, _ in chunk:
            item["file"] = name


def stage_sheets(args):
    return {"a": sheets_a, "a2": sheets_a2, "b": sheets_b}[args.round]()


def sheets_a2():
    """A second look at what round a left unsure, on larger tiles with the frame before for motion:
    [previous analyzed frame | this frame | this frame with the boxes]. Round a's decoys go in again."""
    first = B.DATA / "review/v2a"
    folder = B.DATA / "review/v2a2"
    folder.mkdir(parents=True, exist_ok=True)
    verdicts = read_verdicts(first)
    rng = random.Random(SEED + 4)
    rows = []
    for item in json.loads((first / "manifest.json").read_text()):
        row = verdicts.get(item["id"], {})
        net, tick = row.get("net", "unsure"), row.get("tick", "none")
        unsure = net == "unsure" or (item["ball"] and tick in ("unsure", "none"))
        if (item["decoy"] and rng.random() < .4) or (not item["decoy"] and unsure):
            rows.append({k: v for k, v in item.items() if k not in ("id", "file")})
    rng.shuffle(rows)
    by_job = collections.defaultdict(list)
    for number, row in enumerate(rows):
        row["id"] = f"{number + 1:04d}"
        by_job[row["job"]].append(row)
    tiles = []
    for job, wanted in sorted(by_job.items()):
        stride = B.video_info(job)["stride"]
        numbers = {r["frame"] for r in wanted} | {max(0, r["frame"] - stride) for r in wanted}
        frames = dict(B.frames_of(job, numbers))
        for row in wanted:
            rim = row["rim"]
            w = rim[2] - rim[0]
            centre = ((rim[0] + rim[2]) / 2, (rim[1] + rim[3]) / 2 + .45 * w)
            before, _ = B._cut(frames[max(0, row["frame"] - stride)], centre, max(3. * w, 72), size=420)
            plain, origin = B._cut(frames[row["frame"]], centre, max(3. * w, 72), size=420)
            marked = plain.copy()
            if row["basket"]:
                _ticks(marked, row["basket"], origin, (0, 255, 255), 2)
            if row["ball"]:
                _ticks(marked, row["ball"], origin, (0, 0, 255), 4)
            tiles.append((row, B._captioned(np.hstack([before, plain, marked]), f"#{row['id']}")))
    tiles.sort(key=lambda pair: pair[0]["id"])
    write_sheets(tiles, folder, "net", per_sheet=4, columns=1)
    (folder / "manifest.json").write_text(json.dumps([row for row, _ in tiles], indent=1))
    print("items", len(tiles), "decoys", sum(r["decoy"] for r, _ in tiles), "sheets", len({r["file"] for r, _ in tiles}))


def sheets_a():
    folder = B.DATA / "review/v2a"
    folder.mkdir(parents=True, exist_ok=True)
    found = detections()
    rng = random.Random(SEED + 1)
    rows, skipped = [], collections.Counter()
    by_job = collections.defaultdict(list)
    for item in candidates():
        if set(item["types"]) & {"class2", "netball", "decoy"}:
            by_job[item["job"]].append(item)
    for job, items in sorted(by_job.items()):
        width = B.video_info(job)["width"]
        wanted = {i["frame"]: i for i in items}
        for number, frame in B.frames_of(job, set(wanted)):
            item = wanted[number]
            result = found.get((job, number))
            decoy = "decoy" in item["types"]
            view = net_view(item, result, width) if result else None
            if decoy:
                # Planted: the boxes of another frame of the same shot, on a hoop the ball is far from.
                rim = view["rim"] if view else item["rim"]
                basket = item.get("basket")
                ball = item.get("ball")
                ball = [ball[0] - ball[2], ball[1] - ball[2], ball[0] + ball[2], ball[1] + ball[2]] if ball else None
            elif view is None:
                skipped["rim not found again or uncertain"] += 1
                continue
            else:
                rim = view["rim"]
                basket = view["basket"][2:6] if view["basket"] else None
                ball = view["tick"]["box"] if view["tick"] else None
            row = {"job": job, "frame": number, "types": item["types"], "decoy": decoy,
                   "rim": [round(float(v), 1) for v in rim],
                   "basket": [round(float(v), 1) for v in basket] if basket else None,
                   "ball": [round(float(v), 1) for v in ball] if ball else None}
            rows.append((row, frame.copy()))
    # Release frames whose ball sits in a net zone (layups, dunks, tips): the first dataset's rule
    # wants each such ball looked at, so they join this round (run `label` first to list them).
    labels_path = V2 / "labels.json.gz"
    waiting = collections.defaultdict(list)
    for record in (B._load(labels_path) if labels_path.exists() else []):
        if record.get("net_ball") and "shooter" in record["why"]:
            waiting[record["job"]].append(record)
    for job, records in sorted(waiting.items()):
        wanted = {r["frame"]: r for r in records}
        for number, frame in B.frames_of(job, set(wanted)):
            ball = wanted[number]["net_ball"]
            rims, _ = B.frame_rims(found[(job, number)])
            if not rims:
                continue
            rim = min(rims, key=lambda r: abs((r[0] + r[2]) / 2 - (ball[0] + ball[2]) / 2) + abs(r[1] - ball[1]))
            rows.append(({"job": job, "frame": number, "types": ["shooter_net"], "decoy": False,
                          "rim": [round(float(v), 1) for v in rim], "basket": None, "ball": ball}, frame.copy()))
    order = list(range(len(rows)))
    rng.shuffle(order)
    tiles = []
    for number, index in enumerate(order):
        row, frame = rows[index]
        row["id"] = f"{number + 1:04d}"
        tiles.append((row, net_tile(frame, row["rim"], row["basket"], row["ball"], f"#{row['id']}")))
    write_sheets(tiles, folder, "net")
    (folder / "manifest.json").write_text(json.dumps([row for row, _ in tiles], indent=1))
    print("items", len(tiles), "decoys", sum(r["decoy"] for r, _ in tiles), "with a ball box",
          sum(bool(r["ball"]) for r, _ in tiles), "with a ball-in-basket box", sum(bool(r["basket"]) for r, _ in tiles),
          "skipped", dict(skipped), "sheets", len({r["file"] for r, _ in tiles}))


def sheets_b():
    """Round b: the one ball of every would-be empty-net negative (it decides whether the frame is
    used), and a sample of the release frames' balls (measured only), with moved-box decoys."""
    folder = B.DATA / "review/v2b"
    folder.mkdir(parents=True, exist_ok=True)
    records = B._load(V2 / "labels.json.gz")
    rng = random.Random(SEED + 2)
    items = []
    for record in records:
        if record.get("needs_ball_check"):
            items.append({"job": record["job"], "frame": record["frame"], "src": "negative", "decoy": False,
                          "box": record["needs_ball_check"]})
    sample = collections.defaultdict(list)
    for record in records:
        if record["usable"] and "shooter" in record["why"]:
            for box in record["boxes"]:
                if box["cls"] == B.BALL:
                    sample[box["src"]].append({"job": record["job"], "frame": record["frame"], "src": box["src"],
                                               "decoy": False, "box": box["box"], "all": record["boxes"]})
    for src, found in sorted(sample.items()):
        rng.shuffle(found)
        items += found[:60 if src == "release" else 30]
    widths = {}
    for item in list(items):
        if rng.random() < .15:
            job = item["job"]
            widths[job] = widths.get(job) or B.video_info(job)
            w, h = item["box"][2] - item["box"][0], item["box"][3] - item["box"][1]
            for _ in range(20):
                x, y = rng.uniform(0, widths[job]["width"] - w), rng.uniform(.15 * widths[job]["height"], .85 * widths[job]["height"] - h)
                if abs(x - item["box"][0]) > 6 * w or abs(y - item["box"][1]) > 6 * h:
                    items.append({**item, "box": [round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)], "decoy": True})
                    break
    for item in items:
        item.pop("all", None)
    order = list(range(len(items)))
    rng.shuffle(order)
    for number, index in enumerate(order):
        items[index]["id"] = f"{number + 1:04d}"
    by_job = collections.defaultdict(list)
    for item in items:
        by_job[item["job"]].append(item)
    tiles = []
    for job, wanted in sorted(by_job.items()):
        for number, frame in B.frames_of(job, {i["frame"] for i in wanted}):
            for item in (i for i in wanted if i["frame"] == number):
                tiles.append((item, B.box_tile(frame, item["box"], f"#{item['id']}")))
    tiles.sort(key=lambda pair: pair[0]["id"])
    write_sheets(tiles, folder, "ball", per_sheet=12, columns=3)
    (folder / "manifest.json").write_text(json.dumps([item for item, _ in tiles], indent=1))
    print("items", len(tiles), collections.Counter((i["src"], i["decoy"]) for i in items),
          "sheets", len({i["file"] for i, _ in tiles}))


# ---------------------------------------------------------------- stage: apply

def read_verdicts(folder):
    rows = {}
    for path in sorted(glob.glob(str(folder / "verdicts/*.jsonl"))):
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line.startswith("{"):
                row = json.loads(line)
                rows[f"{int(row['id']):04d}"] = row
    return rows


def stage_apply(args):
    folder = B.DATA / "review" / f"v2{args.round}"
    manifest = json.loads((folder / "manifest.json").read_text())
    verdicts = read_verdicts(folder)
    table = collections.Counter()
    if args.round == "a":
        # The second look (round a2, where there is one) replaces round a's verdict on the same frame.
        second = B.DATA / "review/v2a2"
        again = {}
        if (second / "manifest.json").exists():
            later = read_verdicts(second)
            for item in json.loads((second / "manifest.json").read_text()):
                row = later.get(item["id"])
                if row is None:
                    continue
                if item["decoy"]:
                    table["second look: decoys"] += 1
                    table["second look: decoys caught (no ball at the hoop)"] += row.get("net") == "no"
                    if item["ball"]:
                        table["second look: decoys with a ball box"] += 1
                        table["second look: decoy ball boxes caught"] += row.get("tick") == "no"
                else:
                    again[(item["job"], item["frame"])] = row
                    table["second look: items"] += 1
        kept, release = {}, {}
        for item in manifest:
            row = again.get((item["job"], item["frame"])) if not item["decoy"] else None
            row = row or verdicts.get(item["id"])
            if row is None:
                table["no verdict"] += 1
                continue
            net, tick = row.get("net", "unsure"), row.get("tick", "none")
            if item["ball"] and tick == "none":
                tick = "unsure"         # the reviewer did not see the box that was drawn
            if item["decoy"]:
                table["decoys"] += 1
                table["decoys caught (no ball at the hoop)"] += net == "no"
                if item["ball"]:
                    table["decoys with a ball box"] += 1
                    table["decoy ball boxes caught"] += tick in ("no", "none")
                continue
            if item["types"] == ["shooter_net"]:
                release[f"{item['job']}:{item['frame']}"] = {"yes": "yes", "unsure": "unsure"}.get(tick, "no")
                table[("shooter_net", "tight box: " + tick)] += 1
                continue
            kept[f"{item['job']}:{item['frame']}"] = {"net": net, "tick": tick if item["ball"] else "none", "id": item["id"]}
            for kind in item["types"]:
                table[(kind, "ball at the hoop: " + net)] += 1
                if item["ball"]:
                    table[(kind, "tight box: " + tick)] += 1
        (V2 / "net_verdicts.json").write_text(json.dumps(kept, indent=1))
        (V2 / "release_net_checks.json").write_text(json.dumps(release, indent=1))
    else:
        kept = {}
        for item in manifest:
            row = verdicts.get(item["id"])
            if row is None:
                table["no verdict"] += 1
                continue
            if item["decoy"]:
                table["decoys"] += 1
                table["decoys caught"] += row["v"] not in ("ok", "loose")
                continue
            table[(item["src"], row["v"])] += 1
            if item["src"] == "negative":
                kept[f"{item['job']}:{item['frame']}"] = row["v"]
        (V2 / "ball_checks.json").write_text(json.dumps(kept, indent=1))
    summary = {" / ".join(k) if isinstance(k, tuple) else k: v for k, v in sorted(table.items(), key=str)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    for key, value in summary.items():
        print(key, value)
    print("verdicts", len(verdicts), "of", len(manifest))


# ---------------------------------------------------------------- stage: label

def label_net(clip, item, result, width, height, verdict, ball_checks):
    """A frame at the hoop, from the reviewer's verdict on it.

    net = a ball is on the rim or in the net; tick = the detector's tight ball box is on a ball.
    - ball there, box good: ball (class 1); ball-in-basket too where the detector fires it at 0.3.
    - ball there, no good tight box, ball-in-basket fires: ball-in-basket only (tag class2_only).
    - ball there inside the net but ball-in-basket silent: left out, as in the first dataset.
    - a ball by the hoop but not on it (tick yes, net no): ball only.
    - no ball there: an empty-net negative, used when the frame's one ball elsewhere is found
      (0.5 in the app's views and again at native resolution) and was checked by eye in round b."""
    job, number = item["job"], item["frame"]
    kind = "class2" if "class2" in item["types"] else "netball"
    out = {"job": job, "frame": number, "kind": clip["kind"], "group": clip["group"], "split": clip["split"],
           "why": [kind], "boxes": [], "tags": [], "usable": False, "reject": None}

    def reject(reason):
        out["reject"] = reason
        return out

    if verdict is None:
        return reject("not reviewed")
    view = net_view(item, result, width)
    if view is None:
        return reject("rim uncertain or not found again")
    net, tick = verdict["net"], verdict["tick"]
    if net == "unsure" or (view["tick"] and tick == "unsure"):
        return reject("reviewer unsure")
    rim, reach = view["rim"], extended(view["rim"])
    zones = [B.net_zone(r) for r in view["rims"]]
    ball = view["tick"] if view["tick"] and tick == "yes" else None
    boxes = []

    def elsewhere():
        """Ball candidates of 0.4 or more away from this hoop and outside every other net."""
        found = []
        for part in result["cand"]:
            cand = part["cand"]
            if B.inside((cand["x"], cand["y"]), reach):
                continue
            if ball and np.hypot(cand["x"] - ball["x"], cand["y"] - ball["y"]) <= 1.5 * max(cand["r"], ball["r"]):
                continue
            if any(B.inside((cand["x"], cand["y"]), zone) for zone in zones):
                continue
            found.append(part)
        return found

    if net == "yes" or ball:
        if view["extra"]:
            return reject("second ball candidate at the hoop")
        if elsewhere():
            return reject("unexplained ball candidate")
        if ball:
            boxes.append({"cls": B.BALL, "box": ball["box"], "src": "net_checked", "score": ball["score"]})
        if net == "yes":
            if view["basket"]:
                boxes.append({"cls": B.BALL_IN_BASKET, "box": view["basket"][2:6], "src": "basket_checked",
                              "score": view["basket"][1]})
                if not ball:
                    out["tags"].append("class2_only")
            elif not ball:
                return reject("ball at the hoop, no usable box")
            else:
                w, centre = rim[2] - rim[0], (rim[0] + rim[2]) / 2
                if abs(ball["x"] - centre) <= .4 * w and .05 * w <= ball["y"] - rim[1] <= .95 * w:
                    return reject("ball inside the net, detector silent")
    else:
        others = elsewhere()
        sure = [p for p in others if p["cand"]["score"] >= .5]
        if len(others) != 1 or len(sure) != 1:
            return reject("empty net, no single known ball elsewhere")
        found = B.confirm(sure[0]["cand"], sure[0]["dets"], "track")
        if found is None:
            return reject("empty net, ball elsewhere not re-detected")
        box = [round(float(v), 1) for v in found["box"]]
        checked = ball_checks.get(f"{job}:{number}")
        if checked is None:
            out["needs_ball_check"] = box
            return reject("empty net, ball not checked by eye")
        if checked != "ok":
            return reject("empty net, ball not confirmed by eye")
        boxes.append({"cls": B.BALL, "box": box, "src": "negative_checked", "score": found["score"]})
        out["tags"] += ["empty_net", "net_checked_empty"] + (["net_fp"] if view["fired"] else [])
    boxes += [{"cls": B.RIM, "box": r, "src": "rim_frame", "score": 1.} for r in view["rims"]]
    boxes += B.distilled(view["dets"])
    for box in boxes:
        box["score"] = round(float(box["score"]), 3)
        box["box"] = [round(float(np.clip(v, 0, limit)), 1) for v, limit in zip(box["box"], (width, height) * 2)]
    out["boxes"], out["tags"], out["usable"] = boxes, sorted(set(out["tags"])), True
    return out


def label_release(clip, item, result, selected, run, verdicts, net_checks):
    """A frame around a labeled release: the first dataset's label_frame with release_balls()'s ball.
    Anything label_frame is unsure of (rim, a second ball candidate, a still spot, a ball in a net
    that nobody looked at) leaves the frame out."""
    number = item["frame"]
    if not result["preds"]:
        return {"job": item["job"], "frame": number, "kind": clip["kind"], "group": clip["group"],
                "split": clip["split"], "why": ["shooter"], "boxes": [], "tags": [], "usable": False,
                "reject": "no ball established"}
    if result["relaxed"]:
        pred = result["preds"][0]
        views = result["full"] + B.whole_view(result["side"], selected["width"])
        if not any(c["score"] >= .5 and np.hypot(c["x"] - pred["x"], c["y"] - pred["y"]) <= 1.5 * max(c["r"], pred["r"], 4.)
                   for c in B.merge_balls(views, .5)):
            return {"job": item["job"], "frame": number, "kind": clip["kind"], "group": clip["group"],
                    "split": clip["split"], "why": ["shooter"], "boxes": [], "tags": [], "usable": False,
                    "reject": "relaxed ball not in the app's views at 0.5"}
    wrists = []
    for pose in run["poses"]:
        if pose.frame == number:
            for name in ("left_wrist", "right_wrist"):
                x, y, c = pose.landmarks[name]
                if c >= .5:
                    wrists.append((x * selected["width"], y * selected["height"]))
    record = {"balls": result["preds"], "why": ["shooter"], "static": result["active"], "sweep": False, "wrists": wrists}
    padded = {**selected, "tracks": selected["tracks"] + [{}]}     # the relaxed ball's track: no history
    out = B.label_frame(clip, padded, number, record, result, None, verdicts, net_checks)
    if out["usable"] and result["relaxed"]:
        ball = next(b for b in out["boxes"] if b["cls"] == B.BALL)
        ball["src"] = "release"
    out["tags"] = sorted(set(out["tags"]) | ({"release_relaxed"} if result["relaxed"] and out["usable"] else set()))
    return out


def stage_label(args):
    clips = B.plan()
    found = detections()
    verdict_path, checks_path = V2 / "net_verdicts.json", V2 / "ball_checks.json"
    net_verdicts = json.loads(verdict_path.read_text()) if verdict_path.exists() else {}
    ball_checks = json.loads(checks_path.read_text()) if checks_path.exists() else {}
    still, net_checks = B.load_verdicts(), B.net_ball_checks()
    release_path = V2 / "release_net_checks.json"      # round a's look at release-frame balls in a net zone
    net_checks = {**net_checks, **(json.loads(release_path.read_text()) if release_path.exists() else {})}
    records, summary = [], collections.Counter()
    by_job = collections.defaultdict(list)
    for item in candidates():
        by_job[item["job"]].append(item)
    for job, items in sorted(by_job.items()):
        clip = clips[job]
        info = B.video_info(job)
        select_path = B.DATA / "cache/select" / f"{job}.json.gz"
        selected = B._load(select_path) if select_path.exists() else None
        run = baseline_run(job) if any("shooter" in i["types"] for i in items) else None
        for item in items:
            result = found.get((job, item["frame"]))
            if result is None or "decoy" in item["types"]:
                continue
            if "shooter" in item["types"]:
                record = label_release(clip, item, result, selected, run, still, net_checks)
            else:
                record = label_net(clip, item, result, info["width"], info["height"],
                                   net_verdicts.get(f"{job}:{item['frame']}"), ball_checks)
            records.append(record)
            why = record["why"][0]
            summary[(why, "usable" if record["usable"] else "left out: " + record["reject"])] += 1
            if record["usable"]:
                for box in record["boxes"]:
                    summary[(why, "box", B.CLASS_NAMES[box["cls"]], box["src"])] += 1
                for tag in record["tags"]:
                    summary[(why, "tag", tag)] += 1
    B._save(V2 / "labels.json.gz", records)
    for key in sorted(summary, key=str):
        print(key, summary[key])
    (V2 / "label_summary.json").write_text(json.dumps({" / ".join(map(str, k)): v for k, v in sorted(summary.items(), key=str)}, indent=1))


# ---------------------------------------------------------------- stage: export

def fixed_hoops(record):
    """The first dataset's record with corrected hand marks."""
    fixes = HOOP_FIXES.get(record["group"])
    if not fixes:
        return record
    boxes = []
    for box in record["boxes"]:
        new = fixes.get(tuple(round(v) for v in box["box"])) if box["src"] == "rim_manual" else None
        boxes.append({**box, "box": [float(v) for v in new]} if new else box)
    return {**record, "boxes": boxes}


def hoop_crops(chosen):
    """extra_images for export_records: a native-resolution 640 window around each hand-marked far
    hoop of the chosen (job, frame)s, off-centre by a seeded jitter, with the frame's boxes cut to it."""
    def cut(record, frame):
        if (record["job"], record["frame"]) not in chosen:
            return
        height, width = frame.shape[:2]
        rng = random.Random(f"{SEED}:{record['job']}:{record['frame']}")
        for index, hoop in enumerate(b for b in record["boxes"] if b["cls"] == B.RIM and b["src"] == "rim_manual"
                                     and b["box"][2] - b["box"][0] <= FAR_HOOP):
            cx, cy = (hoop["box"][0] + hoop["box"][2]) / 2, (hoop["box"][1] + hoop["box"][3]) / 2
            x1, y1, x2, y2 = B.native_crop((cx + rng.uniform(-200, 200), cy + rng.uniform(-200, 200)), width, height)
            boxes = []
            for box in record["boxes"]:
                a, b, c, d = box["box"]
                area = max((c - a) * (d - b), 1e-6)
                a2, b2, c2, d2 = max(a, x1), max(b, y1), min(c, x2), min(d, y2)
                seen = max(0., c2 - a2) * max(0., d2 - b2) / area
                # A box mostly outside the window is dropped; what is left of the object is small.
                if seen >= (.5 if box["cls"] in (B.BALL, B.BALL_IN_BASKET, B.RIM, B.NUMBER) else .3):
                    boxes.append({**box, "box": [a2 - x1, b2 - y1, c2 - x1, d2 - y1]})
            yield f"hoop{index}", frame[y1:y2, x1:x2], boxes, sorted(set(record["tags"]) | {"far_hoop_crop"})
    return cut


def stage_export(args):
    clips = B.plan()
    first = [fixed_hoops(r) for r in B.final_records(clips)]
    new = [r for r in B._load(V2 / "labels.json.gz") if r["usable"]]
    taken = {(r["job"], r["frame"]) for r in first}
    new = [r for r in new if (r["job"], r["frame"]) not in taken]
    for record in new:
        record["tags"] = sorted(set(record["tags"]) | {"v2"})
    # Far-hoop crops: train frames only, the same number from each video.
    rng = random.Random(SEED + 3)
    by_group = collections.defaultdict(list)
    for record in first:
        if record["split"] == "train" and any(b["cls"] == B.RIM and b["src"] == "rim_manual"
                                              and b["box"][2] - b["box"][0] <= FAR_HOOP for b in record["boxes"]):
            by_group[record["group"]].append((record["job"], record["frame"]))
    chosen = set()
    for group, found in sorted(by_group.items()):
        rng.shuffle(found)
        chosen.update(found[:CROPS_PER_VIDEO])
    B.export_records(first + new, clips, ROOT, hoop_crops(chosen))
    stage_summary(args)


def stage_summary(args):
    root = Path(args.root).expanduser() if getattr(args, "root", None) else ROOT
    frames, boxes = collections.Counter(), collections.Counter()
    for split in ("train", "valid", "test"):
        coco = json.loads((root / split / "_annotations.coco.json").read_text())
        images = {i["id"]: i for i in coco["images"]}
        for image in coco["images"]:
            why = image["why"][0] if image["why"] and image["why"][0] in ("class2", "netball", "shooter") else \
                "hoop crop" if "far_hoop_crop" in image["tags"] else "first dataset"
            for key in ((split, image["kind"]), ("all", image["kind"]), (split, "all"), ("all", "all")):
                frames[key] += 1
            frames[("part", why, split, image["kind"])] += 1
            for tag in image["tags"]:
                frames[("tag", tag.split(":")[0], split, image["kind"])] += 1
        for a in coco["annotations"]:
            image = images[a["image_id"]]
            name = B.CLASS_NAMES[a["category_id"]]
            for key in ((name, split, image["kind"]), (name, "all", image["kind"]), (name, split, "all"), (name, "all", "all")):
                boxes[key] += 1
            boxes[("src", name, a["source"], image["kind"])] += 1
    kinds = ("fixed", "broadcast")
    print("frames            " + "".join(f"{s + '/' + k:>17}" for s in ("train", "valid", "test", "all") for k in kinds) + f"{'total':>9}")
    print(f"{'frames':18}" + "".join(f"{frames[(s, k)]:>17}" for s in ("train", "valid", "test", "all") for k in kinds) + f"{frames[('all', 'all')]:>9}")
    for name in B.CLASS_NAMES.values():
        print(f"{name:18}" + "".join(f"{boxes[(name, s, k)]:>17}" for s in ("train", "valid", "test", "all") for k in kinds)
              + f"{boxes[(name, 'all', 'all')]:>9}")
    print()
    for key in sorted(k for k in frames if k[0] == "part"):
        print("frames by part:", *key[1:], frames[key])
    for key in sorted(k for k in frames if k[0] == "tag"):
        print("frames tagged:", *key[1:], frames[key])
    for key in sorted(k for k in boxes if k[0] == "src" and k[1] in ("ball", "ball-in-basket", "rim")):
        print("boxes by source:", *key[1:], boxes[key])
    (root / "composition.json").write_text(json.dumps(
        {"frames": {" / ".join(map(str, k)): v for k, v in sorted(frames.items(), key=str)},
         "boxes": {" / ".join(map(str, k)): v for k, v in sorted(boxes.items(), key=str)}}, indent=1))


STAGES = {"candidates": stage_candidates, "detect": stage_detect, "sheets": stage_sheets, "apply": stage_apply,
          "label": stage_label, "export": stage_export, "summary": stage_summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("round", nargs="?", default="a", choices=("a", "a2", "b"),
                        help="review round, for sheets (a, a2, b) and apply (a folds a2 in; b)")
    parser.add_argument("--minutes", type=float, default=8., help="detect: stop starting new clips after this long")
    parser.add_argument("--root", help="summary: the dataset folder (default dataset-v2)")
    args = parser.parse_args()
    sys.exit(0 if STAGES[args.stage](args) in (None, True) else 3)


if __name__ == "__main__":
    main()

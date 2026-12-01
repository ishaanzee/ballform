"""Version 3 of the detector dataset: version 2's frames with two label rules changed, plus more
frames around labeled releases (docs/detector-finetune.md, "version 3"). Broadcast dev clips only for
the new frames; every clip goes through build_detector_dataset.plan(), so the blind-set refusal and
the split by game hold. dataset and dataset-v2 are not touched.

What the diagnosis of the second retrain asked for:
- People. Versions 1 and 2 kept a player, role or referee box only where one class reached 0.5. The
  shipped detector often splits a shooter between classes (jump-shot 0.4, layup-dunk 0.3, player 0.2):
  no class reaches 0.5 and the shooter was exported as background. Here the detections of one person
  (boxes overlapping the surest one by IoU 0.6) are one label with the surest class and its box: kept
  when that class reaches 0.5, or when it is a role class (in possession, jump shot, layup or dunk,
  shot block) and the classes together reach 0.5. The review (review/v3a) found the second rule sound
  for roles (1 of 140 not a person) and not for plain players and referees (17 of 100, bags and
  chairs on the fixed cameras), so those stay as they were.
- Broadcast rims. The label was the native-resolution crop's box, about 6% shorter than the box the
  shipped detector gives in the full view, which is what the app's rim geometry was tuned on. The
  full-view box is used where the full view has the rim at 0.5.

    candidates  frames at five more offsets around each labeled release
    detect      the shipped detector on them (GPU; stops after --minutes, run again until all done)
    label       per-frame boxes for the new frames (version 2's release rule; a ball in a net zone
                that nobody looked at leaves the frame out)
    sheets      contact sheets of people the new rule adds, with decoys
    review      fold the reviewers' verdicts and print the rates
    export      dataset-v3
    summary     composition table
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_detector_dataset as B  # noqa: E402
import build_detector_dataset_v2 as V  # noqa: E402

V2 = B.DATA / "v2"
V3 = B.DATA / "v3"
ROOT = B.DATA / "dataset-v3"
REVIEW = B.DATA / "review/v3a"
SEED = 20261201
RELEASE_OFFSETS = (-.3, -.13, 0., .13, .3)
PEOPLE = B.PLAYERS | {B.REFEREE}
PERSON_IOU = .6
KEEP = .5
ROLES = {5, 6, 7, 8}


def people(dets, split_plain=False):
    """One label per person: the detections of the people classes whose boxes overlap the surest
    one, kept when the surest class reaches KEEP, or when it is a role class and the classes' best
    scores add up to KEEP. `split_plain=True` also keeps plain players and referees on the second
    rule (the review sheets show them; the export does not use them)."""
    groups = []
    for det in sorted((d for d in dets if d[0] in PEOPLE), key=lambda d: -d[1]):
        group = next((g for g in groups if B.box_iou(det[2:6], g[0][2:6]) > PERSON_IOU), None)
        if group is None:
            groups.append([det])
        else:
            group.append(det)
    kept = []
    for group in groups:
        best = {}
        for det in group:
            best[det[0]] = max(best.get(det[0], 0.), det[1])
        top, total = group[0], sum(best.values())
        if top[1] >= KEEP or (total >= KEEP and (split_plain or top[0] in ROLES)):
            kept.append({"cls": top[0], "box": [float(v) for v in top[2:6]], "src": "distill" if top[1] >= KEEP else "distill_split",
                         "score": top[1], "total": round(total, 3)})
    return kept


def numbers(dets):
    chosen = []
    for det in sorted((d for d in dets if d[0] == B.NUMBER and d[1] >= .5), key=lambda d: -d[1]):
        if not any(B.box_iou(det[2:6], other[2:6]) > .6 for other in chosen):
            chosen.append(det)
    return [{"cls": d[0], "box": [float(v) for v in d[2:6]], "src": "distill", "score": d[1]} for d in chosen]


def relabel(record, result, width, height, fixed, split_plain=False):
    """The record with its people relabeled by people() and, on broadcast frames, each rim's box
    replaced by the full view's where the full view has that rim at 0.5."""
    dets = result["full"] + B.whole_view(result["side"], width)
    boxes = []
    for box in record["boxes"]:
        if box["cls"] in PEOPLE | {B.NUMBER}:
            continue
        if box["cls"] == B.RIM and not fixed and box["src"] == "rim_frame":
            seen = max((d for d in result["full"] if d[0] == B.RIM and d[1] >= .5 and B.box_iou(d[2:6], box["box"]) >= .4),
                       key=lambda d: d[1], default=None)
            if seen:
                box = {**box, "box": [float(v) for v in seen[2:6]], "src": "rim_full"}
        boxes.append(box)
    new = people(dets, split_plain) + numbers(dets)
    for box in new:
        box["score"] = round(float(box["score"]), 3)
        box["box"] = [round(float(np.clip(v, 0, limit)), 1) for v, limit in zip(box["box"], (width, height) * 2)]
    return {**record, "boxes": boxes + new}


# ---------------------------------------------------------------- stages that reuse version 2's code

def as_v3(stage):
    """Run a version 2 stage on version 3's folder."""
    def run(args):
        V.V2 = V3
        return stage(args)
    return run


def stage_candidates(args):
    clips = B.plan()
    taken = {(r["job"], r["frame"]) for r in B.final_records(clips)}
    taken |= {(i["job"], i["frame"]) for i in json.loads((V2 / "candidates.json").read_text())}
    items, counts = [], collections.Counter()
    for job, clip in sorted(clips.items()):
        if clip["fixed"] or not clip["releases"]:
            continue
        if not (V.BASELINE / job / "scoring_inputs.pkl.gz").exists() or not (B.DATA / "cache/select" / f"{job}.json.gz").exists():
            counts["clips without a baseline run or a track cache"] += 1
            continue
        run = V.baseline_run(job)
        fps = run["fps"]
        analyzed = sorted(f["frame"] for f in run["player_frames"])
        for release in clip["releases"]:
            for offset in RELEASE_OFFSETS:
                number = min(analyzed, key=lambda f: abs(f - (release + offset) * fps))
                if abs(number / fps - (release + offset)) > .05 or (job, number) in taken:
                    counts["already taken or no analyzed frame there"] += 1
                    continue
                taken.add((job, number))
                items.append({"job": job, "frame": number, "types": ["shooter"], "release_s": release, "offset": offset})
                counts["frames"] += 1
    V3.mkdir(parents=True, exist_ok=True)
    (V3 / "candidates.json").write_text(json.dumps(items))
    for key, value in counts.items():
        print(key, value)
    print("clips", len({i["job"] for i in items}))


# ---------------------------------------------------------------- records

def all_records():
    """Every frame of version 3 with the result its labels came from: (record, result, width, height, fixed)."""
    clips = B.plan()
    first = [V.fixed_hoops(r) for r in B.final_records(clips)]
    second = [r for r in B._load(V2 / "labels.json.gz") if r["usable"]]
    third = [r for r in B._load(V3 / "labels.json.gz") if r["usable"]] if (V3 / "labels.json.gz").exists() else []
    taken = {(r["job"], r["frame"]) for r in first}
    second = [r for r in second if (r["job"], r["frame"]) not in taken]
    taken |= {(r["job"], r["frame"]) for r in second}
    third = [r for r in third if (r["job"], r["frame"]) not in taken]
    for record in second:
        record["tags"] = sorted(set(record["tags"]) | {"v2"})
    for record in third:
        record["tags"] = sorted(set(record["tags"]) | {"v3"})
    out = []
    crops, info = {}, {}

    def size(job):
        if job not in info:
            info[job] = B.video_info(job)
        return info[job]["width"], info[job]["height"]

    for record in first:
        job = record["job"]
        if job not in crops:
            if len(crops) > 8:
                crops.clear()
            crops[job] = B._load(B.DATA / "cache/crops" / f"{job}.json.gz")["frames"]
        out.append((record, crops[job][str(record["frame"])], *size(job), clips[job]["fixed"]))
    for folder, records in ((V2, second), (V3, third)):
        V.V2 = folder
        found = V.detections()
        for record in records:
            out.append((record, found[(record["job"], record["frame"])], *size(record["job"]), False))
    return clips, out


def relabeled(split_plain=False):
    clips, rows = all_records()
    return clips, [relabel(record, result, width, height, fixed, split_plain) for record, result, width, height, fixed in rows]


# ---------------------------------------------------------------- review

def stage_sheets(args):
    """People the new rule adds (no class at 0.5), a sample of the people it keeps as before, and
    decoys: a person's box moved to a place with no label."""
    REVIEW.mkdir(parents=True, exist_ok=True)
    clips, records = relabeled(split_plain=True)
    rng = random.Random(SEED)
    pools = collections.defaultdict(list)
    for record in records:
        kind = "fixed" if clips[record["job"]]["fixed"] else "broadcast"
        for box in record["boxes"]:
            if box["cls"] in PEOPLE:
                role = "role" if box["cls"] in (5, 6, 7, 8) else "plain"
                pools[(box["src"], kind, role)].append({"job": record["job"], "frame": record["frame"], "box": box["box"],
                                                        "cls": B.CLASS_NAMES[box["cls"]], "src": box["src"], "kind": kind,
                                                        "score": box["score"], "total": box.get("total"), "decoy": False})
    want = {("distill_split", "broadcast", "role"): 110, ("distill_split", "broadcast", "plain"): 60,
            ("distill_split", "fixed", "role"): 30, ("distill_split", "fixed", "plain"): 40,
            ("distill", "broadcast", "role"): 30, ("distill", "broadcast", "plain"): 20, ("distill", "fixed", "plain"): 10}
    items = []
    for key, count in want.items():
        rng.shuffle(pools[key])
        items += pools[key][:count]
    by_frame = {(r["job"], r["frame"]): r for r in records}
    info = {}
    for item in list(items):
        if rng.random() < .16:
            job = item["job"]
            info[job] = info.get(job) or B.video_info(job)
            w, h = item["box"][2] - item["box"][0], item["box"][3] - item["box"][1]
            others = [b["box"] for b in by_frame[(job, item["frame"])]["boxes"] if b["cls"] in PEOPLE]
            for _ in range(40):
                x, y = rng.uniform(0, info[job]["width"] - w), rng.uniform(0, info[job]["height"] - h)
                box = [round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1)]
                if all(B.box_iou(box, o) < .05 for o in others):
                    items.append({**item, "box": box, "decoy": True})
                    break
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
                tiles.append((item, B.box_tile(frame, item["box"], f"#{item['id']}", person=True)))
    tiles.sort(key=lambda pair: pair[0]["id"])
    V.write_sheets(tiles, REVIEW, "person", per_sheet=12, columns=3)
    (REVIEW / "manifest.json").write_text(json.dumps([item for item, _ in tiles], indent=1))
    print("items", len(tiles), collections.Counter((i["src"], i["kind"], i["decoy"]) for i in items),
          "sheets", len({i["file"] for i, _ in tiles}))
    print("pool sizes", {" / ".join(k): len(v) for k, v in sorted(pools.items())})


def stage_review(args):
    manifest = json.loads((REVIEW / "manifest.json").read_text())
    verdicts = V.read_verdicts(REVIEW)
    rows = collections.defaultdict(collections.Counter)
    for item in manifest:
        verdict = verdicts.get(item["id"])
        if verdict is None:
            rows[("not reviewed",)]["n"] += 1
            continue
        role = "role" if item["cls"] not in ("player", "referee") else "plain"
        key = ("decoy",) if item["decoy"] else (item["src"], item["kind"], role)
        rows[key]["n"] += 1
        rows[key][verdict["v"]] += 1
    for key in sorted(rows):
        row = rows[key]
        bad = row["n"] - row["person"] - row["unsure"] - row["two_people"] - row["partial"]
        interval = B.wilson(bad, row["n"]) if row["n"] else None
        print(" / ".join(key), dict(row), "wrong %.1f%% (%.1f-%.1f)" % (100 * bad / max(row["n"], 1), *(100 * v for v in interval))
              if interval else "")
    (REVIEW / "rates.json").write_text(json.dumps({" / ".join(k): dict(v) for k, v in rows.items()}, indent=1))


# ---------------------------------------------------------------- export

def stage_export(args):
    clips, records = relabeled()
    rng = random.Random(V.SEED + 3)          # version 2's draw, so the far-hoop crops are the same frames
    by_group = collections.defaultdict(list)
    first = {(r["job"], r["frame"]) for r in B.final_records(clips)}
    for record in records:
        if (record["job"], record["frame"]) in first and record["split"] == "train" and any(
                b["cls"] == B.RIM and b["src"] == "rim_manual" and b["box"][2] - b["box"][0] <= V.FAR_HOOP for b in record["boxes"]):
            by_group[record["group"]].append((record["job"], record["frame"]))
    chosen = set()
    for group, found in sorted(by_group.items()):
        rng.shuffle(found)
        chosen.update(found[:V.CROPS_PER_VIDEO])
    B.export_records(records, clips, ROOT, V.hoop_crops(chosen))
    stage_summary(args)


def stage_summary(args):
    args.root = str(ROOT)
    V.stage_summary(args)
    counts = collections.Counter()
    for split in ("train", "valid", "test"):
        coco = json.loads((ROOT / split / "_annotations.coco.json").read_text())
        images = {i["id"]: i for i in coco["images"]}
        for image in coco["images"]:
            counts[("frames", "v3" if "v3" in image["tags"] else "v2 or earlier", split)] += 1
        for a in coco["annotations"]:
            if a["source"] in ("distill_split", "rim_full", "rim_frame"):
                counts[(a["source"], B.CLASS_NAMES[a["category_id"]], images[a["image_id"]]["kind"])] += 1
    for key in sorted(counts):
        print(*key, counts[key])


STAGES = {"candidates": stage_candidates, "detect": as_v3(V.stage_detect), "label": as_v3(V.stage_label),
          "sheets": stage_sheets, "review": stage_review, "export": stage_export, "summary": stage_summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=sorted(STAGES))
    parser.add_argument("--minutes", type=float, default=8., help="detect: stop starting new clips after this long")
    args = parser.parse_args()
    sys.exit(0 if STAGES[args.stage](args) in (None, True) else 3)


if __name__ == "__main__":
    main()

"""Contact sheets of the retrained detector's "false" rim boxes on the fixed test frames.

    PYTHONPATH=. python scripts/detector_diagnosis/rim_sheets.py

Samples false rim detections from both fixed test videos, adds decoys (the same box moved
onto a place with no labeled or detected rim) and controls (detections the comparison matched),
shuffles them and writes blind sheets (item number only) plus key.json. A second set of
sheets, "open", draws the hand-marked/label boxes too.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
DATA = Path.home() / "Documents" / "ballform-detector-data" / "dataset" / "test"
OUT = MAIN / "eval" / "staging" / "detector-diagnosis" / "false-rims"
PER_VIDEO, DECOYS, CONTROLS, PER_SHEET = 26, 8, 8, 6


def panel(frame, box, truths, size, pad, draw_truth, thickness=2):
    """A crop of ``pad`` box-sizes around the box, scaled to ``size`` wide, with the box drawn."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_w = max(x2 - x1, 1.8 * (y2 - y1)) * pad / 2
    half_h = half_w * .75
    height, width = frame.shape[:2]
    a, b = int(max(0, cx - half_w)), int(max(0, cy - half_h))
    c, d = int(min(width, cx + half_w)), int(min(height, cy + half_h))
    crop = frame[b:d, a:c].copy()
    scale = size / max(crop.shape[1], 1)
    crop = cv2.resize(crop, (size, max(1, round(crop.shape[0] * scale))), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((round(size * .75), size, 3), np.uint8)
    crop = crop[:canvas.shape[0]]
    canvas[:crop.shape[0], :crop.shape[1]] = crop

    def rect(bx, color):
        p = [round((bx[0] - a) * scale), round((bx[1] - b) * scale), round((bx[2] - a) * scale), round((bx[3] - b) * scale)]
        cv2.rectangle(canvas, (p[0], p[1]), (p[2], p[3]), color, thickness)
    if draw_truth:
        for t in truths:
            rect(t, (0, 255, 0))
    rect(box, (0, 0, 255))
    return canvas


def main() -> None:
    rows = json.loads((OUT / "rim_detections.json").read_text())
    new = [r for r in rows if r["model"] == "new"]
    truths = {}
    coco = json.loads((DATA / "_annotations.coco.json").read_text())
    names = {i["id"]: i["file_name"] for i in coco["images"]}
    for a in coco["annotations"]:
        if a["category_id"] == 10:
            x, y, w, h = a["bbox"]
            truths.setdefault(names[a["image_id"]], []).append([x, y, x + w, y + h])
    rng = random.Random(7)
    items = []
    for group in sorted({r["group"] for r in new}):
        false = [r for r in new if r["group"] == group and r["status"] == "false"]
        rng.shuffle(false)
        items += [{**r, "kind": "false"} for r in false[:PER_VIDEO]]
    matched = [r for r in new if r["status"] == "matched"]
    rng.shuffle(matched)
    items += [{**r, "kind": "control"} for r in matched[:CONTROLS]]
    # Decoys: a false detection's box moved to a spot away from every label and detection.
    pool = [r for r in new if r["status"] == "false" and r not in items]
    rng.shuffle(pool)
    all_boxes = {}
    for r in new:
        if "box" in r:
            all_boxes.setdefault(r["file"], []).append(r["box"])
    for r in pool:
        if sum(i["kind"] == "decoy" for i in items) >= DECOYS:
            break
        w, h = r["box"][2] - r["box"][0], r["box"][3] - r["box"][1]
        for _ in range(50):
            x, y = rng.uniform(100, 1800 - w), rng.uniform(80, 900 - h)
            box = [x, y, x + w, y + h]
            others = all_boxes[r["file"]] + truths.get(r["file"], [])
            if all(abs((o[0] + o[2]) / 2 - (x + w / 2)) > 4 * max(w, o[2] - o[0]) or
                   abs((o[1] + o[3]) / 2 - (y + h / 2)) > 6 * max(h, o[3] - o[1]) for o in others):
                items.append({**r, "box": [round(v, 1) for v in box], "kind": "decoy"})
                break
    rng.shuffle(items)
    key = []
    for kind_of_sheet, draw_truth in (("blind", False), ("open", True)):
        for start in range(0, len(items), PER_SHEET):
            tiles = []
            for number, item in enumerate(items[start:start + PER_SHEET], start + 1):
                frame = cv2.imread(str(DATA / item["file"]))
                t = truths.get(item["file"], [])
                wide = panel(frame, item["box"], t, 420, 12, draw_truth)
                close = panel(frame, item["box"], t, 420, 3.2, draw_truth, 1)
                tile = np.hstack([wide, close])
                cv2.rectangle(tile, (0, 0), (70, 30), (0, 0, 0), -1)
                cv2.putText(tile, str(number), (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
                tiles.append(tile)
                if kind_of_sheet == "blind":
                    key.append({"item": number, "sheet": start // PER_SHEET + 1, **item})
            cv2.imwrite(str(OUT / f"{kind_of_sheet}-{start // PER_SHEET + 1:02d}.jpg"), np.vstack(tiles),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    print(len(items), "items;", {k: sum(i["kind"] == k for i in items) for k in ("false", "control", "decoy")})


if __name__ == "__main__":
    main()

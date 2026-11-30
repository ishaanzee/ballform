"""Run both detectors on the fixed-camera test frames of the detector dataset and save every
rim detection with how it relates to the labeled rims (the comparison's "false rims").

    PYTHONPATH=. python scripts/detector_diagnosis/false_rims.py [old|new] [cpu|mlx]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
DATA = Path.home() / "Documents" / "ballform-detector-data"
NEW = DATA / "runs" / "m640" / "check-epoch10" / "basketball-rfdetr-ballform.onnx"
OLD = MAIN / "models" / "basketball-rfdetr.onnx"
OUT = MAIN / "eval" / "staging" / "detector-diagnosis" / "false-rims"


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import train_detector as T
    OUT.mkdir(parents=True, exist_ok=True)
    split = DATA / "dataset" / "test"
    coco = json.loads((split / "_annotations.coco.json").read_text())
    truths: dict[int, list] = {}
    for a in coco["annotations"]:
        if a["category_id"] == T.RIM:
            x, y, w, h = a["bbox"]
            truths.setdefault(a["image_id"], []).append(([x, y, x + w, y + h], a.get("source", "")))
    images = [i for i in coco["images"] if i.get("kind") == "fixed"]
    rows = []
    only = sys.argv[1] if len(sys.argv) > 1 else None
    backend = sys.argv[2] if len(sys.argv) > 2 else "cpu"
    for label, path in (("old", OLD), ("new", NEW)):
        if only and label != only:
            continue
        model = T.OnnxModel(path, backend)
        for n, image in enumerate(images):
            frame = cv2.imread(str(split / image["file_name"]))
            found = sorted((d for d in model(frame, .25) if d[0] == T.RIM), key=lambda d: -d[1])
            wanted = truths.get(image["id"], [])
            matched = [False] * len(wanted)
            merged = []
            for det in found:  # the comparison's merge of detections on one object
                dup = next((k for k, other in enumerate(merged) if T.iou(det[2:], other[2:]) >= .5), None)
                best = max(((T.iou(t, det[2:]), i) for i, (t, _) in enumerate(wanted)), default=(0., None))
                row = {"model": label, "file": image["file_name"], "group": image["group"], "score": float(det[1]),
                       "box": [round(float(v), 1) for v in det[2:]], "best_iou": round(float(best[0]), 3),
                       "best_truth": wanted[best[1]][0] if best[1] is not None else None,
                       "best_source": wanted[best[1]][1] if best[1] is not None else None}
                if dup is not None:
                    row["status"] = "merged_duplicate"  # the comparison drops it before counting
                else:
                    merged.append(det)
                    hit = next((i for i, (t, _) in enumerate(wanted) if not matched[i] and T.iou(t, det[2:]) >= .5), None)
                    if hit is None:
                        row["status"] = "false"
                    else:
                        matched[hit] = True
                        row["status"] = "matched"
                rows.append(row)
            rows.append({"model": label, "file": image["file_name"], "group": image["group"], "status": "frame",
                         "labeled": len(wanted), "found": sum(matched),
                         "missed": [wanted[i] for i, m in enumerate(matched) if not m]})
            if n % 100 == 0:
                print(label, n, len(images), flush=True)
    (OUT / f"rim_detections-{only or 'both'}.json").write_text(json.dumps(rows))
    for label in ("old", "new"):
        mine = [r for r in rows if r["model"] == label]
        print(label, "labeled", sum(r["labeled"] for r in mine if r["status"] == "frame"),
              "found", sum(r["found"] for r in mine if r["status"] == "frame"),
              "false", sum(r["status"] == "false" for r in mine))


if __name__ == "__main__":
    main()

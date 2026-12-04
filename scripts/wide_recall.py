"""Recall, precision and latency of a detector file at given input sizes, on dataset-v3's validation split.

Detection, matching and scoring are kernelopt-varres's rfdetr/varres.py (whole 1080p frame stretched to
the size; a ball counts when its centre is inside the labeled ball, other classes at IoU 0.5), so the
numbers line up with its table. Needs PYTHONPATH=<kernelopt-varres>:<kernelopt-varres>/rfdetr.

    python scripts/wide_recall.py detect  --model PATH --kind broadcast --sizes 640x640 640x384 --out FILE.pkl
    python scripts/wide_recall.py latency --model PATH --sizes 640x640 640x384
    python scripts/wide_recall.py score   FILE.pkl [FILE.pkl ...]      # CPU only
"""
from __future__ import annotations

import argparse
import json
import pickle
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import varres

BALL_CUTS = (.25, .3, .45, .65)     # decode, vision's ball candidates, the shot code, FOUND_BALL_CONF
RIM_CUTS = (.25, .5)                # decode, app/rim.py MIN_CONFIDENCE


def detect(args):
    from fast_rfdetr import FastBasketballDetector
    images, _ = varres.load_split()
    images = [i for i in images if i["kind"] == args.kind]
    det = FastBasketballDetector(str(args.model))
    out = {name: {} for name in args.sizes}
    for image in images:
        frame = cv2.imread(str(varres.DATA / image["file_name"]))
        height, width = frame.shape[:2]
        for name in args.sizes:
            boxes, logits = det.raw(frame, size=varres.wh(name))
            out[name][image["id"]] = varres.detections(boxes[0], logits[0], width, height)
    pickle.dump({"model": str(args.model), "kind": args.kind, "sizes": out}, open(args.out, "wb"))
    print("saved", args.out, len(images), "images")


def latency(args):
    from fast_rfdetr import FastBasketballDetector
    frame = cv2.imread(str(next(p for p in sorted(varres.DATA.glob("*.jpg")) if cv2.imread(str(p)).shape[0] == 1080)))
    det = FastBasketballDetector(str(args.model))
    took = {name: [] for name in args.sizes}
    for name in args.sizes:
        for _ in range(10):
            det.raw(frame, size=varres.wh(name))
    for _ in range(args.rounds):                      # sizes interleaved, so drift hits them alike
        for name in args.sizes:
            for _ in range(10):
                start = time.perf_counter()
                det.raw(frame, size=varres.wh(name))
                took[name].append((time.perf_counter() - start) * 1e3)
    for name, values in took.items():
        print(f"{name}: median {statistics.median(values):.1f} ms, p95 {np.percentile(values, 95):.1f} ms, n={len(values)}")


def at_cut(rows, labeled, cut):
    kept = [hit for score, hit in rows if score >= cut]
    return {"recall": round(sum(kept) / max(labeled, 1), 3), "precision": round(sum(kept) / max(len(kept), 1), 3),
            "found": sum(kept), "false": len(kept) - sum(kept)}


def score(args):
    images, truths = varres.load_split()
    report = {}
    for path in args.files:
        run = pickle.load(open(path, "rb"))
        have = [i for i in images if i["kind"] == run["kind"]]
        for name, per_image in run["sizes"].items():
            key = f"{Path(path).stem} {name}"
            row = {"model": run["model"], "images": len(have), **varres.score_full(per_image, have, truths)}
            for group, cuts in (("ball", BALL_CUTS), ("rim", RIM_CUTS)):
                classes = varres.GROUPS[group]
                rows, labeled = [], 0
                for image in have:
                    wanted = [box for c, box in truths[image["id"]] if c in classes]
                    found = [d for d in per_image[image["id"]] if int(d[0]) in classes]
                    labeled += len(wanted)
                    rows += [(s, hit is not None) for s, hit in varres.match(wanted, found, group == "ball")]
                row[group + "_cuts"] = {str(cut): at_cut(rows, labeled, cut) for cut in cuts}
            report[key] = row
            print(f"{key:44s} n={len(have)} " + "  ".join(
                f"{g}: R {row[g]['recall']:.3f} P {row[g]['precision']:.3f} AP {row[g]['ap50']:.3f}" for g in varres.GROUPS))
            print(" " * 44, "ball R/P at " + "  ".join(
                f"{cut}: {v['recall']:.3f}/{v['precision']:.3f}" for cut, v in row["ball_cuts"].items()),
                "| rim at " + "  ".join(f"{cut}: {v['recall']:.3f}/{v['precision']:.3f}" for cut, v in row["rim_cuts"].items()))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    p = sub.add_parser("detect")
    p.add_argument("--model", required=True)
    p.add_argument("--kind", choices=("broadcast", "fixed"), required=True)
    p.add_argument("--sizes", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(run=detect)
    p = sub.add_parser("latency")
    p.add_argument("--model", required=True)
    p.add_argument("--sizes", nargs="+", required=True)
    p.add_argument("--rounds", type=int, default=5)
    p.set_defaults(run=latency)
    p = sub.add_parser("score")
    p.add_argument("files", nargs="+")
    p.add_argument("--report")
    p.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

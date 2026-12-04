"""Where a pose pass spends its time: letterbox + blob, the Core ML run, decode (Neural Engine; no GPU).

    python scripts/critical_path/pose_stages.py VIDEO [SIZE]
"""
import sys, time, statistics
from pathlib import Path

import cv2
import numpy as np


def main():
    from app import pose
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 1280
    session, name, shape = pose._session(pose.export_path(Path("models"), "yolo26s-pose", size), size, "CPUAndNeuralEngine")
    capture = cv2.VideoCapture(sys.argv[1])
    frames = [capture.read()[1] for _ in range(40)]
    h = 864 if size == 1280 else 1020
    w = 1536 if size == 1280 else 1088
    crops = [f[40:40 + h, 200:200 + w] for f in frames]
    pre, run, post, raw = [], [], [], None
    for rnd in range(4):
        for crop in crops:
            t0 = time.perf_counter()
            padded, gain, pad = pose.letterbox(crop, shape)
            blob = cv2.dnn.blobFromImage(padded, 1 / 255., swapRB=True)
            t1 = time.perf_counter()
            raw = session.run(None, {name: blob})[0]
            t2 = time.perf_counter()
            pose.decode(raw, gain, pad, *crop.shape[:2])
            t3 = time.perf_counter()
            if rnd:
                pre.append(t1 - t0), run.append(t2 - t1), post.append(t3 - t2)
    med = lambda v: round(1e3 * statistics.median(v), 2)
    print(f"size {size} crop {crops[0].shape} input {shape} output {raw.shape}: letterbox+blob {med(pre)} ms, run {med(run)} ms, decode {med(post)} ms")


if __name__ == "__main__":
    main()

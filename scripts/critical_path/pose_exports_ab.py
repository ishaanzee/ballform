"""Two directories of pose exports, same crops: run time (interleaved) and output difference per size.

    python scripts/critical_path/pose_exports_ab.py VIDEO DIR_A DIR_B [UNITS]
"""
import sys, time, statistics
from pathlib import Path

import cv2
import numpy as np


def main():
    from app import pose
    video, a, b = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    units = sys.argv[4] if len(sys.argv) > 4 else "CPUAndNeuralEngine"
    capture = cv2.VideoCapture(video)
    frames = []
    while len(frames) < 30:
        ok, frame = capture.read()
        if not ok:
            break
        for _ in range(4):
            capture.grab()
        frames.append(frame)
    for size, (h, w) in ((1280, (864, 1536)), (960, (1020, 1088))):
        sessions = [pose._session(pose.export_path(d, "yolo26s-pose", size), size, units) for d in (a, b)]
        shape = sessions[0][2]
        blobs = [cv2.dnn.blobFromImage(pose.letterbox(f[40:40 + h, 200:200 + w], shape)[0], 1 / 255., swapRB=True) for f in frames]
        times, diffs, same = ([], []), [], 0
        for rnd in range(3):
            for blob in blobs:
                outs = []
                for k in ((0, 1) if rnd % 2 == 0 else (1, 0)):
                    session, name, _ = sessions[k]
                    t = time.perf_counter()
                    out = session.run(None, {name: blob})[0]
                    if rnd:
                        times[k].append(time.perf_counter() - t)
                    outs.append((k, out))
                outs = dict(outs)
                if rnd == 0:
                    diffs.append(float(np.abs(outs[0] - outs[1]).max()))
                    same += np.array_equal(outs[0], outs[1])
        med = lambda v: round(1e3 * statistics.median(v), 2)
        print(f"size {size} {units}: A {med(times[0])} ms, B {med(times[1])} ms; outputs identical on {same} of {len(blobs)} crops, max abs difference {max(diffs):.4g}")


if __name__ == "__main__":
    main()

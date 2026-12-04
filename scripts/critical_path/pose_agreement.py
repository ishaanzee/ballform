"""Decoded poses of two directories of pose exports on the same crops (Neural Engine by default).

Frames are sampled from each video; the crop is the frame's central 16:9 region at 1536x864 read at
1280. People are matched by box IoU >= 0.5. Prints people only one export kept (at the 0.1 floor and
at 0.3), confidence differences, and keypoint distances in crop pixels for keypoints either export
gives 0.5 visibility.

    python scripts/critical_path/pose_agreement.py DIR_A DIR_B VIDEO [VIDEO ...]
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def iou(a, b):
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union else 0.


def main():
    from app import pose
    a, b, videos = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    units = "CPUAndNeuralEngine"
    sessions = [pose._session(pose.export_path(d, "yolo26s-pose", 1280), 1280, units) for d in (a, b)]
    shape = sessions[0][2]
    crops = 0
    people = [0, 0]
    only = [0, 0]
    crossing = 0
    conf, dist, vis = [], [], []
    for video in videos:
        capture = cv2.VideoCapture(video)
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            if index % 6 or frame.shape[:2] != (1080, 1920):
                continue
            crop = frame[108:108 + 864, 192:192 + 1536]
            padded, gain, pad = pose.letterbox(crop, shape)
            blob = cv2.dnn.blobFromImage(padded, 1 / 255., swapRB=True)
            decoded = [pose.decode(session.run(None, {name: blob})[0], gain, pad, 864, 1536) or ([], [], [])
                       for session, name, _ in sessions]
            crops += 1
            used = set()
            for k in (0, 1):
                people[k] += len(decoded[k][0])
            for i, box in enumerate(decoded[0][0]):
                match = max(((iou(box, other), j) for j, other in enumerate(decoded[1][0]) if j not in used), default=(0, None))
                if match[0] < .5:
                    only[0] += 1
                    continue
                j = match[1]
                used.add(j)
                ca, cb = float(decoded[0][1][i]), float(decoded[1][1][j])
                conf.append(abs(ca - cb))
                crossing += (ca > pose.POSE_CONF) != (cb > pose.POSE_CONF)
                ka, kb = decoded[0][2][i], decoded[1][2][j]
                seen = (ka[:, 2] >= .5) | (kb[:, 2] >= .5)
                dist += list(np.hypot(*(ka[seen, :2] - kb[seen, :2]).T))
                vis += list(np.abs(ka[:, 2] - kb[:, 2]))
            only[1] += len(decoded[1][0]) - len(used)
    conf, dist, vis = np.array(conf), np.array(dist), np.array(vis)
    print(f"{crops} crops from {len(videos)} videos; people A {people[0]} B {people[1]}; only in A {only[0]}, only in B {only[1]}; "
          f"matched {len(conf)}, crossing the {pose.POSE_CONF} confidence cut {crossing}")
    print(f"person confidence difference mean {conf.mean():.4f} p95 {np.percentile(conf, 95):.4f} max {conf.max():.4f}")
    print(f"keypoint distance px (crop pixels, n {len(dist)}) mean {dist.mean():.3f} p95 {np.percentile(dist, 95):.3f} p99 {np.percentile(dist, 99):.3f} max {dist.max():.2f}; "
          f"over 5 px {int((dist > 5).sum())}; visibility difference mean {vis.mean():.4f} max {vis.max():.3f}")


if __name__ == "__main__":
    main()

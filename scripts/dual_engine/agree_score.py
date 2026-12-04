"""Agreement between engines on the top ball and top rim of each frame.  agree_score.py OUTDIR A:B [A:B ...]"""
import sys
from pathlib import Path
import numpy as np

W, H = 1920, 1080
CUTS = (.25, .45, .65)

def top(boxes, logits, cls):
    """Per frame: (score, x1, y1, x2, y2) in 1920x1080 pixels of the best detection of a class."""
    p = 1 / (1 + np.exp(-logits[:, :, cls]))                    # [F, 300]
    q = p.argmax(1)
    cx, cy, w, h = boxes[np.arange(len(q)), q].T
    return np.stack([p.max(1), (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], 1)

def iou(a, b):
    x1, y1 = np.maximum(a[:, 1], b[:, 1]), np.maximum(a[:, 2], b[:, 2])
    x2, y2 = np.minimum(a[:, 3], b[:, 3]), np.minimum(a[:, 4], b[:, 4])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 3] - r[:, 1]) * (r[:, 4] - r[:, 2])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)

def main():
    out = Path(sys.argv[1])
    for pair in sys.argv[2:]:
        a, b = (np.load(out / f"{n}.npz") for n in pair.split(":"))
        print(f"== {pair}  frames {len(a['boxes'])}")
        for name, cls in (("ball", 1), ("rim", 10)):
            ta, tb = top(a["boxes"], a["logits"], cls), top(b["boxes"], b["logits"], cls)
            seen = (ta[:, 0] >= .25) | (tb[:, 0] >= .25)        # frames where either engine reports one
            same = seen & (iou(ta, tb) >= .5)
            box = np.abs(ta[same, 1:] - tb[same, 1:]).max(1)
            conf = np.abs(ta[seen, 0] - tb[seen, 0])
            cross = {c: int(((ta[:, 0] >= c) != (tb[:, 0] >= c)).sum()) for c in CUTS}
            print(f"  {name}: in {int(seen.sum())} frames either sees one; same object (IoU>=.5) in {int(same.sum())}; "
                  f"box diff px mean {box.mean():.2f} p95 {np.percentile(box, 95):.2f} max {box.max():.2f}; "
                  f"conf diff mean {conf.mean():.4f} p95 {np.percentile(conf, 95):.3f} max {conf.max():.3f}; "
                  f"frames crossing a cut in one only: " + ", ".join(f"{c}: {n}" for c, n in cross.items()))

if __name__ == "__main__":
    main()

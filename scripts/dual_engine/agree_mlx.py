"""Raw MLX detector outputs (fp32 and fp16) at one size on ~300 validation frames.  agree_mlx.py MODEL WxH OUTDIR"""
import sys, json, collections
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, "/Users/ishaanmehta/Documents/kernelopt-varres/rfdetr")
import varres

def main():
    model, size, out = sys.argv[1], varres.wh(sys.argv[2]), Path(sys.argv[3])
    from fast_rfdetr import FastBasketballDetector
    images, _ = varres.load_split()
    images = sorted(images, key=lambda i: i["file_name"])
    images = images[::max(1, len(images) // 300)][:300]
    print(len(images), collections.Counter(i["kind"] for i in images))
    (out / "frames.json").write_text(json.dumps([str(varres.DATA / i["file_name"]) for i in images]))
    dets = {p: FastBasketballDetector(model, precision=p, size=size) for p in ("fp32", "fp16")}
    res = {p: ([], []) for p in dets}
    for image in images:
        frame = cv2.imread(str(varres.DATA / image["file_name"]))
        for p, det in dets.items():
            b, l = det.raw(frame)
            res[p][0].append(b[0]); res[p][1].append(l[0])
    for p, (b, l) in res.items():
        np.savez(out / f"mlx-{p}.npz", boxes=np.stack(b), logits=np.stack(l))

if __name__ == "__main__":
    main()

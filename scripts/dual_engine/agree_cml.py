"""Raw outputs of the Core ML exports (and the torch fp32 port) on the frames agree_mlx.py chose.
   agree_cml.py OUTDIR WxH name=model.mlmodelc:UNITS ... [torch=weights.npz]"""
import sys, json, os, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np

MEAN, STD = np.float32([.485, .456, .406]), np.float32([.229, .224, .225])

def main():
    import coremltools as ct
    out = Path(sys.argv[1]); w, h = (int(v) for v in sys.argv[2].split("x"))
    units = {"NE": ct.ComputeUnit.CPU_AND_NE, "CPU": ct.ComputeUnit.CPU_ONLY, "GPU": ct.ComputeUnit.CPU_AND_GPU}
    engines = {}
    for spec in sys.argv[3:]:
        name, rest = spec.split("=")
        if name.startswith("torch"):
            import torch
            from rfdetr_torch import Weights, Full
            m = Full(Weights(rest, (h // 16, w // 16)))
            engines[name] = lambda x, m=m, torch=torch: tuple(t.numpy() for t in m(torch.from_numpy(x)))
        elif name.startswith("split"):
            (bb, bu), (hd, hu) = (part.split(":") for part in rest.split("+"))
            b_, h_ = ct.models.CompiledMLModel(bb, compute_units=units[bu]), ct.models.CompiledMLModel(hd, compute_units=units[hu])
            engines[name] = lambda x, b_=b_, h_=h_: (lambda r: (r["boxes"], r["logits"]))(h_.predict({"memory": b_.predict({"image": x})["memory"]}))
        else:
            path, u = rest.split(":")
            m = ct.models.CompiledMLModel(path, compute_units=units[u])
            engines[name] = lambda x, m=m: (lambda r: (r["boxes"], r["logits"]))(m.predict({"image": x}))
    res = {n: ([], []) for n in engines}
    import torch
    with torch.no_grad():
        for f in json.loads((out / "frames.json").read_text()):
            rgb = cv2.cvtColor(cv2.resize(cv2.imread(f), (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
            x = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])
            for n, run in engines.items():
                b, l = run(x)
                res[n][0].append(np.asarray(b, np.float32)[0]); res[n][1].append(np.asarray(l, np.float32)[0])
    for n, (b, l) in res.items():
        np.savez(out / f"{n}.npz", boxes=np.stack(b), logits=np.stack(l))
        print("saved", n)

if __name__ == "__main__":
    main()

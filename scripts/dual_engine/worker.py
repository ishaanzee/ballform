"""One engine under load, for contention tests. Prints one JSON line of what it did in the common window.

    worker.py KIND --start EPOCH --secs N [--period MS] ...
kinds: mlx (project venv + kernelopt-varres), pose (project venv, ORT CoreML EP), cml (coremltools venv),
       split (backbone .mlpackage via coremltools + head .mlpackage on CPU), ort (detector ONNX via ORT CoreML EP)
"""
import argparse, json, os, sys, time, statistics
from pathlib import Path
import numpy as np

SCRATCH = Path(__file__).resolve().parent.parent


def build(a):
    rng = np.random.default_rng(0)
    if a.kind == "mlx":
        from fast_rfdetr import FastBasketballDetector
        w, h = (int(v) for v in a.size.split("x"))
        det = FastBasketballDetector(a.model, precision=a.precision, size=(w, h))
        frame = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
        return lambda: det.raw(frame)
    if a.kind in ("pose", "ort"):
        import onnxruntime as ort
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 4
        cache = SCRATCH / "ortcache" / Path(a.model).stem / a.units; cache.mkdir(parents=True, exist_ok=True)
        s = ort.InferenceSession(a.model, sess_options=opts, providers=[("CoreMLExecutionProvider", {
            "ModelFormat": "MLProgram", "MLComputeUnits": a.units, "RequireStaticInputShapes": "1",
            "ModelCacheDirectory": str(cache)}), "CPUExecutionProvider"])
        i = s.get_inputs()[0]
        x = rng.random(i.shape).astype(np.float16 if "16" in i.type else np.float32)
        return lambda: s.run(None, {i.name: x})
    import coremltools as ct
    units = {"NE": ct.ComputeUnit.CPU_AND_NE, "CPU": ct.ComputeUnit.CPU_ONLY, "GPU": ct.ComputeUnit.CPU_AND_GPU,
             "ALL": ct.ComputeUnit.ALL}
    w, h = (int(v) for v in a.size.split("x"))
    load = lambda path, u: (ct.models.CompiledMLModel(path, compute_units=units[u]) if path.endswith(".mlmodelc")
                            else ct.models.MLModel(path, compute_units=units[u]))
    m = load(a.model, a.units)
    x = ({"memory": rng.standard_normal((1, (w // 16) * (h // 16), 256)).astype(np.float32)} if "head" in a.model
         else {"image": rng.standard_normal((1, 3, h, w)).astype(np.float32)})
    if a.kind == "cml":
        return lambda: m.predict(x)
    head = load(a.head, a.head_units)
    return lambda: head.predict({"memory": m.predict(x)["memory"]})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind"); p.add_argument("--name", default=None)
    p.add_argument("--start", type=float, required=True); p.add_argument("--secs", type=float, default=10)
    p.add_argument("--period", type=float, default=0, help="ms between call starts; 0 = flat out")
    p.add_argument("--model"); p.add_argument("--size", default="640x384"); p.add_argument("--precision", default="fp32")
    p.add_argument("--units", default="NE"); p.add_argument("--head"); p.add_argument("--head-units", default="CPU")
    a = p.parse_args()
    call = build(a)
    for _ in range(5):
        call()
    while time.time() < a.start - 1.0:      # stay warm until the common window
        call()
    time.sleep(max(0, a.start - time.time()))
    took, end, nxt = [], a.start + a.secs, a.start
    while True:
        if a.period:
            nxt += a.period / 1e3
        t = time.perf_counter(); call(); took.append((time.perf_counter() - t) * 1e3)
        if time.time() >= end:
            break
        if a.period:
            time.sleep(max(0, nxt - time.time()))
    elapsed = time.time() - a.start
    print(json.dumps({"name": a.name or a.kind, "calls": len(took), "per_s": round(len(took) / elapsed, 1),
                      "median_ms": round(statistics.median(took), 1), "p90_ms": round(float(np.percentile(took, 90)), 1)}), flush=True)


if __name__ == "__main__":
    main()

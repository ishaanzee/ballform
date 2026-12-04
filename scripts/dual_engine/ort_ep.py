"""ONNX Runtime CoreML EP on the existing detector ONNX: partitions and ms per call per compute unit."""
import sys, time, statistics, subprocess, os, hashlib
from pathlib import Path
import numpy as np
import onnxruntime as ort

CACHE = Path(__file__).resolve().parent.parent / "ortcache"

def main():
    model, units = sys.argv[1], sys.argv[2:]
    tag = hashlib.sha1(model.encode()).hexdigest()[:8]
    x = np.random.default_rng(0).standard_normal((1, 3, 640, 640)).astype(np.float32)
    for unit in units:
        opts = ort.SessionOptions(); opts.intra_op_num_threads = 4; opts.log_severity_level = 0
        cache = CACHE / tag / unit; cache.mkdir(parents=True, exist_ok=True)
        prov = ["CPUExecutionProvider"] if unit == "ORTCPU" else [("CoreMLExecutionProvider", {
            "ModelFormat": "MLProgram", "MLComputeUnits": unit, "RequireStaticInputShapes": "1",
            "ModelCacheDirectory": str(cache)}), "CPUExecutionProvider"]
        t = time.time(); s = ort.InferenceSession(model, sess_options=opts, providers=prov); load = time.time() - t
        name = s.get_inputs()[0].name
        for _ in range(8): s.run(None, {name: x})
        took = []
        for _ in range(40):
            t = time.perf_counter(); s.run(None, {name: x}); took.append((time.perf_counter() - t) * 1e3)
        train = subprocess.run(["pgrep", "-fl", "train_detector.py"], capture_output=True, text=True).stdout.count("python")
        print(f"RESULT {Path(model).parent.name}/{Path(model).name} {unit}: load {load:.0f}s median {statistics.median(took):.1f} ms p10 {np.percentile(took,10):.1f} p90 {np.percentile(took,90):.1f} train_procs={train}", flush=True)
        del s

if __name__ == "__main__":
    main()

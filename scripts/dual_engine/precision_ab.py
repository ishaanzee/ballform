"""MLX detector fp32 against fp16 at one size, blocks of calls interleaved in one process.  precision_ab.py MODEL WxH"""
import sys, time, statistics, subprocess
import numpy as np

def main():
    from fast_rfdetr import FastBasketballDetector
    model = sys.argv[1]; w, h = (int(v) for v in sys.argv[2].split("x"))
    frame = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    dets = {p: FastBasketballDetector(model, precision=p, size=(w, h)) for p in ("fp32", "fp16")}
    took = {p: [] for p in dets}
    for d in dets.values():
        for _ in range(10): d.raw(frame)
    for _ in range(12):
        for p, d in dets.items():
            d.raw(frame); d.raw(frame)
            for _ in range(10):
                t = time.perf_counter(); d.raw(frame); took[p].append((time.perf_counter() - t) * 1e3)
    train = [l for l in subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout.splitlines()
             if "train_detector" in l and "ython" in l.split()[0]]
    for p, v in took.items():
        print(f"{sys.argv[2]} {p}: median {statistics.median(v):.2f} ms  p10 {np.percentile(v, 10):.2f}  p90 {np.percentile(v, 90):.2f}  n={len(v)}  train_procs={len(train)}")
    print(f"fp16/fp32 median ratio {statistics.median(took['fp16']) / statistics.median(took['fp32']):.3f}")

if __name__ == "__main__":
    main()

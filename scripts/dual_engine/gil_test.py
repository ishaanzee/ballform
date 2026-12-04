"""Does a Core ML prediction on the Neural Engine hold the Python GIL?  (run with the coremltools runtime on the path)"""
import sys, time, threading, numpy as np, warnings
warnings.filterwarnings("ignore")
import coremltools as ct

def count(sec):
    n, end = 0, time.perf_counter() + sec
    while time.perf_counter() < end:
        n += 1
    return n

def main():
    m = ct.models.CompiledMLModel(sys.argv[1], compute_units=ct.ComputeUnit.CPU_AND_NE)
    x = {"image": np.zeros((1, 3, 384, 640), np.float32)}
    for _ in range(5): m.predict(x)
    base = count(2.0)
    stop, calls = [False], [0]
    def loop():
        while not stop[0]:
            m.predict(x); calls[0] += 1
    t = threading.Thread(target=loop); t.start(); time.sleep(.2); calls[0] = 0
    during = count(2.0); n = calls[0]; stop[0] = True; t.join()
    print(f"GIL: python loop alone {base/2:.0f}/s, with NE predict in a thread {during/2:.0f}/s ({during/base:.0%}); predict calls {n/2:.1f}/s")

if __name__ == "__main__":
    main()

"""Run sets of workers together in one common window each.  contend.py SCENARIOS.json [name ...]"""
import json, subprocess, sys, time, os
from pathlib import Path

S = Path(__file__).resolve().parent
PROJ = "/Users/ishaanmehta/Documents/ballform/.venv/bin/python"
CT = str(S.parent / "ctvenv/bin/python")
ENV = dict(os.environ, PYTHONPATH="/Users/ishaanmehta/Documents/kernelopt-varres", PYTHONWARNINGS="ignore")

def main():
    scenarios = json.loads(Path(sys.argv[1]).read_text())
    want = sys.argv[2:]
    for name, workers in scenarios.items():
        if want and name not in want:
            continue
        secs = 10
        start = time.time() + max(w.get("warm", 30) for w in workers)
        procs = []
        for w in workers:
            w = dict(w); w.pop("warm", None)
            kind = w.pop("kind")
            py = CT if kind in ("cml", "split") else PROJ
            args = [py, str(S / "worker.py"), kind, "--start", str(start), "--secs", str(secs)]
            for k, v in w.items():
                args += ["--" + k.replace("_", "-"), str(v)]
            procs.append(subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=ENV))
        rows = []
        for p in procs:
            out = p.communicate()[0].strip().splitlines()
            rows.append(json.loads(out[-1]) if out and out[-1].startswith("{") else {"error": p.returncode})
        train = [l for l in subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout.splitlines() if "train_detector" in l and "ython" in l.split()[0]]
        print(f"{name} [train_detector procs: {len(train)}]")
        for r in rows:
            print("   ", r)
        sys.stdout.flush()

if __name__ == "__main__":
    main()

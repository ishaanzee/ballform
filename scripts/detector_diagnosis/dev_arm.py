"""Score a detector export end to end on the dev clips (eval/labels.csv) and pair it with the
baseline report. Reruns go in 20-clip turns under the GPU lock; review videos are deleted after
each turn; a finished turn is not redone.

    python scripts/detector_diagnosis/dev_arm.py <arm name> <onnx path> [<labels csv> <baseline arm>]

Runs the analyzer from this checkout (app/ has the BALLFORM_BALL_MODEL switch) and writes to
eval/staging/speed/detector-precision/<arm name>/. Dev labels only: eval/labels.csv paired with
fp32-main by default, eval/fixed.csv paired with fixed-shipped for the fixed-camera arm.
"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

M = Path("/Users/ishaanmehta/Documents/ballform")
W = Path(__file__).resolve().parents[2]
OUT = M / "eval/staging/speed/detector-precision"
PY = str(M / ".venv/bin/python")
LOCK = [PY, str(M / "eval/staging/speed/gpulock.py"), PY]
DEV = {"eval/labels.csv": "fp32-main", "eval/fixed.csv": "fixed-shipped"}


def run(cmd, log, extra):
    env = {"PYTHONPATH": ".", "PATH": "/usr/bin:/bin:/opt/homebrew/bin", "HOME": str(Path.home()), **extra}
    with open(log, "a") as f:
        return subprocess.run(cmd, cwd=W, stdout=f, stderr=subprocess.STDOUT, env=env).returncode


def main():
    name, model = sys.argv[1], str(Path(sys.argv[2]).expanduser())
    if not Path(model).exists():
        raise SystemExit(f"no model at {model}")
    LABELS = sys.argv[3] if len(sys.argv) > 3 else "eval/labels.csv"
    if LABELS not in DEV:
        raise SystemExit("dev labels only: " + " or ".join(DEV))
    baseline = sys.argv[4] if len(sys.argv) > 4 else DEV[LABELS]
    extra = {"BALLFORM_BALL_MODEL": model}
    R = OUT / name
    (R / "chunks").mkdir(parents=True, exist_ok=True)
    rows = list(csv.reader(open(M / LABELS)))
    head, body = rows[0], rows[1:]
    jobs = list(dict.fromkeys(r[0] for r in body))
    run([PY, "-c", "import fast_rfdetr, os; print(fast_rfdetr.__file__, os.environ.get('BALLFORM_BALL_MODEL'))"],
        R / "which.log", extra)
    common = ["--jobs", str(M / "data/jobs"), "--runs", str(R / "runs"), "--court-landmarks", "eval/court_landmarks.json"]
    failed = 0
    for i in range(0, len(jobs), 20):
        if shutil.disk_usage("/").free < 12 * 2 ** 30:
            raise SystemExit("under 12 GB free; stopping")
        part = set(jobs[i:i + 20])
        c = R / "chunks" / f"{i:03d}.csv"
        if (R / "chunks" / f"{i:03d}.done").exists():
            continue
        with open(c, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(r for r in body if r[0] in part)
        rc = run(LOCK + ["-m", "app.evaluation", "--labels", str(c), "--rerun", "--out",
                         str(R / "chunks" / f"{i:03d}-report.json"), *common], R / "rerun.log", extra)
        for v in (R / "runs").rglob("annotated*.mp4"):
            v.unlink()
        if rc == 0:
            (R / "chunks" / f"{i:03d}.done").touch()
        else:
            failed += 1
        print(name, "chunk", i, rc, flush=True)
    if failed:
        raise SystemExit(f"{failed} turns failed; run again to redo them")
    rc = run([PY, "-m", "app.evaluation", "--labels", str(M / LABELS), "--replay", "--out", str(R / "report.json"), *common,
              "--compare", str(OUT / baseline / "report.json")], R / "score.log", extra)
    print(name, "replay", rc, flush=True)
    print(open(R / "score.log").read()[-3000:], flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())

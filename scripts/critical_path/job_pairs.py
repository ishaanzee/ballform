"""Paired job timings in one warm process: every arm on every job, order alternating between rounds.

    job_pairs.py OUT ROUNDS job[,job] arm[,arm]     (run from the worktree; POSE_FAST = directory of
                                                     scripts/pose_resize_on_engine.py exports)

Each row has the frame loop's seconds and ms per analyzed frame, the shots, and the sha1 of
observations.json (the frame loop's measurements); the run's files are deleted once read.
"""
import hashlib, json, os, shutil, sys, time, subprocess
from pathlib import Path

FAST = os.environ.get("POSE_FAST", "")
BASE = {"BALLFORM_BALL_ENGINES": "gpu", "BALLFORM_POSE_UNITS": "CPUAndNeuralEngine",
        "BALLFORM_POSE_EXPORTS": "", "BALLFORM_READ_AHEAD": ""}
ARMS = {
    "base": {},
    "ahead4": {"BALLFORM_READ_AHEAD": "4"},
    "ahead8": {"BALLFORM_READ_AHEAD": "8"},
    "fastpose": {"BALLFORM_POSE_EXPORTS": FAST},
    "fastpose_ahead4": {"BALLFORM_POSE_EXPORTS": FAST, "BALLFORM_READ_AHEAD": "4"},
    "fastpose_lost": {"BALLFORM_POSE_EXPORTS": FAST, "BALLFORM_BALL_ENGINES": "gpu+ne-lost"},
    "lost": {"BALLFORM_BALL_ENGINES": "gpu+ne-lost"},
    "ne_posegpu": {"BALLFORM_BALL_ENGINES": "ne", "BALLFORM_POSE_UNITS": "CPUAndGPU"},
    "ne_posegpu_fast": {"BALLFORM_BALL_ENGINES": "ne", "BALLFORM_POSE_UNITS": "CPUAndGPU", "BALLFORM_POSE_EXPORTS": FAST},
    "dual": {"BALLFORM_BALL_ENGINES": "gpu+ne"},
    "fastpose_spare": {"BALLFORM_POSE_EXPORTS": FAST, "BALLFORM_BALL_ENGINES": "gpu+ne-spare"},
    "spare": {"BALLFORM_BALL_ENGINES": "gpu+ne-spare"},
    "fastpose_dual": {"BALLFORM_POSE_EXPORTS": FAST, "BALLFORM_BALL_ENGINES": "gpu+ne"},
}
JOBS = Path("/Users/ishaanmehta/Documents/ballform/data/jobs")


def shots_of(result):
    return [(s.get("release_s"), s.get("outcome"), s.get("shot_type"))
            for s in result.get("shots", [])]


def use(arm):
    os.environ.update({**BASE, **ARMS[arm]})


def main():
    out, rounds, jobs, arms = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(",")
    from app import evaluation
    for arm in arms:                                    # load every session once
        use(arm)
        evaluation.rerun(jobs[0], JOBS, out / "warm" / arm)
    shutil.rmtree(out / "warm", ignore_errors=True)
    rows = []
    for rnd in range(rounds):
        for job in jobs:
            for arm in (arms if rnd % 2 == 0 else arms[::-1]):
                use(arm)
                started = time.perf_counter()
                result = evaluation.rerun(job, JOBS, out / f"r{rnd}" / arm)
                wall = time.perf_counter() - started
                perf = result["performance"]
                observations = out / f"r{rnd}" / arm / job / "observations.json"
                sha = hashlib.sha1(observations.read_bytes()).hexdigest()[:12] if observations.exists() else None
                shutil.rmtree(out / f"r{rnd}" / arm, ignore_errors=True)
                train = [l for l in subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout.splitlines()
                         if "train_detector" in l and "ython" in l.split()[0]]
                frames = perf["pipeline_waits"]["prefetched_full_ball"]["frames"]
                loop = perf["stages_seconds"]["frame_processing"]
                row = {"round": rnd, "job": job, "arm": arm, "wall_s": round(wall, 2),
                       "frame_loop_s": loop, "frames": frames, "ms_per_frame": round(1e3 * loop / max(1, frames), 2),
                       "loop_thread": perf.get("frame_loop_thread_seconds"),
                       "prefetch_wait_s": perf["pipeline_waits"]["prefetched_full_ball"]["total_seconds"],
                       "side_wait_s": perf["pipeline_waits"]["side_ball_crops"]["total_seconds"],
                       "side_frames": perf["pipeline_waits"]["side_ball_crops"].get("frames"),
                       "engines": result["vision"].get("ball_engines"), "shots": shots_of(result),
                       "observations": sha, "train_procs": len(train)}
                rows.append(row)
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

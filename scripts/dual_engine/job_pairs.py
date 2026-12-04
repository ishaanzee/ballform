"""Paired job timings in one warm process: every arm on every job, order alternating between rounds.

    job_pairs.py OUT ROUNDS job[,job] arm[,arm]     (run from the dual-engine worktree)
"""
import json, os, sys, time, subprocess
from pathlib import Path

ARMS = {
    "base":       {"BALLFORM_BALL_ENGINES": "gpu",    "BALLFORM_POSE_UNITS": "CPUAndNeuralEngine"},
    "ne_posegpu": {"BALLFORM_BALL_ENGINES": "ne",     "BALLFORM_POSE_UNITS": "CPUAndGPU"},
    "dual":       {"BALLFORM_BALL_ENGINES": "gpu+ne", "BALLFORM_POSE_UNITS": "CPUAndNeuralEngine"},
    "dual_posegpu": {"BALLFORM_BALL_ENGINES": "gpu+ne", "BALLFORM_POSE_UNITS": "CPUAndGPU"},
    "ne":         {"BALLFORM_BALL_ENGINES": "ne",     "BALLFORM_POSE_UNITS": "CPUAndNeuralEngine"},
}
JOBS = Path("/Users/ishaanmehta/Documents/ballform/data/jobs")


def shots_of(result):
    return [(s.get("release_s"), s.get("outcome"), s.get("shot_type"))
            for s in result.get("shots", [])]


def main():
    out, rounds, jobs, arms = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(",")
    from app import evaluation
    for arm in arms:                                    # load every session once
        os.environ.update(ARMS[arm])
        evaluation.rerun(jobs[0], JOBS, out / "warm" / arm)
    rows = []
    for rnd in range(rounds):
        for job in jobs:
            for arm in (arms if rnd % 2 == 0 else arms[::-1]):
                os.environ.update(ARMS[arm])
                started = time.perf_counter()
                result = evaluation.rerun(job, JOBS, out / f"r{rnd}" / arm)
                wall = time.perf_counter() - started
                perf = result["performance"]
                train = [l for l in subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout.splitlines()
                         if "train_detector" in l and "ython" in l.split()[0]]
                row = {"round": rnd, "job": job, "arm": arm, "wall_s": round(wall, 2),
                       "frame_loop_s": perf["stages_seconds"]["frame_processing"],
                       "frames": perf["pipeline_waits"]["prefetched_full_ball"]["frames"],
                       "loop_thread": perf.get("frame_loop_thread_seconds"),
                       "prefetch_wait_s": perf["pipeline_waits"]["prefetched_full_ball"]["total_seconds"],
                       "side_wait_s": perf["pipeline_waits"]["side_ball_crops"]["total_seconds"],
                       "engines": result["vision"].get("ball_engines"), "shots": shots_of(result), "train_procs": len(train)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    (out / "rows.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

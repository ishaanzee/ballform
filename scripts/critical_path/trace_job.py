"""Run one job with BALLFORM_TRACE on (after a warm run) and save its events.

    BALLFORM_TRACE=1 python scripts/critical_path/trace_job.py OUT JOB ARM[,ARM]   (arms: job_pairs.ARMS)
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def main():
    from job_pairs import JOBS, use
    out, job, arms = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
    from app import evaluation, trace
    for arm in arms:
        use(arm)
        evaluation.rerun(job, JOBS, out / "warm" / arm)
        trace.take()
        result = evaluation.rerun(job, JOBS, out / "run" / arm)
        (out / f"trace-{job}-{arm}.json").write_text(json.dumps(
            {"events": trace.take(), "loop": result["performance"].get("frame_loop_thread_seconds"),
             "frame_processing": result["performance"]["stages_seconds"]["frame_processing"]}))
        print(arm, result["performance"]["stages_seconds"]["frame_processing"], flush=True)


if __name__ == "__main__":
    main()

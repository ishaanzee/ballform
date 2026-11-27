"""Remove old job folders from data/jobs.

Nothing is deleted unless a policy is given: BALLFORM_JOBS_MAX_AGE_DAYS and/or
BALLFORM_JOBS_MAX_GB for the server, or the same as options to ``ballform-clean-jobs``,
which only lists what it would remove until it is run with ``--delete``.

A job is never removed when its id is referenced under eval/ (the job_id column of any
CSV there, including eval/staging; ids in eval/*.json; folders in eval/runs), when its
folder holds a ``.keep`` file, or when it was touched in the last ``min_age_hours``.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_AGE_ENV, MAX_GB_ENV = "BALLFORM_JOBS_MAX_AGE_DAYS", "BALLFORM_JOBS_MAX_GB"
KEEP_FILE = ".keep"
JOB_ID = re.compile(r"\b[0-9a-f]{12}\b")  # uuid4().hex[:12], as app.main names jobs


@dataclass(frozen=True)
class Policy:
    max_age_days: float | None = None  # remove jobs untouched for longer than this
    max_gb: float | None = None        # then remove the oldest until the folder is under this
    min_age_hours: float = 24.         # never remove a job touched more recently than this


@dataclass(frozen=True)
class Job:
    job_id: str
    path: Path
    size: int
    age_days: float
    reason: str = ""


@dataclass
class Report:
    total_bytes: int = 0
    jobs: int = 0
    protected: int = 0
    selected: list[Job] = field(default_factory=list)  # what the policy removes
    removed: list[Job] = field(default_factory=list)   # what was actually removed


def _limit(name: str, value: str | float | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"{name} must be a number, not {value!r}.") from None
    if not number > 0 or number == float("inf"):
        raise ValueError(f"{name} must be a positive number, not {value!r}.")
    return number


def policy_from_env() -> Policy | None:
    """The server's policy, or None (delete nothing) when neither limit is set."""
    policy = Policy(_limit(MAX_AGE_ENV, os.environ.get(MAX_AGE_ENV)), _limit(MAX_GB_ENV, os.environ.get(MAX_GB_ENV)))
    return None if policy.max_age_days is None and policy.max_gb is None else policy


def referenced_job_ids(eval_dir: Path) -> set[str]:
    """Job ids the evaluation files point at. Raises if they cannot all be read."""
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"{eval_dir} not found; cannot tell which jobs the evaluation labels use.")
    found: set[str] = set()
    for path in sorted(eval_dir.rglob("*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if "job_id" not in (reader.fieldnames or []):
                continue
            for row in reader:
                job_id = (row.get("job_id") or "").strip().lstrip("#").strip()  # commented-out rows count too
                if job_id:
                    found.add(job_id)
    for path in sorted(eval_dir.glob("*.json")):  # baselines and court_landmarks.json name jobs too
        found.update(JOB_ID.findall(path.read_text(encoding="utf-8", errors="replace")))
    runs = eval_dir / "runs"
    if runs.is_dir():
        found.update(entry.name for entry in runs.iterdir())
    return found


def _measure(directory: Path) -> tuple[int, float]:
    """Bytes in the folder and the latest modification time of it or anything in it."""
    size, newest = 0, directory.stat().st_mtime
    for base, _dirs, files in os.walk(directory):
        for name in files:
            stat = os.lstat(os.path.join(base, name))
            size, newest = size + stat.st_size, max(newest, stat.st_mtime)
    return size, newest


def clean(jobs_dir: Path, eval_dir: Path, policy: Policy, keep=(), delete: bool = False,
          now: float | None = None) -> Report:
    """Select the job folders the policy removes and, with ``delete``, remove them.

    ``keep`` holds further ids to leave alone (the server passes its queued and running jobs).
    """
    protected_ids = referenced_job_ids(eval_dir) | set(keep)
    now = time.time() if now is None else now
    report, candidates = Report(), []
    for path in sorted(jobs_dir.iterdir()):
        if path.is_symlink() or not path.is_dir():
            continue
        size, newest = _measure(path)
        job = Job(path.name, path, size, (now - newest) / 86400)
        report.total_bytes += size
        report.jobs += 1
        if (job.job_id in protected_ids or (path / KEEP_FILE).exists()
                or job.age_days * 24 < policy.min_age_hours):
            report.protected += 1
        else:
            candidates.append(job)
    candidates.sort(key=lambda job: -job.age_days)  # oldest first
    remaining = report.total_bytes
    for job in candidates:
        if policy.max_age_days is not None and job.age_days > policy.max_age_days:
            reason = f"older than {policy.max_age_days:g} days"
        elif policy.max_gb is not None and remaining > policy.max_gb * 1e9:
            reason = f"folder over {policy.max_gb:g} GB"
        else:
            continue
        report.selected.append(Job(job.job_id, job.path, job.size, job.age_days, reason))
        remaining -= job.size
    if delete:
        for job in report.selected:
            try:
                shutil.rmtree(job.path)
            except OSError:
                logging.exception("Could not remove job folder %s", job.path)
                continue
            report.removed.append(job)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Remove old Ballform job folders. Lists what would go; add --delete to remove it. "
                    "Jobs used by the evaluation labels are always kept.")
    parser.add_argument("--jobs-dir", type=Path, default=ROOT / "data" / "jobs")
    parser.add_argument("--eval-dir", type=Path, default=ROOT / "eval",
                        help="evaluation files whose jobs are kept (default: eval/)")
    parser.add_argument("--max-age-days", default=os.environ.get(MAX_AGE_ENV),
                        help=f"remove jobs untouched for longer than this (default: ${MAX_AGE_ENV})")
    parser.add_argument("--max-gb", default=os.environ.get(MAX_GB_ENV),
                        help=f"then remove the oldest jobs until the folder is under this size (default: ${MAX_GB_ENV})")
    parser.add_argument("--min-age-hours", type=float, default=24.,
                        help="never remove a job touched more recently than this (default: 24)")
    parser.add_argument("--delete", action="store_true", help="actually delete; without it this is a dry run")
    args = parser.parse_args()
    try:
        policy = Policy(_limit("--max-age-days", args.max_age_days), _limit("--max-gb", args.max_gb),
                        args.min_age_hours)
        report = clean(args.jobs_dir, args.eval_dir, policy, delete=args.delete)
    except (OSError, ValueError, csv.Error) as exc:
        sys.exit(f"Nothing was deleted: {exc}")
    for job in report.selected:
        print(f"{job.job_id}  {job.size / 1e6:9.1f} MB  {job.age_days:6.1f} days  {job.reason}")
    selected = sum(job.size for job in report.selected)
    print(f"{report.jobs} jobs, {report.total_bytes / 1e9:.2f} GB in {args.jobs_dir}; "
          f"{report.protected} kept (evaluation labels, {KEEP_FILE}, or recent).")
    if policy.max_age_days is None and policy.max_gb is None:
        print("No limit given (--max-age-days, --max-gb), so nothing is selected.")
    elif args.delete:
        freed = sum(job.size for job in report.removed)
        print(f"Removed {len(report.removed)} of {len(report.selected)} selected jobs, {freed / 1e9:.2f} GB.")
        if len(report.removed) != len(report.selected):
            sys.exit(1)
    else:
        print(f"Dry run: {len(report.selected)} jobs, {selected / 1e9:.2f} GB would be removed. "
              "Run again with --delete to remove them.")


if __name__ == "__main__":
    main()

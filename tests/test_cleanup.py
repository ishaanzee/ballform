import json
import os
import sys

import pytest

import app.main as main
from app import cleanup
from app.cleanup import Policy, clean

NOW = 1_800_000_000.
DAY = 86400


def job(jobs, name, age_days, megabytes=1):
    directory = jobs / name
    directory.mkdir()
    (directory / "input.mp4").write_bytes(b"x" * int(megabytes * 1e6))
    for path in (directory / "input.mp4", directory):
        os.utime(path, (NOW - age_days * DAY, NOW - age_days * DAY))
    return directory


@pytest.fixture
def dirs(tmp_path):
    jobs, labels = tmp_path / "jobs", tmp_path / "eval"
    jobs.mkdir()
    (labels / "staging" / "holdout4").mkdir(parents=True)
    (labels / "runs" / "rerunjob0001").mkdir(parents=True)
    (labels / "labels.csv").write_text("job_id,release_s,outcome\nlabeledjob01,4.05,missed\n#commented01,1.0,made\n")
    (labels / "staging" / "holdout4" / "401909868.first.csv").write_text("job_id,release_s\nstagedjob001,2.0\n")
    (labels / "notes.csv").write_text("clip,comment\nunrelatedjob,no job_id column here\n")
    (labels / "court_landmarks.json").write_text(json.dumps({"0123456789ab": {"court_landmarks": {}}}))
    return jobs, labels


def names(jobs):
    return sorted(path.name for path in jobs.iterdir())


def test_no_limit_selects_nothing(dirs):
    jobs, labels = dirs
    job(jobs, "ancientjob01", 900)
    report = clean(jobs, labels, Policy(), delete=True, now=NOW)
    assert report.selected == [] and report.removed == [] and names(jobs) == ["ancientjob01"]
    assert (report.jobs, report.total_bytes) == (1, 1_000_000)


def test_age_limit_removes_only_old_unreferenced_jobs(dirs):
    jobs, labels = dirs
    for name in ("oldjob000001", "labeledjob01", "commented01", "stagedjob001", "rerunjob0001", "0123456789ab",
                 "keptbymarker"):
        job(jobs, name, 90)
    (jobs / "keptbymarker" / ".keep").touch()
    job(jobs, "youngjob0001", 10)
    (jobs / ".gitkeep").touch()
    dry = clean(jobs, labels, Policy(max_age_days=30), now=NOW)
    assert [j.job_id for j in dry.selected] == ["oldjob000001"] and dry.removed == []
    assert "oldjob000001" in names(jobs)  # a dry run deletes nothing
    report = clean(jobs, labels, Policy(max_age_days=30), delete=True, now=NOW)
    assert [j.job_id for j in report.removed] == ["oldjob000001"] and report.protected == 6
    assert names(jobs) == sorted([".gitkeep", "labeledjob01", "commented01", "stagedjob001", "rerunjob0001",
                                  "0123456789ab", "keptbymarker", "youngjob0001"])


def test_size_limit_removes_the_oldest_first_and_stops_under_the_limit(dirs):
    jobs, labels = dirs
    job(jobs, "labeledjob01", 50, megabytes=3)  # counts toward the size, is never removed
    for name, age in (("job300000000", 30), ("job200000000", 20), ("job100000000", 10), ("jobtoday0000", .5)):
        job(jobs, name, age, megabytes=1)
    report = clean(jobs, labels, Policy(max_gb=.0052), delete=True, now=NOW)  # 7 MB there, 5.2 allowed
    assert [j.job_id for j in report.removed] == ["job300000000", "job200000000"]
    # Even a limit nothing can meet leaves the labeled job and the one from the last 24 hours.
    clean(jobs, labels, Policy(max_gb=.000001), delete=True, now=NOW)
    assert names(jobs) == ["jobtoday0000", "labeledjob01"]


def test_queued_and_running_jobs_passed_by_the_server_are_kept(dirs):
    jobs, labels = dirs
    job(jobs, "activejob001", 90)
    job(jobs, "idlejob00001", 90)
    report = clean(jobs, labels, Policy(max_age_days=1, min_age_hours=0), keep={"activejob001"}, delete=True, now=NOW)
    assert [j.job_id for j in report.removed] == ["idlejob00001"] and names(jobs) == ["activejob001"]


def test_nothing_is_deleted_when_the_labels_cannot_be_read(dirs, tmp_path):
    jobs, labels = dirs
    job(jobs, "oldjob000001", 90)
    with pytest.raises(FileNotFoundError):
        clean(jobs, tmp_path / "missing-eval", Policy(max_age_days=1), delete=True, now=NOW)
    (labels / "broken.csv").write_bytes(b"job_id\n\xff\xfe\xfa")
    with pytest.raises(ValueError):
        clean(jobs, labels, Policy(max_age_days=1), delete=True, now=NOW)
    assert names(jobs) == ["oldjob000001"]


def test_policy_from_env_is_off_unless_set(monkeypatch):
    monkeypatch.delenv(cleanup.MAX_AGE_ENV, raising=False)
    monkeypatch.delenv(cleanup.MAX_GB_ENV, raising=False)
    assert cleanup.policy_from_env() is None
    monkeypatch.setenv(cleanup.MAX_GB_ENV, "20")
    assert cleanup.policy_from_env() == Policy(max_age_days=None, max_gb=20.)
    for bad in ("0", "-3", "lots", "inf", "nan"):
        monkeypatch.setenv(cleanup.MAX_AGE_ENV, bad)
        with pytest.raises(ValueError):
            cleanup.policy_from_env()


def cli(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["ballform-clean-jobs", *map(str, args)])
    cleanup.main()
    return capsys.readouterr().out


def test_command_is_a_dry_run_until_delete_is_given(dirs, monkeypatch, capsys):
    jobs, labels = dirs
    monkeypatch.delenv(cleanup.MAX_AGE_ENV, raising=False)
    monkeypatch.delenv(cleanup.MAX_GB_ENV, raising=False)
    old = job(jobs, "oldjob000001", 90)
    job(jobs, "labeledjob01", 90)
    os.utime(old / "input.mp4", (0, 0))  # really old on the wall clock the command uses
    os.utime(old, (0, 0))
    os.utime(jobs / "labeledjob01" / "input.mp4", (0, 0))
    os.utime(jobs / "labeledjob01", (0, 0))
    common = ("--jobs-dir", jobs, "--eval-dir", labels)
    assert "nothing is selected" in cli(monkeypatch, capsys, *common)
    out = cli(monkeypatch, capsys, *common, "--max-age-days", 30)
    assert "Dry run: 1 jobs" in out and "oldjob000001" in out and "labeledjob01" not in out
    assert names(jobs) == ["labeledjob01", "oldjob000001"]
    assert "Removed 1 of 1" in cli(monkeypatch, capsys, *common, "--max-age-days", 30, "--delete")
    assert names(jobs) == ["labeledjob01"]
    with pytest.raises(SystemExit, match="Nothing was deleted"):
        cli(monkeypatch, capsys, "--jobs-dir", jobs, "--eval-dir", jobs / "nope", "--max-age-days", 30, "--delete")


def test_server_cleans_only_with_a_policy_and_logs_a_failure(dirs, monkeypatch, caplog):
    jobs, labels = dirs
    old = job(jobs, "oldjob000001", 90)
    for path in (old / "input.mp4", old):
        os.utime(path, (0, 0))
    monkeypatch.setattr(main, "JOBS_DIR", jobs)
    monkeypatch.setattr(main, "ROOT", labels.parent)
    monkeypatch.delenv(cleanup.MAX_AGE_ENV, raising=False)
    monkeypatch.delenv(cleanup.MAX_GB_ENV, raising=False)
    main._cleanup()
    assert names(jobs) == ["oldjob000001"]  # no policy: nothing happens
    monkeypatch.setenv(cleanup.MAX_AGE_ENV, "soon")
    with caplog.at_level("ERROR", logger="uvicorn.error"):
        main._cleanup()
    assert names(jobs) == ["oldjob000001"] and "Job cleanup failed" in caplog.text
    monkeypatch.setenv(cleanup.MAX_AGE_ENV, "30")
    with main.CLEANING:  # a scan already under way: this one leaves it to that one
        main._cleanup()
    assert names(jobs) == ["oldjob000001"]
    main._cleanup()
    assert names(jobs) == []

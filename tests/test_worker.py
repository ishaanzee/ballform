import os
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app import worker

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the analysis process needs pass_fds")


@pytest.fixture
def process(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))  # where the child finds worker_target
    process = worker.AnalysisProcess("worker_target")
    yield process
    process.stop()


def analyze(process, mode="form", progress=None, **options):
    return process.call("analyze_video", (Path("clip.mp4"), Path("out"), (.1, .2, .3, .4), None),
                        {"mode": mode, **options}, progress)


def test_the_analysis_runs_in_another_process_and_reports_progress(process):
    seen = []
    result = analyze(process, progress=lambda value, message: seen.append((value, message)), camera="moving")
    assert result["pid"] != os.getpid()
    assert (result["input"], result["output"], result["rim"]) == ("clip.mp4", "out", (.1, .2, .3, .4))
    assert result["options"] == {"camera": "moving"}
    assert seen == [(.5, "Analyzing frame 1 of 2")]
    # The same process, with its loaded models, serves the next call.
    assert analyze(process)["pid"] == result["pid"]
    assert process.call("preload_game_models", (), {})[:2] == ["pose", "yolo26s-pose"]


def test_an_analysis_error_is_raised_again_with_its_type_and_message(process):
    with pytest.raises(ValueError, match="empty or too small") as raised:
        analyze(process, "raise")
    assert "worker_target.py" in str(raised.value.__cause__)  # the child's traceback
    # An exception that cannot be sent keeps its type name and message.
    with pytest.raises(RuntimeError, match="cannot be sent as it is") as raised:
        analyze(process, "odd")
    assert type(raised.value).__name__ == "Unpicklable"
    assert analyze(process)["mode"] == "form"  # the process carries on


def test_a_crashed_analysis_process_fails_that_call_and_is_replaced(process):
    first = analyze(process)["pid"]
    with pytest.raises(worker.AnalysisProcessDied, match="exit code 7"):
        analyze(process, "crash")
    assert analyze(process)["pid"] != first


def test_stopping_ends_the_process_and_an_analysis_in_it(process):
    failure = []

    def run():
        try:
            analyze(process, "hold", progress=lambda *_: None)
        except Exception as exc:  # noqa: BLE001
            failure.append(exc)

    assert analyze(process)["pid"]
    thread = threading.Thread(target=run)
    thread.start()
    time.sleep(.2)  # the call is with the child by now
    child = process.process
    process.stop()
    thread.join(10)
    assert child.poll() is not None
    assert failure and isinstance(failure[0], worker.AnalysisProcessDied)


def test_other_threads_keep_running_while_the_analysis_holds_its_interpreter_lock(process):
    analyze(process)  # started
    gaps, done = [], threading.Event()

    def tick():
        last = time.perf_counter()
        while not done.is_set():
            time.sleep(.005)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    ticker = threading.Thread(target=tick)
    ticker.start()
    try:
        held = analyze(process, "hold")["held_s"]
    finally:
        done.set()
        ticker.join()
    # In the server's own process this thread would get no time for as long as that call took.
    assert held >= 1. and max(gaps) < held / 3


def test_the_server_sends_its_jobs_to_the_analysis_process(monkeypatch, tmp_path, process):
    monkeypatch.setattr(main, "ACCESS_TOKEN", "")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(worker, "_PROCESS", process)
    monkeypatch.delenv("BALLFORM_ANALYSIS_PROCESS", raising=False)
    client = TestClient(main.app)
    response = client.post("/api/jobs", files={"video": ("shot.mp4", b"video", "video/mp4")},
                           data={"mode": "one_on_one", "camera": "moving"})
    main.JOB_QUEUE.join()
    state = client.get(f"/api/jobs/{response.json()['job_id']}").json()
    assert state["status"] == "complete" and state["message"] == "Complete"
    assert state["result"]["pid"] != os.getpid()
    assert state["result"]["options"]["camera"] == "moving" and state["result"]["mode"] == "one_on_one"
    # A failure in the process is the job's failure, with the analyzer's error and message.
    response = client.post("/api/jobs", files={"video": ("shot.mp4", b"unreadable", "video/mp4")})
    main.JOB_QUEUE.join()
    state = client.get(f"/api/jobs/{response.json()['job_id']}").json()
    assert (state["status"], state["error"]) == ("failed", "ValueError") and "too small" in state["message"]


def test_the_switch_runs_the_analyzer_in_the_server_process(monkeypatch):
    import app.analyzer as analyzer
    monkeypatch.setenv("BALLFORM_ANALYSIS_PROCESS", "0")
    monkeypatch.setattr(analyzer, "analyze_video", lambda *args, **kwargs: {"pid": os.getpid(), "args": args})
    monkeypatch.setattr(analyzer, "preload_game_models", lambda: ["here"])
    result = worker.analyze_video(Path("clip.mp4"), Path("out"), None, None, mode="form")
    assert result["pid"] == os.getpid() and result["args"][:3] == (Path("clip.mp4"), Path("out"), None)
    assert worker.preload_game_models() == ["here"]

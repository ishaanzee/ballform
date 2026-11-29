import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ACCESS_TOKEN", "")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    client = TestClient(main.app)
    post = client.post

    def post_and_wait(*args, **kwargs):
        response = post(*args, **kwargs)
        main.JOB_QUEUE.join()  # jobs run on the analysis thread; these tests look at what it was given
        return response

    client.post = post_and_wait
    return client


@pytest.fixture
def live(monkeypatch, tmp_path):
    """A client that does not wait for the analysis thread, and jobs that run until released."""
    import threading
    monkeypatch.setattr(main, "ACCESS_TOKEN", "")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    release, order = threading.Event(), []

    def fake_analyze(input_path, *_args, **_kwargs):
        order.append(input_path.parent.name)
        assert release.wait(30)
        return {"shots": []}

    monkeypatch.setattr(main, "analyze_video", fake_analyze)
    client = TestClient(main.app)
    client.release, client.order = release, order
    yield client
    release.set()
    main.JOB_QUEUE.join()


def submit(client) -> str:
    response = client.post("/api/jobs", files={"video": ("shot.mp4", b"video", "video/mp4")})
    assert response.status_code == 202
    return response.json()["job_id"]


def wait_for(condition, seconds=10):
    import time
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(.01)


def test_jobs_run_one_at_a_time_in_submission_order_and_report_their_place(live):
    jobs = [submit(live) for _ in range(3)]
    wait_for(lambda: live.get(f"/api/jobs/{jobs[0]}").json()["status"] == "running")
    states = [live.get(f"/api/jobs/{job}").json() for job in jobs]
    assert [state["status"] for state in states] == ["running", "queued", "queued"]
    assert [state["queue_position"] for state in states] == [0, 1, 2]
    assert "1 analysis ahead" in states[1]["message"] and "2 analyses ahead" in states[2]["message"]
    assert live.order == jobs[:1]  # the others have not started
    live.release.set()
    wait_for(lambda: all(live.get(f"/api/jobs/{job}").json()["status"] == "complete" for job in jobs))
    assert live.order == jobs
    assert live.get(f"/api/jobs/{jobs[2]}").json()["queue_position"] == 0


def test_requests_are_answered_while_jobs_run_and_wait(live):
    import threading
    import time
    # More waiting jobs than the request threadpool has threads (40): before, each held one.
    jobs = [submit(live) for _ in range(45)]
    wait_for(lambda: live.order == jobs[:1])
    (main.JOBS_DIR / jobs[0] / "annotated.mp4").write_bytes(b"video")
    names = {thread.name for thread in threading.enumerate()}
    assert sum(name == "ballform-analysis" for name in names) <= 1
    started = time.monotonic()
    for _ in range(20):
        assert live.get(f"/api/jobs/{jobs[-1]}").json()["queue_position"] == 44
        assert live.get(f"/api/jobs/{jobs[0]}/video").content == b"video"
    assert time.monotonic() - started < 5


def test_cleaning_up_job_folders_does_not_hold_up_the_next_analysis(live, monkeypatch):
    import threading
    cleaning, finish = threading.Event(), threading.Event()
    monkeypatch.setattr(main, "_cleanup", lambda: (cleaning.set(), finish.wait(30)))
    live.release.set()
    first, second = submit(live), submit(live)
    try:
        wait_for(lambda: live.get(f"/api/jobs/{second}").json()["status"] == "complete")
        assert cleaning.is_set()  # the scan after the first job is still going
    finally:
        finish.set()


def test_a_job_that_raises_outside_the_analysis_does_not_stop_the_queue(live, monkeypatch, caplog):
    real_run = main._run
    monkeypatch.setattr(main, "_run", lambda job_id, *args, **kwargs: (
        real_run(job_id, *args, **kwargs) if live.order else (live.order.append(job_id), 1 / 0)))
    live.release.set()
    with caplog.at_level("ERROR", logger="uvicorn.error"):
        first, second = submit(live), submit(live)
        wait_for(lambda: live.get(f"/api/jobs/{second}").json()["status"] == "complete")
    assert live.get(f"/api/jobs/{first}").json()["error"] == "ZeroDivisionError"
    assert any(first in record.getMessage() and record.exc_info for record in caplog.records)


def test_after_a_restart_an_unfinished_job_is_reported_as_interrupted(live):
    running, queued = submit(live), submit(live)
    wait_for(lambda: live.order == [running])
    # A restart loses the in-memory state; the job folders are all that is left.
    saved = dict(main.STATE)
    main.STATE.clear()
    try:
        for job in (running, queued):
            state = live.get(f"/api/jobs/{job}").json()
            assert state["status"] == "failed" and state["error"] == "Interrupted"
            assert "restarted" in state["message"]
        assert live.get("/api/jobs/neveruploaded").status_code == 404
    finally:
        main.STATE.update(saved)


def test_an_analysis_cut_off_by_shutdown_is_interrupted_not_a_saved_failure(client, monkeypatch, tmp_path):
    import threading
    stopping = threading.Event()
    monkeypatch.setattr(main, "STOPPING", stopping)

    def killed_by_shutdown(*_args, **_kwargs):
        stopping.set()
        raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(main, "analyze_video", killed_by_shutdown)
    cut_off, never_started = submit(client), submit(client)
    assert not (tmp_path / cut_off / main.ERROR_FILE).exists()
    main.STATE.pop(cut_off)
    main.STATE.pop(never_started)
    for job in (cut_off, never_started):
        state = client.get(f"/api/jobs/{job}").json()
        assert state["status"] == "failed" and state["error"] == "Interrupted" and "restarted" in state["message"]
    assert not main.WAITING


def test_after_a_restart_finished_and_failed_jobs_keep_their_outcome(client, monkeypatch, tmp_path):
    def broken_analyze(*_args, **_kwargs):
        raise ValueError("no frames in this video")

    monkeypatch.setattr(main, "analyze_video", broken_analyze)
    failed = submit(client)
    assert client.get(f"/api/jobs/{failed}").json()["status"] == "failed"
    (tmp_path / "donejob").mkdir()
    (tmp_path / "donejob" / "result.json").write_text(json.dumps({"shots": []}))
    main.STATE.pop(failed)
    state = client.get(f"/api/jobs/{failed}").json()
    assert (state["status"], state["error"], state["message"]) == ("failed", "ValueError", "no frames in this video")
    assert client.get("/api/jobs/donejob").json() == {"status": "complete", "progress": 1, "result": {"shots": []}}


def test_upload_forwards_game_options(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video", "video/mp4")},
                           data={"mode": "one_on_one", "handedness": "left"})
    assert response.status_code == 202
    assert calls[0][0][3:] == ("one_on_one", "left", "courtside", None)
    assert calls[0][0][1].read_bytes() == b"video"
    assert calls[0][1]["pose_model"] == "yolo26s-pose"


def test_existing_upload_defaults_to_form(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    response = client.post("/api/jobs", files={"video": ("shot.mp4", b"video")})
    assert response.status_code == 202
    assert calls[0][0][3:] == ("form", "right", "courtside", None)


def test_upload_forwards_elevated_court(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    court = [[0, 0], [1, 0], [1, 1], [0, 1]]
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")},
                           data={"mode": "one_on_one", "camera": "elevated", "court": json.dumps(court)})
    assert response.status_code == 202
    assert calls[0][0][5:] == ("elevated", court)


@pytest.mark.parametrize("camera", ["auto", "broadcast"])
def test_removed_camera_profiles_are_rejected_with_the_replacement(client, camera):
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")},
                           data={"mode": "one_on_one", "camera": camera})
    assert response.status_code == 422
    assert "use moving" in response.json()["detail"]


def test_upload_accepts_moving_camera_profile(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")},
                           data={"mode": "one_on_one", "camera": "moving",
                                 "rim": json.dumps([.7, .2, .1, .05])})
    assert response.status_code == 202
    assert calls[0][0][5] == "moving"


def test_moving_camera_no_longer_requires_a_marked_rim(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")},
                           data={"mode": "one_on_one", "camera": "moving"})
    assert response.status_code == 202
    assert calls[0][0][2] is None  # the rim is detected during analysis


def test_upload_accepts_rim_frame(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")},
                           data={"mode": "one_on_one", "camera": "moving",
                                 "rim": json.dumps([.7, .2, .1, .05]), "rim_frame": "120"})
    assert response.status_code == 202
    assert calls[0][1]["rim_frame"] == 120


def test_upload_forwards_selected_pose_model(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")},
                           data={"mode": "one_on_one", "camera": "moving",
                                 "rim": json.dumps([.7, .2, .1, .05]),
                                 "pose_model": "yolo26m-pose"})
    assert response.status_code == 202
    assert response.json()["pose_model_requested"] == "yolo26m-pose"
    assert calls[0][1]["pose_model"] == "yolo26m-pose"


def test_run_reports_the_pose_checkpoint_loaded_by_analyzer(monkeypatch, tmp_path):
    job_id = "modelroutecheck"
    main.STATE.pop(job_id, None)

    def fake_analyze(_input, _output, _rim, progress, **kwargs):
        assert kwargs["pose_model"] == "yolo26s-pose"
        progress(.04, "Pose model loaded: yolo26s-pose.pt")
        return {"vision": {"pose_model": "yolo26s-pose.pt"}}

    monkeypatch.setattr(main, "analyze_video", fake_analyze)
    main._run(job_id, tmp_path / "clip.mp4", None, mode="one_on_one", pose_model="yolo26s-pose")
    assert main.STATE[job_id]["pose_model_loaded"] == "yolo26s-pose.pt"
    assert main.STATE[job_id]["result"]["vision"]["pose_model"] == "yolo26s-pose.pt"
    main.STATE.pop(job_id, None)


def test_app_page_and_assets_disable_stale_caching(client):
    assert client.get("/").headers["cache-control"] == "no-store"
    assert client.get("/assets/app.js?v=game-models-shooter-overlay-2").headers["cache-control"] == "no-store"


@pytest.mark.parametrize("data", [
    {"mode": "invalid"}, {"handedness": "either"},
    {"camera": "unknown"}, {"pose_model": "unknown"}, {"pose_model": "yolo11m-pose"},
    {"court": "oops"}, {"court": "[1,2,3]"},
    {"court": "[[0,0],[1,1],[0,1],[1,0]]"},
    {"rim": json.dumps([float("nan"), .2, .1, .1])},
    {"rim": json.dumps([.95, .2, .2, .1])},
])
def test_invalid_options_rejected_before_job_creation(client, data):
    response = client.post("/api/jobs", files={"video": ("shot.mp4", b"video")}, data=data)
    assert response.status_code == 422
    assert not list(main.JOBS_DIR.iterdir())


LANDMARKS = {"standard": "nba", "time_s": 1.5, "points": [
    {"id": "lane_base_left", "image": [.1, .7]}, {"id": "lane_base_right", "image": [.2, .5]},
    {"id": "ft_left", "image": [.45, .72]}, {"id": "ft_right", "image": [.5, .55]}]}


def test_upload_forwards_court_landmarks(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")},
                           data={"mode": "one_on_one", "camera": "moving", "court_landmarks": json.dumps(LANDMARKS)})
    assert response.status_code == 202
    assert calls[0][1]["court_landmarks"] == LANDMARKS


@pytest.mark.parametrize("data, message", [
    ({"court_landmarks": "{"}, "JSON"),
    ({"court_landmarks": json.dumps({**LANDMARKS, "points": LANDMARKS["points"][:3]})}, "at least 4"),
    ({"court_landmarks": json.dumps({**LANDMARKS, "standard": "wnba"})}, "standard"),
    ({"court_landmarks": json.dumps(LANDMARKS), "mode": "form"}, "game analysis"),
])
def test_invalid_court_landmarks_are_rejected_with_a_reason(client, data, message):
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")},
                           data={"mode": "one_on_one", **data})
    assert response.status_code == 422 and message in response.json()["detail"]
    assert not list(main.JOBS_DIR.iterdir())


def test_run_saves_the_analysis_settings_for_reruns(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "analyze_video", lambda *args, **kwargs: {})
    (tmp_path / "job").mkdir()
    main._run("job", tmp_path / "job" / "input.mp4", (.1, .1, .2, .2), "one_on_one", "left", "moving",
              rim_frame=12, court_landmarks=LANDMARKS)
    saved = json.loads((tmp_path / "job" / "settings.json").read_text())
    assert saved["mode"] == "one_on_one" and saved["camera"] == "moving" and saved["rim_frame"] == 12
    assert saved["rim"] == [.1, .1, .2, .2] and saved["court_landmarks"] == LANDMARKS


@pytest.mark.parametrize("data, auto", [
    ({"camera": "moving"}, True),                                             # default on for broadcast
    ({"camera": "courtside"}, False),                                         # off for fixed cameras...
    ({"camera": "elevated", "court_auto": "1"}, True),                        # ...unless asked for
    ({"camera": "moving", "court_auto": "0"}, False),
    ({"camera": "moving", "court_landmarks": json.dumps(LANDMARKS)}, False),  # marked landmarks win
])
def test_upload_chooses_whole_clip_court_calibration(client, monkeypatch, data, auto):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")},
                           data={"mode": "one_on_one", "court_standard": "fiba", **data})
    assert response.status_code == 202
    assert calls[0][1]["auto_court"] is auto and calls[0][1]["court_standard"] == "fiba"


@pytest.mark.parametrize("data, message", [
    ({"mode": "form", "court_auto": "1"}, "game analysis"),
    ({"mode": "one_on_one", "court_auto": "yes"}, "court_auto"),
    ({"mode": "one_on_one", "court_standard": "wnba"}, "standard"),
])
def test_invalid_whole_clip_options_are_rejected(client, data, message):
    response = client.post("/api/jobs", files={"video": ("game.mp4", b"video")}, data=data)
    assert response.status_code == 422 and message in response.json()["detail"]
    assert not list(main.JOBS_DIR.iterdir())


def test_run_saves_landmarks_found_from_the_whole_clip(client, monkeypatch, tmp_path):
    found = {**LANDMARKS, "time_s": None, "frame": 30, "source": "auto, whole clip"}
    seen = {}

    def fake_analyze(*args, **kwargs):
        seen.update(kwargs)
        return {"court_auto_calibration": {"status": "accepted", "court_landmarks": found}}

    monkeypatch.setattr(main, "analyze_video", fake_analyze)
    (tmp_path / "job").mkdir()
    main._run("job", tmp_path / "job" / "input.mp4", None, "one_on_one", "right", "moving", auto_court=True)
    assert seen["auto_court"] is True and seen["court_landmarks"] is None
    saved = json.loads((tmp_path / "job" / "settings.json").read_text())
    # Stored as the job's landmarks, as if sent from the page, so a rerun uses the same calibration.
    assert saved["court_auto"] is True and saved["court_landmarks"] == found
    main.STATE.pop("job", None)


def test_court_detect_proposes_landmarks_for_a_frame(client):
    from app.court import parse_landmarks
    from tests_support_court import render_court, synthetic_camera
    court_to_image = synthetic_camera(focal=2600.)[2] @ np.diag([-1., 1., 1.])  # diagram handedness
    _, png = cv2.imencode(".png", render_court(court_to_image, seed=3))
    response = client.post("/api/court/detect", files={"frame": ("frame.png", png.tobytes(), "image/png")},
                           data={"standard": "nba"})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] and body["standard"] == "nba" and len(body["points"]) >= 5
    # What the page gets back is what it sends with the analysis, and nothing was stored.
    parsed = parse_landmarks({"standard": "nba", "time_s": 1.5, "source": "auto", "points": body["points"]})
    assert parsed["source"] == "auto"
    assert not list(main.JOBS_DIR.iterdir())


def test_court_detect_rejects_bad_input(client):
    assert client.post("/api/court/detect", files={"frame": ("f.png", b"not an image")}).status_code == 422
    assert client.post("/api/court/detect", files={"frame": ("f.png", b"x")},
                       data={"standard": "wnba"}).status_code == 422


def test_court_detect_explains_a_frame_without_a_court(client):
    _, png = cv2.imencode(".png", np.full((360, 640, 3), 90, np.uint8))
    body = client.post("/api/court/detect", files={"frame": ("f.png", png.tobytes())}).json()
    assert body["ok"] is False and body["reason"] and body["points"] == []


def test_run_logs_the_traceback_when_analysis_fails(monkeypatch, tmp_path, caplog):
    job_id = "failurelogcheck"
    main.STATE.pop(job_id, None)

    def broken_analyze(*_args, **_kwargs):
        raise IndexError

    monkeypatch.setattr(main, "analyze_video", broken_analyze)
    with caplog.at_level("ERROR", logger="uvicorn.error"):
        main._run(job_id, tmp_path / "clip.mp4", None)
    assert main.STATE[job_id]["status"] == "failed"
    assert main.STATE[job_id]["message"] == "IndexError"  # not blank for a message-less exception
    record = next(r for r in caplog.records if job_id in r.getMessage())
    assert record.exc_info and record.exc_info[0] is IndexError
    main.STATE.pop(job_id, None)


def test_upload_accepts_form_match_mode_and_rejects_unknown_modes(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    response = client.post("/api/jobs", files={"video": ("ft.mp4", b"video", "video/mp4")},
                           data={"mode": "form_match", "handedness": "left"})
    assert response.status_code == 202
    assert calls[0][0][3:5] == ("form_match", "left")
    assert response.json()["pose_model_requested"] is None
    assert client.post("/api/jobs", files={"video": ("ft.mp4", b"video", "video/mp4")},
                       data={"mode": "player_match"}).status_code == 422


def multipart(parts, boundary="ballformtestboundary"):
    """A multipart body from (name, filename or None, bytes) parts, in the order given."""
    body = b""
    for name, filename, content in parts:
        file = f'; filename="{filename}"' if filename is not None else ""
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"{file}\r\n\r\n'.encode() + content + b"\r\n"
    return body + f"--{boundary}--\r\n".encode(), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def test_the_video_is_written_straight_into_its_job_folder(client, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append((args, kwargs)))
    video = bytes(range(256)) * 3000 + b"\r\n--not the boundary\r\n" + b"tail"  # 768 KB with a decoy inside
    # Options after the file, as a page may send them; an empty option and an unknown one.
    body, headers = multipart([("mode", None, b"one_on_one"), ("video", "Clip.MOV", video),
                               ("camera", None, b"moving"), ("handedness", None, b""), ("extra", None, b"1"),
                               ("thumbnail", "t.png", b"png")])
    response = client.post("/api/jobs", content=body, headers=headers)
    assert response.status_code == 202
    job = main.JOBS_DIR / response.json()["job_id"]
    assert [path.name for path in job.iterdir()] == ["input.mov"] and (job / "input.mov").read_bytes() == video
    assert calls[0][0][1:6] == (job / "input.mov", None, "one_on_one", "right", "moving")
    assert calls[0][1]["auto_court"] is True


def test_an_upload_that_is_refused_leaves_nothing_behind(client, monkeypatch):
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(main, "MAX_BYTES", 1000)
    too_large = client.post("/api/jobs", files={"video": ("shot.mp4", b"x" * 5000)}, data={"mode": "form"})
    assert too_large.status_code == 413 and "750 MB" in too_large.json()["detail"]
    wrong_type = client.post("/api/jobs", files={"video": ("shot.txt", b"video")})
    assert wrong_type.status_code == 415
    late_option, headers = multipart([("video", "shot.mp4", b"video"), ("mode", None, b"invalid")])
    assert client.post("/api/jobs", content=late_option, headers=headers).status_code == 422
    assert not list(main.JOBS_DIR.iterdir())
    # No video at all is answered as a missing field, whatever else was sent.
    for response in (client.post("/api/jobs", data={"mode": "form"}),
                     client.post("/api/jobs", content=b"{}", headers={"Content-Type": "application/json"}),
                     client.post("/api/jobs", content=multipart([("video", None, b"text")])[0], headers=headers)):
        assert response.status_code == 422 and response.json()["detail"][0]["loc"] == ["body", "video"]
    broken = client.post("/api/jobs", content=b"--ballformtestboundary\r\nnot a header\r\n\r\n", headers=headers)
    assert broken.status_code == 400
    assert not list(main.JOBS_DIR.iterdir())

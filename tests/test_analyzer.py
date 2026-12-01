import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

import app.analyzer as analyzer
from app.analyzer import (_render_review_video, _retrack_since_cut, _review_highlight, _sampled_frames,
                          _shooter_intervals, _wait_summary)
from app.models import PoseFrame, ShotResult
from app.tracking import HandlerDecision, PoseTracker


def test_shooter_overlay_runs_from_release_through_rim_event():
    shot = ShotResult(
        number=1, start_s=1.5, release_s=2.0, end_s=3.5, outcome="made",
        outcome_confidence=.8, evidence=[], metrics={}, outcome_frame=82,
        game={"release_frame": 60, "players": {"shooter_track_id": 7}},
    )

    assert _shooter_intervals([shot], 30.0) == [(60, 82, 7)]


def test_shooter_overlay_falls_back_to_detected_arc_end():
    shot = ShotResult(
        number=1, start_s=1.5, release_s=2.0, end_s=3.5, outcome="unknown",
        outcome_confidence=.2, evidence=[], metrics={},
        game={"release_frame": 60, "players": {"shooter_track_id": 7}},
    )

    assert _shooter_intervals([shot], 30.0) == [(60, 105, 7)]


def test_shooter_highlight_takes_priority_over_inferred_handler():
    frame = {"handler": HandlerDecision(3, "held")}
    intervals = [(60, 82, 7)]
    assert _review_highlight(59, frame, intervals) == (3, "P3 BALL?")
    assert _review_highlight(60, frame, intervals) == (7, "P7 SHOOTER")
    assert _review_highlight(82, frame, intervals) == (7, "P7 SHOOTER")
    assert _review_highlight(83, frame, intervals) == (3, "P3 BALL?")


def test_frame_prefetch_preserves_source_order_and_stride():
    class Capture:
        def __init__(self):
            self.index = 0

        def read(self):
            if self.index == 6:
                return False, None
            frame = self.index
            self.index += 1
            return True, frame

    class Detector:
        def detect(self, frame):
            return [frame * 10]

    capture = Capture()
    waits = {}
    with ThreadPoolExecutor(max_workers=1) as executor:
        frames = _sampled_frames(capture, 2, Detector(), executor, waits)
        first = next(frames)
        assert first[:3] == (0, 0, [0])
        assert capture.index == 3  # Only one analyzed frame is buffered ahead.
        rest = list(frames)
    assert [(frame_no, frame, objects) for frame_no, frame, objects, _ in rest] == [
        (2, 2, [20]), (4, 4, [40])]
    assert all(seconds >= 0 for _, _, _, seconds in [first, *rest])
    assert set(waits) == {0, 2, 4}
    assert all(seconds >= 0 for seconds in waits.values())


def test_frames_since_a_late_confirmed_cut_get_fresh_identities():
    def player(frame):
        return PoseFrame(frame, frame / 30, {"left_shoulder": (.47, .35, .95), "right_shoulder": (.53, .35, .95),
                                             "left_hip": (.475, .60, .95), "right_hip": (.525, .60, .95)})

    tracker = PoseTracker(1., max_gap_frames=10)
    frames = [{"frame": frame, "players": [player(frame)]} for frame in (0, 2, 4)]
    for entry in frames:
        tracker.update(entry["players"])
    before = frames[0]["players"][0].track_id
    assert {entry["players"][0].track_id for entry in frames} == {before}
    # A cut at frame 2 confirmed two sampled frames late (after a brightening that was not a flash).
    _retrack_since_cut(frames, 2, tracker)
    after = frames[1]["players"][0].track_id
    assert frames[0]["players"][0].track_id == before
    assert after != before and frames[2]["players"][0].track_id == after


def test_pipeline_wait_summary_reports_blocked_time_and_tail():
    assert _wait_summary([])["frames"] == 0
    summary = _wait_summary([0, .002, .004, .010])
    assert summary["frames"] == 4
    assert summary["blocked_frames_over_1ms"] == 3
    assert summary["total_seconds"] == .016
    assert summary["median_ms"] == 3.0
    assert summary["max_ms"] == 10.0


def test_serial_frame_reader_does_not_run_detector():
    class Capture:
        def __init__(self):
            self.frames = iter([0, 1, 2, 3])

        def read(self):
            frame = next(self.frames, None)
            return (frame is not None, frame)

    assert list(_sampled_frames(Capture(), 2)) == [(0, 0, None, 0.0), (2, 2, None, 0.0)]


def test_shared_model_loads_once_and_does_not_cache_failures(monkeypatch):
    import pytest
    import app.analyzer as analyzer
    monkeypatch.setattr(analyzer, "_MODELS", {})
    calls = []
    loaded = []
    assert analyzer._shared_model(("pose", "a"), lambda: calls.append(1) or "model", loaded) == "model"
    assert analyzer._shared_model(("pose", "a"), lambda: calls.append(1) or "other", loaded) == "model"
    assert calls == [1] and loaded == ["pose"]

    def broken():
        raise RuntimeError("load failed")
    with pytest.raises(RuntimeError):
        analyzer._shared_model(("ball", "b"), broken)
    assert analyzer._shared_model(("ball", "b"), lambda: "retry") == "retry"


def test_model_checksum_is_skipped_until_file_changes(monkeypatch, tmp_path):
    import hashlib
    import os
    import app.analyzer as analyzer
    monkeypatch.setattr(analyzer, "_VERIFIED_MODELS", {})
    model = tmp_path / "model.onnx"
    model.write_bytes(b"a" * 1_000_001)
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    hashes = []
    real = hashlib.file_digest
    monkeypatch.setattr(analyzer.hashlib, "file_digest", lambda *a: hashes.append(1) or real(*a))
    analyzer._ensure_model(model, "unused", digest)
    analyzer._ensure_model(model, "unused", digest)
    assert len(hashes) == 1
    stat = model.stat()
    os.utime(model, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    analyzer._ensure_model(model, "unused", digest)
    assert len(hashes) == 2


def test_model_download_uses_timeout_and_rejects_truncated_file(monkeypatch, tmp_path):
    import io
    import app.analyzer as analyzer

    class Response(io.BytesIO):
        def __init__(self, body, length):
            super().__init__(body)
            self.headers = {"Content-Length": str(length)}

    calls = []
    body = b"a" * 1_000_001
    def fake_urlopen(url, timeout=None):
        calls.append(timeout)
        return Response(body, length)
    monkeypatch.setattr(analyzer.urllib.request, "urlopen", fake_urlopen)
    model = tmp_path / "model.pt"
    length = len(body) + 10
    with pytest.raises(ValueError):
        analyzer._ensure_model(model, "http://example/model.pt")
    assert not model.exists()
    length = len(body)
    assert analyzer._ensure_model(model, "http://example/model.pt") == model
    assert model.read_bytes() == body
    assert calls == [60, 60]


def test_court_polygon_only_applies_to_fixed_game_cameras():
    from app.analyzer import _applied_court
    court = [[0, 0], [1, 0], [1, 1]]
    for profile in ("elevated", "courtside"):
        assert _applied_court(court, "one_on_one", profile) == (court, None)
    for profile in ("moving",):
        applied, reason = _applied_court(court, "one_on_one", profile)
        assert applied is None and profile in reason
    assert _applied_court(None, "one_on_one", "moving") == (None, None)


def test_whole_clip_calibration_is_fitted_or_explained():
    from app.analyzer import _clip_court

    class Finished:
        def __init__(self, picked):
            self.picked = picked

        def finish(self):
            return self.picked

    points = [{"id": "lane_base_left", "image": [.1, .7]}, {"id": "lane_base_right", "image": [.2, .5]},
              {"id": "ft_left", "image": [.45, .72]}, {"id": "ft_right", "image": [.5, .55]}]
    check = {"frames_tried": 12, "frames_proposed": 10, "frames_agreeing": 9, "seconds": 20.5}
    found = {"standard": "nba", "frame": 30, "points": points, "source": "auto, whole clip"}
    court_auto, landmarks, calibration = _clip_court(Finished({"court_landmarks": found, "check": check}), 1920, 1080)
    assert court_auto["status"] == "accepted" and court_auto["frames_agreeing"] == 9
    assert court_auto["court_landmarks"] == found and landmarks["frame"] == 30
    assert calibration.summary()["landmark_source"] == "auto, whole clip"
    rejected = {"rejected": "only 2 of 6 proposed frames agree on the camera position (12 frames tried)",
                "check": check}
    court_auto, landmarks, calibration = _clip_court(Finished(rejected), 1920, 1080)
    assert court_auto["status"] == "rejected" and "only 2 of 6" in court_auto["reason"]
    assert landmarks is None and calibration is None


def _review_clip(tmp_path, frames=6, step=40):
    """A clip whose frame n is filled with gray level step * n."""
    source = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for index in range(frames):
        writer.write(np.full((48, 64, 3), step * index, dtype=np.uint8))
    writer.release()
    return source


def _render(source, destination, stride=2, frames=3):
    player_frames = [{"frame": stride * index, "players": [], "handler": None, "ball": None, "drawn_poses": []}
                     for index in range(frames)]
    return _render_review_video(source, destination, stride, [], player_frames, 30 / stride, 30, None)


def _frame_count(path):
    capture = cv2.VideoCapture(str(path))
    count = 0
    while capture.read()[0]:
        count += 1
    capture.release()
    return count


def test_review_frames_reach_the_encoder_in_order_and_only_the_analyzed_ones(tmp_path, monkeypatch):
    written = []

    class Sink:
        def __init__(self, *_args):
            pass

        def write(self, frame):
            written.append(int(frame[0, 0, 0]))

        def close(self):
            written.append("closed")

        abort = close

    monkeypatch.setattr(analyzer.shutil, "which", lambda name: None)
    monkeypatch.setattr(analyzer, "_OpenCVSink", Sink)
    source = _review_clip(tmp_path, frames=40, step=6)
    assert _render(source, tmp_path / "annotated.mp4", stride=3, frames=12) == "mp4v"
    # Source frames 0, 3, ... 33, drawn and written in order. The codec moves a gray level by a
    # few steps, less than half the 18 between one analyzed frame and the next.
    assert written[-1] == "closed" and len(written) == 13
    assert all(abs(level - 18 * index) < 9 for index, level in enumerate(written[:-1])), written
    # A video shorter than the analysis expected ends the review video there.
    written.clear()
    assert _render(source, tmp_path / "annotated.mp4", stride=3, frames=30) == "mp4v"
    assert len(written) == 15


def test_a_failure_while_drawing_or_encoding_reaches_the_caller(tmp_path, monkeypatch):
    class Sink:
        def __init__(self, *_args):
            self.frames = 0

        def write(self, _frame):
            self.frames += 1
            if self.frames == 2:
                raise ValueError("encoder lost")

        def close(self):
            pass

        abort = close

    monkeypatch.setattr(analyzer.shutil, "which", lambda name: None)
    monkeypatch.setattr(analyzer, "_OpenCVSink", Sink)
    with pytest.raises(ValueError, match="encoder lost"):
        _render(_review_clip(tmp_path, frames=30, step=8), tmp_path / "annotated.mp4", stride=1, frames=30)
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("ballform-review")]

    def broken_frames(*_args):
        yield 0, np.zeros((48, 64, 3), np.uint8)
        raise OSError("decoder lost")

    monkeypatch.setattr(analyzer, "_review_frames", broken_frames)
    with pytest.raises(OSError, match="decoder lost"):
        _render(_review_clip(tmp_path), tmp_path / "annotated.mp4")
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("ballform-review")]


def test_review_video_falls_back_when_an_encoder_fails(tmp_path, monkeypatch):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    monkeypatch.setattr(analyzer, "FFMPEG_ENCODERS", {"broken": ["-c:v", "no_such_encoder"],
                                                      "libx264": analyzer.FFMPEG_ENCODERS["libx264"]})
    destination = tmp_path / "annotated.mp4"
    assert _render(_review_clip(tmp_path), destination) == "libx264"
    assert _frame_count(destination) == 3


def test_review_video_uses_opencv_without_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(analyzer.shutil, "which", lambda name: None)
    destination = tmp_path / "annotated.mp4"
    assert _render(_review_clip(tmp_path), destination) == "mp4v"
    assert _frame_count(destination) == 3


def test_a_failed_gpu_check_is_logged_and_falls_back_to_the_cpu(monkeypatch, caplog):
    import torch

    def broken():
        raise RuntimeError("Metal is unavailable")

    monkeypatch.setattr(torch.backends.mps, "is_available", broken)
    with caplog.at_level("WARNING"):
        assert analyzer._device() == "cpu"
    record = next(r for r in caplog.records if "CPU" in r.getMessage())
    assert record.exc_info and "Metal is unavailable" in str(record.exc_info[1])


def test_form_mode_shooter_is_the_tallest_player_not_the_first_person_seen():
    from app.analyzer import _lead_player
    # HAz: the pose model, reading one person, followed a rebounder under the basket for the
    # whole clip; the shooter, nearer the camera, was never measured.
    shooter, rebounder = (.10, .30, .25, .90), (.65, .40, .72, .65)
    objects = [(4, .9, rebounder), (5, .8, shooter), (1, .9, (.5, .1, .52, .13)), (10, .9, (.6, .2, .65, .22))]
    assert _lead_player(objects, None) == shooter
    assert _lead_player(objects, rebounder) == shooter
    assert _lead_player([(4, .2, shooter)], None) is None  # too faint to be a player
    # Two people of similar size do not swap from frame to frame: the current one is kept.
    partner = (.50, .25, .65, .90)
    assert _lead_player([(4, .9, partner), (4, .9, shooter)], shooter) == shooter
    assert _lead_player([(4, .9, partner), (4, .9, shooter)], None) == partner


def test_pose_window_surrounds_the_shooter_and_stays_put():
    from app.analyzer import _pose_window
    window = _pose_window((.40, .30, .50, .80), None, 1000, 1000)
    assert window == pytest.approx((365, 125, 535, 975), abs=1)
    # A twitch of the box keeps the window; walking out of it moves it; the frame bounds it.
    assert _pose_window((.41, .31, .51, .80), window, 1000, 1000) == window
    assert _pose_window((.60, .30, .70, .80), window, 1000, 1000) == pytest.approx((565, 125, 735, 975), abs=1)
    assert _pose_window((.0, .0, .2, 1.), None, 1000, 1000) == pytest.approx((0, 0, 270, 1000), abs=1)
    # A much smaller player in the old window (the shooter walked away) gets a window of their own.
    assert _pose_window((.42, .40, .46, .60), window, 1000, 1000) != window


def _fixed_model(monkeypatch, tmp_path, present=True):
    """A models folder of its own, with or without the fixed-camera detector file."""
    monkeypatch.setattr(analyzer, "ROOT", tmp_path)
    for name in ("BALLFORM_FIXED_BALL_MODEL", "BALLFORM_BALL_MODEL"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "models" / analyzer.FIXED_MODEL_FILENAME
    path.parent.mkdir(exist_ok=True)
    if present:
        path.write_bytes(b"fixed-camera weights")
    return path


def _fixed_download(monkeypatch, body=b"published weights " * 60_000, fail=None):
    """The published file served by a fake urlopen, pinned to its own hash; the URLs asked for."""
    import hashlib
    import io

    class Response(io.BytesIO):
        headers = {"Content-Length": str(len(body))}

    asked = []

    def urlopen(url, timeout=None):
        asked.append(url)
        if fail:
            raise fail
        return Response(body)

    monkeypatch.setattr(analyzer.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(analyzer, "FIXED_MODEL_SHA256", hashlib.sha256(body).hexdigest())
    return asked, body


def test_fixed_camera_detector_is_chosen_by_profile_mode_file_and_switch(monkeypatch, tmp_path):
    choose = analyzer._job_detector_path
    path = _fixed_model(monkeypatch, tmp_path)
    asked, _ = _fixed_download(monkeypatch)
    assert choose("one_on_one", "courtside") == choose("one_on_one", "elevated") == (path, None)
    assert choose("one_on_one", "moving") == (None, None)
    # The form modes run on the courtside profile but were not scored with it.
    assert choose("form", "courtside") == choose("form_match", "courtside") == (None, None)
    monkeypatch.setenv("BALLFORM_FIXED_BALL_MODEL", "0")
    assert choose("one_on_one", "courtside") == choose("one_on_one", "elevated") == (None, None)
    monkeypatch.setenv("BALLFORM_FIXED_BALL_MODEL", "1")
    assert choose("one_on_one", "courtside") == (path, None)
    # A folder of that name is not a model, and is not replaced by a download.
    path.unlink()
    path.mkdir()
    assert choose("one_on_one", "courtside") == (None, f"{path.name} is not a file")
    assert asked == []


def test_a_present_fixed_camera_detector_is_used_without_a_download(monkeypatch, tmp_path):
    path = _fixed_model(monkeypatch, tmp_path, present=False)
    asked, body = _fixed_download(monkeypatch)
    # The published file: its hash is the pin.
    path.write_bytes(body)
    assert analyzer._job_detector_path("one_on_one", "courtside") == (path, None)
    assert analyzer._model_sha256(path) == analyzer.FIXED_MODEL_SHA256
    # Another file at that path (a newer retrain) is used as it is, not replaced.
    path.write_bytes(b"a newer retrain")
    assert analyzer._job_detector_path("one_on_one", "elevated") == (path, None)
    assert path.read_bytes() == b"a newer retrain" and asked == []


def test_an_absent_fixed_camera_detector_is_downloaded_by_a_fixed_camera_game_only(monkeypatch, tmp_path):
    path = _fixed_model(monkeypatch, tmp_path, present=False)
    asked, body = _fixed_download(monkeypatch)
    choose = analyzer._job_detector_path
    # Broadcast footage, the form modes, the switch and the override never fetch it.
    assert choose("one_on_one", "moving") == choose("form", "courtside") == choose("form_match", "elevated") == (None, None)
    monkeypatch.setenv("BALLFORM_FIXED_BALL_MODEL", "0")
    assert choose("one_on_one", "courtside") == (None, None)
    monkeypatch.delenv("BALLFORM_FIXED_BALL_MODEL")
    monkeypatch.setenv("BALLFORM_BALL_MODEL", str(tmp_path / "other.onnx"))
    assert choose("one_on_one", "courtside") == (None, None)
    monkeypatch.delenv("BALLFORM_BALL_MODEL")
    assert asked == [] and not path.exists()
    assert choose("one_on_one", "courtside") == (path, None)
    assert asked == [analyzer.FIXED_MODEL_URL] and path.read_bytes() == body
    # The next job finds the file.
    assert choose("one_on_one", "elevated") == (path, None) and len(asked) == 1


def test_a_failed_fixed_camera_detector_download_leaves_the_shipped_detector(monkeypatch, tmp_path):
    path = _fixed_model(monkeypatch, tmp_path, present=False)
    _fixed_download(monkeypatch, fail=OSError("no route to host"))
    chosen, reason = analyzer._job_detector_path("one_on_one", "courtside")
    assert chosen is None and reason == "Fixed-camera detector download failed: OSError: no route to host"
    # A download that is not the pinned file is refused and nothing is left behind.
    _fixed_download(monkeypatch)
    monkeypatch.setattr(analyzer, "FIXED_MODEL_SHA256", "0" * 64)
    chosen, reason = analyzer._job_detector_path("one_on_one", "courtside")
    assert chosen is None and "failed validation" in reason
    assert list(path.parent.iterdir()) == []


def test_a_model_download_follows_a_link_to_a_missing_file(monkeypatch, tmp_path):
    shared = tmp_path / "shared" / analyzer.FIXED_MODEL_FILENAME
    shared.parent.mkdir()
    link = _fixed_model(monkeypatch, tmp_path, present=False)
    link.symlink_to(shared)
    _, body = _fixed_download(monkeypatch)
    assert analyzer._job_detector_path("one_on_one", "courtside") == (link, None)
    assert link.is_symlink() and shared.read_bytes() == body


def test_preload_does_not_fetch_the_fixed_camera_detector(monkeypatch, tmp_path):
    _fixed_model(monkeypatch, tmp_path, present=False)
    asked, _ = _fixed_download(monkeypatch)
    monkeypatch.delenv("BALLFORM_YOLO_MODEL", raising=False)

    class Model:
        backend = "cpu"

        def infer(self, *args, **kwargs):
            pass

        def detect(self, frame):
            pass

    monkeypatch.setattr(analyzer, "_game_pose_model", lambda name, loaded=None: ("pose.pt", Model(), None))
    monkeypatch.setattr(analyzer, "_ensure_model", lambda path, url, sha256=None: asked.append(url) or path)
    monkeypatch.setattr(analyzer, "BasketballDetector", lambda path, backend, compute_units: Model())
    monkeypatch.setattr(analyzer, "_MODELS", {})
    analyzer.preload_game_models()
    assert asked == [analyzer.MODEL_URL]


def test_detector_sessions_are_kept_per_file_and_the_override_wins(monkeypatch, tmp_path):
    fixed = _fixed_model(monkeypatch, tmp_path)
    shipped = tmp_path / "models" / analyzer.MODEL_FILENAME
    monkeypatch.setattr(analyzer, "_MODELS", {})
    monkeypatch.setattr(analyzer, "_ensure_model", lambda path, url, sha256=None: path)
    built = []

    class Session:
        def __init__(self, path, backend, compute_units):
            self.path = path
            built.append(path)

    monkeypatch.setattr(analyzer, "BasketballDetector", Session)
    loaded = []
    assert analyzer._basketball_detector("ball", loaded)[0] == str(shipped)
    assert analyzer._basketball_detector("ball", loaded, path=fixed)[0] == str(fixed)
    assert analyzer._basketball_detector("prefetch", loaded, path=fixed)[1].path == str(fixed)
    # A server that sees both kinds of footage holds both; neither is loaded twice.
    assert analyzer._basketball_detector("ball")[1].path == str(shipped)
    assert analyzer._basketball_detector("ball", path=fixed)[1].path == str(fixed)
    assert built == [str(shipped), str(fixed), str(fixed)] and loaded == ["ball", "ball", "prefetch"]

    other = tmp_path / "other.onnx"
    monkeypatch.setenv("BALLFORM_BALL_MODEL", str(other))
    assert analyzer._basketball_detector("ball", path=fixed)[0] == str(other)
    assert analyzer._basketball_detector("ball")[0] == str(other)


def test_preload_does_not_load_the_fixed_camera_detector(monkeypatch, tmp_path):
    _fixed_model(monkeypatch, tmp_path)
    monkeypatch.delenv("BALLFORM_YOLO_MODEL", raising=False)
    monkeypatch.setenv("BALLFORM_FRAME_PIPELINE", "2")
    asked = []

    class Model:
        backend = "cpu"

        def infer(self, *args, **kwargs):
            pass

        def detect(self, frame):
            pass

    monkeypatch.setattr(analyzer, "_game_pose_model", lambda name, loaded=None: ("pose.pt", Model(), None))
    monkeypatch.setattr(analyzer, "_basketball_detector",
                        lambda role, loaded=None, backend=None, path=None: asked.append((role, path)) or ("d.onnx", Model()))
    analyzer.preload_game_models()
    assert asked == [("ball", None), ("prefetch", None)]


def test_model_digest_is_the_start_of_the_sha256_and_follows_the_file(tmp_path):
    import hashlib
    path = tmp_path / "model.onnx"
    path.write_bytes(b"one")
    assert analyzer._model_digest(path) == hashlib.sha256(b"one").hexdigest()[:12]
    path.write_bytes(b"three")
    assert analyzer._model_digest(str(path)) == hashlib.sha256(b"three").hexdigest()[:12]
    assert analyzer._model_digest(tmp_path / "absent.onnx") is None

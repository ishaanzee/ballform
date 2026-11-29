"""Form mode end to end with stand-in models: overlapping the detector with the pose model,
reusing a clip's detections and the idle schedule must not change what is measured."""
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
import pytest

import app.analyzer as analyzer
import app.form_loop as form_loop
from app.basketball import BasketballDetector
from app.form_loop import DetectionMemo

FRAMES = 45


class Detector(BasketballDetector):
    """A ball that rises, a hoop on every third frame and one player, all read from the image."""

    def __init__(self):
        self.backend, self.requested_backend, self.compute_units = "mlx", "auto", "CPUAndGPU"
        self.fallback_reason, self.providers = None, ["fake"]
        self.frames = []

    def detect(self, frame):
        index = int(frame[0, 0, 0])   # the frame number is painted into the corner
        self.frames.append(index)
        y = .8 - .01 * index
        objects = [(4, .9, (.3, .2, .5, .9)), (1, .8, (.6, y, .64, y + .04))]
        if index % 3 == 0:
            objects.append((10, .7, (.8, .1, .9, .16)))
        return objects


class Landmarker:
    """A standing figure whose arms come up at ``raise_at`` seconds, placed from the crop it is shown."""
    raise_at = None

    def __enter__(self):
        self.calls = []
        Landmarker.last = self
        return self

    def __exit__(self, *exc):
        return False

    def detect_for_video(self, image, timestamp_ms):
        self.calls.append(timestamp_ms)
        wrist = .25 if self.raise_at is not None and timestamp_ms >= 1000 * self.raise_at else .6
        shade = float(image.numpy_view().mean()) / 2550   # depends on the pixels the pose model was given
        points = [SimpleNamespace(x=.5, y=.5 + shade, visibility=1.) for _ in range(33)]
        for index, y in ((0, .3), (11, .4), (12, .4), (13, .5), (14, .5), (15, wrist), (16, wrist), (23, .6),
                         (24, .6), (25, .75), (26, .75), (27, .9), (28, .9)):
            points[index] = SimpleNamespace(x=.45 + .1 * (index % 2), y=y + shade, visibility=1.)
        return SimpleNamespace(pose_landmarks=[points])


@pytest.fixture
def clip(tmp_path, monkeypatch):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (128, 96))
    for index in range(FRAMES):
        frame = np.full((96, 128, 3), 40 + 2 * index, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    detector = Detector()
    real_read = cv2.VideoCapture.read

    monkeypatch.setattr(analyzer, "_basketball_detector", lambda *args, **kwargs: ("fake.onnx", detector))
    monkeypatch.setattr(analyzer, "ensure_pose_model", lambda *args: tmp_path / "pose.task")
    monkeypatch.setattr(mp.tasks.vision.PoseLandmarker, "create_from_options", lambda options: Landmarker())
    monkeypatch.setattr(analyzer, "_render_review_video", lambda *args, **kwargs: "none")
    monkeypatch.setattr(analyzer, "fixed_hoop_candidates", lambda *args: ([], {}))
    monkeypatch.setattr(form_loop, "fixed_hoop_candidates", lambda *args: ([], {}))
    monkeypatch.setattr(analyzer, "_device", lambda: "cpu")
    monkeypatch.setattr(DetectionMemo, "_last", None)
    monkeypatch.setattr(Landmarker, "raise_at", None)
    monkeypatch.setenv("BALLFORM_SAVE_SCORING_INPUTS", "1")
    for name in ("BALLFORM_FRAME_PIPELINE", "BALLFORM_FORM_IDLE_STRIDE", "BALLFORM_FORM_REUSE",
                 "BALLFORM_FORM_DETECTORS", "BALLFORM_YOLO_MODEL"):
        monkeypatch.delenv(name, raising=False)

    class Numbered:
        """Decoded frames carry their index in the corner pixel, so the detector knows which it got."""

        def __init__(self, *args):
            self.inner, self.index = cv2.VideoCapture(*args), 0

        def read(self):
            ok, frame = real_read(self.inner)
            if ok:
                frame[0, 0, 0] = self.index
                self.index += 1
            return ok, frame

        def __getattr__(self, name):
            return getattr(self.inner, name)

    monkeypatch.setattr(analyzer, "cv2", SimpleNamespace(**{name: getattr(cv2, name) for name in dir(cv2)
                                                            if not name.startswith("__")}))
    monkeypatch.setattr(analyzer.cv2, "VideoCapture", Numbered)
    return path, detector, tmp_path


def run(clip, name, mode="form"):
    path, _, tmp_path = clip
    out = tmp_path / name
    out.mkdir()
    result = analyzer._analyze_video(path, out, None, mode=mode)
    inputs = analyzer.load_scoring_inputs(out / analyzer.SCORING_INPUTS)
    measured = {key: inputs[key] for key in ("balls", "poses", "flows", "flow_rims", "rim")}
    measured["frames"] = [{key: frame[key] for key in ("frame", "time_s", "players", "ball", "rims")}
                          for frame in inputs["player_frames"]]
    return result, measured


def test_overlapping_the_detector_measures_what_one_frame_at_a_time_did(clip, monkeypatch):
    _, detector, _ = clip
    monkeypatch.setenv("BALLFORM_FRAME_PIPELINE", "1")
    serial, before = run(clip, "serial")
    assert serial["vision"]["frame_pipeline_depth"] == 1
    assert not serial["performance"]["form_loop"]["detector_overlapped"]
    assert serial["performance"]["form_loop"]["detector_frames"] == FRAMES
    assert detector.frames == list(range(FRAMES))
    monkeypatch.delenv("BALLFORM_FRAME_PIPELINE")
    detector.frames.clear()
    overlapped, after = run(clip, "overlapped")
    assert overlapped["vision"]["frame_pipeline_depth"] == 3    # two detector sessions, two frames ahead
    assert overlapped["performance"]["form_loop"] | {"detector_seconds": 0, "pose_seconds": 0,
                                                     "detector_wait_seconds": 0} == {
        "detector_overlapped": True, "detector_sessions": 2, "frames": FRAMES, "detector_frames": FRAMES,
        "detector_seconds": 0,
        "pose_seconds": 0, "detector_wait_seconds": 0, "detector_frames_reused": 0, "idle_stride": 1,
        "detector_frames_skipped_idle": 0}
    assert sorted(detector.frames) == list(range(FRAMES))
    assert len(before["frames"]) == FRAMES and len(before["balls"]) == FRAMES
    assert after == before
    assert overlapped["shots"] == serial["shots"]


def test_a_second_job_on_the_same_clip_reuses_its_detections(clip, monkeypatch):
    _, detector, _ = clip
    first, before = run(clip, "form")
    assert len(detector.frames) == FRAMES
    second, after = run(clip, "match", mode="form_match")
    assert len(detector.frames) == FRAMES        # the detector did not run again
    assert second["performance"]["form_loop"]["detector_frames_reused"] == FRAMES
    assert after == before
    monkeypatch.setenv("BALLFORM_FORM_REUSE", "0")
    third, again = run(clip, "fresh")
    assert len(detector.frames) == 2 * FRAMES and third["performance"]["form_loop"]["detector_frames_reused"] == 0
    assert again == before


def test_idle_schedule_skips_detector_frames_but_no_pose_and_stops_at_the_raise(clip, monkeypatch):
    _, detector, _ = clip
    monkeypatch.setenv("BALLFORM_FORM_REUSE", "0")
    _, full = run(clip, "full")
    detector.frames.clear()
    monkeypatch.setenv("BALLFORM_FORM_IDLE_STRIDE", "2")
    monkeypatch.setattr(Landmarker, "raise_at", 1.0)
    result, idle = run(clip, "idle")
    loop = result["performance"]["form_loop"]
    assert loop["detector_sessions"] == 1    # the schedule's results were measured one frame ahead
    skipped = sorted(set(range(FRAMES)) - set(detector.frames))
    # Arms and ball are down from the start: every frame for half a second, then every second one
    # until the arms come up at 1.0 s (frame 30, seen two frames later).
    assert skipped == [17, 19, 21, 23, 25, 27, 29, 31]
    assert loop["idle_stride"] == 2 and loop["detector_frames_skipped_idle"] == len(skipped)
    assert loop["detector_frames"] == FRAMES - len(skipped)
    assert len(Landmarker.last.calls) == FRAMES and len(idle["poses"]) == FRAMES   # the pose model read every frame
    for before, after in zip(full["frames"], idle["frames"]):
        if after["frame"] in skipped:
            assert after["ball"] is None
            assert after["rims"] == idle["frames"][after["frame"] - 1]["rims"]   # the last hoop seen is kept
        else:
            assert after["ball"] == before["ball"] and after["rims"] == before["rims"]


def test_one_detector_session_measures_the_same_and_is_the_fallback(clip, monkeypatch):
    _, detector, _ = clip
    monkeypatch.setenv("BALLFORM_FORM_REUSE", "0")
    _, two = run(clip, "two")
    detector.frames.clear()
    monkeypatch.setenv("BALLFORM_FORM_DETECTORS", "1")
    result, one = run(clip, "one")
    assert result["vision"]["frame_pipeline_depth"] == 2
    assert result["performance"]["form_loop"]["detector_sessions"] == 1
    assert detector.frames == list(range(FRAMES))
    assert one == two

    monkeypatch.delenv("BALLFORM_FORM_DETECTORS")

    def one_session_only(role, *args, **kwargs):
        if role == "prefetch":
            raise RuntimeError("no memory for a second session")
        return "fake.onnx", detector

    monkeypatch.setattr(analyzer, "_basketball_detector", one_session_only)
    result, fallback = run(clip, "fallback")
    assert result["performance"]["form_loop"]["detector_sessions"] == 1
    assert "Second detector session" in result["vision"]["frame_pipeline_fallback"]
    assert fallback == two
    monkeypatch.setenv("BALLFORM_FORM_DETECTORS", "2")      # asked for by name: fail rather than fall back
    with pytest.raises(RuntimeError, match="second session"):
        analyzer._analyze_video(clip[0], clip[2], None, mode="form")


def test_form_mode_settings_are_validated(clip, monkeypatch):
    monkeypatch.setenv("BALLFORM_FRAME_PIPELINE", "2")     # the overlap asked for by name
    result, _ = run(clip, "requested")
    assert result["vision"]["frame_pipeline_depth"] == 3
    assert result["performance"]["form_loop"]["detector_overlapped"]
    for name, value in (("BALLFORM_FORM_IDLE_STRIDE", "3"), ("BALLFORM_FORM_DETECTORS", "3")):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            analyzer._analyze_video(clip[0], clip[2], None, mode="form")
        monkeypatch.delenv(name)

import json
from types import SimpleNamespace

import numpy as np
import pytest

import app.main as main
import app.vision as vision_module
from app import evaluation, speed as speed_module
from app.analyzer import _sampled_frames
from app.models import Detection
from app.speed import Pace, Speed, in_play, resolve
from app.vision import CourtVision


@pytest.fixture
def client(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(main, "ACCESS_TOKEN", "")
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    client = TestClient(main.app)
    post = client.post

    def post_and_wait(*args, **kwargs):
        response = post(*args, **kwargs)
        main.JOB_QUEUE.join()
        return response

    client.post = post_and_wait
    return client


def test_the_default_setting_trades_nothing(monkeypatch):
    monkeypatch.delenv("BALLFORM_SPEED", raising=False)
    monkeypatch.delenv("BALLFORM_SPEED_LEVERS", raising=False)
    assert resolve() == resolve("accurate") == Speed()
    default = Speed()
    assert (default.analyzed_fps, default.idle_fps, default.pose_views, default.side_ball_after,
            default.native_crops) == (30., None, "all", 1, True)
    assert set(speed_module.SETTINGS) == {"accurate", "balanced", "fast"}
    assert all(setting.name == name for name, setting in speed_module.SETTINGS.items())
    # The faster settings only lower the rate between shots; every other lever stays as measured best.
    assert speed_module.SETTINGS["balanced"] == Speed("balanced", idle_fps=15.)
    assert speed_module.SETTINGS["fast"] == Speed("fast", idle_fps=7.5)
    assert [speed_module.SETTINGS[name].idle_stride(59.94) for name in ("accurate", "balanced", "fast")] == [2, 4, 8]
    assert [speed_module.SETTINGS[name].idle_stride(30.) for name in ("accurate", "balanced", "fast")] == [1, 2, 4]


def test_setting_comes_from_the_job_then_the_environment(monkeypatch):
    monkeypatch.delenv("BALLFORM_SPEED_LEVERS", raising=False)
    monkeypatch.setenv("BALLFORM_SPEED", "fast")
    assert resolve().name == "fast"
    assert resolve("balanced").name == "balanced"
    with pytest.raises(ValueError, match="accurate, balanced, fast"):
        resolve("ludicrous")
    monkeypatch.setenv("BALLFORM_SPEED", "ludicrous")
    with pytest.raises(ValueError):
        resolve()


def test_a_fixed_camera_runs_in_full_until_the_faster_settings_are_measured_there(monkeypatch):
    monkeypatch.delenv("BALLFORM_SPEED_LEVERS", raising=False)
    for profile in ("courtside", "elevated"):
        fast = resolve("fast", profile)
        assert fast.name == "fast" and fast.to_dict() == {**Speed().to_dict(), "name": "fast"}
    assert resolve("fast", "moving").idle_fps == 7.5
    monkeypatch.setenv("BALLFORM_SPEED_LEVERS", "idle_fps=15")     # a single lever still applies, to measure it
    assert resolve("accurate", "courtside").idle_fps == 15


def test_single_levers_can_be_overridden_for_measurement(monkeypatch):
    monkeypatch.delenv("BALLFORM_SPEED", raising=False)
    monkeypatch.setenv("BALLFORM_SPEED_LEVERS", "analyzed_fps=15, pose_views=full,side_ball_after=0,native_crops=0,idle_fps=10")
    levers = resolve()
    assert levers == Speed(analyzed_fps=15., idle_fps=10., pose_views="full", side_ball_after=0, native_crops=False)
    assert levers.name == "accurate"
    for bad in ("pose_views=two", "warp=9", "name=fast", "analyzed_fps=0", "native_crops=maybe"):
        monkeypatch.setenv("BALLFORM_SPEED_LEVERS", bad)
        with pytest.raises(ValueError):
            resolve()


@pytest.mark.parametrize("fps, analyzed, idle, strides", [
    (59.94, 30, None, (2, 2)), (59.94, 15, None, (4, 4)), (59.94, 20, None, (3, 3)), (29.97, 30, None, (1, 1)),
    (29.97, 15, None, (2, 2)), (25., 30, None, (1, 1)), (59.94, 30, 15, (2, 4)), (59.94, 30, 10, (2, 6)),
    (29.97, 30, 15, (1, 2)), (120., 30, 15, (4, 8)),
])
def test_strides_are_whole_and_idle_frames_are_analyzed_frames(fps, analyzed, idle, strides):
    levers = Speed(analyzed_fps=analyzed, idle_fps=idle)
    assert (levers.stride(fps), levers.idle_stride(fps)) == strides


def _ball(x, y):
    return Detection(0, 0., x, y, .9, .01)


def test_ball_in_play_means_a_shooting_class_or_the_ball_at_a_rim():
    aspect, rim = 16 / 9, (.80, .30, .84, .32)
    away = _ball(.5, .56)
    assert not in_play(away, [rim], [], aspect)
    assert not in_play(None, [rim], [], aspect)
    assert not in_play(away, [rim], [("shot_block", .9, (0, 0, 1, 1))], aspect)     # a block is not a shot going up
    for shooting in ("jump_shot", "layup_dunk", "ball_in_basket"):
        assert in_play(None, [], [(shooting, .6, (0, 0, 1, 1))], aspect)
    assert in_play(_ball(.82, .31), [rim], [], aspect)                              # at the rim
    assert in_play(_ball(.75, .20), [rim], [], aspect)                              # dropping towards it
    assert not in_play(_ball(.70, .31), [rim], [], aspect)                          # 2.5 rim widths to the side
    assert not in_play(_ball(.82, .50), [rim], [], aspect)                          # well below it
    assert not in_play(_ball(.82, .31), [], [], aspect)                             # no rim known


def test_pace_keeps_full_rate_while_the_ball_is_in_play_and_briefly_after():
    pace = Pace(Speed(idle_fps=15.), 60.)
    assert (pace.stride, pace.idle_stride, pace.adaptive, pace.hold) == (2, 4, True, 18)
    assert [f for f in range(13) if pace.keep(f)] == [0, 4, 8, 12]
    pace.observe(12, None, [], [("jump_shot", .7, (0, 0, 1, 1))], 16 / 9)
    assert [f for f in range(13, 40) if pace.keep(f)] == [14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 36]
    assert pace.extra_frames == 5
    pace.observe(36, _ball(.5, .5), [], [], 16 / 9)     # nothing in play: the idle rate goes on
    assert [f for f in range(37, 50) if pace.keep(f)] == [40, 44, 48]
    steady = Pace(Speed(), 60.)
    assert not steady.adaptive
    steady.observe(0, None, [], [("jump_shot", .7, (0, 0, 1, 1))], 16 / 9)
    assert steady.until == -1


def test_sampled_frames_follow_the_pace():
    class Capture:
        def __init__(self):
            self.frame = -1

        def read(self):
            self.frame += 1
            return self.frame < 12, self.frame

    pace = Pace(Speed(idle_fps=15.), 60.)
    seen = []
    for frame, *_ in _sampled_frames(Capture(), 2, keep=pace.keep):
        seen.append(frame)
        if frame == 4:
            pace.until = 9
    assert seen == [0, 4, 6, 8]
    # Frame 4 came after a skipped full-rate frame (2), kept for the net-motion step; 6 and 8 did not.
    assert pace.before == {4: 2}
    # A steady lower rate keeps the image one 30 fps step back for every frame; the default keeps none.
    steady = Pace(Speed(analyzed_fps=15.), 60.)
    assert steady.active and not steady.adaptive
    assert [frame for frame, *_ in _sampled_frames(Capture(), 4, keep=steady.keep)] == [0, 4, 8]
    assert steady.before == {4: 2, 8: 6}
    thirds = Pace(Speed(analyzed_fps=20.), 60.)
    assert [frame for frame, *_ in _sampled_frames(Capture(), 3, keep=thirds.keep)] == [0, 3, 6, 9]
    assert thirds.before == {3: 1, 6: 4, 9: 7}
    assert not Pace(Speed(), 60.).active and not Pace(Speed(), 30.).active


EMPTY = SimpleNamespace(boxes=None, keypoints=None)


class _Tensor:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def _person(x1, y1, x2, y2):
    points = np.zeros((1, 17, 3))
    points[0, :, 2] = .9
    cx = (x1 + x2) / 2
    points[0, 5], points[0, 6] = (cx - 10, y1 + 30, .9), (cx + 10, y1 + 30, .9)
    points[0, 11], points[0, 12] = (cx - 10, y1 + 90, .9), (cx + 10, y1 + 90, .9)
    return SimpleNamespace(boxes=SimpleNamespace(xyxy=_Tensor([[x1, y1, x2, y2]]), conf=_Tensor([.9])),
                           keypoints=SimpleNamespace(data=_Tensor(points)))


class _Pose:
    """Finds the player at frame x 100-180 in whichever view shows it (unless told the full view misses it)."""
    backend = "torch"

    def __init__(self, full_sees=True):
        self.calls, self.full_sees = [], full_sees

    def infer(self, image, size, side=False):
        width = image.shape[1]
        self.calls.append((width, size))
        if width == 1000 and not self.full_sees:
            return None
        if width == 600 and image[0, 0, 0] != 7:    # the right crop does not hold the player
            return None
        result = _person(100, 100, 180, 400)
        return result.boxes.xyxy.numpy(), result.boxes.conf.numpy(), result.keypoints.data.numpy()


class _Detector:
    def __init__(self, objects):
        self.objects, self.calls, self.batches = objects, 0, 0

    def detect(self, frame):
        self.calls += 1
        return self.objects

    def detect_batch(self, frames):
        self.batches += 1
        return [[] for _ in frames]


def _frame():
    frame = np.zeros((600, 1000, 3), dtype=np.uint8)
    frame[:, :400] = 7      # marks the left crop
    return frame


PLAYER = (4, .9, (.10, 100 / 600, .18, 400 / 600))
BALL = (1, .9, (.45, .45, .47, .48))


def _vision(monkeypatch, pose, objects, profile="moving", **levers):
    monkeypatch.setattr(vision_module, "BasketballDetector", _Detector)
    return CourtVision(pose, _Detector(objects), "mps", profile, speed=Speed(**levers))


@pytest.mark.parametrize("views, calls", [
    ("all", [(1000, 1280), (600, 960), (600, 960)]), ("full", [(1000, 1280)]),
    ("sides", [(600, 960), (600, 960)]),
])
def test_pose_views_choose_the_pose_passes(monkeypatch, views, calls):
    pose = _Pose()
    vision = _vision(monkeypatch, pose, [PLAYER, BALL], pose_views=views)
    poses, _, _ = vision.detect(_frame(), 0, 0.)
    vision.close()
    assert pose.calls == calls
    assert len(poses) == 1 and poses[0].box == pytest.approx((.1, 100 / 600, .18, 400 / 600))


def test_auto_views_add_a_side_crop_only_for_a_player_the_full_view_missed(monkeypatch):
    seen = _Pose()
    vision = _vision(monkeypatch, seen, [PLAYER, BALL], pose_views="auto")
    assert len(vision.detect(_frame(), 0, 0.)[0]) == 1
    assert seen.calls == [(1000, 1280)] and vision.auto_side_pose_images == 0
    missed = _Pose(full_sees=False)
    vision = _vision(monkeypatch, missed, [PLAYER, BALL], pose_views="auto")
    poses, _, _ = vision.detect(_frame(), 0, 0.)
    vision.close()
    # Only the left crop, which holds the unposed player; its pose maps back to the frame.
    assert missed.calls == [(1000, 1280), (600, 960)] and vision.auto_side_pose_images == 1
    assert len(poses) == 1 and poses[0].box == pytest.approx((.1, 100 / 600, .18, 400 / 600))


@pytest.mark.parametrize("after, batches", [(1, [1, 2, 3, 3]), (0, [0, 0, 0, 0]), (3, [0, 0, 1, 1])])
def test_side_ball_crops_wait_for_the_ball_to_be_missing_long_enough(monkeypatch, after, batches):
    vision = _vision(monkeypatch, _Pose(), [PLAYER], side_ball_after=after)
    seen = []
    for frame_no in range(3):
        vision.detect(_frame(), frame_no, frame_no / 30)
        seen.append(vision.ball_model.batches)
    vision.ball_model.objects = [PLAYER, BALL]      # the ball is back: no crops, and the count starts again
    vision.detect(_frame(), 3, .1)
    seen.append(vision.ball_model.batches)
    vision.close()
    assert seen == batches and vision.ball_missing_run == 0


def test_native_crops_can_be_switched_off_on_a_fixed_camera(monkeypatch):
    assert _vision(monkeypatch, _Pose(), [PLAYER], profile="courtside").hoops is not None
    assert _vision(monkeypatch, _Pose(), [PLAYER], profile="courtside", native_crops=False).hoops is None
    assert _vision(monkeypatch, _Pose(), [PLAYER], profile="moving").hoops is None


def test_upload_forwards_and_saves_the_speed_setting(client, monkeypatch, tmp_path):
    monkeypatch.delenv("BALLFORM_SPEED", raising=False)
    calls, run = [], main._run
    monkeypatch.setattr(main, "_run", lambda *args, **kwargs: calls.append(kwargs))
    files = {"video": ("game.mp4", b"video", "video/mp4")}
    response = client.post("/api/jobs", files=files, data={"mode": "one_on_one", "speed": "fast"})
    assert response.status_code == 202 and response.json()["speed"] == "fast"
    assert client.post("/api/jobs", files=files, data={"mode": "one_on_one"}).json()["speed"] == "accurate"
    monkeypatch.setenv("BALLFORM_SPEED", "balanced")
    assert client.post("/api/jobs", files=files, data={"mode": "one_on_one"}).json()["speed"] == "balanced"
    assert client.post("/api/jobs", files=files, data={"mode": "form", "speed": "fast"}).json()["speed"] is None
    assert [call["speed"] for call in calls] == ["fast", "accurate", "balanced", None]
    before = len(list(main.JOBS_DIR.iterdir()))
    response = client.post("/api/jobs", files=files, data={"mode": "one_on_one", "speed": "ludicrous"})
    assert response.status_code == 422 and "accurate, balanced, fast" in response.json()["detail"]
    assert len(list(main.JOBS_DIR.iterdir())) == before

    seen = {}
    monkeypatch.setattr(main, "analyze_video", lambda *args, **kwargs: seen.update(kwargs) or {})
    (tmp_path / "job").mkdir()
    run("job", tmp_path / "job" / "input.mp4", None, "one_on_one", speed="fast")
    assert json.loads((tmp_path / "job" / "settings.json").read_text())["speed"] == "fast"
    assert seen["speed"] == "fast"


def test_rerun_uses_the_environment_setting_then_the_jobs_own(monkeypatch, tmp_path):
    import app.analyzer as analyzer
    job = tmp_path / "jobs" / "abc"
    job.mkdir(parents=True)
    (job / "input.mp4").write_bytes(b"video")
    (job / "settings.json").write_text(json.dumps({"mode": "one_on_one", "camera": "moving", "speed": "balanced"}))
    seen = []
    monkeypatch.setattr(analyzer, "analyze_video", lambda *args, **kwargs: seen.append(kwargs["speed"]) or {})
    monkeypatch.delenv("BALLFORM_SPEED", raising=False)
    evaluation.rerun("abc", tmp_path / "jobs", tmp_path / "runs")
    monkeypatch.setenv("BALLFORM_SPEED", "fast")
    evaluation.rerun("abc", tmp_path / "jobs", tmp_path / "runs")
    assert seen == ["balanced", "fast"]


def _clip(path, frames=90, fps=30.):
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for index in range(frames):
        writer.write(np.full((120, 160, 3), 40 + index % 3, dtype=np.uint8))
    writer.release()
    return path


def _scripted_analyzer(monkeypatch, shooting_frames):
    """The real analyzer with the models replaced: no players, no ball, and the detector's
    jump-shot class on the given source frames."""
    import app.analyzer as analyzer
    from app.ball_select import CandidateCourtVision
    from app.basketball import BasketballDetector

    class NoDetector(BasketballDetector):
        def __init__(self):
            self.backend, self.requested_backend, self.compute_units = "cpu", "auto", "CPUAndGPU"
            self.fallback_reason, self.providers = None, []

        def detect(self, frame):
            return []

    class Scripted(CandidateCourtVision):
        seen = []

        # The frame loop starts a frame and collects it later (CourtVision.start / finish).
        def start(self, frame, frame_no, time_s, previous_ball=None, prior_ball=None,
                  prefetched_objects=None, rims=()):
            Scripted.seen.append(frame_no)
            return frame_no

        def finish(self, frame_no):
            self.events = [("jump_shot", .9, (.4, .4, .6, .8))] if frame_no in shooting_frames else []
            self.ball_candidates = []
            return [], [], None

    Scripted.seen = []
    monkeypatch.setattr(analyzer, "_game_pose_model",
                        lambda name, loaded=None: ("yolo26s-pose.pt", SimpleNamespace(backend="torch"), None))
    monkeypatch.setattr(analyzer, "_basketball_detector", lambda role, loaded=None, backend=None, path=None: ("d.onnx", NoDetector()))
    monkeypatch.setattr(analyzer, "CandidateCourtVision", Scripted)
    monkeypatch.setattr(analyzer, "_render_review_video", lambda *args, **kwargs: "none")
    return analyzer, Scripted


def test_a_faster_setting_analyzes_every_frame_around_a_shot_and_fewer_otherwise(monkeypatch, tmp_path):
    monkeypatch.delenv("BALLFORM_SPEED", raising=False)
    monkeypatch.delenv("BALLFORM_SPEED_LEVERS", raising=False)
    analyzer, vision = _scripted_analyzer(monkeypatch, shooting_frames=range(40, 51))
    clip = _clip(tmp_path / "clip.mp4")

    result = analyzer.analyze_video(clip, tmp_path, None, mode="one_on_one", camera="moving", speed="fast")
    report = result["analysis_speed"]
    assert (report["name"], report["idle_fps"], report["stride"], report["idle_stride"]) == ("fast", 7.5, 1, 4)
    assert report["setting_applied"] and report["frames_analyzed"] == len(vision.seen)
    idle, around_the_shot = [f for f in vision.seen if f % 4 == 0], [f for f in vision.seen if f % 4]
    assert idle == list(range(0, 90, 4))
    # Full rate from the frame after the shooting class first fires until 0.3 s (9 frames) past its last frame.
    assert around_the_shot == [f for f in range(41, 60) if f % 4] and report["frames_added_while_ball_in_play"] == 15
    assert json.loads((tmp_path / "result.json").read_text())["analysis_speed"]["name"] == "fast"

    for speed, camera, applied in ((None, "moving", True), ("fast", "courtside", False)):
        vision.seen.clear()
        report = analyzer.analyze_video(clip, tmp_path, None, mode="one_on_one", camera=camera, speed=speed)["analysis_speed"]
        assert vision.seen == list(range(90)) and report["frames_analyzed"] == 90
        assert report["setting_applied"] is applied and report["name"] == (speed or "accurate")
    with pytest.raises(ValueError, match="accurate, balanced, fast"):
        analyzer.analyze_video(clip, tmp_path, None, mode="one_on_one", camera="moving", speed="ludicrous")
    assert analyzer.analyze_video(clip, tmp_path, None, mode="one_on_one", camera="moving",
                                  speed="balanced")["video"]["analyzed_fps"] == 30.


def test_a_fixed_camera_game_runs_every_detector_session_on_the_fixed_model(monkeypatch, tmp_path):
    import hashlib
    for name in ("BALLFORM_SPEED", "BALLFORM_SPEED_LEVERS", "BALLFORM_FIXED_BALL_MODEL", "BALLFORM_BALL_MODEL",
                 "BALLFORM_YOLO_MODEL"):
        monkeypatch.delenv(name, raising=False)
    # Two-frame inference, so the job also asks for the prefetch session.
    monkeypatch.setenv("BALLFORM_FRAME_PIPELINE", "2")
    analyzer, _ = _scripted_analyzer(monkeypatch, shooting_frames=())
    detector = analyzer._basketball_detector("ball")[1]
    monkeypatch.setattr(analyzer, "ROOT", tmp_path)
    fixed = tmp_path / "models" / analyzer.FIXED_MODEL_FILENAME
    fixed.parent.mkdir()
    fixed.write_bytes(b"fixed-camera weights")
    asked = []

    def sessions(role, loaded=None, backend=None, path=None):
        asked.append((role, path))
        return str(path or tmp_path / "models" / "basketball-rfdetr.onnx"), detector

    monkeypatch.setattr(analyzer, "_basketball_detector", sessions)
    clip = _clip(tmp_path / "clip.mp4", frames=30)

    def run(camera, mode="one_on_one"):
        asked.clear()
        vision = analyzer.analyze_video(clip, tmp_path, None, mode=mode, camera=camera)["vision"]
        report.append((vision["fixed_ball_model"], vision["fixed_ball_model_fallback"]))
        return vision["ball_model"], vision["ball_model_sha256"], {path for _, path in asked}, {role for role, _ in asked}

    report = []
    digest = hashlib.sha256(b"fixed-camera weights").hexdigest()[:12]
    for camera in ("courtside", "elevated"):
        assert run(camera) == ("basketball-rfdetr-fixed.onnx", digest, {fixed}, {"ball", "prefetch"})
        # A file that is not the pinned download is run as a local model.
        assert report[-1] == ("local", None)
    monkeypatch.setattr(analyzer, "FIXED_MODEL_SHA256", hashlib.sha256(b"fixed-camera weights").hexdigest())
    assert run("courtside")[0] == "basketball-rfdetr-fixed.onnx" and report[-1] == ("published", None)
    # Broadcast footage keeps the shipped detector (absent here, so no digest), as does everything with the switch off.
    assert run("moving") == ("basketball-rfdetr.onnx", None, {None}, {"ball", "prefetch"})
    monkeypatch.setenv("BALLFORM_FIXED_BALL_MODEL", "0")
    assert run("courtside")[:3] == ("basketball-rfdetr.onnx", None, {None})
    assert report[-2:] == [(None, None), (None, None)]
    monkeypatch.delenv("BALLFORM_FIXED_BALL_MODEL")
    # Without the file it is downloaded; when that fails (tests/conftest.py refuses it) the job
    # still runs, on the shipped detector, and says why.
    fixed.unlink()
    assert run("elevated")[:3] == ("basketball-rfdetr.onnx", None, {None})
    assert report[-1] == (None, "Fixed-camera detector download failed: OSError: tests do not download the fixed-camera detector")
    assert not fixed.exists()

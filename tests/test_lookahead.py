from concurrent.futures import ThreadPoolExecutor

from app import lookahead, speed as speed_module
from app.analyzer import _sampled_frames
from app.basketball import RIM_CLASS
from app.speed import Pace, Speed, resolve
from app.windows import Ball, ScanFrame

FPS = 30.
ASPECT = 16 / 9
RIM = (.48, .30, .52, .32)


def test_a_shooting_class_or_a_ball_at_a_hoop_marks_a_scanned_frame():
    empty = ScanFrame(0, [], [RIM])
    assert lookahead.reasons(empty, [], ASPECT) == []
    assert lookahead.reasons(empty, [("jump_shot", .5)], ASPECT) == ["shot_class"]
    assert lookahead.reasons(empty, [("layup_dunk", .31)], ASPECT) == ["shot_class"]
    assert lookahead.reasons(empty, [("jump_shot", .29)], ASPECT) == []          # below the frame loop's floor
    assert lookahead.reasons(empty, [("shot_block", .9)], ASPECT) == []          # a block is not a shot going up
    at_rim = ScanFrame(0, [Ball(.5, .28, .8, .01)], [RIM])
    assert lookahead.reasons(at_rim, [], ASPECT) == ["ball_at_rim"]
    assert lookahead.reasons(at_rim, [("jump_shot", .5)], ASPECT) == ["shot_class", "ball_at_rim"]
    # A ball of another depth in the adaptive rate's own zone around the rim still counts...
    assert lookahead.reasons(ScanFrame(0, [Ball(.5, .28, .8, .04)], [RIM]), [], ASPECT) == ["ball_at_rim"]
    # ...one away from every rim does not, nor does any ball without a rim.
    assert lookahead.reasons(ScanFrame(0, [Ball(.2, .6, .8, .01)], [RIM]), [], ASPECT) == []
    assert lookahead.reasons(ScanFrame(0, [Ball(.5, .28, .8, .01)], []), [], ASPECT) == []
    # The detector's ball-in-basket class marks a frame with no rim boxed.
    assert lookahead.reasons(ScanFrame(0, [Ball(.5, .28, .8, .01, True)], []), [], ASPECT) == ["ball_at_rim"]


def test_events_are_the_detectors_shot_classes():
    objects = [(1, .8, (.1, .2, .12, .24)), (6, .6, (.3, .3, .4, .7)), (7, .2, (.3, .3, .4, .7)),
               (RIM_CLASS, .9, RIM)]
    assert lookahead.events_of(objects) == [("jump_shot", .6), ("layup_dunk", .2)]
    assert lookahead.events_of(None) == []


def test_pace_runs_at_full_rate_in_planned_stretches_and_reacts_outside_them():
    planned = set(range(10, 15)) | set(range(30, 33))
    pace = Pace(Speed(idle_fps=7.5), 30., planned.__contains__)
    assert [f for f in range(24) if pace.keep(f)] == [0, 4, 8, 10, 11, 12, 13, 14, 16, 20]
    assert (pace.extra_frames, pace.planned_frames) == (4, 4)
    pace.observe(20, None, [], [("jump_shot", .7, (0, 0, 1, 1))], 16 / 9)      # the adaptive switch still works
    assert [f for f in range(24, 40) if pace.keep(f)] == [24, 25, 26, 27, 28, 29, 30, 31, 32, 36]
    assert (pace.extra_frames, pace.planned_frames) == (10, 6)
    # Without a plan it is the adaptive rate alone.
    plain = Pace(Speed(idle_fps=7.5), 30.)
    assert [f for f in range(13) if plain.keep(f)] == [0, 4, 8, 12] and plain.planned_frames == 0


def test_the_lever_is_off_by_default_and_settable(monkeypatch):
    monkeypatch.delenv("BALLFORM_SPEED", raising=False)
    monkeypatch.delenv("BALLFORM_SPEED_LEVERS", raising=False)
    assert not any(setting.lookahead for setting in speed_module.SETTINGS.values())
    monkeypatch.setenv("BALLFORM_SPEED_LEVERS", "lookahead=1")
    fast = resolve("fast")
    assert (fast.lookahead, fast.idle_fps) == (True, 7.5)


class Capture:
    def __init__(self, frames):
        self.frames, self.frame = frames, -1

    def read(self):
        self.frame += 1
        return (True, f"image {self.frame}") if self.frame < self.frames else (False, None)


class Detector:
    """A jump shot on the frames in ``shots``, the ball at the hoop on those in ``arrivals``."""

    def __init__(self, shots=(), arrivals=()):
        self.shots, self.arrivals, self.calls = set(shots), set(arrivals), []

    def detect(self, image):
        frame = int(image.split()[1])
        self.calls.append(frame)
        return ([(6, .7, (.3, .3, .4, .7))] if frame in self.shots else []) + (
            [(RIM_CLASS, .9, RIM), (1, .8, (.49, .27, .51, .29))] if frame in self.arrivals else [])


def _run(detector, frames=120, stride=1, fps=FPS, idle_fps=7.5):
    """The frames the loop analyzes with the detector read ahead: [(frame, objects)]."""
    pace = Pace(Speed(idle_fps=idle_fps), fps)
    with ThreadPoolExecutor(1) as executor:
        ahead = lookahead.Ahead(Capture(frames), detector, executor, fps, pace.stride, pace.idle_stride, ASPECT)
        pace.planned = ahead.planned
        got = [(frame, objects) for frame, _, objects, _
               in _sampled_frames(ahead, pace.stride, detector, executor, keep=pace.keep, known=ahead.known)]
    return got, ahead, pace


def test_full_rate_starts_before_the_shot_the_detector_saw_ahead(monkeypatch):
    for name, value in (("LEAD_S", .5), ("TAIL_S", .3), ("RIM_LEAD_S", 1.5), ("RIM_TAIL_S", .2)):
        monkeypatch.setattr(lookahead, name, value)
    idle = set(range(0, 120, 4))
    # Nothing seen: the idle rate, each frame detected once, by the read-ahead.
    detector = Detector()
    got, ahead, pace = _run(detector)
    assert [frame for frame, _ in got] == sorted(idle) and sorted(detector.calls) == sorted(idle)
    assert ahead.known == {} and ahead.report()["frames_detected_ahead"] == 30 and pace.planned_frames == 0
    # A shooting class on frame 60: full rate from half a second before it to .3 s after.
    detector = Detector(shots=[60])
    got, ahead, pace = _run(detector)
    assert [frame for frame, _ in got] == sorted(idle | set(range(45, 70)))
    assert sorted(detector.calls) == [frame for frame, _ in got]                 # every analyzed frame detected once
    assert dict(got)[60] == [(6, .7, (.3, .3, .4, .7))] and dict(got)[59] == []
    assert pace.planned_frames == len(set(range(45, 70)) - idle)
    report = ahead.report()
    assert report["marked_frames"] == 1 and report["marks_by_reason"] == {"shot_class": 1}
    assert report["video_share_at_full_rate"] == round(25 / 120, 4) and report["frames_held"] == 46
    # The ball at a hoop on frame 80: from a second and a half before it.
    got, _, _ = _run(Detector(arrivals=[80]))
    assert [frame for frame, _ in got] == sorted(idle | set(range(35, 87)))
    # Both, apart and overlapping; a mark near the start or the end of the clip.
    got, _, _ = _run(Detector(shots=[20], arrivals=[80]))
    assert [frame for frame, _ in got] == sorted(idle | set(range(5, 30)) | set(range(35, 87)))
    got, _, _ = _run(Detector(shots=[4, 116]))
    assert [frame for frame, _ in got] == sorted(idle | set(range(0, 14)) | set(range(101, 120)))
    # A shot between the frames the idle rate reads is not seen ahead.
    got, _, _ = _run(Detector(shots=[61]))
    assert [frame for frame, _ in got] == sorted(idle)


def test_a_60_fps_clip_keeps_its_analyzed_rate(monkeypatch):
    for name, value in (("LEAD_S", .5), ("TAIL_S", .3)):
        monkeypatch.setattr(lookahead, name, value)
    detector = Detector(shots=[120])
    got, ahead, _ = _run(detector, frames=240, fps=60.)
    assert [frame for frame, _ in got] == sorted(set(range(0, 240, 8)) | set(range(90, 139, 2)))
    assert sorted(detector.calls) == [frame for frame, _ in got]


def test_net_flow_still_gets_the_frame_one_step_back():
    pace = Pace(Speed(idle_fps=7.5), 60.)
    with ThreadPoolExecutor(1) as executor:
        ahead = lookahead.Ahead(Capture(40), Detector(), executor, 60., pace.stride, pace.idle_stride, ASPECT)
        pace.planned = ahead.planned
        for frame, *_ in _sampled_frames(ahead, pace.stride, Detector(), executor, keep=pace.keep, known=ahead.known):
            if frame:
                assert pace.before[frame] == f"image {frame - 2}"


def test_the_frame_loop_runs_full_rate_from_before_the_shot(monkeypatch, tmp_path):
    from test_speed import _clip as speed_clip, _scripted_analyzer
    monkeypatch.delenv("BALLFORM_SPEED", raising=False)
    monkeypatch.setenv("BALLFORM_SPEED_LEVERS", "lookahead=1")
    monkeypatch.setenv("BALLFORM_FRAME_PIPELINE", "2")          # a detector thread, as on the Mac backends
    for name, value in (("LEAD_S", .5), ("TAIL_S", .5)):
        monkeypatch.setattr(lookahead, name, value)
    analyzer, vision = _scripted_analyzer(monkeypatch, shooting_frames=())
    monkeypatch.setattr(lookahead, "reasons", lambda seen, events, aspect: ["shot_class"] if seen.frame == 40 else [])
    clip = speed_clip(tmp_path / "clip.mp4")
    result = analyzer.analyze_video(clip, tmp_path, None, mode="one_on_one", camera="moving", speed="fast")
    report = result["analysis_speed"]
    # Full rate from half a second before the mark to half a second after it; 7.5 fps elsewhere.
    assert vision.seen == sorted(set(range(0, 90, 4)) | set(range(25, 56)))
    assert report["lookahead"] and report["frames_analyzed"] == len(vision.seen)
    ahead = report["looked_ahead"]
    assert ahead["marked_frames"] == 1 and ahead["frames_detected_ahead"] == 23
    assert ahead["frames_added_in_planned_stretches"] == len([f for f in range(25, 56) if f % 4])

    # Not without an idle rate, and not on a camera the setting is not applied on.
    for speed, camera in (("accurate", "moving"), ("fast", "courtside")):
        vision.seen.clear()
        report = analyzer.analyze_video(clip, tmp_path, None, mode="one_on_one", camera=camera, speed=speed)["analysis_speed"]
        assert vision.seen == list(range(90)) and "looked_ahead" not in report

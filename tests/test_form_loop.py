import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from app.form_loop import IDLE_AFTER_S, DetectionMemo, DetectorPool, IdleSchedule, form_frames
from app.form_signature import _smooth
from app.models import Detection


class Capture:
    def __init__(self, count, fail_at=None):
        self.index, self.count, self.fail_at = 0, count, fail_at
        self.released = False

    def read(self):
        assert not self.released
        if self.index == self.fail_at:
            raise RuntimeError("decoder broke")
        if self.index == self.count:
            return False, None
        self.index += 1
        return True, self.index - 1


def pose(wrist_y, shoulder_y=.4):
    return {"left_shoulder": (.4, shoulder_y, 1.), "right_shoulder": (.5, shoulder_y, 1.),
            "left_wrist": (.4, wrist_y, 1.), "right_wrist": (.5, wrist_y, 1.)}


def ball(y):
    return Detection(0, 0., .5, y, .9, .02)


def test_frames_arrive_in_source_order_with_the_detector_result_of_the_same_frame():
    seen = []

    def detect(frame_no, frame):
        assert frame_no == frame
        seen.append((frame, threading.current_thread().name))
        return [frame * 10] if frame else None   # a detector that returns nothing gives an empty list

    waits = {}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector") as executor:
        rows = list(form_frames(Capture(7), 2, detect, executor, None, waits))
    assert [(frame_no, frame, objects) for frame_no, frame, objects, _ in rows] == [
        (0, 0, []), (2, 2, [20]), (4, 4, [40]), (6, 6, [60])]
    assert [frame for frame, _ in seen] == [0, 2, 4, 6]
    assert all(name.startswith("detector") for _, name in seen)   # never on the frame loop's thread
    assert set(waits) == {0, 2, 4, 6} and all(seconds >= 0 for _, _, _, seconds in rows)


def test_detector_runs_one_frame_ahead_of_the_frame_being_measured():
    started = []
    gate = threading.Event()

    def detect(_frame_no, frame):
        started.append(frame)
        if frame == 1:
            gate.wait(5)
        return [frame]

    with ThreadPoolExecutor(max_workers=1) as executor:
        frames = form_frames(Capture(4), 1, detect, executor)
        assert next(frames)[:3] == (0, 0, [0])
        # While the loop works on frame 0 the detector is already on frame 1, and no further.
        for _ in range(500):
            if started == [0, 1]:
                break
            threading.Event().wait(.005)
        assert started == [0, 1]
        gate.set()
        assert [row[0] for row in frames] == [1, 2, 3]


def test_two_detector_sessions_work_two_frames_ahead_and_frames_stay_in_order():
    class Session:
        def __init__(self, name):
            self.name, self.busy, self.seen = name, False, []

        def detect(self, frame):
            assert not self.busy          # a session is never used by two threads at once
            self.busy = True
            threading.Event().wait(.002 * (frame % 3))
            self.seen.append(frame)
            self.busy = False
            return [frame]

    sessions = [Session("ball"), Session("prefetch")]
    pool = DetectorPool(sessions)
    with ThreadPoolExecutor(max_workers=2) as executor:
        frames = form_frames(Capture(12), 1, pool.detect, executor, ahead=2)
        assert next(frames)[:3] == (0, 0, [0])
        for _ in range(500):
            if len(sessions[0].seen) + len(sessions[1].seen) == 3:
                break
            threading.Event().wait(.005)
        # Frames 1 and 2 are read while the loop works on frame 0, and no further.
        assert sorted(sessions[0].seen + sessions[1].seen) == [0, 1, 2]
        assert [(frame_no, objects) for frame_no, _, objects, _ in frames] == [(n, [n]) for n in range(1, 12)]
    assert sorted(sessions[0].seen + sessions[1].seen) == list(range(12))


def test_a_decoder_error_reaches_the_frame_loop_and_closing_stops_the_decoder():
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(RuntimeError, match="decoder broke"):
            list(form_frames(Capture(9, fail_at=3), 1, lambda frame_no, frame: [], executor))
        capture = Capture(10_000)
        frames = form_frames(capture, 1, lambda frame_no, frame: [], executor)
        next(frames)
        frames.close()            # as the analyzer does before releasing the capture
        capture.released = True   # a read after this would fail the assertion in Capture.read
        assert capture.index < 20  # read ahead by a few frames only
    assert not [t for t in threading.enumerate() if t.name == "ballform-form-decode"]


def test_idle_schedule_skips_only_after_arms_and_ball_have_been_down_for_a_while():
    schedule = IdleSchedule(stride=2)
    fps, wanted = 30, []
    for index in range(60):
        wanted.append(schedule.wanted())
        ran = wanted[-1]
        schedule.observe(index / fps, pose(wrist_y=.6), ball(.7) if ran else None, ran)
    first_skip = wanted.index(False)
    # Full rate for IDLE_AFTER_S of quiet frames, then every second frame.
    assert first_skip == round(IDLE_AFTER_S * fps) + 1
    assert wanted[first_skip:first_skip + 6] == [False, True, False, True, False, True]
    assert schedule.skipped == wanted.count(False)


@pytest.mark.parametrize("landmarks, seen_ball", [
    (pose(wrist_y=.3), ball(.7)),    # a wrist above the shoulders: the raise or the follow-through
    (pose(wrist_y=.6), ball(.2)),    # the ball above the shoulders: in flight
    (pose(wrist_y=.6), None),        # the detector saw no ball: it cannot be called low
    (None, ball(.7)),                # no pose: nothing to judge the frame by
])
def test_idle_schedule_returns_to_every_frame_at_once(landmarks, seen_ball):
    schedule = IdleSchedule(stride=2)
    for index in range(40):
        ran = schedule.wanted()
        schedule.observe(index / 30, pose(wrist_y=.6), ball(.7) if ran else None, ran)
    assert schedule.skipped > 5
    schedule.observe(40 / 30, landmarks, seen_ball, True)
    after = []
    for index in range(41, 41 + round(IDLE_AFTER_S * 30)):
        after.append(schedule.wanted())
        schedule.observe(index / 30, landmarks, seen_ball, True)
    assert all(after)


def test_a_skipped_frame_does_not_forget_where_the_ball_was():
    schedule = IdleSchedule(stride=2)
    wanted = []
    for index in range(60):
        wanted.append(schedule.wanted())
        ran = wanted[-1]
        schedule.observe(index / 30, pose(wrist_y=.6), ball(.7) if ran else None, ran)
    assert wanted[-6:].count(True) == 3   # every second frame, and it stays idle across the skipped ones


def test_schedule_skips_frames_in_the_frame_source():
    schedule = IdleSchedule(stride=2, idle_after_s=0.)
    detected = []
    with ThreadPoolExecutor(max_workers=1) as executor:
        rows = []
        for frame_no, _, objects, _ in form_frames(Capture(8), 1, lambda _, f: detected.append(f) or [f], executor, schedule):
            rows.append(objects)
            schedule.observe(frame_no / 30, pose(wrist_y=.6), ball(.7) if objects is not None else None,
                             objects is not None)
    # Frames 0 and 1 are submitted before anything is known; 2 after frame 0 was seen quiet.
    assert rows == [[0], [1], None, [3], None, [5], None, [7]]
    assert detected == [0, 1, 3, 5, 7]


def test_running_median_matches_the_frame_by_frame_one():
    def reference(values, radius):
        out = np.full_like(values, np.nan)
        for i in range(len(values)):
            window = values[max(0, i - radius): i + radius + 1]
            if np.isfinite(window).any():
                out[i] = np.nanmedian(window, axis=0)
        return out

    rng = np.random.default_rng(3)
    for trial in range(60):
        values = rng.normal(size=(int(rng.integers(0, 40)), 2))
        values[rng.random(len(values)) < rng.choice([0, .2, .6, 1.])] = np.nan   # frames with no pose
        if trial % 3 == 0:
            values[rng.random(values.shape) < .2] = np.nan
        for radius in (1, 2):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # all-NaN windows
                expected = reference(values, radius)
            assert np.array_equal(_smooth(values, radius), expected, equal_nan=True)


class FakeDetector:
    backend, compute_units = "mlx", "CPUAndGPU"

    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [(1, .9, (.1, .1, .2, .2)), int(frame)]


def test_detections_are_reused_for_the_same_file_only(tmp_path, monkeypatch):
    import app.form_loop as form_loop
    searches = []
    monkeypatch.setattr(form_loop, "fixed_hoop_candidates",
                        lambda path, detector: searches.append(path) or ([(.5, (0., 0., .1, .1))], {"hoops": 1}))
    monkeypatch.setattr(DetectionMemo, "_last", None)
    first, second = tmp_path / "a.mp4", tmp_path / "b.mp4"
    first.write_bytes(b"one clip")
    second.write_bytes(b"another clip")
    detector = FakeDetector()
    memo = DetectionMemo.for_clip(first, detector)
    assert [memo.detect(detector, n, n) for n in (0, 1, 2)] == [[(1, .9, (.1, .1, .2, .2)), n] for n in (0, 1, 2)]
    assert memo.hoop_search(first, detector) == ([(.5, (0., 0., .1, .1))], {"hoops": 1})
    assert (detector.calls, memo.reused) == (3, 0)

    copy = tmp_path / "copy.mp4"     # the same upload under another job's name
    copy.write_bytes(b"one clip")
    again = DetectionMemo.for_clip(copy, detector)
    assert [again.detect(detector, n, n) for n in (0, 1, 2, 3)][:3] == [[(1, .9, (.1, .1, .2, .2)), n] for n in (0, 1, 2)]
    again.hoop_search(copy, detector)
    assert (detector.calls, again.reused, len(searches)) == (4, 3, 1)   # only the frame not seen before ran

    other = DetectionMemo.for_clip(second, detector)
    other.detect(detector, 0, 0)
    assert (detector.calls, other.reused) == (5, 0)
    assert DetectionMemo.for_clip(first, detector).frames == {}   # one clip is kept


def test_detections_are_not_shared_across_detector_backends(tmp_path, monkeypatch):
    monkeypatch.setattr(DetectionMemo, "_last", None)
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"one clip")
    detector = FakeDetector()
    memo = DetectionMemo.for_clip(clip, detector)
    memo.detect(detector, 0, 0)
    detector.backend = "coreml"      # the MLX port failed and the detector fell back
    assert memo.detect(detector, 1, 1) == [(1, .9, (.1, .1, .2, .2)), 1]
    assert DetectionMemo.for_clip(clip, detector).frames == {}


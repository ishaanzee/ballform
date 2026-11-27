from types import SimpleNamespace

import numpy as np
import pytest

import app.vision as vision_module
from app.ball_select import CandidateCourtVision, StaticBallFilter, candidates_from, select, wrists_of
from app.models import Detection, PoseFrame
from app.pose import TorchPose

FPS = 30.0
SIZE = (1000, 600)


def ball(frame, x, y, confidence=.8, radius=.01):
    return Detection(frame, frame / FPS, x, y, confidence, radius)


def player(wrist):
    """A pose with a 100 px torso and both wrists at ``wrist`` (normalized)."""
    marks = {"left_shoulder": (.5, .3, .9), "right_shoulder": (.52, .3, .9),
             "left_hip": (.5, .3 + 100 / SIZE[1], .9), "right_hip": (.52, .3 + 100 / SIZE[1], .9),
             "left_wrist": (*wrist, .9), "right_wrist": (*wrist, .9)}
    return PoseFrame(0, 0.0, marks)


def still_filter(frames=12, at=(.3, .05), wrists=()):
    """A filter that has seen a candidate at ``at`` on every one of ``frames`` frames."""
    static = StaticBallFilter()
    static.size = SIZE
    for frame in range(frames):
        static.observe(frame / FPS, [ball(frame, *at)], list(wrists))
    return static


def test_still_hand_free_candidate_is_static_after_three_tenths_of_a_second():
    static = still_filter(frames=10)
    assert static.is_static(ball(10, .3, .05), 10 / FPS)
    assert not still_filter(frames=8).is_static(ball(8, .3, .05), 8 / FPS)
    # A candidate a ball radius away is a different object.
    assert not static.is_static(ball(10, .3 + .01, .05), 10 / FPS)


def test_short_detection_gaps_do_not_break_a_static_run():
    static = StaticBallFilter()
    static.size = SIZE
    for frame in range(12):
        static.observe(frame / FPS, [] if frame in (4, 5) else [ball(frame, .3, .05)], [])
    assert static.is_static(ball(12, .3, .05), 12 / FPS)
    static.reset()
    assert not static.is_static(ball(12, .3, .05), 12 / FPS)


def test_ball_held_near_a_wrist_or_at_the_rim_is_never_static():
    hand = wrists_of([player((.3, .05))], *SIZE)
    assert hand and hand[0][2] == pytest.approx(100)
    held = still_filter(wrists=hand)
    assert not held.is_static(ball(12, .3, .05), 12 / FPS, hand)
    rim = (.28, .04, .32, .06)
    assert not still_filter().is_static(ball(12, .3, .05), 12 / FPS, [], [rim])
    assert not still_filter().is_static(ball(12, .3, .05), 12 / FPS, [], [], category=2)
    far_hand = wrists_of([player((.6, .6))], *SIZE)
    assert still_filter(wrists=far_hand).is_static(ball(12, .3, .05), 12 / FPS, far_hand)


def test_static_candidate_loses_to_a_moving_one_and_does_not_gate_it():
    static = still_filter()
    lock = ball(11, .3, .05, confidence=.85)
    real = ball(12, .7, .4, confidence=.6)
    found = [(ball(12, .3, .05, confidence=.85), 0, 1), (real, 1, 1)]
    # The frame loop's gate keeps the lock: the real ball jumped too far for its confidence.
    assert select([f[0] for f in found], lock, None, 12, 12 / FPS).x == pytest.approx(.3)
    assert static.choose(found, lock, None, 12, 12 / FPS, [], []) is real
    # Nothing but the still object: no ball rather than the lock.
    assert static.choose(found[:1], lock, None, 12, 12 / FPS, [], []) is None


def test_select_matches_the_frame_loop_gate():
    previous, prior = ball(10, .5, .5, .7), ball(9, .48, .5, .7)
    near, far = ball(11, .53, .5, .5), ball(11, .9, .1, .8)
    assert select([far, near], previous, prior, 11, 11 / FPS) is near
    assert select([ball(11, .9, .1, .9), near], previous, prior, 11, 11 / FPS).x == pytest.approx(.53)
    assert select([far], None, None, 11, 11 / FPS) is far
    assert select([], previous, prior, 11, 11 / FPS) is None


def test_candidates_map_side_crops_like_the_frame_loop():
    found = candidates_from([(0, 0, 1000, 600, [(1, .9, (.45, .45, .55, .55)), (4, .9, (.1, .1, .2, .2))]),
                             (400, 0, 1000, 600, [(1, .5, (.0, .5, .1, .6))])], 1000, 600, 3, .1)
    assert [(index, category) for _, index, category in found] == [(0, 1), (1, 1)]
    assert found[0][0].x == pytest.approx(.5) and found[0][0].radius == pytest.approx(.05)
    assert found[1][0].x == pytest.approx(.43) and found[1][0].y == pytest.approx(.55)


class _Pose:
    def predict(self, source, **kwargs):
        return [SimpleNamespace(boxes=None, keypoints=None)]


def _vision(monkeypatch, detector, static_filter=None):
    monkeypatch.setattr(vision_module, "BasketballDetector", type(detector))
    return CandidateCourtVision(TorchPose(_Pose(), "mps"), detector, "mps", "courtside",
                                static_filter=static_filter)


def test_candidates_are_kept_and_the_choice_is_unchanged_without_the_filter(monkeypatch):
    class Detector:
        def detect(self, frame):
            return [(1, .5, (.45, .45, .55, .55))]

    objects = [(4, .9, (.2, .2, .3, .6)), (1, .6, (.1, .1, .12, .12))]
    frame = np.zeros((600, 1000, 3), dtype=np.uint8)
    previous = ball(0, .3, .5, .7)
    vision = _vision(monkeypatch, Detector())
    plain = vision_module.CourtVision(TorchPose(_Pose(), "mps"), Detector(), "mps", "courtside")
    try:
        _, _, chosen = vision.detect(frame, 1, 1 / FPS, previous, prefetched_objects=objects)
        _, _, expected = plain.detect(frame, 1, 1 / FPS, previous, prefetched_objects=objects)
    finally:
        vision.close()
        plain.close()
    # Full frame, both side crops (no full-frame ball reached .65) and, on this fixed
    # camera, the native crop around the previous ball.
    assert [c[4] for c in vision.ball_candidates] == [0, 1, 2, 4]
    assert chosen == expected and chosen.x == pytest.approx(.3)
    assert vision.forced_side_crop_frames == 0


def test_a_static_full_frame_ball_runs_the_side_crops(monkeypatch):
    class Detector:
        def __init__(self):
            self.calls = 0

        def detect(self, frame):
            self.calls += 1
            return [(1, .6, (.45, .45, .55, .55))] if frame.shape[1] == 600 else []

    detector = Detector()
    static = StaticBallFilter()
    vision = _vision(monkeypatch, detector, static)
    lock = (1, .9, (.295, .04, .305, .06))
    frame = np.zeros((600, 1000, 3), dtype=np.uint8)
    try:
        for frame_no in range(12):
            vision.detect(frame, frame_no, frame_no / FPS, prefetched_objects=[(4, .9, (.6, .2, .7, .6)), lock])
            if frame_no == 8:
                # Not still for 0.3 s yet: the confident full-frame ball skips the side crops.
                assert vision.forced_side_crop_frames == 0 and detector.calls == 0
        _, _, chosen = vision.detect(frame, 12, 12 / FPS, ball(11, .3, .05, .9), ball(10, .3, .05, .9),
                                     prefetched_objects=[(4, .9, (.6, .2, .7, .6)), lock])
    finally:
        vision.close()
    assert vision.forced_side_crop_frames >= 1 and detector.calls >= 2
    assert chosen is not None and chosen.confidence == pytest.approx(.6)
    assert vision.static_choice_frames >= 1


def test_saved_candidates_round_trip_and_old_runs_without_them_still_score(tmp_path):
    from app.analyzer import load_scoring_inputs, save_scoring_inputs, score_clip

    old = {"fps": 30.0, "width": 1000, "height": 600, "total": 30, "frame_no": 29, "analyzed_fps": 30.0,
           "stride": 1, "mode": "form", "handedness": "right", "profile": "courtside", "rim": None,
           "rim_marked": False, "auto_rim": False, "tracked_rims": {}, "cut_frames": [], "balls": [],
           "poses": [], "player_frames": [], "flows": {}, "flow_rims": {}, "calibration": None,
           "court_landmarks": None, "game_mode": False}
    assert score_clip(dict(old), None, tmp_path / "input.mp4")["shots"] == []
    path = tmp_path / "scoring_inputs.pkl.gz"
    save_scoring_inputs({**old, "ball_candidates": {3: [(.5, .5, .9, .01, 0), (.43, .55, .5, .01, 1)]}}, path)
    saved = load_scoring_inputs(path)
    assert saved["ball_candidates"][3][1] == (.43, .55, .5, .01, 1)
    assert score_clip(saved, None, tmp_path / "input.mp4")["shots"] == []


def test_moving_balls_are_chosen_like_plain_court_vision_with_the_filter_on_or_off(monkeypatch):
    class Detector:
        t = 0

        def detect(self, frame):
            # Side crops: one ball that moves every frame.
            x = .3 + .02 * self.t
            return [(1, .55, (x, .6, x + .02, .62))]

    def full_frame(f):
        x = .2 + .03 * f
        # A confident ball skips the side crops; a weaker one runs them.
        return [(4, .9, (.6, .2, .7, .6)), (1, .7 if f % 3 == 0 else .5, (x, .5, x + .02, .52)),
                (1, .4, (.8 - .02 * f, .3, .82 - .02 * f, .32))]

    detector = Detector()
    frame = np.zeros((600, 1000, 3), dtype=np.uint8)
    plain_off_on = [_vision(monkeypatch, detector), _vision(monkeypatch, detector, StaticBallFilter())]
    plain_off_on.insert(0, vision_module.CourtVision(TorchPose(_Pose(), "mps"), detector, "mps", "courtside"))
    chosen = []
    try:
        for vision in plain_off_on:
            previous = prior = None
            run = []
            for f in range(15):
                detector.t = f
                _, _, picked = vision.detect(frame, f, f / FPS, previous, prior, prefetched_objects=full_frame(f))
                run.append(picked)
                if picked:
                    prior, previous = previous, picked
            chosen.append(run)
    finally:
        for vision in plain_off_on:
            vision.close()
    assert chosen[0] == chosen[1] == chosen[2]
    # The side crops ran on the weak-ball frames, so their balls were candidates too.
    assert len(plain_off_on[0].side_crop_ball_candidates) == 10
    assert any(c[4] > 0 for c in plain_off_on[2].ball_candidates)
    assert plain_off_on[2].static_choice_frames == 0 and plain_off_on[2].forced_side_crop_frames == 0


def test_frames_skipped_for_no_players_are_not_counted_as_forced_side_crops(monkeypatch):
    class Detector:
        def detect(self, frame):
            return []

    monkeypatch.setattr(vision_module, "BasketballDetector", Detector)
    vision = CandidateCourtVision(TorchPose(_Pose(), "mps"), Detector(), "mps", "moving",
                                  static_filter=StaticBallFilter())
    lock = (1, .9, (.295, .04, .305, .06))
    frame = np.zeros((600, 1000, 3), dtype=np.uint8)
    try:
        for frame_no in range(14):
            # No player box: vision.CourtVision.detect returns before the side crops.
            _, _, chosen = vision.detect(frame, frame_no, frame_no / FPS, prefetched_objects=[lock])
            assert chosen is None
    finally:
        vision.close()
    assert vision.forced_side_crop_frames == 0
    assert [c[4] for c in vision.ball_candidates] == [0]


def test_filter_is_on_for_every_profile_and_the_switch_turns_it_off(monkeypatch):
    from app.ball_select import ENV, enabled

    monkeypatch.delenv(ENV, raising=False)
    assert enabled("courtside") and enabled("elevated") and enabled("moving") and enabled()
    monkeypatch.setenv(ENV, "1")
    assert enabled("moving") and enabled()
    monkeypatch.setenv(ENV, "0")
    assert not enabled("courtside") and not enabled("moving") and not enabled()


def test_a_faint_native_ball_does_not_start_a_track_with_the_filter_on():
    static = StaticBallFilter()
    static.size = SIZE
    faint, sure = ball(12, .7, .4, confidence=.5), ball(12, .2, .2, confidence=.7)
    # Region kinds 3 and 4 are a fixed camera's native crops.
    assert static.choose([(faint, 3, 1)], None, None, 12, 12 / FPS, [], []) is None
    assert static.choose([(faint, 1, 1)], None, None, 12, 12 / FPS, [], []) is faint
    assert static.choose([(faint, 4, 1), (sure, 4, 1)], None, None, 12, 12 / FPS, [], []) is sure
    # Beside the tracker's ball it continues the track.
    assert static.choose([(faint, 3, 1)], ball(11, .69, .4), None, 12, 12 / FPS, [], []) is faint

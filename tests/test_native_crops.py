from types import SimpleNamespace

import numpy as np
import pytest

import app.vision as vision_module
from app import native_crops
from app.models import Detection
from app.native_crops import BALL, HOOP, HoopMemory, plan, predicted_ball, to_frame, window
from app.pose import TorchPose

FPS = 30.0
W, H = 1920, 1080
HOOP_BOX = (.80, .30, .83, .32)
FAR_HOOP = (.10, .30, .13, .32)


def ball(frame, x, y, confidence=.8, radius=.005):
    return Detection(frame, frame / FPS, x, y, confidence, radius)


def test_window_is_a_source_resolution_square_kept_inside_the_frame():
    assert window(.5, .5, W, H) == (640, 220, 1280, 860)
    assert window(.99, .02, W, H) == (1280, 0, 1920, 640)
    assert window(0., 1., W, H) == (0, 440, 640, 1080)
    # A frame shorter than the detector input gives all of its height.
    assert window(.5, .5, 854, 480) == (107, 0, 747, 480)


def test_crop_boxes_map_back_to_the_frame():
    box = to_frame((.5, .5, .75, 1.), (1280, 0, 1920, 640), W, H)
    assert box == pytest.approx((1600 / W, 320 / H, 1760 / W, 640 / H))


def test_a_hoop_is_steady_after_three_sightings_and_known_hoops_are_added():
    memory = HoopMemory()
    memory.observe([HOOP_BOX])
    memory.observe([HOOP_BOX, (.40, .70, .43, .72)])  # a one-off false rim
    assert memory.steady() == []
    memory.observe([(.801, .301, .831, .321)])
    assert len(memory.steady()) == 1 and memory.steady()[0] == pytest.approx(HOOP_BOX, abs=.002)
    # A hoop found before the frame loop counts at once, unless it is one already seen.
    assert memory.steady([FAR_HOOP, HOOP_BOX])[1:] == [FAR_HOOP]
    memory.reset()
    assert memory.steady() == []


def test_ball_is_predicted_at_constant_velocity_while_the_tracker_holds_it():
    assert predicted_ball(ball(10, .5, .5), ball(9, .48, .51), 11, 11 / FPS) == pytest.approx((.52, .49))
    # Two analyzed frames on: twice the step.
    assert predicted_ball(ball(10, .5, .5), ball(9, .48, .51), 12, 12 / FPS) == pytest.approx((.54, .48))
    assert predicted_ball(ball(10, .5, .5), None, 11, 11 / FPS) == (.5, .5)
    assert predicted_ball(ball(10, .98, .5), ball(9, .9, .5), 11, 11 / FPS) == pytest.approx((1., .5))
    assert predicted_ball(ball(10, .5, .5), None, 19, 19 / FPS) is None
    assert predicted_ball(None, None, 3, .1) is None


def test_crops_are_planned_only_for_what_the_full_frame_missed():
    hoop_region = window(.815, .31, W, H)
    # Ball and rim both seen: nothing to do.
    assert plan(W, H, [HOOP_BOX], [HOOP_BOX], False, ball(1, .5, .5), (.5, .5)) == []
    # The rim was not boxed: the hoop crop is wanted for the rim.
    assert plan(W, H, [HOOP_BOX], [], False, ball(1, .5, .5), (.5, .5)) == [(HOOP, hoop_region, True)]
    # The ball is missing: the hoop crop and one around the prediction.
    assert plan(W, H, [HOOP_BOX], [HOOP_BOX], True, ball(1, .3, .5), (.3, .5)) == [
        (HOOP, hoop_region, False), (BALL, window(.3, .5, W, H), False)]
    # A prediction well inside the hoop crop needs no crop of its own; with no recent ball there is none.
    assert plan(W, H, [HOOP_BOX], [HOOP_BOX], True, ball(1, .8, .35), (.8, .35)) == [(HOOP, hoop_region, False)]
    assert plan(W, H, [HOOP_BOX], [HOOP_BOX], True, ball(1, .3, .5), None) == [(HOOP, hoop_region, False)]
    # No hoop known yet: only the ball crop.
    assert plan(W, H, [], [], True, ball(1, .3, .5), (.3, .5)) == [(BALL, window(.3, .5, W, H), False)]


def test_the_hoop_crop_goes_to_the_hoop_nearest_the_last_ball():
    hoops = [FAR_HOOP, HOOP_BOX]  # most seen first
    assert plan(W, H, hoops, [], True, None, None)[0][1] == window(.115, .31, W, H)
    assert plan(W, H, hoops, [], True, ball(1, .7, .5), None)[0][1] == window(.815, .31, W, H)


class _Pose:
    def predict(self, source, **kwargs):
        return [SimpleNamespace(boxes=None, keypoints=None)]


class _Detector:
    """Answers each crop by its size: 640 px squares are native crops, the rest side crops."""

    def __init__(self, native=(), side=()):
        self.native, self.side, self.shapes = list(native), list(side), []

    def detect(self, frame):
        self.shapes.append(frame.shape[:2])
        return self.native if frame.shape[:2] == (640, 640) else self.side


def _vision(monkeypatch, detector, profile="courtside"):
    monkeypatch.setattr(vision_module, "BasketballDetector", type(detector))
    return vision_module.CourtVision(TorchPose(_Pose(), "mps"), detector, "mps", profile)


FRAME = np.zeros((H, W, 3), dtype=np.uint8)
PLAYER = (4, .9, (.4, .4, .45, .7))


def test_fixed_camera_reads_native_crops_at_the_hoop_and_the_predicted_ball(monkeypatch):
    # In every native crop: a ball at its centre and a rim to its upper left.
    detector = _Detector(native=[(1, .5, (.49, .49, .51, .51)), (10, .8, (.20, .20, .26, .23))])
    vision = _vision(monkeypatch, detector)
    try:
        _, _, chosen = vision.detect(FRAME, 1, 1 / FPS, ball(0, .3, .6), prefetched_objects=[PLAYER],
                                     rims=[HOOP_BOX])
    finally:
        vision.close()
    assert detector.shapes == [(1080, 1152), (1080, 1152), (640, 640), (640, 640)]
    assert vision.ball_region_kinds == [0, 1, 2, HOOP, BALL]
    assert vision.ball_regions[3][:4] == window(.815, .31, W, H) and vision.ball_regions[4][:4] == window(.3, .6, W, H)
    # The ball crop's ball lands on the prediction, in full-frame coordinates, 12.8 px wide.
    assert chosen is not None and (chosen.x, chosen.y) == pytest.approx((.3, .6), abs=1e-3)
    assert chosen.radius == pytest.approx(6.4 / W)
    assert (vision.native_crop_frames, vision.native_crops, vision.native_ball_selected_frames) == (1, 2, 1)
    # The hoop crop's rim, which the full frame did not box, is this frame's rim.
    x1, y1, _, _ = window(.815, .31, W, H)
    assert vision.native_rim_frames == 1 and len(vision.rims) == 1
    assert vision.rims[0][1] == pytest.approx(((x1 + .20 * 640) / W, (y1 + .20 * 640) / H,
                                               (x1 + .26 * 640) / W, (y1 + .23 * 640) / H))


def test_a_faint_native_ball_continues_a_track_but_does_not_start_one(monkeypatch):
    def chosen_with(confidence, previous):
        detector = _Detector(native=[(1, confidence, (.49, .49, .51, .51))])
        vision = _vision(monkeypatch, detector)
        try:
            return vision.detect(FRAME, 30, 30 / FPS, previous, prefetched_objects=[PLAYER], rims=[HOOP_BOX])[2]
        finally:
            vision.close()

    # No ball for a second: only the hoop crop runs, and its faint ball is not taken up.
    assert chosen_with(.5, ball(0, .3, .6)) is None
    assert chosen_with(.5, None) is None
    # As confident as a ball that ends the search, it is.
    assert chosen_with(.7, None).x == pytest.approx(.815, abs=2e-3)
    # With the tracker's ball a frame old, a faint one beside it continues the track.
    assert chosen_with(.5, ball(29, .3, .6)).x == pytest.approx(.3, abs=1e-3)


def test_a_full_frame_rim_is_kept_and_a_found_ball_skips_the_crops(monkeypatch):
    detector = _Detector(native=[(10, .9, (.47, .48, .53, .52))])
    vision = _vision(monkeypatch, detector)
    rim = (10, .7, HOOP_BOX)
    try:
        for frame_no in range(3):  # ball and rim in the full frame: no crops at all
            vision.detect(FRAME, frame_no, frame_no / FPS, prefetched_objects=[PLAYER, rim, (1, .9, (.5, .5, .51, .52))])
        assert detector.shapes == [] and vision.native_crop_frames == 0
        # The hoop is steady now. With the ball gone its crop runs, and the full frame's rim box stands.
        vision.detect(FRAME, 3, 3 / FPS, prefetched_objects=[PLAYER, rim])
        assert detector.shapes[-1] == (640, 640) and vision.rims == [(.7, HOOP_BOX)]
        # The rim hidden but the ball seen: one crop, for the rim.
        calls = len(detector.shapes)
        vision.detect(FRAME, 4, 4 / FPS, prefetched_objects=[PLAYER, (1, .9, (.5, .5, .51, .52))])
        assert detector.shapes[calls:] == [(640, 640)] and vision.native_rim_frames == 1
        assert vision.rims[0][1] == pytest.approx(HOOP_BOX, abs=.01)
    finally:
        vision.close()


def test_a_ball_found_in_a_side_crop_leaves_only_crops_wanted_for_the_rim(monkeypatch):
    detector = _Detector(side=[(1, .8, (.5, .5, .51, .52))])
    vision = _vision(monkeypatch, detector)
    try:
        vision.detect(FRAME, 1, 1 / FPS, ball(0, .3, .6), prefetched_objects=[PLAYER, (10, .7, HOOP_BOX)],
                      rims=[HOOP_BOX])
    finally:
        vision.close()
    assert detector.shapes == [(1080, 1152), (1080, 1152)] and vision.native_crops == 0


def test_a_moving_camera_gets_no_native_crops(monkeypatch):
    detector = _Detector(native=[(1, .9, (.49, .49, .51, .51))])
    vision = _vision(monkeypatch, detector, "moving")
    try:
        _, _, chosen = vision.detect(FRAME, 1, 1 / FPS, ball(0, .3, .6), prefetched_objects=[PLAYER],
                                     rims=[HOOP_BOX])
    finally:
        vision.close()
    assert vision.hoops is None and detector.shapes == [(1080, 1152), (1080, 1152)]
    assert chosen is None and vision.ball_region_kinds == [0, 1, 2]
    assert native_crops.NATIVE_KINDS == {HOOP, BALL}

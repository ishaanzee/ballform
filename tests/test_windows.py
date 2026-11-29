from concurrent.futures import ThreadPoolExecutor

import pytest

from app import windows
from app.analyzer import _FrameFeed, _ReadAhead, _review_frames, _sampled_frames
from app.basketball import RIM_CLASS
from app.windows import (Ball, ScanFrame, analyzed_frames, candidate, find, inside, marked, plan, review_index, rising,
                         scan_frame, scan_step, source_frame, steady_hoops, timeline, without_still)

FPS = 30.0
ASPECT = 16 / 9
RIM = (.48, .30, .52, .32)  # 0.04 wide: one rim width is 0.04 of the width, 0.071 of the height
PADS = dict(lead_s=4., tail_s=3., merge_gap_s=1.5)


def seen(frame=0, balls=(), rims=(RIM,)):
    return ScanFrame(frame, list(balls), list(rims))


def ball(x, y, confidence=.8, radius=.01, in_basket=False):
    """A ball 0.02 of the width across by default: half the test rim's width, as at the rim."""
    return Ball(x, y, confidence, radius, in_basket)


def test_scan_reads_balls_and_rims_from_detector_objects():
    objects = [(1, .8, (.10, .20, .12, .24)),      # ball
               (1, .27, (.50, .50, .52, .54)),     # a ball below the scan's floor
               (2, .5, (.49, .30, .51, .34)),      # ball in basket
               (6, .6, (.3, .3, .4, .7)),          # jump shot: a player class, nothing to the scan
               (RIM_CLASS, .9, RIM)]
    frame = scan_frame(12, objects, ASPECT)
    assert frame.frame == 12
    assert [(round(b.x, 2), round(b.y, 2), b.in_basket) for b in frame.balls] == [(.11, .22, False), (.5, .32, True)]
    # Radius: half the box's longer side in frame widths (0.04 of the height is 0.0225 of the width).
    assert frame.balls[0].radius == pytest.approx(.01125)
    assert frame.rims == [RIM]


def test_a_ball_beside_on_or_above_the_rim_is_a_candidate():
    assert candidate(seen(balls=[ball(.50, .31)]), ASPECT) == "ball_at_rim"
    # Up to two rim widths to the side, four above the box and half of one below it.
    assert candidate(seen(balls=[ball(.575, .31)]), ASPECT) == "ball_at_rim"
    assert candidate(seen(balls=[ball(.59, .31)]), ASPECT) is None
    assert candidate(seen(balls=[ball(.50, .03)]), ASPECT) == "ball_at_rim"
    assert candidate(seen(balls=[ball(.50, .005)]), ASPECT) is None
    assert candidate(seen(balls=[ball(.50, .35)]), ASPECT) == "ball_at_rim"
    assert candidate(seen(balls=[ball(.50, .37)]), ASPECT) is None


def test_a_ball_at_another_depth_than_the_rim_is_not_at_it():
    # A far ball seen over the near hoop is a small fraction of the rim's width; a near ball in
    # front of a far hoop is wider than the rim.
    assert candidate(seen(balls=[ball(.50, .25, radius=.005)]), ASPECT) is None
    assert candidate(seen(balls=[ball(.50, .25, radius=.0065)]), ASPECT) == "ball_at_rim"
    assert candidate(seen(balls=[ball(.50, .25, radius=.0195)]), ASPECT) == "ball_at_rim"
    assert candidate(seen(balls=[ball(.50, .25, radius=.021)]), ASPECT) is None


def test_with_no_rim_in_view_only_the_ball_in_basket_class_marks_a_frame():
    assert candidate(seen(balls=[ball(.5, .2)], rims=()), ASPECT) is None
    assert candidate(seen(balls=[ball(.5, .2, in_basket=True)], rims=()), ASPECT) == "ball_in_basket"


def test_a_fixed_cameras_steady_hoop_counts_on_frames_that_do_not_box_it():
    frames = [seen(i * 3, rims=(RIM,) if i < 10 else ()) for i in range(20)]
    frames += [seen(60, balls=[ball(.5, .25)], rims=())]
    assert steady_hoops(frames) == [pytest.approx(RIM)]
    assert marked(frames, ASPECT, FPS, fixed_camera=True) == {60: "ball_at_rim"}
    # A camera that pans has no steady hoops: the ball is at a rim only where one is boxed.
    assert marked(frames, ASPECT, FPS, fixed_camera=False) == {}
    # A rim boxed on fewer frames than a second of video is not steady.
    assert steady_hoops(frames[5:]) == []


def test_a_ball_that_never_moves_is_scenery_on_a_fixed_camera():
    # An empty net read as a ball in the basket on 20 scanned frames over 19 s, and one real make.
    net = ball(.50, .33, confidence=.35, radius=.02, in_basket=True)
    frames = [seen(i * 30, balls=[net]) for i in range(20)]
    frames.append(seen(303, balls=[net, ball(.51, .27, in_basket=False)]))
    frames.sort(key=lambda item: item.frame)
    kept = without_still(frames, ASPECT, FPS)
    assert sum(len(item.balls) for item in kept) == 1
    assert marked(frames, ASPECT, FPS, fixed_camera=True) == {303: "ball_at_rim"}
    # Without the camera being fixed nothing says the net is scenery.
    assert len(marked(frames, ASPECT, FPS, fixed_camera=False)) == 21
    # Seen as often but within a few seconds (a ball held before a free throw): not scenery.
    held = [seen(i * 3, balls=[ball(.3, .6)], rims=()) for i in range(20)]
    assert without_still(held, ASPECT, FPS) is held


def flight(ys, x=.3, step=3, radius=.008):
    return [seen(index * step, balls=[ball(x + .01 * index, y, radius=radius)], rims=()) for index, y in enumerate(ys)]


def test_a_ball_rising_five_diameters_is_marked():
    # A ball 0.016 of the width across: five diameters is 0.08 of the width, 0.142 of the height.
    shot = flight([.60, .55, .50, .46, .43, .41, .40, .41, .44])
    assert rising(shot, ASPECT, FPS) == [12, 15, 18, 21, 24]
    dribble = flight([.60, .55, .52, .55, .60, .55, .52, .55, .60])
    assert rising(dribble, ASPECT, FPS) == []
    passed = [seen(i * 3, balls=[ball(.2 + .04 * i, .5, radius=.008)], rims=()) for i in range(9)]
    assert rising(passed, ASPECT, FPS) == []


def test_a_rise_is_measured_on_one_followed_ball():
    # A ball lying on the floor and another held overhead are not one ball that rose.
    still = [seen(i * 3, balls=[ball(.3, .70), ball(.5, .40)], rims=()) for i in range(9)]
    assert rising(still, ASPECT, FPS) == []
    # A ball lost for longer than the follow gap starts over.
    lost = flight([.60, .55]) + [seen(6 + i * 3, rims=()) for i in range(5)] + [seen(21, balls=[ball(.34, .40)], rims=())]
    assert rising(lost, ASPECT, FPS) == []


def test_a_rising_ball_marks_frames_only_on_a_fixed_camera():
    shot = flight([.60, .55, .50, .46, .43, .41, .40])
    assert marked(shot, ASPECT, FPS, fixed_camera=False) == {}
    assert marked(shot, ASPECT, FPS, fixed_camera=True) == {12: "ball_rising", 15: "ball_rising", 18: "ball_rising"}


def test_marks_are_padded_clamped_and_merged_into_windows():
    # 4 s before and 3 s after each mark, at 30 fps.
    assert plan([300], 3000, FPS, **PADS) == [(180, 391)]
    # Marks from one shot share a window; a mark within the merge gap of it extends it.
    assert plan([300, 310, 330], 3000, FPS, **PADS) == [(180, 421)]
    # The second mark's window starts 45 frames (1.5 s) after the first one ends: merged.
    assert plan([300, 556], 3000, FPS, **PADS) == [(180, 647)]
    assert plan([300, 557], 3000, FPS, **PADS) == [(180, 391), (437, 648)]
    # Clamped to the video at both ends.
    assert plan([30, 2990], 3000, FPS, **PADS) == [(0, 121), (2870, 3000)]
    assert plan([], 3000, FPS, **PADS) == []
    # The defaults are the module's paddings.
    lead, tail = round(windows.LEAD_S * FPS), round(windows.TAIL_S * FPS)
    assert plan([300], 3000, FPS) == [(300 - lead, 300 + tail + 1)]


def test_window_starts_fall_on_analyzed_frames():
    # 60 fps footage is analyzed every second frame; a start is moved back onto one.
    (start, end), = plan([601], 6000, 60., stride=2, **PADS)
    assert start == 360 and start % 2 == 0 and end == 782
    assert analyzed_frames([(360, 782)], 2) == 211
    assert analyzed_frames([(0, 10), (20, 25)], 1) == 15
    # Counted from the first analyzed frame inside, even for a start that is not one.
    assert analyzed_frames([(3, 10)], 2) == 3


def test_review_video_frames_map_to_and_from_the_source_timeline():
    wins = [(90, 180), (600, 660)]
    assert review_index(wins, 90) == 0
    assert review_index(wins, 179) == 89
    assert review_index(wins, 600) == 90
    assert review_index(wins, 659) == 149
    assert review_index(wins, 0) is None and review_index(wins, 180) is None and review_index(wins, 700) is None
    for index in (0, 89, 90, 149):
        assert review_index(wins, source_frame(wins, index)) == index
    assert source_frame(wins, 150) is None
    # With a stride only analyzed frames are in the review video.
    wins = [(90, 180), (600, 660)]
    assert review_index(wins, 92, stride=2) == 1
    assert review_index(wins, 93, stride=2) is None
    assert review_index(wins, 600, stride=2) == 45
    assert source_frame(wins, 45, stride=2) == 600
    assert inside(wins, 90) and inside(wins, 179) and not inside(wins, 180) and not inside(wins, 89)


def test_timeline_reports_source_times_and_where_each_window_starts_in_the_review_video():
    rows = timeline([(90, 180), (600, 660)], FPS)
    assert rows == [
        {"start_s": 3.0, "end_s": 6.0, "start_frame": 90, "end_frame": 180, "review_start_s": 0.0},
        {"start_s": 20.0, "end_s": 22.0, "start_frame": 600, "end_frame": 660, "review_start_s": 3.0}]


def test_find_reports_the_scan_coverage():
    frames = [seen(f) for f in range(0, 3000, 3)]
    frames[100] = seen(300, balls=[ball(.5, .31)])
    frames[103] = seen(309, balls=[ball(.7, .6, in_basket=True)], rims=())
    wins, coverage = find(frames, 3000, FPS, ASPECT)
    lead, tail = round(windows.LEAD_S * FPS), round(windows.TAIL_S * FPS)
    assert wins == [(300 - lead, 309 + tail + 1)]
    span = wins[0][1] - wins[0][0]
    assert coverage["marked_frames"] == 2
    assert coverage["marks_by_reason"] == {"ball_at_rim": 1, "ball_in_basket": 1}
    assert coverage["windows"] == 1
    assert coverage["window_seconds"] == pytest.approx(span / FPS, abs=.01)
    assert coverage["video_share"] == pytest.approx(span / 3000, abs=1e-4)
    assert coverage["frames_in_windows"] == span and coverage["frames_without_windows"] == 3000


def test_a_video_with_no_candidate_still_gets_its_opening_analyzed():
    wins, coverage = find([seen(f, rims=()) for f in range(0, 3000, 3)], 3000, FPS, ASPECT)
    assert wins == [(0, round((windows.LEAD_S + windows.TAIL_S) * FPS) + 1)]
    assert coverage["marks_by_reason"] == {"none_found_opening_analyzed": 1}


def test_scan_rate_is_a_multiple_of_the_analysis_stride():
    assert scan_step(30.) == 3
    assert scan_step(29.97) == 3
    assert scan_step(25.) == 3
    assert scan_step(59.94, stride=2) == 6
    assert scan_step(30., scan_fps=1000.) == 1


def test_windowing_applies_to_long_game_footage_and_can_be_switched(monkeypatch):
    monkeypatch.delenv(windows.ENV, raising=False)
    monkeypatch.delenv(windows.ENV_MIN_S, raising=False)
    assert not windows.applies(True, windows.MIN_SECONDS - 1)
    assert windows.applies(True, windows.MIN_SECONDS)
    assert not windows.applies(False, 3600.)                      # form mode
    assert not windows.applies(True, 3600., has_detector=False)   # no basketball detector to scan with
    # Automatic for the moving profile only: a fixed camera is windowed when asked.
    assert not windows.applies(True, 3600., profile="elevated")
    assert not windows.applies(True, 3600., profile="courtside")
    monkeypatch.setenv(windows.ENV, "1")
    assert windows.applies(True, 3600., profile="elevated") and windows.applies(True, 5., profile="courtside")
    monkeypatch.setenv(windows.ENV, "0")
    assert not windows.applies(True, 3600.)
    monkeypatch.setenv(windows.ENV, "1")
    assert windows.applies(True, 5.)
    monkeypatch.setenv(windows.ENV, "auto")
    monkeypatch.setenv(windows.ENV_MIN_S, "600")
    assert not windows.applies(True, 599.) and windows.applies(True, 600.)
    monkeypatch.setenv(windows.ENV, "yes")
    with pytest.raises(ValueError):
        windows.applies(True, 3600.)


def test_calibration_frames_come_from_inside_the_windows():
    frames = windows.calibration_frames([(0, 300), (3000, 3600)], 9000, FPS)
    assert frames and all(inside([(0, 300), (3000, 3600)], f) for f in frames)
    assert len(frames) <= 10 and frames == sorted(frames)


class Capture:
    """Frames 0..count-1; grab() skips one without handing it over."""

    def __init__(self, count):
        self.index, self.count, self.grabbed, self.decoded = 0, count, [], []

    def read(self):
        if self.index == self.count:
            return False, None
        self.index += 1
        self.decoded.append(self.index - 1)
        return True, self.index - 1

    def grab(self):
        if self.index == self.count:
            return False
        self.index += 1
        self.grabbed.append(self.index - 1)
        return True


def test_frame_reader_yields_only_window_frames_with_source_numbers():
    capture = Capture(40)
    frames = list(_sampled_frames(capture, 2, windows=[(4, 9), (20, 24)]))
    assert [(number, image) for number, image, _, _ in frames] == [(4, 4), (6, 6), (8, 8), (20, 20), (22, 22)]
    # Frames between windows are skipped in the decoder, and nothing is read past the last window.
    assert capture.grabbed == [0, 1, 2, 3, *range(9, 20)]
    assert max(capture.decoded) == 23 and capture.index == 24


def test_frame_reader_without_windows_reads_every_frame_as_before():
    capture = Capture(6)
    assert [number for number, *_ in _sampled_frames(capture, 2)] == [0, 2, 4]
    assert capture.grabbed == []


def test_prefetching_reader_follows_windows():
    class Detector:
        def detect(self, frame):
            return [frame * 10]

    capture = Capture(30)
    with ThreadPoolExecutor(max_workers=1) as executor:
        frames = list(_sampled_frames(capture, 1, Detector(), executor, {}, windows=[(2, 4), (10, 12)]))
    assert [(number, objects) for number, _, objects, _ in frames] == [(2, [20]), (3, [30]), (10, [100]), (11, [110])]


def test_a_window_ending_past_the_video_stops_at_its_last_frame():
    assert [number for number, *_ in _sampled_frames(Capture(5), 1, windows=[(3, 50)])] == [3, 4]


def test_source_times_map_into_the_review_video_and_back():
    rows = timeline([(90, 180), (600, 660)], FPS)
    assert windows.review_time(rows, 3.0) == 0.0
    assert windows.review_time(rows, 4.5) == 1.5
    assert windows.review_time(rows, 21.0) == 4.0
    # Between windows: the start of the next one. Past the last: its end.
    assert windows.review_time(rows, 10.0) == 3.0
    assert windows.review_time(rows, 0.5) == 0.0
    assert windows.review_time(rows, 99.0) == 5.0
    assert windows.source_time(rows, 1.5) == 4.5
    assert windows.source_time(rows, 3.0) == 20.0
    assert windows.source_time(rows, 4.0) == 21.0
    assert windows.source_time(rows, 9.0) == 22.0
    # A clip analyzed whole has one clock.
    assert windows.review_time(None, 7.25) == 7.25 and windows.source_time([], 7.25) == 7.25


def test_decode_ahead_reader_follows_windows_and_a_pace():
    # A reader with no grab() (frames decoded on another thread) is read through instead.
    decoder = _ReadAhead(Capture(40))
    try:
        frames = [number for number, *_ in _sampled_frames(decoder, 1, windows=[(4, 7), (20, 23)])]
    finally:
        decoder.close()
    assert frames == [4, 5, 6, 20, 21, 22]
    # A speed setting's choice of frames is asked only inside the windows.
    asked = []

    def keep(frame, image=None):
        asked.append(frame)
        return frame % 4 == 0

    assert [number for number, *_ in _sampled_frames(Capture(40), 2, keep=keep, windows=[(4, 10), (20, 26)])] == [
        4, 8, 20, 24]
    assert asked == [*range(4, 10), *range(20, 26)]


def test_overlapped_frame_feed_follows_windows():
    class Detector:
        def detect(self, frame):
            return [frame * 10]

    capture = Capture(40)
    with ThreadPoolExecutor(max_workers=1) as executor:
        feed = _FrameFeed(capture, 2, Detector(), executor, {}, windows=[(4, 9), (20, 24)])
        try:
            frames = [(number, objects) for number, _, objects, *_ in feed]
        finally:
            feed.close()
    assert frames == [(4, [40]), (6, [60]), (8, [80]), (20, [200]), (22, [220])]
    assert capture.grabbed == [0, 1, 2, 3, *range(9, 20)] and capture.index == 24


def test_review_frames_follow_windows():
    class Video(Capture):
        def retrieve(self):
            return True, self.index - 1

    assert list(_review_frames(Video(40), 2, 99, [(4, 9), (20, 24)])) == [(4, 4), (6, 6), (8, 8), (20, 20), (22, 22)]
    assert list(_review_frames(Video(40), 2, 2, [(4, 9), (20, 24)])) == [(4, 4), (6, 6)]
    assert list(_review_frames(Video(6), 2, 99)) == [(0, 0), (2, 2), (4, 4)]

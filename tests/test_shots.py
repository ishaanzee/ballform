import pytest

from app import shots as shots_module
from app.models import Detection, PoseFrame, ShotResult
from app.shots import Anchor, find_attempts, missed_before_follow_up
from app.tracking import HandlerDecision

FPS = 30
BASKET = (.5, .1)
FLOATER_FLIGHT_S = shots_module.FLOATER_FLIGHT_S


@pytest.fixture(autouse=True)
def short_synthetic_flights(monkeypatch):
    """The synthetic jump shots below reach the basket in 0.67 s, a floater's flight time
    on broadcast footage; the flight rule is tested on its own and left out elsewhere."""
    monkeypatch.setattr(shots_module, "FLOATER_FLIGHT_S", (9., 9.))


def pose(frame, x, track_id, wrist=None):
    """Torso .2 tall (shoulders y .4, hips .6); both wrists at ``wrist`` or low by the hips."""
    wx, wy = wrist or (x, .62)
    landmarks = {"left_shoulder": (x - .03, .4, .95), "right_shoulder": (x + .03, .4, .95),
                 "left_hip": (x - .03, .6, .95), "right_hip": (x + .03, .6, .95),
                 "left_wrist": (wx, wy, .95), "right_wrist": (wx, wy, .95)}
    return PoseFrame(frame, frame / FPS, landmarks, track_id=track_id)


def lerp(a, b, amount):
    return tuple(a[i] + amount * (b[i] - a[i]) for i in (0, 1))


def scene(path, holders, events=(), handlers=None, n=None):
    """path: frame -> ball (x, y); holders: frame -> (track_id, wrist) for a hand on the ball.

    P1 stands at x .4 and P2 at x .7; a holder's wrists are moved onto ``wrist``.
    """
    frames, balls = [], []
    for frame in range(n or max(path) + 1):
        players = []
        for track_id, x in ((1, .4), (2, .7)):
            holder = holders.get(frame)
            players.append(pose(frame, x, track_id, holder[1] if holder and holder[0] == track_id else None))
        handler = (handlers or {}).get(frame)
        frames.append({"frame": frame, "time_s": frame / FPS, "players": players, "unposed": [],
                       "handler": HandlerDecision(handler, "observed") if handler else None,
                       "events": [event[1:] for event in events if event[0] == frame]})
        if frame in path:
            balls.append(Detection(frame, frame / FPS, *path[frame], .9))
    return balls, frames


def basket_box(conf):
    return ("ball_in_basket", conf, (BASKET[0] - .02, BASKET[1] - .02, BASKET[0] + .02, BASKET[1] + .02))


def layup(handler=1, rim_conf=.8):
    """P1 holds the ball at (.42, .35) to frame 10; it rises to the basket by frame 20."""
    path = {f: (.42, .35) for f in range(11)}
    path.update({f: lerp((.42, .35), BASKET, (f - 10) / 10) for f in range(11, 21)})
    path.update({f: lerp(BASKET, (.5, .3), (f - 20) / 10) for f in range(21, 31)})
    holders = {f: (1, (.42, .35)) for f in range(11)}
    events = [(20, *basket_box(rim_conf)), (21, *basket_box(rim_conf))]
    return scene(path, holders, events, {f: handler for f in range(11)})


def test_layup_reaching_the_basket_is_a_shot_by_the_last_hand_contact():
    balls, frames = layup()
    shots = find_attempts([], balls, frames, FPS, None, 1.)
    assert len(shots) == 1
    shot = shots[0]
    assert shot.shot_type == "layup or dunk"
    assert shot.release_s == round(10 / FPS, 2)
    assert shot.attempt["path"] == "rim_attempt" and shot.attempt["shooter_track_id"] == 1
    assert shot.outcome == "unknown"
    assert any("not treated as a make without a rim" in item for item in shot.evidence)
    assert any("matching the decoded ball handler" in item for item in shot.evidence)


def test_handler_disagreement_withholds_the_shooter():
    balls, frames = layup(handler=2)
    shot, = find_attempts([], balls, frames, FPS, None, 1.)
    assert shot.attempt["shooter_track_id"] is None
    assert any("shooter withheld" in item for item in shot.evidence)


def test_lone_low_confidence_basket_detection_is_ignored():
    balls, frames = scene({f: (.42, .35) for f in range(30)}, {f: (1, (.42, .35)) for f in range(30)},
                          [(20, *basket_box(.4))])
    assert find_attempts([], balls, frames, FPS, None, 1.) == []


def test_dribble_under_the_basket_is_not_a_shot():
    # The ball goes to the floor and back up to the hand; a confident
    # ball-in-basket detection (e.g. of another ball) follows.
    path = {f: (.42, .5) for f in range(11)}
    path.update({f: lerp((.42, .5), (.43, .95), (f - 10) / 5) for f in range(11, 16)})
    path.update({f: lerp((.43, .95), (.42, .5), (f - 15) / 5) for f in range(16, 21)})
    holders = {f: (1, (.42, .5)) for f in [*range(11), 20]}
    balls, frames = scene(path, holders, [(21, *basket_box(.8)), (22, *basket_box(.8))], n=25)
    assert find_attempts([], balls, frames, FPS, None, 1.) == []


def test_contact_at_the_basket_is_a_layup_or_dunk():
    # In 2D a dunk and a layup let go at the rim look alike.
    path = {f: lerp((.45, .35), (.5, .12), f / 18) for f in range(19)}
    path.update({f: (.5, .12 + .02 * (f - 18)) for f in range(19, 30)})
    holders = {f: (1, path[f]) for f in range(19)}
    balls, frames = scene(path, holders, [(20, *basket_box(.8))], {f: 1 for f in range(19)})
    shot, = find_attempts([], balls, frames, FPS, None, 1.)
    assert shot.shot_type == "layup or dunk"
    assert shot.attempt["contact_frame"] == 18


def arc_shot():
    """A jump shot released at frame 0 that reaches the basket at frame 20, then falls."""
    return ShotResult(1, 0., 0., 1., "unknown", 0., ["Ball arc detected"], {})


def test_rim_rattle_and_rebound_belong_to_the_jump_shot():
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(21)}
    path.update({f: (.5, .1) for f in range(21, 40)})
    path.update({f: lerp(BASKET, (.7, .45), (f - 40) / 10) for f in range(40, 51)})
    path.update({f: (.7, .45) for f in range(51, 70)})
    # P2 catches the rebound low; ball-in-basket fires twice as the ball sits on the rim.
    holders = {f: (2, (.7, .45)) for f in range(50, 70)}
    events = [(20, *basket_box(.8)), (38, *basket_box(.9))]
    balls, frames = scene(path, holders, events, {f: 2 for f in range(52, 70)})
    shots = find_attempts([arc_shot()], balls, frames, FPS, None, 1.)
    assert len(shots) == 1 and shots[0].shot_type == "jump shot"
    assert any("does not change the outcome" in item for item in shots[0].evidence)


def test_tip_after_the_ball_reaches_the_basket():
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(21)}
    path.update({f: lerp(BASKET, (.55, .14), (f - 20) / 6) for f in range(21, 27)})
    path.update({f: lerp((.55, .14), BASKET, (f - 26) / 4) for f in range(27, 40)})
    holders = {26: (2, (.55, .14))}
    events = [(20, *basket_box(.8)), (30, *basket_box(.8))]
    balls, frames = scene(path, holders, events, n=40)
    shots = find_attempts([arc_shot()], balls, frames, FPS, None, 1.)
    assert [shot.shot_type for shot in shots] == ["jump shot", "tip"]
    assert shots[1].attempt["shooter_track_id"] == 2 and shots[1].number == 2


@pytest.mark.parametrize("after_touch, expected", [
    ((.5, 0.), "tip"),             # pushed up for 0.2 s, then back down onto the rim
    ((.5, .2), "layup or dunk"),   # a0e5, 1185: put straight down through the rim
])
def test_follow_up_put_down_through_the_rim_is_not_a_tip(after_touch, expected):
    rim = (.48, .09, .04, .02)
    # A jump shot peaks at frame 12 and gets to the rim at 20; P2 touches the ball over the rim at 26.
    path = {f: lerp((.3, .3), (.45, 0.), f / 12) for f in range(13)}
    path.update({f: lerp((.45, 0.), (.5, .08), (f - 12) / 8) for f in range(13, 21)})
    path.update({f: lerp((.5, .08), (.52, .03), (f - 20) / 6) for f in range(21, 27)})
    path.update({f: lerp((.52, .03), after_touch, (f - 26) / 6) for f in range(27, 33)})
    path.update({f: lerp(after_touch, (.5, .1), (f - 32) / 8) for f in range(33, 41)})
    path.update({f: lerp((.5, .1), (.5, .3), (f - 40) / 6) for f in range(41, 47)})
    balls, frames = scene(path, {26: (2, (.52, .03))}, n=47)
    first, follow = find_attempts([arc_shot()], balls, frames, FPS, rim, 1.)
    assert follow.shot_type == expected and follow.attempt["shooter_track_id"] == 2
    assert any(item.startswith("Putback, not a tip: the ball fell") for item in follow.evidence) == (expected != "tip")


@pytest.mark.parametrize("wrist, expected", [
    ((.52, .06), "layup or dunk"),  # the ball in the hand, put down through the rim
    ((.52, .28), "tip"),            # 87a8, f797: fingertips at full stretch, the wrist 1.1 torso lengths below
])
def test_only_a_ball_in_the_hands_is_put_down(wrist, expected):
    # The jump shot bounces up off the rim to (.52, .06), where P2 touches it at frame
    # 26, and it drops through the rim. A touch found only by the fingertip reach by
    # the rim never had the ball in the hand: tips like that fell 0.73-0.74 rim widths,
    # as far as a putback dunk.
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(21)}
    path.update({f: lerp(BASKET, (.52, .06), (f - 20) / 6) for f in range(21, 27)})
    path.update({f: lerp((.52, .06), (.5, .3), (f - 26) / 10) for f in range(27, 40)})
    balls, frames = scene(path, {26: (2, wrist)}, [(20, *basket_box(.8)), (28, *basket_box(.8))], n=40)
    jump, follow = find_attempts([arc_shot()], balls, frames, FPS, RIM, 1.)
    assert follow.shot_type == expected and follow.release_s == round(26 / FPS, 2)
    assert any(item.startswith("Putback, not a tip: the ball fell") for item in follow.evidence) == (expected != "tip")


def test_arc_tip_right_after_a_rim_attempt_got_there_is_a_tip():
    # d358, 8743: the arc shots are typed before the rim attempts are found, so the
    # missed layup before the tip was not known yet.
    path = {f: (.42, .35) for f in range(11)}
    path.update({f: lerp((.42, .35), BASKET, (f - 10) / 10) for f in range(11, 21)})
    path.update({f: lerp(BASKET, (.55, .14), (f - 20) / 10) for f in range(21, 31)})
    path.update({f: lerp((.55, .14), (.52, .02), (f - 30) / 6) for f in range(31, 37)})
    path.update({f: lerp((.52, .02), BASKET, (f - 36) / 4) for f in range(37, 41)})
    path.update({f: lerp(BASKET, (.5, .3), (f - 40) / 6) for f in range(41, 47)})
    holders = {**{f: (1, (.42, .35)) for f in range(11)}, 30: (2, (.55, .14))}
    events = [(20, *basket_box(.8)), (21, *basket_box(.8)), (40, *basket_box(.8))]
    balls, frames = scene(path, holders, events, {f: 1 for f in range(11)}, n=47)
    tip_arc = ShotResult(1, 0., 30 / FPS, 1., "unknown", 0., ["Ball arc detected"], {})
    layup, tip = find_attempts([tip_arc], balls, frames, FPS, None, 1.)
    assert (layup.shot_type, tip.shot_type) == ("layup or dunk", "tip")
    assert any(item.endswith("0.33 s after the previous attempt got there") for item in tip.evidence)


def test_hand_over_the_ball_near_the_rim_in_flight_is_not_a_new_attempt():
    # 2fcb: the falling jump shot passed over a raised hand behind the baseline
    # just before reaching the rim, which read as a dunk.
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(25)}
    holders = {f: (2, path[f]) for f in (17, 18)}
    balls, frames = scene(path, holders, [(20, *basket_box(.8)), (21, *basket_box(.8))], {17: 2, 18: 2})
    shots = find_attempts([arc_shot()], balls, frames, FPS, None, 1.)
    assert [shot.shot_type for shot in shots] == ["jump shot"]


def test_contest_mid_flight_is_not_a_new_attempt():
    far_basket = (.8, .1)
    path = {f: lerp((.3, .3), far_basket, f / 20) for f in range(25)}
    holders = {8: (2, path[8])}
    box = ("ball_in_basket", .8, (.78, .08, .82, .12))
    balls, frames = scene(path, holders, [(20, *box), (21, *box)])
    assert len(find_attempts([arc_shot()], balls, frames, FPS, None, 1.)) == 1


def test_layup_dunk_class_needs_the_ball_to_leave_upward():
    holders = {f: (1, (.42, .45)) for f in range(11)}
    events = [(f, "layup_dunk", .7, (.35, .3, .45, .7)) for f in range(5, 11)]
    # Pass: the ball goes across to P2's hands.
    path = {f: (.42, .45) for f in range(11)}
    path.update({f: lerp((.42, .45), (.7, .45), (f - 10) / 6) for f in range(11, 30)})
    pass_holders = {**holders, **{f: (2, (.7, .45)) for f in range(16, 30)}}
    balls, frames = scene(path, pass_holders, events)
    assert find_attempts([], balls, frames, FPS, None, 1.) == []
    # Finish: the ball rises above P1's head and nobody catches it.
    path.update({f: lerp((.42, .45), (.45, .05), (f - 10) / 10) for f in range(11, 30)})
    balls, frames = scene(path, holders, events)
    shot, = find_attempts([], balls, frames, FPS, None, 1.)
    assert shot.shot_type == "layup or dunk" and shot.attempt["path"] == "layup_dunk_class"


def test_hidden_release_jump_shot_uses_the_jump_shot_class_and_arc():
    path = {f: (.4, .45) for f in range(6)}
    path.update({f: lerp((.4, .45), (.5, .05), (f - 5) / 15) for f in range(6, 21)})
    path.update({f: lerp((.5, .05), BASKET, (f - 20) / 10) for f in range(21, 31)})
    path.update({f: lerp(BASKET, (.5, .3), (f - 30) / 5) for f in range(31, 36)})
    holders = {f: (1, (.4, .45)) for f in range(6)}
    events = [(f, "jump_shot", .9, (.35, .3, .45, .7)) for f in range(9)]
    basket = [(30, *basket_box(.8)), (31, *basket_box(.8))]
    balls, frames = scene(path, holders, events + basket, {f: 1 for f in range(6)})
    shot, = find_attempts([], balls, frames, FPS, None, 1.)
    assert shot.shot_type == "jump shot"
    assert shot.attempt == {"path": "hidden_release", "contact_frame": 5, "apex_frame": 20, "shooter_track_id": 1}
    assert any(item.startswith("Release contact hidden") for item in shot.evidence)
    # Without the detector's jump-shot class the same arc is left to the other paths.
    balls, frames = scene(path, holders, basket, {f: 1 for f in range(6)})
    assert all(shot.attempt["path"] != "hidden_release" for shot in find_attempts([], balls, frames, FPS, None, 1.))
    # Nor is it a shot when nothing shows the ball getting to a basket.
    balls, frames = scene(path, holders, events, {f: 1 for f in range(6)})
    assert find_attempts([], balls, frames, FPS, None, 1.) == []


@pytest.mark.parametrize("layup_conf, expected", [(.7, "floater"), (.5, "jump shot")])
def test_floater_needs_layup_dunk_class_at_least_as_confident_as_jump_shot(layup_conf, expected):
    events = ([(f, "layup_dunk", layup_conf, (.35, .3, .45, .7)) for f in range(5, 13)]
              + [(f, "jump_shot", .6, (.35, .3, .45, .7)) for f in range(5, 13)])
    balls, frames = scene({**{f: (.9, .9) for f in range(20)}, 30: BASKET}, {}, [*events, (30, *basket_box(.8))])
    shot = ShotResult(1, 0., 10 / FPS, 1., "unknown", 0., [], {})
    assert find_attempts([shot], balls, frames, FPS, None, 1.)[0].shot_type == expected


def arc_shots_reaching(releases_and_reaches):
    """Arc shots released at the given frames, each reaching the basket at its paired frame."""
    path = {f: (.45, .3) for f in range(max(r for _, r in releases_and_reaches) + 10)}
    path.update({reach: BASKET for _, reach in releases_and_reaches})
    events = [(reach, *basket_box(.8)) for _, reach in releases_and_reaches]
    balls, frames = scene(path, {}, events)
    shots = [ShotResult(i + 1, 0., release / FPS, 1., "unknown", 0., ["Ball arc detected"], {})
             for i, (release, _) in enumerate(releases_and_reaches)]
    return find_attempts(shots, balls, frames, FPS, None, 1.)


def test_arc_shot_reaching_the_basket_right_after_release_is_a_rim_finish():
    shot, = arc_shots_reaching([(10, 16)])
    assert shot.shot_type == "layup or dunk"
    assert any(item.startswith("Rim finish: the ball reached the basket 0.20 s") for item in shot.evidence)


@pytest.mark.parametrize("apex_y, peak_frame, expected", [
    (.1, 15, "jump shot"),     # 5 rim widths above the rim: still rising as it crossed the rim's area
    (.26, 9, "layup or dunk"),  # 1 rim width above: a finish laid up over the rim
])
def test_ball_rising_past_the_rim_to_a_high_apex_has_not_reached_the_basket(apex_y, peak_frame, expected):
    # fff8: a corner three let go below the rim in 2D crossed the rim's area 0.33 s after release.
    rim = (.48, .3, .04, .02)
    start = (.5, .6) if peak_frame == 15 else (.5, .42)
    path = {f: lerp(start, (.5, apex_y), f / peak_frame) for f in range(peak_frame + 1)}
    path.update({f: lerp((.5, apex_y), (.5, .32), (f - peak_frame) / 15) for f in range(peak_frame + 1, peak_frame + 16)})
    balls, frames = scene(path, {})
    shot, = find_attempts([arc_shot()], balls, frames, FPS, rim, 1.)
    assert shot.shot_type == expected


def test_quick_rim_finish_right_after_the_previous_shot_got_there_is_a_tip():
    first, tip = arc_shots_reaching([(0, 20), (40, 44)])
    assert (first.shot_type, tip.shot_type) == ("jump shot", "tip")
    first, putback = arc_shots_reaching([(0, 20), (60, 64)])
    assert putback.shot_type == "layup or dunk"


def test_layup_outcome_uses_the_rim_when_one_exists():
    path = {f: (.42, .35) for f in range(11)}
    path.update({f: lerp((.42, .35), (.5, .05), (f - 10) / 10) for f in range(11, 21)})
    path.update({f: lerp((.5, .05), (.5, .2), (f - 20) / 6) for f in range(21, 35)})
    holders = {f: (1, (.42, .35)) for f in range(11)}
    balls, frames = scene(path, holders, handlers={f: 1 for f in range(11)})
    shot, = find_attempts([], balls, frames, FPS, (.47, .08, .06, .04), 1.)
    assert shot.shot_type == "layup or dunk" and shot.attempt["basket_sources"] == ["rim_area"]
    assert shot.outcome == "made"


def test_putback_after_a_rebound_is_a_new_layup():
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(21)}
    path.update({f: lerp(BASKET, (.66, .35), (f - 20) / 10) for f in range(21, 31)})
    path.update({f: (.66, .35) for f in range(31, 41)})
    path.update({f: lerp((.66, .35), BASKET, (f - 40) / 10) for f in range(41, 55)})
    holders = {f: (2, (.66, .35)) for f in range(30, 41)}
    events = [(20, *basket_box(.8)), (50, *basket_box(.8))]
    balls, frames = scene(path, holders, events, {f: 2 for f in range(32, 41)})
    shots = find_attempts([arc_shot()], balls, frames, FPS, None, 1.)
    assert [shot.shot_type for shot in shots] == ["jump shot", "layup or dunk"]
    assert shots[1].attempt["shooter_track_id"] == 2
    assert any(item.startswith("Putback") for item in shots[1].evidence)


def test_ball_passing_a_hand_on_a_parabola_is_not_a_touch():
    # After the jump shot reaches the basket, the ball drops past a raised hand
    # behind the rim without changing course (2fcb frame 326).
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(21)}
    path.update({f: (.5 + .004 * (f - 20), .1 + .003 * (f - 20) + .0004 * (f - 20) ** 2) for f in range(21, 45)})
    holders = {f: (2, path[f]) for f in (28, 29)}
    events = [(20, *basket_box(.8)), (30, *basket_box(.8)), (31, *basket_box(.8))]
    balls, frames = scene(path, holders, events)
    assert [shot.shot_type for shot in find_attempts([arc_shot()], balls, frames, FPS, None, 1.)] == ["jump shot"]


def test_rim_area_entry_survives_a_low_confidence_frame():
    path = {f: lerp((.42, .35), (.5, .05), f / 10) for f in range(11)}
    path.update({f: lerp((.5, .05), (.5, .2), (f - 10) / 8) for f in range(11, 25)})
    balls, frames = scene(path, {})
    balls[12].confidence = .3
    from app.shots import basket_events
    # A hand contact between the two frames (2fcb) would stop the entries merging.
    assert len(basket_events(frames, balls, (.47, .08, .06, .04), FPS, [12])) == 1


RIM = (.47, .08, .06, .04)


def arc(apex, end):
    """An arc released at frame 0 from (.2, .5), peaking at ``apex`` on frame 15 and ending at ``end`` on frame 30."""
    path = {f: lerp((.2, .5), apex, f / 15) for f in range(16)}
    path.update({f: lerp(apex, end, (f - 15) / 15) for f in range(16, 31)})
    return path


def test_pass_coming_down_beside_the_rim_is_not_a_shot():
    # The ball peaks at rim height and comes down in a teammate's hands, far from the basket.
    balls, frames = scene(arc((.35, .2), (.5, .5)), {})
    assert find_attempts([arc_shot()], balls, frames, FPS, RIM, 1.) == []
    # Without a rim or a ball-in-basket detection nothing shows the ball getting to a basket either.
    assert find_attempts([arc_shot()], balls, frames, FPS, None, 1.) == []
    # A shot gets to the basket before it comes down.
    balls, frames = scene(arc((.42, .02), (.5, .12)), {})
    shot, = find_attempts([arc_shot()], balls, frames, FPS, RIM, 1.)
    assert shot.shot_type == "jump shot"


def test_ball_in_basket_with_the_ball_seen_elsewhere_is_ignored():
    # 5adf: the empty net fired while the tracked ball was mid-pass across the court.
    from app.shots import basket_events
    balls, frames = scene({f: (.2, .4) for f in range(10)}, {}, [(5, *basket_box(.9)), (6, *basket_box(.9))])
    assert basket_events(frames, balls, None, FPS) == []
    balls, frames = scene({f: BASKET if f in (5, 6) else (.2, .4) for f in range(10)}, {},
                          [(5, *basket_box(.9)), (6, *basket_box(.9))])
    assert len(basket_events(frames, balls, None, FPS)) == 1


def test_hand_on_the_ball_after_the_release_estimate_moves_the_release():
    # The arc path timed the release at the gather (frame 0); P1 held the ball overhead to frame 8.
    path = {f: (.4, .3) for f in range(9)}
    path.update({f: lerp((.4, .3), (.45, .05), (f - 8) / 12) for f in range(9, 21)})
    path.update({f: lerp((.45, .05), BASKET, (f - 20) / 8) for f in range(21, 35)})
    holders = {f: (1, (.4, .3)) for f in range(9)}
    balls, frames = scene(path, holders, [(28, *basket_box(.8)), (29, *basket_box(.8))])
    shot, = find_attempts([arc_shot()], balls, frames, FPS, None, 1.)
    assert shot.release_s == round(8 / FPS, 2) and shot.shot_type == "jump shot"
    assert any(item.startswith("Release moved from frame 0") for item in shot.evidence)


def test_blocked_shot_coming_down_away_stays_a_shot():
    # 76d9: the blocked ball came down away from the rim, then got to the basket.
    events = [(f, "shot_block", .9, (.3, .1, .4, .3)) for f in range(5, 12)]
    path = arc((.35, .2), (.5, .5))
    path.update({f: lerp((.5, .5), (.5, .1), (f - 30) / 15) for f in range(31, 46)})
    balls, frames = scene(path, {}, events)
    shot, = find_attempts([arc_shot()], balls, frames, FPS, RIM, 1.)
    assert any(item.startswith("Blocked") for item in shot.evidence)


def test_arc_whose_ball_never_gets_to_the_basket_is_not_a_shot():
    # A pass in transition with no rim in frame, or a ball batted around: nothing
    # shows it going to a basket. A confident shot-block class does not keep it
    # either (bd73e4: a contested jump pass).
    events = [(f, "shot_block", .9, (.3, .1, .4, .3)) for f in range(5, 12)]
    balls, frames = scene(arc((.35, .2), (.5, .5)), {}, events)
    assert find_attempts([arc_shot()], balls, frames, FPS, RIM, 1.) == []
    # The ball first gets to the basket too late for this arc: some later attempt's arrival.
    assert arc_shots_reaching([(10, 10 + round(2.5 * FPS))]) == []
    shot, = arc_shots_reaching([(10, 10 + round(1.5 * FPS))])
    assert shot.shot_type == "jump shot"


def test_two_arcs_reaching_the_basket_at_the_same_moment_are_one_attempt():
    # 8628: a tip-dunk's catch above the rim and its slam read as two arcs.
    shot, = arc_shots_reaching([(10, 16), (18, 16)])
    assert shot.release_s == pytest.approx(10 / FPS)


def test_ball_carried_into_the_rim_area_is_released_at_the_end_of_the_hold():
    # 1b06, a80c: the ball enters the rim's area still in the hands and moves as
    # smoothly as a ball in flight; the release is the last contact of the hold.
    path = {f: lerp((.45, .4), (.5, .06), f / 24) for f in range(25)}
    path.update({f: lerp((.5, .06), (.5, .3), (f - 24) / 12) for f in range(25, 40)})
    holders = {f: (1, path[f]) for f in range(25)}
    balls, frames = scene(path, holders, handlers={f: 1 for f in range(25)})
    shot, = find_attempts([], balls, frames, FPS, RIM, 1.)
    assert shot.attempt["path"] == "rim_attempt" and shot.attempt["contact_frame"] == 24
    assert shot.attempt["basket_frame"] < 24 and shot.shot_type == "layup or dunk"


def test_dunk_through_the_rim_before_the_hold_ends_is_made():
    # 8c88, a80c: the hands are still on the ball as it goes down through the rim.
    path = {f: lerp((.45, .4), (.5, .06), f / 24) for f in range(25)}
    path.update({f: lerp((.5, .06), (.5, .14), (f - 24) / 4) for f in range(25, 29)})
    path.update({f: lerp((.5, .14), (.5, .4), (f - 28) / 10) for f in range(29, 45)})
    holders = {f: (1, path[f]) for f in range(29)}
    balls, frames = scene(path, holders, handlers={f: 1 for f in range(29)})
    shot, = find_attempts([], balls, frames, FPS, RIM, 1.)
    assert shot.attempt["contact_frame"] == 28 and shot.outcome == "made"
    assert shot.outcome_frame < 28


def test_rim_attempt_moments_after_an_arc_replaces_it():
    # b212: the arc path caught the gather; the same hands finished at the rim 0.4 s later.
    path = {f: lerp((.4, .3), BASKET, f / 6) for f in range(7)}
    path.update({f: (.5, .15) for f in range(7, 13)})
    path.update({f: lerp((.5, .15), BASKET, (f - 12) / 3) for f in range(13, 25)})
    holders = {f: (1, (.5, .15)) for f in range(8, 13)}
    events = [(6, *basket_box(.8)), (15, *basket_box(.8)), (16, *basket_box(.8))]
    balls, frames = scene(path, holders, events, {f: 1 for f in range(8, 13)})
    shot, = find_attempts([arc_shot()], balls, frames, FPS, None, 1.)
    assert shot.attempt["path"] == "rim_attempt" and shot.release_s == round(12 / FPS, 2)


def test_rim_attempt_make_long_after_reaching_the_basket_is_not_credited():
    # f267: a tip left on the rim was tipped in again by an unseen touch.
    path = {f: (.5, .35) for f in range(11)}
    path.update({f: (.5, .01 + .34 / 900 * (f - 40) ** 2) for f in range(11, 65)})
    holders = {f: (1, (.5, .35)) for f in range(11)}
    balls, frames = scene(path, holders, handlers={f: 1 for f in range(11)})
    shot, = find_attempts([], balls, frames, FPS, RIM, 1.)
    assert shot.outcome == "unknown"
    assert any("so the make is not credited" in item for item in shot.evidence)


def test_make_is_timed_from_the_ball_reaching_the_rim_not_an_early_basket_detection():
    # 5adf: the ball-in-basket class fired on the net while the ball was still in flight.
    # With the rim in view that lone detection does not anchor a shot let go away from the
    # rim (62f8, 667b, fd34: empty nets), so the ball's entry into the rim's area does.
    # The 5adf clip itself is now lost: its entry came 1.36 s after the last contact, past
    # CONTACT_TO_BASKET_S, so no contact is left to credit.
    path = {f: (.3, .35) for f in range(11)}
    path.update({f: lerp((.3, .35), (.5, -.3), (f - 10) / 15) for f in range(11, 26)})
    path.update({f: lerp((.5, -.3), (.5, .15), (f - 25) / 24) for f in range(26, 50)})
    path.update({f: lerp((.5, .15), (.5, .35), (f - 49) / 10) for f in range(50, 60)})
    holders = {f: (1, (.3, .35)) for f in range(11)}
    events = [(f, *basket_box(.9)) for f in range(19, 50, 5)]
    balls, frames = scene(path, holders, events, {f: 1 for f in range(11)})
    shot, = find_attempts([], balls, frames, FPS, RIM, 1.)
    assert shot.attempt["basket_frame"] == 43 and shot.attempt["basket_sources"] == ["rim_area"]
    assert shot.outcome == "made"


def test_ball_caught_after_a_shot_ends_its_flight():
    # cd04: a false arc claimed the layup of the player who rebounded it.
    path = {f: lerp((.3, .3), (.55, .25), f / 10) for f in range(11)}
    path.update({f: (.55, .25) for f in range(11, 17)})
    path.update({f: lerp((.55, .25), BASKET, (f - 16) / 4) for f in range(17, 30)})
    holders = {f: (2, (.55, .25)) for f in range(10, 17)}
    balls, frames = scene(path, holders, [(20, *basket_box(.8)), (21, *basket_box(.8))], {f: 2 for f in range(10, 17)})
    shots = find_attempts([arc_shot()], balls, frames, FPS, None, 1.)
    assert [shot.attempt and shot.attempt["path"] for shot in shots] == [None, "rim_attempt"]
    assert shots[1].release_s == round(16 / FPS, 2)


@pytest.mark.parametrize("wrist, found", [((.55, .30), True), ((.55, -.02), False)])
def test_tip_on_the_fingertips_above_a_raised_hand(wrist, found):
    # 3b4f, 699d: the tipper's wrist is a hand's length below the ball. The
    # same distance with the ball below the hand is not a touch.
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(21)}
    path.update({f: lerp(BASKET, (.55, .14), (f - 20) / 6) for f in range(21, 27)})
    path.update({f: lerp((.55, .14), BASKET, (f - 26) / 4) for f in range(27, 40)})
    events = [(20, *basket_box(.8)), (30, *basket_box(.8))]
    balls, frames = scene(path, {26: (2, wrist)}, events, n=40)
    shots = find_attempts([arc_shot()], balls, frames, FPS, None, 1.)
    assert [shot.shot_type for shot in shots] == (["jump shot", "tip"] if found else ["jump shot"])


def tip_scene(holders, n=40):
    """The jump shot reaches the basket at frame 20 and bounces to (.55, .14) by frame 26,
    where it is tipped back to the basket (frame 30)."""
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(21)}
    path.update({f: lerp(BASKET, (.55, .14), (f - 20) / 6) for f in range(21, 27)})
    path.update({f: lerp((.55, .14), BASKET, (f - 26) / 4) for f in range(27, n)})
    return scene(path, holders, [(20, *basket_box(.8)), (30, *basket_box(.8))], n=n)


@pytest.mark.parametrize("rim, wrist, found", [(RIM, (.55, .36), True), (None, (.55, .36), False),
                                                (RIM, (.55, .41), False)])
def test_tip_at_full_stretch_by_the_rim(rim, wrist, found):
    # f797, 1472, 8046: by the rim the tipper's wrist was up to 1.2 torso lengths
    # below the ball (here 1.1); 1.35 is not a touch, nor is 1.1 away from a rim.
    balls, frames = tip_scene({26: (2, wrist)})
    shots = find_attempts([arc_shot()], balls, frames, FPS, rim, 1.)
    assert [shot.shot_type for shot in shots] == (["jump shot", "tip"] if found else ["jump shot"])


def test_fingertips_under_the_ball_on_the_rim_do_not_hold_it():
    # 699d, 9a92: the tipper's raised hand stayed a stretch below the ball as it
    # sat on the rim; that is not the ball in his hands, so the tip ends at the touch.
    holders = {26: (2, (.55, .30)), **{f: (2, (.5, .32)) for f in range(31, 40)}}
    balls, frames = tip_scene(holders)
    jump, tip = find_attempts([arc_shot()], balls, frames, FPS, RIM, 1.)
    assert tip.shot_type == "tip" and tip.release_s == round(26 / FPS, 2)


@pytest.mark.parametrize("handler, release, shooter", [(1, 10, 1), (None, 14, 2)])
def test_fingertips_beside_a_ball_the_handler_has_are_a_contest(handler, release, shooter):
    # 8743, 37cd: a defender's raised hand 1.1 torso lengths under a layup let go
    # at the rim took over its release; 5213: Sengun's arms went up under the
    # ball Giannis was carrying up for a dunk. With no ball handler decoded, the
    # same reach is a touch on a loose ball.
    path = {f: (.45, .2) for f in range(11)}
    path.update({f: lerp((.45, .2), BASKET, (f - 10) / 8) for f in range(11, 19)})
    path.update({f: lerp(BASKET, (.5, .3), (f - 18) / 7) for f in range(19, 26)})
    holders = {**{f: (1, (.45, .2)) for f in range(11)}, 14: (2, (.475, .37))}
    balls, frames = scene(path, holders, [(18, *basket_box(.8))],
                          {f: handler for f in range(15)} if handler else None, n=26)
    shot, = find_attempts([], balls, frames, FPS, RIM, 1.)
    assert shot.release_s == round(release / FPS, 2) and shot.attempt["shooter_track_id"] == shooter


@pytest.mark.parametrize("offset, found", [(.25, True), (.3, False)])
def test_ball_carried_level_into_the_rim_from_beside_it_is_a_finish(offset, found):
    # d96f: the dunker's last contact was 1.26 torso lengths beside the basket and
    # the ball barely rose before dropping in. 1.5 torso lengths out it must rise.
    start = (BASKET[0] - offset, .098)
    path = {f: start for f in range(11)}
    path.update({f: lerp(start, BASKET, (f - 10) / 5) for f in range(11, 16)})
    path.update({f: (BASKET[0], BASKET[1] + .02 * (f - 15)) for f in range(16, 25)})
    balls, frames = scene(path, {f: (1, start) for f in range(11)}, n=25)
    shots = find_attempts([], balls, frames, FPS, RIM, 1.)
    assert [shot.shot_type for shot in shots] == (["layup or dunk"] if found else [])


def test_rim_attempt_let_go_away_from_the_rim_with_a_long_flight_is_a_shot():
    # f267, 5adf: an arc the arc path missed, found from the contact and the basket.
    path = {f: (.42, .35) for f in range(11)}
    path.update({f: lerp((.42, .35), BASKET, (f - 10) / 15) for f in range(11, 26)})
    path.update({f: lerp(BASKET, (.5, .3), (f - 25) / 10) for f in range(26, 36)})
    holders = {f: (1, (.42, .35)) for f in range(11)}
    balls, frames = scene(path, holders, [(25, *basket_box(.8)), (26, *basket_box(.8))], {f: 1 for f in range(11)})
    shot, = find_attempts([], balls, frames, FPS, None, 1.)
    assert shot.attempt["path"] == "rim_attempt" and shot.shot_type == "jump shot"


def attempt(release, reached, outcome, outcome_frame=None):
    shot = ShotResult(1, release / FPS, release / FPS, release / FPS + 1, outcome, 0., [], {},
                      outcome_frame=outcome_frame)
    return Anchor(release, reached, shot)


@pytest.mark.parametrize("tip_release, outcome", [
    (36, "missed"),   # 699d, a326, ec07: a tip 0.53 s after it reached the basket went in
    (22, "unknown"),  # too soon after: the same attempt seen twice
    (110, "unknown"),  # long after: a new possession
])
def test_attempt_followed_by_a_made_tip_missed(tip_release, outcome):
    first, tip = attempt(10, 20, "unknown"), attempt(tip_release, None, "made", tip_release + 5)
    missed_before_follow_up([first, tip], FPS)
    assert first.shot.outcome == outcome
    assert tip.shot.outcome == "made"


@pytest.mark.parametrize("held, outcome", [
    (range(30, 39), "missed"),  # d96f, f208: caught off the rim, then dunked
    (range(30, 33), "made"),    # 2fcb: hands brushing the ball on its way down
])
def test_make_after_a_player_held_the_ball_was_not_the_shots(held, outcome):
    # The shot got to the basket (ball-in-basket fired as it came down to the rim)
    # and came off it, a player had the ball under the basket, and the ball's later
    # trip through the rim was credited to the shot.
    path = arc((.42, .02), (.55, .25))
    path.update({f: (.55, .25) for f in range(31, 39)})
    path.update({f: lerp((.55, .25), BASKET, (f - 38) / 6) for f in range(39, 50)})
    balls, frames = scene(path, {f: (2, (.55, .25)) for f in held}, [(21, *basket_box(.8))])
    made = ShotResult(1, 0., 0., 1., "made", .9, ["Ball arc detected"], {}, outcome_frame=45)
    shot, = find_attempts([made], balls, frames, FPS, None, 1.)
    assert shot.outcome == outcome
    if outcome == "missed":
        assert shot.outcome_frame == 30 and any("a later touch's" in item for item in shot.evidence)


def test_dunk_that_scored_a_basket_taken_off_the_shot_before_it_is_kept():
    # 2e68: the layup was blocked, a teammate caught the loose ball and dunked it, his
    # hands still on the ball as it went through, so his release came after the crossing.
    path = arc((.47, .02), (.49, .4))
    path.update({f: (.49, .4) for f in range(31, 39)})
    path.update({f: lerp((.49, .4), (.5, .06), (f - 38) / 12) for f in range(39, 51)})
    path.update({f: lerp((.5, .06), (.5, .4), (f - 50) / 14) for f in range(51, 70)})
    holders = {f: (2, path[f]) for f in range(30, 55)}
    balls, frames = scene(path, holders, handlers={f: 2 for f in range(30, 55)})
    missed = ShotResult(1, 0., 0., 1., "missed", .7, ["Ball arc detected"], {})
    dunk = find_attempts([missed], balls, frames, FPS, RIM, 1.)[-1]
    assert dunk.attempt["path"] == "rim_attempt" and dunk.outcome == "made"
    assert round(dunk.release_s * FPS) > dunk.outcome_frame
    made = ShotResult(1, 0., 0., 1., "made", .9, ["Ball arc detected"], {}, outcome_frame=dunk.outcome_frame)
    first, second = find_attempts([made], balls, frames, FPS, RIM, 1.)
    assert first.outcome == "missed" and second.outcome == "made"


def test_basket_taken_off_a_shot_still_ends_the_possession():
    from app.shots import Contact, held_before_make
    first = attempt(10, None, "made", 60)
    first.flight = 25
    caught = [Contact(frame, 2, None, .2, None, True) for frame in range(40, 48, 2)]
    assert held_before_make([first], caught) == [60]
    assert first.shot.outcome == "missed" and first.shot.outcome_frame == 40
    # Contacts before the flight (a follow-through) or after the crossing do not count.
    second = attempt(10, None, "made", 60)
    second.flight = 25
    assert held_before_make([second], [Contact(f, 1, None, .2, None, True) for f in (12, 14, 16, 18, 61, 63)]) == []
    assert second.shot.outcome == "made"


@pytest.mark.parametrize("shot_type, crossing, outcome", [
    ("jump shot", 42, "unknown"),    # 887d, 1c45, 87a8: sat on the rim, then dropped
    ("floater", 42, "unknown"),
    ("jump shot", 26, "made"),       # through the rim as it came down
    ("layup or dunk", 42, "made"),   # a finish rolls off the fingertips onto the rim
])
def test_jump_shot_that_sat_on_the_rim_before_dropping_is_not_called(shot_type, crossing, outcome):
    from app.shots import rattles_not_called
    path = arc((.45, .0), (.5, .07))
    path.update({f: (.5, .07) for f in range(31, 41)})
    path.update({f: (.5, .07 + .03 * (f - 40)) for f in range(41, 50)})
    balls = [Detection(f, f / FPS, x, y, .9) for f, (x, y) in sorted(path.items())]
    shot = attempt(0, None, "made", crossing)
    shot.flight = 15
    shot.shot.shot_type = shot_type
    rattles_not_called([shot], balls, RIM, FPS)
    assert shot.shot.outcome == outcome


def test_follow_up_that_did_not_go_in_says_nothing():
    first, tip = attempt(10, 20, "unknown"), attempt(36, None, "missed", 45)
    missed_before_follow_up([first, tip], FPS)
    assert first.shot.outcome == "unknown"


def test_arc_whose_rise_was_not_seen_is_not_a_shot():
    # cd04: the ball was lost after a rebound; one stray detection near the rim,
    # bridged by interpolation, drew an arc nobody threw.
    balls, frames = scene(arc((.42, .02), (.5, .12)), {})
    for ball in balls:
        if 1 <= ball.frame < 15:
            ball.confidence = .3
    assert find_attempts([arc_shot()], balls, frames, FPS, RIM, 1.) == []
    balls, frames = scene(arc((.42, .02), (.5, .12)), {})
    assert len(find_attempts([arc_shot()], balls, frames, FPS, RIM, 1.)) == 1


def test_hand_on_the_ball_falling_through_the_net_is_not_a_new_attempt():
    # 25e9: after the dunk the ball dropped through the net into a player's hands,
    # and a stray detection at the rim read as a putback.
    made = ShotResult(1, 0., 0., 1., "made", .9, ["Ball arc detected"], {}, outcome_frame=20)
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(21)}
    path.update({f: lerp(BASKET, (.5, .4), (f - 20) / 8) for f in range(21, 29)})
    path.update({f: lerp((.5, .4), BASKET, (f - 28) / 3) for f in range(29, 40)})
    holders = {f: (2, (.5, .4)) for f in range(26, 29)}
    events = [(20, *basket_box(.8)), (31, *basket_box(.8))]
    balls, frames = scene(path, holders, events, n=40)
    assert [shot.number for shot in find_attempts([made], balls, frames, FPS, None, 1.)] == [1]
    made = ShotResult(1, 0., 0., 1., "missed", .9, ["Ball arc detected"], {}, outcome_frame=20)
    assert len(find_attempts([made], balls, frames, FPS, None, 1.)) == 2


def test_shooter_still_holding_the_ball_on_the_rim_is_not_a_new_attempt():
    # 1b06: the blocked dunker kept his hands on the ball as it sat on the rim
    # and came down with it; a later basket detection read as a putback.
    path = {f: lerp((.45, .4), (.5, .06), f / 24) for f in range(25)}
    path.update({f: (.5, .1) for f in range(25, 45)})
    holders = {f: (1, path[f]) for f in range(45)}
    events = [(40, *basket_box(.8)), (41, *basket_box(.8))]
    balls, frames = scene(path, holders, events, {f: 1 for f in range(45)})
    shot, = find_attempts([], balls, frames, FPS, RIM, 1.)
    assert shot.attempt["basket_frame"] < 24
    from app.shots import _held_since, hand_contacts
    contacts = hand_contacts(frames, balls, 1.)
    assert _held_since(contacts, contacts[-1], shot.attempt["contact_frame"], FPS)


def test_hand_at_the_rim_as_the_shot_arrives_is_not_a_tip():
    # 20f2: a hand next to the rim as the jump shot hit it; the ball bounced off.
    path = {f: lerp((.3, .3), BASKET, f / 20) for f in range(21)}
    path.update({f: lerp(BASKET, (.55, .14), (f - 20) / 6) for f in range(21, 27)})
    path.update({f: lerp((.55, .14), BASKET, (f - 26) / 4) for f in range(27, 40)})
    events = [(20, *basket_box(.8)), (30, *basket_box(.8))]
    balls, frames = scene(path, {22: (2, path[22])}, events, n=40)
    assert [shot.shot_type for shot in find_attempts([arc_shot()], balls, frames, FPS, None, 1.)] == ["jump shot"]


@pytest.mark.parametrize("conf, found", [(.7, True), (.6, False)])
def test_layup_dunk_class_without_a_rim_must_be_confident(conf, found):
    # 8e57, dd76: a rebound tipped out upward under a weak layup-dunk class (0.51-0.57).
    holders = {f: (1, (.42, .45)) for f in range(11)}
    events = [(f, "layup_dunk", conf, (.35, .3, .45, .7)) for f in range(5, 11)]
    path = {f: (.42, .45) for f in range(11)}
    path.update({f: lerp((.42, .45), (.45, .05), (f - 10) / 10) for f in range(11, 30)})
    balls, frames = scene(path, holders, events)
    assert len(find_attempts([], balls, frames, FPS, None, 1.)) == (1 if found else 0)


def test_one_frame_basket_detection_with_the_ball_elsewhere_around_it_is_ignored():
    # 76d9: the ball was blurred on the detection's frame and confidently mid-court around it.
    from app.shots import basket_events
    balls, frames = scene({f: (.2, .4) for f in range(10)}, {}, [(5, *basket_box(.9))])
    balls[5].confidence = .3
    assert basket_events(frames, balls, None, FPS) == []


@pytest.mark.parametrize("reach, expected", [
    (25, "jump shot"),  # 0.50 s: mostly an early basket event, says nothing
    (31, "floater"),    # 0.70 s: short and high, as dev floaters (0.67-0.83 s)
    (40, "jump shot"),  # 1.00 s: as long as a jump shot's flight
])
def test_arc_shot_flight_time_separates_floater_from_jump_shot(reach, expected, monkeypatch):
    monkeypatch.setattr(shots_module, "FLOATER_FLIGHT_S", FLOATER_FLIGHT_S)
    shot, = arc_shots_reaching([(10, reach)])
    assert shot.shot_type == expected


def court_shot(shot_type, distance):
    return ShotResult(1, 0., 1., 2., "unknown", 0., [], {}, shot_type=shot_type,
                      game={"metrics": {"shot_distance_ft": distance}})


@pytest.mark.parametrize("shot_type, distance, expected", [
    ("jump shot", 7., "floater"),      # 6566, 380c: runners from 7 ft
    ("jump shot", 12., "jump shot"),
    ("floater", 12., "floater"),
    ("floater", 20., "jump shot"),
    ("layup or dunk", 7., "layup or dunk"),  # rim finishes keep their type
    ("tip", 20., "tip"),
    ("jump shot", None, "jump shot"),  # uncalibrated
    ("floater", 3.5, "layup or dunk"),    # 2fd5: a putback from under the rim with a soft high arc
    ("jump shot", 3.1, "layup or dunk"),  # d731
    ("jump shot", 4.5, "floater"),        # outside the restricted area
])
def test_calibrated_distance_retypes_floaters_and_jump_shots(shot_type, distance, expected):
    from app.shots import type_by_distance
    shot = court_shot(shot_type, distance)
    # A shot that became a rim finish has to be scored and measured again.
    assert type_by_distance([shot]) == (expected == "layup or dunk" != shot_type)
    assert shot.shot_type == expected
    assert bool(shot.evidence) == (expected != shot_type)


class FlatCourt:
    """A court map whose image is the floor seen from above: pixel = court feet (100 x 100 px)."""
    width = height = 100

    def __init__(self):
        from app.court import template
        self.court = template("nba")

    def to_court(self, frame, pixel):
        return float(pixel[0]), float(pixel[1])

    def reliable(self, frame):
        return None  # no take-off or landing spot: only the approach is measured


def walking_shooter(speed_ft_s, distance_ft):
    """P1's feet for the second before a release at frame 30, coming at the basket at ``speed_ft_s``
    and letting go ``distance_ft`` out; a jump shot measured at that distance."""
    rim_y = FlatCourt().court.rim[1]
    frames = []
    for frame in range(31):
        y = rim_y + distance_ft + speed_ft_s * (30 - frame) / FPS
        feet = (0., y / 100, .9)  # in line with the basket (court x 0)
        frames.append({"frame": frame, "time_s": frame / FPS,
                       "players": [PoseFrame(frame, frame / FPS, {"left_ankle": feet, "right_ankle": feet}, track_id=1)]})
    shot = ShotResult(1, 0., 1., 2., "unknown", 0., [], {}, shot_type="jump shot",
                      game={"players": {"shooter_track_id": 1}, "release_frame": 30,
                            "metrics": {"shot_distance_ft": distance_ft}})
    return shot, frames


@pytest.mark.parametrize("speed, distance, expected", [
    (12., 15., "floater"),     # 913a, 4c19: runners measured 16.2 ft out at 13-17 ft/s
    (2., 15., "jump shot"),    # a pull-up stops first
    (12., 20., "jump shot"),   # too far out for a floater
])
def test_shooter_driving_at_the_basket_lets_go_a_floater(speed, distance, expected):
    from app.shots import approach_speed, type_by_distance
    shot, frames = walking_shooter(speed, distance)
    assert approach_speed(shot, frames, FlatCourt()) == pytest.approx(speed)
    type_by_distance([shot], frames, FlatCourt())
    assert shot.shot_type == expected


def test_single_touch_lofted_back_up_soon_after_the_previous_shot_is_a_tip():
    # fffe: the tip took 0.47 s to get back to the basket, longer than a finish at the rim.
    first, tip = arc_shots_reaching([(0, 20), (36, 51)])
    assert (first.shot_type, tip.shot_type) == ("jump shot", "tip")


@pytest.mark.parametrize("hold_from, expected", [(38, "tip"), (28, "layup or dunk")])
def test_gathered_putback_is_not_a_tip(hold_from, expected):
    # bba1: Barnes caught the rebound, came down with it and went back up; a tipper only touches it.
    path = {f: (.45, .3) for f in range(60)}
    path.update({20: BASKET, 44: BASKET})
    path.update({f: (.55, .3) for f in range(hold_from, 41)})
    holders = {f: (2, (.55, .3)) for f in range(hold_from, 41)}
    balls, frames = scene(path, holders, [(20, *basket_box(.8)), (44, *basket_box(.8))])
    shots = [ShotResult(i + 1, 0., release / FPS, 1., "unknown", 0., ["Ball arc detected"], {})
             for i, release in enumerate((0, 40))]
    first, putback = find_attempts(shots, balls, frames, FPS, None, 1.)
    assert putback.shot_type == expected
    assert any(item.startswith("Putback, not a tip") for item in putback.evidence) == (expected != "tip")


@pytest.mark.parametrize("reach, expected", [(16, "layup or dunk"), (31, "floater")])
def test_contact_that_looks_at_the_rim_but_takes_a_floaters_time_is_a_floater(reach, expected, monkeypatch):
    # 699d: in 2D the runner was let go in front of the rim, one torso length below it, and took 0.70 s.
    monkeypatch.setattr(shots_module, "FLOATER_FLIGHT_S", FLOATER_FLIGHT_S)
    path = {f: (.5, .3) for f in range(11)}
    path.update({f: lerp((.5, .3), (.5, .02), (f - 10) / ((reach - 10) / 2)) for f in range(11, (reach + 10) // 2)})
    path.update({f: lerp((.5, .02), BASKET, (f - (reach + 10) // 2) / (reach - (reach + 10) // 2))
                 for f in range((reach + 10) // 2, reach + 1)})
    holders = {f: (1, (.5, .3)) for f in range(11)}
    balls, frames = scene(path, holders, [(reach, *basket_box(.8))], {f: 1 for f in range(11)}, n=reach + 20)
    shot, = find_attempts([], balls, frames, FPS, None, 1.)
    assert shot.attempt["path"] == "rim_attempt" and shot.shot_type == expected


def test_a_shot_seen_never_reaching_a_basket_is_dropped_only_on_a_following_camera():
    path = {f: (.4, .45) for f in range(6)}
    path.update({f: lerp((.4, .45), (.5, .05), (f - 5) / 15) for f in range(6, 21)})
    path.update({f: lerp((.5, .05), (.6, .3), (f - 20) / 15) for f in range(21, 36)})
    holders = {f: (1, (.4, .45)) for f in range(6)}
    events = [(f, "jump_shot", .9, (.35, .3, .45, .7)) for f in range(9)]
    balls, frames = scene(path, holders, events, {f: 1 for f in range(6)})
    assert find_attempts([], balls, frames, FPS, None, 1.) == []
    shot, = find_attempts([], balls, frames, FPS, None, 1., following=False)
    assert shot.shot_type == "jump shot"


@pytest.mark.parametrize("lost, found", [(True, False), (False, True)])
def test_rim_attempt_from_away_needs_its_rise_seen(lost, found):
    # bc0a, 8452: the ball held far out is lost and the net is read as the ball at
    # the basket; the old rise test passed on that jump, but nobody saw the ball go up.
    path = {f: (.42, .45) for f in range(11)}
    path.update({f: lerp((.42, .45), (.5, .12), (f - 10) / 10) for f in range(11, 20) if not lost})
    path.update({f: (.5, .12) for f in range(20, 23)})
    holders = {f: (1, (.42, .45)) for f in range(11)}
    events = [(20, *basket_box(.8)), (21, *basket_box(.8))]
    balls, frames = scene(path, holders, events, {f: 1 for f in range(11)}, n=30)
    shots = find_attempts([], balls, frames, FPS, None, 1.)
    assert len(shots) == int(found)
    if found:
        assert shots[0].attempt["path"] == "rim_attempt" and shots[0].attempt["contact_frame"] == 10


@pytest.mark.parametrize("rim, found", [(RIM, False), (None, True)])
def test_lone_basket_detection_for_a_ball_let_go_away_from_the_rim_needs_no_rim_in_view(rim, found):
    # 62f8, 667b, fd34: ball-in-basket fires on the empty net after the ball, seen
    # going up far out, is lost. With the rim in view the ball never entered its area.
    path = {f: (.42, .45) for f in range(11)}
    path.update({f: lerp((.42, .45), (.45, .25), (f - 10) / 6) for f in range(11, 17)})
    holders = {f: (1, (.42, .45)) for f in range(11)}
    events = [(20, *basket_box(.8)), (21, *basket_box(.8))]
    balls, frames = scene(path, holders, events, {f: 1 for f in range(11)}, n=30)
    shots = find_attempts([], balls, frames, FPS, rim, 1.)
    assert len(shots) == int(found)


def test_hand_on_the_ball_right_after_a_learned_make_is_not_an_attempt():
    def shot(release_s, outcome, outcome_frame=None):
        return ShotResult(1, 0., release_s, release_s + 1., outcome, 0., [], {}, outcome_frame=outcome_frame)
    # e93e: the learned model made the layup a make; the rules, which had it missed, kept the catch in the net.
    shots = [shot(4.4, "missed"), shot(3.9, "made", outcome_frame=round(4. * FPS)), shot(6., "missed"),
             shot(1., "missed", outcome_frame=round(1.2 * FPS))]
    assert shots_module.live_after_makes(shots, FPS) == [1, 2, 3]
    # a dunk still in the hands as it goes through is its own make
    assert shots_module.live_after_makes([shot(4.1, "made", outcome_frame=round(4. * FPS))], FPS) == [0]

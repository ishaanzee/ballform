import pytest

from app.models import Detection, PoseFrame
from app.scoring import _form_metrics, analyze_shots, classify_view


def ball(frame, x, y):
    return Detection(frame, frame / 10, x, y, .9, .01)


def test_made_shot_crosses_rim_on_descent():
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .53, .23), ball(6, .54, .32), ball(7, .55, .43),
        ball(8, .55, .55),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {7: 3.0})
    assert len(shots) == 1
    assert shots[0].outcome == "made"
    assert shots[0].outcome_confidence > .7
    assert shots[0].outcome_frame == 7


def test_made_shot_uses_rim_track_during_camera_pan():
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .56, .23), ball(6, .60, .32), ball(7, .64, .43),
        ball(8, .67, .55),
    ]
    rims = {frame: (.48 + .015 * frame, .36, .14, .08) for frame in range(9)}
    shots = analyze_shots(track, [], 10, rims, {7: 3.0})
    assert len(shots) == 1
    assert shots[0].outcome == "made"
    assert shots[0].outcome_frame == 7


def test_ball_back_above_rim_after_crossing_is_a_rim_out():
    # Same descent through the rim as the made shot, but the ball then pops
    # back up over the rim: a rim-out, or a ball passing in front of it in 2D.
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .53, .23), ball(6, .54, .32), ball(7, .55, .43),
        ball(8, .58, .33), ball(9, .61, .28), ball(10, .64, .30),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {7: 3.0})
    assert len(shots) == 1
    assert shots[0].outcome == "missed"
    assert shots[0].outcome_frame == 7


def test_one_stray_detection_above_rim_does_not_undo_a_make():
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .53, .23), ball(6, .54, .32), ball(7, .55, .43),
        ball(8, .60, .30), ball(9, .55, .55), ball(10, .55, .65),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {7: 3.0})
    assert shots[0].outcome == "made"


def test_rim_found_only_as_the_ball_comes_down_still_scores_the_shot():
    # 8e57: the camera brings the rim into view after the apex.
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .53, .23), ball(6, .54, .32), ball(7, .55, .43),
        ball(8, .55, .55),
    ]
    rims = {frame: (.48, .36, .14, .08) for frame in range(6, 9)}
    shots = analyze_shots(track, [], 10, rims, {7: 3.0})
    assert len(shots) == 1
    assert shots[0].outcome == "made"


def test_late_drop_through_rim_after_hitting_it_is_not_a_make():
    # The ball reaches the rim at frame 7 without crossing its plane, bounces
    # up off it, and only drops through 1.2 s after the apex (rebound or putback).
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .53, .23), ball(6, .54, .30), ball(7, .55, .37),
        ball(8, .56, .30), ball(9, .56, .25), ball(10, .56, .23), ball(11, .55, .26),
        ball(12, .55, .30), ball(13, .55, .34), ball(14, .55, .36), ball(15, .55, .38),
        ball(16, .55, .45), ball(17, .55, .55),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {16: 3.0})
    assert len(shots) == 1
    assert shots[0].outcome == "unknown"


def test_late_drop_through_the_rim_plane_that_falls_beside_the_net_is_a_miss():
    # 913a, f29: the ball sat on the rim's edge and rolled off beside the net long after the apex.
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .53, .23), ball(6, .54, .30), ball(7, .55, .37),
        ball(8, .56, .30), ball(9, .56, .25), ball(10, .56, .23), ball(11, .57, .26),
        ball(12, .58, .30), ball(13, .59, .34), ball(14, .60, .36), ball(15, .61, .38),
        ball(16, .62, .42), ball(17, .65, .47), ball(18, .68, .52),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {16: 3.0})
    assert len(shots) == 1
    assert shots[0].outcome == "missed"
    assert any("beside the net" in item for item in shots[0].evidence)


def test_late_drop_outside_rim_after_hitting_it_is_a_miss():
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .53, .23), ball(6, .54, .30), ball(7, .55, .37),
        ball(8, .58, .30), ball(9, .61, .25), ball(10, .64, .23), ball(11, .66, .26),
        ball(12, .68, .30), ball(13, .70, .34), ball(14, .71, .36), ball(15, .72, .38),
        ball(16, .73, .45), ball(17, .74, .55),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {16: 3.0})
    assert len(shots) == 1
    assert shots[0].outcome == "missed"


def test_crossing_over_the_rim_edge_is_not_called_made():
    # Descends through the rim plane at x=.495, 11% of the rim width in from
    # its left edge: the ball hit the rim there.
    track = [
        ball(0, .24, .70), ball(1, .30, .56), ball(2, .36, .40), ball(3, .42, .25),
        ball(4, .47, .18), ball(5, .48, .23), ball(6, .49, .32), ball(7, .50, .43),
        ball(8, .50, .55),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {7: 3.0})
    assert len(shots) == 1
    assert shots[0].outcome == "unknown"


@pytest.mark.parametrize("after, outcome", [
    # 122e, 9f2f, d76f: still over the edge as it falls on past the rim.
    ([(.50, .47), (.50, .51)], "missed"),
    # Pulled toward the middle: it may have dropped in.
    ([(.53, .47), (.54, .51)], "unknown"),
])
def test_ball_falling_on_beside_the_rim_after_an_edge_crossing_is_a_miss(after, outcome):
    track = [
        ball(0, .24, .70), ball(1, .30, .56), ball(2, .36, .40), ball(3, .42, .25),
        ball(4, .47, .18), ball(5, .48, .23), ball(6, .49, .32), ball(7, .50, .43),
        *(ball(8 + i, x, y) for i, (x, y) in enumerate(after)),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {})
    assert len(shots) == 1
    assert shots[0].outcome == outcome


@pytest.mark.parametrize("after, outcome", [
    # c949, cbf2: blocked away, the ball falls on past the rim's edge while still at net depth.
    ([(.64, .47), (.68, .52)], "missed"),
    # 5c66: rolls off the rim sideways at the net's height.
    ([(.60, .45), (.65, .46), (.70, .46)], "missed"),
    # Through the net: it stays under the rim.
    ([(.55, .47), (.56, .52)], "made"),
    # One stray detection beside the rim is not enough.
    ([(.66, .47), (.56, .52)], "made"),
    # Out of the bottom of the net a made ball can drift aside.
    ([(.55, .47), (.66, .60), (.70, .66)], "made"),
])
def test_ball_seen_beside_the_net_after_crossing_inside_the_rim_is_a_miss(after, outcome):
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .53, .23), ball(6, .54, .32), ball(7, .55, .43),
        *(ball(8 + i, x, y) for i, (x, y) in enumerate(after)),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {7: 3.0})
    assert len(shots) == 1
    assert shots[0].outcome == outcome


def test_ball_bouncing_off_the_rim_without_crossing_it_is_a_miss():
    # Comes down onto the rim (y .35, just above its plane) and bounces high.
    track = [
        ball(0, .30, .70), ball(1, .35, .56), ball(2, .40, .40), ball(3, .46, .25),
        ball(4, .51, .18), ball(5, .53, .25), ball(6, .54, .31), ball(7, .55, .35),
        ball(8, .57, .26), ball(9, .59, .17), ball(10, .61, .14),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {})
    assert len(shots) == 1
    assert shots[0].outcome == "missed"
    assert shots[0].outcome_frame == 7


def test_net_only_motion_cannot_turn_an_airball_into_a_make():
    # The ball is lost before it has a descending path through the rim. This
    # represents an airball that brushes the net from the side or below.
    track = [
        ball(0, .24, .70), ball(1, .31, .54), ball(2, .38, .36), ball(3, .42, .23),
        ball(4, .43, .18), ball(5, .39, .25), ball(6, .34, .34),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {7: {"strength": 8.0}})
    assert len(shots) == 1
    assert shots[0].outcome == "unknown"


def test_outside_rim_crossing_stays_missed_despite_net_motion():
    track = [
        ball(0, .25, .70), ball(1, .31, .56), ball(2, .37, .39), ball(3, .42, .22),
        ball(4, .44, .18), ball(5, .38, .25), ball(6, .35, .34), ball(7, .33, .43),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {7: {"strength": 9.0}})
    assert len(shots) == 1
    assert shots[0].outcome == "missed"


def test_occluded_path_needs_geometry_and_delayed_net_event_for_likely_make():
    track = [
        ball(0, .28, .70), ball(1, .34, .54), ball(2, .41, .36), ball(3, .47, .23),
        ball(4, .50, .18), ball(5, .53, .24), ball(6, .545, .32),
    ]
    shots = analyze_shots(track, [], 10, (.48, .36, .14, .08), {7: {"strength": 3.0}})
    assert len(shots) == 1
    assert shots[0].outcome == "likely made"
    assert shots[0].outcome_frame == 7


def test_unknown_without_rim():
    track = [ball(0, .3, .7), ball(1, .4, .5), ball(2, .5, .2), ball(3, .6, .5), ball(4, .7, .7)]
    shots = analyze_shots(track, [], 5, None)
    assert shots[0].outcome == "unknown"


def test_form_angles_use_image_aspect_and_selected_arm():
    pose = PoseFrame(10, 1.0, {
        "left_shoulder": (.2, .5, .9),
        "left_elbow": (.3, .3, .9),
        "left_wrist": (.4, .3, .9),
    })
    metrics, _ = _form_metrics([pose], [], 10, 10, aspect_ratio=2, handedness="left")
    assert metrics["elbow_angle_at_release_deg"] == pytest.approx(135)
    assert metrics["upper_arm_elevation_deg"] == pytest.approx(45)
    right, _ = _form_metrics([pose], [], 10, 10, aspect_ratio=2)
    assert right["elbow_angle_at_release_deg"] is None


def test_stale_pose_cannot_populate_release_measurements():
    pose = PoseFrame(7, .7, {
        "right_shoulder": (.2, .5, .9),
        "right_elbow": (.3, .3, .9),
        "right_wrist": (.4, .3, .9),
    })
    metrics, cues = _form_metrics([pose], [], 10, 10)
    assert metrics["elbow_angle_at_release_deg"] is None
    assert "unavailable" in cues[0]
    assert not any("No large" in cue for cue in cues)


def test_sparse_detections_cannot_bridge_seconds_to_invent_arc():
    track = [ball(0, .3, .7), ball(1, .4, .5), ball(50, .5, .2), ball(100, .6, .5), ball(101, .7, .7)]
    assert analyze_shots(track, [], 10, None) == []


def test_segment_window_uses_source_frames():
    track = [Detection(f, f / 30, .3 + f / 300, .2 + .001 * (f - 30) ** 2, .9) for f in range(0, 100, 3)]
    shots = analyze_shots(track, [], 30, None)
    assert len(shots) == 1
    assert shots[0].end_s <= 2.5


def test_visible_below_shoulder_bounce_is_not_a_shot():
    track = [ball(0, .3, .9), ball(1, .4, .8), ball(2, .5, .65), ball(3, .6, .8), ball(4, .7, .9)]
    poses = [PoseFrame(2, .2, {"left_shoulder": (.4, .3, .9), "right_shoulder": (.5, .3, .9)})]
    assert analyze_shots(track, poses, 10, None) == []


def test_view_classification_corrects_rectangular_image():
    pose = PoseFrame(0, 0, {
        "left_shoulder": (.4, .3, .9), "right_shoulder": (.6, .3, .9),
        "left_hip": (.4, .8, .9), "right_hip": (.6, .8, .9),
    })
    assert classify_view([pose])[0] == "side"
    assert classify_view([pose], aspect_ratio=2)[0] == "front/rear"


@pytest.mark.parametrize("fps", [30, 60])
def test_smooth_realistic_apex_detected_at_normal_frame_rates(fps):
    track = [Detection(f, f / fps, .2 + .2 * f / fps, .2 + .5 * (f / fps - 1) ** 2, .9)
             for f in range(2 * fps + 1)]
    shots = analyze_shots(track, [], fps, None)
    assert len(shots) == 1
    assert any("Release contact unavailable" in item for item in shots[0].evidence)


def test_game_shot_with_broad_apex_and_visible_release():
    fps = 60
    track = [Detection(f, f / fps, .4 + .002 * (f - 30),
                       .03 + .15 * ((f - 60) / 60) ** 2, .9)
             for f in range(0, 121, 2)]
    release_ball = next(ball for ball in track if ball.frame == 30)
    shooter = PoseFrame(30, 30 / fps, {
        "left_shoulder": (.38, .18, .9), "right_shoulder": (.42, .18, .9),
        "left_hip": (.38, .22, .9), "right_hip": (.42, .22, .9),
        "right_wrist": (release_ball.x, release_ball.y, .9),
    })
    shots = analyze_shots(track, [shooter], fps, None, aspect_ratio=16 / 9, game_mode=True)
    assert len(shots) == 1
    assert shots[0].release_s == .5


def test_monotonic_ball_path_is_not_an_apex():
    track = [Detection(f, f / 30, .2 + f / 200, .8 - f / 100, .9) for f in range(60)]
    assert analyze_shots(track, [], 30, None) == []


@pytest.mark.parametrize("rise, found", [(.4, False), (.6, True)])
def test_game_shot_needs_the_ball_to_rise_above_its_release(rise, found):
    # A floater let go overhead, or a jump shot the camera zooms out from, rises
    # little in the image after the release (d176ae, dd7635): 0.6 torso lengths
    # is a shot, 0.4 is not.
    fps, torso = 60, .2
    release_y, apex_y = .25, .25 - rise * torso
    track = [Detection(f, f / fps, .4 + .002 * (f - 30), apex_y + (release_y - apex_y) * ((f - 60) / 30) ** 2, .9)
             for f in range(30, 91, 2)]
    shooter = PoseFrame(30, 30 / fps, {
        "left_shoulder": (.38, .4, .9), "right_shoulder": (.42, .4, .9),
        "left_hip": (.38, .4 + torso, .9), "right_hip": (.42, .4 + torso, .9),
        "right_wrist": (track[0].x, track[0].y, .9),
    })
    shots = analyze_shots(track, [shooter], fps, None, aspect_ratio=1., game_mode=True)
    assert len(shots) == found


def test_rim_track_gaps_are_bridged_up_to_half_a_second_within_a_shot():
    from app.scoring import _rim_at, bridge_rim_gaps
    box = (.5, .2, .04, .02)
    moved = (.54, .2, .04, .02)
    # 0c86, b2fe: the hoop's detections drop for 0.3-0.5 s while ball and hands cover it.
    rim = {0: box, 25: moved, 100: box, 120: box, 200: box}
    assert _rim_at(rim, 12) is None
    bridged = bridge_rim_gaps(rim, 60., cut_frames=[110])
    assert bridged[12] == pytest.approx((.5 + .04 * 12 / 25, .2, .04, .02))
    assert 60 not in bridged and _rim_at(bridged, 60) is None  # 75 frames: longer than 0.5 s at 60 fps
    assert 115 not in bridged and _rim_at(bridged, 115) is None  # a cut falls in the gap
    assert rim == {0: box, 25: moved, 100: box, 120: box, 200: box}  # the input is left alone
    assert bridge_rim_gaps(box, 60.) == box and bridge_rim_gaps(None, 60.) is None


def flight(fps, frames, x0=.28, y0=.20, vx=.37, vy=-.70, gravity=1.1, radius=.011):
    """A ball let go at (x0, y0), in frame heights per second, on a 16:9 frame."""
    return [Detection(f, f / fps, x0 + vx * f / fps, y0 + vy * f / fps + gravity / 2 * (f / fps) ** 2, .7, radius)
            for f in frames]


@pytest.mark.parametrize("fps", [30, 60])
def test_launch_angle_is_the_climb_at_release_not_the_mean_over_the_window(fps):
    from app.scoring import _trajectory_release_angle
    import math
    # U3A (phone, side-on free throws): the ball leaves at about 45 degrees in the image; a
    # straight line through its first 0.3 s read 31-35 because gravity slows the climb.
    track = flight(fps, range(0, fps))
    true = math.degrees(math.atan2(.70, .37 * 16 / 9))
    assert _trajectory_release_angle(track, 0, fps, 16 / 9) == pytest.approx(true, abs=.5)
    # Three points cannot carry a curve: the straight line is kept.
    assert _trajectory_release_angle(track[:3], 0, fps, 16 / 9) < true


def test_arc_whose_top_is_above_the_frame_is_still_a_shot():
    # U3A_b at 12.3 s: the ball leaves the top of a 720p frame for 0.4 s, longer than a gap
    # in the track is bridged, and comes back down toward the hoop.
    fps = 30
    seen = [b for b in flight(fps, range(0, 46)) if b.y > .02]
    hole = [b.frame for b in flight(fps, range(0, 46)) if b.y <= .02]
    assert len(hole) / fps > .35
    shots = analyze_shots(seen, [], fps, None, aspect_ratio=16 / 9)
    assert len(shots) == 1
    assert shots[0].end_s > hole[-1] / fps  # the descent after the hole belongs to the shot
    assert "left the top of the frame and came back down" in shots[0].evidence[0]
    # A camera that follows play loses the ball off the top for other reasons.
    from app.scoring import arc_apexes
    assert arc_apexes(seen, [], fps, game_mode=True, aspect_ratio=16 / 9) == []


def test_ball_leaving_the_top_of_the_frame_for_good_is_a_shot_with_no_descent():
    # FSa: the hoop is out of frame, so the ball goes up out of the top and never returns.
    fps = 30
    seen = [b for b in flight(fps, range(0, 12)) if b.y > .02]
    shots = analyze_shots(seen, [], fps, None, aspect_ratio=16 / 9)
    assert len(shots) == 1 and shots[0].outcome == "unknown"
    assert "its descent was not seen" in shots[0].evidence[0]


def test_ball_lost_in_the_middle_of_the_frame_is_not_an_arc():
    # The same rising ball lost half way up (hidden, or the detector dropping it) has not
    # left the frame: nothing says where it went.
    fps = 30
    seen = [b for b in flight(fps, range(0, 12), y0=.6) if b.y > .42]
    assert analyze_shots(seen, [], fps, None, aspect_ratio=16 / 9) == []


def test_a_different_ball_after_the_hole_does_not_extend_the_arc():
    # After the ball leaves the top, a detection far from where its sideways speed carries
    # it is something else; the shot ends where the ball left.
    fps = 30
    seen = [b for b in flight(fps, range(0, 12)) if b.y > .02]
    other = [Detection(f, f / fps, .9, .05 + .02 * (f - 24), .7, .011) for f in range(24, 34)]
    shots = analyze_shots(seen + other, [], fps, None, aspect_ratio=16 / 9)
    assert len(shots) == 1 and shots[0].end_s == pytest.approx(seen[-1].time_s, abs=.01)


def test_form_mode_adds_the_shot_only_the_arm_shows():
    from test_form_match import FPS, shooter
    from app.scoring import add_pose_reps
    # qU4, HAz: the ball was never tracked in flight, so no arc and no rep, though the arm
    # was in plain view.
    poses = shooter()
    shots = add_pose_reps([], poses, FPS)
    assert len(shots) == 1 and shots[0].number == 1
    assert 1.4 < shots[0].release_s < 1.7 and shots[0].outcome == "unknown"
    assert shots[0].metrics["elbow_angle_at_release_deg"] > 140
    assert shots[0].metrics["release_angle_2d_deg"] is None
    assert "shooting arm" in shots[0].evidence[0]
    assert add_pose_reps([], poses, FPS, handedness="left") == []


def test_arm_release_is_not_a_second_shot_when_the_arc_was_found():
    from test_form_match import FPS, shooter
    from app.models import ShotResult
    from app.scoring import add_pose_reps
    poses = shooter()
    arm = add_pose_reps([], poses, FPS)[0].release_s

    def arc(release, evidence):
        return ShotResult(1, release, release, release + 1., "made", .8, ["Ball arc detected", evidence],
                          {"release_angle_2d_deg": 47.0, "elbow_angle_at_release_deg": 100.0})
    seen = arc(arm + .06, "Release time estimated from visible shooting-hand/ball proximity")
    assert add_pose_reps([seen], poses, FPS) == [seen]
    assert seen.release_s == arm + .06 and seen.metrics["elbow_angle_at_release_deg"] == 100.0
    # The arc was picked up 0.4 s into its flight with no hand contact: its release is the arm's.
    late = arc(arm + .4, "Release contact unavailable: timestamp uses the start of the visible arc and may precede or follow actual release")
    assert add_pose_reps([late], poses, FPS) == [late]
    assert late.release_s == arm and late.outcome == "made"
    assert late.metrics["release_angle_2d_deg"] == 47.0 and late.metrics["elbow_angle_at_release_deg"] > 140
    assert not any("Release contact unavailable" in item for item in late.evidence)


def test_arcs_the_shooter_did_not_throw_are_not_shots():
    from test_form_match import FPS, shooter
    from app.models import ShotResult
    from app.scoring import add_pose_reps
    poses = shooter()
    arm = add_pose_reps([], poses, FPS)[0].release_s

    def arc(release, evidence):
        return ShotResult(1, release, release, release + .5, "unknown", 0., ["Ball arc detected", evidence], {})
    contact = "Release time estimated from visible shooting-hand/ball proximity"
    unseen = "Release contact unavailable: timestamp uses the start of the visible arc and may precede or follow actual release"
    # HAz: a dribble before the free throw leaves the hand below the shoulder; the rebounder's
    # pass back and a bounce off the rim leave no hand at all.
    dribble, pass_back = arc(.3, contact), arc(arm + 1.6, unseen)
    kept = add_pose_reps([dribble, pass_back], poses, FPS)
    assert [s.release_s for s in kept] == [arm] and kept[0].number == 1
    # With no pose at the arc nothing says it is not a shot.
    off_camera = arc(20., unseen)
    assert off_camera in add_pose_reps([off_camera], poses, FPS)
    # Nor with the shooting arm hidden.
    hidden = [type(p)(p.frame, p.time_s, {k: (v[0], v[1], .1) if "wrist" in k else v for k, v in p.landmarks.items()})
              for p in poses]
    assert dribble in add_pose_reps([dribble], hidden, FPS)


def standing(frames, fps, wrist=(.28, .20), visible=.9):
    """A right-hander facing right on a 16:9 frame: shoulders at y .30, hips at .50 (torso .2)."""
    return [PoseFrame(f, f / fps, {
        "left_shoulder": (.25, .30, .9), "right_shoulder": (.26, .30, .9), "left_hip": (.25, .50, .9),
        "right_hip": (.26, .50, .9), "right_elbow": (.27, .25, visible), "right_wrist": (*wrist, visible),
        "nose": (.27, .25, .9), "left_knee": (.25, .65, .9), "right_knee": (.26, .65, .9),
        "left_ankle": (.25, .80, .9), "right_ankle": (.26, .80, .9)}) for f in frames]


def test_release_is_the_last_frame_the_ball_is_within_the_hands_reach():
    # U3A with the basketball detector: the ball is followed while it is held, a radius from
    # the wrist, and the contact used to end as it rolled up the fingers, 0.09-0.16 s early.
    fps = 30
    held = [Detection(f, f / fps, .28, .20 - .002 * (f + 6), .8, .011) for f in range(-6, 0)]
    track = held + flight(fps, range(0, fps), y0=.188)
    track = [Detection(b.frame + 6, (b.frame + 6) / fps, b.x, b.y, b.confidence, b.radius) for b in track]
    shots = analyze_shots(track, standing(range(0, 40), fps), fps, None, aspect_ratio=16 / 9)
    assert len(shots) == 1
    # In the hand's reach (2.6 ball radii of the wrist) for one more frame after the launch.
    assert shots[0].release_s == pytest.approx(7 / fps, abs=.04)
    assert any("shooting-hand/ball proximity" in item for item in shots[0].evidence)


def test_ball_dipped_at_the_set_point_is_not_a_shot():
    # qU4: lifted to the set point and dipped before the push, the held ball makes a small arc.
    fps = 30
    dip = [Detection(f, f / fps, .28, .19 + .0004 * (f - 10) ** 2, .8, .011) for f in range(0, 21)]
    assert analyze_shots(dip, standing(range(0, 21), fps, wrist=(.28, .22)), fps, None, aspect_ratio=16 / 9) == []
    # Without a pose nobody can say how far a torso is, and the arc stands as before.
    assert len(analyze_shots(dip, [], fps, None, aspect_ratio=16 / 9)) == 1


def test_unseen_release_is_where_the_ball_climbs_fastest():
    from app.scoring import add_pose_reps
    # 73m, from behind: the arm is hidden and the ball is followed while it is lifted. The
    # release used to be the start of the track, up to a second early.
    fps = 30
    lift = [Detection(f, f / fps, .28, .40 - .004 * f, .8, .011) for f in range(0, 30)]
    thrown = flight(fps, range(0, fps), y0=.28)
    track = lift + [Detection(b.frame + 30, (b.frame + 30) / fps, b.x, b.y, b.confidence, b.radius) for b in thrown]
    poses = standing(range(0, 60), fps, visible=.1)
    shots = analyze_shots(track, poses, fps, None, aspect_ratio=16 / 9)
    assert len(shots) == 1 and shots[0].release_s == pytest.approx(1.0, abs=.07)
    assert any("climbs fastest" in item for item in shots[0].evidence)
    assert add_pose_reps(shots, poses, fps, 16 / 9) == shots  # arm hidden: nothing says it is not a shot


def test_bounce_off_the_floor_is_not_a_shot():
    from app.scoring import add_pose_reps
    # tqx: the shooter dribbles in with the arm hidden; the ball coming up off the floor is an
    # arc that starts far below the shoulders.
    fps = 30
    bounce = flight(fps, range(0, fps), x0=.3, y0=.85, vy=-1.75, gravity=2.5)  # up to head height
    poses = standing(range(0, 30), fps, visible=.1)
    shots = analyze_shots(bounce, poses, fps, None, aspect_ratio=16 / 9)
    assert len(shots) == 1
    assert add_pose_reps(shots, poses, fps, 16 / 9) == []

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence

import numpy as np

from app.geometry import distance, elevation_angle, interpolate_crossing, joint_angle
from app.models import Detection, PoseFrame, ShotResult

RimBox = tuple[float, float, float, float]
RimInput = RimBox | Mapping[int, RimBox] | None

# After a downward crossing inside the rim, a ball through the hoop keeps
# falling (rim to floor takes about 0.8 s). A rim-out, or a ball passing in
# front of or behind the rim in the image, comes back up above the rim instead.
REBOUND_S = .6
# A shot falls from its apex to the rim within this long: 1 s of free fall is
# 4.9 m, far higher than any arc rises above the rim (labeled makes took
# 0.08-0.78 s). A later crossing is the ball dropping again after hitting the
# rim or backboard, or a rebound or putback.
ARRIVAL_S = 1.
# A ball through the hoop has its centre at least a ball radius inside the
# rim: 9.4 in ball / 18 in rim is 0.26 rim widths. A centre crossing closer to
# either edge than this hit the rim (labeled makes crossed at 0.34-0.69).
PASS_MARGIN = .25
# Such a ball seen falling on past the rim, its centre still that close to or
# beyond the edge it crossed on every confident detection (at least
# EDGE_FALL_SEEN) down to EDGE_FALL_DEPTH rim-box heights below the rim's top
# within EDGE_FALL_S, fell beside the rim: a ball through the hoop is held
# toward the rim's middle by the net. On the dev labels this held for no make's
# crossing, tested against either edge, at 2-4 detections over 0.2-0.5 s; 3
# rim heights deep it caught one make whose ball swung the net aside.
EDGE_FALL_S = .3
EDGE_FALL_DEPTH = 2.
EDGE_FALL_SEEN = 3
# A shot that comes down to the rim (ball centre lower than BOUNCE_REACH
# rim-box heights above its top edge) and then rises BOUNCE_RISE rim-box
# heights, back above the rim, bounced off the rim or backboard: a made ball
# never rises again near the hoop.
BOUNCE_REACH = 1.
BOUNCE_RISE = 2.
# A ball through the hoop stays inside the net until it drops out of the net's
# bottom, about NET_DEPTH rim-box heights below the rim's top (a net is about
# as long as the rim is wide). Seen beyond either edge of the rim at that depth
# (BESIDE_NET_SEEN confident detections within BESIDE_NET_S of the crossing),
# it went past the rim instead: in 2D a ball falling in front of or behind the
# rim, rolling off it, or knocked away also crosses the plane inside the rim.
NET_DEPTH = 2.2
BESIDE_NET_S = .3
BESIDE_NET_SEEN = 2
# In game mode a shot's ball flies well above the shooter: its apex at least
# FLIGHT_ABOVE of the shooter's torso lengths above the shoulders, after rising
# at least FLIGHT_RISE torso lengths from the release contact. The image rise
# can be small: a floater is let go overhead (d176ae rose 0.71), and broadcasts
# zoom out from a close-up of the shooter as the ball flies (dd7635, 0.65).
FLIGHT_ABOVE = .75
FLIGHT_RISE = .55
# A ball leaving through the top of the frame is last detected whole with its top edge
# within about its own diameter of the frame's edge; after that it is cut off.
TOP_EXIT_DIAMETERS = 1.
# Wrist to fingertips is about 19 cm and a ball's radius 12 cm: at the release the ball's
# centre is about 2.6 of its radii from the wrist.
HAND_REACH_RADII = 2.6
# The release the arm shows and a ball arc are one shot when the arc's first frame is from
# a quarter second before that release (the two estimates of one release differ by a few
# frames) to a second after it (the ball picked up late in a flight of about a second).
POSE_REP_ARC_FROM_S, POSE_REP_ARC_TO_S = -.25, 1.


def _rim_at(rim: RimInput, frame: int) -> RimBox | None:
    """Return a rim box at a source frame, interpolating tracked samples."""
    if rim is None:
        return None
    if not isinstance(rim, Mapping):
        return rim
    if frame in rim:
        return rim[frame]
    keys = sorted(rim)
    index = bisect_left(keys, frame)
    if index == 0 or index == len(keys):
        return None
    left, right = keys[index - 1], keys[index]
    # Do not bridge a tracker failure or camera cut.
    if right - left > 12:
        return None
    amount = (frame - left) / (right - left)
    return tuple(rim[left][i] + amount * (rim[right][i] - rim[left][i]) for i in range(4))  # type: ignore[return-value]


# The rim track drops while the ball and hands cover the hoop (a finish at the rim,
# a make through the net), for up to about half a second (0c86, b2fe). Within one
# camera shot the hoop barely moves in that time, so such gaps are bridged; across
# a cut the hoop on the other side can be another one.
RIM_BRIDGE_S = .5


def bridge_rim_gaps(rim: RimInput, fps: float, cut_frames=()) -> RimInput:
    """A tracked rim with its gaps of up to RIM_BRIDGE_S that no camera cut falls in
    filled in, interpolating between the samples on either side. A fixed box or no
    rim is returned as it is."""
    if not isinstance(rim, Mapping) or not rim:
        return rim
    keys = sorted(rim)
    filled = dict(rim)
    for left, right in zip(keys, keys[1:]):
        if right - left > RIM_BRIDGE_S * fps or any(left < cut <= right for cut in cut_frames):
            continue
        for frame in range(left + 1, right):
            amount = (frame - left) / (right - left)
            filled[frame] = tuple(rim[left][i] + amount * (rim[right][i] - rim[left][i]) for i in range(4))
    return filled


def rim_by_arrival(rim: RimInput, apex_frame: int, fps: float) -> bool:
    """True when a rim is known at the apex or before the ball can arrive (ARRIVAL_S).

    A camera following the ball can bring the rim into view, or the rim
    detector find it, only as the ball comes down to it.
    """
    return any(_rim_at(rim, frame) is not None for frame in range(apex_frame, round(apex_frame + ARRIVAL_S * fps) + 1))


def _point(pose: PoseFrame, name: str, aspect_ratio: float = 1.0) -> tuple[float, float] | None:
    value = pose.landmarks.get(name)
    if value is None or value[2] < 0.35:
        return None
    return value[0] * aspect_ratio, value[1]


def _nearest_pose(poses: Sequence[PoseFrame], frame: int, fps: float) -> PoseFrame | None:
    pose = min(poses, key=lambda p: abs(p.frame - frame), default=None)
    return pose if pose and abs(pose.frame - frame) / fps <= .15 else None


def classify_view(poses: Sequence[PoseFrame], aspect_ratio: float = 1.0) -> tuple[str, float]:
    ratios = []
    for pose in poses:
        ls, rs = _point(pose, "left_shoulder", aspect_ratio), _point(pose, "right_shoulder", aspect_ratio)
        lh, rh = _point(pose, "left_hip", aspect_ratio), _point(pose, "right_hip", aspect_ratio)
        if all((ls, rs, lh, rh)):
            shoulder_width = distance(ls, rs)  # type: ignore[arg-type]
            torso = distance(((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2), ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2))  # type: ignore[index]
            if torso > 1e-5:
                ratios.append(shoulder_width / torso)
    if not ratios:
        return "unknown", 0.0
    ratio = float(np.median(ratios))
    if ratio > 0.72:
        return "front/rear", min(1.0, (ratio - 0.55) / 0.45)
    if ratio < 0.50:
        return "side", min(1.0, (0.67 - ratio) / 0.35)
    return "oblique", 0.65


def _release_proximity(pose, detection, side, aspect_ratio, game_mode):
    wrist = _point(pose, f"{side}_wrist", aspect_ratio)
    if wrist is None or detection is None:
        return None
    proximity = distance(wrist, (detection.x * aspect_ratio, detection.y))
    if not game_mode:
        return proximity
    body = [_point(pose, name, aspect_ratio) for name in
            ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]
    if not all(body):
        return None
    shoulder = tuple((body[0][i]+body[1][i])/2 for i in (0, 1))
    hip = tuple((body[2][i]+body[3][i])/2 for i in (0, 1))
    torso = distance(shoulder, hip)
    # Waist-level contact followed by a bounce is not a shot release. Scaling
    # to the player's body avoids a large fixed-radius contact test in wide views.
    if (torso <= 0 or proximity > .9 * torso or detection.confidence < .4
            or wrist[1] > shoulder[1] + .15*torso):
        return None
    return proximity / torso * .10


def find_release(ball: Sequence[Detection], poses: Sequence[PoseFrame], start: int, apex: int, aspect_ratio: float = 1.0, handedness: str = "right", game_mode: bool = False) -> int:
    candidates: list[tuple[float, int]] = []
    by_frame = {b.frame: b for b in ball}
    for pose in poses:
        if not start <= pose.frame <= apex:
            continue
        detection = by_frame.get(pose.frame)
        for side in (("left", "right") if game_mode else (handedness,)):
            proximity = _release_proximity(pose, detection, side, aspect_ratio, game_mode)
            if proximity is not None:
                candidates.append((proximity, pose.frame))
    if candidates and min(c[0] for c in candidates) <= .12:
        near_frame = min(candidates)[1]
        # The release follows the last close hand/ball contact before separation.
        threshold = min(.12, max(0.035, min(c[0] for c in candidates) * 1.8))
        if not game_mode:
            # A ball followed while it is held sits a ball radius from the wrist, and 1.8 times
            # that ends the contact as the ball rolls up the fingers, a few frames before it
            # leaves them (U3A: 0.09-0.16 s early). It is in the hand for as long as its
            # centre is within the hand's reach of the wrist.
            radii = [_radius_y(by_frame[f], aspect_ratio) for _, f in candidates if by_frame[f].radius > 0]
            if radii:
                threshold = min(.12, max(threshold, HAND_REACH_RADII * float(np.median(radii))))
        close = [f for d, f in candidates if d <= threshold and f >= near_frame]
        return max(close, default=near_frame)
    return start if game_mode else _fastest_rise(ball, start, apex)


def _fastest_rise(ball: Sequence[Detection], start: int, apex: int) -> int:
    """Frame at which the ball climbs fastest between ``start`` and ``apex``: the release when
    no hand was seen on the ball. The hand speeds the ball up until it lets go and gravity
    slows it from then on. A ball followed while it was still held (the shooter seen from
    behind, the arm hidden: 73m) otherwise had its release put at the start of the track, up
    to a second early."""
    seen = sorted((b for b in ball if start <= b.frame <= apex), key=lambda b: b.frame)
    if len(seen) < 3:
        return start
    climb = [(before.y - after.y) / (after.frame - before.frame) for before, after in zip(seen, seen[2:])]
    return seen[1 + max(range(len(climb)), key=climb.__getitem__)].frame


def _trajectory_release_angle(ball: Sequence[Detection], release_frame: int, fps: float, aspect_ratio: float = 1.0) -> float | None:
    pts = [b for b in ball if release_frame <= b.frame <= release_frame + max(3, round(fps * 0.30))]
    if len(pts) < 3:
        return None
    x = np.asarray([p.x * aspect_ratio for p in pts])
    y = np.asarray([p.y for p in pts])
    t = np.asarray([(p.frame - release_frame) / fps for p in pts])
    vx = float(np.polyfit(t, x, 1)[0])
    vy = float(np.polyfit(t, y, 1)[0])
    if len(pts) >= 4:
        # Gravity slows the rise all through the window, so a straight line gives the mean
        # climb over 0.3 s, not the climb at release: a 52 degree free throw reads 43. Fit
        # the fall as well and take the slope at the release. A fit that curves upward is
        # noise (the ball still in the hand), and the straight line is kept.
        fall, climb, _ = (float(c) for c in np.polyfit(t, y, 2))
        if fall > 0:
            vy = climb
    return math.degrees(math.atan2(-vy, abs(vx)))


def _form_metrics(poses: Sequence[PoseFrame], ball: Sequence[Detection], release: int, fps: float, aspect_ratio: float = 1.0, handedness: str = "right") -> tuple[dict, list[str]]:
    pose = _nearest_pose(poses, release, fps)
    metrics: dict[str, float | str | None] = {
        "elbow_angle_at_release_deg": None,
        "set_point_elbow_angle_deg": None,
        "upper_arm_elevation_deg": None,
        "wrist_over_elbow_pct_shoulder_width": None,
        "release_height_body_ratio": None,
        "follow_through_extension_deg": None,
        "release_angle_2d_deg": _trajectory_release_angle(ball, release, fps, aspect_ratio),
    }
    cues: list[str] = []
    if pose:
        shoulder, elbow, wrist = (_point(pose, f"{handedness}_{k}", aspect_ratio) for k in ("shoulder", "elbow", "wrist"))
        if shoulder and elbow and wrist:
            metrics["elbow_angle_at_release_deg"] = _round(joint_angle(shoulder, elbow, wrist))
            metrics["upper_arm_elevation_deg"] = _round(elevation_angle(shoulder, elbow))
            ls, rs = _point(pose, "left_shoulder", aspect_ratio), _point(pose, "right_shoulder", aspect_ratio)
            width = distance(ls, rs) if ls and rs else 0
            if width > 1e-5:
                metrics["wrist_over_elbow_pct_shoulder_width"] = round(100 * (wrist[0] - elbow[0]) / width, 1)
            nose = _point(pose, "nose")
            ankles = [_point(pose, "left_ankle"), _point(pose, "right_ankle")]
            visible_ankles = [p for p in ankles if p]
            if nose and visible_ankles:
                foot_y = max(p[1] for p in visible_ankles)
                height = foot_y - nose[1]
                if height > 1e-5:
                    metrics["release_height_body_ratio"] = round((foot_y - wrist[1]) / height, 2)

    pre_angles, post_angles = [], []
    for p in poses:
        s, e, w = (_point(p, f"{handedness}_{k}", aspect_ratio) for k in ("shoulder", "elbow", "wrist"))
        if s and e and w:
            angle = joint_angle(s, e, w)
            if angle is not None and release - fps <= p.frame <= release:
                pre_angles.append(angle)
            if angle is not None and release <= p.frame <= release + 0.5 * fps:
                post_angles.append(angle)
    metrics["set_point_elbow_angle_deg"] = _round(min(pre_angles, default=None))
    metrics["follow_through_extension_deg"] = _round(max(post_angles, default=None))

    if metrics["elbow_angle_at_release_deg"] is None:
        cues.append("Release arm mechanics unavailable: no sufficiently visible shooting arm within 0.15 seconds of the estimated release.")
    else:
        cues.append("Compare projected arm angles with your own shots from the same camera position; this view does not establish an ideal joint angle.")
    if metrics["release_angle_2d_deg"] is not None:
        cues.append("Launch angle is a camera-plane estimate and changes with camera orientation; it is not a calibrated 3D launch angle.")
    return metrics, cues


def _round(value: float | None) -> float | None:
    return round(value, 1) if value is not None and math.isfinite(value) else None


def _radius_y(ball: Detection, aspect_ratio: float) -> float:
    """Ball radius as a fraction of frame height (``Detection.radius`` is of the longer side)."""
    return ball.radius * max(aspect_ratio, 1.0)


def left_through_top(ordered: Sequence[Detection], index: int, fps: float, aspect_ratio: float = 1.0) -> bool:
    """True when ``ordered[index]`` is the last sight of a ball rising out of the top of the frame.

    A phone framed on the shooter and the hoop often cuts off the top of the arc: the ball is
    then unseen at its apex, for longer than a track gap is bridged when the arc is high. Its
    top edge is within TOP_EXIT_DIAMETERS ball diameters of the frame's top, it climbed to there
    over the last quarter second with no gap, and it is not seen on the following frames (a
    hole longer than analysis interpolates, or the end of the track). Only for a fixed camera:
    a camera that follows play loses the ball off the top for other reasons.
    """
    ball = ordered[index]
    radius = _radius_y(ball, aspect_ratio)
    hole = max(2, round(fps * .25))
    if radius <= 0 or ball.y - radius > 2 * TOP_EXIT_DIAMETERS * radius:
        return False
    if index + 1 < len(ordered) and ordered[index + 1].frame - ball.frame <= hole:
        return False
    rise = [b for b in ordered[max(0, index - hole):index] if ball.frame - b.frame <= hole]
    if len(rise) < 2 or any(b.frame - a.frame > max(2, round(fps * .1)) for a, b in zip(rise, [*rise[1:], ball])):
        return False
    return rise[0].y - ball.y > max(.015, 2 * radius) and all(a.y > b.y for a, b in zip(rise, [*rise[1:], ball]))


def returns_from_top(ordered: Sequence[Detection], index: int, fps: float, aspect_ratio: float = 1.0) -> bool:
    """True when the detection after ``ordered[index]`` (a ball that left through the top of the
    frame) is that ball coming back down: it reappears where its sideways speed at the exit
    carries it (a ball in flight keeps that speed), and falls from there."""
    if index + 2 >= len(ordered) or index < 2:
        return False
    out, back, after = ordered[index], ordered[index + 1], ordered[index + 2]
    hole = max(2, round(fps * .25))
    before = [b for b in ordered[max(0, index - hole):index + 1] if out.frame - b.frame <= hole]
    if len(before) < 3 or after.frame - back.frame > hole or after.y <= back.y:
        return False
    speed = float(np.polyfit([b.frame for b in before], [b.x for b in before], 1)[0])
    travelled = speed * (back.frame - out.frame)
    return abs(back.x - out.x - travelled) * aspect_ratio <= max(3 * _radius_y(out, aspect_ratio), .25 * abs(travelled) * aspect_ratio)


def arc_apexes(ordered: Sequence[Detection], poses: Sequence[PoseFrame], fps: float,
               game_mode: bool = False, aspect_ratio: float = 1.0) -> list[int]:
    """Frames of ball arc apexes, at most one per second; ``ordered`` is sorted by frame.

    Outside game mode (one shooter, fixed camera) an arc whose top is above the frame counts
    too: its apex is the last frame before the ball left through the top (left_through_top).
    """
    # Candidate apexes: strong upward approach, downward departure, and enough prominence.
    candidates: list[int] = []
    # Wide game footage often has a broad apex near the top of the image.
    # Measure rise and fall over a longer window there; release contact and
    # shoulder-height checks still guard against calling a dribble a shot.
    gap = max(1, round(fps * (0.4 if game_mode else 0.25)))
    frames = [b.frame for b in ordered]
    max_gap = max(2, round(fps * .35))

    def keep(current: Detection) -> None:
        if not candidates or current.frame - candidates[-1] > fps * 1.0:
            candidates.append(current.frame)
        elif current.y < next(b.y for b in ordered if b.frame == candidates[-1]):
            candidates[-1] = current.frame

    for i in range(1, len(ordered)):
        current = ordered[i]
        if not game_mode and left_through_top(ordered, i, fps, aspect_ratio):
            keep(current)
            continue
        if i == len(ordered) - 1:
            break
        if current.y > ordered[i - 1].y or current.y > ordered[i + 1].y:
            continue
        before_idx = max(0, bisect_right(frames, current.frame - gap) - 1)
        after_idx = min(len(ordered) - 1, bisect_left(frames, current.frame + gap))
        before, after = ordered[before_idx], ordered[after_idx]
        if any(b - a > max_gap for a, b in zip(frames[before_idx:after_idx], frames[before_idx + 1:after_idx + 1])):
            continue
        if before.y - current.y > 0.015 and after.y - current.y > 0.015:
            # Detector ordering is not identity in games; a random player's shoulder
            # height cannot determine whether another player's ball is a dribble.
            pose = None if game_mode else _nearest_pose(poses, current.frame, fps)
            shoulders = [_point(pose, name) for name in ("left_shoulder", "right_shoulder")] if pose else []
            # Only reject an obvious below-shoulder bounce, with both shoulders visible.
            if len(shoulders) == 2 and all(shoulders) and current.y > max(p[1] for p in shoulders) + .05:
                continue
            keep(current)
    return candidates


def bounced_out(track: Sequence[Detection], frame: int, rim: RimInput, fps: float) -> bool:
    """True when the ball is seen back above the rim within REBOUND_S after crossing it at ``frame``.

    Above the rim is the ball centre over the rim box's top edge, on two
    confident detections: one stray detection is not a bounce.
    """
    above = 0
    for b in track:
        if not frame < b.frame <= frame + REBOUND_S * fps or b.confidence < .45:
            continue
        box = _rim_at(rim, b.frame)
        # Near the hoop: a detection jumping to a far-off object is not the ball bouncing.
        if (box is not None and box[0] - box[2] <= b.x <= box[0] + 2 * box[2]
                and b.y < box[1]):
            above += 1
            if above >= 2:
                return True
    return False


def fell_beside(track: Sequence[Detection], frame: int, left: bool, rim: RimInput, fps: float) -> bool:
    """True when the ball, after crossing the rim plane over its ``left`` (or right) edge at ``frame``,
    falls on past the rim still over or beyond that edge."""
    seen = 0
    for b in track:
        if not frame <= b.frame <= frame + EDGE_FALL_S * fps or b.confidence < .45:
            continue
        box = _rim_at(rim, b.frame)
        if box is None or not box[1] + .5 * box[3] <= b.y <= box[1] + EDGE_FALL_DEPTH * box[3]:
            continue
        u = (b.x - box[0]) / box[2]
        if (u >= PASS_MARGIN) if left else (u <= 1 - PASS_MARGIN):
            return False
        seen += 1
    return seen >= EDGE_FALL_SEEN


def beside_net(track: Sequence[Detection], frame: int, rim: RimInput, fps: float) -> bool:
    """True when the ball, after crossing the rim plane at ``frame``, is seen beyond either edge of
    the rim at net depth: it fell past the rim, not through the net."""
    seen = 0
    for b in track:
        if not frame <= b.frame <= frame + BESIDE_NET_S * fps or b.confidence < .45:
            continue
        box = _rim_at(rim, b.frame)
        if (box is None or not box[1] + .5 * box[3] <= b.y <= box[1] + NET_DEPTH * box[3]
                or box[0] <= b.x <= box[0] + box[2]):
            continue
        seen += 1
        if seen >= BESIDE_NET_SEEN:
            return True
    return False


def rim_bounce(track: Sequence[Detection], start: int, end: float, rim: RimInput, fps: float) -> int | None:
    """Frame where the descending ball reached the rim between ``start`` and ``end`` and then bounced back up."""
    seen = [b for b in track if start <= b.frame <= end + REBOUND_S * fps and b.confidence >= .45]
    for b in seen:
        box = _rim_at(rim, b.frame)
        if (b.frame > end or box is None or not box[0] - .5 * box[2] <= b.x <= box[0] + 1.5 * box[2]
                or b.y < box[1] - BOUNCE_REACH * box[3]):
            continue
        rising = [a for a in seen if b.frame < a.frame <= b.frame + REBOUND_S * fps
                  and (box2 := _rim_at(rim, a.frame)) is not None
                  and box2[0] - box2[2] <= a.x <= box2[0] + 2 * box2[2]
                  and a.y < min(box2[1], b.y - BOUNCE_RISE * box2[3])]
        if len(rising) >= 2:
            return b.frame
    return None


def rim_outcome(segment: Sequence[Detection], apex_frame: int, rim: RimInput,
                net_motion: dict[int, float | dict[str, float]] | None, fps: float,
                track: Sequence[Detection] | None = None) -> tuple[str, float, list[str], int | None]:
    """Made/missed from the descent after ``apex_frame``; the caller checks a rim is known by arrival.

    ``track`` is the ball track to follow after a crossing when it runs past ``segment``.
    """
    outcome, confidence, evidence, outcome_frame = "unknown", 0.0, [], None
    descending = [b for b in segment if b.frame >= apex_frame]
    def box_inside(x: float, box: RimBox) -> bool:
        return box[0] - .08 * box[2] <= x <= box[0] + 1.08 * box[2]
    crossings = []
    for p1, p2 in zip(descending, descending[1:]):
        rim1, rim2 = _rim_at(rim, p1.frame), _rim_at(rim, p2.frame)
        if rim1 is None or rim2 is None:
            continue
        plane1, plane2 = rim1[1] + .45 * rim1[3], rim2[1] + .45 * rim2[3]
        relative1, relative2 = p1.y - plane1, p2.y - plane2
        if relative1 > 0 or relative2 <= relative1 or relative2 < 0:
            continue
        amount = -relative1 / max(relative2 - relative1, 1e-9)
        x = p1.x + amount * (p2.x - p1.x)
        crossing_rim = tuple(rim1[i] + amount * (rim2[i] - rim1[i]) for i in range(4))
        if p2.frame - p1.frame <= max(3, fps * 0.25):
            crossings.append((p2.frame, x, crossing_rim, box_inside(x, crossing_rim)))
    arrival = apex_frame + ARRIVAL_S * fps
    late = [(f, is_inside) for f, _, _, is_inside in crossings if f > arrival]
    crossings = [c for c in crossings if c[0] <= arrival]
    inside = [(f, x, box) for f, x, box, is_inside in crossings if is_inside]
    flow = net_motion or {}
    def motion_event(start: int, end: int) -> tuple[float, int | None]:
        """Return net-specific motion, not camera/background motion.

        Older callers can still pass a numeric, baseline-normalized
        value. Newer callers pass ``strength`` after subtracting a
        surrounding reference region.
        """
        candidates = []
        for frame, value in flow.items():
            if not start <= frame <= end:
                continue
            score = float(value.get("strength", 0.0)) if isinstance(value, dict) else float(value)
            candidates.append((score, frame))
        return max(candidates, default=(0.0, None))

    if inside and bounced_out(track or segment, inside[0][0], rim, fps):
        outcome = "missed"
        outcome_frame = inside[0][0]
        confidence = .66
        evidence.append("Ball crossed the rim plane inside the rim, then came back up above the rim: a rim-out or "
                        "a ball passing in front of or behind the rim")
    elif inside and not PASS_MARGIN <= (edge_u := (inside[0][1] - inside[0][2][0]) / inside[0][2][2]) <= 1 - PASS_MARGIN:
        if fell_beside(track or segment, inside[0][0], edge_u < .5, rim, fps):
            outcome, confidence, outcome_frame = "missed", .66, inside[0][0]
            evidence.append("Ball centre crossed the rim plane over the rim's edge and kept falling beside the rim")
        else:
            # It may still have rolled in or out unseen, so this is not called.
            evidence.append("Ball centre crossed the rim plane over the rim's edge, too close to it to pass through "
                            "cleanly: it hit the rim, and whether it then dropped in was not seen")
    elif inside and beside_net(track or segment, inside[0][0], rim, fps):
        outcome, confidence, outcome_frame = "missed", .66, inside[0][0]
        evidence.append("Ball crossed the rim plane inside the rim, then was seen beside the rim at net depth: it "
                        "fell past the rim (in front of or behind it, or knocked away) instead of through the net")
    elif inside:
        crossing_frame = inside[0][0]
        motion_score, motion_frame = motion_event(crossing_frame, round(crossing_frame + .35 * fps))
        outcome = "made"
        outcome_frame = crossing_frame
        confidence = min(0.98, 0.68 + 0.18 * min(1.0, motion_score / 2.5))
        evidence += ["Ball center crossed the rim plane downward inside the rim",
                     f"Net-specific motion score: {motion_score:.1f}× baseline"]
    elif crossings:
        outcome = "missed"
        confidence = 0.74
        evidence.append("Descending ball crossed the rim plane outside the rim")
    elif late:
        # The shot did not come down through the rim plane on arrival (it hit
        # the rim or backboard, or was hidden); the ball came down later.
        frame, through = late[0]
        delay = f"{(frame - apex_frame) / fps:.2f} s after the arc's apex, too late for the shot's first arrival"
        how = ("outside the rim" if not through else
               "through the rim and bounced back up" if bounced_out(track or segment, frame, rim, fps) else
               "through the rim's plane and then beside the net" if beside_net(track or segment, frame, rim, fps) else
               None)
        if how is None:
            evidence.append(f"The ball dropped through the rim {delay}: a rattle-in, a rebound or a putback, "
                            "so it is not called")
        else:
            outcome, confidence, outcome_frame = "missed", .66, frame
            evidence.append(f"The ball came down {how} {delay}, with no earlier crossing through the rim")
    elif (bounce := rim_bounce(track or segment, apex_frame, arrival, rim, fps)) is not None:
        outcome, confidence, outcome_frame = "missed", .66, bounce
        evidence.append("The ball came down to the rim without crossing its plane and bounced back up")
    else:
        # A moving net alone is never enough: an airball can brush the
        # net. When the ball is occluded at the hoop, require a descending
        # path that projects through the rim *and* a delayed net event.
        pre_rim = [b for b in descending if (box := _rim_at(rim, b.frame)) is not None
                   and b.y <= box[1] + .8 * box[3] and b.frame <= arrival]
        last = pre_rim[-1] if pre_rim else None
        projected_u = None
        if last:
            prior = [b for b in descending if b.frame < last.frame and b.y < last.y
                     and last.frame - b.frame <= max(3, round(.25 * fps))]
            last_rim = _rim_at(rim, last.frame)
            if prior and last_rim:
                previous = prior[-1]
                previous_rim = _rim_at(rim, previous.frame)
                # Unlike a measured crossing, this intentionally projects
                # the final visible descent beyond the last detection.
                if previous_rim:
                    previous_y = previous.y - (previous_rim[1] + .45 * previous_rim[3])
                    last_y = last.y - (last_rim[1] + .45 * last_rim[3])
                    if previous_y < last_y < 0:
                        alpha = -previous_y / (last_y - previous_y)
                        previous_u = (previous.x - previous_rim[0]) / previous_rim[2]
                        last_u = (last.x - last_rim[0]) / last_rim[2]
                        projected_u = previous_u + alpha * (last_u - previous_u)
        path_through_rim = projected_u is not None and -.08 <= projected_u <= 1.08
        if last and path_through_rim:
            motion_score, motion_frame = motion_event(last.frame, round(last.frame + .4 * fps))
            if motion_score >= 2.2:
                outcome = "likely made"
                outcome_frame = motion_frame or last.frame
                confidence = min(.72, .52 + .10 * min(2.0, motion_score / 2.2))
                evidence += ["Ball was occluded on a descending path projected through the rim",
                             f"Net-specific motion score: {motion_score:.1f}× baseline"]
            else:
                evidence.append("Ball was occluded near the rim, but no net-specific motion confirmed the event")
        else:
            evidence.append("No reliable rim-plane crossing was visible")
    return outcome, confidence, evidence, outcome_frame


def analyze_shots(
    ball: Sequence[Detection],
    poses: Sequence[PoseFrame],
    fps: float,
    rim: RimInput,
    net_motion: dict[int, float | dict[str, float]] | None = None,
    aspect_ratio: float = 1.0,
    handedness: str = "right",
    game_mode: bool = False,
) -> list[ShotResult]:
    """Segment arcs and calculate form/outcome. Coordinates are normalized 0..1."""
    if fps <= 0 or not math.isfinite(fps) or aspect_ratio <= 0 or not math.isfinite(aspect_ratio):
        raise ValueError("fps and aspect_ratio must be finite and positive")
    if handedness not in {"left", "right"}:
        raise ValueError("handedness must be left or right")
    if len(ball) < 4:
        return []
    from app.outcome_model import remember  # imports this module

    ordered = sorted(ball, key=lambda b: b.frame)
    frames = [b.frame for b in ordered]
    max_gap = max(2, round(fps * .35))
    candidates = arc_apexes(ordered, poses, fps, game_mode, aspect_ratio)

    results: list[ShotResult] = []
    for apex_frame in candidates:
        apex_idx = min(range(len(ordered)), key=lambda i: abs(ordered[i].frame - apex_frame))
        lo = bisect_left(frames, apex_frame - fps * 1.25)
        hi = bisect_right(frames, apex_frame + fps * 1.5) - 1
        above_frame = not game_mode and left_through_top(ordered, apex_idx, fps, aspect_ratio)
        # The ball comes back into view on its way down: the arc carries on across the hole.
        returned = above_frame and apex_idx < hi and returns_from_top(ordered, apex_idx, fps, aspect_ratio)
        for index in range(apex_idx, lo, -1):
            if frames[index] - frames[index - 1] > max_gap:
                lo = index
                break
        for index in range(apex_idx, hi):
            if frames[index + 1] - frames[index] > max_gap and not (returned and index == apex_idx):
                hi = index
                break
        segment = ordered[lo : hi + 1]
        release = find_release(segment, poses, segment[0].frame, apex_frame, aspect_ratio, handedness, game_mode)
        release_ball = next((b for b in segment if b.frame == release), None)
        release_contact = release_ball is not None and any(
            p.frame == release and (proximity := _release_proximity(p, release_ball, side, aspect_ratio, game_mode)) is not None
            and proximity <= .12
            for p in poses
            for side in (("left", "right") if game_mode else (handedness,))
        )
        if game_mode and not release_contact:
            continue
        if not game_mode and release_ball is not None and not above_frame:
            # A ball lifted to the set point and dipped before the push makes a small arc of
            # its own while still in the hands (qU4, half a second before each release), and
            # an empty net boxed as a ball makes one where the track jumps to it (73m). A
            # shot's ball flies: it rises from the release by FLIGHT_RISE torso lengths, as in
            # game mode, unless it left the frame before it could.
            body = _nearest_pose(poses, release, fps)
            parts = [_point(body, name, aspect_ratio) for name in
                     ("left_shoulder", "right_shoulder", "left_hip", "right_hip")] if body else []
            if parts and all(parts):
                torso = distance(((parts[0][0] + parts[1][0]) / 2, (parts[0][1] + parts[1][1]) / 2),
                                 ((parts[2][0] + parts[3][0]) / 2, (parts[2][1] + parts[3][1]) / 2))
                if release_ball.y - ordered[apex_idx].y < FLIGHT_RISE * torso:
                    continue
        if game_mode:
            apex_ball = ordered[apex_idx]
            flight_supported = False
            for pose in poses:
                if pose.frame != release or not any(
                        (contact := _release_proximity(pose, release_ball, side, aspect_ratio, True)) is not None
                        and contact <= .12 for side in ('left', 'right')):
                    continue
                body = [_point(pose, name, aspect_ratio) for name in
                        ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')]
                if not all(body):
                    continue
                shoulder = tuple((body[0][i]+body[1][i])/2 for i in (0,1))
                hip = tuple((body[2][i]+body[3][i])/2 for i in (0,1))
                torso = distance(shoulder, hip)
                if apex_ball.y < shoulder[1] - FLIGHT_ABOVE*torso and release_ball.y-apex_ball.y >= FLIGHT_RISE*torso:
                    flight_supported = True
                    break
            if not flight_supported:
                continue
        outcome, confidence, evidence, outcome_frame = "unknown", 0.0, ["Ball arc detected"], None
        if above_frame:
            evidence[0] = ("Ball arc detected: the ball left the top of the frame"
                           + (" and came back down into view" if returned else " and its descent was not seen"))
        evidence.append(
            "Release time estimated from visible shooting-hand/ball proximity"
            if release_contact else
            "Release contact unavailable: timestamp uses the start of the visible arc and may precede or follow actual release"
            if game_mode else
            "Release contact unavailable: the hand was not seen on the ball, so the release is taken where the ball climbs fastest"
        )
        measured = rim_by_arrival(rim, apex_frame, fps)
        if measured:
            outcome, confidence, rim_evidence, outcome_frame = rim_outcome(
                segment, apex_frame, rim, net_motion, fps, ordered)
            evidence += rim_evidence
        else:
            evidence.append("Outcome unavailable because the rim was not marked")
        metrics, cues = ({}, []) if game_mode else _form_metrics(poses, segment, release, fps, aspect_ratio, handedness)
        results.append(ShotResult(
            number=len(results) + 1,
            start_s=round(segment[0].time_s, 2),
            release_s=round(release / fps, 2),
            end_s=round(segment[-1].time_s, 2),
            outcome=outcome,
            outcome_confidence=round(confidence, 2),
            evidence=evidence,
            metrics=metrics,
            cues=cues,
            outcome_frame=outcome_frame,
        ))
        if release_ball is not None:
            results[-1].__dict__["_release_ball_y"] = release_ball.y  # read by _thrown_by_shooter; not serialized
        if measured:
            remember(results[-1], apex_frame, segment, ordered)
    return results


def _thrown_by_shooter(shot: ShotResult, poses: Sequence[PoseFrame], fps: float, aspect_ratio: float,
                       handedness: str) -> bool:
    """False when a ball arc is plainly not the shooter's shot: every ball that goes up and
    comes down is an arc, and a gym clip has many that are not shots (a dribble before a free
    throw, the rebounder's pass back, the ball bouncing off the rim or the floor).

    With the shooter's pose in view at the arc's start, a shot is let go by the shooting hand
    (hand and ball seen together) with the wrist no lower than the shoulder, allowing 0.15
    torso lengths as game mode does. Without a pose there, or with the arm hidden, nothing
    says it is not a shot and it is kept. Whatever the arm shows, a ball that starts its climb
    below the shoulders, or is already coming down, is not a shot.
    """
    launch = shot.metrics.get("release_angle_2d_deg")
    if launch is not None and launch <= 0:
        return False  # a shot's ball goes up from the release; this one was already coming down
    pose = _nearest_pose(poses, round(shot.release_s * fps), fps)
    if pose is None:
        return True
    hips = [_point(pose, f"{side}_hip", aspect_ratio) for side in ("left", "right")]
    shoulders = [_point(pose, f"{side}_shoulder", aspect_ratio) for side in ("left", "right")]
    torso = (distance(((shoulders[0][0] + shoulders[1][0]) / 2, (shoulders[0][1] + shoulders[1][1]) / 2),
                      ((hips[0][0] + hips[1][0]) / 2, (hips[0][1] + hips[1][1]) / 2)) if all(hips) and all(shoulders) else 0.)
    ball_y = shot.__dict__.get("_release_ball_y")
    if ball_y is not None and torso > 0 and ball_y > max(point[1] for point in shoulders) + .15 * torso:
        return False  # let go, or first rising, below the shoulders: a dribble or a bounce off the floor
    shoulder, wrist = (_point(pose, f"{handedness}_{k}", aspect_ratio) for k in ("shoulder", "wrist"))
    if shoulder is None or wrist is None:
        return True
    if not any(item.startswith("Release time estimated") for item in shot.evidence):
        return False
    return wrist[1] <= shoulder[1] + .15 * torso


def add_pose_reps(shots: list[ShotResult], poses: Sequence[PoseFrame], fps: float, aspect_ratio: float = 1.0,
                  handedness: str = "right") -> list[ShotResult]:
    """Form mode's shots with the ones only the shooting arm shows, in time order.

    A shot is found from the ball's arc, so a ball the detector loses in flight (motion blur,
    an unusual ball, a busy background) loses the whole rep, arm measurements included, though
    the arm was in plain view. ``app.form_signature`` finds a shot from the arm alone: the
    wrist rises above the nose while the elbow opens from its set point. Each such rep with
    no arc of its own is added with the arm measurements, no launch angle and no outcome. An
    arc whose release contact was not seen takes the arm's release time instead of the start
    of its visible flight. An arc the arm does not show as a shot is kept only when it could
    be one (_thrown_by_shooter).
    """
    from app.form_signature import MIN_EXTEND_S, shot_signatures

    def metrics_at(release_s: float, ball: Sequence[Detection] = ()):
        return _form_metrics(poses, ball, round(release_s * fps), fps, aspect_ratio, handedness)

    found = list(shots)
    by_arm: set[int] = set()
    # A pose that jumps opens the elbow within one analyzed frame. The match's own bound
    # (0.08 s, set on its templates) is over two frames at 30 fps and dropped real pushes
    # there (qU4: 0.06-0.07 s); here anything spread over more than a frame and a half counts.
    times = sorted(p.time_s for p in poses)
    steps = [b - a for a, b in zip(times, times[1:]) if b > a]
    frame_s = float(np.median(steps)) if steps else 1 / fps
    for signature in shot_signatures(poses, aspect_ratio, handedness, min_extend_s=min(MIN_EXTEND_S, 1.5 * frame_s)):
        release = round(signature["release_s"], 2)
        arc = next((s for s in found if POSE_REP_ARC_FROM_S <= s.release_s - release <= POSE_REP_ARC_TO_S), None)
        if arc is None:
            metrics, cues = metrics_at(release)
            hold = signature["features"].get("follow_hold_s") or .5
            arc = ShotResult(
                number=0, start_s=round(signature["set_s"], 2), release_s=release, end_s=round(release + hold, 2),
                outcome="unknown", outcome_confidence=0.0,
                evidence=["Shot found from the shooting arm: the wrist rose above the head as the elbow straightened",
                          "The ball's flight was not tracked, so this shot has no launch angle and no outcome"],
                metrics=metrics, cues=cues)
            found.append(arc)
        elif any(item.startswith("Release contact unavailable") for item in arc.evidence):
            launch = arc.metrics.get("release_angle_2d_deg")
            arc.release_s = release
            arc.metrics, arc.cues = metrics_at(release)
            # Measured from the ball's visible flight, which the arm's release time does not change.
            arc.metrics["release_angle_2d_deg"] = launch
            if launch is not None:
                arc.cues.append("Launch angle is a camera-plane estimate and changes with camera orientation; it is not a calibrated 3D launch angle.")
            arc.evidence = ["Release time taken from the shooting arm: the hand and ball were not seen together at the release"
                            if item.startswith("Release contact unavailable") else item for item in arc.evidence]
        by_arm.add(id(arc))
    found = [s for s in found if id(s) in by_arm or _thrown_by_shooter(s, poses, fps, aspect_ratio, handedness)]
    found.sort(key=lambda s: s.release_s)
    for number, shot in enumerate(found, 1):
        shot.number = number
    return found

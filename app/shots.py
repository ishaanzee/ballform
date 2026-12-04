"""Game-mode shot coverage beyond the raised-hand jump-shot arc.

``analyze_shots`` finds jump shots from a ball arc plus visible raised-hand
release contact. This module labels every game shot with a type and adds the
attempts that path misses:

* Arc shots that reach the basket within RIM_FLIGHT_S of release: rim
  finishes that drew a small arc, typed tip or "layup or dunk".
* Hidden-release jump shots: the detector's jump-shot class and a ball arc
  above the last visible hand contact, when the release itself was hidden.
* Rim attempts (layups, dunks, tips, putbacks): the ball reaches the basket,
  seen as a confident ball-in-basket detection or as the ball entering the
  rim's area, soon after a player's hand contact.
* Layup-dunk class attempts: when neither a rim nor a basket detection exists,
  a layup-dunk class run followed by the ball rising above the player's head.

One attempt is one hand contact followed by the ball reaching the basket. A
basket event with no new contact since the previous attempt got there (a ball
rattling on the rim, a rebound) belongs to that attempt. The shooter for these
attempts is the last player in unambiguous hand contact, checked against the
decoded ball handler; a disagreement withholds the shooter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.models import Detection, PoseFrame, ShotResult
from app.possession import _unposed_reach
from app import scoring
from app.scoring import BOUNCE_REACH, RimInput, _rim_at, arc_apexes, rim_by_arrival, rim_outcome
from app.outcome_model import remember
from app.tracking import body_geometry

# Wrist-to-ball distance in torso lengths, as game.py's possession votes; a
# second hand within the margin makes the contact ambiguous.
CONTACT_REACH = .65
CONTACT_MARGIN = .2
# A ball above a raised hand sits on the fingertips, a hand's length past the
# wrist: tippers' wrists were 0.7-0.97 torso lengths from the ball (3b4f,
# 699d, ec07).
FINGERTIP_REACH = .9
# At the rim, players reaching up for the ball (a tip, a rebound) are at full
# stretch, and the pose model puts the wrist of a fully extended arm short of
# the hand: tippers' wrists were up to 1.2 torso lengths from a ball over their
# raised hand (f797, 1472, 8046, f644). With the ball within RIM_REACH_WIDTHS
# rim widths of the rim box, such a touch counts out to RIM_FINGERTIP_REACH. It
# only finds the touch: a hold and a gather still need the ball in the hands.
RIM_FINGERTIP_REACH = 1.25
RIM_REACH_WIDTHS = 1.
# A layup, dunk or tip reaches the basket this soon after the last touch.
CONTACT_TO_BASKET_S = 1.2
# A single low-confidence ball-in-basket frame fires on an empty net (3074e
# frames 54 and 136); a lone detection must be this confident.
BASKET_CONFIDENCE = .5
# A ball-in-basket run is an empty net when the ball was seen confidently
# elsewhere, and never at the box, on its frames; when it was not seen
# confidently on them, on the frames this close to them, as the ball cannot get
# to the basket faster (76d9: a one-frame detection while the ball, blurred on
# that frame, was mid-court on the frames around it).
EMPTY_NET_S = .1
# Detector class runs this close to an existing shot's release belong to it.
SHOT_WINDOW_S = .7
# A shot's flight can claim basket events for this long after release.
FLIGHT_S = 3.0
# A contact this close to the basket (torso lengths) is at the rim. A dunker's
# last visible contact as he carried the ball over the rim was 1.26 torso
# lengths from it (d96f), where a ball let go needs no rise to drop in.
AT_RIM = 1.3
TIP_WINDOW_S = 2.5
# The ball can reach the rim's area still in the shooter's hands (a dunk, a
# layup carried up). The same player's contacts up to this long after it, with
# gaps of at most HOLD_GAP_S, are still that hold.
HOLD_PAST_BASKET_S = .4
HOLD_GAP_S = .2
# A rim attempt and an arc shot released this close together are one attempt
# (the arc caught the gather); labeled tips came at least 0.8 s after the
# previous shot reached the basket.
SAME_ATTEMPT_S = .5
# A shot in flight stops claiming basket events once one player has this many
# sampled contacts with the ball after it (caught, not brushed: the 2fcb fan
# pass-overs touched it on two). Held that long between a shot's flight to the
# basket and the crossing it is credited with, the ball was caught and the shot
# was over (held_before_make): labeled makes had at most 3 such contacts (2fcb's
# fans again), the misses credited with a putback's basket 4 to 9.
CAUGHT_CONTACTS = 4
# Labeled tips touched the ball 0.80-0.90 s after the previous attempt reached
# the basket, so a rim attempt's make seen later than this may be a follow-up's.
FOLLOW_UP_S = .8
# An arc shot whose ball reaches the basket this soon after release was let go
# at the rim. On the labeled broadcast clips, jump shots took 1.05-1.38 s,
# floaters 0.50-0.65 s, and 11 of 14 rim finishes 0.30 s or less (the other
# three had a release estimate 0.3-0.6 s early).
RIM_FLIGHT_S = .4
# A shot reaching the basket this long after release was let go close in, high
# but short: a floater. On the dev labels jump shots took 0.83 s or more (the
# shortest a 15 ft pull-up), floaters 0.67-1.1 s. Flights under 0.6 s are mostly
# an early basket event (the ball-in-basket class firing on the net while the
# ball is still in the air), so they say nothing. Court distance, when
# calibrated, overrides this (type_by_distance).
FLOATER_FLIGHT_S = (.6, .8)
# On a calibrated court an arc shot from closer than this (take-off spot to the
# point under the rim) is a floater, and a "floater" from farther than
# FLOATER_MAX_FT a jump shot. Play-by-play put dev floaters at 4-12 ft and jump
# shots at 10 ft or more; measured take-off spots were floaters 4.9-12.4 ft and
# jump shots 7.0 ft (a 10 ft pull-up) and then 10.7 ft or more.
JUMP_SHOT_MIN_FT = 10.
FLOATER_MAX_FT = 16.
# An arc shot taken off inside the restricted area (4 ft from the point under
# the rim) is a finish at the rim: from there nobody floats it or shoots a jump
# shot, the rim is a step and a reach away. Labeled floaters took off 4.9 ft out
# or farther; three layups and putbacks typed floaters took off 3.1-3.7 ft out
# (2fd5, b868, d731), their high soft arcs read as floaters.
RIM_FINISH_FT = 4.
# A floater is let go short of the basket and its shooter lands short of it too; a
# shooter landing closer than this to the point under the rim went up to the basket:
# a finish. On the dev labels the layups typed floaters landed 1.5-4.7 ft out, every
# floater 6.1 ft or more.
FINISH_LANDING_FT = 5.
# A floater is let go on the move toward the basket; a jump shooter stops first
# (a pull-up, a turnaround, a catch and shoot). On the dev labels every jump shot
# or floater taken off inside 20 ft whose shooter came at the basket at 10 ft/s
# or more over the second before release was a floater (11 of 11), and no jump
# shot from inside 20 ft came faster than 7.4 ft/s (18 of them; threes from 20.8
# and 25.6 ft came at 10.2-10.5 ft/s, so the distance cap matters). On a
# calibrated court an arc shot from up to DRIVE_FLOATER_MAX_FT whose shooter
# approached at DRIVE_FT_S or more is a floater: four driving floaters measured
# 15.6-16.6 ft out had been called jump shots (041f, 4c19, 913a, e9d0). Three of
# those take-offs are measured too far out (ESPN's shot chart puts 041f at 8 ft,
# 4c19 and e9d0 near 10 and 12): on a drive the take-off is found too early, and
# a cap above FLOATER_MAX_FT partly absorbs that.
DRIVE_FT_S = 9.
DRIVE_FLOATER_MAX_FT = 18.
# The approach compares the shooter's floor position this long before release
# (medians) with the position just before it.
APPROACH_FROM_S = (.45, 1.)
APPROACH_TO_S = (.05, .35)
# Such a finish within this long of the previous shot reaching the basket is a
# tip: labeled tips came 0.80-0.90 s after, a gathered putback dunk 1.48 s.
TIP_AFTER_REACH_S = 1.
# A tip is one touch: labeled tippers had the ball for at most 0.27 s (contacts
# with gaps up to TOUCH_GAP_S) and never brought it more than 1.24 rim widths
# below the rim. A gathered putback (bba1: Barnes caught the rebound, came down
# with it and went back up) holds it longer or brings it lower.
TIP_HOLD_S = .3
TOUCH_GAP_S = .3
TIP_GATHER_RIM_WIDTHS = 1.5
# A single touch this soon after the previous shot got there is a tip even when
# the ball takes longer than a rim finish to get back to the basket.
TIP_FLIGHT_S = .6
# A touch bends the ball's path. In 2D a ball flying past a hand, e.g. a fan's
# behind the baseline, stays on a parabola: the largest residual around the
# contact was 0.022 there versus 0.050-0.065 at three real releases (units of
# frame height; ball radius about 0.016).
FREE_FLIGHT_RADII = 2.5
RIM_TYPES = {"layup", "dunk", "layup or dunk", "tip"}
# An arc's apex comes within this long of release, and its descent within as
# long again of the apex.
ARC_APEX_S = 1.5
# A ball coming down this many rim widths to the side of the rim's centre is
# beside the basket, not at it.
AWAY_RIM_WIDTHS = 1.
# A blocked shot can come down away from the rim before the ball gets to the
# basket: a confident shot-block class between release and apex keeps such an
# arc (76d9, Durant's block).
BLOCK_CONFIDENCE = .8
# A shot's ball gets to the basket, entering the rim's area or seen in it by the
# detector, within this long of release: dev arc shots took 1.57 s at most (from a
# release estimate 0.5 s early). The one that never got there in view was a layup
# at the far end of a full-court pan with no rim or ball-in-basket detection
# (d731). Nine dev false shots never got there in time: passes in transition with
# no rim in frame (6), an inbound pass and a contested jump pass (bd73e4, whose
# shot-block class fired as confidently as on a real block), and a rebound batted
# around (45f83d) whose first arrival was the putback 2.6 s later.
ARC_REACH_S = 2.
# The rule is for a camera that follows play: it pans away from the baskets for a
# pass in transition. A fixed camera keeps its hoop in view, and on fixed footage
# (eval/fixed.csv) jump shots with no basket event seen are real shots whose
# outcome is unknown, so find_attempts keeps them when following is False.
# An arc's rise must be seen: the ball going up this many of its radii between
# confident detections at most 0.1 s apart, from release to apex. Labeled shots
# were seen rising 2.5 radii or more; arcs drawn from stray detections across a
# lost ball 0-0.03 (cd04, c467, 567b, d3d6: a net read as the ball).
ARC_RISE_RADII = 1.
# No attempt is released this soon after a make. On the dev labels the next
# real attempt came 1.28 s or more after a "made" call (25e9, after a false
# make); hands on the ball falling through the net came 0.15-0.32 s after (b212, 25e9).
DEAD_BALL_S = 1.
# With no rim or basket detection to check the ball against, a layup-dunk
# class run must be this confident. On the dev labels the path found no real
# attempt; its two finds were one rebound tip-out seen in two overlapping clips
# (8e57, dd76), at peaks 0.51 and 0.57.
LAYUP_CLASS_PEAK = .7
# A touch this soon after a shot reaches the basket is part of its arrival (a
# contest, a hand behind the rim in 2D: 20f2 0.07 s), not a follow-up; the
# ball has to come off the rim first. The earliest labeled follow-up touched
# it 0.25 s after (883b, a miss caught short of the rim).
SETTLE_S = .15
# A jump shot or floater comes down onto the rim from its arc. On the dev labels
# every one that went in crossed the rim plane within 0.20 s of first coming down
# to the rim (within BOUNCE_REACH rim-box heights above its top); the misses called
# made had sat on the rim 0.33-0.58 s first (887d rolled off the front rim, 1c45
# bounced and came down in front of it, 87a8 was tipped in). A ball that sits on
# the rim longer can roll in or off, and in 2D the two cross the rim plane alike.
RATTLE_S = .25
# A ball that goes on to peak this many rim widths above the rim is still
# rising when it passes the rim's area in 2D, so it has not reached the basket
# yet: the flight is timed from the apex on. Labeled rim finishes peaked at most
# 1.27 rim widths above the rim; three-point shots whose rise crossed the rim's
# area 2.2 and 3.9 (fff8, fd5d).
HIGH_APEX_RIM_WIDTHS = 1.5
# A tip pushes the ball up at the rim or lets it roll in; a dunk or a putback laid
# in puts it down through the rim at once. A ball falling more than this many rim
# widths in the PUT_DOWN_S after the touch was put down: labeled tips fell at most
# 0.58 (699d; 3b4f, tapped in from above the rim, 0.55), the putback dunks and
# layups typed tips 0.8-1.5 (a0e5, 1185: through the net 0.1 s after the touch).
# Only a ball that was in the hands is put down: tips found at full stretch by the
# rim (RIM_FINGERTIP_REACH, the wrist past FINGERTIP_REACH) fell up to 0.74 (87a8,
# f797, tipped in), as far as a putback dunk (1fb2, 0.75), whose ball was held.
PUT_DOWN_RIM_WIDTHS = .7
PUT_DOWN_S = .3


@dataclass
class Run:
    start: int
    end: int
    count: int
    peak: float
    box: tuple[float, float, float, float]


@dataclass
class Contact:
    frame: int
    track_id: int
    pose: PoseFrame
    torso: float
    ball: Detection
    raised: bool


@dataclass
class BasketEvent:
    frame: int
    sources: list[str]
    peak: float
    location: tuple[float, float]


@dataclass
class Anchor:
    release: int
    reached: int | None
    shot: ShotResult
    # From this frame the shot's ball is on its way to the basket: the arc's apex,
    # or a rim attempt's release.
    flight: int | None = None
    # An arc shot's own basket event and the arrival its flight was timed to.
    reach: int | None = None
    arrived: int | None = None


def event_runs(frames: list[dict], name: str, fps: float, gap_s: float = .2) -> list[Run]:
    """Runs of one detector event class over sampled frames, merging gaps up to ``gap_s``."""
    runs: list[Run] = []
    for frame in frames:
        hits = [(conf, tuple(box)) for kind, conf, box in frame.get("events", []) if kind == name]
        if not hits:
            continue
        conf, box = max(hits)
        if runs and frame["frame"] - runs[-1].end <= gap_s * fps:
            run = runs[-1]
            run.end, run.count = frame["frame"], run.count + 1
            if conf > run.peak:
                run.peak, run.box = conf, box
        else:
            runs.append(Run(frame["frame"], frame["frame"], 1, conf, box))
    return runs


def _by_the_rim(ball: Detection, rim: RimInput, aspect: float) -> bool:
    """The ball is within RIM_REACH_WIDTHS rim widths of the rim box (x, y, w, h)."""
    box = _rim_at(rim, ball.frame) if rim is not None else None
    if box is None:
        return False
    margin = RIM_REACH_WIDTHS * box[2]
    return (box[0] - margin <= ball.x <= box[0] + box[2] + margin
            and box[1] - margin * aspect <= ball.y <= box[1] + box[3] + margin * aspect)


def hand_contacts(frames: list[dict], balls: list[Detection], aspect: float, rim: RimInput = None) -> list[Contact]:
    """Frames where exactly one tracked player's wrist is on a confident ball. With ``rim``,
    a fingertip touch at full stretch by the rim counts too (RIM_FINGERTIP_REACH)."""
    by_frame = {ball.frame: ball for ball in balls}
    contacts = []
    for frame in frames:
        ball = by_frame.get(frame["frame"])
        if ball is None or ball.confidence < .45:
            continue
        fingertip = RIM_FINGERTIP_REACH if _by_the_rim(ball, rim, aspect) else FINGERTIP_REACH
        point = (ball.x * aspect, ball.y)
        ranked = []
        for pose in frame["players"]:
            geometry = body_geometry(pose, aspect)
            if geometry is None:
                continue
            wrists = [(p[0] * aspect, p[1]) for name in ("left_wrist", "right_wrist")
                      if (p := pose.landmarks.get(name)) is not None and p[2] >= .5]
            if wrists:
                wrist = min(wrists, key=lambda w: math.dist(w, point))
                ranked.append((math.dist(wrist, point) / geometry[1], pose, geometry[1], wrist))
        ranked.sort(key=lambda item: item[0])
        if not ranked or ranked[0][0] > fingertip:
            continue
        if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < CONTACT_MARGIN:
            continue
        # A detector player without a pose holding the ball is a hidden rival.
        if any(_unposed_reach(ball, box) < math.inf for _, box in frame.get("unposed", [])):
            continue
        reach, pose, torso, wrist = ranked[0]
        shoulders = [p for name in ("left_shoulder", "right_shoulder")
                     if (p := pose.landmarks.get(name)) is not None and p[2] >= .5]
        if pose.track_id is None or len(shoulders) < 2:
            continue
        raised = wrist[1] <= (shoulders[0][1] + shoulders[1][1]) / 2 + .15 * torso
        if reach > CONTACT_REACH and not (raised and ball.y < wrist[1]):
            continue
        contacts.append(Contact(frame["frame"], pose.track_id, pose, torso, ball, raised))
    return contacts


def _near_box(ball: Detection, box: tuple[float, float, float, float]) -> bool:
    """The ball is within one box size of a detector box (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return x1 - w <= ball.x <= x2 + w and y1 - h <= ball.y <= y2 + h


def _in_rim_area(ball: Detection, box: tuple[float, float, float, float]) -> bool:
    """The ball is at the basket: over or just beside the rim box (x, y, w, h), up to a net's length below."""
    return (box[0] - .25 * box[2] <= ball.x <= box[0] + 1.25 * box[2]
            and box[1] - 1.5 * box[3] <= ball.y <= box[1] + 1.2 * box[3])


def basket_events(frames: list[dict], balls: list[Detection], rim: RimInput, fps: float,
                  contact_frames: list[int] = ()) -> list[BasketEvent]:
    """Moments the ball reaches the basket: ball-in-basket detections and rim-area entries.

    Neither means a make: lone ball-in-basket detections also fire on an empty
    net, and a ball in the rim's area can still miss. Detections within
    0.5 s merge into one event unless a hand touched the ball in between (a tip).
    """
    events = []
    by_frame = {ball.frame: ball for ball in balls}
    for run in event_runs(frames, "ball_in_basket", fps):
        # An empty net fires too: drop the run when the ball was seen confidently
        # elsewhere on its frames (or, unseen there, just around them), and never at the box.
        seen = [ball for frame in range(run.start, run.end + 1)
                if (ball := by_frame.get(frame)) is not None and ball.confidence >= .45]
        if not seen:
            seen = [ball for frame in range(round(run.start - EMPTY_NET_S * fps), round(run.end + EMPTY_NET_S * fps) + 1)
                    if (ball := by_frame.get(frame)) is not None and ball.confidence >= .45]
        if seen and not any(_near_box(ball, run.box) for ball in seen):
            continue
        if run.peak >= BASKET_CONFIDENCE or run.count >= 2:
            x1, y1, x2, y2 = run.box
            events.append(BasketEvent(run.start, ["ball_in_basket"], run.peak, ((x1 + x2) / 2, (y1 + y2) / 2)))
    if rim is not None:
        # An entry needs the ball confidently outside first; a low-confidence
        # frame inside the area is not an exit and re-entry.
        was_inside = False
        for ball in balls:
            box = _rim_at(rim, ball.frame)
            if box is None or ball.confidence < .45:
                continue
            inside = _in_rim_area(ball, box)
            if inside and not was_inside:
                events.append(BasketEvent(ball.frame, ["rim_area"], 0., (box[0] + box[2] / 2, box[1] + .45 * box[3])))
            was_inside = inside
    merged: list[BasketEvent] = []
    for event in sorted(events, key=lambda e: e.frame):
        if (merged and event.frame - merged[-1].frame <= .5 * fps
                and not any(merged[-1].frame < frame < event.frame for frame in contact_frames)):
            last = merged[-1]
            last.sources = sorted(set(last.sources) | set(event.sources))
            last.peak = max(last.peak, event.peak)
            if "rim_area" in event.sources:
                last.location = event.location
        else:
            merged.append(event)
    return merged


def _torso_distance(contact: Contact, location: tuple[float, float], aspect: float) -> tuple[float, float]:
    """Horizontal and vertical offsets of the contact ball from a basket point, in torso lengths."""
    return ((contact.ball.x - location[0]) * aspect / contact.torso,
            (contact.ball.y - location[1]) / contact.torso)


def _net_motion_peak(net_motion, start: int, end: int) -> float:
    scores = [float(value.get("strength", 0.)) if isinstance(value, dict) else float(value)
              for frame, value in (net_motion or {}).items() if start <= frame <= end]
    return max(scores, default=0.)


def _handler_before(frames: list[dict], frame: int, fps: float, seconds: float = 1.) -> int | None:
    """The last observed decoded ball handler in the ``seconds`` up to ``frame``."""
    for data in reversed(frames):
        if data["frame"] > frame:
            continue
        if frame - data["frame"] > seconds * fps:
            break
        handler = data.get("handler")
        if handler is not None and handler.source == "observed" and handler.track_id is not None:
            return handler.track_id
    return None


def free_flight(balls: list[Detection], frame: int, fps: float, aspect: float) -> bool:
    """True when the ball stays on one parabola through ``frame``: nothing touched it.

    Needs three confident observations on each side within 0.3 s; otherwise the
    contact is not rejected.
    """
    points = [b for b in balls if abs(b.frame - frame) <= .3 * fps and b.confidence >= .45]
    if sum(b.frame < frame for b in points) < 3 or sum(b.frame > frame for b in points) < 3:
        return False
    t = np.asarray([(b.frame - frame) / fps for b in points])
    x = np.asarray([b.x * aspect for b in points])
    y = np.asarray([b.y for b in points])
    residual = np.hypot(x - np.polyval(np.polyfit(t, x, 1), t), y - np.polyval(np.polyfit(t, y, 2), t))
    radius = float(np.mean([b.radius for b in points])) * aspect
    return float(residual.max()) < max(.01, FREE_FLIGHT_RADII * radius)


def came_down_away(balls: list[Detection], apex: int | None, rim: RimInput, fps: float,
                   reach: int | None = None) -> bool:
    """True when the ball was below the rim, away from it, from the arc's apex on
    and before reaching the basket (frame ``reach``, if it ever did): a pass, not a shot.

    A shot's ball gets to the basket before it comes back down. A ball lost
    before it came back down (occlusion, blur, no rim known) proves nothing.
    """
    if apex is None:
        return False
    for ball in balls:
        if ball.frame < apex or ball.confidence < .45:
            continue
        if ball.frame > apex + ARC_APEX_S * fps or (reach is not None and ball.frame >= reach):
            break
        box = _rim_at(rim, ball.frame)
        if (box is not None and ball.y > box[1] + .45 * box[3]
                and abs(ball.x - box[0] - box[2] / 2) > AWAY_RIM_WIDTHS * box[2]):
            return True
    return False


def _arrival(balls: list[Detection], rim: RimInput, reach: int | None, apex: int | None,
             aspect: float) -> int | None:
    """When an arc's ball got to the basket, for timing its flight: the basket event
    ``reach``, unless that came before an apex more than HIGH_APEX_RIM_WIDTHS above the rim.

    Such a ball was still rising: in 2D it crossed the rim's area on the way up (fff8), or
    the ball-in-basket class fired while it was in the air elsewhere (fd5d, 0.1 s after a
    corner three was let go). It gets there after the apex, when it is first seen in the
    rim's area (at the apex itself if it is not seen there).
    """
    if reach is None or apex is None or reach >= apex:
        return reach
    top = next((b for b in balls if b.frame == apex), None)
    box = _rim_at(rim, apex) if top is not None else None
    if box is None or (box[1] - top.y) / (box[2] * aspect) <= HIGH_APEX_RIM_WIDTHS:
        return reach
    return next((b.frame for b in balls if b.frame >= apex and b.confidence >= .45
                 and (box := _rim_at(rim, b.frame)) is not None and _in_rim_area(b, box)), apex)


def _seen_rising(balls: list[Detection], start: int, end: int, fps: float) -> float:
    """How far the ball was seen going up between two frames, in ball radii: upward steps
    between confident detections at most 0.1 s apart (a radius of 0.01 frame heights when
    the detector gave none)."""
    seen = [b for b in balls if start <= b.frame <= end and b.confidence >= .45]
    rise = sum(max(0., a.y - b.y) for a, b in zip(seen, seen[1:]) if b.frame - a.frame <= .1 * fps)
    radius = float(np.mean([b.radius for b in seen])) if seen else 0.
    return rise / (radius or .01)


def _held_since(contacts: list[Contact], contact: Contact, frame: int, fps: float) -> bool:
    """The contact's player has had the ball since ``frame``, with gaps of at most HOLD_GAP_S."""
    held = contact.frame
    for earlier in reversed(contacts):
        if earlier.frame >= held or earlier.track_id != contact.track_id:
            continue
        if held - earlier.frame > HOLD_GAP_S * fps or earlier.frame < frame:
            break
        held = earlier.frame
    return held <= frame


def _put_down(balls: list[Detection], frame: int, rim: RimInput, fps: float, aspect: float) -> float | None:
    """How far the ball fell in the PUT_DOWN_S after leaving the hand at ``frame``, in rim
    widths (confident detections; None without a rim or the ball seen around the release)."""
    box = _rim_at(rim, frame)
    at = min((b for b in balls if abs(b.frame - frame) <= .05 * fps and b.confidence >= .45),
             key=lambda b: abs(b.frame - frame), default=None)
    later = [b.y for b in balls if frame < b.frame <= frame + PUT_DOWN_S * fps and b.confidence >= .45]
    if box is None or at is None or not later:
        return None
    return (max(later) - at.y) / (box[2] * aspect)


def _gathered(contacts: list[Contact], balls: list[Detection], frame: int, rim: RimInput, fps: float,
              aspect: float) -> str | None:
    """How the player in contact at ``frame`` gathered the ball before letting it go, or None
    for a single touch (a tip): a run of their contacts longer than TIP_HOLD_S, or the
    ball brought down more than TIP_GATHER_RIM_WIDTHS below the rim during it."""
    near = [c for c in contacts if abs(c.frame - frame) <= .15 * fps]
    if not near:
        return None
    last = min(near, key=lambda c: abs(c.frame - frame))
    first = last.frame
    for earlier in reversed(contacts):
        if earlier.frame >= first:
            continue
        if first - earlier.frame > TOUCH_GAP_S * fps or earlier.track_id != last.track_id:
            break
        first = earlier.frame
    if last.frame - first > TIP_HOLD_S * fps:
        return f"held the ball {(last.frame - first) / fps:.2f} s"
    box = _rim_at(rim, last.frame)
    low = max((b.y for b in balls if first - .1 * fps <= b.frame <= last.frame and b.confidence >= .45), default=None)
    if box is not None and low is not None and (depth := (low - box[1]) / (box[2] * aspect)) > TIP_GATHER_RIM_WIDTHS:
        return f"brought the ball {depth:.1f} rim widths below the rim"
    return None


def _flight_supported(contact: Contact, apex: Detection) -> bool:
    """The arc path's rule: apex FLIGHT_ABOVE torso lengths above the shoulders after FLIGHT_RISE of rise."""
    shoulders = [contact.pose.landmarks[name][1] for name in ("left_shoulder", "right_shoulder")]
    return (apex.y < sum(shoulders) / 2 - scoring.FLIGHT_ABOVE * contact.torso
            and contact.ball.y - apex.y >= scoring.FLIGHT_RISE * contact.torso)


def _class_note(run: Run | None, label: str) -> list[str]:
    if run is None:
        return []
    return [f"Detector {label} class fired on {run.count} sampled frames (peak {run.peak:.2f}), frames {run.start}–{run.end}"]


def _overlapping(runs: list[Run], start: int, end: int) -> Run | None:
    return max((run for run in runs if run.start <= end and run.end >= start), key=lambda r: r.peak, default=None)


def _outcome(balls, start: int, event: BasketEvent | None, apex_frame: int, rim: RimInput,
             net_motion, fps: float) -> tuple[str, float, list[str], int | None, tuple | None]:
    # A dunk or a layup carried up crosses the rim plane before the hold ends
    # (``start``), so the descent is followed from the top of the ball's path.
    segment = [b for b in balls if min(start, apex_frame) <= b.frame <= apex_frame + 1.5 * fps]
    if not rim_by_arrival(rim, apex_frame, fps) or not segment:
        evidence = ["Outcome unavailable because the rim was not marked"]
        if event is not None and "ball_in_basket" in event.sources:
            evidence.append(f"The detector's ball-in-basket class fired (peak {event.peak:.2f}) at frame {event.frame}; "
                            "lone detections also fire on an empty net, so it is not treated as a make without a rim.")
        return "unknown", 0., evidence, None, None
    outcome, confidence, evidence, frame = rim_outcome(segment, apex_frame, rim, net_motion, fps, balls)
    if event is not None and "ball_in_basket" in event.sources:
        motion = _net_motion_peak(net_motion, event.frame, round(event.frame + .5 * fps))
        evidence.append(f"Detector ball-in-basket class fired (peak {event.peak:.2f}) at frame {event.frame}")
        if outcome == "unknown" and event.peak >= BASKET_CONFIDENCE and motion >= 2.2:
            outcome, confidence, frame = "likely made", .6, event.frame
            evidence.append(f"No rim-plane crossing was visible; ball-in-basket detection with net-specific motion "
                            f"({motion:.1f}× baseline) supports a make")
    # What the outcome was measured from, kept on the shot for the learned outcome model.
    return outcome, confidence, evidence, frame, (apex_frame, segment, balls)


def _jump_type(shot_release: int, c6: list[Run], c7: list[Run], fps: float,
               flight_s: float | None = None) -> tuple[str, list[str]]:
    """Floater when the detector's layup-dunk class matches or beats jump-shot around release,
    or when the ball got to the basket sooner than any jump shot's (``flight_s``, release to basket)."""
    window = round(.4 * fps)
    jump = _overlapping(c6, shot_release - window, shot_release + window)
    rim = _overlapping(c7, shot_release - window, shot_release + window)
    if rim is not None and rim.peak >= .5 and rim.peak >= (jump.peak if jump else 0.):
        return "floater", ["Floater: arc shot with the detector's layup-dunk class at least as confident as jump-shot around release",
                           *_class_note(rim, "layup-dunk"), *_class_note(jump, "jump-shot")]
    if flight_s is not None and FLOATER_FLIGHT_S[0] <= flight_s <= FLOATER_FLIGHT_S[1]:
        return "floater", [f"Floater: the ball reached the basket {flight_s:.2f} s after release, sooner than a jump "
                           f"shot's (more than {FLOATER_FLIGHT_S[1]} s) and later than a finish at the rim",
                           *_class_note(jump, "jump-shot")]
    return "jump shot", _class_note(jump, "jump-shot")


def approach_speed(shot: ShotResult, player_frames: list[dict], court_map) -> float | None:
    """The shooter's speed toward the basket on the calibrated floor in the second before
    release, in ft/s (negative going away), or None without the shooter's feet mapped in
    both windows (APPROACH_FROM_S, then APPROACH_TO_S before release).

    Airborne feet are not left out, unlike for the take-off spot: the late window overlaps
    the jump for most shots, and a raised foot maps beyond the player as seen from the
    camera. On the dev labels, leaving out frames after the take-off kept every floater
    that came at DRIVE_FT_S or more above it (10.8-19.7 ft/s), where any grounded frame was
    left in the late window (041f, 2267 and bba1 have a take-off found 0.35 s or more
    before release)."""
    from app.court import floor_point, near_half

    game = shot.game or {}
    shooter = (game.get("players") or {}).get("shooter_track_id")
    near = next((f for f in player_frames if f["frame"] == game.get("release_frame")), None)
    if shooter is None or near is None:
        return None
    windows: tuple[list, list] = ([], [])
    for frame in player_frames:
        before = near["time_s"] - frame["time_s"]
        window = next((windows[i] for i, (low, high) in enumerate((APPROACH_FROM_S, APPROACH_TO_S))
                       if low <= before <= high), None)
        pose = next((p for p in frame["players"] if p.track_id == shooter), None) if window is not None else None
        found = floor_point(pose, court_map.width, court_map.height) if pose is not None else None
        point = court_map.to_court(frame["frame"], found[0]) if found else None
        if point is not None:
            window.append((frame["time_s"], near_half(point, court_map.court)))
    if not all(windows):
        return None
    elapsed = float(np.median([t for t, _ in windows[1]]) - np.median([t for t, _ in windows[0]]))
    start, end = (math.dist(np.median([p for _, p in w], axis=0), court_map.court.rim) for w in windows)
    return (start - end) / elapsed if elapsed > 0 else None


def type_by_distance(shots: list[ShotResult], player_frames: list[dict] = (), court_map=None) -> bool:
    """Retype jump shots and floaters by the calibrated shot distance (game metric
    ``shot_distance_ft``, the take-off spot), the shooter's approach to the basket and,
    for floaters, the landing spot, which say more than the detector classes or the
    flight time. Rim finishes are left
    alone: their distance is where the path passes the basket, and changing them would
    change how that distance is measured.

    Returns True when a shot became a rim finish: its score and distance are then
    measured on the wrong basis and have to be measured again."""
    rim_finishes = False
    for shot in shots:
        distance = ((shot.game or {}).get("metrics") or {}).get("shot_distance_ft")
        if distance is None or shot.shot_type not in {"jump shot", "floater"}:
            continue
        if distance < RIM_FINISH_FT:
            shot.evidence.append(f"Layup or dunk: taken off {distance:.1f} ft from the basket on the calibrated court, "
                                 f"inside the restricted area ({RIM_FINISH_FT:.0f} ft); a {shot.shot_type} comes from "
                                 "farther out")
            shot.shot_type, rim_finishes = "layup or dunk", True
            continue
        speed = approach_speed(shot, player_frames, court_map) if court_map is not None else None
        if speed is not None and speed >= DRIVE_FT_S and distance <= DRIVE_FLOATER_MAX_FT:
            if shot.shot_type == "jump shot" or distance > FLOATER_MAX_FT:
                shot.evidence.append(f"Floater: the shooter came at the basket at {speed:.0f} ft/s and let go "
                                     f"{distance:.1f} ft out; jump shooters stop first")
            shot.shot_type = "floater"
            continue
        if shot.shot_type == "jump shot" and distance < JUMP_SHOT_MIN_FT:
            shot.shot_type = "floater"
            shot.evidence.append(f"Floater: taken {distance:.1f} ft from the basket on the calibrated court; "
                                 f"jump shots come from {JUMP_SHOT_MIN_FT} ft or more")
        elif shot.shot_type == "floater" and distance > FLOATER_MAX_FT:
            shot.shot_type = "jump shot"
            shot.evidence.append(f"Jump shot: taken {distance:.1f} ft from the basket on the calibrated court, "
                                 f"farther out than a floater (up to {FLOATER_MAX_FT} ft)")
    for shot in shots:
        landing = landing_ft(shot, player_frames, court_map) if shot.shot_type == "floater" else None
        if landing is not None and landing < FINISH_LANDING_FT:
            shot.evidence.append(f"Layup or dunk: the shooter landed {landing:.1f} ft from the basket on the "
                                 f"calibrated court; a floater's shooter lands short of it ({FINISH_LANDING_FT:.0f} ft "
                                 "or more)")
            shot.shot_type, rim_finishes = "layup or dunk", True
    return rim_finishes


def landing_ft(shot: ShotResult, player_frames: list[dict], court_map) -> float | None:
    """How far from the point under the rim the shooter landed after release, in feet,
    or None without a calibrated court or a landing seen."""
    from app.court import near_half
    from app.game import LANDING_WINDOW_S, _grounded_position

    game = shot.game or {}
    shooter = (game.get("players") or {}).get("shooter_track_id")
    near = next((f for f in player_frames if f["frame"] == game.get("release_frame")), None)
    if court_map is None or shooter is None or near is None:
        return None
    found = _grounded_position(player_frames, shooter, near, court_map, after=LANDING_WINDOW_S)
    if isinstance(found, str) or found[1]["landing"] is None:
        return None
    return math.dist(near_half(found[1]["landing"]["spot"], court_map.court), court_map.court.rim)


def _shot(balls, start: int, release: int, end: int, fps: float, outcome, shot_type: str,
          evidence: list[str], attempt: dict) -> ShotResult:
    span = [b for b in balls if start <= b.frame <= end] or [b for b in balls if b.frame == release]
    first, last = (span[0], span[-1]) if span else (None, None)
    outcome_label, confidence, outcome_evidence, outcome_frame, *measured = outcome
    shot = ShotResult(
        number=0,
        start_s=round(first.time_s if first else release / fps, 2),
        release_s=round(release / fps, 2),
        end_s=round(last.time_s if last else release / fps, 2),
        outcome=outcome_label,
        outcome_confidence=round(confidence, 2),
        evidence=[*evidence, *outcome_evidence],
        metrics={},
        cues=[],
        outcome_frame=outcome_frame,
        shot_type=shot_type,
        attempt=attempt,
    )
    if measured and measured[0] is not None:
        remember(shot, *measured[0])
    return shot


def missed_before_follow_up(anchors: list[Anchor], fps: float) -> None:
    """Call an unknown attempt missed when a later attempt, let go soon after it
    reached the basket, is seen going through the rim.

    A make ends the possession: the ball goes to the other team under the
    basket it just went through. A tip or putback let go between SAME_ATTEMPT_S
    and TIP_WINDOW_S after the first attempt reached the basket means that
    attempt stayed out (699d, a326, ec07: the tip went in).
    """
    for anchor in anchors:
        shot = anchor.shot
        if shot.outcome != "unknown":
            continue
        reached = anchor.reached if anchor.reached is not None else anchor.release
        follow = next((later for later in sorted(anchors, key=lambda a: a.release)
                       if reached + SAME_ATTEMPT_S * fps <= later.release <= reached + TIP_WINDOW_S * fps
                       and later.shot.outcome == "made" and later.shot.outcome_frame is not None
                       and later.shot.outcome_frame > later.release), None)
        if follow is None:
            continue
        shot.outcome, shot.outcome_confidence, shot.outcome_frame = "missed", .6, follow.release
        shot.evidence.append(f"Another attempt, let go {(follow.release - reached) / fps:.2f} s after this one reached "
                             f"the basket, went through the rim: this one stayed out")


def held_before_make(anchors: list[Anchor], contacts: list[Contact]) -> list[int]:
    """Call a make missed when a player held the ball between the shot's flight to the basket and
    the crossing it was credited with; returns those crossings, which are still baskets.

    Nobody touches a shot on its way down to the rim, so a player holding the ball
    in between (CAUGHT_CONTACTS sampled contacts: caught, not brushed) means the shot
    ended there: blocked or rebounded, and the crossing was a putback's or a tip's
    that was not found as its own attempt (d96f, f208: a dunk off the miss; 928c:
    a tip-in credited to the layup it followed).
    """
    baskets = []
    for anchor in anchors:
        shot = anchor.shot
        if shot.outcome not in {"made", "likely made"} or shot.outcome_frame is None or anchor.flight is None:
            continue
        held: dict[int, list[int]] = {}
        for contact in contacts:
            if anchor.flight < contact.frame < shot.outcome_frame:
                held.setdefault(contact.track_id, []).append(contact.frame)
        player, frames = max(held.items(), key=lambda item: len(item[1]), default=(None, []))
        if len(frames) < CAUGHT_CONTACTS:
            continue
        shot.evidence.append(f"P{player} had the ball ({len(frames)} sampled contacts from frame {frames[0]}) after the "
                             f"shot was on its way to the basket and before the ball went through the rim at frame "
                             f"{shot.outcome_frame}: the shot stayed out, and that basket was a later touch's")
        if shot.outcome == "made":
            baskets.append(shot.outcome_frame)
        shot.outcome, shot.outcome_confidence, shot.outcome_frame = "missed", .6, frames[0]
    return baskets


def rattles_not_called(anchors: list[Anchor], balls: list[Detection], rim: RimInput, fps: float) -> None:
    """Leave a jump shot's or floater's make uncalled when the ball sat on the rim (RATTLE_S) before
    it dropped through: a rattle-in, a roll off the front or a tip look alike in 2D.

    A rim finish is let go at the rim and often rolls off the fingertips onto it, so
    only shots that came down onto the rim from an arc are timed.
    """
    for anchor in anchors:
        shot = anchor.shot
        if (shot.outcome != "made" or shot.outcome_frame is None or anchor.flight is None
                or shot.shot_type not in {"jump shot", "floater"}):
            continue
        flight = [b for b in balls if anchor.flight <= b.frame <= shot.outcome_frame and b.confidence >= .45]
        if not flight:
            continue
        top = min(flight, key=lambda b: b.y)
        arrived = next((b.frame for b in flight if b.frame >= top.frame and (box := _rim_at(rim, b.frame)) is not None
                        and box[0] - .5 * box[2] <= b.x <= box[0] + 1.5 * box[2]
                        and b.y >= box[1] - BOUNCE_REACH * box[3]), None)
        if arrived is None or shot.outcome_frame - arrived <= RATTLE_S * fps:
            continue
        shot.evidence.append(f"The ball sat on the rim {(shot.outcome_frame - arrived) / fps:.2f} s before it dropped "
                             f"through: a rattle-in, a roll off the front of the rim or a tip, which look alike in 2D, "
                             f"so it is not called")
        shot.outcome, shot.outcome_confidence, shot.outcome_frame = "unknown", 0., None


def find_attempts(shots: list[ShotResult], balls: list[Detection], frames: list[dict], fps: float,
                  rim: RimInput, aspect: float, net_motion=None, following: bool = True) -> list[ShotResult]:
    """Type the arc shots and add the attempts they miss, sorted by release (one camera segment)."""
    balls = sorted(balls, key=lambda b: b.frame)
    frames = sorted(frames, key=lambda f: f["frame"])
    contacts = hand_contacts(frames, balls, aspect)
    # Touches that can start a rim attempt include a fingertip at full stretch by
    # the rim; a hold or a gather (contacts) needs the ball in the hands.
    touches = hand_contacts(frames, balls, aspect, rim)
    in_hands = {c.frame for c in contacts}
    events = basket_events(frames, balls, rim, fps, [c.frame for c in touches])
    c6, c7, c8 = (event_runs(frames, name, fps) for name in ("jump_shot", "layup_dunk", "shot_block"))
    window = round(SHOT_WINDOW_S * fps)
    by_frame = {b.frame: b for b in balls}
    apexes = arc_apexes(balls, [], fps, game_mode=True)

    anchors = []
    previous_reach = kept_reach = None
    for shot in sorted(shots, key=lambda s: s.release_s):
        release = round(shot.release_s * fps)
        apex = next((f for f in apexes if release <= f <= release + ARC_APEX_S * fps), None)
        # The ball flies free from release to apex. A hand still bending its path
        # later means the release estimate caught the gather or a pump fake.
        late = [c for c in contacts if apex is not None and release < c.frame < apex - .1 * fps
                and not free_flight(balls, c.frame, fps, aspect)]
        if late:
            shot.evidence.append(f"Release moved from frame {release} to the last hand contact before the arc apex, "
                                 f"frame {late[-1].frame}")
            release = late[-1].frame
            shot.release_s = round(release / fps, 2)
        if apex is not None and _seen_rising(balls, release, apex, fps) < ARC_RISE_RADII:
            # The rise rests on stray detections bridged by interpolation or a gap
            # (a net read as the ball after the ball was lost): nobody saw it go up.
            continue
        # From broadcast height a layup off the glass still draws a small arc,
        # so the arc path finds it; its flight time says it was a finish.
        reach = next((e.frame for e in events if release - .2 * fps <= e.frame <= release + FLIGHT_S * fps), None)
        if following and (reach is None or reach - release > ARC_REACH_S * fps):
            # Nothing shows the ball going to a basket: a pass, most often in
            # transition with no rim in frame, or a ball batted around.
            previous_reach = reach if reach is not None else previous_reach
            continue
        if came_down_away(balls, apex, rim, fps, reach):
            block = _overlapping(c8, release, apex or release)
            if block is None or block.peak < BLOCK_CONFIDENCE:
                # A pass. The ball still reached the basket later (some other
                # attempt), which a tip right after it is measured from.
                previous_reach = reach if reach is not None else previous_reach
                continue
            shot.evidence += ["Blocked: the ball came down away from the rim, with the detector's shot-block class "
                              "firing between release and apex", *_class_note(block, "shot-block")]
        if reach is not None and reach == kept_reach:
            # One attempt reaching the basket once: the previous arc (e.g. a
            # dunk's gather and its slam read as two arcs).
            continue
        kept_reach = reach
        follow_up = (reach is not None and previous_reach is not None and previous_reach < reach
                     and release - previous_reach <= TIP_AFTER_REACH_S * fps)
        gathered = _gathered(contacts, balls, release, rim, fps, aspect) if follow_up else None
        arrived = _arrival(balls, rim, reach, apex, aspect)
        flight = None if arrived is None else f"the ball reached the basket {max(0, arrived - release) / fps:.2f} s after release"
        fall = _put_down(balls, release, rim, fps, aspect) if follow_up and gathered is None else None
        put_down = fall is not None and fall > PUT_DOWN_RIM_WIDTHS
        if follow_up and gathered is None and not put_down and arrived - release <= TIP_FLIGHT_S * fps:
            # Nobody shoots a jump shot this soon after the previous shot got to
            # the basket: a single touch on the rebound is a tip, even one lofted
            # back up for longer than a finish at the rim (fffe, 0.47 s).
            shot.shot_type = "tip"
            notes = [f"Tip: {flight}, {(release - previous_reach) / fps:.2f} s after the previous shot got there"]
        elif arrived is not None and arrived - release <= RIM_FLIGHT_S * fps:
            shot.shot_type = "layup or dunk"
            notes = [f"Rim finish: {flight}; a jump shot or floater takes longer",
                     *_class_note(_overlapping(c7, release - window, reach), "layup-dunk")]
            if gathered is not None:
                notes.append(f"Putback, not a tip: {(release - previous_reach) / fps:.2f} s after the previous shot got "
                             f"there, but the shooter {gathered}")
            elif put_down:
                notes.append(f"Putback, not a tip: the ball fell {fall:.1f} rim widths in the {PUT_DOWN_S} s after the "
                             "touch, put down through the rim")
        else:
            shot.shot_type, notes = _jump_type(release, c6, c7, fps, None if arrived is None else (arrived - release) / fps)
        shot.evidence += notes
        previous_reach = reach if reach is not None else previous_reach
        anchors.append(Anchor(release, None, shot, flight=apex, reach=reach, arrived=arrived))

    # Hidden-release jump shots: jump-shot class plus a supported arc, no known shot nearby.
    for run in c6:
        if run.count < 3 or run.peak < .7 or any(run.start - window <= a.release <= run.end + window for a in anchors):
            continue
        apex = next((f for f in apexes if run.start <= f <= run.end + 1.5 * fps), None)
        prior = [c for c in contacts if apex is not None and apex - 1.25 * fps <= c.frame < apex
                 and c.frame >= run.start - .5 * fps]
        if (apex is None or not prior or not _flight_supported(prior[-1], by_frame[apex])
                or _seen_rising(balls, prior[-1].frame, apex, fps) < ARC_RISE_RADII):
            continue
        contact = prior[-1]
        reach = next((e.frame for e in events if contact.frame <= e.frame <= contact.frame + FLIGHT_S * fps), None)
        if (following and (reach is None or reach - contact.frame > ARC_REACH_S * fps)) \
                or came_down_away(balls, apex, rim, fps, reach):
            continue
        handler = _handler_before(frames, contact.frame, fps)
        shooter = contact.track_id if handler in (None, contact.track_id) else None
        arrived = _arrival(balls, rim, reach, apex, aspect)
        shot_type, notes = _jump_type(contact.frame, c6, c7, fps,
                                      None if arrived is None else (arrived - contact.frame) / fps)
        evidence = ["Ball arc detected",
                    f"Release contact hidden: release time is the last visible hand contact (frame {contact.frame}), "
                    f"{(apex - contact.frame) / fps:.2f} s before the arc apex, and may precede the actual release",
                    *notes]
        evidence.append(f"Shooter P{contact.track_id} is the last player in hand contact" +
                        ("" if shooter is not None else f", but the decoded ball handler was P{handler}; shooter withheld"))
        shot = _shot(balls, contact.frame, contact.frame, round(apex + 1.5 * fps), fps,
                     _outcome(balls, contact.frame, None, apex, rim, net_motion, fps), shot_type, evidence,
                     {"path": "hidden_release", "contact_frame": contact.frame, "apex_frame": apex,
                      "shooter_track_id": shooter})
        anchors.append(Anchor(contact.frame, None, shot, flight=apex))
    anchors.sort(key=lambda a: a.release)

    # Rim attempts: a basket event preceded by a new hand contact.
    last_release = -1
    for event in events:
        if event.frame <= last_release:
            continue  # reached while the previous rim attempt's shooter still held the ball
        current = max((a for a in anchors if a.release <= event.frame), key=lambda a: a.release, default=None)
        # A fingertip at full stretch beside a ball another player was the decoded
        # handler of in the last second is a contest, not a touch on a loose ball
        # (5213: Sengun's arms up under Giannis' dunk; 8743, 37cd: a defender's hand
        # under a layup took over its release).
        recent = [c for c in touches if event.frame - CONTACT_TO_BASKET_S * fps <= c.frame <= event.frame
                  and (current is None or c.frame > current.release + .15 * fps)
                  and (c.frame in in_hands or _handler_before(frames, c.frame, fps) in (None, c.track_id))]
        caught = bool(recent) and sum(c.track_id == recent[-1].track_id for c in recent) >= CAUGHT_CONTACTS
        if (current is not None and current.reached is None and event.frame - current.release <= FLIGHT_S * fps
                and not caught):
            # A shot in flight claims its arrival at the basket. A hand touching it
            # on the way is usually a contest or, in 2D, a background hand the ball
            # passes over (2fcb frame 320, a fan behind the baseline). A ball the
            # same player then held is no longer that shot's (cd04: a false arc
            # claimed Dosunmu's layup after his offensive rebound).
            current.reached = event.frame
            if "ball_in_basket" in event.sources and not any("ball-in-basket" in e for e in current.shot.evidence):
                current.shot.evidence.append(
                    f"Detector ball-in-basket class fired (peak {event.peak:.2f}) at frame {event.frame}; "
                    "it does not change the outcome, which needs the rim")
            continue
        if current is not None and current.reached is not None:
            recent = [c for c in recent if c.frame > current.reached + SETTLE_S * fps]
        if not recent:
            continue
        # No free-flight test here: a ball carried up to the rim, or tipped, moves
        # as smoothly as one flying past a hand. On the dev labels it rejected 23
        # of 32 missed rim attempts and floaters; the pass-overs it was added for
        # are claimed by the shot in flight or dropped as empty-net detections.
        contact = recent[-1]
        if current is not None and current.shot.attempt is not None and _held_since(touches, contact, current.release, fps):
            # The previous rim attempt's shooter never let go (1b06: the blocked
            # dunker held the ball on the rim, then came down with it).
            continue
        dx, dy = _torso_distance(contact, event.location, aspect)
        at_rim = math.hypot(dx, dy) <= AT_RIM
        path = [b for b in balls if contact.frame <= b.frame <= event.frame]
        if not at_rim:
            rise = contact.ball.y - min(b.y for b in path)
            bounced = any(b.y > contact.ball.y + .5 * contact.torso for b in path)
            if rise < .5 * contact.torso or bounced:
                continue
            # As for an arc, the rise must be seen (ARC_RISE_RADII), not drawn from a net or
            # a hand read as the ball at the rim while the ball is dribbled or held far out
            # (bc0a, 8452, f9db). On the dev labels this dropped 9 false shots and one
            # match that was 0.6 s late (0ab3); the result held from 0.5 to 3 radii.
            if _seen_rising(balls, contact.frame, event.frame, fps) < ARC_RISE_RADII:
                continue
            # With the rim in view, a ball let go away from it is seen entering its area. A
            # ball-in-basket detection alone is then often an empty net, boxed as the ball
            # too, while the ball is held out (62f8, 667b, fd34). On the dev labels: 3 false
            # shots dropped (and f018 on fixed.csv), one match lost (5adf: the net fired
            # mid-flight and the ball entered the rim's area 1.36 s after the last contact, past
            # CONTACT_TO_BASKET_S).
            if event.sources == ["ball_in_basket"] and _rim_at(rim, event.frame) is not None:
                continue
        # A dunk or a layup carried up enters the rim's area still in the
        # hands; the release is the end of that hold.
        for later in contacts:
            if (contact.frame < later.frame <= event.frame + HOLD_PAST_BASKET_S * fps
                    and later.track_id == contact.track_id and later.frame - contact.frame <= HOLD_GAP_S * fps):
                contact = later
        if contact.frame > event.frame:
            dx, dy = _torso_distance(contact, event.location, aspect)
            at_rim = math.hypot(dx, dy) <= AT_RIM
        last_release = contact.frame
        # An arc found within moments of this contact is the same attempt; the
        # later of the two releases is the one the ball actually left on.
        twin = next((a for a in anchors if a.shot.attempt is None
                     and abs(a.release - contact.frame) <= SAME_ATTEMPT_S * fps), None)
        if twin is not None:
            if twin.release >= contact.frame:
                continue
            anchors.remove(twin)
        previous_reach = max((a.reached for a in anchors if a.reached is not None and a.reached < contact.frame),
                             default=None)
        handler = _handler_before(frames, contact.frame, fps)
        evidence = [f"Rim attempt: last hand contact by P{contact.track_id} at frame {contact.frame}; the ball reached the "
                    f"basket {max(0, event.frame - contact.frame) / fps:.2f} s later ({', '.join(event.sources).replace('_', '-')})"]
        gathered = _gathered(contacts, balls, contact.frame, rim, fps, aspect)
        follow_up = (previous_reach is not None and contact.frame - previous_reach <= TIP_WINDOW_S * fps
                     and at_rim and contact.raised and handler != contact.track_id and gathered is None)
        # A touch found only by the fingertip reach at the rim never had the ball in the
        # hands, so it did not put the ball down: a tip however far the ball then fell.
        fall = _put_down(balls, contact.frame, rim, fps, aspect) if follow_up and contact.frame in in_hands else None
        if follow_up and (fall is None or fall <= PUT_DOWN_RIM_WIDTHS):
            shot_type = "tip"
            evidence.append(f"Tip: raised-hand touch at the rim {(contact.frame - previous_reach) / fps:.2f} s after the "
                            "previous attempt reached the basket")
        elif at_rim and event.frame - contact.frame <= .35 * fps:
            # In 2D a layup let go at the rim looks like a dunk: on the dev labels the
            # contact's height against the basket did not separate them.
            shot_type = "layup or dunk"
            evidence.append("Layup or dunk: last contact at the basket, reaching it within 0.35 s")
            if follow_up:
                evidence.append(f"Putback, not a tip: the ball fell {fall:.1f} rim widths in the {PUT_DOWN_S} s after "
                                "the touch, put down through the rim")
        elif ((not at_rim and event.frame - contact.frame > RIM_FLIGHT_S * fps)
              or event.frame - contact.frame >= FLOATER_FLIGHT_S[0] * fps):
            # Let go away from the rim with as long a flight as an arc shot's: a
            # floater or jump shot whose arc was not found (f267, 5adf). A contact
            # that only looks at the rim in 2D (the shooter in front of it) but
            # whose ball took a floater's time to get there was not let go at the
            # rim either (699d, 0.70 s).
            shot_type, notes = _jump_type(contact.frame, c6, c7, fps, (event.frame - contact.frame) / fps)
            evidence += [f"{shot_type.capitalize()}: let go away from the rim, reaching it "
                         f"{(event.frame - contact.frame) / fps:.2f} s later", *notes]
        else:
            # Neither let go at the rim nor long enough in the air for an arc shot: a
            # finish all the same, and a dunk looks like a layup in 2D.
            shot_type = "layup or dunk"
            if previous_reach is not None and contact.frame - previous_reach <= TIP_WINDOW_S * fps:
                evidence.append(f"Putback: {(contact.frame - previous_reach) / fps:.2f} s after the previous attempt "
                                "reached the basket")
        # The decoded handler lags a one-touch follow-up at the rim (a tip, or a putback put
        # straight down), so it does not withhold that shooter.
        shooter = contact.track_id if follow_up or handler in (None, contact.track_id) else None
        evidence.append(f"Shooter P{contact.track_id} is the last player in hand contact" +
                        (", matching the decoded ball handler" if handler == contact.track_id else
                         "" if shooter is not None else f", but the decoded ball handler was P{handler}; shooter withheld"))
        evidence += _class_note(_overlapping(c7, contact.frame - window, event.frame), "layup-dunk")
        evidence += _class_note(_overlapping(c8, contact.frame, event.frame + window), "shot-block")
        top = min(path + [b for b in balls if event.frame < b.frame <= max(event.frame, contact.frame) + .3 * fps],
                  key=lambda b: b.y, default=contact.ball)
        shot = _shot(balls, contact.frame - round(.5 * fps), contact.frame, round(event.frame + 1.5 * fps), fps,
                     _outcome(balls, contact.frame, event, top.frame, rim, net_motion, fps), shot_type, evidence,
                     {"path": "rim_attempt", "contact_frame": contact.frame, "basket_frame": event.frame,
                      "basket_sources": event.sources, "shooter_track_id": shooter})
        # The ball-in-basket class can fire on the net while the ball is still in
        # flight (5adf): time the make from the ball first seen at the rim.
        arrived = next((b.frame for b in balls if b.frame >= event.frame and b.confidence >= .45
                        and (box := _rim_at(rim, b.frame)) is not None and _in_rim_area(b, box)), event.frame)
        if shot.outcome in {"made", "likely made"} and shot.outcome_frame - arrived > FOLLOW_UP_S * fps:
            # As late as a tip after it: the make may be an unseen follow-up touch's (f267, a tip left on
            # the rim and tipped in again).
            shot.evidence.append(f"The ball went through {(shot.outcome_frame - arrived) / fps:.2f} s after "
                                 "reaching the basket, as late as a follow-up tip, so the make is not credited")
            shot.outcome, shot.outcome_confidence, shot.outcome_frame = "unknown", 0., None
        anchors.append(Anchor(contact.frame, event.frame, shot, flight=contact.frame))
        anchors.sort(key=lambda a: a.release)

    # The arc shots were typed before the rim attempts were found, so a follow-up to a
    # rim attempt saw no previous shot get to the basket (d358, 8743: tips right after a
    # missed layup). The same tip test, now with every earlier attempt's arrival known.
    for anchor in anchors:
        if (anchor.shot.attempt is not None or anchor.shot.shot_type == "tip" or anchor.reach is None
                or anchor.arrived - anchor.release > TIP_FLIGHT_S * fps):
            continue
        previous = max((a.reached for a in anchors if a is not anchor and a.reached is not None
                        and a.reached < anchor.reach), default=None)
        if previous is None or anchor.release - previous > TIP_AFTER_REACH_S * fps:
            continue
        fall = _put_down(balls, anchor.release, rim, fps, aspect)
        if _gathered(contacts, balls, anchor.release, rim, fps, aspect) is not None or (
                fall is not None and fall > PUT_DOWN_RIM_WIDTHS):
            continue
        anchor.shot.shot_type = "tip"
        anchor.shot.evidence.append(f"Tip: the ball reached the basket {max(0, anchor.arrived - anchor.release) / fps:.2f} s "
                                    f"after release, {(anchor.release - previous) / fps:.2f} s after the previous attempt "
                                    "got there")

    # Layup-dunk class without a basket event (no rim, ball-in-basket missed).
    for run in c7:
        if (run.count < 2 or run.peak < LAYUP_CLASS_PEAK
                or any(run.start - window <= a.release <= run.end + CONTACT_TO_BASKET_S * fps for a in anchors)
                or any(run.start <= e.frame <= run.end + CONTACT_TO_BASKET_S * fps for e in events)):
            continue
        prior = [c for c in contacts if run.start - .5 * fps <= c.frame <= run.end + .3 * fps]
        if not prior:
            continue
        contact = prior[-1]
        if free_flight(balls, contact.frame, fps, aspect):
            continue
        after = [b for b in balls if contact.frame < b.frame <= contact.frame + fps]
        others = [c for c in contacts if contact.frame < c.frame <= contact.frame + .3 * fps]
        shoulders = sum(contact.pose.landmarks[name][1] for name in ("left_shoulder", "right_shoulder")) / 2
        # The ball leaves the hands upward, above the head, with no catch right after.
        if (not after or min(b.y for b in after) > shoulders - .5 * contact.torso or others
                or came_down_away(balls, min(after, key=lambda b: b.y).frame, rim, fps)):
            continue
        handler = _handler_before(frames, contact.frame, fps)
        shooter = contact.track_id if handler in (None, contact.track_id) else None
        evidence = [f"Layup or dunk: detector layup-dunk class with the ball leaving P{contact.track_id}'s hands "
                    f"upward at frame {contact.frame}; the ball was not seen reaching the basket",
                    *_class_note(run, "layup-dunk"),
                    f"Shooter P{contact.track_id} is the last player in hand contact" +
                    ("" if shooter is not None else f", but the decoded ball handler was P{handler}; shooter withheld")]
        top = min(after, key=lambda b: b.y)
        shot = _shot(balls, contact.frame - round(.5 * fps), contact.frame, round(contact.frame + 1.5 * fps), fps,
                     _outcome(balls, contact.frame, None, top.frame, rim, net_motion, fps), "layup or dunk", evidence,
                     {"path": "layup_dunk_class", "contact_frame": contact.frame, "shooter_track_id": shooter})
        anchors.append(Anchor(contact.frame, None, shot, flight=contact.frame))

    baskets = held_before_make(anchors, contacts)
    rattles_not_called(anchors, balls, rim, fps)
    kept = []
    for anchor in sorted(anchors, key=lambda a: a.release):
        # A make ends the possession: the ball drops through the net and has to be
        # inbounded, so a "release" right after it is a hand on the falling ball.
        # That holds for a basket taken off the shot before it, too, except for the
        # attempt that scored it (a dunk still in the hands as it went through).
        made_at = [frame for frame in baskets if frame != anchor.shot.outcome_frame] + [
            made.shot.outcome_frame for made in kept if made.shot.outcome == "made" and made.shot.outcome_frame is not None]
        if any(0 <= anchor.release - frame <= DEAD_BALL_S * fps for frame in made_at):
            continue
        kept.append(anchor)
    missed_before_follow_up(kept, fps)
    ordered = sorted((a.shot for a in kept), key=lambda s: s.release_s)
    for number, shot in enumerate(ordered, 1):
        shot.number = number
    return ordered


def live_after_makes(shots: list[ShotResult], fps: float) -> list[int]:
    """Indices of the shots kept once the learned outcome calls are in. find_attempts drops a
    "release" within DEAD_BALL_S of a make by the rules' call; the learned model then calls
    makes the rules left missed or unknown, and the hand on the ball as it falls from those
    is no more an attempt (e93e: a layup the rules had as missed, then the ball caught in the net)."""
    kept: list[int] = []
    for i in sorted(range(len(shots)), key=lambda i: shots[i].release_s):
        release = round(shots[i].release_s * fps)
        if any(shots[j].outcome == "made" and shots[j].outcome_frame is not None
               and 0 <= release - shots[j].outcome_frame <= DEAD_BALL_S * fps for j in kept):
            continue
        kept.append(i)
    return sorted(kept)

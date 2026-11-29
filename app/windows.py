"""Long footage: find where a shot can be, and run the full frame loop only there.

Game mode costs about 100 ms per analyzed frame (a detector call, up to two side ball crops,
three pose views), 3-4x real time, and in a full game or a practice session much of that is
spent on frames that cannot hold a shot. Above ``MIN_SECONDS`` of moving-camera footage the analyzer first
scans the whole video with the basketball detector alone, on the full frame, ``SCAN_FPS`` times
a second (``scan``), and marks the scanned frames where a shot may be under way (``marked``):

- the ball at a hoop: a ball of the size it has at that hoop's distance, beside, on or above a
  rim the detector boxes, as it is at the end of every shot the scorer keeps;
- the detector's ball-in-basket class;
- on a fixed camera, a ball that has risen five of its own diameters, for the hoops the full
  frame is too small to box.

Each mark is padded into a window (``plan``): ``LEAD_S`` before it for the release, the hands on
the ball and who the shooter and defender are, ``TAIL_S`` after it for the make or miss and a
follow-up. Windows that touch are merged. The frame loop then reads only the frames inside
windows, starting its tracking state at each window as it does after a camera cut, and every
frame number and time it reports stays the source video's.

It is automatic for the moving camera profile only. ``BALLFORM_WINDOWED=0`` turns it off,
``=1`` forces it on a clip of any length and on the fixed profiles (courtside, elevated), where
the scan misses more, and ``BALLFORM_WINDOWED_MIN_S`` moves the length it starts at. Below
that length nothing here runs.
Measured recall, equivalence with the full analysis and speed are in docs/performance.md.
"""
from __future__ import annotations

import math
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from statistics import median
from typing import NamedTuple

import cv2
import numpy as np

from app import native_crops
from app.basketball import BALL_CLASSES
from app.rim import rim_candidates

BALL_IN_BASKET = 2  # app.basketball.SHOT_EVENT_CLASSES
ENV = "BALLFORM_WINDOWED"
ENV_MIN_S = "BALLFORM_WINDOWED_MIN_S"
# Footage at least this long is scanned first. Labeled clips are 5-15 s around one possession and
# almost all of each is inside a window, so the scan would only add to them.
MIN_SECONDS = 120.
# Scanned frames per second of video. The ball is at the hoop for several frames around every
# shot; docs/performance.md has the recall at each rate.
SCAN_FPS = 10.
# A ball the detector is at least this sure of (its decode floor is 0.25).
BALL_CONF = .3
# The ball-in-basket class marks a frame from this confidence up. It also fires, fainter, on an
# empty net; between 0.3 and 0.4 it found no dev shot the ball at the rim had not.
BASKET_CONF = .4
# The hoop's neighbourhood, in rim-box widths from the rim box: to either side of its centre,
# above its top edge and below its bottom edge.
RIM_SIDE = 2.
RIM_ABOVE = 4.
RIM_BELOW = .5
# A ball at a hoop is as far from the camera as the hoop is, so its box is about half as wide
# as the rim's (0.24 m against 0.45 m). A ball this much smaller or larger is at another depth,
# passing behind or in front of the hoop in the image: play at the far end of the court seen
# over the near hoop, or a dribble in front of the far one.
BALL_PER_RIM = (.3, 1.)
# A fixed camera's hoop stays put: one boxed on this many scanned frames (a second of video)
# counts as there on every frame, also those where the ball or a hand hides it.
STEADY_HOOP_FRAMES = 10
# A fixed camera's still "ball": something detected in one place (within STILL_RADII of its
# radius) on STILL_FRAMES scanned frames spread over at least STILL_SPAN_S is scenery, such as
# an empty net read as a ball in the basket, a spare ball by the wall or a logo. It marks nothing.
STILL_RADII = .75
STILL_FRAMES = 15
STILL_SPAN_S = 10.
# A ball going up: followed from scanned frame to scanned frame, it has risen this many of its
# own diameters (a ball is 0.24 m across) within RISE_SECONDS. A dribble comes up about three,
# a chest pass none; a shot leaves the hands rising and gains five in under half a second.
RISE_BALLS = 5.
RISE_SECONDS = .8
# Following the ball between scanned frames: at most this long unseen, and no further than this
# many radii per tenth of a second (a ball at 15 m/s moves about 12).
FOLLOW_GAP_S = .35
FOLLOW_RADII = 12.
# Seconds of full analysis before the first mark and after the last one of a window. On the dev
# shots, having the second before the release in the window took at most 2.4 s of lead, and
# having the half second after the outcome took at most 1.6 s of tail (2.1 s on fixed cameras).
LEAD_S = 3.
TAIL_S = 2.5
# Windows closer than this are merged: restarting the trackers costs more than the frames saved.
MERGE_GAP_S = 1.5


def requested() -> str:
    value = os.environ.get(ENV, "auto")
    if value not in {"auto", "0", "1"}:
        raise ValueError(f"{ENV} must be 'auto', '0' or '1'.")
    return value


def min_seconds() -> float:
    value = os.environ.get(ENV_MIN_S)
    if value is None:
        return MIN_SECONDS
    try:
        return max(0., float(value))
    except ValueError:
        raise ValueError(f"{ENV_MIN_S} must be a number of seconds.") from None


def applies(game_mode: bool, duration_s: float, has_detector: bool = True, profile: str = "moving") -> bool:
    """Whether this analysis is scanned and windowed: game mode with the basketball detector,
    and either forced on, or long enough footage from a moving camera.

    Fixed cameras (courtside, elevated) are windowed only when forced: the scan reads the full
    frame alone, where their far ball and hoop are a few pixels, and on two fixed test videos
    it kept 15 of the 17 shots the full analysis found (docs/performance.md).
    """
    choice = requested()
    if not game_mode or not has_detector or choice == "0":
        return False
    return choice == "1" or (profile == "moving" and duration_s >= min_seconds())


class Ball(NamedTuple):
    x: float
    y: float
    confidence: float
    radius: float            # half the box's longer side, as a fraction of the frame's width
    in_basket: bool = False  # the detector's ball-in-basket class


@dataclass
class ScanFrame:
    """What the detector saw on one scanned frame (normalized coordinates)."""
    frame: int
    balls: list[Ball] = field(default_factory=list)
    rims: list[tuple[float, float, float, float]] = field(default_factory=list)  # x1, y1, x2, y2


def scan_frame(frame: int, objects, aspect: float = 16 / 9) -> ScanFrame:
    """The scan's reading of one full-frame detector result."""
    seen = ScanFrame(frame)
    for category, confidence, (x1, y1, x2, y2) in objects or []:
        if category in BALL_CLASSES and confidence >= BALL_CONF:
            seen.balls.append(Ball((x1 + x2) / 2, (y1 + y2) / 2, float(confidence),
                                   max(x2 - x1, (y2 - y1) / aspect) / 2, category == BALL_IN_BASKET and confidence >= BASKET_CONF))
    seen.rims = [tuple(float(v) for v in box) for _, box in rim_candidates(objects)]
    return seen


def steady_hoops(seen: list[ScanFrame]) -> list[tuple[float, float, float, float]]:
    """Where a fixed camera's hoops are: the rim boxes seen in one place on STEADY_HOOP_FRAMES
    scanned frames, as median boxes."""
    memory = native_crops.HoopMemory()
    for item in seen:
        memory.observe(item.rims)
    return [tuple(float(v) for v in np.median(np.asarray(boxes), axis=0))
            for boxes in memory.hoops if len(boxes) >= STEADY_HOOP_FRAMES]


def without_still(seen: list[ScanFrame], aspect: float, fps: float) -> list[ScanFrame]:
    """The scanned frames of a fixed camera without the "balls" that never move (see STILL_FRAMES)."""
    spots: list[list] = []  # [x, y in widths, radius, first frame, last frame, sightings]
    where: dict[tuple[int, int], int] = {}
    for number, item in enumerate(seen):
        for index, ball in enumerate(item.balls):
            y = ball.y / aspect
            for spot_index, spot in enumerate(spots):
                if (math.hypot(ball.x - spot[0], y - spot[1]) <= STILL_RADII * max(ball.radius, spot[2])
                        and .5 <= ball.radius / max(spot[2], 1e-9) <= 2.):
                    spot[4] = item.frame
                    spot[5] += 1
                    where[number, index] = spot_index
                    break
            else:
                where[number, index] = len(spots)
                spots.append([ball.x, y, ball.radius, item.frame, item.frame, 1])
    still = {index for index, spot in enumerate(spots)
             if spot[5] >= STILL_FRAMES and (spot[4] - spot[3]) / fps >= STILL_SPAN_S}
    if not still:
        return seen
    return [ScanFrame(item.frame, [ball for index, ball in enumerate(item.balls) if where[number, index] not in still],
                      item.rims) for number, item in enumerate(seen)]


def candidate(seen: ScanFrame, aspect: float, hoops=()) -> str | None:
    """Why a shot may be under way on this frame: "ball_at_rim", "ball_in_basket" or None.
    ``hoops`` are a fixed camera's steady hoops, there whether or not this frame boxes them."""
    for ball in seen.balls:
        for x1, y1, x2, y2 in [*seen.rims, *hoops]:
            width = x2 - x1
            rise = width * aspect  # one rim width, as a fraction of the frame's height
            if (BALL_PER_RIM[0] * width <= 2 * ball.radius <= BALL_PER_RIM[1] * width
                    and abs(ball.x - (x1 + x2) / 2) <= RIM_SIDE * width
                    and y1 - RIM_ABOVE * rise <= ball.y <= y2 + RIM_BELOW * rise):
                return "ball_at_rim"
    return "ball_in_basket" if any(ball.in_basket for ball in seen.balls) else None


def rising(seen: list[ScanFrame], aspect: float, fps: float) -> list[int]:
    """Scanned frames on which a followed ball has risen RISE_BALLS of its diameters within
    RISE_SECONDS: a shot on its way up, whether or not any hoop is boxed.

    Each ball is followed on its own from one scanned frame to the next (nearest earlier ball
    of a similar size within reach), so a spare ball lying still never joins the one in play.
    """
    tracks: list[list[tuple[int, float, float, float]]] = []  # (frame, x, y in widths, radius)
    marks = []
    for item in seen:
        tracks = [track for track in tracks if (item.frame - track[-1][0]) / fps <= FOLLOW_GAP_S + 1e-9]
        taken: set[int] = set()
        for ball in sorted(item.balls, key=lambda ball: -ball.confidence):
            x, y, radius = ball.x, ball.y / aspect, ball.radius
            best = None
            for index, track in enumerate(tracks):
                last_frame, last_x, last_y, last_radius = track[-1]
                elapsed = (item.frame - last_frame) / fps
                if index in taken or elapsed <= 0 or not .5 <= radius / max(last_radius, 1e-9) <= 2.:
                    continue
                jump = math.hypot(x - last_x, y - last_y)
                if jump <= FOLLOW_RADII * max(radius, last_radius) * max(1., elapsed / .1) and (
                        best is None or jump < best[0]):
                    best = (jump, index)
            if best is None:
                tracks.append([(item.frame, x, y, radius)])
                taken.add(len(tracks) - 1)
                continue
            track = tracks[best[1]]
            taken.add(best[1])
            track.append((item.frame, x, y, radius))
            recent = [point for point in track if (item.frame - point[0]) / fps <= RISE_SECONDS + 1e-9]
            diameter = 2 * median(point[3] for point in recent)
            if max(point[2] for point in recent) - y >= RISE_BALLS * diameter:
                marks.append(item.frame)
    return sorted(set(marks))


def marked(seen: list[ScanFrame], aspect: float, fps: float, fixed_camera: bool = False) -> dict[int, str]:
    """{scanned frame: why} for every frame a shot may be under way on.

    What a fixed camera adds rests on its image moving only when something in it does: its
    hoops stay where they were seen, a "ball" that never moves is scenery, and a ball rising in
    the image is rising. A camera that pans makes every pass rise in the image, and it shows
    the hoop whenever a shot arrives there.
    """
    if not fixed_camera:
        return {item.frame: reason for item in seen if (reason := candidate(item, aspect)) is not None}
    seen = without_still(seen, aspect, fps)
    hoops = steady_hoops(seen)
    marks = {item.frame: reason for item in seen if (reason := candidate(item, aspect, hoops)) is not None}
    for frame in rising(seen, aspect, fps):
        marks.setdefault(frame, "ball_rising")
    return dict(sorted(marks.items()))


def plan(marks: list[int], total: int, fps: float, stride: int = 1, lead_s: float = LEAD_S,
         tail_s: float = TAIL_S, merge_gap_s: float = MERGE_GAP_S) -> list[tuple[int, int]]:
    """Windows [start, end) in source frames around the marked frames.

    Each mark is padded by ``lead_s`` before and ``tail_s`` after, clamped to the video, and
    windows that overlap or lie within ``merge_gap_s`` of each other become one. Starts fall on
    analyzed frames (multiples of ``stride``), so a window's first frame is one the loop reads.
    """
    stride = max(1, stride)
    lead, tail, gap = round(lead_s * fps), round(tail_s * fps), round(merge_gap_s * fps)
    windows: list[list[int]] = []
    for mark in sorted(set(marks)):
        start = max(0, mark - lead) // stride * stride
        end = min(total, mark + tail + 1)
        if end <= start:
            continue
        if windows and start - windows[-1][1] <= gap:
            windows[-1][1] = max(windows[-1][1], end)
        else:
            windows.append([start, end])
    return [(start, end) for start, end in windows]


def analyzed_frames(windows: list[tuple[int, int]], stride: int = 1) -> int:
    """How many frames the loop reads inside the windows."""
    return sum(len(range(-(-start // stride) * stride, end, stride)) for start, end in windows)


def inside(windows: list[tuple[int, int]], frame: int) -> bool:
    return any(start <= frame < end for start, end in windows)


def review_index(windows: list[tuple[int, int]], frame: int, stride: int = 1) -> int | None:
    """Index in the review video (which holds only the windows' analyzed frames, in order) of
    source ``frame``, or None when the frame was not analyzed."""
    before = 0
    for start, end in windows:
        first = -(-start // stride) * stride
        if start <= frame < end:
            return before + (frame - first) // stride if frame >= first and (frame - first) % stride == 0 else None
        before += len(range(first, end, stride))
    return None


def source_frame(windows: list[tuple[int, int]], index: int, stride: int = 1) -> int | None:
    """The source frame shown at ``index`` of the review video; the inverse of review_index."""
    for start, end in windows:
        first = -(-start // stride) * stride
        count = len(range(first, end, stride))
        if index < count:
            return first + index * stride if index >= 0 else None
        index -= count
    return None


def timeline(windows: list[tuple[int, int]], fps: float, stride: int = 1) -> list[dict]:
    """Per window: where it is in the source video and where it starts in the review video."""
    rows, shown = [], 0
    for start, end in windows:
        count = len(range(-(-start // stride) * stride, end, stride))
        rows.append({"start_s": round(start / fps, 3), "end_s": round(end / fps, 3),
                     "start_frame": start, "end_frame": end,
                     "review_start_s": round(shown * stride / fps, 3)})
        shown += count
    return rows


def review_time(rows: list[dict] | None, time_s: float) -> float:
    """Where source time ``time_s`` is in the review video, given the report's
    ``windowed.windows`` rows (``timeline``). A time between windows maps to the start of the
    next one; without rows (a clip analyzed whole) the two clocks are the same."""
    if not rows:
        return time_s
    for row in rows:
        if time_s < row["end_s"]:
            return row["review_start_s"] + max(0., time_s - row["start_s"])
    last = rows[-1]
    return last["review_start_s"] + last["end_s"] - last["start_s"]


def source_time(rows: list[dict] | None, review_s: float) -> float:
    """The source time shown at ``review_s`` of the review video; the inverse of review_time."""
    if not rows:
        return review_s
    for row in rows:
        if review_s < row["review_start_s"] + row["end_s"] - row["start_s"]:
            return row["start_s"] + max(0., review_s - row["review_start_s"])
    return rows[-1]["end_s"]


def calibration_frames(windows: list[tuple[int, int]], total: int, fps: float, stride: int = 1) -> list[int]:
    """Frames for the whole-clip court calibration (court_detect.ClipCalibration) taken from
    inside the windows, so the frame it settles on is one the analysis reads."""
    from app.court_detect import CLIP_MAX_FRAMES, clip_frames

    frames = [f for f in clip_frames(total, fps, stride, max_frames=max(1, total)) if inside(windows, f)]
    if len(frames) > CLIP_MAX_FRAMES:
        step = (len(frames) - 1) / (CLIP_MAX_FRAMES - 1)
        frames = [frames[round(i * step)] for i in range(CLIP_MAX_FRAMES)]
    return frames


def _frames(capture, step: int, counted: list[int], depth: int = 4):
    """(frame number, image) for every ``step``-th frame, decoded on another thread so the
    detector does not wait for the decoder. Frames in between are skipped without conversion.
    ``counted[0]`` ends as the number of frames the video really holds."""
    ready: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def read():
        number = -1
        try:
            while not stop.is_set():
                if not capture.grab():
                    break
                number += 1
                if number % step:
                    continue
                ok, image = capture.retrieve()
                if not ok:
                    break
                while not stop.is_set():
                    try:
                        ready.put((number, image), timeout=.1)
                        break
                    except queue.Full:
                        continue
        finally:
            counted[0] = number + 1
            while not stop.is_set():
                try:
                    ready.put(None, timeout=.1)
                    break
                except queue.Full:
                    continue

    reader = threading.Thread(target=read, name="ballform-scan-frames", daemon=True)
    reader.start()
    try:
        while (item := ready.get()) is not None:
            yield item
    finally:
        stop.set()
        reader.join()


def scan_step(fps: float, stride: int = 1, scan_fps: float = SCAN_FPS) -> int:
    """Source frames between scanned frames: a multiple of the analysis stride, at most
    ``scan_fps`` scanned frames per second."""
    stride = max(1, stride)
    return max(1, math.ceil(fps / stride / scan_fps - 1e-6)) * stride


def scan(input_path, detector, fps: float, stride: int = 1, scan_fps: float = SCAN_FPS,
         progress=None, keep: list | None = None, aspect: float = 16 / 9) -> tuple[list[ScanFrame], dict]:
    """Run the detector over the whole video at ``scan_fps`` and return what it saw.

    ``progress(fraction)`` is called as the scan advances; ``keep``, when given, collects the
    raw detector objects per scanned frame (for measurements, not used by the analyzer).
    """
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError("OpenCV could not decode this video. Try exporting it as H.264 MP4.")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = scan_step(fps, stride, scan_fps)
    started = time.perf_counter()
    detect_seconds = 0.
    seen: list[ScanFrame] = []
    counted = [0]
    try:
        for number, image in _frames(capture, step, counted):
            detect_started = time.perf_counter()
            objects = detector.detect(image)
            detect_seconds += time.perf_counter() - detect_started
            seen.append(scan_frame(number, objects, aspect))
            if keep is not None:
                keep.append((number, objects))
            if progress is not None and len(seen) % 20 == 0:
                progress(min(1., number / max(1, total)))
    finally:
        capture.release()
    # The container's frame count can differ from what decodes; windows are clamped to the
    # frames the scan really read.
    return seen, {"step_frames": step, "scanned_frames": len(seen), "frames_read": counted[0] or total,
                  "seconds": round(time.perf_counter() - started, 2),
                  "detector_seconds": round(detect_seconds, 2)}


def find(seen: list[ScanFrame], total: int, fps: float, aspect: float, stride: int = 1,
         fixed_camera: bool = False) -> tuple[list[tuple[int, int]], dict]:
    """Windows for a scanned video, and the scan's coverage for the report."""
    marks = marked(seen, aspect, fps, fixed_camera)
    reasons: dict[str, int] = {}
    for reason in marks.values():
        reasons[reason] = reasons.get(reason, 0) + 1
    windows = plan(list(marks), total, fps, stride)
    if not windows:
        # Nothing looked like a shot. The opening seconds are analyzed so the report still has
        # players, a rim and a review video to show for it.
        windows = [(0, min(total, round((LEAD_S + TAIL_S) * fps) + 1))]
        reasons["none_found_opening_analyzed"] = 1
    covered = sum(end - start for start, end in windows)
    return windows, {"marked_frames": len(marks), "marks_by_reason": reasons, "windows": len(windows),
                     "window_seconds": round(covered / fps, 2),
                     "video_share": round(covered / max(1, total), 4),
                     "frames_in_windows": analyzed_frames(windows, stride),
                     "frames_without_windows": len(range(0, total, max(1, stride)))}

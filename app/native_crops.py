"""Source-resolution detector crops for fixed cameras (courtside and elevated profiles).

The basketball detector reads a 640x640 image. A full 1080p frame is shrunk 3x to fit and each
side crop 1.7x, so a ball far from a fixed camera is a few pixels wide when the detector sees
it. A 640-pixel square cut from the source frame is not shrunk at all. A fixed camera says
where to cut: its hoops stay where they were first seen, and the ball is near where the
tracker last had it. Two such crops are looked at, in one batched detector call:

- around the hoop nearest the ball, on frames where the full frame shows no confident ball or
  no rim at that hoop;
- around the ball's predicted position, on frames where the full frame shows no confident
  ball and the tracker held one within BALL_MEMORY_S.

Region kinds (also the region index saved with ball candidates): 0 full frame, 1 and 2 the
side crops, 3 the hoop crop, 4 the ball crop.
"""
from __future__ import annotations

import math

import numpy as np

from app.models import Detection

# The detector's input size: a crop this many source pixels square is detected as filmed.
SIZE = 640
FULL, SIDE_LEFT, SIDE_RIGHT, HOOP, BALL = range(5)
NATIVE_KINDS = {HOOP, BALL}
# Sightings before a hoop is cropped around, as for a rim track (rim.track_detected_rims).
STEADY_SIGHTINGS = 3
# The tracker's own gate keeps a ball this long (vision.CourtVision.detect); past it the
# ball's position is a guess.
BALL_MEMORY_S = .3

Box = tuple[float, float, float, float]  # normalized xyxy


def window(cx: float, cy: float, width: int, height: int, size: int = SIZE) -> tuple[int, int, int, int]:
    """Pixel x1, y1, x2, y2 of a size-pixel square centred on a normalized point, moved to lie
    inside the frame (and no larger than it)."""
    w, h = min(size, width), min(size, height)
    x1 = min(max(round(cx * width - w / 2), 0), width - w)
    y1 = min(max(round(cy * height - h / 2), 0), height - h)
    return x1, y1, x1 + w, y1 + h


def to_frame(box: Box, region, width: int, height: int) -> Box:
    """A crop's normalized box in full-frame normalized coordinates."""
    x1, y1, x2, y2 = region
    return ((x1 + box[0] * (x2 - x1)) / width, (y1 + box[1] * (y2 - y1)) / height,
            (x1 + box[2] * (x2 - x1)) / width, (y1 + box[3] * (y2 - y1)) / height)


def _centre(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def same_hoop(a: Box, b: Box) -> bool:
    """Centres within one rim width and widths within 0.6x: the rim tracker's linking test."""
    wide, narrow = max(a[2] - a[0], b[2] - b[0]), min(a[2] - a[0], b[2] - b[0])
    return wide > 0 and narrow / wide >= .6 and math.dist(_centre(a), _centre(b)) <= wide


class HoopMemory:
    """Where a fixed camera's hoops are, from the rim boxes seen so far."""

    def __init__(self):
        self.hoops: list[list[Box]] = []

    def reset(self) -> None:
        """After a cut the camera may be somewhere else."""
        self.hoops = []

    def observe(self, boxes) -> None:
        for box in boxes:
            for seen in self.hoops:
                if same_hoop(box, tuple(np.median(np.asarray(seen[-15:]), axis=0))):
                    seen.append(tuple(box))
                    break
            else:
                self.hoops.append([tuple(box)])

    def steady(self, known=()) -> list[Box]:
        """Median boxes of the hoops seen STEADY_SIGHTINGS times, most seen first, then any
        ``known`` hoops (found before the frame loop) not among them."""
        hoops = [tuple(float(v) for v in np.median(np.asarray(seen), axis=0))
                 for seen in sorted(self.hoops, key=len, reverse=True) if len(seen) >= STEADY_SIGHTINGS]
        for box in known:
            if not any(same_hoop(box, hoop) for hoop in hoops):
                hoops.append(tuple(box))
        return hoops


def predicted_ball(previous: Detection | None, prior: Detection | None, frame_no: int, time_s: float
                   ) -> tuple[float, float] | None:
    """Where the tracker's ball should be now at constant velocity, or None once it is older
    than BALL_MEMORY_S."""
    if previous is None or time_s - previous.time_s >= BALL_MEMORY_S:
        return None
    x, y = previous.x, previous.y
    if prior is not None and previous.frame > prior.frame and previous.time_s - prior.time_s < BALL_MEMORY_S:
        steps = (frame_no - previous.frame) / (previous.frame - prior.frame)
        x, y = x + (x - prior.x) * steps, y + (y - prior.y) * steps
    return min(max(x, 0.), 1.), min(max(y, 0.), 1.)


def _inside(point, region, width: int, height: int, margin: float) -> bool:
    x, y = point[0] * width, point[1] * height
    return (region[0] + margin <= x <= region[2] - margin) and (region[1] + margin <= y <= region[3] - margin)


def plan(width: int, height: int, hoops: list[Box], seen_rims: list[Box], ball_missing: bool,
         last_ball: Detection | None, prediction: tuple[float, float] | None
         ) -> list[tuple[int, tuple[int, int, int, int], bool]]:
    """This frame's native crops as (kind, pixel region, wanted for the rim).

    The hoop crop is cut around the steady hoop nearest the last ball (the most seen one
    before any ball): a shot ends at the hoop on the ball's side of the court, and a gym's
    other hoops are farther from it. It is wanted when the ball is missing or the full
    frame did not box that hoop. The ball crop is skipped when the hoop crop already holds
    the predicted point away from its edges.
    """
    regions = []
    if hoops:
        hoop = hoops[0]
        if last_ball is not None:
            aspect = width / height
            hoop = min(hoops, key=lambda box: math.hypot(_centre(box)[0] - last_ball.x,
                                                         (_centre(box)[1] - last_ball.y) / aspect))
        rim_missing = not any(same_hoop(hoop, box) for box in seen_rims)
        if ball_missing or rim_missing:
            regions.append((HOOP, window(*_centre(hoop), width, height), rim_missing))
    if ball_missing and prediction is not None:
        if not any(_inside(prediction, region, width, height, SIZE / 4) for _, region, _ in regions):
            regions.append((BALL, window(*prediction, width, height), False))
    return regions

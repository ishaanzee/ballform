"""Look ahead for shots: decide which frames get full rate before the frame loop reaches them.

The adaptive speed settings (app/speed.py) analyze at a low idle rate until a shot is seen to
be in play and switch to full rate after that, so the start of a shot (the gather, the hands on
the ball, the release) and part of the ball's flight are read at the idle rate and some shots
are lost (docs/performance.md). With the ``lookahead`` lever the frames the idle rate analyzes
anyway are read and run through the basketball detector ``RIM_LEAD_S`` ahead of the frame loop
(``Ahead``), and each of them on which a shot may be under way is marked:

- the detector fires a shooting class (jump-shot, layup-dunk): a shot is being taken;
- the ball is at a hoop or in the basket (windows.candidate, the long-footage scan's test), or
  in the adaptive rate's own zone around a rim (speed.in_play): a shot is arriving.

The frame loop runs at full rate from ``LEAD_S`` before a shooting class and ``RIM_LEAD_S``
before a ball at a hoop (which comes a flight later than the release) to ``TAIL_S`` /
``RIM_TAIL_S`` after it, and at the idle rate elsewhere; the adaptive rate's own switch stays
on as well, for what the full frame alone did not show.

No detector call is added: the detections made ahead are the frame loop's own for those
frames, and the detector keeps running beside the rest of the frame loop. The cost is the
frames held between the two, ``RIM_LEAD_S`` of analyzed-rate video.

A separate scan pass before the frame loop (as app/windows.py does for long footage) chose the
same frames and cost a second decode and the detector running alone; see docs/performance.md.
"""
from __future__ import annotations

import time
from collections import deque

from app import windows
from app.basketball import SHOT_EVENT_CLASSES
from app.speed import RIM_ZONE, SHOT_CLASSES

# A shooting class marks a frame from this confidence up (the frame loop's own floor).
CLASS_CONF = .3
# The classes that say a shot is being taken (ball-in-basket is an arrival: windows.candidate).
TAKING = SHOT_CLASSES - {"ball_in_basket"}
# Seconds of full rate before and after a frame with a shooting class...
LEAD_S = .5
TAIL_S = .3
# ...and before and after a frame with the ball at a hoop.
RIM_LEAD_S = 1.5
RIM_TAIL_S = .3


def reasons(seen: windows.ScanFrame, events, aspect: float) -> list[str]:
    """Why a shot may be under way on a scanned frame: "shot_class" and/or "ball_at_rim"."""
    found = []
    if any(name in TAKING and confidence >= CLASS_CONF for name, confidence in events):
        found.append("shot_class")
    side, above, below = RIM_ZONE
    if windows.candidate(seen, aspect) is not None or any(
            x1 - side * (x2 - x1) <= ball.x <= x2 + side * (x2 - x1)
            and y1 - above * (x2 - x1) * aspect <= ball.y <= y2 + below * (x2 - x1) * aspect
            for ball in seen.balls for x1, y1, x2, y2 in seen.rims):
        found.append("ball_at_rim")
    return found


def events_of(objects) -> list[tuple[str, float]]:
    return [(SHOT_EVENT_CLASSES[category], float(confidence)) for category, confidence, _ in objects or []
            if category in SHOT_EVENT_CLASSES]


class Ahead:
    """A capture read ``RIM_LEAD_S`` ahead of the frame loop, with the detector run on every
    ``step``-th frame as it is read (the idle rate's frames, which the loop always analyzes).

    read() gives what the capture's read() would, in order, except that frames off ``stride``
    come without their image (the loop never analyzes them). Once read() has returned frame n,
    ``planned(n)`` says whether n is in a stretch of full rate (speed.Pace asks, in order) and
    ``known`` holds the (objects, seconds) of the detections made ahead that the loop has not
    taken yet.
    """

    def __init__(self, capture, detector, executor, fps: float, stride: int, step: int, aspect: float):
        self.capture, self.detector, self.executor = capture, detector, executor
        self.stride, self.step, self.aspect = max(1, stride), max(1, step), aspect
        self.spans = {"shot_class": (round(LEAD_S * fps), round(TAIL_S * fps)),
                      "ball_at_rim": (round(RIM_LEAD_S * fps), round(RIM_TAIL_S * fps))}
        self.reach = max(lead for lead, _ in self.spans.values())
        self.known: dict[int, tuple[list, float]] = {}
        self.marks_by_reason: dict[str, int] = {}
        self.detected = self.marked = self.asked = self.planned_count = 0
        self._held: deque = deque()
        self._pending: deque = deque()
        self._spans: deque = deque()
        self._read = self._given = 0
        self._ended = False

    def _detect(self, image):
        started = time.perf_counter()
        return self.detector.detect(image), time.perf_counter() - started

    def _mark(self, frame: int, objects) -> None:
        why = reasons(windows.scan_frame(frame, objects, self.aspect), events_of(objects), self.aspect)
        self.marked += bool(why)
        for reason in why:
            lead, tail = self.spans[reason]
            self._spans.append((frame - lead, frame + tail))
            self.marks_by_reason[reason] = self.marks_by_reason.get(reason, 0) + 1

    def read(self):
        while not self._ended and self._read <= self._given + self.reach:
            ok, image = self.capture.read()
            if not ok:
                self._ended = True
                break
            if self._read % self.step == 0:
                self._pending.append((self._read, self.executor.submit(self._detect, image)))
            self._held.append(image if self._read % self.stride == 0 else None)
            self._read += 1
        while self._pending:
            frame, future = self._pending.popleft()
            self.known[frame] = future.result()
            self.detected += 1
            self._mark(frame, self.known[frame][0])
        if not self._held:
            return False, None
        self._given += 1
        return True, self._held.popleft()

    def planned(self, frame: int) -> bool:
        self._spans = deque(span for span in self._spans if span[1] >= frame)
        inside = any(start <= frame for start, _ in self._spans)
        self.asked += 1
        self.planned_count += inside
        return inside

    def report(self) -> dict:
        return {"lead_s": {"shot_class": LEAD_S, "ball_at_rim": RIM_LEAD_S}, "frames_held": self.reach // self.stride + 1,
                "frames_detected_ahead": self.detected, "marked_frames": self.marked,
                "marks_by_reason": dict(self.marks_by_reason),
                "video_share_at_full_rate": round(self.planned_count / max(1, self.asked), 4)}

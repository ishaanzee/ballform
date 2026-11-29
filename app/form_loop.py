"""Form mode's frame source: the basketball detector runs a frame ahead of the pose model.

The detector (GPU) takes about three times as long per frame as MediaPipe's lite pose model
(CPU), and form mode and the player match used to run the two one after the other on one
thread. Here the detector works on its own thread on the frame after the one whose pose is
being read, and frames are decoded on another, so a frame costs what the slower model
costs. Frames are still consumed in source order and each detector call sees the image it
saw before, so the measurements are the same (docs/performance.md has the timings).

``DetectionMemo`` keeps a clip's detections for a second job on the same file.
``IdleSchedule`` is the optional part that changes results: while the shooter stands, walks
or rebounds with the arms down and the ball low, the detector reads every second frame. The
pose model still reads every frame.
"""
from __future__ import annotations

import hashlib
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path

from app.rim import fixed_hoop_candidates

# The detector stays on every frame until arms and ball have been down this long.
IDLE_AFTER_S = .5
READ_AHEAD = 4   # decoded frames held ahead of the detector


class IdleSchedule:
    """Which frames the detector may skip.

    A frame is quiet when the pose shows both wrists below the shoulders and the detector
    last saw the ball below the shoulders too: nothing is being shot and nothing is in
    flight. After IDLE_AFTER_S of quiet frames the detector reads one frame in ``stride``;
    the first frame that is not quiet (an arm or the ball above the shoulders, no pose, no
    ball seen) puts it back on every frame. So the raise, the release, the follow-through
    and the ball's flight are read in full, and so is anything the schedule cannot judge.

    ``observe`` is called for each frame once it is fully measured; ``wanted`` is asked
    about a frame a fixed number of frames later (one more than the frames the detector
    reads ahead), so its answers do not depend on thread timing.

    Skipping moves the pose too, a little: the pose model's crop follows the detector's
    player box, which now updates a frame late in places (docs/form-validation.md).
    """

    def __init__(self, stride: int = 2, idle_after_s: float = IDLE_AFTER_S):
        self.stride, self.idle_after_s = max(1, int(stride)), idle_after_s
        self.quiet_since: float | None = None
        self.now = 0.0
        self.ball_low = False
        self.since_detector = 0
        self.skipped = 0

    def observe(self, time_s: float, landmarks: dict | None, ball, detector_ran: bool) -> None:
        shoulders = [landmarks[name][1] for name in ("left_shoulder", "right_shoulder")
                     if landmarks and name in landmarks]
        wrists = [landmarks[name][1] for name in ("left_wrist", "right_wrist") if landmarks and name in landmarks]
        line = sum(shoulders) / len(shoulders) if shoulders else None
        if detector_ran:
            self.ball_low = ball is not None and line is not None and ball.y > line
        quiet = line is not None and len(wrists) == 2 and min(wrists) > line and self.ball_low
        self.now = time_s
        if not quiet:
            self.quiet_since = None
        elif self.quiet_since is None:
            self.quiet_since = time_s

    def wanted(self) -> bool:
        """Whether the detector reads the next frame submitted."""
        idle = self.quiet_since is not None and self.now - self.quiet_since >= self.idle_after_s
        if idle and self.since_detector + 1 < self.stride:
            self.since_detector += 1
            self.skipped += 1
            return False
        self.since_detector = 0
        return True


class DetectionMemo:
    """The detector's objects per source frame of the clip last analyzed in this process.

    A second job on the same file (the player match after the form review, the other
    shooting hand, a rim marked after a first look) reads them back instead of running the
    detector again; the detector gives the same objects for the same image, so the
    measurements are the same. One clip is kept, in memory only.
    """
    _last: "DetectionMemo | None" = None

    def __init__(self, key: tuple):
        self.key = key
        self.frames: dict[int, list] = {}
        self.hoops: tuple[list, dict] | None = None
        self.reused = 0
        self.lock = threading.Lock()

    @classmethod
    def for_clip(cls, path: Path, detector) -> "DetectionMemo":
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        # Backends agree only to about 1e-3, so objects from one are not reused under another.
        key = (digest, detector.backend, detector.compute_units)
        if cls._last is None or cls._last.key != key:
            cls._last = cls(key)
        cls._last.reused = 0
        return cls._last

    def hoop_search(self, path: Path, detector) -> tuple[list, dict]:
        """rim.fixed_hoop_candidates, run once per clip."""
        if self.hoops is None:
            self.hoops = fixed_hoop_candidates(path, detector)
        hoops, stats = self.hoops
        return list(hoops), dict(stats)

    def detect(self, detector, frame_no: int, frame) -> list:
        if frame_no in self.frames:
            with self.lock:
                self.reused += 1
            return self.frames[frame_no]
        objects = detector.detect(frame) or []
        if (detector.backend, detector.compute_units) != self.key[1:]:
            # The detector fell back to another backend during this call: stop sharing.
            type(self)._last = None
            return objects
        self.frames[frame_no] = objects
        return objects


def _read_ahead(capture, stride: int, stop: threading.Event, frames: queue.Queue) -> None:
    source_frame = -1
    try:
        while not stop.is_set():
            ok, frame = capture.read()
            if not ok:
                break
            source_frame += 1
            if source_frame % stride == 0:
                item = (source_frame, frame)
                while not stop.is_set():
                    try:
                        frames.put(item, timeout=.1)
                        break
                    except queue.Full:
                        continue
        item = None
    except BaseException as exc:   # handed to the frame loop, which raises it
        item = exc
    while not stop.is_set():
        try:
            frames.put(item, timeout=.1)
            return
        except queue.Full:
            continue


def form_frames(capture, stride: int, detect: Callable, executor, schedule: IdleSchedule | None = None,
                waits: dict[int, float] | None = None, read_ahead: bool = True, ahead: int = 1
                ) -> Iterator[tuple[int, object, list | None, float]]:
    """Yield (source frame, image, detector objects, detector seconds) in source order.

    ``detect(source frame, image)`` runs on ``executor`` for the ``ahead`` frames after the
    one being yielded (one per worker of the executor); frames are decoded on another thread.
    Objects are None on a frame ``schedule`` skipped.
    """
    stop = threading.Event()
    frames: queue.Queue = queue.Queue(maxsize=READ_AHEAD)
    reader = threading.Thread(target=_read_ahead, args=(capture, stride, stop, frames),
                              name="ballform-form-decode", daemon=True)

    source_frame = -1

    def read_next():
        nonlocal source_frame
        if not read_ahead:
            while True:
                ok, frame = capture.read()
                if not ok:
                    return None
                source_frame += 1
                if source_frame % stride == 0:
                    return source_frame, frame
        item = frames.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def detect_timed(frame_no, frame):
        started = time.perf_counter()
        return detect(frame_no, frame) or [], time.perf_counter() - started

    def submit(item):
        if schedule is not None and not schedule.wanted():
            return None
        return executor.submit(detect_timed, *item)

    if read_ahead:
        reader.start()
    pending: deque = deque()   # frames handed to the detector and not yet yielded
    ended = False
    try:
        while True:
            while not ended and len(pending) <= ahead:
                item = read_next()
                if item is None:
                    ended = True
                else:
                    pending.append((item, submit(item)))
            if not pending:
                break
            current, future = pending.popleft()
            objects, seconds = None, 0.0
            if future is not None:
                wait_started = time.perf_counter()
                objects, seconds = future.result()
                if waits is not None:
                    waits[current[0]] = time.perf_counter() - wait_started
            yield (*current, objects, seconds)
    finally:
        stop.set()
        if read_ahead:
            reader.join()


class DetectorPool:
    """One detector session per thread of the frame source's executor."""

    def __init__(self, sessions, memo: "DetectionMemo | None" = None):
        self.sessions: queue.SimpleQueue = queue.SimpleQueue()
        for session in sessions:
            self.sessions.put(session)
        self.memo = memo

    def detect(self, frame_no: int, frame) -> list:
        session = self.sessions.get()
        try:
            return self.memo.detect(session, frame_no, frame) if self.memo else session.detect(frame)
        finally:
            self.sessions.put(session)

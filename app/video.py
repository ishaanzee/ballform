"""Read chosen frames of a video without paying for a seek each time.

``capture.set(cv2.CAP_PROP_POS_FRAMES, n)`` is exact but slow: the decoder starts again at the
keyframe before ``n`` and decodes up to it. On the 7 s broadcast clips (a keyframe every 4 s or
so) ten seeks spread over a clip took 5.1 s where reading all 420 frames in order took 2.2 s and
stepping over them without converting (``grab``) 1.3 s, measured together on a busy machine. A
frame reached by stepping forward is the same frame, byte for byte, as one reached by a seek.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

# Until both costs have been measured on this video, frames at most this far ahead are stepped to.
STEP_UNMEASURED = 48


class FrameReader:
    """Frames of an opened ``cv2.VideoCapture`` by number, stepping forward over short gaps
    and seeking over long ones.

    The reader times its own seeks and reads on the video in hand and steps forward whenever
    that is expected to be quicker than a seek, so sparse samples of a long video still seek
    and close samples of a short one do not. Which way a frame is reached does not change it.
    """

    def __init__(self, capture, position: int = 0):
        self.capture = capture
        self.position: int | None = position   # the frame the next read returns; None when unknown
        self.frame_s: float | None = None      # seconds to decode one frame, from the reads so far
        self.seek_s: float | None = None       # seconds a seek takes, the mean of those so far
        self._seeks: list[float] = []

    def _step(self, gap: int) -> bool:
        if self.frame_s is None or self.seek_s is None:
            return gap <= STEP_UNMEASURED
        return gap * self.frame_s <= self.seek_s

    def read(self, frame_no: int) -> np.ndarray | None:
        """The frame, or None when it cannot be read (as a seek and a read would report)."""
        gap = None if self.position is None else frame_no - self.position
        if gap is not None and gap > 0 and self._step(gap):
            started = time.perf_counter()
            for _ in range(gap):
                if not self.capture.grab():
                    self.position = None
                    return None
            # Stepping does not convert the frame, so this is a low estimate of a read: it errs
            # toward stepping, whose worst case (a keyframe just before the target) costs little.
            self.frame_s = (time.perf_counter() - started) / gap
        elif gap != 0:
            started = time.perf_counter()
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            self._seeks.append(time.perf_counter() - started)
            self.seek_s = sum(self._seeks) / len(self._seeks)
        started = time.perf_counter()
        ok, frame = self.capture.read()
        if not ok:
            self.position = None
            return None
        if self.frame_s is None:
            self.frame_s = time.perf_counter() - started
        self.position = frame_no + 1
        return frame


def read_frames(capture, frames, position: int = 0):
    """Yield ``(frame number, image or None)`` for each of ``frames``, in the order given."""
    reader = FrameReader(capture, position)
    for frame_no in frames:
        yield frame_no, reader.read(int(frame_no))

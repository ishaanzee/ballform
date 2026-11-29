import cv2
import numpy as np
import pytest

from app.video import STEP_UNMEASURED, FrameReader, read_frames

FRAMES = 90


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """A video whose frame n is a moving bright block on a gradient: every frame differs."""
    path = tmp_path_factory.mktemp("video") / "numbered.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 96))
    for n in range(FRAMES):
        image = np.tile(np.linspace(0, 120, 160, dtype=np.uint8), (96, 1))
        image[8:40, n:n + 24] = 255
        writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


def by_seek(path, frames):
    capture = cv2.VideoCapture(str(path))
    out = []
    for frame in frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        out.append(image if ok else None)
    capture.release()
    return out


@pytest.mark.parametrize("frames", [
    [7, 22, 37, 52, 67, 82],            # spread over the clip, as the hoop search samples
    [0, 1, 2, 30, 31, 89],              # neighbours, then a jump
    [60, 20, 20, 21, 5, 88],            # backward and repeated
    [85, 400, 10, 89, 90, 3],           # past the end, then on again
])
def test_frames_are_the_ones_a_seek_gives(clip, frames):
    capture = cv2.VideoCapture(str(clip))
    read = [image for _, image in read_frames(capture, frames)]
    capture.release()
    for frame, ours, theirs in zip(frames, read, by_seek(clip, frames)):
        assert (ours is None) == (theirs is None), frame
        assert ours is None or np.array_equal(ours, theirs), frame


class Recording:
    """A capture that records how each frame was reached."""

    def __init__(self, frames=1000):
        self.position, self.frames, self.calls = 0, frames, []

    def set(self, _prop, frame):
        self.calls.append(("seek", frame))
        self.position = frame

    def grab(self):
        self.calls.append(("grab", self.position))
        self.position += 1
        return self.position <= self.frames

    def read(self):
        self.position += 1
        return self.position <= self.frames, self.position - 1


def test_short_gaps_are_stepped_over_and_long_ones_sought():
    capture = Recording()
    reader = FrameReader(capture)
    assert reader.read(0) == 0 and capture.calls == []                 # already there
    assert reader.read(STEP_UNMEASURED + 1) == STEP_UNMEASURED + 1     # stepped: nothing measured yet
    assert {kind for kind, _ in capture.calls} == {"grab"} and len(capture.calls) == STEP_UNMEASURED
    capture.calls.clear()
    assert reader.read(500) == 500 and capture.calls == [("seek", 500)]  # too far to step before measuring
    # Once both are measured the cheaper way is taken: a seek worth 100 frames of decoding.
    reader.frame_s, reader.seek_s = .002, .2
    capture.calls.clear()
    assert reader.read(601) == 601 and capture.calls == [("grab", n) for n in range(501, 601)]
    reader.frame_s = .002  # the recording capture steps in no time; put the measurement back
    capture.calls.clear()
    assert reader.read(703) == 703 and capture.calls == [("seek", 703)]
    capture.calls.clear()
    assert reader.read(650) == 650 and capture.calls == [("seek", 650)]  # backward is always a seek


def test_a_frame_that_cannot_be_read_is_none_and_the_next_is_sought():
    capture = Recording(frames=10)
    reader = FrameReader(capture)
    assert reader.read(4) == 4
    assert reader.read(30) is None           # ran off the end while stepping
    capture.calls.clear()
    assert reader.read(6) == 6 and capture.calls == [("seek", 6)]

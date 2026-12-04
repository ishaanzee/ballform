"""Game-analysis speed settings: named trades of accuracy for time.

A setting is a set of levers (``Speed``). ``accurate`` is the default and loses nothing;
``balanced`` and ``fast`` are defined by the measurements in docs/performance.md. A job picks
one with the ``speed`` form field, else ``BALLFORM_SPEED``, else ``accurate``.

``BALLFORM_SPEED_LEVERS`` changes single levers on top of the setting, for measuring them
(``analyzed_fps=15,pose_views=full``); the result records every lever that ran.
"""
from __future__ import annotations

import math
from collections.abc import Callable
import os
from dataclasses import asdict, dataclass, replace

ENV, LEVERS_ENV = "BALLFORM_SPEED", "BALLFORM_SPEED_LEVERS"
POSE_VIEWS = {"all", "full", "sides", "auto", "players", "players+ball"}
# Adaptive rate: full rate is kept this long after the ball was last in play.
HOLD_S = .3
# The detector's shot classes that mean a shot is being taken or arriving (not shot-block).
SHOT_CLASSES = {"jump_shot", "layup_dunk", "ball_in_basket"}
# The zone around a rim where the ball counts as arriving, in rim widths: to each side, above
# the rim's top and below its bottom.
RIM_ZONE = (1.5, 3., 2.)


@dataclass(frozen=True)
class Speed:
    name: str = "accurate"
    # Source frames are analyzed at up to this rate (a whole stride of the source rate).
    analyzed_fps: float = 30.
    # Rate while the ball is not in play (``in_play``); None analyzes every frame at analyzed_fps.
    idle_fps: float | None = None
    # Pose passes per frame: "all" (full view and both side crops), "full", "sides", or "auto"
    # (the full view, then the side crops holding a detector player box it left without a pose),
    # "players" (one crop fitted around the players the detector boxed), or "players+ball"
    # (that and a small source-resolution crop where the ball is).
    pose_views: str = "all"
    # Analyzed frames in a row without a confident full-frame ball before the detector reads
    # the side crops: 1 is every such frame, 0 never.
    side_ball_after: int = 1
    # Side crops the detector reads on such a frame: "both", or "one" (the crop holding the
    # ball's predicted position, else a hoop the full frame boxed, else the two in turn), or
    # "near" (a small source-resolution crop at the predicted position, else as "one").
    side_ball_crops: str = "both"
    # Fixed cameras: source-resolution detector crops at the hoop and the predicted ball.
    native_crops: bool = True
    # With an idle rate: run the detector ahead of the frame loop and analyze at full rate
    # from before each possible shot (app/lookahead.py), instead of only once one is seen.
    lookahead: bool = False

    def stride(self, fps: float) -> int:
        return max(1, math.ceil(fps / self.analyzed_fps))

    def idle_stride(self, fps: float) -> int:
        """Stride while idle: a whole multiple of ``stride``, so idle frames are analyzed frames."""
        stride = self.stride(fps)
        if self.idle_fps is None:
            return stride
        return stride * max(1, round(fps / stride / self.idle_fps))

    def to_dict(self) -> dict:
        return asdict(self)


SETTINGS = {
    "accurate": Speed(),
    # Both analyze at 30 fps while a shot is being taken or arriving (in_play) and at a lower
    # rate otherwise; nothing else is given up. Their measured cost is in docs/performance.md.
    "balanced": Speed("balanced", idle_fps=15.),
    "fast": Speed("fast", idle_fps=7.5),
}
DEFAULT = "accurate"
# The faster settings were scored on moving (broadcast) dev and holdout clips; on fixed cameras
# only on the dev set (docs/performance.md). A fixed camera runs in full under any setting
# until its holdout is scored (single levers can still be set on it).
MEASURED_PROFILES = {"moving"}


def _parse(name: str, value: str):
    kind = Speed.__dataclass_fields__[name].type
    if value in {"none", "None", ""}:
        return None
    if "bool" in kind:
        if value not in {"0", "1", "true", "false"}:
            raise ValueError(f"{LEVERS_ENV}: {name} must be 1 or 0.")
        return value in {"1", "true"}
    if "int" in kind:
        return int(value)
    if "float" in kind:
        return float(value)
    return value


def resolve(name: str | None = None, profile: str = "moving") -> Speed:
    """The setting a job runs with: ``name``, else BALLFORM_SPEED, else the default; then any
    BALLFORM_SPEED_LEVERS overrides. On a camera profile the setting was not measured on, its
    name with the default's levers."""
    name = name or os.environ.get(ENV) or DEFAULT
    if name not in SETTINGS:
        raise ValueError(f"Analysis speed must be one of: {', '.join(SETTINGS)}.")
    speed = SETTINGS[name] if profile in MEASURED_PROFILES else replace(SETTINGS[DEFAULT], name=name)
    overrides = {}
    for item in filter(None, (part.strip() for part in os.environ.get(LEVERS_ENV, "").split(","))):
        key, _, value = item.partition("=")
        if key not in Speed.__dataclass_fields__ or key == "name":
            raise ValueError(f"{LEVERS_ENV}: unknown lever {key!r}.")
        overrides[key] = _parse(key, value)
    if overrides:
        speed = replace(speed, **overrides)
    if speed.side_ball_crops not in {"both", "one", "near"}:
        raise ValueError("side_ball_crops must be 'both', 'one' or 'near'.")
    if speed.pose_views not in POSE_VIEWS:
        raise ValueError(f"pose_views must be one of: {', '.join(sorted(POSE_VIEWS))}.")
    if speed.analyzed_fps <= 0 or (speed.idle_fps is not None and speed.idle_fps <= 0) or speed.side_ball_after < 0:
        raise ValueError("Analysis rates must be positive and side_ball_after non-negative.")
    return speed


def in_play(ball, rims, events, aspect: float) -> bool:
    """Whether a shot is being taken or arriving on this frame: the detector fired a shooting
    class (jump-shot, layup-dunk, ball-in-basket), or the ball is in the zone around a rim.

    ``rims`` are normalized xyxy boxes and ``events`` the detector's shot classes seen on the
    frame. Wider tests (any loose or raised ball, the ball above every player) kept 77-87% of
    the frames of labeled possessions against 72% and found no more shots (docs/performance.md).
    """
    if any(name in SHOT_CLASSES for name, _, _ in events):
        return True
    if ball is None:
        return False
    side, above, below = RIM_ZONE
    return any(x1 - side * (x2 - x1) <= ball.x <= x2 + side * (x2 - x1)
               and y1 - above * (x2 - x1) * aspect <= ball.y <= y2 + below * (x2 - x1) * aspect
               for x1, y1, x2, y2 in rims)


class Pace:
    """Which source frames the frame loop analyzes: every ``stride``-th while the ball is in
    play and for HOLD_S after, every ``idle_stride``-th otherwise.

    It also keeps, for each analyzed frame, the skipped image one 30 fps step before it
    (``before``). Net motion at the hoop is measured over that step (analyzer._net_flow), as
    the make/miss evidence was built on; over a longer step the motion reads larger.
    """

    def __init__(self, speed: Speed, fps: float, planned: Callable[[int], bool] | None = None):
        self.stride, self.idle_stride = speed.stride(fps), speed.idle_stride(fps)
        # Whether a frame is in a stretch of full rate planned ahead (lookahead.Ahead.planned).
        self.planned = planned or (lambda frame: False)
        self.planned_frames = 0
        self.step = Speed().stride(fps)
        self.adaptive = self.idle_stride != self.stride
        # Whether it has anything to do: frames to choose, or skipped images to keep.
        self.active = self.adaptive or self.stride != self.step
        self.hold = round(HOLD_S * fps)
        self.until = -1
        self.extra_frames = 0
        self.before: dict[int, object] = {}
        self._skipped: dict[int, object] = {}

    def keep(self, frame: int, image=None) -> bool:
        planned = self.planned(frame)
        if frame % self.idle_stride and (frame % self.stride or (frame > self.until and not planned)):
            self._skipped = {n: kept for n, kept in self._skipped.items() if n > frame - self.step}
            self._skipped[frame] = image
            return False
        self.extra_frames += frame % self.idle_stride != 0
        self.planned_frames += planned and frame % self.idle_stride != 0
        if frame - self.step in self._skipped:
            self.before[frame] = self._skipped[frame - self.step]
        self._skipped = {}
        return True

    def observe(self, frame: int, ball, rims, events, aspect: float) -> None:
        if self.adaptive and in_play(ball, rims, events, aspect):
            self.until = frame + self.hold

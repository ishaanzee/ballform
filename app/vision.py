"""Multi-person detection for wide court views; all outputs use full-frame coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import time
from types import SimpleNamespace

import cv2
import numpy as np

from app import trace
from app.models import Detection, PoseFrame
from app.basketball import (BasketballDetector, BALL_CLASSES, PLAYER_CLASSES, POSSESSION_CLASS, REFEREE_CLASS,
                            SHOT_EVENT_CLASSES)
from app import pose as pose_settings
from app.camera_motion import FLASH_RISE
from app import native_crops
from app.rim import rim_candidates
from app.speed import Speed

# COCO-17 -> the MediaPipe indices used by the existing drawing/scoring code.
COCO_TO_MP = {0: 0, 5: 11, 6: 12, 7: 13, 8: 14, 9: 15, 10: 16,
              11: 23, 12: 24, 13: 25, 14: 26, 15: 27, 16: 28}
NAMES = {0: "nose", 11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow",
         14: "right_elbow", 15: "left_wrist", 16: "right_wrist", 23: "left_hip",
         24: "right_hip", 25: "left_knee", 26: "right_knee", 27: "left_ankle", 28: "right_ankle"}
CAMERAS = {"moving", "elevated", "courtside"}
# A playing-area polygon is fixed in image coordinates, so it only describes the
# court for cameras that do not pan. Broadcast views rely on the detector's
# player/referee classes instead.
COURT_PROFILES = {"elevated", "courtside"}
# The side of the detector crop read at its own resolution where a lost ball should be
# ("near" side ball crops): 448 px found 96.6% of validation balls against 96.8% for the
# full frame and both side crops, at a quarter of their time.
NEAR_BALL_CROP = 448
# Pose views cut from the frame's own detections, which can start before the frame's turn.
PLAYER_VIEWS = {"players", "players+ball"}
# Feet may be this fraction of the person's height outside the polygon (about a
# body width), so a player standing on the line is not dropped.
COURT_MARGIN = .25
# A full-frame ball this confident ends the search: no side crops or native crops for the ball.
FOUND_BALL_CONF = .65


CAMERA_ERROR = ("Camera must be moving, elevated or courtside. The auto and broadcast profiles were removed: "
                "use moving (with a marked rim) for broadcast footage.")


def camera_profile(camera: str) -> str:
    if camera not in CAMERAS:
        raise ValueError(CAMERA_ERROR)
    return camera


def validate_court(points):
    if points is None:
        return None
    polygon = np.asarray(points, dtype=np.float32)
    if (polygon.ndim != 2 or polygon.shape[1] != 2 or not 3 <= len(polygon) <= 8
            or not np.isfinite(polygon).all() or (polygon < 0).any() or (polygon > 1).any()
            or abs(cv2.contourArea(polygon)) < .01 or not cv2.isContourConvex(polygon)):
        raise ValueError("Court must be 3–8 normalized [x,y] points around a convex playing area.")
    return polygon.tolist()


def regions(width: int, height: int, tiled: bool):
    """Full view plus two overlapping crops."""
    yield (0, 0, width, height)
    if tiled and width >= 960:
        crop_width = round(width * .60)
        yield (0, 0, crop_width, height)
        yield (width - crop_width, 0, width, height)


def players_region(objects, width: int, height: int):
    """One pose crop holding every player the detector boxed: ((x1, y1, x2, y2), size) or None.

    The crop has the shape of one of the two pose exports (16:9 read at 1280, 16:15 read at
    960), whichever shows the players larger, so it runs on Core ML like the fixed views. None
    when the frame is not 16:9 (the exports fit no crop of it) or no player is boxed.
    """
    if pose_settings.letterbox_shape(height, width, 1280) != pose_settings.EXPORT_SHAPES[1280]:
        return None
    boxes = [box for cls, conf, box in objects if cls in PLAYER_CLASSES and conf >= .4]
    if not boxes:
        return None
    # Room for raised arms and the ball above a shooter, and for limbs outside a tight box.
    x1 = min(b[0] for b in boxes) * width - .04 * width
    x2 = max(b[2] for b in boxes) * width + .04 * width
    y1 = min(b[1] for b in boxes) * height - .08 * height
    y2 = max(b[3] for b in boxes) * height + .03 * height
    x1, y1, x2, y2 = max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)
    best = None
    for across, down, size, least in ((16, 9, 1280, 864), (16, 15, 960, 640)):
        # Whole multiples of 16 px wide, so the height is whole and the letterbox is the export's.
        crop_w = max(least, int(np.ceil(max(x2 - x1, (y2 - y1) * across / down) / 16)) * 16)
        crop_w = min(crop_w, width // 16 * 16, height * across // down // 16 * 16)
        crop_h = crop_w * down // across
        if crop_w < x2 - x1 - 1 or crop_h < y2 - y1 - 1:
            continue
        if pose_settings.letterbox_shape(crop_h, crop_w, size) != pose_settings.EXPORT_SHAPES[size]:
            continue
        zoom = size / crop_w
        if best is None or zoom > best[0]:
            left = int(round(min(max((x1 + x2 - crop_w) / 2, 0), width - crop_w)))
            top = int(round(min(max((y1 + y2 - crop_h) / 2, 0), height - crop_h)))
            best = (zoom, (left, top, left + crop_w, top + crop_h), size)
    return best and (best[1], best[2])


def ball_region(objects, width: int, height: int):
    """A source-resolution pose crop where the ball is: ((x1, y1, x2, y2), 640) or None.

    640 x 600 source pixels read at that size, around the surest ball the detector boxed
    (else its surest player-in-possession box), placed so the ball is a third of the way
    down: the shooter's arms and body are below it. None when neither is boxed, the frame
    is smaller than the crop, or no boxed player reaches into it.
    """
    crop_w, crop_h = 640, 600
    if width < crop_w or height < crop_h:
        return None
    balls = [(conf, box) for cls, conf, box in objects if cls in BALL_CLASSES and conf >= .3]
    if balls:
        box = max(balls)[1]
        cx, top = (box[0] + box[2]) / 2 * width, (box[1] + box[3]) / 2 * height - crop_h / 3
    else:
        holders = [(conf, box) for cls, conf, box in objects if cls == POSSESSION_CLASS and conf >= .3]
        if not holders:
            return None
        box = max(holders)[1]
        cx, top = (box[0] + box[2]) / 2 * width, (box[1] + box[3]) / 2 * height - crop_h / 2
    left = int(round(min(max(cx - crop_w / 2, 0), width - crop_w)))
    top = int(round(min(max(top, 0), height - crop_h)))
    region = (left, top, left + crop_w, top + crop_h)
    reach = (left / width, top / height, (left + crop_w) / width, (top + crop_h) / height)
    if not any(cls in PLAYER_CLASSES and conf >= .4 and iou(box, reach) > 0 for cls, conf, box in objects):
        return None
    return region, 640


def iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / max(union, 1e-9)


@dataclass
class Person:
    box: tuple[float, float, float, float]
    confidence: float
    landmarks: dict


def _float32_boxes(boxes) -> np.ndarray | None:
    """The boxes as an (n, 4) float32 array when every coordinate is a finite numpy float32,
    as the pose backends' boxes are; None otherwise."""
    if not boxes or not all(type(value) is np.float32 for box in boxes for value in box):
        return None
    array = np.array(boxes, dtype=np.float32)
    return array if np.isfinite(array).all() else None


def _iou_float32(boxes: np.ndarray) -> np.ndarray:
    """iou(boxes[i], boxes[j]) for every pair, with iou()'s own float32 operations in its
    order, so each value is the one iou() returns for those two boxes."""
    zero = np.float32(0)
    ax1, ay1, ax2, ay2 = (boxes[:, k, None] for k in range(4))
    bx1, by1, bx2, by2 = (boxes[None, :, k] for k in range(4))
    intersection = (np.maximum(zero, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
                    * np.maximum(zero, np.minimum(ay2, by2) - np.maximum(ay1, by1)))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / np.maximum(union, np.float32(1e-9))


def merge_people(candidates: list[Person]) -> list[Person]:
    """The most confident pose of each person: a candidate is dropped when its box overlaps
    (IoU over .55) one already kept."""
    ordered = sorted(candidates, key=lambda p: p.confidence, reverse=True)
    boxes = _float32_boxes([person.box for person in ordered])
    if boxes is None:
        kept = []
        for candidate in ordered:
            if not any(iou(candidate.box, old.box) > .55 for old in kept):
                kept.append(candidate)
        return kept
    # Three views give around a hundred candidates a frame, and this runs between one frame's
    # poses and the start of the next frame's: all pairs at once instead of one by one.
    overlapping = _iou_float32(boxes) > .55
    dropped = np.zeros(len(ordered), dtype=bool)
    kept = []
    for index, candidate in enumerate(ordered):
        if not dropped[index]:
            kept.append(candidate)
            dropped |= overlapping[:, index]
    return kept


# Box sides shorter than this (of the frame) leave _could_overlap's margin to chance.
MIN_SIDE = 1e-4


def _could_overlap(first, second, weights, least: float) -> np.ndarray | None:
    """Whether iou(first[i], second[j]) * weights[j] could reach ``least``, per pair, or None
    when that cannot be said cheaply (no boxes, or a degenerate one).

    Computed in float64 with a factor of two in hand, so no pair that reaches ``least`` by
    iou()'s arithmetic is ruled out: the callers still compute iou() itself for the pairs
    left, and a typical frame has ten players' poses against ten boxes with ten true pairs.
    """
    if not len(first) or not len(second):
        return None
    a, b = np.array(first, dtype=np.float64), np.array(second, dtype=np.float64)
    weights = np.array(weights, dtype=np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(weights).all()):
        return None
    if min((a[:, 2:] - a[:, :2]).min(), (b[:, 2:] - b[:, :2]).min()) < MIN_SIDE:
        return None
    width = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    height = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    intersection = np.maximum(0., width) * np.maximum(0., height)
    union = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None] - intersection
    return intersection / union * weights[None] >= least / 2


def map_keypoints(keypoints, region, width, height):
    x, y, _, _ = region
    return {mp_index: ((float(keypoints[index][0]) + x) / width,
                       (float(keypoints[index][1]) + y) / height,
                       float(keypoints[index][2]))
            for index, mp_index in COCO_TO_MP.items()}


def on_court(person: Person, court, width: int = 1, height: int = 1) -> bool:
    if court is None:
        return True
    ankles = [person.landmarks[i] for i in (27, 28) if person.landmarks[i][2] >= .4]
    # Either foot can be on court when the other is over the sideline or airborne.
    feet = [(p[0], p[1]) for p in ankles] or [((person.box[0] + person.box[2]) / 2, person.box[3])]
    scale = np.asarray((width, height), dtype=np.float32)
    polygon = np.asarray(court, dtype=np.float32) * scale
    margin = COURT_MARGIN * (person.box[3] - person.box[1]) * height
    return any(cv2.pointPolygonTest(polygon, (float(x * width), float(y * height)), True) >= -margin
               for x, y in feet)


class CourtVision:
    def __init__(self, pose_model, ball_model, device: str, profile: str, court=None, speed: Speed | None = None):
        self.pose_model, self.ball_model = pose_model, ball_model
        self.device, self.profile, self.court = device, profile, court
        # The levers that trade accuracy for time (app/speed.py); the default trades nothing.
        self.speed = speed or Speed()
        # Every game profile uses the overlapping side crops: on a courtside camera the ball
        # near a far hoop is too small for the full view alone (fixed-camera eval, 2026-10-23:
        # the crops alone took courtside shots found from 6 to 10 of 18). Ball crops without the
        # side-crop pose were no faster, since the pose passes overlap the crops.
        self.tiled = True
        # Fixed cameras also look at source-resolution crops around a steady hoop and the
        # ball's predicted position (app/native_crops.py). A panning camera has neither a
        # steady hoop nor, at broadcast ball sizes, the need.
        self.hoops = native_crops.HoopMemory() if profile in COURT_PROFILES and self.speed.native_crops else None
        self.native_crop_frames = 0
        self.native_crops = 0
        self.native_ball_selected_frames = 0
        self.native_rim_frames = 0
        # Last detect(): (x1, y1, x2, y2, objects) per detector pass in source pixels, and each
        # pass's kind (native_crops.FULL, SIDE_LEFT, SIDE_RIGHT, HOOP, BALL).
        self.ball_regions: list[tuple] = []
        self.ball_region_kinds: list[int] = []
        self.imgsz = 1280
        # Analyzed frames in a row without a confident full-frame ball, and the pose passes
        # the "auto" views added for players the full view missed.
        self.ball_missing_run = 0
        self.one_side_turn = 0
        self.near_ball_crop_frames = 0
        self.auto_side_pose_images = 0
        # Frames whose pose ran on one crop fitted to the players ("players" views), and the
        # sum of those crops' scale (model pixels per source pixel).
        self.player_view_frames = 0
        self.player_view_zoom = 0.
        self.ball_view_frames = 0
        self.raw_people = 0
        self.timing_seconds = {"total": 0.0, "pose": 0.0, "ball": 0.0, "pose_wait": 0.0}
        self.pose_predict_calls = 0
        self.pose_images = 0
        self.ball_crop_overlap_frames = 0
        self.side_crop_waits: dict[int, float] = {}
        self.side_crop_ball_candidates: dict[int, int] = {}
        self.side_crop_ball_selected: dict[int, bool] = {}
        self._ball_executor = None
        self._pose_executor = None
        # One worker each: the full view and the side crops on the Neural Engine, and the
        # side crop that goes to the GPU (_start_pose).
        self._pose_workers: dict[str, ThreadPoolExecutor] = {}
        if self.speed.pose_views in PLAYER_VIEWS:
            # Made here: begin_pose() asks for them from another thread.
            self._pose_worker("full"), self._pose_worker("side"), self._pose_worker("ball")
        self.parallel_pose_frames = 0
        # Full-frame player-in-possession boxes for the last detect() call, and
        # detector players left without a kept pose (occluded, off-court or unposed).
        self.possession: list[tuple[float, tuple[float, float, float, float]]] = []
        self.unposed: list[tuple[float, tuple[float, float, float, float]]] = []
        self.rims: list[tuple[float, tuple[float, float, float, float]]] = []
        # Full-frame shot-context boxes (ball-in-basket, jump-shot, layup-dunk, shot-block).
        self.events: list[tuple[str, float, tuple[float, float, float, float]]] = []

    def close(self):
        for executor in (self._ball_executor, self._pose_executor, *self._pose_workers.values()):
            if executor is not None:
                executor.shutdown(wait=True)
        self._ball_executor = self._pose_executor = None
        self._pose_workers = {}

    def _rims_from_hoop_crops(self, width, height):
        """Add the hoop crops' rim boxes for hoops the full frame did not box."""
        found = []
        for (*region, objects), kind in zip(self.ball_regions, self.ball_region_kinds):
            if kind == native_crops.HOOP:
                found += [(conf, native_crops.to_frame(box, region, width, height))
                          for conf, box in rim_candidates(objects)]
        added = False
        for conf, box in sorted(found, reverse=True):
            if not any(native_crops.same_hoop(box, other) for _, other in self.rims):
                self.rims.append((conf, box))
                added = True
        self.native_rim_frames += added

    def _one_side(self, side_regions, rims, width, previous_ball, prior_ball, frame_no, time_s):
        """The one side crop to read for a ball the full frame missed.

        The crop the ball's predicted position is deepest inside while the ball was seen in
        the last 0.3 s; otherwise the crop holding the surest hoop the full frame boxed (a
        shot ends there); otherwise the two crops take turns.
        """
        self.one_side_turn += 1
        prediction = native_crops.predicted_ball(previous_ball, prior_ball, frame_no, time_s)
        x = prediction[0] if prediction is not None else None
        if x is None and rims:
            box = max(rims)[1]
            x = (box[0] + box[2]) / 2
        if x is None:
            return side_regions[self.one_side_turn % 2]
        return max(side_regions, key=lambda r: min(x * width - r[0], r[2] - x * width))

    def _detect_basketball_objects(self, frame):
        started = time.perf_counter()
        try:
            return self.ball_model.detect(frame)
        finally:
            self.timing_seconds["ball"] += time.perf_counter() - started

    def _detect_basketball_batch(self, frames, size=None):
        started = time.perf_counter()
        try:
            batch = getattr(self.ball_model, "detect_batch", None)
            if batch and size:
                return batch(frames, size=size)
            return batch(frames) if batch else [self.ball_model.detect(frame) for frame in frames]
        finally:
            self.timing_seconds["ball"] += time.perf_counter() - started

    def _timed_pose(self, crop, size, side=False):
        started = time.perf_counter()
        return self.pose_model.infer(crop, size, side=side), time.perf_counter() - started

    def _side_views_needed(self, full_pose, objects, side_regions, width, height):
        """The side crops holding a detector player box the full view gave no pose ("auto" views)."""
        people = [] if full_pose is None else [
            Person((box[0] / width, box[1] / height, box[2] / width, box[3] / height), float(confidence), {})
            for box, confidence, _ in zip(*full_pose)]
        needed = []
        for _, (x1, _, x2, _) in unposed_players(objects, people):
            centre = (x1 + x2) / 2 * width
            # The crop the player stands deepest inside, away from its cut edge.
            region = max(side_regions, key=lambda r: min(centre - r[0], r[2] - centre))
            if region not in needed:
                needed.append(region)
        return sorted(needed)

    def _pose_passes(self, crops, gpu_busy=False, sizes=None):
        """Pose for the full view and any side crops, in region order.

        When the pose model has a second compute unit for side crops and that
        GPU is not already running this frame's side ball crops, the last side
        crop runs there while the Neural Engine takes the full view and the
        other crop. Both side crops on the GPU, or any on frames with side ball
        crops, made the GPU the bottleneck because the ball detector uses it too.
        """
        sizes = sizes or [self.imgsz] + [960] * (len(crops) - 1)
        if (len(crops) > 1 and not gpu_busy and getattr(self.pose_model, "parallel_sides", False)
                and self.pose_model.exported(crops[0], sizes[0])):
            if self._pose_executor is None:
                self._pose_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ballform-ane-pose")
            main = self._pose_executor.submit(
                lambda: [self._timed_pose(crop, size) for crop, size in zip(crops[:-1], sizes[:-1])])
            last = self._timed_pose(crops[-1], sizes[-1], side=True)
            results = [*main.result(), last]
            self.parallel_pose_frames += 1
        else:
            results = [self._timed_pose(crop, size) for crop, size in zip(crops, sizes)]
        self.timing_seconds["pose"] += sum(seconds for _, seconds in results)
        self.pose_predict_calls += len(results)
        self.pose_images += len(results)
        return [data for data, _ in results]

    def _pose_exported(self, crops, sizes) -> bool:
        """Whether every crop runs on the Core ML exports (not PyTorch pose)."""
        exported = getattr(self.pose_model, "exported", None)
        return exported is not None and all(exported(crop, size) for crop, size in zip(crops, sizes))

    def _pose_worker(self, name):
        if name not in self._pose_workers:
            self._pose_workers[name] = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"ballform-pose-{name}")
        return self._pose_workers[name]

    def _start_pose(self, crops, gpu_busy=False, sizes=None):
        """Begin the pose passes of one frame; the returned call waits for them and gives
        what _pose_passes does.

        Each pass runs on the compute unit _pose_passes gives it, so the results are the
        same; only the threads differ. The full view and the side crops have a Neural Engine
        worker each (a pass also spends a few ms on the CPU either side of the Neural Engine,
        which the two workers overlap: 45 ms a frame against 57-63 ms with one, measured with
        the detector and the GPU crop running), and the side crop for the GPU has its own.
        Frames the exports do not fit (PyTorch pose) run in _pose_passes when the results are
        asked for, on the asking thread as before.
        """
        sizes = sizes or [self.imgsz] + [960] * (len(crops) - 1)
        if not self._pose_exported(crops, sizes):
            return lambda: self._pose_passes(crops, gpu_busy, sizes)
        on_gpu = len(crops) > 1 and not gpu_busy and getattr(self.pose_model, "parallel_sides", False)
        # One worker per export size, so a session is never asked for two passes at once.
        futures = [self._pose_worker("full" if size == self.imgsz else "side").submit(self._timed_pose, crop, size)
                   for crop, size in zip(crops[:-1] if on_gpu else crops, sizes)]
        if on_gpu:
            futures.append(self._pose_worker("gpu").submit(self._timed_pose, crops[-1], sizes[-1], True))

        return self._collect_pose(futures, on_gpu)

    def _collect_pose(self, futures, on_gpu=False):
        """A call that waits for pose passes begun on the workers and gives their results."""
        def results():
            done = [future.result() for future in futures]
            self.parallel_pose_frames += on_gpu
            self.timing_seconds["pose"] += sum(seconds for _, seconds in done)
            self.pose_predict_calls += len(done)
            self.pose_images += len(done)
            return [data for data, _ in done]
        return results

    def begin_pose(self, frame, objects):
        """Start a frame's pose pass as soon as its detector objects are known, ahead of start().

        Only the "players" views can: their crop depends on the frame's own detections and on
        nothing the frames before it showed. Called on the detector's read-ahead thread;
        returns (region, size, future) for start(), or None when start() should choose.
        """
        if self.speed.pose_views not in PLAYER_VIEWS or objects is None:
            return None
        if self.profile == "moving" and not any(cls in PLAYER_CLASSES and conf >= .4 for cls, conf, _ in objects):
            return None  # start() skips this frame
        height, width = frame.shape[:2]
        fitted = players_region(objects, width, height)
        if fitted is None:
            return None
        views = [fitted]
        if self.speed.pose_views == "players+ball":
            near_ball = ball_region(objects, width, height)
            if near_ball is not None:
                views.append(near_ball)
        crops = [frame[y1:y2, x1:x2] for (x1, y1, x2, y2), _ in views]
        if not self._pose_exported(crops, [size for _, size in views]):
            return None
        return [(region, size, self._pose_worker(self._worker_name(size)).submit(
                    trace.wrap(self._timed_pose, "pose", trace.frame()), crop, size))
                for (region, size), crop in zip(views, crops)]

    def _worker_name(self, size):
        """The worker thread (one per export, so a session never has two passes at once)."""
        return {self.imgsz: "full", 960: "side"}.get(size, "ball")

    def detect(self, frame, frame_no, time_s, previous_ball=None, prior_ball=None,
               prefetched_objects=None, rims=()):
        """Poses, their landmark maps and the chosen ball for one frame.

        ``rims`` are hoop boxes (normalized xyxy) already known for a fixed camera, such as
        the tile search's; native crops are cut around them as around the hoops seen here.
        """
        return self.finish(self.start(frame, frame_no, time_s, previous_ball, prior_ball,
                                      prefetched_objects=prefetched_objects, rims=rims))

    def start(self, frame, frame_no, time_s, previous_ball=None, prior_ball=None,
              prefetched_objects=None, rims=(), begun_pose=None):
        """Begin detect() for one frame: choose the detector crops and start them and the pose
        passes on their worker threads. finish() waits for them and returns what detect() does.

        The frame loop does the previous frame's CPU work (appearance, tracking) between the
        two, while the Neural Engine and the GPU are busy with this frame. Frames go through
        start() and finish() in order, and start() comes after the previous frame's finish():
        the crops chosen here depend on the ball and the hoops found there. The attributes
        describing "the last detect()" (rims, possession, ...) change in finish().
        """
        started = time.perf_counter()
        height, width = frame.shape[:2]
        basketball_objects = (prefetched_objects if prefetched_objects is not None
                              else self._detect_basketball_objects(frame)) if isinstance(self.ball_model, BasketballDetector) else None
        job = SimpleNamespace(
            frame_no=frame_no, time_s=time_s, previous_ball=previous_ball, prior_ball=prior_ball,
            width=width, height=height, objects=basketball_objects, skipped=False,
            possession=[(conf, box) for cls, conf, box in basketball_objects or []
                        if cls == POSSESSION_CLASS and conf >= .3],
            events=[(SHOT_EVENT_CLASSES[cls], conf, box) for cls, conf, box in basketball_objects or []
                    if cls in SHOT_EVENT_CLASSES and conf >= .3],
            rims=rim_candidates(basketball_objects))
        if (basketball_objects is not None and self.profile == "moving"
                and not any(cls in PLAYER_CLASSES and conf >= .4 for cls, conf, _ in basketball_objects)):
            job.skipped = True
            self.timing_seconds["total"] += time.perf_counter() - started
            return job
        ball_regions = [(0, 0, width, height, basketball_objects)] if basketball_objects is not None else []
        region_kinds = [native_crops.FULL] * len(ball_regions)
        ball_missing = basketball_objects is not None and not any(
            cls in BALL_CLASSES and conf >= FOUND_BALL_CONF for cls, conf, _ in basketball_objects)
        native_plan = []
        if self.hoops is not None and basketball_objects is not None:
            seen_rims = [box for _, box in job.rims]
            self.hoops.observe(seen_rims)
            native_plan = native_crops.plan(
                width, height, self.hoops.steady(rims), seen_rims, ball_missing, previous_ball,
                native_crops.predicted_ball(previous_ball, prior_ball, frame_no, time_s))
        self.ball_missing_run = self.ball_missing_run + 1 if ball_missing else 0
        after = self.speed.side_ball_after
        side_regions = (list(regions(width, height, True))[1:]
                        if self.tiled and ball_missing and after and self.ball_missing_run >= after else [])
        side_size = None
        if len(side_regions) == 2 and self.speed.side_ball_crops == "near":
            # A small crop read at its own resolution where the ball should be now; without a
            # fresh ball to predict from, one side crop as below.
            prediction = native_crops.predicted_ball(previous_ball, prior_ball, frame_no, time_s)
            if prediction is not None and getattr(self.ball_model, "backend", None) == "mlx":
                side_regions = [native_crops.window(*prediction, width, height, NEAR_BALL_CROP)]
                side_size = NEAR_BALL_CROP
                self.near_ball_crop_frames += 1
                native_plan = [entry for entry in native_plan if entry[0] != native_crops.BALL]
        if len(side_regions) == 2 and self.speed.side_ball_crops in {"one", "near"}:
            side_regions = [self._one_side(side_regions, job.rims, width, previous_ball, prior_ball, frame_no, time_s)]
        side_ball_future = None
        if side_regions or native_plan:
            if self._ball_executor is None:
                self._ball_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ballform-ball-crops")
            def detect_crops():
                found, kinds = [], []
                if side_regions:
                    crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in side_regions]
                    found = [(*region, objects) for region, objects
                             in zip(side_regions, self._detect_basketball_batch(crops, side_size))]
                    kinds = [native_crops.SIDE_LEFT if region[0] + region[2] < width else native_crops.SIDE_RIGHT
                             for region in side_regions]
                # A side crop that found the ball leaves only the crops wanted for the rim.
                ball_found = any(cls in BALL_CLASSES and conf >= FOUND_BALL_CONF
                                 for *_, objects in found for cls, conf, _ in objects)
                wanted = [(kind, region) for kind, region, for_rim in native_plan if for_rim or not ball_found]
                if wanted:
                    crops = [frame[y1:y2, x1:x2] for _, (x1, y1, x2, y2) in wanted]
                    found += [(*region, objects) for (_, region), objects
                              in zip(wanted, self._detect_basketball_batch(crops))]
                    kinds += [kind for kind, _ in wanted]
                return found, kinds
            side_ball_future = self._ball_executor.submit(trace.wrap(detect_crops, "side", frame_no))
            self.ball_crop_overlap_frames += bool(side_regions)
        all_regions = list(regions(width, height, self.tiled))
        views = self.speed.pose_views if len(all_regions) > 1 else "all"
        if views == "auto" and basketball_objects is None:
            views = "all"  # no detector boxes to say whom the full view missed
        pose_regions = {"all": all_regions, "sides": all_regions[1:]}.get(views, all_regions[:1])
        sizes = [self.imgsz if region == all_regions[0] else 960 for region in pose_regions]
        if views in PLAYER_VIEWS:
            # One crop around the players the detector boxed, in place of the three fixed views,
            # and with "players+ball" a source-resolution crop where the ball is.
            if begun_pose is not None:
                fitted = [entry[:2] for entry in begun_pose]
            else:
                fitted = players_region(basketball_objects, width, height) if basketball_objects is not None else None
                fitted = fitted and [fitted]
                near_ball = (ball_region(basketball_objects, width, height)
                             if fitted and views == "players+ball" else None)
                if near_ball is not None:
                    fitted.append(near_ball)
            if not fitted:
                views, pose_regions = "all", all_regions
                sizes = [self.imgsz] + [960] * (len(all_regions) - 1)
            else:
                pose_regions, sizes = [region for region, _ in fitted], [size for _, size in fitted]
                self.player_view_frames += 1
                self.player_view_zoom += sizes[0] / (pose_regions[0][2] - pose_regions[0][0])
                self.ball_view_frames += len(fitted) > 1
        crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in pose_regions]
        gpu_busy = side_ball_future is not None
        if views in PLAYER_VIEWS and begun_pose is not None:
            job.pose = self._collect_pose([entry[2] for entry in begun_pose])
        elif views in PLAYER_VIEWS:
            job.pose = self._collect_pose([self._pose_worker(self._worker_name(size)).submit(
                                               trace.wrap(self._timed_pose, "pose", frame_no), crop, size)
                                           for crop, size in zip(crops, sizes)]
                                          ) if self._pose_exported(crops, sizes) else self._start_pose(crops, True, sizes)
        else:
            job.pose = self._start_pose(crops, gpu_busy, sizes)
        job.frame, job.views, job.all_regions, job.gpu_busy = frame, views, all_regions, gpu_busy
        job.pose_regions, job.crops, job.sizes, job.side_regions, job.side_ball_future = (
            pose_regions, crops, sizes, side_regions, side_ball_future)
        job.ball_regions, job.region_kinds = ball_regions, region_kinds
        self.timing_seconds["total"] += time.perf_counter() - started
        return job

    def finish(self, job):
        """Wait for a frame begun with start() and return its poses, landmark maps and ball."""
        started = time.perf_counter()
        self.possession, self.events, self.rims = job.possession, job.events, job.rims
        self.unposed = []
        self.ball_regions, self.ball_region_kinds = [], []
        if job.skipped:
            self.raw_people = 0
            self.timing_seconds["total"] += time.perf_counter() - started
            return [], [], None
        frame, frame_no, time_s = job.frame, job.frame_no, job.time_s
        previous_ball, prior_ball = job.previous_ball, job.prior_ball
        width, height, basketball_objects = job.width, job.height, job.objects
        views, all_regions, sizes = job.views, job.all_regions, job.sizes
        pose_regions, crops, side_regions, side_ball_future = (
            job.pose_regions, job.crops, job.side_regions, job.side_ball_future)
        ball_regions, region_kinds = job.ball_regions, job.region_kinds
        candidates, balls = [], []
        # Below POSE_CONF a pose is kept only where a detector player box will vouch for it
        # (players_only, broadcast footage): the shooter going up at the rim, airborne or half
        # hidden behind a defender, is often 0.1-0.3. Without that check it needs POSE_CONF.
        vouched = basketball_objects is not None and self.profile == "moving"
        wait_started = time.perf_counter()
        pose_results = job.pose()
        trace.mark("finish.pose_ready", frame_no)
        if views == "auto":
            extra = self._side_views_needed(pose_results[0], basketball_objects, all_regions[1:], width, height)
            if extra:
                pose_regions = pose_regions + extra
                crops += [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in extra]
                sizes += [960] * len(extra)
                pose_results += self._start_pose(crops[1:], job.gpu_busy, sizes[1:])()
                self.auto_side_pose_images += len(extra)
        self.timing_seconds["pose_wait"] += time.perf_counter() - wait_started
        for region, crop, size, pose_data in zip(pose_regions, crops, sizes, pose_results):
            x1, y1, x2, y2 = region
            index = int(region != all_regions[0])  # 0 the full view, 1 a side crop
            if pose_data is not None:
                for box, confidence, keypoints in zip(*pose_data):
                    if keypoints.shape != (17, 3):
                        raise ValueError("Game pose model must use COCO's 17 keypoints with confidence.")
                    if confidence <= pose_settings.POSE_CONF and not vouched:
                        continue
                    mapped = map_keypoints(keypoints, region, width, height)
                    normalized_box = ((box[0] + x1) / width, (box[1] + y1) / height,
                                      (box[2] + x1) / width, (box[3] + y1) / height)
                    # Reject crop-edge fragments; overlapping/full passes cover those people.
                    if index and ((x1 > 0 and box[0] < 4) or (x2 < width and box[2] > x2 - x1 - 4)):
                        continue
                    # The crop at the ball is short as well: a body it cuts off below or above
                    # is left to the players' crop.
                    if size == 640 and ((y1 > 0 and box[1] < 4) or (y2 < height and box[3] > y2 - y1 - 4)):
                        continue
                    candidates.append(Person(normalized_box, float(confidence), mapped))
            if basketball_objects is not None:
                continue
            ball_started = time.perf_counter()
            result = self.ball_model.predict(crop, imgsz=size, conf=.25, classes=[32],
                                             device=self.device, verbose=False)[0]
            ball_data = None if result.boxes is None else (result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy())
            self.timing_seconds["ball"] += time.perf_counter() - ball_started
            if ball_data is not None:
                for box, confidence in zip(*ball_data):
                    bx1, by1, bx2, by2 = box
                    balls.append(Detection(frame_no, time_s, (bx1 + bx2 + 2*x1) / (2*width),
                                           (by1 + by2 + 2*y1) / (2*height), float(confidence),
                                           max(bx2-bx1, by2-by1) / (2*max(width, height))))
        if side_ball_future is not None:
            wait_started = time.perf_counter()
            side_ball_regions, side_kinds = side_ball_future.result()
            self.side_crop_waits[frame_no] = time.perf_counter() - wait_started
            trace.mark("finish.side_ready", frame_no)
            ball_regions.extend(side_ball_regions)
            region_kinds.extend(side_kinds)
        self.ball_regions, self.ball_region_kinds = ball_regions, region_kinds
        native_kinds = [kind for kind in region_kinds if kind in native_crops.NATIVE_KINDS]
        if native_kinds:
            self.native_crop_frames += 1
            self.native_crops += len(native_kinds)
            self._rims_from_hoop_crops(width, height)
        side_ball_ids = set()
        # Native-crop balls too faint to have ended the search: they may continue a track
        # but not start one (a head or a net fills more of a crop than of the frame).
        native_ball_ids, faint_native_ids = set(), set()
        for region_index, (x1, y1, x2, y2, objects) in enumerate(ball_regions):
            for category, confidence, box in objects:
                if category not in BALL_CLASSES:
                    continue
                bx1, by1, bx2, by2 = box
                candidate = Detection(frame_no, time_s, ((bx1+bx2)*(x2-x1)/2+x1)/width,
                                      ((by1+by2)*(y2-y1)/2+y1)/height, confidence,
                                      max((bx2-bx1)*(x2-x1), (by2-by1)*(y2-y1))/(2*max(width,height)))
                balls.append(candidate)
                if region_kinds[region_index] in native_crops.NATIVE_KINDS:
                    native_ball_ids.add(id(candidate))
                    if confidence < FOUND_BALL_CONF:
                        faint_native_ids.add(id(candidate))
                elif region_index > 0:
                    side_ball_ids.add(id(candidate))
        if side_regions:
            self.side_crop_ball_candidates[frame_no] = len(side_ball_ids)
        people = merge_people(candidates)
        self.raw_people = len(people)
        people = [p for p in people if on_court(p, self.court, width, height)]
        if basketball_objects is not None and self.profile == "moving":
            # The basketball-trained detector distinguishes on-court players from
            # officials/crowd. Pose alone cannot make that distinction.
            people = players_only(people, basketball_objects)
        poses, maps, kept = [], [], []
        for person in people:
            # Require a measurable torso, not a minimum percentage of the entire frame.
            body = [person.landmarks[i] for i in (11, 12, 23, 24)]
            if min(p[2] for p in body) < .5:
                continue
            shoulder = np.mean([(p[0]*width, p[1]*height) for p in body[:2]], axis=0)
            hip = np.mean([(p[0]*width, p[1]*height) for p in body[2:]], axis=0)
            if np.linalg.norm(shoulder-hip) < 10:
                continue
            poses.append(PoseFrame(frame_no, time_s, {NAMES[i]: p for i, p in person.landmarks.items()},
                                   box=tuple(float(v) for v in person.box)))
            maps.append(person.landmarks)
            kept.append(person)
        if basketball_objects is not None:
            self.unposed = unposed_players(basketball_objects, kept)
        if previous_ball and time_s - previous_ball.time_s < .3:
            predicted = (previous_ball.x, previous_ball.y)
            if prior_ball and previous_ball.frame - prior_ball.frame == frame_no - previous_ball.frame:
                predicted = (previous_ball.x + previous_ball.x - prior_ball.x,
                             previous_ball.y + previous_ball.y - prior_ball.y)
            velocity = np.hypot(previous_ball.x - (prior_ball.x if prior_ball else previous_ball.x),
                                 previous_ball.y - (prior_ball.y if prior_ball else previous_ball.y))
            allowed = max(.10, 2.5 * velocity + .06, 7.0 * previous_ball.radius)
            def cost(candidate):
                jump = np.hypot(candidate.x - predicted[0], candidate.y - predicted[1])
                if jump > allowed and candidate.confidence < max(.82, previous_ball.confidence + .08):
                    return -100.0
                return candidate.confidence - 3.0 * jump
            selected = max(balls, key=cost, default=None)
            ball = selected if selected is not None and cost(selected) > -50 else None
        else:
            ball = max((b for b in balls if id(b) not in faint_native_ids), key=lambda b: b.confidence, default=None)
        if side_regions:
            self.side_crop_ball_selected[frame_no] = ball is not None and id(ball) in side_ball_ids
        self.native_ball_selected_frames += ball is not None and id(ball) in native_ball_ids
        self.timing_seconds["total"] += time.perf_counter() - started
        return poses, maps, ball


def unposed_players(objects, people: list[Person]):
    """Detector player boxes left after one-to-one IoU matching with kept poses."""
    boxes = [(conf, box) for cls, conf, box in objects if cls in PLAYER_CLASSES and conf >= .4]
    # Pairs under .3 are never matched, so iou() is only worked out where it could reach that.
    could = _could_overlap([box for _, box in boxes], [person.box for person in people], [1.] * len(people), .3)
    pairs = sorted(((iou(box, person.box), b, p) for b, (_, box) in enumerate(boxes)
                    for p, person in enumerate(people) if could is None or could[b, p]), reverse=True)
    matched_boxes, matched_people = set(), set()
    for overlap, b, p in pairs:
        if overlap < .3:
            break
        if b not in matched_boxes and p not in matched_people:
            matched_boxes.add(b)
            matched_people.add(p)
    return [box for b, box in enumerate(boxes) if b not in matched_boxes]


def players_only(people: list[Person], objects) -> list[Person]:
    """People matched one-to-one to a detector player box.

    Each detector player/referee box vouches for at most one pose (highest
    IoU x confidence first), so a spectator or a duplicate pose overlapping a
    real player's box cannot borrow that player's box to pass the filter.
    Poses the pose model is sure of (above POSE_CONF) claim boxes first; a
    less certain pose only gets a box none of them took, so it can never push
    a confident player out.
    """
    roles = [(cls, conf, box) for cls, conf, box in objects
             if (cls in PLAYER_CLASSES or cls == REFEREE_CLASS) and conf >= .4]
    used_people, used_roles, kept = set(), set(), set()
    # Pairs scoring under .25 are never matched, so iou() is only worked out where the score
    # could reach that.
    could = _could_overlap([person.box for person in people], [box for _, _, box in roles],
                           [conf for _, conf, _ in roles], .25)
    for confident in (True, False):
        tier = [p for p, person in enumerate(people) if (person.confidence > pose_settings.POSE_CONF) == confident]
        pairs = sorted(((iou(people[p].box, box) * conf, p, r) for p in tier
                        for r, (_, conf, box) in enumerate(roles) if could is None or could[p, r]), reverse=True)
        for score, p, r in pairs:
            if score < .25:
                break
            if p in used_people or r in used_roles:
                continue
            used_people.add(p)
            used_roles.add(r)
            if roles[r][0] in PLAYER_CLASSES:
                kept.add(p)
    return [person for p, person in enumerate(people) if p in kept]


def scene_cut(previous, current) -> bool:
    if previous is None:
        return False
    old = cv2.resize(previous, (96, 54)).astype(np.float32)
    new = cv2.resize(current, (96, 54)).astype(np.float32)
    return float(np.mean(np.abs(old-new))) > 45.


# Sampled frames in a row that may be a photographer's flash. A flash brightens one video frame
# and leaves the scene as it was; at stride 2, flashes on alternate source frames show as two
# bright sampled frames in a row (d358: f124 and f126, not f125). No labeled clip had three.
MAX_FLASH_FRAMES = 2


class CutDetector:
    """Confirm a cut only if the new image persists past one sampled frame.

    A frame more than FLASH_RISE gray levels brighter than the last frame before it may be a
    photographer's flash, so it is held back. When the next frame shows the scene from before
    it again, it was a flash and is dropped: it is not tested as a cut, and that next frame is
    compared with the frame before the flash, never with the flash. On the labeled clips a
    flash differed from the frames either side of it by 42-48 gray levels, right at the cut
    threshold, so the frame after it, compared with the flash, read as a new image (86e9,
    6b6b, 01f0); two bright frames in a row were read as two cuts (d358). When the scene did
    not come back (a bright jersey passing the lens), or the brightness lasts longer than
    MAX_FLASH_FRAMES (a cut to a brighter image, confirmed MAX_FLASH_FRAMES sampled frames
    later than other cuts), the held frames are tested in order after all. A clip that opens on a
    flash has no frame before it, so the next frame starts the comparison instead.
    """

    def __init__(self):
        self.previous = None
        self.brightness = 0.  # mean gray level of `previous`
        self.observed = 0
        self.pending_frame = None
        self.reference = None
        self.held: list[tuple[int, np.ndarray, float]] = []
        self.found: list[int] = []

    def observe(self, frame: int, gray: np.ndarray) -> int | None:
        brightness = cv2.mean(gray)[0]  # 13x faster than gray.mean() on a 1080p frame
        self.observed += 1
        if self.previous is not None and brightness - self.brightness > FLASH_RISE:
            self.held.append((frame, gray, brightness))
            if len(self.held) > MAX_FLASH_FRAMES:
                self._replay_held()
        elif self.observed == 2 and self.brightness - brightness > FLASH_RISE:
            self.previous, self.brightness = gray, brightness
        else:
            if self.held and scene_cut(self.previous, gray):
                # The image before the brightening did not come back, so it was no flash.
                self._replay_held()
            self.held = []
            self._step(frame, gray, brightness)
        return self.found.pop(0) if self.found else None

    def _replay_held(self) -> None:
        held, self.held = self.held, []
        for args in held:
            self._step(*args)

    def _step(self, frame: int, gray: np.ndarray, brightness: float) -> None:
        if self.pending_frame is not None:
            # A one-frame glitch (or a flash too faint to hold back) differs from
            # its neighbors twice, but the image after it resembles the image before it.
            if scene_cut(self.reference, gray):
                self.found.append(self.pending_frame)
            self.pending_frame = None
            self.reference = None
        elif scene_cut(self.previous, gray):
            self.pending_frame = frame
            self.reference = self.previous
        self.previous, self.brightness = gray, brightness

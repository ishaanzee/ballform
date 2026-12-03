"""The overlapped frame loop: same results as one frame at a time, on other threads."""
import threading
import time

import cv2
import numpy as np
import pytest

import app.vision as vision_module
from app import reid
from app.analyzer import _FrameFeed, _ReadAhead, _timed
from app.models import PoseFrame
from app.tracking import BODY_NAMES, _visible, jersey_descriptor
from app.vision import CourtVision, Person, merge_people, players_only, unposed_players


def _reference_merge_people(candidates):
    kept = []
    for candidate in sorted(candidates, key=lambda p: p.confidence, reverse=True):
        if not any(vision_module.iou(candidate.box, old.box) > .55 for old in kept):
            kept.append(candidate)
    return kept


def _reference_unposed_players(objects, people):
    boxes = [(conf, box) for cls, conf, box in objects if cls in vision_module.PLAYER_CLASSES and conf >= .4]
    pairs = sorted(((vision_module.iou(box, person.box), b, p) for b, (_, box) in enumerate(boxes)
                    for p, person in enumerate(people)), reverse=True)
    matched_boxes, matched_people = set(), set()
    for overlap, b, p in pairs:
        if overlap < .3:
            break
        if b not in matched_boxes and p not in matched_people:
            matched_boxes.add(b)
            matched_people.add(p)
    return [box for b, box in enumerate(boxes) if b not in matched_boxes]


def _reference_players_only(people, objects):
    roles = [(cls, conf, box) for cls, conf, box in objects
             if (cls in vision_module.PLAYER_CLASSES or cls == vision_module.REFEREE_CLASS) and conf >= .4]
    used_people, used_roles, kept = set(), set(), set()
    for confident in (True, False):
        tier = [p for p, person in enumerate(people)
                if (person.confidence > vision_module.pose_settings.POSE_CONF) == confident]
        pairs = sorted(((vision_module.iou(people[p].box, box) * conf, p, r) for p in tier
                        for r, (_, conf, box) in enumerate(roles)), reverse=True)
        for score, p, r in pairs:
            if score < .25:
                break
            if p in used_people or r in used_roles:
                continue
            used_people.add(p)
            used_roles.add(r)
            if roles[r][0] in vision_module.PLAYER_CLASSES:
                kept.add(p)
    return [person for p, person in enumerate(people) if p in kept]


def _random_boxes(rng, count, as_float32):
    """Boxes in clusters, so many pairs overlap near the thresholds as crop duplicates do."""
    centres = rng.uniform(.1, .9, size=(max(1, count // 4), 2))
    boxes = []
    for _ in range(count):
        cx, cy = centres[rng.integers(len(centres))] + rng.normal(0, .012, 2)
        w, h = rng.uniform(.03, .08), rng.uniform(.08, .2)
        box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        boxes.append(tuple(np.float32(v) for v in box) if as_float32 else tuple(float(v) for v in box))
    return boxes


@pytest.mark.parametrize("as_float32", [True, False])
def test_merging_all_pairs_at_once_keeps_exactly_the_people_the_pairwise_rule_keeps(as_float32):
    rng = np.random.default_rng(7)
    for count in (0, 1, 2, 17, 60, 140):
        for _ in range(8):
            people = [Person(box, float(conf), {}) for box, conf
                      in zip(_random_boxes(rng, count, as_float32), rng.uniform(.1, .99, count).round(2))]
            merged = merge_people(people)
            reference = _reference_merge_people(people)
            assert len(merged) == len(reference) and all(a is b for a, b in zip(merged, reference))


def test_float32_overlaps_equal_the_scalar_iou_bit_for_bit():
    rng = np.random.default_rng(11)
    boxes = _random_boxes(rng, 80, True) + [tuple(np.float32(v) for v in (.5, .5, .5, .5)),
                                            tuple(np.float32(v) for v in (.2, .2, .1, .1))]
    matrix = vision_module._iou_float32(np.array(boxes, dtype=np.float32))
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes):
            expected = np.float32(vision_module.iou(a, b))
            assert matrix[i, j].tobytes() == expected.tobytes() or (matrix[i, j] == 0 and expected == 0)


def test_merge_uses_the_pairwise_rule_for_boxes_that_are_not_finite_float32():
    nan = np.float32("nan")
    odd = [Person((np.float32(.2), np.float32(.3), nan, np.float32(.6)), .9, {}),
           Person(tuple(np.float32(v) for v in (.2, .3, .3, .6)), .8, {}),
           Person(tuple(np.float32(v) for v in (.2, .3, .3, .6)), .7, {})]
    assert vision_module._float32_boxes([p.box for p in odd]) is None
    assert [p.confidence for p in merge_people(odd)] == [p.confidence for p in _reference_merge_people(odd)] == [.9, .8]


def test_player_box_matching_is_unchanged_by_skipping_pairs_that_cannot_match():
    rng = np.random.default_rng(3)
    skipped_some = False
    for trial in range(60):
        count = int(rng.integers(0, 14))
        people = [Person(box, float(conf), {}) for box, conf
                  in zip(_random_boxes(rng, count, True), rng.uniform(.1, .99, count))]
        # Detector boxes are Python floats near the poses' boxes, plus some elsewhere.
        objects = []
        for person in people:
            if rng.random() < .8:
                jitter = rng.normal(0, .01, 4)
                objects.append((int(rng.choice([4, 5, 9])), float(rng.uniform(.3, .99)),
                                tuple(float(v) + float(j) for v, j in zip(person.box, jitter))))
        objects += [(4, float(rng.uniform(.3, .99)), box) for box in _random_boxes(rng, int(rng.integers(0, 5)), False)]
        if trial % 10 == 9 and objects:  # a degenerate box turns the shortcut off, not the rule
            objects.append((4, .9, (.5, .5, .5, .5)))
        could = vision_module._could_overlap([p.box for p in people], [box for _, _, box in objects],
                                             [conf for _, conf, _ in objects], .25)
        skipped_some |= could is not None and not could.all()
        kept, reference = players_only(people, objects), _reference_players_only(people, objects)
        assert len(kept) == len(reference) and all(a is b for a, b in zip(kept, reference))
        assert unposed_players(objects, people) == _reference_unposed_players(objects, people)
    assert skipped_some


def test_no_pair_that_matches_is_ruled_out_before_its_overlap_is_computed():
    rng = np.random.default_rng(5)
    first, second = _random_boxes(rng, 120, True), _random_boxes(rng, 120, False)
    weights = [float(w) for w in rng.uniform(.4, 1., len(second))]
    could = vision_module._could_overlap(first, second, weights, .25)
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            if vision_module.iou(a, b) * weights[j] >= .25:
                assert could[i, j]
    assert not could.all()
    assert vision_module._could_overlap([], second, weights, .25) is None
    assert vision_module._could_overlap(first, [(.5, .5, .5, .6)], [1.], .25) is None


class _RecordingPose:
    """A Core ML-like pose stand-in recording which thread ran which pass."""
    parallel_sides = True

    def __init__(self):
        self.calls = []

    def exported(self, image, size):
        return True

    def infer(self, image, size, side=False):
        self.calls.append((int(image[0, 0, 0]), size, side, threading.current_thread().name.rsplit("_", 1)[0]))
        return None


def test_started_pose_passes_keep_their_compute_units_and_region_order():
    pose = _RecordingPose()
    vision = CourtVision(pose, None, "mps", "moving")
    crops = [np.full((4, 4, 3), index, dtype=np.uint8) for index in range(3)]
    try:
        wait = vision._start_pose(crops)
        assert wait() == [None] * 3
        # The full view and the left crop on the Neural Engine's two workers, the right crop on the GPU's.
        assert sorted(pose.calls) == [(0, 1280, False, "ballform-pose-full"), (1, 960, False, "ballform-pose-side"),
                                      (2, 960, True, "ballform-pose-gpu")]
        assert vision.parallel_pose_frames == 1 and vision.pose_images == 3
        pose.calls.clear()
        vision._start_pose(crops, gpu_busy=True)()
        # Side ball crops are using the GPU: both side crops stay on the Neural Engine, in order.
        assert sorted(pose.calls) == [(0, 1280, False, "ballform-pose-full"), (1, 960, False, "ballform-pose-side"),
                                      (2, 960, False, "ballform-pose-side")]
        assert [call[0] for call in pose.calls if call[3] == "ballform-pose-side"] == [1, 2]
        assert vision.parallel_pose_frames == 1
        pose.exported = lambda image, size: False  # PyTorch pose runs when asked for, on the asking thread
        pose.calls.clear()
        wait = vision._start_pose(crops)
        assert pose.calls == []
        wait()
        assert [call[:3] for call in pose.calls] == [(0, 1280, False), (1, 960, False), (2, 960, False)]
        assert {call[3] for call in pose.calls} == {threading.current_thread().name}
    finally:
        vision.close()


def test_a_frame_can_be_started_while_the_previous_frames_results_are_still_in_use(monkeypatch):
    class BallDetector:
        def detect(self, frame):
            raise AssertionError("prefetched")

    class Pose(_RecordingPose):
        def infer(self, image, size, side=False):
            super().infer(image, size, side)
            if image.shape[:2] != (600, 1000):
                return None
            points = np.zeros((1, 17, 3), dtype=np.float32)
            points[0, :, 2] = .9
            shift = int(image[0, 0, 0])  # the frame's fill value moves the player
            points[0, 5], points[0, 6] = (220 + shift, 200, .9), (260 + shift, 200, .9)
            points[0, 11], points[0, 12] = (220 + shift, 260, .9), (260 + shift, 260, .9)
            return (np.array([[200 + shift, 180, 280 + shift, 300]], dtype=np.float32),
                    np.array([.8], dtype=np.float32), points)

    monkeypatch.setattr(vision_module, "BasketballDetector", BallDetector)
    frames = [np.full((600, 1000, 3), value, dtype=np.uint8) for value in (0, 50)]
    objects = [[(4, .9, (.2, .3, .28, .5)), (1, .9, (.5, .5, .52, .52)), (10, .8, (.4, .1, .45, .12))],
               [(4, .9, (.25, .3, .33, .5)), (1, .9, (.6, .5, .62, .52)), (5, .7, (.25, .3, .33, .5))]]
    together = CourtVision(Pose(), BallDetector(), "mps", "moving")
    apart = CourtVision(Pose(), BallDetector(), "mps", "moving")
    try:
        expected = [together.detect(frame, n, n / 30, prefetched_objects=found)
                    for n, (frame, found) in enumerate(zip(frames, objects))]
        first = apart.start(frames[0], 0, 0., prefetched_objects=objects[0])
        assert apart.rims == []  # nothing is published until finish()
        result = [apart.finish(first)]
        second = apart.start(frames[1], 1, 1 / 30, prefetched_objects=objects[1])
        # The attributes still describe the first frame while the second runs.
        assert apart.rims == [(.8, (.4, .1, .45, .12))] and apart.possession == []
        result.append(apart.finish(second))
        assert apart.rims == [] and apart.possession == [(.7, (.25, .3, .33, .5))]
        assert result == expected and len(result[1][0]) == 1
    finally:
        together.close()
        apart.close()


class _Capture:
    def __init__(self, count, fail_at=None):
        self.index, self.count, self.fail_at = 0, count, fail_at

    def read(self):
        if self.index == self.fail_at:
            raise RuntimeError("decoder broke")
        if self.index == self.count:
            return False, None
        frame = np.full((4, 6, 3), self.index, dtype=np.uint8)
        self.index += 1
        return True, frame


def test_frame_feed_gives_sampled_frames_in_order_with_their_conversions_and_detections():
    from concurrent.futures import ThreadPoolExecutor

    class Detector:
        def detect(self, frame):
            return [int(frame[0, 0, 0]) * 10]

    waits = {}
    with ThreadPoolExecutor(max_workers=1) as executor:
        feed = _FrameFeed(_Capture(7), 2, Detector(), executor, waits, gray=True, lab=True)
        rows = list(feed)
        feed.close()
    assert [(number, int(frame[0, 0, 0]), objects) for number, frame, objects, *_ in rows] == [
        (0, 0, [0]), (2, 2, [20]), (4, 4, [40]), (6, 6, [60])]
    assert all(seconds >= 0 for _, _, _, seconds, _, _, _ in rows) and set(waits) == {0, 2, 4, 6}
    import cv2
    for _, frame, _, _, gray, lab, _ in rows:
        assert np.array_equal(gray, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        assert np.array_equal(lab, cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))


def test_frame_feed_without_a_detector_reads_only_a_few_frames_ahead():
    capture = _Capture(100)
    feed = _FrameFeed(capture, 1, ahead=2)
    frames = iter(feed)
    first = next(frames)
    assert first[0] == 0 and first[2:] == (None, 0.0, None, None, None)
    time.sleep(.1)
    assert capture.index <= 5  # the one taken, two queued, one in the reader's hand
    feed.close()
    assert not feed._thread.is_alive() and capture.index <= 6


def test_frame_feed_raises_a_decoding_error_in_the_thread_reading_it():
    feed = _FrameFeed(_Capture(10, fail_at=3), 1)
    with pytest.raises(RuntimeError, match="decoder broke"):
        list(feed)
    feed.close()


def test_waits_for_items_are_timed():
    seconds = {"frame_wait": 0.}

    def slow():
        for value in range(3):
            time.sleep(.01)
            yield value

    assert list(_timed(slow(), seconds, "frame_wait")) == [0, 1, 2]
    assert seconds["frame_wait"] >= .03


def test_read_ahead_gives_the_captures_frames_in_order_and_its_error():
    reader = _ReadAhead(_Capture(5), ahead=2)
    frames = []
    while True:
        ok, frame = reader.read()
        if not ok:
            break
        frames.append(int(frame[0, 0, 0]))
    assert frames == [0, 1, 2, 3, 4] and reader.read() == (False, None)
    reader.close()
    broken = _ReadAhead(_Capture(10, fail_at=2))
    assert broken.read()[0] and broken.read()[0]
    with pytest.raises(RuntimeError, match="decoder broke"):
        broken.read()
    broken.close()
    waiting = _ReadAhead(_Capture(100), ahead=2)
    time.sleep(.05)
    waiting.close()
    assert not waiting._thread.is_alive() and waiting.capture.index <= 4


def test_a_speed_setting_chooses_the_same_frames_from_a_capture_read_ahead():
    from app.analyzer import _sampled_frames

    def run(capture):
        seen, kept = [], []

        def keep(frame_no, image):
            # The choice depends on what has been processed so far, as speed.Pace's does.
            seen.append((frame_no, len(kept)))
            return frame_no % 3 == 0 or len(kept) % 2 == 1

        for frame_no, image, _, _ in _sampled_frames(capture, 1, keep=keep):
            kept.append(frame_no)
        return seen, kept

    reader = _ReadAhead(_Capture(40))
    try:
        assert run(reader) == run(_Capture(40))
    finally:
        reader.close()


def test_calibration_waits_for_every_fit_unless_early_stop_is_asked_for(monkeypatch):
    from app import court_detect

    class Fit:
        def __init__(self, ready_at, proposal):
            self.ready_at, self.proposal = ready_at, proposal

        def ready(self):
            return time.perf_counter() >= self.ready_at

        def get(self):
            return self.proposal

    def pick(proposals, width, height, standard="nba"):
        return {"court_landmarks": {"points": [], "frame": proposals[-1]["frame"]},
                "check": {"frames_agreeing": len(proposals), "frames_proposed": len(proposals)}}

    monkeypatch.setattr(court_detect, "pick_calibration", pick)

    def clip():
        calibration = object.__new__(court_detect.ClipCalibration)
        now = time.perf_counter()
        calibration.standard, calibration.started, calibration.size = "nba", now, (640, 360)
        calibration.frames, calibration.error, calibration.reader, calibration.pool = [0, 30, 60], None, None, None
        calibration.stopped = threading.Event()
        calibration.pending = {0: Fit(now, {"frame": 0}), 30: Fit(now, {"frame": 30}), 60: Fit(now + .4, {"frame": 60})}
        return calibration

    waited = clip().finish(wait_s=5)
    assert waited["court_landmarks"]["frame"] == 60 and waited["check"]["frames_unfinished"] == 0
    early = clip().finish(wait_s=5, early_stop=True)
    assert early["court_landmarks"]["frame"] == 30 and early["check"]["frames_unfinished"] == 1
    monkeypatch.setenv(court_detect.EARLY_STOP_ENV, "1")
    assert clip().finish(wait_s=5)["check"]["frames_unfinished"] == 1
    monkeypatch.delenv(court_detect.EARLY_STOP_ENV)
    late = clip().finish(wait_s=.1)   # the wait is still bounded
    assert late["check"]["frames_unfinished"] == 1


def _reference_strip(lab, a, b, start, end, half):
    """reid._strip as body_look called it once per strip."""
    height, width = lab.shape[:2]
    along = b - a
    length = float(np.linalg.norm(along))
    if length < 2:
        return None
    across = np.array([-along[1], along[0]]) / length
    steps = np.linspace(start, end, 9)[:, None]
    points = np.concatenate([a + steps * along + k * half * across for k in (-1, -.5, 0, .5, 1)])
    xs, ys = np.rint(points[:, 0]).astype(int), np.rint(points[:, 1]).astype(int)
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if inside.sum() < 20:
        return None
    return np.median(lab[ys[inside], xs[inside]].astype(float), axis=0) / 255.


def _reference_body_look(lab, pose):
    height, width = lab.shape[:2]
    at = {name: np.array([p[0] * width, p[1] * height]) for name, p in pose.landmarks.items()
          if p[2] >= reid.VISIBLE and all(np.isfinite(v) for v in p)}
    if any(name not in at for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")):
        return None
    torso = float(np.linalg.norm((at["left_shoulder"] + at["right_shoulder"]) / 2 - (at["left_hip"] + at["right_hip"]) / 2))
    if torso < reid.MIN_TORSO_PX:
        return None
    values = []
    for a, b, start, end, half in reid.REGIONS.values():
        colour = _reference_strip(lab, at[a], at[b], start, end, half * torso) if a in at and b in at else None
        values += [None] * 3 if colour is None else [round(float(v), 3) for v in colour]
    nose = pose.landmarks.get("nose")
    colour = None
    if nose is not None and nose[2] >= .3:
        centre, radius = np.array([nose[0] * width, nose[1] * height]), reid.HEAD_RADIUS * torso
        colour = _reference_strip(lab, centre - [radius, 0], centre + [radius, 0], 0, 1, radius)
    values += [None] * 3 if colour is None else [round(float(v), 3) for v in colour]
    return tuple(values)


def _reference_jersey_descriptor(frame, pose):
    """tracking.jersey_descriptor with every distance and mean written the long way."""
    points = [_visible(pose, name) for name in BODY_NAMES]
    if any(point is None for point in points):
        return None
    height, width = frame.shape[:2]
    ordered = (points[0], points[1], points[3], points[2])
    raw = np.asarray([(point[0] * width, point[1] * height) for point in ordered], dtype=np.float32)
    center = raw.mean(axis=0)
    polygon = np.rint(center + .90 * (raw - center)).astype(np.int32)
    if abs(float(cv2.contourArea(polygon))) < 20:
        return None
    x, y, w, h = cv2.boundingRect(polygon)
    x, y = max(0, x), max(0, y)
    w, h = min(w, width-x), min(h, height-y)
    if w < 2 or h < 2:
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, polygon - (x, y), 255)
    lab = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2LAB)
    pixels = lab[mask > 0]
    if len(pixels) < 20:
        return None
    values = pixels[::max(1, len(pixels)//512)].astype(float)
    centers = [values.mean(axis=0)]
    for _ in range(2):
        distances = np.min(np.linalg.norm(values[:, None] - np.asarray(centers), axis=2), axis=1)
        centers.append(values[int(np.argmax(distances))])
    centers = np.asarray(centers)
    for _ in range(6):
        labels = np.argmin(np.linalg.norm(values[:, None] - centers, axis=2), axis=1)
        for k in range(3):
            if np.any(labels == k):
                centers[k] = values[labels == k].mean(axis=0)
    dominant = int(np.argmax(np.bincount(labels, minlength=3)))
    counts = np.bincount(labels, minlength=3) / len(labels)
    chroma = np.linalg.norm(centers[:, 1:] - 128, axis=1)
    fabric = [k for k in range(3) if counts[k] >= .20 and chroma[k] > 40]
    if fabric:
        dominant = max(fabric, key=lambda k: counts[k])
    median = np.median(values[labels == dominant], axis=0) / 255.
    return tuple(float(value) for value in median)


def _scene(rng, width=640, height=360):
    """A noisy picture with flat patches, and poses of many sizes, some partly outside it."""
    image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    for _ in range(25):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        image[y:y + int(rng.integers(10, 120)), x:x + int(rng.integers(10, 120))] = rng.integers(0, 256, 3)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    names = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
             "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
    offsets = np.array([(0, -1.4), (-.35, -1), (.35, -1), (-.6, -.5), (.6, -.5), (-.7, 0), (.7, 0),
                        (-.3, 0), (.3, 0), (-.3, .9), (.3, .9), (-.3, 1.8), (.3, 1.8)])
    poses = []
    for index in range(40):
        scale = rng.uniform(4, 90)
        centre = np.array([rng.uniform(-.05, 1.05) * width, rng.uniform(-.05, 1.05) * height])
        points = centre + scale * (offsets + rng.normal(0, .12, offsets.shape))
        visibility = rng.choice([.2, .45, .6, .95], len(names), p=[.08, .07, .15, .7])
        marks = {name: (float(x / width), float(y / height), float(v))
                 for name, (x, y), v in zip(names, points, visibility) if rng.random() > .04}
        poses.append(PoseFrame(index, 0., marks))
    return image, poses


def test_looks_sampled_for_a_whole_frame_equal_the_strip_by_strip_medians():
    rng = np.random.default_rng(21)
    seen = 0
    for _ in range(4):
        image, poses = _scene(rng)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        looks = reid.body_looks(lab, poses)
        assert looks == [_reference_body_look(lab, pose) for pose in poses]
        assert [reid.body_look(lab, pose) for pose in poses] == looks
        seen += sum(value is not None for look in looks if look for value in look)
    assert seen > 1000  # colours were compared, not only missing regions
    assert reid.body_looks(lab, []) == []
    # A torso whose only limb has no length (knee on the hip): nothing to sample, nothing breaks.
    marks = {"left_shoulder": (.4, .2, .9), "right_shoulder": (.6, .2, .9), "left_hip": (.4, .6, .9),
             "right_hip": (.6, .6, .9), "left_knee": (.4, .6, .9)}
    stub = PoseFrame(0, 0., marks)
    assert reid.body_looks(lab, [stub]) == [_reference_body_look(lab, stub)] == [(None,) * reid.LOOK_SIZE]


def test_jersey_colour_equals_the_long_hand_grouping_and_reads_the_converted_frame():
    rng = np.random.default_rng(22)
    seen = 0
    for _ in range(4):
        image, poses = _scene(rng)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        reference = [_reference_jersey_descriptor(image, pose) for pose in poses]
        assert [jersey_descriptor(image, pose) for pose in poses] == reference
        assert [jersey_descriptor(image, pose, lab) for pose in poses] == reference
        seen += sum(value is not None for value in reference)
    assert seen > 40


def test_started_frames_follow_the_speed_settings_pose_views(monkeypatch):
    from app.speed import Speed

    class BallDetector:
        def detect(self, frame):
            raise AssertionError("prefetched")

    monkeypatch.setattr(vision_module, "BasketballDetector", BallDetector)
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    objects = [(4, .9, (.1, .3, .2, .7)), (1, .9, (.5, .5, .52, .52))]

    def passes(views):
        pose = _RecordingPose()
        vision = CourtVision(pose, BallDetector(), "mps", "moving", speed=Speed(pose_views=views))
        try:
            job = vision.start(frame, 0, 0., prefetched_objects=objects)
            vision.finish(job)
        finally:
            vision.close()
        return sorted((call[1], call[2], call[3]) for call in pose.calls)

    assert passes("all") == [(960, False, "ballform-pose-side"), (960, True, "ballform-pose-gpu"),
                             (1280, False, "ballform-pose-full")]
    assert passes("full") == [(1280, False, "ballform-pose-full")]
    # Two side crops: the first on the Neural Engine, the last on the GPU, as _pose_passes places them.
    assert passes("sides") == [(960, False, "ballform-pose-side"), (960, True, "ballform-pose-gpu")]
    # "auto": the full view first, then the one side crop holding the player it gave no pose.
    assert passes("auto") == [(960, False, "ballform-pose-side"), (1280, False, "ballform-pose-full")]

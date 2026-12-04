from __future__ import annotations

import gzip
import json
import hashlib
import logging
import os
import pickle
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import psutil
from ultralytics import YOLO

from app import trace
from app.models import Detection, PoseFrame
from app.game import add_court_metrics, analyze_game_shots
from app.camera_motion import anchor_frame, build_court_map, court_json, draw_court
from app.court import STANDARDS, fit as fit_court, parse_landmarks
from app.court_detect import ClipCalibration
from app.scoring import RimInput, _rim_at, add_pose_reps, analyze_shots, bridge_rim_gaps, classify_view
from app.outcome_model import call_outcomes, clip_context, outcome_features as outcome_features_of
from app.shot_verifier import kept_shots, shot_features
from app.shots import find_attempts, hand_contacts, live_after_makes, type_by_distance
from app.reid import body_looks, reidentify
from app.tracking import BallHandlerTracker, HandlerDecision, PoseTracker, jersey_descriptor, stitch_tracks
from app.rim import (box_iou, detect_fixed_rim, fixed_hoop_candidates, rim_candidates, track_detected_rims,
                     track_marked_rim, xywh)
from app.vision import COURT_PROFILES, CutDetector, camera_profile, regions, validate_court
from app.basketball import (BasketballDetector, FIXED_MODEL_FILENAME, FIXED_MODEL_SHA256, FIXED_MODEL_URL,
                            MODEL_FILENAME, MODEL_URL, MODEL_SHA256, PLAYER_CLASSES)
from app.ball_flight import add_flight_metrics
from app.camera_tilt import camera_tilt
from app.ball_select import (CandidateCourtVision, StaticBallFilter, candidates_from as ball_candidates_from,
                             enabled as static_ball_filter_enabled, select as select_ball)
from app.pose import EXPORT_SHAPES, REQUIRED_EXPORTS, CoreMLPose, TorchPose, export_path
from app.speed import MEASURED_PROFILES, Pace, Speed, resolve as resolve_speed
from app.form_match import match as match_players
from app.form_loop import DetectionMemo, DetectorPool, IdleSchedule, form_frames
from app.form_signature import shot_signatures
from app.possession import decode_handlers
from app.trajectory import floor_trajectories, measure, trajectories_json
from app import lookahead, windows as shot_windows

ROOT = Path(__file__).resolve().parents[1]
POSE_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
GAME_POSE_MODEL = ROOT / "models" / "pose_landmarker_full.task"
GAME_POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
# Player matching uses the model the templates were measured with (scripts/formdb/build.py).
MATCH_POSE_MODEL = ROOT / "models" / "pose_landmarker_heavy.task"
MATCH_POSE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
BALL_MODEL = ROOT / "models" / "yolo11n.pt"
BALL_MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"
MODEL_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
POSE_NAMES = {
    0: "nose", 11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow",
    14: "right_elbow", 15: "left_wrist", 16: "right_wrist", 23: "left_hip",
    24: "right_hip", 25: "left_knee", 26: "right_knee", 27: "left_ankle",
    28: "right_ankle",
}
SKELETON = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23),
            (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28)]


SCORING_INPUTS = "scoring_inputs.pkl.gz"
# Progress reported once the frame loop is over. Nothing after it runs a model (court following,
# scoring, the review video), so `ballform-eval --rerun --overlap` starts the next clip's frame
# loop here.
FRAME_LOOP_DONE = .88
# Form mode measures one shooter, but a gym has other people in view: a rebounder under the
# basket, players on the next court. The pose model reads one person, the first it finds, so
# it is shown only the part of the frame around the shooter: the tallest player the
# basketball detector boxes (_lead_player), with this margin of the box's size on each side
# (arms and ball above the head are not always inside a player box).
SUBJECT_MARGIN = .35
SUBJECT_CONFIDENCE = .4
# Someone else becomes the shooter only when this much taller in the frame than the current
# one, so two people of similar size do not swap from frame to frame.
SUBJECT_TAKEOVER = 1.25
_VERIFIED_MODELS: dict[Path, tuple[int, int]] = {}


def _ensure_model(path: Path, url: str, sha256: str | None = None) -> Path:
    def valid(candidate):
        if not candidate.exists() or candidate.stat().st_size <= 1_000_000:
            return False
        if sha256 is None:
            return True
        stat = candidate.stat()
        # Re-hash only when the file changes, not on every job.
        if _VERIFIED_MODELS.get(candidate) == (stat.st_size, stat.st_mtime_ns):
            return True
        with candidate.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                return False
        _VERIFIED_MODELS[candidate] = (stat.st_size, stat.st_mtime_ns)
        return True
    if valid(path):
        return path
    # A link to a file that is not there (a models folder shared between checkouts): the download
    # goes where the link points, so the link is kept.
    destination = path.resolve() if path.is_symlink() else path
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".download")
    # A timeout so a stalled transfer fails instead of holding ANALYSIS_LOCK forever.
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as target:
        shutil.copyfileobj(response, target)
        expected = int(response.headers.get("Content-Length") or -1)
    if partial.stat().st_size < expected or not valid(partial):
        partial.unlink(missing_ok=True)
        raise ValueError(f"Model download failed validation: {path.name}")
    partial.replace(destination)
    return path


def ensure_pose_model(game_mode: bool = False) -> Path:
    return _ensure_model(
        GAME_POSE_MODEL if game_mode else POSE_MODEL,
        GAME_POSE_MODEL_URL if game_mode else POSE_MODEL_URL,
    )


def _device() -> str:
    try:
        import torch
        return "mps" if torch.backends.mps.is_available() else "cpu"
    except Exception:
        logging.warning("Could not check for the Apple GPU; running models on the CPU", exc_info=True)
        return "cpu"


_MODELS: dict[tuple, object] = {}
_MODELS_LOCK = threading.Lock()


def _shared_model(key: tuple, factory: Callable[[], object], loaded: list[str] | None = None):
    """Load each model once per process.

    Analyses run one at a time, so a cached session is never used by two jobs
    at once. Core ML re-specializes the detector on every session load (~12 s),
    which otherwise dominates short clips.
    """
    with _MODELS_LOCK:
        if key not in _MODELS:
            _MODELS[key] = factory()
            if loaded is not None:
                loaded.append(key[0])
        return _MODELS[key]


def _game_pose_model(name: str, loaded: list[str] | None = None
                     ) -> tuple[str, TorchPose | CoreMLPose, str | None]:
    """Return the pose weights path, the runner to use, and why Core ML is not used."""
    if name not in {"yolo26m-pose", "yolo26s-pose"}:
        raise ValueError("Unknown game pose model")
    request = os.environ.get("BALLFORM_POSE_BACKEND", "auto")
    if request not in {"auto", "coreml", "torch"}:
        raise ValueError("BALLFORM_POSE_BACKEND must be 'auto', 'coreml', or 'torch'.")
    selected_path = ROOT / "models" / f"{name}.pt"
    path = str(_ensure_model(selected_path, MODEL_RELEASE + selected_path.name))
    torch_pose = _shared_model(("pose", path), lambda: TorchPose(YOLO(path), _device()), loaded)
    if request == "torch":
        return path, torch_pose, None
    # BALLFORM_POSE_EXPORTS (an experiment): a directory of exports to use in place of models/, such as
    # the ones scripts/pose_resize_on_engine.py writes (faster on the Neural Engine, outputs differ slightly).
    exports_dir = Path(os.environ.get("BALLFORM_POSE_EXPORTS") or ROOT / "models")
    exports = {size: export_path(exports_dir, name, size) for size in EXPORT_SHAPES}
    missing = [exports[size].name for size in REQUIRED_EXPORTS if not exports[size].exists()]
    exports = {size: p for size, p in exports.items() if p.exists()}
    if missing:
        reason = f"Core ML pose exports not found ({', '.join(missing)}); run scripts/export_pose_coreml.py."
        if request == "coreml":
            raise RuntimeError(reason)
        return path, torch_pose, reason
    side_units = os.environ.get("BALLFORM_SIDE_POSE_UNITS", "CPUAndGPU")
    if side_units not in {"CPUAndGPU", "CPUAndNeuralEngine"}:
        raise ValueError("BALLFORM_SIDE_POSE_UNITS must be 'CPUAndGPU' or 'CPUAndNeuralEngine'.")
    # BALLFORM_POSE_UNITS (an experiment): the compute unit of the full view and the fitted crops,
    # the Neural Engine unless the detector is given it (BALLFORM_BALL_ENGINES).
    units = os.environ.get("BALLFORM_POSE_UNITS", "CPUAndNeuralEngine")
    if units not in {"CPUAndGPU", "CPUAndNeuralEngine"}:
        raise ValueError("BALLFORM_POSE_UNITS must be 'CPUAndGPU' or 'CPUAndNeuralEngine'.")
    try:
        return path, _shared_model(("pose-coreml", name, units, side_units, str(exports_dir)),
                                   lambda: CoreMLPose(exports, torch_pose, compute_units=units,
                                                      side_units=side_units), loaded), None
    except Exception as exc:
        if request == "coreml":
            raise
        reason = f"Core ML pose initialization failed: {type(exc).__name__}: {exc}"
        logging.warning("%s; using PyTorch pose", reason)
        return path, torch_pose, reason


# A detector retrained for fixed cameras (docs/detector-finetune.md), in the shipped schema. Game
# mode on a courtside or elevated camera runs it; broadcast (moving) footage, where it scored below
# the shipped detector, and the form modes, which were not scored with it, never do
# (docs/cameras-and-clips.md). The published weights (FIXED_MODEL_URL) are fetched by the first
# such job, never at startup.
def _job_detector_path(mode: str, profile: str) -> tuple[Path | None, str | None]:
    """The detector file a job runs instead of the shipped one (None for the shipped one), and why
    the fixed-camera detector is not used by a job that would otherwise run it.

    A file already at models/FIXED_MODEL_FILENAME is used as it is, whatever its hash, so a newer
    retrain can be dropped in; the result says which it was (vision.fixed_ball_model) and records
    its hash. Only an absent file is downloaded, and that download must match FIXED_MODEL_SHA256.
    When it fails (offline, wrong hash) the job runs the shipped detector and the reason is
    returned. BALLFORM_FIXED_BALL_MODEL=0 turns the fixed-camera detector off. BALLFORM_BALL_MODEL,
    which names a file for every job, is applied in _basketball_detector and wins over this.
    """
    if mode != "one_on_one" or profile not in COURT_PROFILES:
        return None, None
    if os.environ.get("BALLFORM_FIXED_BALL_MODEL", "1") == "0" or os.environ.get("BALLFORM_BALL_MODEL"):
        return None, None
    path = ROOT / "models" / FIXED_MODEL_FILENAME
    if path.is_file():
        return path, None
    if path.exists():
        return None, f"{path.name} is not a file"
    try:
        return _ensure_model(path, FIXED_MODEL_URL, FIXED_MODEL_SHA256), None
    except Exception as exc:
        reason = f"Fixed-camera detector download failed: {type(exc).__name__}: {exc}"
        logging.warning("%s; using the shipped detector", reason)
        return None, reason


_MODEL_DIGESTS: dict[str, tuple[int, int, str]] = {}


def _model_sha256(path: str | Path) -> str | None:
    """The file's SHA-256 (hashed again only when the file changes)."""
    try:
        stat = Path(path).stat()
        cached = _MODEL_DIGESTS.get(str(path))
        if cached is None or cached[:2] != (stat.st_size, stat.st_mtime_ns):
            with Path(path).open("rb") as stream:
                cached = (stat.st_size, stat.st_mtime_ns, hashlib.file_digest(stream, "sha256").hexdigest())
            _MODEL_DIGESTS[str(path)] = cached
        return cached[2]
    except OSError:
        return None


def _model_digest(path: str | Path) -> str | None:
    """First 12 hex digits of the file's SHA-256."""
    digest = _model_sha256(path)
    return digest and digest[:12]


def _basketball_detector(role: str, loaded: list[str] | None = None, backend: str | None = None,
                         path: Path | None = None) -> tuple[str, BasketballDetector]:
    """A detector session, cached per file: ``path`` (_job_detector_path) or the shipped model."""
    # BALLFORM_BALL_MODEL: another export in the same schema (a retrained detector being scored); no download, no hash.
    override = os.environ.get("BALLFORM_BALL_MODEL")
    path = str(Path(override).expanduser()) if override else str(
        path or _ensure_model(ROOT / "models" / MODEL_FILENAME, MODEL_URL, MODEL_SHA256))
    backend = backend or os.environ.get("BALLFORM_BALL_BACKEND", "auto")
    units = os.environ.get("BALLFORM_COREML_UNITS", "CPUAndGPU")
    # "ball" and "prefetch" are separate sessions because they run concurrently.
    return path, _shared_model((role, path, backend, units),
                               lambda: BasketballDetector(path, backend=backend, compute_units=units), loaded)


def _pipeline_request() -> str:
    request = os.environ.get("BALLFORM_FRAME_PIPELINE", "auto")
    if request not in {"auto", "1", "2", "3"}:
        raise ValueError("BALLFORM_FRAME_PIPELINE must be 'auto', '1', '2', or '3'.")
    return request


def _form_idle_stride() -> int:
    """BALLFORM_FORM_IDLE_STRIDE: 1 (default) reads every frame with the detector; 2 reads every
    second frame while the shooter's arms and the ball are down (form_loop.IdleSchedule), which
    moves some measurements (docs/form-validation.md)."""
    request = os.environ.get("BALLFORM_FORM_IDLE_STRIDE", "1")
    if request not in {"1", "2"}:
        raise ValueError("BALLFORM_FORM_IDLE_STRIDE must be '1' or '2'.")
    return int(request)


def _form_detectors() -> str:
    """BALLFORM_FORM_DETECTORS: detector sessions form mode reads ahead with. 'auto' (default)
    is two, or one with the idle schedule, whose results were measured with one."""
    request = os.environ.get("BALLFORM_FORM_DETECTORS", "auto")
    if request not in {"auto", "1", "2"}:
        raise ValueError("BALLFORM_FORM_DETECTORS must be 'auto', '1' or '2'.")
    return request


def preload_game_models(pose_model: str = "yolo26s-pose") -> list[str]:
    """Load and warm the default game-mode models before the first job arrives.

    The fixed-camera detector (FIXED_MODEL_FILENAME) is loaded by the first job that uses it."""
    loaded: list[str] = []
    device = _device()
    _, pose, _ = _game_pose_model(pose_model, loaded)
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # The first call at each input shape builds kernels or Core ML plans; do it now.
    for index, (x1, y1, x2, y2) in enumerate(regions(1920, 1080, True)):
        pose.infer(blank[y1:y2, x1:x2], 1280 if index == 0 else 960, side=index > 0)
    if os.environ.get("BALLFORM_YOLO_MODEL"):
        return loaded
    _, ball = _basketball_detector("ball", loaded)
    ball.detect(blank)
    request = _pipeline_request()
    if request in {"2", "3"} or (request == "auto" and ball.backend in {"coreml", "mlx"} and device == "mps"):
        _, prefetch = _basketball_detector("prefetch", loaded, backend=ball.backend)
        prefetch.detect(blank)
    return loaded


def _lead_player(objects, previous: tuple[float, float, float, float] | None
                 ) -> tuple[float, float, float, float] | None:
    """Normalized xyxy box of the player form mode measures: the tallest one the basketball
    detector sees, who is the one the camera was pointed at. The previous frame's player
    (the box overlapping it most) is kept unless someone is SUBJECT_TAKEOVER times taller."""
    boxes = [box for category, confidence, box in objects or []
             if category in PLAYER_CLASSES and confidence >= SUBJECT_CONFIDENCE]
    if not boxes:
        return None
    tallest = max(boxes, key=lambda box: box[3] - box[1])
    if previous is not None:
        same = max(boxes, key=lambda box: box_iou(xywh(box), xywh(previous)))
        if box_iou(xywh(same), xywh(previous)) > 0 and tallest[3] - tallest[1] < SUBJECT_TAKEOVER * (same[3] - same[1]):
            return same
    return tallest


def _pose_window(player: tuple[float, float, float, float], window: tuple[int, int, int, int] | None,
                 width: int, height: int) -> tuple[int, int, int, int]:
    """Pixel crop (x1, y1, x2, y2) the pose model is shown for ``player``: the box with
    SUBJECT_MARGIN around it. The last window is kept while the player, with half that margin,
    is still inside it and has not shrunk to under half of it: the pose model follows a
    person from frame to frame in image coordinates, so the crop should not move with every
    twitch of the box."""
    w, h = player[2] - player[0], player[3] - player[1]
    if window is not None:
        tight = (player[0] - SUBJECT_MARGIN / 2 * w, player[1] - SUBJECT_MARGIN / 2 * h,
                 player[2] + SUBJECT_MARGIN / 2 * w, player[3] + SUBJECT_MARGIN / 2 * h)
        inside = (window[0] <= max(0., tight[0]) * width and window[1] <= max(0., tight[1]) * height
                  and min(1., tight[2]) * width <= window[2] and min(1., tight[3]) * height <= window[3])
        if inside and h * height >= .5 * (window[3] - window[1]) / (1 + 2 * SUBJECT_MARGIN):
            return window
    return (max(0, int((player[0] - SUBJECT_MARGIN * w) * width)), max(0, int((player[1] - SUBJECT_MARGIN * h) * height)),
            min(width, int(np.ceil((player[2] + SUBJECT_MARGIN * w) * width))),
            min(height, int(np.ceil((player[3] + SUBJECT_MARGIN * h) * height))))


def _track_ball(model: YOLO, bgr: np.ndarray, previous: Detection | None,
                prior: Detection | None, frame_no: int, time_s: float,
                width: int, height: int) -> Detection | None:
    result = model.predict(bgr, imgsz=640, conf=0.12, classes=[32], device=_device(), verbose=False)[0]
    choices: list[Detection] = []
    if result.boxes is not None:
        for xyxy, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            choices.append(Detection(frame_no, time_s, (x1 + x2) / (2 * width),
                                     (y1 + y2) / (2 * height), float(conf),
                                     max(x2 - x1, y2 - y1) / (2 * max(width, height))))
    if not choices:
        return None
    if previous and frame_no - previous.frame < 12:
        predicted = (previous.x, previous.y)
        if prior and previous.frame - prior.frame == frame_no - previous.frame:
            predicted = (previous.x + previous.x - prior.x, previous.y + previous.y - prior.y)
        def continuity_cost(d):
            distance = float(np.hypot(d.x - predicted[0], d.y - predicted[1]))
            # A ball can move quickly, but a crowd false positive should not jump
            # across a large part of the frame for one low-confidence detection.
            velocity = float(np.hypot(previous.x - (prior.x if prior else previous.x),
                                      previous.y - (prior.y if prior else previous.y)))
            allowed = max(.10, 2.5 * velocity + .06, 7.0 * max(previous.radius, d.radius))
            if distance > allowed and d.confidence < max(.82, previous.confidence + .08):
                return -100.0
            return d.confidence - 3.0 * distance
        selected = max(choices, key=continuity_cost)
        return selected if continuity_cost(selected) > -50 else None
    return max(choices, key=lambda d: d.confidence)


def _interpolate_track(track: list[Detection], max_gap_frames: int) -> list[Detection]:
    if not track:
        return []
    output: list[Detection] = []
    for left, right in zip(track, track[1:]):
        output.append(left)
        gap = right.frame - left.frame
        if 1 < gap <= max_gap_frames:
            for n in range(1, gap):
                a = n / gap
                output.append(Detection(
                    frame=left.frame + n,
                    time_s=left.time_s + a * (right.time_s - left.time_s),
                    x=left.x + a * (right.x - left.x), y=left.y + a * (right.y - left.y),
                    confidence=min(left.confidence, right.confidence) * 0.75,
                    radius=left.radius + a * (right.radius - left.radius),
                ))
    output.append(track[-1])
    return output


def _flow_percentile(previous: np.ndarray, current: np.ndarray) -> float:
    flow = cv2.calcOpticalFlowFarneback(previous, current, None, 0.5, 2, 13, 2, 5, 1.1, 0)
    magnitude = np.linalg.norm(flow, axis=2)
    # A net is sparse: median flow is normally zero even when its strands move.
    return float(np.percentile(magnitude, 82))


def _net_flow(previous_gray: np.ndarray | None, gray: np.ndarray, rim: tuple[float, float, float, float] | None) -> dict[str, float]:
    """Measure net movement relative to its immediate background.

    The reference patch makes pans, zooms, and general player movement less
    likely to masquerade as a swish. Geometry remains the primary make signal.
    """
    if previous_gray is None or rim is None:
        return {"net": 0.0, "reference": 0.0}
    height, width = gray.shape
    x, y, w, h = rim
    def crop(x1: float, y1: float, x2: float, y2: float) -> tuple[np.ndarray, np.ndarray] | None:
        left, right = max(0, int(x1 * width)), min(width, int(x2 * width))
        top, bottom = max(0, int(y1 * height)), min(height, int(y2 * height))
        if right - left < 8 or bottom - top < 8:
            return None
        return previous_gray[top:bottom, left:right], gray[top:bottom, left:right]

    # The lower central portion is where a hanging net can move. Side patches
    # sample the same local camera/background movement without the net itself.
    net = crop(x + .14 * w, y + .42 * h, x + .86 * w, y + 2.45 * h)
    left = crop(x - .55 * w, y + .45 * h, x - .08 * w, y + 2.2 * h)
    right = crop(x + 1.08 * w, y + .45 * h, x + 1.55 * w, y + 2.2 * h)
    net_value = _flow_percentile(*net) if net else 0.0
    reference_values = [_flow_percentile(*patch) for patch in (left, right) if patch]
    return {"net": net_value, "reference": float(np.median(reference_values)) if reference_values else 0.0}


def _normalize_net_flow(flows: dict[int, dict[str, float]]) -> dict[int, dict[str, float]]:
    net_values = [item["net"] for item in flows.values() if item["net"] > 0]
    reference_values = [item["reference"] for item in flows.values() if item["reference"] > 0]
    net_baseline = float(np.median(net_values)) if net_values else 1.0
    reference_baseline = float(np.median(reference_values)) if reference_values else 1.0
    normalized = {}
    for frame, item in flows.items():
        net_ratio = item["net"] / max(net_baseline, 1e-4)
        reference_ratio = item["reference"] / max(reference_baseline, 1e-4)
        # Clamp the divisor so a quiet reference patch cannot create an infinite
        # response; this is a relative signal, not a make classifier.
        normalized[frame] = {"strength": net_ratio / max(.7, reference_ratio), **item}
    return normalized


def _draw_make_animation(frame: np.ndarray, rim: tuple[float, float, float, float], elapsed_s: float,
                         likely: bool = False) -> None:
    """Overlay a short green pulse at a detected make without hiding the play."""
    if elapsed_s < -.06 or elapsed_s > .85:
        return
    height, width = frame.shape[:2]
    x, y, rw, rh = rim
    center = (int((x + .5 * rw) * width), int((y + .55 * rh) * height))
    phase = max(0.0, elapsed_s) / .85
    pulse = 1.0 - phase
    overlay = frame.copy()
    axes = (max(14, int(rw * width * (.8 + 1.8 * phase))), max(10, int(rh * height * (1.5 + 2.0 * phase))))
    cv2.ellipse(overlay, center, axes, 0, 0, 360, (50, 255, 70), max(2, int(7 * pulse)), cv2.LINE_AA)
    cv2.ellipse(overlay, center, (max(9, axes[0] // 2), max(7, axes[1] // 2)), 0, 0, 360, (40, 230, 60), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, .16 + .22 * pulse, frame, .84 - .22 * pulse, 0, frame)
    label = "LIKELY MAKE" if likely else "MAKE"
    cv2.putText(frame, label, (max(12, center[0] - axes[0]), max(30, center[1] - axes[1] - 12)),
                cv2.FONT_HERSHEY_DUPLEX, .75, (70, 255, 90), 2, cv2.LINE_AA)


def _shooter_intervals(shots: list, fps: float) -> list[tuple[int, int, int]]:
    """Return source-frame intervals from each identified release through its rim event."""
    intervals = []
    for shot in shots:
        game = shot.game or {}
        shooter = (game.get("players") or {}).get("shooter_track_id")
        if shooter is None:
            continue
        start = game.get("release_frame")
        start = round(shot.release_s * fps) if start is None else int(start)
        end = shot.outcome_frame if shot.outcome_frame is not None else round(shot.end_s * fps)
        if end >= start:
            intervals.append((start, int(end), int(shooter)))
    return intervals


def _review_highlight(source_frame: int, frame_data: dict,
                      shooter_intervals: list[tuple[int, int, int]]) -> tuple[int | None, str | None]:
    # A released shot belongs to its shooter until the rim event, even if another
    # player becomes the likely next handler in the meantime.
    for start, end, shooter_id in shooter_intervals:
        if start <= source_frame <= end:
            return shooter_id, f"P{shooter_id} SHOOTER"
    decision = frame_data.get("handler")
    if decision is None or decision.track_id is None:
        return None, None
    suffix = "BALL" if decision.source == "observed" else "BALL?"
    return decision.track_id, f"P{decision.track_id} {suffix}"


# Hardware H.264 first; -q:v 65 is about libx264 CRF 22 by SSIM (0.985 vs 0.988)
# at a larger file. libx264 covers Macs without VideoToolbox constant quality.
FFMPEG_ENCODERS = {
    "h264_videotoolbox": ["-c:v", "h264_videotoolbox", "-q:v", "65", "-profile:v", "high"],
    "libx264": ["-c:v", "libx264", "-preset", "fast", "-crf", "22"],
}


class _FFmpegSink:
    """Pipe BGR frames straight into one ffmpeg H.264 encode."""

    def __init__(self, ffmpeg: str, encoder: str, destination: Path, fps: float, width: int, height: int):
        self.stderr = tempfile.TemporaryFile()
        self.process = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-", *FFMPEG_ENCODERS[encoder],
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(destination)],
            stdin=subprocess.PIPE, stderr=self.stderr)

    def write(self, frame: np.ndarray) -> None:
        self.process.stdin.write(np.ascontiguousarray(frame).data)

    def close(self) -> None:
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        code = self.process.wait()
        self.stderr.seek(0)
        message = self.stderr.read().decode(errors="replace").strip()
        self.stderr.close()
        if code:
            raise RuntimeError(message or f"ffmpeg exited with status {code}")

    def abort(self) -> None:
        self.process.kill()
        self.process.wait()
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        self.stderr.close()


class _OpenCVSink:
    def __init__(self, destination: Path, fps: float, width: int, height: int):
        self.writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError("Could not initialize the annotated video writer.")

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()

    abort = close


def _render_review_video(source: Path, destination: Path, stride: int, shots: list, player_frames: list[dict],
                         output_fps: float, source_fps: float, rim: RimInput, handedness: str = "right",
                         label_players: bool = False, court_polygon=None, court_map=None,
                         windows: list[tuple[int, int]] | None = None) -> str:
    """Decode the source once, draw every overlay and encode the review video once.

    Returns the encoder used. A failing encoder (for example no VideoToolbox)
    is retried with the next one. With ``windows`` (long footage, app/windows.py) the video
    holds only the analyzed windows, one after the other, each frame stamped with its time in
    the source.
    """
    capture = cv2.VideoCapture(str(source))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    ffmpeg = shutil.which("ffmpeg")
    encoders = [*(FFMPEG_ENCODERS if ffmpeg else ()), "mp4v"]
    for position, encoder in enumerate(encoders):
        sink = (_OpenCVSink(destination, output_fps, width, height) if encoder == "mp4v"
                else _FFmpegSink(ffmpeg, encoder, destination, output_fps, width, height))
        last = position == len(encoders) - 1
        try:
            _draw_review_frames(source, sink, stride, shots, player_frames, output_fps, source_fps, rim,
                                handedness, label_players, court_polygon, court_map, windows)
        except BaseException as exc:
            sink.abort()
            # A broken pipe means the encoder died; anything else is not its fault.
            if last or not isinstance(exc, OSError):
                raise
            logging.warning("Review video encoder %s failed (%s); trying %s", encoder, exc, encoders[position + 1])
            continue
        try:
            sink.close()
            return encoder
        except RuntimeError as exc:
            if last:
                raise
            logging.warning("Review video encoder %s failed (%s); trying %s", encoder, exc, encoders[position + 1])
    raise AssertionError("unreachable")


# Frames decoded ahead of the review drawing and waiting behind it for the encoder (6 MB each at 1080p).
REVIEW_FRAMES_IN_FLIGHT = 4
_END = object()


class _Ahead:
    """Run a generator on its own thread, at most ``depth`` items ahead of the loop reading it."""

    def __init__(self, items, depth: int, name: str):
        self.queue: queue.Queue = queue.Queue(depth)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(items,), name=name, daemon=True)
        self.thread.start()

    def _run(self, items) -> None:
        try:
            for item in items:
                if not self._put((item, None)):
                    return
            self._put((_END, None))
        except BaseException as exc:  # noqa: BLE001 - raised again in the reading thread
            self._put((_END, exc))

    def _put(self, entry) -> bool:
        while not self.stopped.is_set():
            try:
                self.queue.put(entry, timeout=.1)
                return True
            except queue.Full:
                pass
        return False

    def __iter__(self):
        while True:
            item, error = self.queue.get()
            if error is not None:
                raise error
            if item is _END:
                return
            yield item

    def close(self) -> None:
        self.stopped.set()
        self.thread.join()


class _Behind:
    """Hand items to ``consume`` on its own thread, in order, at most ``depth`` items behind.

    An error in ``consume`` is raised by the next ``put`` or by ``finish``, in the calling thread.
    """

    def __init__(self, consume, depth: int, name: str):
        self.consume, self.error = consume, None
        self.queue: queue.Queue = queue.Queue(depth)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            while not self.stopped.is_set():
                try:
                    item = self.queue.get(timeout=.1)
                except queue.Empty:
                    continue
                if item is _END:
                    return
                self.consume(item)
        except BaseException as exc:  # noqa: BLE001 - raised again in the calling thread
            self.error = exc

    def put(self, item) -> None:
        while True:
            if self.error is not None:
                raise self.error
            try:
                self.queue.put(item, timeout=.1)
                return
            except queue.Full:
                if not self.thread.is_alive() and self.error is None:
                    raise RuntimeError("The review video writer stopped.") from None

    def finish(self) -> None:
        """Wait until everything put so far has been consumed."""
        self.put(_END)
        self.thread.join()
        if self.error is not None:
            raise self.error

    def close(self) -> None:
        self.stopped.set()
        self.thread.join()


class _WindowWalk:
    """Where each next source frame is among the windows of long footage (app/windows.py), asked
    in frame order: INSIDE one, to be SKIPPED before the next one, or PAST the last."""
    INSIDE, SKIPPED, PAST = range(3)

    def __init__(self, windows: list[tuple[int, int]] | None):
        self.windows, self.index = windows, 0

    def at(self, frame: int) -> int:
        if self.windows is None:
            return self.INSIDE
        while self.index < len(self.windows) and frame >= self.windows[self.index][1]:
            self.index += 1
        if self.index == len(self.windows):
            return self.PAST
        return self.INSIDE if frame >= self.windows[self.index][0] else self.SKIPPED


def _skip_frame(capture) -> bool:
    """Move the decoder one frame on without converting it, where the reader can."""
    grab = getattr(capture, "grab", None)
    return grab() if grab is not None else capture.read()[0]


def _review_frames(capture, stride: int, count: int, windows: list[tuple[int, int]] | None = None):
    """The first ``count`` analyzed frames of the source as (source frame, image); frames between
    them, and outside ``windows``, are skipped without being converted."""
    source_frame = -1
    walk = _WindowWalk(windows)
    while count > 0:
        where = walk.at(source_frame + 1)
        if where == walk.PAST or not capture.grab():
            return
        source_frame += 1
        if where == walk.SKIPPED or source_frame % stride:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            return
        count -= 1
        yield source_frame, frame


def _draw_review_frames(source: Path, sink, stride: int, shots: list, player_frames: list[dict],
                        output_fps: float, source_fps: float, rim: RimInput, handedness: str,
                        label_players: bool, court_polygon, court_map,
                        windows: list[tuple[int, int]] | None = None) -> None:
    shooter_intervals = _shooter_intervals(shots, source_fps)
    label_players = label_players and any(p.track_id for f in player_frames for p in f["players"])
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("OpenCV could not decode this video. Try exporting it as H.264 MP4.")
    # Decoding, drawing and the encoder's pipe each took about a third of this stage, and the
    # first and last wait outside the interpreter lock, so each gets a thread: frames are decoded
    # a few ahead of the drawing and written a few behind it, in the same order as before.
    frames = _Ahead(_review_frames(capture, stride, len(player_frames), windows), REVIEW_FRAMES_IN_FLIGHT,
                    "ballform-review-decode")
    encoder = _Behind(sink.write, REVIEW_FRAMES_IN_FLIGHT, "ballform-review-encode")
    try:
        for index, (source_frame, frame) in enumerate(frames):
            frame_data = player_frames[index]
            # With windows the review video skips footage, so its clock is not the source's.
            time_s = index / output_fps if windows is None else source_frame / source_fps
            # Analysis-time annotations: every visible pose, the ball and the playing area.
            for visible_pose in frame_data["drawn_poses"]:
                _draw(frame, visible_pose, None, None, handedness)
            _draw(frame, {}, frame_data["ball"], None)
            if court_polygon is not None:
                cv2.polylines(frame, [court_polygon], True, (255, 210, 80), 2)
            if court_map is not None:
                draw_court(frame, court_map, source_frame)
            highlighted_id, label = _review_highlight(source_frame, frame_data, shooter_intervals)
            for pose in frame_data["players"]:
                highlighted = pose.track_id is not None and pose.track_id == highlighted_id
                if not highlighted and not (label_players and pose.track_id):
                    continue
                landmarks = {idx: pose.landmarks[name] for idx, name in POSE_NAMES.items()
                             if name in pose.landmarks}
                if highlighted:
                    _draw(frame, landmarks, None, None, label=label, handler=True)
                else:
                    _draw_label(frame, landmarks, f"P{pose.track_id}")
            frame_rim = _rim_at(rim, source_frame)
            if frame_rim is not None:
                _draw(frame, {}, None, frame_rim)
                for shot in shots:
                    if shot.outcome in {"made", "likely made"} and shot.outcome_frame is not None:
                        _draw_make_animation(frame, frame_rim, time_s - shot.outcome_frame / source_fps,
                                             shot.outcome == "likely made")
            if windows is not None:
                _draw_source_time(frame, time_s)
            encoder.put(frame)
        encoder.finish()
    finally:
        frames.close()
        encoder.close()
        capture.release()


def _draw_source_time(frame: np.ndarray, time_s: float) -> None:
    """Stamp a windowed review frame with its time in the source video."""
    label = f"{int(time_s // 60)}:{time_s % 60:04.1f}"
    scale = max(.6, frame.shape[0] / 900)
    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(frame, (8, 8), (20 + text_w, 20 + text_h + baseline), (25, 25, 25), -1)
    cv2.putText(frame, label, (14, 14 + text_h), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def _draw_label(frame: np.ndarray, landmarks: dict[int, tuple[float, float, float]], label: str,
                color: tuple[int, int, int] = (65, 235, 180), boxed: bool = False) -> None:
    h, w = frame.shape[:2]
    anchor = next((landmarks[idx] for idx in (0, 11, 12) if idx in landmarks and landmarks[idx][2] > .35), None)
    if not anchor:
        return
    x, y = int(anchor[0] * w), max(20, int(anchor[1] * h) - 10)
    if boxed:
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .55, 2)
        cv2.rectangle(frame, (max(0, x - 3), max(0, y - text_h - 4)),
                      (min(w - 1, x + text_w + 3), min(h - 1, y + baseline + 3)),
                      (25, 25, 25), -1)
    cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)


def _draw(frame: np.ndarray, landmarks: dict[int, tuple[float, float, float]], ball: Detection | None,
          rim: tuple[float, float, float, float] | None, handedness: str = "right",
          label: str | None = None, handler: bool = False) -> None:
    h, w = frame.shape[:2]
    pose_color = (35, 45, 245) if handler else (65, 235, 180)
    for a, b in SKELETON:
        if a in landmarks and b in landmarks and landmarks[a][2] > .35 and landmarks[b][2] > .35:
            p1 = int(landmarks[a][0] * w), int(landmarks[a][1] * h)
            p2 = int(landmarks[b][0] * w), int(landmarks[b][1] * h)
            cv2.line(frame, p1, p2, pose_color, 3, cv2.LINE_AA)
    for idx in ((12, 14, 16) if handedness == "right" else (11, 13, 15)):
        if idx in landmarks and landmarks[idx][2] > .35:
            cv2.circle(frame, (int(landmarks[idx][0] * w), int(landmarks[idx][1] * h)), 5,
                       pose_color if handler else (15, 245, 255), -1)
    if label and landmarks:
        _draw_label(frame, landmarks, label, pose_color, boxed=handler)
    if ball:
        center = int(ball.x * w), int(ball.y * h)
        cv2.circle(frame, center, max(7, int(ball.radius * max(w, h))), (30, 130, 255), 3, cv2.LINE_AA)
    if rim:
        x, y, rw, rh = rim
        cv2.rectangle(frame, (int(x*w), int(y*h)), (int((x+rw)*w), int((y+rh)*h)), (255, 180, 30), 2)


def _sampled_frames(capture, stride: int, detector=None, executor=None,
                    prefetch_waits: dict[int, float] | None = None, keep: Callable[[int], bool] | None = None,
                    windows: list[tuple[int, int]] | None = None, known: dict[int, tuple] | None = None):
    """Yield source frames in order while detecting the next frame in the background.

    ``keep`` chooses the frames instead of ``stride`` (speed.Pace.keep, given the frame number
    and image). It is asked about a frame once the frame before the last one yielded has been
    processed.

    With ``windows`` ([start, end) source frames, in order; app/windows.py) only frames inside
    them are read: the frames between are skipped in the decoder without being converted.

    ``known`` holds the (objects, seconds) of detections already made for frames about to be
    read (lookahead.Ahead.known); those frames are not detected again.
    """
    source_frame = -1
    walk = _WindowWalk(windows)

    def read_next():
        nonlocal source_frame
        while True:
            where = walk.at(source_frame + 1)
            if where == walk.PAST:
                return None
            if where == walk.SKIPPED:
                if not _skip_frame(capture):
                    return None
                source_frame += 1
                continue
            ok, frame = capture.read()
            if not ok:
                return None
            source_frame += 1
            if keep(source_frame, frame) if keep else source_frame % stride == 0:
                return source_frame, frame

    def detect_timed(frame):
        started = time.perf_counter()
        return detector.detect(frame), time.perf_counter() - started

    def begin(item):
        if item is None:
            return None
        if known is not None and item[0] in known:
            return _Known(known.pop(item[0]))
        return executor.submit(detect_timed, item[1])

    current = read_next()
    if detector is None:
        while current is not None:
            yield (*current, None, 0.0)
            current = read_next()
        return
    current_future = begin(current)
    while current is not None:
        following = read_next()
        following_future = begin(following)
        wait_started = time.perf_counter()
        objects, seconds = current_future.result()
        if prefetch_waits is not None:
            prefetch_waits[current[0]] = time.perf_counter() - wait_started
        yield (*current, objects, seconds)
        current, current_future = following, following_future


class _Known:
    """A result that is already there, read as a future's is."""

    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class _ReadAhead:
    """A capture read on its own thread, ``ahead`` frames before they are asked for; read()
    gives what the capture's read() would, in order. A decoding error is raised from read()."""

    def __init__(self, capture, ahead: int = 4):
        self.capture = capture
        self._queue: queue.Queue = queue.Queue(maxsize=ahead)
        self._stop = threading.Event()
        self._ended = False
        self._thread = threading.Thread(target=self._run, name="ballform-decode", daemon=True)
        self._thread.start()

    def _put(self, item) -> None:
        while not self._stop.is_set():
            try:
                return self._queue.put(item, timeout=.05)
            except queue.Full:
                continue

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = self.capture.read()
                self._put((ok, frame))
                if not ok:
                    return
        except BaseException as exc:  # noqa: BLE001 - handed to the thread reading
            self._put(exc)

    def read(self):
        if self._ended:
            return False, None
        item = self._queue.get()
        if isinstance(item, BaseException):
            self._ended = True
            raise item
        self._ended = not item[0]
        return item

    def close(self) -> None:
        """Stop decoding; call before releasing the capture."""
        self._stop.set()
        while self._thread.is_alive():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._thread.join(.01)


class _FrameFeed:
    """Sampled frames decoded on their own thread, ``ahead`` frames before they are asked for.

    Iterating gives (source frame, image, detector objects, detector seconds, gray, Lab), in
    source order, as _sampled_frames does with the two conversions the frame loop needs
    added (None when not asked for). The reader thread decodes, converts and hands each
    frame to the detector's worker, so none of that waits for the frame loop and the frame
    loop does not wait for it. A reader error is raised from the iteration.
    """

    def __init__(self, capture, stride: int, detector=None, executor=None,
                 prefetch_waits: dict[int, float] | None = None, gray: bool = False, lab: bool = False,
                 ahead: int = 2, windows: list[tuple[int, int]] | None = None, after_detect=None):
        self.capture, self.stride, self.detector, self.executor = capture, stride, detector, executor
        # Called on the detector's thread with (frame, objects) as soon as a frame is detected;
        # what it returns is handed on with the frame (the pose pass begun from those objects).
        self.after_detect = after_detect
        self.windows = windows
        self.prefetch_waits, self.gray, self.lab = prefetch_waits, gray, lab
        self._queue: queue.Queue = queue.Queue(maxsize=ahead)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, name="ballform-frames", daemon=True)
        self._thread.start()

    def _detect_timed(self, frame, source_frame=None, sequence=None):
        trace.set_frame(source_frame)
        trace.mark("detect.start", source_frame)
        started = time.perf_counter()
        ordered = getattr(self.detector, "detect_ordered", None)
        objects = ordered(frame, sequence) if ordered and sequence is not None else self.detector.detect(frame)
        seconds = time.perf_counter() - started
        trace.mark("detect.done", source_frame)
        return objects, seconds, self.after_detect(frame, objects) if self.after_detect else None

    def _put(self, item) -> None:
        while not self._stop.is_set():
            try:
                return self._queue.put(item, timeout=.05)
            except queue.Full:
                continue

    def _read(self) -> None:
        try:
            source_frame = -1
            sequence = 0       # analyzed frames handed to the detector so far
            walk = _WindowWalk(self.windows)
            while not self._stop.is_set():
                where = walk.at(source_frame + 1)
                if where == walk.PAST:
                    break
                if where == walk.SKIPPED:
                    if not _skip_frame(self.capture):
                        break
                    source_frame += 1
                    continue
                ok, frame = self.capture.read()
                if not ok:
                    break
                source_frame += 1
                if source_frame % self.stride:
                    continue
                trace.mark("decode.done", source_frame)
                future = (self.executor.submit(self._detect_timed, frame, source_frame, sequence)
                          if self.detector is not None else None)
                sequence += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if self.gray else None
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB) if self.lab else None
                trace.mark("convert.done", source_frame)
                self._put((source_frame, frame, future, gray, lab))
                trace.mark("queued", source_frame)
            self._put(None)
        except BaseException as exc:  # noqa: BLE001 - handed to the thread iterating
            self._put(exc)

    def __iter__(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            source_frame, frame, future, gray, lab = item
            objects, seconds, begun = None, 0.0, None
            if future is not None:
                wait_started = time.perf_counter()
                objects, seconds, begun = future.result()
                if self.prefetch_waits is not None:
                    self.prefetch_waits[source_frame] = time.perf_counter() - wait_started
            yield source_frame, frame, objects, seconds, gray, lab, begun

    def close(self) -> None:
        """Stop the reader; call before releasing the capture or shutting the executor down."""
        self._stop.set()
        while self._thread.is_alive():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._thread.join(.01)


def _timed(items, seconds: dict, key: str):
    """Yield from ``items``, adding the time spent waiting for each to ``seconds[key]``."""
    items = iter(items)
    while True:
        started = time.perf_counter()
        try:
            item = next(items)
        except StopIteration:
            return
        finally:
            seconds[key] += time.perf_counter() - started
        yield item


def _retrack_since_cut(player_frames: list[dict], cut_frame: int, pose_tracker: PoseTracker) -> None:
    """Give the frames from a camera cut on fresh identities.

    A cut is confirmed one sampled frame late, or later after a brightening that might have been
    a flash (CutDetector), so those frames were matched against the previous shot's tracks.
    """
    pose_tracker.reset()
    for since_cut in (f for f in player_frames if f["frame"] >= cut_frame):
        for pose in since_cut["players"]:
            pose.track_id = None
        pose_tracker.update(since_cut["players"])


def _wait_summary(samples: list[float]) -> dict:
    """Summarize time the frame thread was blocked, not total worker runtime."""
    if not samples:
        return {"frames": 0, "blocked_frames_over_1ms": 0, "total_seconds": 0.0,
                "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {"frames": len(samples),
            "blocked_frames_over_1ms": sum(value >= .001 for value in samples),
            "total_seconds": round(sum(samples), 3),
            "median_ms": round(float(np.percentile(samples, 50)) * 1000, 2),
            "p95_ms": round(float(np.percentile(samples, 95)) * 1000, 2),
            "max_ms": round(max(samples) * 1000, 2)}


def _applied_court(court, mode: str, profile: str) -> tuple[list | None, str | None]:
    """Return the playing-area polygon to apply and, if one was dropped, why.

    A drawn polygon is fixed in image coordinates, so it cannot follow a panning
    game camera; applied anyway it cut real players standing on the sideline in
    most frames of test clips. Game footage from panning profiles relies on the
    detector's player/referee classes instead.
    """
    if court is None or mode != "one_on_one" or profile in COURT_PROFILES:
        return court, None
    return None, (f"Playing-area polygon ignored for the {profile} camera profile: it is fixed in "
                  "image coordinates and cannot follow camera pans. Players are separated from "
                  "referees and spectators by the basketball detector.")


def _scoring_rim(profile: str, rim_marked: bool, rim, tracked_rims: dict, detected_rims: dict
                 ) -> tuple[RimInput, str | None]:
    """Choose the rim make/miss is scored against, and where it came from.

    A marked rim wins: on a moving camera it is followed by the CSRT tracker
    (which stops at a cut or tracking loss), on a fixed camera it is a fixed box.
    Otherwise game rims come from per-frame detection, which restarts after cuts,
    and form mode uses the fixed box sampled from the clip (passed in as `rim`).
    """
    if rim_marked:
        return (tracked_rims or rim) if profile == "moving" else rim, "marked"
    if rim is not None:
        return rim, "detected"
    return (detected_rims, "detected") if detected_rims else (None, None)


def fit_calibration(court_landmarks: dict, width: int, height: int):
    """Parse saved court landmarks and fit the court; returns (landmarks, calibration)."""
    landmarks = parse_landmarks(court_landmarks)
    calibration = fit_court(landmarks["points"], width, height, landmarks["standard"])
    calibration.source = landmarks["source"]
    return landmarks, calibration


def _clip_court(clip_calibration: ClipCalibration, width: int, height: int):
    """Finish the whole-clip calibration: (summary for the report, landmarks, calibration),
    the last two None when no calibration passed the agreement check."""
    picked = clip_calibration.finish()
    court_auto = {"status": "rejected", "reason": picked.get("rejected"), **picked.get("check", {})}
    if "court_landmarks" not in picked:
        return court_auto, None, None
    try:
        landmarks, calibration = fit_calibration(picked["court_landmarks"], width, height)
    except ValueError as exc:
        return {**court_auto, "reason": f"the chosen landmarks could not be fitted ({exc})"}, None, None
    # main._run saves these as the job's landmarks, so a rerun uses the same calibration.
    return ({**court_auto, "status": "accepted", "reason": None, "court_landmarks": picked["court_landmarks"]},
            landmarks, calibration)


def _court_summary(court_map, court_landmarks: dict, fps: float) -> dict:
    """The court map summary plus the landmarks used and their frame time, for the report."""
    return {**court_map.summary(), "anchor_time_s": round(court_map.anchor_frame / fps, 3),
            "landmarks": [{"id": key, "image": [round(x, 5), round(y, 5)]} for key, (x, y) in court_landmarks["points"]]}


def _cached_court_map(path: Path):
    try:
        with path.open("rb") as handle:
            return pickle.load(handle)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError):
        return None


def _save_court_map(court_map, path: Path) -> None:
    """Write atomically: parallel replays may build the same map at once."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    with temporary.open("wb") as handle:
        pickle.dump(court_map, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def score_clip(inputs: dict, output_dir: Path | None, input_path: Path,
               report: Callable[[float, str], None] = lambda _value, _message: None,
               court_map_cache: Path | None = None) -> dict:
    """Everything after per-frame inference: identities, rims, shots, game and court metrics.

    ``inputs`` holds the frame loop's measurements, so a saved copy (``save_scoring_inputs``)
    can be scored again with changed scoring code and no model inference. With
    ``output_dir`` None nothing is written. ``court_map_cache`` is a file for the court
    followed through camera motion, read when present and written otherwise; the caller
    keys its name on everything the map depends on (``evaluation.replay`` does).
    """
    fps, width, height, total, frame_no = (inputs[k] for k in ("fps", "width", "height", "total", "frame_no"))
    analyzed_fps, stride, mode, handedness, profile, game_mode = (
        inputs[k] for k in ("analyzed_fps", "stride", "mode", "handedness", "profile", "game_mode"))
    rim, rim_marked, auto_rim, tracked_rims = (inputs[k] for k in ("rim", "rim_marked", "auto_rim", "tracked_rims"))
    cut_frames, balls, poses, player_frames, flows, flow_rims = (
        inputs[k] for k in ("cut_frames", "balls", "poses", "player_frames", "flows", "flow_rims"))
    calibration, court_landmarks = inputs["calibration"], inputs["court_landmarks"]
    # Long footage analyzed in windows (app/windows.py): each window's first frame is in
    # cut_frames, since tracking starts over there. A fixed camera's court does not move in the
    # skipped footage, so its court mapping breaks only at the camera's own cuts.
    window_starts = set(inputs.get("window_cuts") or ())
    court_cuts = ([cut for cut in cut_frames if cut not in window_starts]
                  if window_starts and profile in COURT_PROFILES else cut_frames)
    court_seconds = None
    observed_balls = list(balls)
    handler_method = os.environ.get("BALLFORM_HANDLER", "smoothed")
    if handler_method not in {"smoothed", "online"}:
        raise ValueError("BALLFORM_HANDLER must be 'smoothed' or 'online'.")
    court_map = None
    if calibration is not None:
        # Before identities: where a player stands on the floor says whether a player found
        # again could be one who was lost.
        report(.9, "Following the calibrated court through camera motion")
        court_started = time.perf_counter()
        court_map = _cached_court_map(court_map_cache) if court_map_cache else None
        if court_map is None:
            court_map = build_court_map(input_path, calibration, anchor_frame(court_landmarks, fps, total),
                                        player_frames, court_cuts, width, height, total,
                                        fixed=profile in COURT_PROFILES)
            if court_map_cache:
                _save_court_map(court_map, court_map_cache)
        court_seconds = time.perf_counter() - court_started
    stitched: dict[int, int] = {}
    identities = {"split": 0, "rejoined": 0}
    if game_mode:
        edges = [0, *cut_frames, frame_no + 1]
        segments = [[f for f in player_frames if start <= f["frame"] < end] for start, end in zip(edges, edges[1:])]
        tracked_as = {id(pose): pose.track_id for f in player_frames for pose in f["players"]}
        next_id = max((track for track in tracked_as.values() if track is not None), default=0) + 1

        def floor(pose):
            found = measure(pose, pose.frame, pose.time_s, court_map)
            return None if found is None else (float(found.court[0]), float(found.court[1]))

        # Repair identities before anything reads them (handler decoding, game analysis,
        # review labels): rejoin fragments a moment apart (app/tracking.py), then split
        # tracks that changed player and find lost players again (app/reid.py).
        # Identities reset at cuts.
        for segment in segments:
            stitched.update(stitch_tracks(segment, width / height, analyzed_fps))
            if os.environ.get("BALLFORM_REID", "1") == "0":     # for comparing with and without
                continue
            repaired = reidentify(segment, fps, next_id, floor if court_map is not None else None)
            next_id = repaired["next_id"]
            identities["split"] += repaired["split"]
            identities["rejoined"] += len(repaired["joined"])
        for frame_data in player_frames:
            online = frame_data["handler"]
            if online is not None:
                now = {tracked_as[id(pose)]: pose.track_id for pose in frame_data["players"]}
                track = now.get(online.track_id, stitched.get(online.track_id, online.track_id))
                if track != online.track_id:
                    online = HandlerDecision(track, online.source)
            frame_data["handler_online"] = frame_data["handler"] = online
        if handler_method == "smoothed":
            for segment in segments:
                for frame_data, decision in zip(segment, decode_handlers(segment, width / height)):
                    frame_data["handler"] = decision
        # Keep measured inputs for scoring review. The inferred handler only
        # cross-checks the shooter of attempts found without raised-hand release
        # contact (app/shots.py); it never creates or removes a shot.
        if output_dir is not None:
            (output_dir / "observations.json").write_text(json.dumps({
                "fps": fps, "width": width, "height": height, "cuts": cut_frames,
                "balls": [asdict(b) for b in observed_balls],
                "players": [{"frame": f["frame"], "time_s": f["time_s"],
                             "players": [asdict(p) for p in f["players"]],
                             "handler": asdict(f["handler"]) if f["handler"] else None,
                             "handler_online": asdict(f["handler_online"]) if f["handler_online"] else None,
                             "possession": f["possession"], "unposed": f["unposed"], "events": f["events"]}
                            for f in player_frames],
            }, default=lambda value: float(value)))
    detected_rims: dict[int, tuple[float, float, float, float]] = {}
    rim_stats: dict = {}
    if auto_rim:
        detected_rims, rim_stats = track_detected_rims(
            {f["frame"]: f["rims"] for f in player_frames}, cut_frames, step=stride,
            max_gap_frames=max(stride, round(fps * .5)),
            # A fixed camera can see other courts' hoops; a moving one follows play to the
            # hoop in use, and there a zoom can split that hoop into two tracks.
            balls={b.frame: (b.x, b.y, b.confidence) for b in balls} if profile in COURT_PROFILES or not game_mode else None,
            aspect=width / height, follows_play=profile == "moving",
            # A fixed camera's hoop does not move: once seen steadily for a second it
            # stands in on the frames where it was hidden or its track split.
            static_hoop_frames=round(fps) if profile in COURT_PROFILES else None,
            # Form mode's hoop is the one its single shooter shoots at.
            needs_ball=not game_mode)
        # Net flow was measured around each frame's most confident rim; keep it
        # only where that was the hoop finally chosen.
        for frame_no_, box in flow_rims.items():
            chosen = detected_rims.get(frame_no_)
            if box is not None and (chosen is None or box_iou(box, chosen) < .3):
                flows[frame_no_] = {"net": 0.0, "reference": 0.0}
    normalized_flow = _normalize_net_flow(flows)
    scoring_rim, rim_source = _scoring_rim(profile, rim_marked, rim, tracked_rims, detected_rims)
    # Where the detected rim switches from one hoop to the other it is not bridged, as at a cut.
    switches = rim_stats.get("hoop_switches", []) if scoring_rim is detected_rims else []
    scoring_rim = bridge_rim_gaps(scoring_rim, fps, [*cut_frames, *switches])
    shots, contacts = [], []
    boundaries = [0, *cut_frames, frame_no + 1]
    for start, end in zip(boundaries, boundaries[1:]):
        segment_balls = _interpolate_track([b for b in balls if start <= b.frame < end], max(2, round(fps * .25)))
        segment_poses = [p for p in poses if start <= p.frame < end]
        segment_shots = analyze_shots(segment_balls, segment_poses, fps, scoring_rim, normalized_flow,
                                     aspect_ratio=width / height, handedness=handedness, game_mode=game_mode)
        if game_mode:
            segment_frames = sorted((f for f in player_frames if start <= f["frame"] < end), key=lambda f: f["frame"])
            segment_shots = find_attempts(segment_shots, segment_balls, segment_frames,
                                          fps, scoring_rim, width / height, normalized_flow,
                                          following=profile == "moving")
            contacts += hand_contacts(segment_frames, sorted(segment_balls, key=lambda b: b.frame), width / height)
        for shot in segment_shots:
            if scoring_rim is None:
                shot.evidence = ["Outcome unavailable: no rim was detected or marked."
                                 if item == "Outcome unavailable because the rim was not marked" else item
                                 for item in shot.evidence]
            shot.number = len(shots) + 1
            shots.append(shot)
    if not game_mode:
        shots = add_pose_reps(shots, poses, fps, width / height, handedness)
    outcome_features = verifier_features = None
    if game_mode:
        # Both learned models read the rules' shots and calls before either changes them.
        measured = outcome_features_of(shots, scoring_rim, normalized_flow, fps,
                                       clip_context(width, height, observed_balls, player_frames))
        verifier_features = shot_features(shots, scoring_rim, fps, player_frames, observed_balls, contacts,
                                          cut_frames, [m[0] if m else None for m in measured])
        # Learned make/miss call where a rim was known at arrival (BALLFORM_OUTCOME_MODEL=0: rules only).
        outcome_features = call_outcomes(shots, scoring_rim, normalized_flow, fps, None, measured=measured,
                                         profile=profile)
        # A make by the learned call ends the possession as one by the rules does.
        live = live_after_makes(shots, fps)
        shots = [shots[i] for i in live]
        outcome_features = [outcome_features[i] for i in live]
        verifier_features = [verifier_features[i] for i in live]
        # Learned check of each shot, off unless BALLFORM_SHOT_VERIFIER=1: drops the unlikely ones.
        kept = kept_shots(shots, verifier_features, profile)
        shots = [shots[i] for i in kept]
        outcome_features = [outcome_features[i] for i in kept]
        verifier_features = [verifier_features[i] for i in kept]
    game_summary = None
    if mode == "one_on_one":
        # Multi-person pose order is not a player identity. Do not publish mixed-player form metrics.
        for shot in shots:
            shot.metrics = {}
            shot.cues = []
        game_summary = analyze_game_shots(shots, player_frames, observed_balls, fps, width / height,
                                          min_torso=10 / height)
    if court_map is not None:
        court_started = time.perf_counter()
        add_court_metrics(shots, player_frames, observed_balls, court_map, game_summary)
        if type_by_distance(shots, player_frames, court_map) and game_summary is not None:
            # A shot retyped as a finish at the rim is scored (contest only) and measured
            # (where the shooter's path passes the basket) as one.
            game_summary = analyze_game_shots(shots, player_frames, observed_balls, fps, width / height,
                                              min_torso=10 / height)
            add_court_metrics(shots, player_frames, observed_balls, court_map, game_summary)
        add_flight_metrics(shots, observed_balls, court_map, scoring_rim)
        if output_dir is not None:
            # Smoothed per-player floor trajectories; saved for review, not used by any shot metric.
            trajectories = floor_trajectories(player_frames, court_map, cut_frames)
            (output_dir / "court.json").write_text(json.dumps({**court_json(court_map),
                                                               "trajectories": trajectories_json(trajectories)}))
        court_seconds += time.perf_counter() - court_started
    view, view_confidence = classify_view(poses, aspect_ratio=width / height)
    if game_mode:
        view, view_confidence = profile, 0.0  # User-selected profile, not inferred calibration.
    return {"observed_balls": observed_balls, "handler_method": handler_method, "stitched": stitched,
            "identities": identities,
            "detected_rims": detected_rims, "rim_stats": rim_stats, "scoring_rim": scoring_rim,
            "rim_source": rim_source, "shots": shots, "game_summary": game_summary, "court_map": court_map,
            "view": view, "view_confidence": view_confidence, "court_seconds": court_seconds,
            "outcome_features": outcome_features, "verifier_features": verifier_features}


def save_scoring_inputs(inputs: dict, path: Path) -> None:
    """Save ``score_clip`` inputs; the review-only drawn poses are left out."""
    frames = [{k: v for k, v in f.items() if k != "drawn_poses"} for f in inputs["player_frames"]]
    with gzip.open(path, "wb", compresslevel=3) as handle:
        pickle.dump({**inputs, "player_frames": frames}, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_scoring_inputs(path: Path) -> dict:
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


def _analyze_video(input_path: Path, output_dir: Path, rim: tuple[float, float, float, float] | None,
                  progress: Callable[[float, str], None] | None = None,
                  mode: str = "form", handedness: str = "right", camera: str = "courtside",
                  court: list[list[float]] | None = None, rim_frame: int | None = None,
                  rim_time_s: float | None = None, pose_model: str = "yolo26s-pose",
                  court_landmarks: dict | None = None, auto_court: bool = False,
                  court_standard: str = "nba", speed: str | None = None) -> dict:
    if mode not in {"form", "form_match", "one_on_one"} or handedness not in {"left", "right"}:
        raise ValueError("Invalid analysis mode or shooting hand")
    if court_standard not in STANDARDS:
        raise ValueError(f"Court standard must be one of: {', '.join(STANDARDS)}.")
    report = progress or (lambda _value, _message: None)
    profile = camera_profile(camera)
    # Game analysis only: form modes always run in full.
    speed = resolve_speed(speed, profile) if mode == "one_on_one" else Speed()
    court, court_ignored = _applied_court(validate_court(court), mode, profile)
    game_mode = mode == "one_on_one"
    stage_times = {}
    stage_started = time.perf_counter()
    report(0.02, "Loading local vision models")
    pose_path = (None if game_mode else _ensure_model(MATCH_POSE_MODEL, MATCH_POSE_MODEL_URL)
                 if mode == "form_match" else ensure_pose_model())
    device = _device()
    game_pose_path = None
    pose_fallback = None
    loaded_models: list[str] = []
    if game_mode:
        game_pose_path, game_pose_model, pose_fallback = _game_pose_model(pose_model, loaded_models)
        pose_fallback_calls_before = getattr(game_pose_model, "fallback_calls", 0)
        report(.04, f"Pose model loaded: {Path(game_pose_path).name}")
    configured_ball_model = os.environ.get("BALLFORM_YOLO_MODEL")
    ball_model = ball_detector_fallback = None
    # One detector file for every session of the job (full frame, crops, prefetch, hoop search).
    detector_path, fixed_detector_fallback = (None, None) if configured_ball_model else _job_detector_path(mode, profile)
    if not configured_ball_model:
        # Form mode reads the ball and the rim from the basketball-trained detector too. The
        # generic COCO sports-ball class it used before lost the ball in flight on gym
        # footage (docs/form-validation.md); it remains the fallback when the detector
        # cannot be loaded, and what BALLFORM_YOLO_MODEL selects.
        try:
            ball_model_path, ball_model = _basketball_detector("ball", loaded_models, path=detector_path)
        except Exception as exc:
            if game_mode:
                raise
            ball_detector_fallback = f"{type(exc).__name__}: {exc}"
    if ball_model is None:
        ball_model_path = configured_ball_model or str(_ensure_model(BALL_MODEL, BALL_MODEL_URL))
        ball_model = _shared_model(("yolo", ball_model_path), lambda: YOLO(ball_model_path), loaded_models)
    pipeline_request = _pipeline_request()
    pipeline_depth = (3 if game_mode and isinstance(ball_model, BasketballDetector)
                      and ball_model.backend in {"coreml", "mlx"} and device == "mps" else 1) if pipeline_request == "auto" else int(pipeline_request)
    prefetch_detector = None
    pipeline_fallback = None
    # Form mode overlaps the detector with the pose model too (app/form_loop.py). It has no
    # side crops, so the one detector session serves the second thread.
    form_overlap = (not game_mode and isinstance(ball_model, BasketballDetector)
                    and (pipeline_depth == 2 or (pipeline_request == "auto" and ball_model.backend in {"coreml", "mlx"})))
    form_schedule = IdleSchedule(_form_idle_stride()) if form_overlap and _form_idle_stride() > 1 else None
    form_memo = None
    form_detectors = [ball_model]
    if form_overlap:
        pipeline_depth = 2
        sessions = _form_detectors()
        if sessions == "2" or (sessions == "auto" and form_schedule is None):
            # A second session (the one game mode prefetches with) reads the frame after next:
            # one session leaves the GPU idle while its call is on the CPU.
            try:
                form_detectors.append(_basketball_detector("prefetch", loaded_models, backend=ball_model.backend, path=detector_path)[1])
                pipeline_depth = 3
            except Exception as exc:
                if sessions == "2":
                    raise
                pipeline_fallback = f"Second detector session initialization failed: {type(exc).__name__}: {exc}"
                logging.warning("%s; reading one frame ahead", pipeline_fallback, exc_info=True)
        if os.environ.get("BALLFORM_FORM_REUSE", "1") != "0":
            form_memo = DetectionMemo.for_clip(input_path, ball_model)
    elif pipeline_depth >= 2:
        if not game_mode or not isinstance(ball_model, BasketballDetector):
            raise ValueError("Two-frame inference requires the basketball-trained game detector.")
        try:
            # A second session is owned by the prefetch worker; the first session
            # remains available for side crops on the current frame.
            _, prefetch_detector = _basketball_detector("prefetch", loaded_models, backend=ball_model.backend, path=detector_path)
        except Exception as exc:
            if pipeline_request in {"2", "3"}:
                raise
            pipeline_fallback = f"Prefetch detector initialization failed: {type(exc).__name__}: {exc}"
            logging.warning("%s; analyzing one frame at a time", pipeline_fallback, exc_info=True)
            pipeline_depth = 1
    for session in (ball_model, prefetch_detector):
        if isinstance(session, BasketballDetector):
            session.use_engines()          # BALLFORM_BALL_ENGINES, read per job
    static_ball_filter = static_ball_filter_enabled(profile) and game_mode
    court_vision = CandidateCourtVision(game_pose_model, ball_model, device, profile, court,
                                        static_filter=StaticBallFilter() if static_ball_filter else None,
                                        speed=speed) if game_mode else None
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError("OpenCV could not decode this video. Try exporting it as H.264 MP4.")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 64 or height < 64 or total < 3:
        capture.release()
        raise ValueError("The uploaded video is empty or too small to analyze.")
    calibration = None
    if court_landmarks is not None and game_mode:
        # Fit before the long frame loop so an unusable marking fails fast.
        court_landmarks, calibration = fit_calibration(court_landmarks, width, height)
    # Preserve more release/contest detail than the original 15 FPS pipeline.
    stride = speed.stride(fps)
    analyzed_fps = fps / stride
    # Which frames are analyzed: every stride-th, or fewer while the ball is not in play.
    pace = Pace(speed, fps)
    ahead = None
    stage_times["model_loading_and_setup"] = time.perf_counter() - stage_started
    # Long footage: a detector-only scan finds where a shot can be, and the frame loop below
    # reads only those windows (app/windows.py). None on shorter clips, which run as before.
    frame_windows = scan_report = None
    if shot_windows.applies(game_mode, total / fps, isinstance(ball_model, BasketballDetector), profile):
        stage_started = time.perf_counter()
        report(.02, "Scanning the video for shots")
        scanned, scan_report = shot_windows.scan(
            input_path, ball_model, fps, stride,
            progress=lambda done: report(.02 + .03 * done, "Scanning the video for shots"), aspect=width / height)
        frame_windows, coverage = shot_windows.find(scanned, scan_report["frames_read"], fps, width / height, stride,
                                                    fixed_camera=profile in COURT_PROFILES)
        scan_report.update(coverage)
        stage_times["scan"] = time.perf_counter() - stage_started
    # Without landmarks from the page, calibrate from frames across the clip, fitted in other
    # processes while the frame loop runs (court_detect.ClipCalibration).
    clip_calibration = (ClipCalibration(input_path, total, fps, width, height, court_standard, stride,
                                        frames=shot_windows.calibration_frames(frame_windows, total, fps, stride)
                                        if frame_windows is not None else None)
                        if auto_court and game_mode and calibration is None else None)
    court_auto = None

    options = None if game_mode else mp.tasks.vision.PoseLandmarkerOptions(
        # Explicit CPU delegate avoids MediaPipe attempting to create a Metal/OpenGL
        # context in a headless web-server process on macOS.
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(pose_path),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1, min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45, min_tracking_confidence=0.45,
    )
    balls: list[Detection] = []
    poses: list[PoseFrame] = []
    player_frames: list[dict] = []
    # Every ball candidate per analyzed frame (app/ball_select.py), so a replay can choose again.
    ball_candidates: dict[int, list[tuple[float, float, float, float, int]]] = {}
    flows: dict[int, dict[str, float]] = {}
    flow_rims: dict[int, tuple[float, float, float, float] | None] = {}
    previous_ball: Detection | None = None
    prior_ball: Detection | None = None
    previous_gray: np.ndarray | None = None
    processed = 0
    cut_frames = []
    cut_detector = CutDetector() if game_mode else None
    raw_people_counts = []
    tracked_rims: dict[int, tuple[float, float, float, float]] = {}
    rim_tracking_lost = False
    rim_marked = rim is not None
    # Game mode reads the detector's rim class on every frame during the loop;
    # form mode, whose loop does not run that detector, samples a fixed box.
    auto_rim = (game_mode or isinstance(ball_model, BasketballDetector)) and not rim_marked
    rim_detection_error = None
    # Fixed-camera hoops from zoomed tiles, used on frames whose full view shows no rim.
    fallback_rims: list[tuple[float, tuple[float, float, float, float]]] = []
    rim_tile_search = None
    form_rims: list[tuple[float, tuple[float, float, float, float]]] = []
    shooter: tuple[float, float, float, float] | None = None
    pose_window: tuple[int, int, int, int] | None = None
    stage_started = time.perf_counter()
    if profile == "moving" and rim:
        report(.06, "Tracking the marked rim forward and backward")
        tracked_rims, rim_tracking_lost = track_marked_rim(
            input_path, rim, (rim_frame if rim_frame is not None else
                              round((rim_time_s or 0.0) * fps)), width, height, total)
    elif not auto_rim and not game_mode and rim is None:
        report(.06, "Looking for the rim")
        try:
            rim = detect_fixed_rim(input_path, _basketball_detector("ball", loaded_models, path=detector_path)[1])
        except Exception as exc:  # The rim is optional; analysis continues without outcomes.
            rim_detection_error = f"{type(exc).__name__}: {exc}"
            logging.warning("Rim detection failed for %s; continuing without make/miss", input_path, exc_info=True)
    elif auto_rim and profile in COURT_PROFILES:
        report(.06, "Looking for the hoop")
        try:
            fallback_rims, rim_tile_search = (form_memo.hoop_search if form_memo else fixed_hoop_candidates)(
                input_path, _basketball_detector("ball", loaded_models, path=detector_path)[1])
        except Exception as exc:  # Per-frame detection still runs without it.
            rim_detection_error = f"{type(exc).__name__}: {exc}"
            logging.warning("Hoop search failed for %s; relying on per-frame detection", input_path, exc_info=True)
    stage_times["rim_tracking"] = time.perf_counter() - stage_started
    pose_tracker = PoseTracker(width / height, max_gap_frames=max(3, round(fps * .7)))
    handler_tracker = BallHandlerTracker(width / height) if game_mode else None
    prefetch_ball_seconds = 0.0
    prefetched_frames = 0
    form_pose_seconds = 0.0
    prefetch_waits: dict[int, float] = {}
    # Seconds of the frame loop's own thread per stage; the stages it waits in say what bounds it.
    loop_seconds: dict[str, float] = defaultdict(float)
    stage_started = time.perf_counter()
    with ExitStack() as resources:
        resources.callback(capture.release)
        if court_vision:
            resources.callback(court_vision.close)
        if clip_calibration:
            resources.callback(clip_calibration.close)
        landmarker = None if game_mode else resources.enter_context(mp.tasks.vision.PoseLandmarker.create_from_options(options))
        # BALLFORM_BALL_ENGINES=gpu+ne (an experiment): two read-ahead threads, one per detector engine.
        prefetch_threads = 2 if getattr(prefetch_detector, "wide_engines", "gpu") in {"gpu+ne", "gpu+ne-spare"} else 1
        prefetch_executor = (resources.enter_context(ThreadPoolExecutor(max_workers=prefetch_threads,
                                                                        thread_name_prefix="ballform-next-frame"))
                             if prefetch_detector else None)
        def look_ahead(source):
            """The speed setting's read-ahead (app/lookahead.py): the idle rate's frames are
            detected ahead and the frame loop runs at full rate from before each possible shot
            they show. None when the lever is off or there is no detector thread to run it."""
            if not (speed.lookahead and pace.adaptive and court_vision and frame_windows is None
                    and prefetch_detector is not None and prefetch_executor is not None):
                return None
            reader = lookahead.Ahead(source, prefetch_detector, prefetch_executor, fps, stride,
                                     pace.idle_stride, width / height)
            pace.planned = reader.planned
            return reader

        if form_overlap:
            frames = form_frames(
                capture, stride, DetectorPool(form_detectors, form_memo).detect,
                resources.enter_context(ThreadPoolExecutor(max_workers=len(form_detectors),
                                                           thread_name_prefix="ballform-form-detector")),
                form_schedule, prefetch_waits, ahead=len(form_detectors))
            resources.callback(frames.close)   # stops the decoder before the capture is released
        elif court_vision and pipeline_depth >= 3 and not pace.active:
            # Decoding, the gray and Lab conversions and the detector run ahead on other threads.
            frames = _FrameFeed(capture, stride, prefetch_detector, prefetch_executor, prefetch_waits,
                                gray=True, lab=True, windows=frame_windows,
                                ahead=int(os.getenv("BALLFORM_READ_AHEAD") or 0) or 1 + prefetch_threads,
                                after_detect=court_vision.begin_pose)
            resources.callback(frames.close)
        elif court_vision and pipeline_depth >= 3:
            # A speed setting chooses the frames from what the earlier ones showed (speed.Pace),
            # so only the decoding runs ahead; the choice is made in order, as without the thread.
            decoder = _ReadAhead(capture)
            resources.callback(decoder.close)
            ahead = look_ahead(decoder)
            frames = _sampled_frames(ahead or decoder, stride, prefetch_detector, prefetch_executor, prefetch_waits,
                                     keep=pace.keep, windows=frame_windows, known=ahead.known if ahead else None)
        else:
            ahead = look_ahead(capture)
            frames = _sampled_frames(ahead or capture, stride, prefetch_detector, prefetch_executor, prefetch_waits,
                                     keep=pace.keep if pace.active else None, windows=frame_windows,
                                     known=ahead.known if ahead else None)
        # Game mode: the frame whose detection has been started and not yet collected.
        waiting: dict | None = None

        def collect(entry: dict) -> None:
            """Wait for a started frame's poses and ball."""
            nonlocal previous_ball, prior_ball
            lap = time.perf_counter()
            trace.mark("collect.enter", entry["frame"])
            players, landmark_maps, ball = court_vision.finish(entry.pop("job"))
            entry.update(players=players, landmark_maps=landmark_maps, ball=ball,
                         possession=court_vision.possession, unposed=court_vision.unposed,
                         rims=court_vision.rims, events=court_vision.events)
            ball_candidates[entry["frame"]] = court_vision.ball_candidates
            raw_people_counts.append(court_vision.raw_people)
            if ball:
                balls.append(ball)
                prior_ball = previous_ball
                previous_ball = ball
            pace.observe(entry["frame"], ball, [box for _, box in court_vision.rims] + entry.pop("hoops"),
                         court_vision.events, width / height)
            loop_seconds["vision_finish"] += time.perf_counter() - lap
            trace.mark("collect.leave", entry["frame"])

        def record(entry: dict) -> None:
            """A collected frame's CPU work: appearance, identities, the handler and net flow."""
            nonlocal processed
            lap = time.perf_counter()
            trace.mark("record.enter", entry["frame"])
            frame, players, ball = entry["image"], entry["players"], entry["ball"]
            lab = entry["lab"]
            if lab is None and players:
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            for pose, look in zip(players, body_looks(lab, players) if players else ()):
                pose.appearance, pose.look = jersey_descriptor(frame, pose, lab), look
            loop_seconds["appearance"] += (after_look := time.perf_counter()) - lap
            trace.mark("record.appearance_done", entry["frame"])
            pose_tracker.update(players)
            poses.extend(players)
            handler = handler_tracker.update(players, ball, entry["time_s"])
            player_frames.append({"frame": entry["frame"], "time_s": entry["time_s"], "players": players,
                                  "handler": handler, "ball": ball,
                                  "possession": entry["possession"], "unposed": entry["unposed"],
                                  "rims": entry["rims"] or fallback_rims, "events": entry["events"],
                                  # Drawn in the review pass, which decodes the source again.
                                  "drawn_poses": entry["landmark_maps"]})
            loop_seconds["tracking"] += (after_tracking := time.perf_counter()) - after_look
            # Below 30 fps, against the skipped frame one 30 fps step back (speed.Pace).
            one_step_back = pace.before.pop(entry["frame"], None)
            flows[entry["frame"]] = _net_flow(entry["previous_gray"] if one_step_back is None
                                              else cv2.cvtColor(one_step_back, cv2.COLOR_BGR2GRAY),
                                              entry["gray"], entry["frame_rim"])
            loop_seconds["net_flow"] += time.perf_counter() - after_tracking
            trace.mark("record.leave", entry["frame"])
            processed += 1
            if processed % 5 == 0:
                report(min(.88, .08 + .78 * entry["frame"] / max(1, total)),
                       f"Analyzing frame {entry['frame']:,} of {total:,}")

        frame_no = -1
        next_window = 1  # the window whose first frame is still to come (long footage)
        window_cuts: set[int] = set()  # the frames at which a window started
        frames = _timed(frames, loop_seconds, "frame_wait")
        while True:
            # Game mode collects the previous frame before the next one is asked for: a speed
            # setting chooses that frame from what the previous one showed.
            if waiting:
                collect(waiting)
            item = next(frames, None)
            if item is None:
                break
            frame_no, frame, prefetched_objects, prefetch_seconds, *prepared = item
            trace.mark("frame.got", frame_no)
            if prefetched_objects is not None:
                prefetched_frames += 1
                prefetch_ball_seconds += prefetch_seconds
            time_s = frame_no / fps
            gray, lab, begun_pose = prepared or (None, None, None)
            if gray is None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame_windows and next_window < len(frame_windows) and frame_no >= frame_windows[next_window][0]:
                # The first frame of a new window of long footage: everything tracked from frame
                # to frame starts over, as it does at a camera cut, and scoring treats the window
                # as its own shot of the camera. The last window's final frame, already collected,
                # gets its identities first.
                while next_window < len(frame_windows) and frame_no >= frame_windows[next_window][0]:
                    next_window += 1
                if waiting:
                    record(waiting)
                    waiting = None
                cut_frames.append(frame_no)
                window_cuts.add(frame_no)
                cut_detector = CutDetector()
                pose_tracker.reset()
                handler_tracker.reset()
                previous_ball = prior_ball = previous_gray = None
                court_vision.rims = []
                if court_vision.static_filter:
                    court_vision.static_filter.reset()
                if court_vision.hoops:
                    court_vision.hoops.reset()
            frame_rim = tracked_rims.get(frame_no) if profile == "moving" else rim
            if court_vision:
                # The previous frame has been collected; this one is started, and only then is
                # the previous frame's CPU work done, while the Neural Engine and the GPU work
                # on this one. What starting a frame reads (the ball, the hoops, the static-ball
                # history, a cut) is settled by then; identities are not read by it.
                lap = time.perf_counter()
                cut_frame = cut_detector.observe(frame_no, gray)
                if cut_frame is not None:
                    previous_ball = None
                    prior_ball = None
                    if court_vision.static_filter:
                        court_vision.static_filter.reset()
                    if court_vision.hoops:
                        court_vision.hoops.reset()
                # The rims the detector saw on the previous analyzed frame.
                seen_rims = court_vision.rims
                if auto_rim and (seen_rims or fallback_rims):
                    frame_rim = xywh(max(seen_rims or fallback_rims)[1])
                flow_rims[frame_no] = frame_rim
                hoops = [box for _, box in fallback_rims]
                if frame_rim:
                    hoops.append((frame_rim[0], frame_rim[1], frame_rim[0] + frame_rim[2], frame_rim[1] + frame_rim[3]))
                loop_seconds["cut_detection"] += (after_cut := time.perf_counter()) - lap
                entry = {"frame": frame_no, "time_s": time_s, "image": frame, "gray": gray, "lab": lab,
                         "previous_gray": previous_gray, "frame_rim": frame_rim, "hoops": hoops,
                         "job": court_vision.start(frame, frame_no, time_s, previous_ball, prior_ball,
                                                   prefetched_objects=prefetched_objects, rims=hoops,
                                                   **({"begun_pose": begun_pose} if begun_pose else {}))}
                loop_seconds["vision_start"] += time.perf_counter() - after_cut
                trace.mark("start.done", frame_no)
                previous_gray = gray
                if waiting:
                    record(waiting)
                if cut_frame is not None:
                    # After the previous frame has its identities: a cut is confirmed late, so
                    # the frames since it are tracked again.
                    cut_frames.append(cut_frame)
                    _retrack_since_cut(player_frames, cut_frame, pose_tracker)
                    handler_tracker.reset()
                waiting = entry
                continue
            # Form mode. The rims the detector saw on the previous analyzed frame.
            if auto_rim and (form_rims or fallback_rims):
                frame_rim = xywh(max(form_rims or fallback_rims)[1])
            flow_rims[frame_no] = frame_rim
            players = []
            landmark_maps = []
            x1, y1, x2, y2 = 0, 0, width, height
            if isinstance(ball_model, BasketballDetector):
                # Read a frame ahead on the detector's thread, or here when not overlapped.
                # None: a frame the idle schedule skipped, which keeps the last rims and shooter.
                objects = prefetched_objects if form_overlap else ball_model.detect(frame) or []
                ball = None
                if objects is not None:
                    form_rims = rim_candidates(objects)
                    found = ball_candidates_from([(0, 0, width, height, objects)], width, height, frame_no, time_s)
                    ball = select_ball([candidate for candidate, _, _ in found], previous_ball, prior_ball, frame_no, time_s)
                    shooter = _lead_player(objects, shooter) or shooter
                if shooter is not None:
                    pose_window = x1, y1, x2, y2 = _pose_window(shooter, pose_window, width, height)
            else:
                ball = _track_ball(ball_model, frame, previous_ball, prior_ball, frame_no, time_s, width, height)
            rgb = np.ascontiguousarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
            pose_started = time.perf_counter()
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(time_s * 1000))
            form_pose_seconds += time.perf_counter() - pose_started
            for pose_landmarks in result.pose_landmarks:
                # Back from the crop to fractions of the whole frame.
                landmark_map = {i: ((x1 + float(v.x) * (x2 - x1)) / width, (y1 + float(v.y) * (y2 - y1)) / height,
                                    float(v.visibility or 0)) for i, v in enumerate(pose_landmarks)}
                landmark_maps.append(landmark_map)
                players.append(PoseFrame(frame_no, time_s, {name: landmark_map[idx] for idx, name in POSE_NAMES.items()}))
            if form_schedule:
                form_schedule.observe(time_s, players[0].landmarks if players else None, ball, objects is not None)
            poses.extend(players)
            player_frames.append({"frame": frame_no, "time_s": time_s, "players": players,
                                  "handler": None, "ball": ball,
                                  "possession": [], "unposed": [],
                                  "rims": form_rims or fallback_rims,
                                  "events": [],
                                  # Drawn in the review pass, which decodes the source again.
                                  "drawn_poses": landmark_maps})
            if ball:
                balls.append(ball)
                prior_ball = previous_ball
                previous_ball = ball
            # Below 30 fps, against the skipped frame one 30 fps step back (speed.Pace).
            one_step_back = pace.before.pop(frame_no, None)
            flows[frame_no] = _net_flow(previous_gray if one_step_back is None
                                        else cv2.cvtColor(one_step_back, cv2.COLOR_BGR2GRAY), gray, frame_rim)
            previous_gray = gray
            processed += 1
            if processed % 5 == 0:
                report(min(.88, .08 + .78 * frame_no / max(1, total)), f"Analyzing frame {frame_no:,} of {total:,}")
        if waiting:
            record(waiting)
        # Read now: from here on another analysis may be using the shared models (FRAME_LOOP_DONE).
        pose_fallback_calls = (getattr(game_pose_model, "fallback_calls", 0) - pose_fallback_calls_before
                               if game_mode else None)
        report(FRAME_LOOP_DONE, "Frames analyzed")
        if clip_calibration:
            waited = time.perf_counter()
            report(.88, "Calibrating the court from frames across the clip")
            court_auto, court_landmarks, calibration = _clip_court(clip_calibration, width, height)
            stage_times["court_auto_calibration_wait"] = time.perf_counter() - waited
    stage_times["frame_processing"] = (time.perf_counter() - stage_started
                                       - stage_times.get("court_auto_calibration_wait", 0.))
    stage_started = time.perf_counter()
    inputs = {"fps": fps, "width": width, "height": height, "total": total, "frame_no": frame_no,
              "analyzed_fps": analyzed_fps, "stride": stride, "mode": mode, "handedness": handedness,
              "profile": profile, "rim": rim, "rim_marked": rim_marked, "auto_rim": auto_rim,
              "tracked_rims": tracked_rims, "cut_frames": cut_frames, "balls": balls, "poses": poses,
              "player_frames": player_frames, "flows": flows, "flow_rims": flow_rims,
              "calibration": calibration, "court_landmarks": court_landmarks, "game_mode": game_mode,
              # Optional: runs saved before 2026-11-06 lack it, and scoring does not read it.
              "ball_candidates": ball_candidates}
    if frame_windows is not None:
        inputs["windows"] = frame_windows
        inputs["window_cuts"] = sorted(window_cuts)
    if os.environ.get("BALLFORM_SAVE_SCORING_INPUTS"):
        # Saved before scoring mutates identities, so a replay starts from the same state.
        save_scoring_inputs(inputs, output_dir / SCORING_INPUTS)
    scored = score_clip(inputs, output_dir, input_path, report)
    (observed_balls, handler_method, stitched, detected_rims, rim_stats, scoring_rim, rim_source, shots,
     game_summary, court_map, view, view_confidence) = (
        scored[k] for k in ("observed_balls", "handler_method", "stitched", "detected_rims", "rim_stats",
                            "scoring_rim", "rim_source", "shots", "game_summary", "court_map", "view",
                            "view_confidence"))
    if scored["court_seconds"] is not None:
        stage_times["court_calibration"] = scored["court_seconds"]
    stage_times["scoring_and_observations"] = time.perf_counter() - stage_started

    report(.92, "Rendering review video")
    stage_started = time.perf_counter()
    # At an adaptive rate the review shows the frames of the idle rate, which are evenly spaced.
    review_frames = ([f for f in player_frames if f["frame"] % pace.idle_stride == 0] if pace.adaptive
                     else player_frames)
    review_encoder = _render_review_video(
        input_path, output_dir / "annotated.mp4", pace.idle_stride, shots, review_frames,
        fps / pace.idle_stride, fps, scoring_rim,
        handedness, label_players=game_mode, court_map=court_map,
        court_polygon=np.rint(np.asarray(court) * (width, height)).astype(np.int32) if court else None,
        windows=frame_windows)
    stage_times["review_video"] = time.perf_counter() - stage_started
    if court_vision:
        stage_times["pose_inference_and_readback"] = court_vision.timing_seconds["pose"]
        stage_times["ball_inference_and_readback"] = court_vision.timing_seconds["ball"] + prefetch_ball_seconds
        stage_times["prefetched_full_ball_inference"] = prefetch_ball_seconds
        stage_times["vision_wall_time"] = court_vision.timing_seconds["total"]
    side_crop_waits = court_vision.side_crop_waits if court_vision else {}
    pipeline_waits = {
        "prefetched_full_ball": _wait_summary(list(prefetch_waits.values())),
        "side_ball_crops": _wait_summary(list(side_crop_waits.values())),
        "side_crop_ball_candidates": sum(court_vision.side_crop_ball_candidates.values()) if court_vision else 0,
        "side_crop_selected_frames": sum(court_vision.side_crop_ball_selected.values()) if court_vision else 0,
        "combined_wait_seconds": round(sum(prefetch_waits.values()) + sum(side_crop_waits.values()), 3),
        "fraction_of_frame_processing": round(
            (sum(prefetch_waits.values()) + sum(side_crop_waits.values())) /
            max(stage_times["frame_processing"], 1e-9), 3),
    }
    if game_mode:
        (output_dir / "pipeline_timing.json").write_text(json.dumps({
            "note": "Waits measure only time the frame thread blocked on an inference result. "
                    "Zero means the worker finished before its result was needed.",
            "frames": [{"frame": f["frame"],
                        "prefetched_full_ball_wait_ms": round(prefetch_waits.get(f["frame"], 0) * 1000, 2),
                        "side_ball_crops_wait_ms": round(side_crop_waits.get(f["frame"], 0) * 1000, 2),
                        "side_ball_crops_triggered": f["frame"] in side_crop_waits,
                        "side_ball_candidates": court_vision.side_crop_ball_candidates.get(f["frame"], 0),
                        "selected_ball_from_side_crop": court_vision.side_crop_ball_selected.get(f["frame"], False)}
                       for f in player_frames],
        }, indent=2))
    # A window's first frame is in cut_frames for scoring; the report counts the camera's cuts.
    camera_cuts = [f for f in cut_frames if f not in window_cuts] if frame_windows else cut_frames
    result = {
        "video": {"duration_s": round(total / fps, 2), "fps": round(fps, 2), "resolution": f"{width}×{height}",
                  "analyzed_fps": round(analyzed_fps, 2)},
        "camera_view": view, "camera_view_confidence": round(view_confidence, 2),
        "mode": mode, "handedness": handedness, "game_summary": game_summary,
        # The speed setting and every lever it ran with (app/speed.py).
        "analysis_speed": {**speed.to_dict(), "idle_stride": pace.idle_stride, "stride": stride,
                           "frames_analyzed": processed,
                           # False on a fixed camera asked for a faster setting: it ran in full.
                           "setting_applied": speed.name == "accurate" or profile in MEASURED_PROFILES,
                           "frames_added_while_ball_in_play": pace.extra_frames,
                           **({"looked_ahead": {**ahead.report(), "frames_added_in_planned_stretches": pace.planned_frames}}
                              if ahead else {})} if game_mode else None,
        "camera_profile": profile, "court_polygon": court, "court_polygon_ignored": court_ignored,
        "court_calibration": _court_summary(court_map, court_landmarks, fps) if court_map else None,
        "court_auto_calibration": court_auto,
        "vision": {"pose_model": Path(game_pose_path).name if game_pose_path else pose_path.name,
                   "pose_model_requested": pose_model if game_mode else None,
                   "pose_model_choice": pose_model if game_mode else None,
                   "ball_model": Path(ball_model_path).name, "ball_model_sha256": _model_digest(ball_model_path),
                   # The fixed-camera detector, when the job ran it: "published" (the pinned
                   # download) or "local" (another file at that path). Otherwise why it did not.
                   "fixed_ball_model": None if detector_path is None or os.environ.get("BALLFORM_BALL_MODEL") else (
                       "published" if _model_sha256(ball_model_path) == FIXED_MODEL_SHA256 else "local"),
                   "fixed_ball_model_fallback": fixed_detector_fallback,
                   "device": device,
                   "ball_device": ({"coreml": f"coreml_{ball_model.compute_units}_requested", "mlx": "gpu_mlx_metal"}.get(ball_model.backend, "cpu"))
                   if isinstance(ball_model, BasketballDetector) else device,
                   "ball_backend": ball_model.backend if isinstance(ball_model, BasketballDetector) else "ultralytics",
                   "ball_backend_requested": ball_model.requested_backend if isinstance(ball_model, BasketballDetector) else None,
                   "ball_backend_fallback": ball_model.fallback_reason if isinstance(ball_model, BasketballDetector) else ball_detector_fallback,
                   "ball_execution_providers": ball_model.providers if isinstance(ball_model, BasketballDetector) else None,
                   "models_loaded_this_job": loaded_models,
                   "pose_backend": court_vision.pose_model.backend if court_vision else "mediapipe",
                   "pose_backend_requested": os.environ.get("BALLFORM_POSE_BACKEND", "auto") if game_mode else None,
                   "pose_backend_fallback": pose_fallback,
                   "side_crop_pose_units": getattr(court_vision.pose_model, "side_units", None) if court_vision else None,
                   "pose_calls_on_torch_fallback": pose_fallback_calls,
                   "frame_pipeline_depth": pipeline_depth,
                   "static_ball_filter": {"enabled": static_ball_filter,
                                          "forced_side_crop_frames": court_vision.forced_side_crop_frames,
                                          "changed_choice_frames": court_vision.static_choice_frames}
                   if court_vision else None,
                   "frame_pipeline_requested": pipeline_request,
                   "frame_pipeline_fallback": pipeline_fallback,
                   "prefetch_ball_backend": prefetch_detector.backend if prefetch_detector else None,
                   "ball_engines": {"wide_frames": getattr(prefetch_detector, "wide_engines", "gpu"),
                                    "wide_calls": getattr(prefetch_detector, "wide_calls", 0),
                                    "neural_engine_calls": getattr(prefetch_detector, "wide_ne_calls", 0),
                                    "pose_units": getattr(court_vision.pose_model, "compute_units", None),
                                    "pose_exports": os.environ.get("BALLFORM_POSE_EXPORTS") or None}
                   if court_vision and prefetch_detector else None,
                   "prefetch_ball_fallback": prefetch_detector.fallback_reason if prefetch_detector else None,
                   "input_size": court_vision.imgsz if court_vision else 640,
                   "ball_input_size": 640 if isinstance(ball_model, BasketballDetector) else (court_vision.imgsz if court_vision else 640),
                   "broadcast_role_filter": bool(isinstance(ball_model, BasketballDetector) and profile == "moving"),
                   "overlapping_crops": bool(court_vision and court_vision.tiled),
                   "ball_crops_overlapped_with_pose": bool(court_vision and court_vision.ball_crop_overlap_frames)},
        "right_handed": handedness == "right", "shots": [shot.to_dict() for shot in shots],
        "diagnostics": {"pose_frames": sum(bool(p["players"]) for p in player_frames),
                        "two_player_frames": sum(len(p["players"]) == 2 for p in player_frames),
                        "multi_player_frames": sum(len(p["players"]) > 2 for p in player_frames),
                        "max_players_visible": max((len(p["players"]) for p in player_frames), default=0),
                        "max_people_detected": max(raw_people_counts, default=0),
                        "scene_cuts": len(camera_cuts), "scene_cut_times_s": [round(f / fps, 3) for f in camera_cuts],
                        "court_filtered": court is not None,
                        "ball_detections": len(observed_balls),
                        "handler_observed_frames": sum(f["handler"] is not None and f["handler"].source == "observed"
                                                       for f in player_frames),
                        "handler_method": handler_method if game_mode else None,
                        "tracks_stitched": len(stitched) if game_mode else None,
                        "tracks_split": scored["identities"]["split"] if game_mode else None,
                        "tracks_rejoined": scored["identities"]["rejoined"] if game_mode else None,
                        "handler_differs_from_online_frames": sum(
                            (f["handler"].track_id if f["handler"] else None)
                            != (f["handler_online"].track_id if f["handler_online"] else None)
                            for f in player_frames) if game_mode else None,
                        "handler_held_frames": sum(f["handler"] is not None and f["handler"].source == "held"
                                                   for f in player_frames),
                        "rim_marked": rim_marked,
                        "rim_source": rim_source,
                        "rim_detected_frames": (len(detected_rims) - rim_stats.get("static_hoop_frames", 0) if auto_rim
                                                else 1 if rim_source == "detected" else 0),
                        "rim_other_hoop_tracks": rim_stats.get("other_hoop_tracks"),
                        # Frames given a fixed camera's static hoop box where its track had none
                        # (not counted in rim_detected_frames, which keeps its old meaning).
                        "rim_static_hoop_frames": rim_stats.get("static_hoop_frames"),
                        "rim_detection_error": rim_detection_error,
                        "rim_tile_search": rim_tile_search,
                        # Fixed cameras: source-resolution crops around a steady hoop and the
                        # predicted ball (app/native_crops.py).
                        "native_crops": {"frames": court_vision.native_crop_frames,
                                         "crops": court_vision.native_crops,
                                         "ball_selected_frames": court_vision.native_ball_selected_frames,
                                         "rim_frames": court_vision.native_rim_frames}
                                        if court_vision and court_vision.hoops is not None else None,
                        "rim_tracking_frames": len(tracked_rims),
                        "rim_tracking_lost": rim_tracking_lost,
                        "pose_predict_calls": court_vision.pose_predict_calls if court_vision else None,
                        "pose_images": court_vision.pose_images if court_vision else None,
                        "auto_side_pose_images": court_vision.auto_side_pose_images if court_vision else None,
                        "player_view_frames": court_vision.player_view_frames if court_vision else None,
                        "near_ball_crop_frames": court_vision.near_ball_crop_frames if court_vision else None,
                        "ball_view_frames": court_vision.ball_view_frames if court_vision else None,
                        "player_view_mean_zoom": round(court_vision.player_view_zoom / court_vision.player_view_frames, 3)
                                                 if court_vision and court_vision.player_view_frames else None,
                        "ball_crop_overlap_frames": court_vision.ball_crop_overlap_frames if court_vision else None,
                        "parallel_pose_frames": court_vision.parallel_pose_frames if court_vision else None,
                        "prefetched_full_ball_frames": prefetched_frames},
        "performance": {
            "stages_seconds": {name: round(seconds, 2) for name, seconds in stage_times.items()},
            "pipeline_waits": pipeline_waits,
            "frame_loop_thread_seconds": {name: round(seconds, 2) for name, seconds in loop_seconds.items()},
            "review_video_encoder": review_encoder,
            "pipeline_timing_file": "pipeline_timing.json" if game_mode else None,
            "timing_note": "Pose and ball times are sums of inference work and can overlap each other and adjacent frames; do not add them to wall times. Vision wall time excludes prefetched full-frame detection. GPU timing includes tensor readback.",
        },
        "limitations": [
            "Angles and distances are 2D image-plane estimates, not calibrated 3D measurements.",
            "Make/miss is inferred from visible ball/rim geometry: a make needs the ball to drop through the middle of the rim on its first arrival and not bounce back up. A ball bouncing off the rim, crossing over its edge and falling on beside it, or followed by a tip or putback that goes in is called missed; a ball that hits the rim's edge or drops in only after a rebound, without the rest being seen, is left unknown. Net movement only supports a trajectory that reaches the rim, so a net-only airball is not called a make. On three blind holdouts of NBA broadcast clips (233 shots), 174 of the 190 shots found got a make/miss call and 170 of those 174 were right; the rest were left unknown, mostly where the rim or the attempt's timing was not seen.",
            "Feedback is descriptive and should complement, not replace, coaching judgment.",
            "Shot candidates and outcomes require video review; passes, occlusion and camera movement can cause errors.",
        ],
        "annotated_video": "annotated.mp4",
    }
    if frame_windows is not None:
        # Only present for long footage; shorter clips report exactly what they did before.
        result["windowed"] = {
            "note": "Long footage: a detector-only scan found where a shot could be and only those windows got "
                    "the full analysis. Shot times and frames are the source video's. The review video holds "
                    "the windows one after another; each frame is stamped with its source time.",
            # The review video shows the frames of the idle rate (below 30 fps at a speed setting).
            "windows": shot_windows.timeline(frame_windows, fps, pace.idle_stride),
            "analyzed_frames": len(player_frames),
            "analyzed_share": round(len(player_frames) / max(1, scan_report["frames_without_windows"]), 4)}
        result["diagnostics"]["scan"] = scan_report
        result["limitations"].append(
            f"This video was long enough to be scanned first: {len(frame_windows)} windows covering "
            f"{scan_report['window_seconds']:.0f} s of {total / fps:.0f} s got the full analysis, chosen where the "
            "basketball detector, looking at the whole frame ten times a second, saw the ball at a hoop, a ball in "
            "the basket or, on a fixed camera, a ball going up. A shot it saw none of those for is not in a window "
            "and is not reported, and player identities start over in each window. "
            f"Set {shot_windows.ENV}=0 to analyze every frame.")
    if not game_mode:
        # Detector and pose seconds are work on two threads that overlap; the wait is how long
        # the frame loop stood still for the detector.
        result["performance"]["form_loop"] = {
            "detector_overlapped": form_overlap, "detector_sessions": len(form_detectors), "frames": processed,
            "detector_frames": (prefetched_frames if form_overlap
                                else processed if isinstance(ball_model, BasketballDetector) else 0),
            "detector_seconds": round(prefetch_ball_seconds, 2), "pose_seconds": round(form_pose_seconds, 2),
            "detector_wait_seconds": round(sum(prefetch_waits.values()), 2),
            # Frames whose objects came from an earlier job on the same file (form_loop.DetectionMemo).
            "detector_frames_reused": form_memo.reused if form_memo else 0,
            "idle_stride": form_schedule.stride if form_schedule else 1,
            "detector_frames_skipped_idle": form_schedule.skipped if form_schedule else 0}
    if mode == "form_match":
        tilt = camera_tilt(input_path, poses)
        signatures = shot_signatures(poses, width / height, handedness, tilt or 0.0)
        result["form_match"] = match_players(signatures) or {
            "reps": len(signatures), "matches": [], "notes": [
                "No free throw was measured. Film one shooter from the side with the whole body in frame, from "
                "before the ball comes up until the follow-through drops."
                if not signatures else "No player templates are installed (app/form_db.json is missing)."]}
        result["form_match"]["camera_tilt_deg"] = tilt
        if tilt is None:
            result["form_match"]["notes"].append(
                "Camera tilt could not be checked: no upright edges such as a wall, post or door frame were found "
                "behind the shooter. Lean and arm angle are measured as filmed, so keep the phone level.")
        elif abs(tilt) >= 1.0:
            result["form_match"]["notes"].append(
                f"The camera was tilted {abs(tilt):.1f}°. Lean and arm angle are corrected for it.")
        result["limitations"].append(
            "Player match compares image-plane joint angles and timing of your free throws with templates measured "
            "from side-view broadcast free throws. It describes resemblance, not quality: shooting like a player is "
            "not evidence of shooting better. Camera angle changes the measurements, so film side-on, from the side "
            "opposite the shooting hand.")
    if mode == "one_on_one":
        result["limitations"].extend(game_summary.get("limitations", []))
        if court_ignored:
            result["limitations"].append(court_ignored)
        elif court is None and profile == "moving":
            result["limitations"].append("No playing-area polygon applied. The basketball detector separates players from referees and spectators and can make mistakes.")
        elif court is None:
            result["limitations"].append("No playing-area polygon applied. With this fixed camera, spectators and bench players in view can be counted as players; mark the playing area to exclude them.")
        if profile == "elevated":
            result["limitations"].append("Elevated camera profile is not court calibration. Pans and zooms affect projected trajectories and spacing.")
        if rim_source == "detected":
            result["limitations"].append("The rim was found automatically by the basketball detector on each frame. Outcomes pause where no hoop is detected and restart after camera cuts; if the wrong hoop is chosen, mark the rim to override.")
        elif profile == "moving" and rim_marked:
            result["limitations"].append("Moving-camera outcomes use a user-initialized visual rim tracker. It supports continuous pans and moderate zooms, but withholds outcomes after tracking loss or a camera cut; review every result.")
        result["limitations"].append("Jump shots need raised-hand ball contact and an arc rising above the release shoulders, or the detector's jump-shot class with an arc when the release is hidden. Layups, dunks, tips and putbacks need a hand contact followed by the ball reaching the basket (a ball-in-basket detection or the rim's area), or the detector's layup-dunk class with the ball rising above the player's head. Shot types come from the detector classes, the ball's flight time and image-plane geometry, and on a calibrated court the shot distance separates floaters (under 10 ft) from jump shots; a finish at the rim is reported as 'layup or dunk' because the two look alike in 2D. On three blind holdouts of NBA broadcast clips 130 of 157 layups, dunks, tips and floaters were found (release within 0.75 s), against 55 of 71 jump shots. Attempts whose ball is never seen near the basket, touches where the player has no visible pose (often a tip or putback in a crowd), fully occluded releases and flat arcs may be omitted. An arc whose ball comes back down beside the rim before reaching it is treated as a pass, unless the detector's shot-block class fires in flight; without a visible rim that check cannot run, so a pass can still be called a shot. A ball bouncing off the rim or a rebound at the rim can still read as a new attempt (on the broadcast holdouts about 1 prediction in 9 was not a real shot, mostly a catch or scramble at the rim read as a tip), and slow-motion edits need manual review.")
        if court_map is not None:
            result["limitations"].append(court_map.limitation())
        elif court_auto is not None:
            result["limitations"].append(
                f"Automatic court calibration found no court to use: {court_auto['reason']}. Distances, zones and "
                "spacing are not reported in feet. To get them, return to the clip, open Calibrate court, mark the "
                "landmarks (or press Auto-detect court) on a frame where the floor lines are clear, and analyze again.")
        result["limitations"].append("Ball-handler highlights are decoded over the whole clip from hand contact, dribble position and the detector's possession class; BALL? marks frames held without direct evidence. They are uncertain visual annotations, not measured possession; they only cross-check the shooter of layups, dunks, tips and hidden-release jump shots.")
    (output_dir / "result.json").write_text(json.dumps(result, indent=2))
    report(1.0, "Complete")
    return result


def analyze_video(input_path: Path, output_dir: Path, rim: tuple[float, float, float, float] | None,
                  progress: Callable[[float, str], None] | None = None,
                  mode: str = "form", handedness: str = "right", camera: str = "courtside",
                  court: list[list[float]] | None = None, rim_frame: int | None = None,
                  rim_time_s: float | None = None, pose_model: str = "yolo26s-pose",
                  court_landmarks: dict | None = None, auto_court: bool = False,
                  court_standard: str = "nba", speed: str | None = None) -> dict:
    """Run analysis and append elapsed time plus sampled peak process memory."""
    process = psutil.Process()
    peak_rss = [process.memory_info().rss]
    stop = threading.Event()

    def sample_memory():
        while not stop.wait(.1):
            try:
                peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
            except psutil.Error:
                return

    sampler = threading.Thread(target=sample_memory, name="ballform-memory-sampler", daemon=True)
    started = time.perf_counter()
    sampler.start()
    try:
        result = _analyze_video(input_path, output_dir, rim, progress, mode, handedness, camera,
                                court, rim_frame, rim_time_s, pose_model, court_landmarks,
                                auto_court, court_standard, speed)
    finally:
        stop.set()
        sampler.join()
        try:
            peak_rss[0] = max(peak_rss[0], process.memory_info().rss)
        except psutil.Error:
            pass
    result.setdefault("performance", {}).update({
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "peak_process_memory_mb": round(peak_rss[0] / (1024 * 1024), 1),
        "memory_note": "Peak resident memory of the Ballform process sampled during this analysis; includes the app and loaded models.",
    })
    (output_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result

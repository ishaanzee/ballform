"""Basketball-trained RF-DETR inference (pinned ONNX artifact; no hosted API)."""
from __future__ import annotations

import hashlib
import logging
import os
import platform
import queue
import threading
from pathlib import Path

import cv2
import numpy as np

MODEL_FILENAME = "basketball-rfdetr.onnx"
MODEL_URL = "https://huggingface.co/ortizeg/basketball-rf-detr-m-640/resolve/ffc7d08a5b8ee950681d922b3b1d13ef1fe66870/rfdetr_m_640.onnx"
MODEL_SHA256 = "708789b50c42b5265cced64276a8beb1b7f294d324f954d359fd8a2d01f5a939"
# The detector retrained for fixed cameras (docs/detector-finetune.md, version 2), in the same
# schema: fetched by the first courtside or elevated game job (app/analyzer.py, _job_detector_path).
FIXED_MODEL_FILENAME = "basketball-rfdetr-fixed.onnx"
FIXED_MODEL_URL = "https://github.com/ishaanzee/ballform/releases/download/detector-fixed-v2/basketball-rfdetr-fixed-v2.onnx"
FIXED_MODEL_SHA256 = "573898cd1f621c82a37c0362f8f0ac7cab316f80a83b9446410e56022de7b60a"
# Export retains Roboflow COCO category IDs, with unused supercategory zero.
BALL_CLASSES = {1, 2}
PLAYER_CLASSES = {4, 5, 6, 7, 8}
# Dataset order: player, player-in-possession, jump-shot, layup-dunk, shot-block.
POSSESSION_CLASS = 5
RIM_CLASS = 10
# Shot-context classes, recorded per frame as evidence for shot candidates and types.
SHOT_EVENT_CLASSES = {2: "ball_in_basket", 6: "jump_shot", 7: "layup_dunk", 8: "shot_block"}
REFEREE_CLASS = 9
# The transformer runs ~3x faster on the GPU than on the Neural Engine
# (M3 Pro: 46 ms CPUAndGPU vs 119 ms CPUAndNeuralEngine). ALL is similar per
# call but Core ML re-specializes it for longer on every session load.
COREML_COMPUTE_UNITS = {"ALL", "CPUAndGPU", "CPUAndNeuralEngine", "CPUOnly"}


def preprocess(frame):
    rgb = cv2.cvtColor(cv2.resize(frame, (640, 640)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
    mean = np.asarray([.485, .456, .406], dtype=np.float32)
    std = np.asarray([.229, .224, .225], dtype=np.float32)
    return np.ascontiguousarray(((rgb - mean) / std).transpose(2, 0, 1)[None])


def decode(boxes, logits, threshold=.25):
    """Native RF-DETR sigmoid/top-300 query-class decode, normalized xyxy."""
    boxes, logits = np.asarray(boxes)[0], np.asarray(logits)[0]
    if boxes.shape != (300, 4) or logits.shape != (300, 11):
        raise ValueError("Unexpected basketball RF-DETR output schema")
    probabilities = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
    scores = probabilities.ravel()
    selected = np.argsort(scores)[-300:][::-1]
    objects = []
    for flat_index in selected:
        score = float(scores[flat_index])
        if score < threshold:
            break
        query, category = divmod(int(flat_index), 11)
        if category not in BALL_CLASSES | PLAYER_CLASSES | {REFEREE_CLASS, 10}:
            continue
        cx, cy, w, h = boxes[query]
        xyxy = tuple(float(v) for v in np.clip([cx-w/2, cy-h/2, cx+w/2, cy+h/2], 0, 1))
        objects.append((category, score, xyxy))
    return objects


def _load_fast_detector(path):
    """The MLX + Metal RF-DETR port (optional package `fast_rfdetr`); raises ImportError if absent."""
    from fast_rfdetr import FastBasketballDetector
    # Batch 2 is the side-crop pair; tracing it now keeps the first real call warm.
    # BALLFORM_BALL_PRECISION=fp16 is an experiment: about 12% faster a call, but its outputs differ from fp32's
    # (near-tied candidates change query slots and confidences move by up to about 0.1). Off unless asked for.
    precision = os.environ.get("BALLFORM_BALL_PRECISION", "fp32")
    return FastBasketballDetector(str(path), precision=precision, warmup_batch_sizes=(1, 2))


def _wide_size():
    """BALLFORM_BALL_WIDE_SIZE=WIDTHxHEIGHT (an experiment, off by default): the MLX backend reads whole
    frames (width at least 1.5 times the height) at this input size, e.g. 640x384, where every other
    image, the side crops among them, stays at 640x640. For a detector fine-tuned at that shape."""
    text = os.environ.get("BALLFORM_BALL_WIDE_SIZE", "")
    if not text:
        return None
    width, height = (int(v) for v in text.lower().split("x"))
    return width, height


def _wide_engines():
    """BALLFORM_BALL_ENGINES (an experiment, off by default): where whole frames read at the wide size run.

    "gpu" (default) is the MLX port alone. "ne" sends them to a Core ML export of the same weights on the
    Neural Engine; "gpu+ne" gives each of two read-ahead threads one of the two engines, so alternate
    frames come from different engines. "gpu+ne-lost" keeps one read-ahead thread and sends a frame to
    the Neural Engine when the frame before it showed no sure ball: that frame's side crop is about to
    hold the GPU, where the next whole frame would wait behind it (which frames go where depends on the
    detections alone, so a clip gives the same result every run). "gpu+ne-spare" has two read-ahead
    threads again and also gives the Neural Engine every sixth frame (BALLFORM_BALL_NE_EVERY), the time it
    has to spare beside pose; there a frame goes by the frame two before it, whose result is always in,
    so the choice still follows the detections alone. All need BALLFORM_BALL_WIDE_SIZE and BALLFORM_BALL_COREML, the
    compiled Core ML program (.mlmodelc or .mlpackage) of the detector at that size, and the coremltools
    runtime on the import path. Crops and square images stay on the MLX port."""
    engines = os.environ.get("BALLFORM_BALL_ENGINES", "gpu")
    if engines not in {"gpu", "ne", "gpu+ne", "gpu+ne-lost", "gpu+ne-spare"}:
        raise ValueError("BALLFORM_BALL_ENGINES must be 'gpu', 'ne', 'gpu+ne', 'gpu+ne-lost' or 'gpu+ne-spare'.")
    return engines


class CoreMLWideDetector:
    """The detector as a Core ML fp16 program at one input size (the Neural Engine runs all of it),
    in a helper process (app/coreml_worker.py says why)."""

    _loaded: dict = {}
    _load_lock = threading.Lock()

    def __init__(self, path, size, units="CPU_AND_NE"):
        import subprocess
        import sys
        self.size = size
        root = Path(__file__).resolve().parent.parent
        self._process = subprocess.Popen(
            [sys.executable, "-m", "app.coreml_worker", str(Path(path).expanduser()), str(size[0]), str(size[1]), units],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0, cwd=root)
        if self._process.stdout.readline() != b"ready\n":
            raise RuntimeError("The Core ML detector process did not start (is coremltools on the import path?).")
        self._lock = threading.Lock()                           # one prediction at a time
        self.raw(np.zeros((1080, 1920, 3), np.uint8))

    @classmethod
    def shared(cls, path, size, units="CPU_AND_NE"):
        with cls._load_lock:
            key = (str(path), tuple(size), units)
            if key not in cls._loaded:
                cls._loaded[key] = cls(path, size, units)
            return cls._loaded[key]

    def raw(self, frame):
        small = np.ascontiguousarray(cv2.resize(frame, self.size))
        with self._lock:
            self._process.stdin.write(small.tobytes())
            want, parts = 300 * 15 * 4, []
            while want:
                part = self._process.stdout.read(want)
                if not part:
                    raise RuntimeError("The Core ML detector process stopped.")
                parts.append(part)
                want -= len(part)
        out = np.frombuffer(b"".join(parts), np.float32)
        return out[:1200].reshape(1, 300, 4), out[1200:].reshape(1, 300, 11)

    def close(self):
        self._process.stdin.close()
        self._process.wait(timeout=5)


class BasketballDetector:
    """RF-DETR basketball detector.

    Backends: "mlx" runs the fast_rfdetr MLX/Metal port on the GPU (~1.7x faster
    per call than Core ML, same outputs to 1e-3); "coreml" and "cpu" run the
    ONNX file through ONNX Runtime. "auto" prefers mlx on Apple silicon, then
    Core ML, then CPU, recording why in fallback_reason.
    """

    def __init__(self, path, backend="auto", compute_units="CPUAndGPU"):
        if backend not in {"auto", "mlx", "cpu", "coreml"}:
            raise ValueError("Basketball detector backend must be 'auto', 'mlx', 'cpu', or 'coreml'.")
        if compute_units not in COREML_COMPUTE_UNITS:
            raise ValueError(f"Core ML compute units must be one of {sorted(COREML_COMPUTE_UNITS)}.")
        self.requested_backend = backend
        self.compute_units = compute_units
        self.fallback_reason = None
        self._model_path = str(path)
        self._fast = None
        self.session = None
        self.wide_size = _wide_size()
        self.wide_calls = self.square_calls = self.wide_ne_calls = 0
        self.wide_engines = "gpu"
        self._wide_ne = None
        self._ball_lost = False
        self._engine_turns: queue.SimpleQueue = queue.SimpleQueue()   # one token per engine ("gpu+ne")
        for engine in ("ne", "gpu"):
            self._engine_turns.put(engine)
        apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
        if backend == "mlx" or (backend == "auto" and apple_silicon):
            try:
                self._fast = _load_fast_detector(path)
                self.backend = "mlx"
                self.providers = ["MLX (Metal)"]
                return
            except Exception as exc:
                if backend == "mlx":
                    raise
                self.fallback_reason = f"MLX detector unavailable: {type(exc).__name__}: {exc}"
                logging.warning("%s; using ONNX Runtime", self.fallback_reason)
        self._init_onnx(backend)

    def use_engines(self, engines=None):
        """Set where wide whole frames run from BALLFORM_BALL_ENGINES (read per job, between calls)."""
        engines = engines or _wide_engines()
        if getattr(self, "_fast", None) is None or not getattr(self, "wide_size", None):
            engines = "gpu"
        if engines != "gpu" and self._wide_ne is None:
            self._wide_ne = CoreMLWideDetector.shared(os.environ["BALLFORM_BALL_COREML"], self.wide_size)
        self.wide_engines = engines
        self._ball_lost = False
        self._lost_by_frame, self._frame_done = {}, {}
        self._ne_every = int(os.environ.get("BALLFORM_BALL_NE_EVERY") or 6)

    def detect_ordered(self, frame, sequence):
        """detect() for the read-ahead, which says where the frame comes in the clip (0, 1, 2, ...).

        "gpu+ne-spare" chooses the engine from it: the Neural Engine for every BALLFORM_BALL_NE_EVERY-th
        frame and for a frame whose second predecessor showed no sure ball. With two read-ahead threads
        that predecessor was begun before this frame, so waiting for it cannot wait on a later frame.
        """
        wide = (getattr(self, "_fast", None) is not None and self.wide_size
                and frame.shape[1] >= 1.5 * frame.shape[0])
        if self.wide_engines != "gpu+ne-spare" or not wide:
            return self.detect(frame)
        done = self._frame_done.setdefault(sequence, threading.Event())
        try:
            if sequence >= 2:
                self._frame_done.setdefault(sequence - 2, threading.Event()).wait()
            on_engine = self._lost_by_frame.get(sequence - 2, False) or sequence % self._ne_every == self._ne_every - 1
            self.wide_calls += 1
            if on_engine:
                self.wide_ne_calls += 1
                objects = decode(*self._wide_ne.raw(frame))
            else:
                objects = decode(*self._fast.raw(frame, size=self.wide_size))
            self._lost_by_frame[sequence] = not any(cls in BALL_CLASSES and conf >= .65 for cls, conf, _ in objects)
            return objects
        finally:
            done.set()

    def _init_onnx(self, backend):
        import onnxruntime as ort
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self._session_options = options
        path, compute_units = self._model_path, self.compute_units
        coreml_available = "CoreMLExecutionProvider" in ort.get_available_providers()
        chosen = ("coreml" if coreml_available and platform.system() == "Darwin"
                  and platform.machine() == "arm64" else "cpu") if backend == "auto" else backend
        if chosen == "coreml" and not coreml_available:
            raise RuntimeError("This ONNX Runtime installation does not include the Core ML provider.")
        try:
            providers = ["CPUExecutionProvider"]
            if chosen == "coreml":
                # A content-specific cache avoids recompilation on every job
                # and stale graphs if the ONNX file changes at the same path.
                model_path = Path(path)
                with model_path.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()[:20]
                cache_dir = model_path.parent / "coreml-cache" / digest / compute_units
                cache_dir.mkdir(parents=True, exist_ok=True)
                providers.insert(0, ("CoreMLExecutionProvider", {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": compute_units,
                    "RequireStaticInputShapes": "1",
                    "ModelCacheDirectory": str(cache_dir),
                }))
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
            if chosen == "coreml" and "CoreMLExecutionProvider" not in self.session.get_providers():
                raise RuntimeError("Core ML provider did not initialize for this model.")
        except Exception as exc:
            if backend != "auto" or chosen != "coreml":
                raise
            reason = f"Core ML initialization failed: {type(exc).__name__}: {exc}"
            self.fallback_reason = f"{self.fallback_reason}; {reason}" if self.fallback_reason else reason
            logging.warning("%s; using CPU detector", reason)
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
            chosen = "cpu"
        self.backend = chosen
        self.providers = self.session.get_providers()

    def _fast_failed(self, exc):
        """Leave the MLX path for ONNX Runtime after a runtime failure, in auto mode only."""
        if self.requested_backend != "auto":
            raise exc
        self.fallback_reason = f"MLX inference failed: {type(exc).__name__}: {exc}"
        logging.warning("%s; using ONNX Runtime", self.fallback_reason)
        self._fast = None
        self._init_onnx("auto")

    def detect(self, frame):
        if self._fast is not None:
            try:
                if self.wide_size and frame.shape[1] >= 1.5 * frame.shape[0]:
                    self.wide_calls += 1
                    if self.wide_engines in {"gpu", "gpu+ne-spare"}:   # the second: frames not from the read-ahead
                        return decode(*self._fast.raw(frame, size=self.wide_size))
                    if self.wide_engines == "ne":
                        self.wide_ne_calls += 1
                        return decode(*self._wide_ne.raw(frame))
                    if self.wide_engines == "gpu+ne-lost":
                        if self._ball_lost:
                            self.wide_ne_calls += 1
                            objects = decode(*self._wide_ne.raw(frame))
                        else:
                            objects = decode(*self._fast.raw(frame, size=self.wide_size))
                        # The side-crop trigger of app/vision.py (FOUND_BALL_CONF).
                        self._ball_lost = not any(cls in BALL_CLASSES and conf >= .65 for cls, conf, _ in objects)
                        return objects
                    engine = self._engine_turns.get()           # the engine no other thread is on
                    try:
                        if engine == "ne":
                            self.wide_ne_calls += 1
                            return decode(*self._wide_ne.raw(frame))
                        return decode(*self._fast.raw(frame, size=self.wide_size))
                    finally:
                        self._engine_turns.put(engine)
                self.square_calls += 1
                return decode(*self._fast.raw(frame))
            except Exception as exc:
                self._fast_failed(exc)
        feed = {self.session.get_inputs()[0].name: preprocess(frame)}
        try:
            outputs = self.session.run(None, feed)
        except Exception as exc:
            if self.requested_backend != "auto" or self.backend != "coreml":
                raise
            import onnxruntime as ort
            self.fallback_reason = f"Core ML inference failed: {type(exc).__name__}: {exc}"
            logging.warning("%s; using CPU detector", self.fallback_reason)
            self.session = ort.InferenceSession(self._model_path, sess_options=self._session_options,
                                                providers=["CPUExecutionProvider"])
            self.backend = "cpu"
            self.providers = self.session.get_providers()
            outputs = self.session.run(None, feed)
        boxes = next(value for value in outputs if value.shape[-1] == 4)
        logits = next(value for value in outputs if value.shape[-1] == 11)
        return decode(boxes, logits)

    def detect_batch(self, frames, size=None):
        """Detect several images (e.g. the two side crops) in one GPU call when the backend allows it.

        ``size`` is the model input's side in pixels where the fast backend can change it (a
        small crop read at its own resolution); the other backends read every image at 640.
        """
        if self._fast is not None and 1 <= len(frames) <= 3:
            try:
                boxes, logits = (self._fast.raw_batch(list(frames), size=size) if size
                                 else self._fast.raw_batch(list(frames)))
                return [decode(boxes[i:i + 1], logits[i:i + 1]) for i in range(len(frames))]
            except Exception as exc:
                self._fast_failed(exc)
        return [self.detect(frame) for frame in frames]

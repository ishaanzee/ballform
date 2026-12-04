import sys
from types import SimpleNamespace

import numpy as np
import pytest

import app.basketball as basketball_module
from app.basketball import BasketballDetector
from scripts.benchmark_ball_backends import compare


@pytest.fixture(autouse=True)
def no_fast_detector(monkeypatch):
    """Keep backend tests hermetic: the optional MLX detector is absent unless a test provides one."""
    def missing(path):
        raise ImportError("fast_rfdetr is not installed")
    monkeypatch.setattr(basketball_module, "_load_fast_detector", missing)


class FakeFast:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def raw_batch(self, images):
        self.calls.append(len(images))
        if self.fail:
            raise RuntimeError("Metal device lost")
        boxes = np.tile(np.asarray([.5, .5, .1, .1], dtype=np.float32), (len(images), 300, 1))
        logits = np.full((len(images), 300, 11), -20, dtype=np.float32)
        logits[:, 0, 1] = 5  # one confident ball per image
        return boxes, logits

    def raw(self, image):
        return self.raw_batch([image])


def _apple(monkeypatch):
    monkeypatch.setattr(basketball_module.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(basketball_module.platform, "machine", lambda: "arm64")


def test_coreml_backend_requests_compute_units_and_content_specific_cache(monkeypatch, tmp_path):
    model = tmp_path / "ball.onnx"
    model.write_bytes(b"model-a")
    created = []

    class Session:
        def __init__(self, path, sess_options, providers):
            created.append((path, providers))

        def get_providers(self):
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        disable_telemetry_events=lambda: None,
        SessionOptions=lambda: SimpleNamespace(intra_op_num_threads=None),
        get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        InferenceSession=Session,
    ))
    detector = BasketballDetector(model, backend="coreml")
    assert detector.backend == "coreml"
    assert created[0][1][0][0] == "CoreMLExecutionProvider"
    settings = created[0][1][0][1]
    assert settings["MLComputeUnits"] == "CPUAndGPU"
    assert settings["ModelFormat"] == "MLProgram"
    assert settings["RequireStaticInputShapes"] == "1"
    assert settings["ModelCacheDirectory"].startswith(str(tmp_path / "coreml-cache"))
    assert created[0][1][1] == "CPUExecutionProvider"
    first_cache = settings["ModelCacheDirectory"]
    model.write_bytes(b"model-b")
    BasketballDetector(model, backend="coreml")
    assert created[1][1][0][1]["ModelCacheDirectory"] != first_cache
    BasketballDetector(model, backend="coreml", compute_units="CPUAndNeuralEngine")
    assert created[2][1][0][1]["MLComputeUnits"] == "CPUAndNeuralEngine"
    assert created[2][1][0][1]["ModelCacheDirectory"] != created[1][1][0][1]["ModelCacheDirectory"]
    with pytest.raises(ValueError, match="compute units"):
        BasketballDetector(model, backend="coreml", compute_units="GPU")


def test_coreml_backend_fails_loudly_when_provider_is_missing(monkeypatch, tmp_path):
    model = tmp_path / "ball.onnx"
    model.write_bytes(b"model")
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        disable_telemetry_events=lambda: None,
        SessionOptions=lambda: SimpleNamespace(intra_op_num_threads=None),
        get_available_providers=lambda: ["CPUExecutionProvider"],
    ))
    with pytest.raises(RuntimeError, match="Core ML provider"):
        BasketballDetector(model, backend="coreml")


def test_auto_backend_falls_back_to_cpu_and_records_reason(monkeypatch, tmp_path):
    model = tmp_path / "ball.onnx"
    model.write_bytes(b"model")
    calls = []

    class Session:
        def __init__(self, path, sess_options, providers):
            calls.append(providers)
            if isinstance(providers[0], tuple):
                raise RuntimeError("Neural Engine unavailable")
            self.providers = providers

        def get_providers(self):
            return self.providers

    monkeypatch.setattr(basketball_module.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(basketball_module.platform, "machine", lambda: "arm64")
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        disable_telemetry_events=lambda: None,
        SessionOptions=lambda: SimpleNamespace(intra_op_num_threads=None),
        get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        InferenceSession=Session,
    ))
    detector = BasketballDetector(model)
    assert detector.requested_backend == "auto"
    assert detector.backend == "cpu"
    assert "Neural Engine unavailable" in detector.fallback_reason
    assert len(calls) == 2
    assert calls[1] == ["CPUExecutionProvider"]


def test_auto_backend_falls_back_if_coreml_inference_fails(monkeypatch, tmp_path):
    model = tmp_path / "ball.onnx"
    model.write_bytes(b"model")

    class Session:
        def __init__(self, path, sess_options, providers):
            self.providers = [item[0] if isinstance(item, tuple) else item for item in providers]

        def get_providers(self):
            return self.providers

        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, outputs, feed):
            if "CoreMLExecutionProvider" in self.providers:
                raise RuntimeError("Core ML execution failed")
            return [np.zeros((1, 300, 4), dtype=np.float32),
                    np.full((1, 300, 11), -20, dtype=np.float32)]

    monkeypatch.setattr(basketball_module.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(basketball_module.platform, "machine", lambda: "arm64")
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        disable_telemetry_events=lambda: None,
        SessionOptions=lambda: SimpleNamespace(intra_op_num_threads=None),
        get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        InferenceSession=Session,
    ))
    detector = BasketballDetector(model)
    assert detector.detect(np.zeros((10, 10, 3), dtype=np.uint8)) == []
    assert detector.backend == "cpu"
    assert "Core ML execution failed" in detector.fallback_reason


def test_backend_comparison_flags_missing_ball_without_matching_player():
    cpu = [(1, .8, (.1, .1, .2, .2)), (4, .9, (.4, .2, .6, .8))]
    coreml = [(4, .88, (.4, .2, .6, .8))]
    matched, missed, added, minimum_iou, confidence_delta = compare(cpu, coreml)
    assert (matched, missed, added) == (1, 1, 0)
    assert minimum_iou == pytest.approx(1)
    assert confidence_delta == pytest.approx(.02)


def test_auto_prefers_the_mlx_detector_and_batches_side_crops(monkeypatch, tmp_path):
    _apple(monkeypatch)
    fast = FakeFast()
    monkeypatch.setattr(basketball_module, "_load_fast_detector", lambda path: fast)
    detector = BasketballDetector(tmp_path / "ball.onnx")
    assert detector.backend == "mlx" and detector.fallback_reason is None
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    assert detector.detect(frame)[0][:2] == (1, pytest.approx(1 / (1 + np.exp(-5))))
    results = detector.detect_batch([frame, frame])
    assert len(results) == 2 and all(r[0][0] == 1 for r in results)
    assert fast.calls == [1, 2]  # the two side crops ran as one call


def test_mlx_runtime_failure_falls_back_to_onnx_runtime_in_auto_mode(monkeypatch, tmp_path):
    _apple(monkeypatch)
    monkeypatch.setattr(basketball_module, "_load_fast_detector", lambda path: FakeFast(fail=True))

    class Session:
        def __init__(self, path, sess_options, providers):
            self.providers = [item[0] if isinstance(item, tuple) else item for item in providers]

        def get_providers(self):
            return self.providers

        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, outputs, feed):
            return [np.zeros((1, 300, 4), dtype=np.float32), np.full((1, 300, 11), -20, dtype=np.float32)]

    model = tmp_path / "ball.onnx"
    model.write_bytes(b"model")
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        disable_telemetry_events=lambda: None,
        SessionOptions=lambda: SimpleNamespace(intra_op_num_threads=None),
        get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
        InferenceSession=Session,
    ))
    detector = BasketballDetector(model)
    assert detector.detect(np.zeros((10, 10, 3), dtype=np.uint8)) == []
    assert detector.backend == "coreml"
    assert "Metal device lost" in detector.fallback_reason


def test_explicit_mlx_backend_fails_loudly_when_unavailable(tmp_path):
    with pytest.raises(ImportError):
        BasketballDetector(tmp_path / "ball.onnx", backend="mlx")


def test_lost_ball_routing_sends_the_frame_after_a_missing_ball_to_the_neural_engine(monkeypatch, tmp_path):
    """BALLFORM_BALL_ENGINES=gpu+ne-lost: a whole frame goes to the Core ML program when the
    frame before it showed no sure ball, and to the GPU otherwise; the choice follows the
    detections alone, and a new job starts on the GPU."""
    def outputs(ball):
        boxes = np.tile(np.asarray([.5, .5, .1, .1], dtype=np.float32), (1, 300, 1))
        logits = np.full((1, 300, 11), -20, dtype=np.float32)
        if ball:
            logits[0, 0, 1] = 5
        return boxes, logits

    balls = iter([True, False, False, True, True])
    used = []

    class Fast(FakeFast):
        def raw(self, image, size=None):
            used.append("gpu")
            return outputs(next(balls))

    class Engine:
        def raw(self, image):
            used.append("ne")
            return outputs(next(balls))

    _apple(monkeypatch)
    monkeypatch.setenv("BALLFORM_BALL_WIDE_SIZE", "640x384")
    monkeypatch.setenv("BALLFORM_BALL_ENGINES", "gpu+ne-lost")
    monkeypatch.setattr(basketball_module, "_load_fast_detector", lambda path: Fast())
    model = tmp_path / "detector.onnx"
    model.write_bytes(b"onnx")
    detector = BasketballDetector(model)
    detector._wide_ne = Engine()
    detector.use_engines()
    frame = np.zeros((1080, 1920, 3), np.uint8)
    for _ in range(5):
        detector.detect(frame)
    assert used == ["gpu", "gpu", "ne", "ne", "gpu"]
    assert detector.wide_ne_calls == 2 and detector.wide_calls == 5
    detector._ball_lost = True
    detector.use_engines()
    assert detector._ball_lost is False


def test_spare_engine_routing_follows_the_frame_two_before_and_every_sixth(monkeypatch, tmp_path):
    """BALLFORM_BALL_ENGINES=gpu+ne-spare: the Neural Engine takes every sixth frame and a frame
    whose second predecessor showed no sure ball, whichever order two threads finish in."""
    from concurrent.futures import ThreadPoolExecutor

    def outputs(ball):
        boxes = np.tile(np.asarray([.5, .5, .1, .1], dtype=np.float32), (1, 300, 1))
        logits = np.full((1, 300, 11), -20, dtype=np.float32)
        if ball:
            logits[0, 0, 1] = 5
        return boxes, logits

    lost = {2, 3, 9}
    used = {}

    class Fast(FakeFast):
        def raw(self, image, size=None):
            used[int(image[0, 0, 0])] = "gpu"
            return outputs(int(image[0, 0, 0]) not in lost)

    class Engine:
        def raw(self, image):
            used[int(image[0, 0, 0])] = "ne"
            return outputs(int(image[0, 0, 0]) not in lost)

    _apple(monkeypatch)
    monkeypatch.setenv("BALLFORM_BALL_WIDE_SIZE", "640x384")
    monkeypatch.setenv("BALLFORM_BALL_ENGINES", "gpu+ne-spare")
    monkeypatch.setattr(basketball_module, "_load_fast_detector", lambda path: Fast())
    model = tmp_path / "detector.onnx"
    model.write_bytes(b"onnx")
    detector = BasketballDetector(model)
    detector._wide_ne = Engine()
    detector.use_engines()
    frames = [np.full((1080, 1920, 3), n, np.uint8) for n in range(13)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(detector.detect_ordered, frames, range(13)))
    expected = {n: "ne" if (n - 2 in lost or n % 6 == 5) else "gpu" for n in range(13)}
    assert used == expected
    assert detector.wide_ne_calls == 3 and detector.wide_calls == 13

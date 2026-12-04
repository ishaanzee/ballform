"""The detector's Core ML program in its own process (BALLFORM_BALL_ENGINES, an experiment).

coremltools holds the interpreter lock for the whole of a prediction (measured: a Python loop on
another thread ran at 27% of its speed beside it), which would stall the frame loop, so the
program runs here and the analysis process waits on a pipe. Protocol, binary on stdin/stdout:
a resized BGR uint8 image (height x width x 3) in, boxes [300, 4] then logits [300, 11] float32 out.

    python -m app.coreml_worker PROGRAM WIDTH HEIGHT UNITS
"""
from __future__ import annotations

import os
import sys

import numpy as np

MEAN = np.asarray([.485, .456, .406], np.float32)
STD = np.asarray([.229, .224, .225], np.float32)


def read_exact(fd: int, size: int) -> bytes | None:
    parts = []
    while size:
        part = os.read(fd, size)
        if not part:
            return None
        parts.append(part)
        size -= len(part)
    return b"".join(parts)


def main() -> None:
    path, width, height, units = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    out = os.dup(1)
    os.dup2(2, 1)                     # anything the libraries print goes to stderr, not into the replies
    import coremltools as ct
    load = ct.models.CompiledMLModel if path.endswith(".mlmodelc") else ct.models.MLModel
    model = load(path, compute_units=getattr(ct.ComputeUnit, units))
    lut = np.ascontiguousarray(((np.arange(256, dtype=np.float32)[:, None] / 255. - MEAN) / STD)[:, ::-1])  # by BGR channel
    x = np.zeros((1, 3, height, width), np.float32)
    model.predict({"image": x})
    os.write(out, b"ready\n")
    while True:
        data = read_exact(0, width * height * 3)
        if data is None:
            return
        image = np.frombuffer(data, np.uint8).reshape(height, width, 3)
        for c in range(3):            # RGB planes from the BGR image
            x[0, c] = lut[:, 2 - c][image[:, :, 2 - c]]
        result = model.predict({"image": x})
        os.write(out, np.ascontiguousarray(result["boxes"], np.float32).tobytes()
                 + np.ascontiguousarray(result["logits"], np.float32).tobytes())


if __name__ == "__main__":
    main()

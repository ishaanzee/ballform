"""scripts/train_detector.py at a rectangular input shape (an experiment; see scripts/wide_transforms.py).

    python scripts/train_detector_wide.py --shape 640x384 [--lr-encoder 7.5e-5] train --multi-scale off ...

Everything after the options of this wrapper goes to train_detector.py unchanged. The model keeps its
640 configuration and its 40x40 position embeddings; only the images it is trained and validated on
are width x height. The export is still the 640x640 ONNX file in the shipped schema: the fast_rfdetr
port runs that file at other sizes by resizing the position embeddings the way training did on MPS.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    # allow_abbrev off: train_detector's own --lr would otherwise be read as --lr-encoder here
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--shape", required=True, help="WIDTHxHEIGHT, multiples of 32")
    parser.add_argument("--lr-encoder", type=float, help="backbone learning rate (rfdetr's default is 1.5e-4)")
    parser.add_argument("--no-scale-jitter", action="store_true", help="whole frames only, no crop branch")
    args, rest = parser.parse_known_args()
    width, height = (int(v) for v in args.shape.split("x"))

    import wide_transforms
    wide_transforms.install(height, width)

    from rfdetr import RFDETRMedium
    train = RFDETRMedium.train

    def train_wide(self, **kwargs):
        if str(kwargs.get("multi_scale")) != "off":
            raise SystemExit("pass --multi-scale off: per-batch multi-scale resizes every batch to a square")
        if args.lr_encoder is not None:
            kwargs["lr_encoder"] = args.lr_encoder
        if args.no_scale_jitter:
            kwargs["scale_jitter"] = False
        print(f"wide training: {width}x{height}, lr {kwargs.get('lr')}, lr_encoder {kwargs.get('lr_encoder')}", flush=True)
        return train(self, **kwargs)

    RFDETRMedium.train = train_wide
    import train_detector
    train_detector.main(rest)


if __name__ == "__main__":
    main()

"""Rewrite a fixed-shape fp16 pose export so its two upsampling steps stay on the Neural Engine.

scripts/export_pose_coreml.py leaves every Resize in fp32 between two Casts (the fp16 converter's
default block list). Core ML then plans the upsampling and its casts for the CPU (20 of the 407
operations), which cuts the program into Neural Engine pieces with a trip to the CPU between them.
With the casts taken out the whole backbone and neck stay on the Neural Engine: 14.3 ms a pass at
736x1280 against 23-25 ms, and 12.7 against 20.6 ms at 928x960 (M3 Pro, interleaved,
scripts/critical_path/pose_exports_ab.py).

Nearest-neighbour upsampling only copies values, but the Neural Engine does not compute the pieces
it now runs as one exactly as it did apart, so the outputs are close and not identical: on 296
crops of four clips the same people came out but for 4 of 9,338 (all near the 0.1 floor), person
confidence moved 0.0002 on average (0.004 at most), 6 people crossed the 0.3 cut, and keypoints
moved 0.02 px on average (p99 0.6 px, 9 of 122,099 over 5 px) (scripts/critical_path/pose_agreement.py).
The app uses a directory of these files when BALLFORM_POSE_EXPORTS names it.

    uv run --with onnx python scripts/pose_resize_on_engine.py IN.onnx OUT.onnx     (OUT must not exist)
"""
from __future__ import annotations

import sys
from pathlib import Path

import onnx


def rewrite(model: onnx.ModelProto) -> int:
    graph = model.graph
    produced = {output: node for node in graph.node for output in node.output}
    users: dict[str, list] = {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    removed, changed = [], 0
    for node in graph.node:
        if node.op_type != "Resize":
            continue
        mode = next((a.s.decode() for a in node.attribute if a.name == "mode"), "nearest")
        before = produced.get(node.input[0])
        after = users.get(node.output[0], [])
        if (mode != "nearest" or before is None or before.op_type != "Cast" or len(after) != 1
                or after[0].op_type != "Cast" or len(users[before.output[0]]) != 1):
            continue
        node.input[0] = before.input[0]
        node.output[0] = after[0].output[0]
        removed += [before, after[0]]
        changed += 1
    for node in removed:
        graph.node.remove(node)
    del graph.value_info[:]
    return changed


def main() -> None:
    source, destination = Path(sys.argv[1]), Path(sys.argv[2])
    if destination.exists() or destination.is_symlink():
        raise SystemExit(f"{destination} exists; not overwriting")
    model = onnx.load(source)
    changed = rewrite(model)
    onnx.checker.check_model(model)
    onnx.save(model, destination)
    print(f"{destination.name}: {changed} Resize steps now fp16")


if __name__ == "__main__":
    main()

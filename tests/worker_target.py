"""A stand-in for app.analyzer in the analysis process (tests/test_worker.py)."""
import os
import time


class Unpicklable(Exception):
    def __init__(self, message, handle):
        super().__init__(message)
        self.handle = handle


def preload_game_models(pose_model="yolo26s-pose"):
    return ["pose", pose_model, str(os.getpid())]


def analyze_video(input_path, output_dir, rim, progress=None, mode="form", **options):
    if mode == "crash":
        os._exit(7)
    if mode == "raise" or (os.path.exists(input_path) and open(input_path, "rb").read() == b"unreadable"):
        raise ValueError("The uploaded video is empty or too small to analyze.")
    if mode == "odd":
        raise Unpicklable("an error that cannot be sent as it is", open(os.devnull))
    held = 0.
    if mode == "hold":
        # One C call that keeps this process's interpreter lock for a second or more, as loading
        # a model does; held_s is how long that one call took.
        count = 40_000_000
        while held < 1.:
            started = time.perf_counter()
            sum(range(count))
            held = time.perf_counter() - started
            count *= 2
    progress(.5, "Analyzing frame 1 of 2")
    return {"pid": os.getpid(), "input": str(input_path), "output": str(output_dir), "rim": rim, "mode": mode,
            "options": options, "held_s": held}

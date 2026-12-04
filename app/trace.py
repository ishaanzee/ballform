"""Per-frame timestamps of the frame loop and its workers (BALLFORM_TRACE=1), for finding what
the loop waits on. Off, mark() and wrap() cost one attribute read. Events are (seconds, name,
frame, thread name); scripts/critical_path/trace_report.py reads them.
"""
from __future__ import annotations

import os
import threading
import time

enabled = os.getenv("BALLFORM_TRACE", "") not in {"", "0"}
events: list[tuple[float, str, int | None, str]] = []
_local = threading.local()


def mark(name: str, frame: int | None = None) -> None:
    if enabled:
        events.append((time.perf_counter(), name, frame, threading.current_thread().name))


def set_frame(frame: int | None) -> None:
    """The frame the calling thread is working on, for marks made without one."""
    _local.frame = frame


def frame() -> int | None:
    return getattr(_local, "frame", None)


def wrap(function, name: str, frame: int | None):
    """``function`` marked name.submit now and name.start / name.done around its run."""
    if not enabled:
        return function
    mark(name + ".submit", frame)

    def run(*args, **kwargs):
        mark(name + ".start", frame)
        try:
            return function(*args, **kwargs)
        finally:
            mark(name + ".done", frame)
    return run


def take() -> list:
    """The events so far, cleared."""
    taken = events[:]
    del events[:len(taken)]
    return taken

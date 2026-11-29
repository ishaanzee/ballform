"""Run the server's analyses in a process of their own.

The server answers status polls, uploads and downloads on threads that share Python's
interpreter lock with everything else in its process. Creating an ONNX Runtime session holds
that lock from start to finish: while the three Core ML pose sessions loaded, a second thread
got no time for 1.6, 2.0 and 0.6 s in a row (measured with a 5 ms ticker), and every request
waited with it. The analysis itself is Python between model calls and competes for the same
lock. So the models, and the import of PyTorch, Ultralytics and MediaPipe that comes with them,
live in a child process. The server starts answering as soon as FastAPI is imported and no
request waits on a model, whatever the analysis is doing.

``analyze_video`` and ``preload_game_models`` here have the analyzer's signatures and hand the
call to the child, one at a time. Progress comes back as it is reported; an exception is raised
again in the caller with its type and message. If the child dies (a crash in native code, or
killed for memory), the call fails with a message saying so and the next call starts a new one.
``BALLFORM_ANALYSIS_PROCESS=0`` runs the analyzer in the server's own process instead, as it
did before; so does a system without ``pass_fds`` (Windows).
"""
from __future__ import annotations

import atexit
import logging
import multiprocessing.connection
import os
import pickle
import signal
import subprocess
import sys
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET_ENV = "BALLFORM_ANALYSIS_TARGET"  # module holding analyze_video and preload_game_models (tests)


class AnalysisProcessDied(RuntimeError):
    """The analysis process ended without answering."""


class _Remote(Exception):
    """The child's traceback, chained to the exception raised again in the server."""

    def __str__(self) -> str:
        return f"\n{self.args[0]}"


def in_process() -> bool:
    """Whether analyses run inside the server process (the switch, or no ``pass_fds``)."""
    return os.environ.get("BALLFORM_ANALYSIS_PROCESS", "1") == "0" or os.name == "nt"


class AnalysisProcess:
    """One child process running the analyzer; calls are answered one at a time."""

    def __init__(self, target: str = "app.analyzer"):
        self.target = target
        self.process: subprocess.Popen | None = None
        self.connection: multiprocessing.connection.Connection | None = None
        self.lock = threading.Lock()  # one call at a time over the pipe

    def _start(self) -> None:
        ours, theirs = multiprocessing.Pipe()
        environment = dict(os.environ)
        # The child imports this package wherever the server found it.
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), environment.get("PYTHONPATH")]))
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "app.worker", str(theirs.fileno()), self.target],
                pass_fds=[theirs.fileno()], env=environment, cwd=ROOT)
        finally:
            theirs.close()
        self.connection = ours

    def _running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def call(self, name: str, args: tuple, kwargs: dict, progress=None):
        with self.lock:
            if not self._running():
                self._drop()
                self._start()
            self._exchange(lambda: self.connection.send((name, args, kwargs)))
            while True:
                kind, *payload = self._exchange(self.connection.recv)
                if kind == "progress":
                    if progress is not None:
                        progress(*payload)
                elif kind == "result":
                    return payload[0]
                else:
                    raise _raised(*payload)

    def _exchange(self, step):
        """One send or receive; a closed pipe means the child is gone."""
        try:
            return step()
        except (EOFError, OSError) as exc:
            code = self.process.wait() if self.process else None
            self._drop()
            how = f"signal {-code}" if code is not None and code < 0 else f"exit code {code}"
            raise AnalysisProcessDied(
                f"The analysis process stopped unexpectedly ({how}). Upload the clip again; "
                "the models are loaded again for the next analysis.") from exc

    def _drop(self) -> None:
        if self.connection is not None:
            self.connection.close()
        self.process = self.connection = None

    def stop(self) -> None:
        """End the child, and any analysis in it."""
        process = self.process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _raised(error: bytes | None, name: str, message: str, remote_traceback: str) -> BaseException:
    """The child's exception again, or one with its type name and message if it does not pickle."""
    try:
        exc = pickle.loads(error) if error is not None else None
    except Exception:  # noqa: BLE001 - an exception type the server cannot import
        exc = None
    if not isinstance(exc, Exception):
        exc = type(name, (RuntimeError,), {})(message)
    exc.__cause__ = _Remote(remote_traceback)
    return exc


_PROCESS = AnalysisProcess(os.environ.get(TARGET_ENV, "app.analyzer"))
atexit.register(_PROCESS.stop)


def analyze_video(input_path, output_dir, rim, progress=None, *args, **kwargs) -> dict:
    """``app.analyzer.analyze_video`` in the analysis process."""
    if in_process():
        from app.analyzer import analyze_video as analyze
        return analyze(input_path, output_dir, rim, progress, *args, **kwargs)
    return _PROCESS.call("analyze_video", (input_path, output_dir, rim, None, *args), kwargs, progress)


def preload_game_models(*args, **kwargs) -> list[str]:
    """``app.analyzer.preload_game_models`` in the analysis process, starting it if need be."""
    if in_process():
        from app.analyzer import preload_game_models as preload
        return preload(*args, **kwargs)
    return _PROCESS.call("preload_game_models", args, kwargs)


def stop() -> None:
    """End the analysis process (server shutdown)."""
    _PROCESS.stop()


# --- the child ---------------------------------------------------------------------------------

def _watch_parent(parent: int) -> None:
    """Exit when the server is gone without having stopped this process (it was killed)."""
    import time
    while os.getppid() == parent:
        time.sleep(1.)
    os._exit(0)


def _serve(connection, target: str) -> None:
    # Ctrl-C in the terminal reaches every process in the foreground; the server shuts down on
    # it and stops this process, which should not die mid-write with a traceback first.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_watch_parent, args=(os.getppid(),), name="ballform-parent-watch", daemon=True).start()
    import importlib
    module = None
    while True:
        try:
            name, args, kwargs = connection.recv()
        except EOFError:
            return
        try:
            if module is None:
                module = importlib.import_module(target)
            if name == "analyze_video":
                args = (*args[:3], lambda value, message: connection.send(("progress", value, message)), *args[4:])
            elif name != "preload_game_models":
                raise ValueError(f"Unknown call {name!r}")
            connection.send(("result", getattr(module, name)(*args, **kwargs)))
        except Exception as exc:  # noqa: BLE001 - reported to the server, which raises it again
            logging.getLogger(__name__).debug("call %s failed", name, exc_info=True)
            try:
                error = pickle.dumps(exc)
                pickle.loads(error)
            except Exception:  # noqa: BLE001
                error = None
            connection.send(("error", error, type(exc).__name__, str(exc), traceback.format_exc()))


if __name__ == "__main__":
    _serve(multiprocessing.connection.Connection(int(sys.argv[1])), sys.argv[2])

from __future__ import annotations

import json
import logging
import math
import os
import queue
import secrets
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app import cleanup, court_map
from app.analyzer import ROOT, analyze_video, preload_game_models
from app.client_report import build_client_report
from app.court import STANDARDS, parse_landmarks
from app.court_detect import propose as propose_court
from app.speed import resolve as resolve_speed
from app.vision import CAMERA_ERROR, CAMERAS, validate_court


def _preload() -> None:
    # Holding the analysis lock keeps a job from sharing a model mid-warm-up;
    # a job submitted meanwhile simply shows as waiting.
    try:
        with ANALYSIS_LOCK:
            loaded = preload_game_models()
        logging.getLogger("uvicorn.error").info("Preloaded models: %s", ", ".join(loaded) or "none")
    except Exception:
        logging.getLogger("uvicorn.error").exception("Model preload failed; jobs will load models on demand")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.environ.get("BALLFORM_PRELOAD", "1") != "0":
        threading.Thread(target=_preload, name="ballform-preload", daemon=True).start()
    threading.Thread(target=_cleanup, name="ballform-cleanup", daemon=True).start()
    yield
    STOPPING.set()


app = FastAPI(title="Ballform", version="0.1.0", lifespan=lifespan)
JOBS_DIR = ROOT / "data" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
STATE: dict[str, dict] = {}
LOCK = threading.Lock()
ANALYSIS_LOCK = threading.Lock()
# Analyses run one at a time, in submission order, on their own thread, so a queued job
# never holds one of the request threads that answer status polls and downloads.
JOB_QUEUE: queue.Queue = queue.Queue()
WAITING: list[str] = []  # queued job ids, next to run first
RUNNING: list[str] = []  # the job being analyzed, if any
WORKER: list[threading.Thread] = []
STOPPING = threading.Event()  # set when the server shuts down; the analysis thread dies with the process
ERROR_FILE = "error.json"  # why a job failed, kept so the reason survives a restart
INTERRUPTED = "The server restarted before this analysis finished. Upload the clip again."
ACCESS_TOKEN = os.environ.get("BALLFORM_ACCESS_TOKEN", "")
MAX_BYTES = 750 * 1024 * 1024
MAX_FRAME_BYTES = 40 * 1024 * 1024
ALLOWED = {".mp4", ".mov", ".m4v", ".avi", ".webm"}


def _update(job_id: str, **values) -> None:
    with LOCK:
        STATE.setdefault(job_id, {}).update(values)


def _submit(job_id: str, *args, **kwargs) -> None:
    """Queue an analysis for the worker thread."""
    with LOCK:
        WAITING.append(job_id)
        JOB_QUEUE.put((job_id, args, kwargs))  # under the lock, so both orders agree
        if not WORKER or not WORKER[0].is_alive():
            WORKER[:] = [threading.Thread(target=_work, name="ballform-analysis", daemon=True)]
            WORKER[0].start()


def _work() -> None:
    while True:
        job_id, args, kwargs = JOB_QUEUE.get()
        if STOPPING.is_set():  # do not start an analysis the shutdown is about to kill
            with LOCK:
                WAITING.remove(job_id)
            JOB_QUEUE.task_done()
            continue
        with LOCK:
            WAITING.remove(job_id)
            RUNNING[:] = [job_id]
        try:
            _run(job_id, *args, **kwargs)
        except Exception as exc:  # _run reports its own failures; this keeps the worker alive regardless
            logging.getLogger("uvicorn.error").exception("Analysis job %s failed outside the analysis", job_id)
            _update(job_id, status="failed", message=str(exc) or type(exc).__name__, error=type(exc).__name__)
        finally:
            with LOCK:
                RUNNING.clear()
            JOB_QUEUE.task_done()
        _cleanup()


def _cleanup() -> None:
    """Apply the BALLFORM_JOBS_* cleanup policy, if one is set. Without it nothing is deleted."""
    try:
        policy = cleanup.policy_from_env()
        if policy is None:
            return
        with LOCK:
            active = {*WAITING, *RUNNING}
        report = cleanup.clean(JOBS_DIR, ROOT / "eval", policy, keep=active, delete=True)
        if report.removed:
            logging.getLogger("uvicorn.error").info(
                "Job cleanup removed %d job(s), %.1f MB: %s", len(report.removed),
                sum(job.size for job in report.removed) / 1e6, ", ".join(job.job_id for job in report.removed))
    except Exception:
        logging.getLogger("uvicorn.error").exception("Job cleanup failed; nothing more was deleted")


def _run(job_id: str, input_path: Path, rim: tuple[float, float, float, float] | None,
         mode: str = "form", handedness: str = "right", camera: str = "courtside", court=None,
         rim_frame: int | None = None, rim_time_s: float | None = None,
         pose_model: str = "yolo26s-pose", court_landmarks: dict | None = None,
         auto_court: bool = False, court_standard: str = "nba", speed: str | None = None) -> None:
    try:
        # Kept so scripts/evaluate.py can rerun a labeled clip with the same options.
        settings_path = input_path.parent / "settings.json"
        settings = {"rim": rim, "mode": mode, "handedness": handedness, "camera": camera, "court": court,
                    "rim_frame": rim_frame, "rim_time_s": rim_time_s, "pose_model": pose_model,
                    "court_landmarks": court_landmarks, "court_auto": auto_court, "court_standard": court_standard,
                    "speed": speed}
        settings_path.write_text(json.dumps(settings))
        _update(job_id, status="waiting", message="Waiting for the local analyzer")
        with ANALYSIS_LOCK:
            _update(job_id, status="running", message="Starting analysis")

            def progress(value: float, message: str) -> None:
                updates = {"progress": round(value, 3), "message": message}
                prefix = "Pose model loaded: "
                if message.startswith(prefix):
                    updates["pose_model_loaded"] = message.removeprefix(prefix)
                _update(job_id, **updates)

            result = analyze_video(input_path, input_path.parent, rim,
                                   progress,
                                   mode=mode, handedness=handedness, camera=camera, court=court,
                                   rim_frame=rim_frame, rim_time_s=rim_time_s, pose_model=pose_model,
                                   court_landmarks=court_landmarks, auto_court=auto_court,
                                   court_standard=court_standard, speed=speed)
        found = (result.get("court_auto_calibration") or {}).get("court_landmarks")
        if found:
            # Stored like landmarks sent from the page (source "auto, whole clip"), so a rerun reuses them.
            settings_path.write_text(json.dumps({**settings, "court_landmarks": found}))
        _update(job_id, status="complete", progress=1.0, message="Complete", result=result)
    except Exception as exc:
        if STOPPING.is_set():
            # Thread pools and models go away under a running analysis at shutdown; that is not
            # the clip's fault, so no failure is saved and a restart reports it as interrupted.
            logging.getLogger("uvicorn.error").warning("Analysis job %s was interrupted by the server stopping",
                                                       job_id, exc_info=True)
            _update(job_id, status="failed", message=INTERRUPTED, error="Interrupted")
            return
        logging.getLogger("uvicorn.error").exception("Analysis job %s failed", job_id)
        failure = {"message": str(exc) or type(exc).__name__, "error": type(exc).__name__}
        _update(job_id, status="failed", **failure)
        try:
            (input_path.parent / ERROR_FILE).write_text(json.dumps(failure))
        except OSError:
            logging.getLogger("uvicorn.error").exception("Could not save the failure of job %s", job_id)


@app.middleware("http")
async def require_lan_token(request: Request, call_next):
    """Protect job data when the server is deliberately exposed to the LAN."""
    if ACCESS_TOKEN and request.url.path.startswith("/api/"):
        supplied = request.query_params.get("token") or request.headers.get("x-ballform-token")
        if not supplied or not secrets.compare_digest(supplied, ACCESS_TOKEN):
            return JSONResponse({"detail": "Invalid or missing Ballform pairing token."}, status_code=401)
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/assets/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")


@app.post("/api/jobs", status_code=202)
async def create_job(video: UploadFile = File(...), rim: str | None = Form(None),
                     mode: str = Form("form"), handedness: str = Form("right"),
                     camera: str = Form("courtside"), court: str | None = Form(None),
                     rim_frame: str | None = Form(None), rim_time_s: str | None = Form(None),
                     pose_model: str = Form("yolo26s-pose"), court_landmarks: str | None = Form(None),
                     court_auto: str | None = Form(None), court_standard: str = Form("nba"),
                     speed: str | None = Form(None)) -> dict:
    if mode not in {"form", "form_match", "one_on_one"}:
        raise HTTPException(422, "Mode must be form, form_match or one_on_one.")
    if handedness not in {"right", "left"}:
        raise HTTPException(422, "Handedness must be right or left.")
    if camera not in CAMERAS:
        raise HTTPException(422, CAMERA_ERROR)
    if pose_model not in {"yolo26m-pose", "yolo26s-pose"}:
        raise HTTPException(422, "Pose model must be yolo26m-pose or yolo26s-pose.")
    # The analysis speed of a game job (app/speed.py): the field, else BALLFORM_SPEED, else accurate.
    try:
        speed = resolve_speed(speed or None).name if mode == "one_on_one" else None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    try:
        court_polygon = validate_court(json.loads(court)) if court else None
    except (ValueError, TypeError):
        raise HTTPException(422, "Court must be 3–8 normalized [x,y] points around a convex playing area.") from None
    landmarks = None
    if court_landmarks:
        if mode != "one_on_one":
            raise HTTPException(422, "Court calibration is only used in game analysis.")
        try:
            landmarks = json.loads(court_landmarks)
        except json.JSONDecodeError:
            raise HTTPException(422, "Court landmarks must be JSON.") from None
        try:
            parse_landmarks(landmarks)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
    # Whole-clip court calibration when no landmarks are sent. Unset, it is on for game analysis
    # of moving (broadcast) footage, the footage it was checked on.
    if court_auto is None:
        auto_court = mode == "one_on_one" and camera == "moving"
    elif court_auto in {"1", "true", "0", "false"}:
        auto_court = court_auto in {"1", "true"}
        if auto_court and mode != "one_on_one":
            raise HTTPException(422, "Court calibration is only used in game analysis.")
    else:
        raise HTTPException(422, "court_auto must be 1 or 0.")
    auto_court = auto_court and landmarks is None
    if court_standard not in STANDARDS:
        raise HTTPException(422, f"Court standard must be one of: {', '.join(STANDARDS)}.")
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"Use one of: {', '.join(sorted(ALLOWED))}")
    rim_box = None
    if rim:
        try:
            values = tuple(float(v) for v in json.loads(rim))
            if (len(values) != 4 or any(not math.isfinite(v) or v < 0 or v > 1 for v in values)
                    or values[2] <= .005 or values[3] <= .005
                    or values[0] + values[2] > 1 or values[1] + values[3] > 1):
                raise ValueError
            rim_box = values
        except (ValueError, TypeError, json.JSONDecodeError):
            raise HTTPException(422, "Rim must be a normalized [x, y, width, height] box.") from None
    anchor_frame = None
    if rim_frame is not None:
        try:
            anchor_frame = int(rim_frame)
            if anchor_frame < 0:
                raise ValueError
        except (TypeError, ValueError):
            raise HTTPException(422, "rim_frame must be a non-negative video frame number.") from None
    anchor_time = None
    if rim_time_s is not None:
        try:
            anchor_time = float(rim_time_s)
            if not math.isfinite(anchor_time) or anchor_time < 0:
                raise ValueError
        except (TypeError, ValueError):
            raise HTTPException(422, "rim_time_s must be a non-negative video time.") from None
    job_id = uuid.uuid4().hex[:12]
    directory = JOBS_DIR / job_id
    directory.mkdir()
    input_path = directory / f"input{suffix}"
    size = 0
    with input_path.open("wb") as target:
        while chunk := await video.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_BYTES:
                target.close()
                input_path.unlink(missing_ok=True)
                directory.rmdir()
                raise HTTPException(413, "Video exceeds the 750 MB local upload limit.")
            target.write(chunk)
    _update(job_id, status="queued", progress=0.0, message="Queued",
            pose_model_requested=pose_model if mode == "one_on_one" else None)
    if anchor_frame is None and anchor_time is None:
        _submit(job_id, input_path, rim_box, mode, handedness, camera, court_polygon,
                pose_model=pose_model, court_landmarks=landmarks, auto_court=auto_court,
                court_standard=court_standard, speed=speed)
    else:
        _submit(job_id, input_path, rim_box, mode, handedness, camera, court_polygon,
                rim_frame=anchor_frame, rim_time_s=anchor_time, pose_model=pose_model,
                court_landmarks=landmarks, auto_court=auto_court, court_standard=court_standard, speed=speed)
    return {"job_id": job_id, "pose_model_requested": pose_model if mode == "one_on_one" else None,
            "speed": speed}


@app.post("/api/court/detect")
async def detect_court(frame: UploadFile = File(...), standard: str = Form("nba")) -> dict:
    """Propose court landmarks for one preview frame (a PNG or JPEG the page grabbed from the video).

    The frame is decoded and fitted in memory on this machine; nothing is stored.
    """
    if standard not in STANDARDS:
        raise HTTPException(422, f"Court standard must be one of: {', '.join(STANDARDS)}.")
    data = await frame.read(MAX_FRAME_BYTES + 1)
    if len(data) > MAX_FRAME_BYTES:
        raise HTTPException(413, "The frame image is too large.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None or image.shape[0] < 64 or image.shape[1] < 64:
        raise HTTPException(422, "The frame could not be read as an image.")
    return await run_in_threadpool(lambda: propose_court(image, standard).to_dict())


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    if not job_id.isalnum():
        raise HTTPException(404, "Job not found")
    with LOCK:
        state = dict(STATE[job_id]) if job_id in STATE else None
        ahead = WAITING.index(job_id) + len(RUNNING) if job_id in WAITING else 0
    if state is None:
        return _stored_job(job_id)
    # How many analyses run before this one: 0 once it is this job's turn.
    state["queue_position"] = ahead
    if ahead:
        state["message"] = f"Queued: {ahead} {'analysis' if ahead == 1 else 'analyses'} ahead of this one"
    return state


def _stored_job(job_id: str) -> dict:
    """A job this process has no memory of (the server was restarted), from its folder."""
    directory = JOBS_DIR / job_id
    result_path = directory / "result.json"
    if result_path.exists():
        return {"status": "complete", "progress": 1, "result": json.loads(result_path.read_text())}
    if not directory.is_dir():
        raise HTTPException(404, "Job not found")
    try:
        failure = json.loads((directory / ERROR_FILE).read_text())
        return {"status": "failed", "progress": 0, "message": str(failure["message"]), "error": str(failure["error"])}
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError):
        logging.getLogger("uvicorn.error").exception("Could not read the saved failure of job %s", job_id)
    # Uploaded but neither finished nor failed: it was queued or running when the server stopped.
    return {"status": "failed", "progress": 0, "message": INTERRUPTED, "error": "Interrupted"}


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str) -> FileResponse:
    if not job_id.isalnum():
        raise HTTPException(404)
    path = JOBS_DIR / job_id / "annotated.mp4"
    if not path.exists():
        raise HTTPException(404, "Annotated video is not ready")
    return FileResponse(path, media_type="video/mp4", filename=f"ballform-{job_id}.mp4")


@app.get("/api/jobs/{job_id}/court-map")
def get_court_map(job_id: str) -> dict:
    """Each tracked player's position on the calibrated floor, for the top-down court map."""
    if not job_id.isalnum():
        raise HTTPException(404)
    payload = court_map.load(JOBS_DIR / job_id)
    if payload is None:
        raise HTTPException(404, "This analysis has no court calibration")
    return payload


@app.get("/api/jobs/{job_id}/client-report", response_class=HTMLResponse)
def get_client_report(job_id: str, prepared_for: str = "") -> HTMLResponse:
    if not job_id.isalnum():
        raise HTTPException(404)
    directory = JOBS_DIR / job_id
    if not (directory / "result.json").exists():
        raise HTTPException(404, "Report is not ready")
    return HTMLResponse(build_client_report(directory, prepared_for[:120]))


app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")

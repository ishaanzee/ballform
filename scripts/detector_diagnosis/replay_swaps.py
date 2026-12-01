"""Counterfactual replays for the detector diagnosis: rescore one arm's saved frame-loop
measurements with parts taken from the other arm (no model inference).

    PYTHONPATH=. python scripts/detector_diagnosis/replay_swaps.py VARIANT [VARIANT ...]

Variants are "<base>" or "<base>+part+part" / "<base>-part", base N (retrained detector) or
B (shipped detector). Parts added come from the other arm:
  bibev    ball-in-basket events (class 2 as evidence)
  roles    jump-shot / layup-dunk / shot-block events and the possession boxes
  balls    the chosen ball per frame (whole track)
  bibballs only the other arm's chosen balls that were class-2 boxes (hoop-wide "ball" at the net)
  players  poses, player boxes without a pose and the in-loop handler (they follow the detector's player boxes)
  netballs the other arm's ball-sized balls at the net on frames where this arm has no ball there
  rims     per-frame rim boxes, the net-motion rim and the net motion measured there
Parts removed (B only): bibev, bibballs.
Parts removed (either base), a per-model score cut applied after the fact: ballsNN drops the chosen
balls under 0.NN, bibNN the ball-in-basket events under 0.NN, rimsNN the per-frame rim boxes under 0.NN
(N-balls60 = the retrained run with a 0.6 ball cut). The tracker ran before the cut, so this is an
approximation of a real threshold.
Each variant writes OUT/<variant>.json: shots per job, as result.json holds them.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"
# DIAGNOSIS_NEW_ARM / DIAGNOSIS_OUT pick another retrained arm and another output folder (third round:
# v2-model into eval/staging/detector-diagnosis-v2).
RUNS = {"B": ARMS / "fp32-main" / "runs", "N": ARMS / os.environ.get("DIAGNOSIS_NEW_ARM", "epoch10-model") / "runs"}
OUT = Path(os.environ.get("DIAGNOSIS_OUT", MAIN / "eval" / "staging" / "detector-diagnosis")) / "replays"
JOBS = MAIN / "data" / "jobs"
LABELS = MAIN / "eval" / "labels.csv"
ROLE_EVENTS = {"jump_shot", "layup_dunk", "shot_block"}


def bib_boxes(frame: dict) -> list[tuple]:
    return [tuple(box) for kind, _, box in frame.get("events", []) if kind == "ball_in_basket"]


def is_bib_ball(ball, frame: dict | None, width: int, height: int) -> bool:
    """The chosen ball is a class-2 box: its centre is a ball-in-basket event's centre, or it
    is hoop-sized (diameter 0.8 rim widths or more) at a rim seen on the frame."""
    if ball is None or frame is None:
        return False
    for x1, y1, x2, y2 in bib_boxes(frame):
        if abs(ball.x - (x1 + x2) / 2) < 2e-3 and abs(ball.y - (y1 + y2) / 2) < 2e-3:
            return True
    for _, (x1, y1, x2, y2) in frame.get("rims") or []:
        rim_w = x2 - x1
        diameter = 2 * ball.radius * max(width, height) / width
        if (rim_w > 0 and diameter >= .8 * rim_w and abs(ball.x - (x1 + x2) / 2) <= rim_w
                and y1 - rim_w * width / height <= ball.y <= y2 + 1.5 * rim_w * width / height):
            return True
    return False


def build(variant: str, job: str) -> dict:
    from app.analyzer import SCORING_INPUTS, load_scoring_inputs
    base, adds, removes = variant[0], [], []
    rest = variant[1:]
    token, sign = "", "+"
    for ch in rest + "+":
        if ch in "+-":
            if token:
                (adds if sign == "+" else removes).append(token)
            token, sign = "", ch
        else:
            token += ch
    inputs = load_scoring_inputs(RUNS[base] / job / SCORING_INPUTS)
    other = load_scoring_inputs(RUNS["N" if base == "B" else "B"] / job / SCORING_INPUTS) if adds else None
    width, height = inputs["width"], inputs["height"]
    frames = inputs["player_frames"]
    other_frames = {f["frame"]: f for f in other["player_frames"]} if other else {}
    for part in adds:
        if part == "bibev":
            for f in frames:
                o = other_frames.get(f["frame"])
                if o is not None:
                    f["events"] = [e for e in f["events"] if e[0] != "ball_in_basket"] + \
                                  [e for e in o["events"] if e[0] == "ball_in_basket"]
        elif part == "roles":
            for f in frames:
                o = other_frames.get(f["frame"])
                if o is not None:
                    f["events"] = [e for e in f["events"] if e[0] not in ROLE_EVENTS] + \
                                  [e for e in o["events"] if e[0] in ROLE_EVENTS]
                    f["possession"] = o["possession"]
        elif part == "balls":
            inputs["balls"] = list(other["balls"])
            for f in frames:
                o = other_frames.get(f["frame"])
                if o is not None:
                    f["ball"] = o["ball"]
        elif part == "bibballs":
            by_frame = {b.frame: b for b in inputs["balls"]}
            sampled = {f["frame"] for f in frames}
            for o in other["player_frames"]:
                ball = o.get("ball")
                if is_bib_ball(ball, o, width, height) and o["frame"] in sampled:
                    by_frame[ball.frame] = ball
            inputs["balls"] = [by_frame[k] for k in sorted(by_frame)]
            for f in frames:
                if f["frame"] in by_frame:
                    f["ball"] = by_frame[f["frame"]]
        elif part == "netballs":
            # The other arm's ball-sized (class 1) balls at the net, where this arm has no ball there.
            by_frame = {b.frame: b for b in inputs["balls"]}
            sampled = {f["frame"] for f in frames}
            for o in other["player_frames"]:
                ball = o.get("ball")
                if ball is None or o["frame"] not in sampled or is_bib_ball(ball, o, width, height):
                    continue
                at_net = False
                for _, (x1, y1, x2, y2) in o.get("rims") or []:
                    w = x2 - x1
                    at_net |= (abs(ball.x - (x1 + x2) / 2) <= .75 * w
                               and y1 - .5 * w * width / height <= ball.y <= y2 + 1.3 * w * width / height)
                mine = by_frame.get(o["frame"])
                far = mine is None or ((mine.x - ball.x) ** 2 * width ** 2 + (mine.y - ball.y) ** 2 * height ** 2) ** .5 \
                    > 3 * ball.radius * max(width, height)
                if at_net and far:
                    by_frame[ball.frame] = ball
            inputs["balls"] = [by_frame[k] for k in sorted(by_frame)]
            for f in frames:
                if f["frame"] in by_frame:
                    f["ball"] = by_frame[f["frame"]]
        elif part == "players":
            inputs["poses"] = list(other["poses"])
            for f in frames:
                o = other_frames.get(f["frame"])
                if o is not None:
                    for name in ("players", "unposed", "handler"):
                        f[name] = o[name]
        elif part == "rims":
            for f in frames:
                o = other_frames.get(f["frame"])
                if o is not None:
                    f["rims"] = o["rims"]
            inputs["flow_rims"] = {k: other["flow_rims"].get(k, v) for k, v in inputs["flow_rims"].items()}
            inputs["flows"] = {k: other["flows"].get(k, v) for k, v in inputs["flows"].items()}
        else:
            raise ValueError(part)
    for part in removes:
        cut = float("." + part[-2:]) if part[-2:].isdigit() else None
        if cut is not None and part[:-2] == "balls":
            inputs["balls"] = [b for b in inputs["balls"] if b.confidence >= cut]
            for f in frames:
                if f.get("ball") is not None and f["ball"].confidence < cut:
                    f["ball"] = None
        elif cut is not None and part[:-2] == "bib":
            for f in frames:
                f["events"] = [e for e in f["events"] if e[0] != "ball_in_basket" or e[1] >= cut]
        elif cut is not None and part[:-2] == "rims":
            for f in frames:
                f["rims"] = [r for r in f.get("rims") or [] if r[0] >= cut]
        elif part == "bibev":
            for f in frames:
                f["events"] = [e for e in f["events"] if e[0] != "ball_in_basket"]
        elif part == "bibballs":
            drop = {f["frame"] for f in frames if is_bib_ball(f.get("ball"), f, width, height)}
            inputs["balls"] = [b for b in inputs["balls"] if b.frame not in drop]
            for f in frames:
                if f["frame"] in drop:
                    f["ball"] = None
        else:
            raise ValueError(part)
    return inputs


def run(args: tuple[str, str]) -> tuple[str, list | str]:
    variant, job = args
    import cv2
    cv2.setNumThreads(1)
    from app import evaluation as EV
    from app.analyzer import fit_calibration, score_clip
    try:
        inputs = build(variant, job)
        job_dir = JOBS / job
        landmarks = EV._court_landmarks(job, EV._settings(job_dir), MAIN / "eval" / "court_landmarks.json")
        if landmarks and inputs["game_mode"]:
            inputs["court_landmarks"], inputs["calibration"] = fit_calibration(landmarks, inputs["width"], inputs["height"])
        source = next(iter(sorted(job_dir.glob("input.*"))), None)
        cache = None
        if inputs["calibration"] is not None and source is not None:
            saved = RUNS[variant[0]] / job / "scoring_inputs.pkl.gz"
            key = EV._court_map_key(inputs["court_landmarks"], saved, source)
            cache = OUT.parent / "court-maps" / f"{job}-{variant[0]}-{key}.pkl"
        scored = score_clip(inputs, None, source, court_map_cache=cache)
        return job, [shot.to_dict() for shot in scored["shots"]]
    except Exception as exc:  # reported per clip
        return job, f"{type(exc).__name__}: {exc}"


def jobs() -> list[str]:
    from app import evaluation as EV
    seen = []
    for label in EV.read_labels(LABELS):
        if label.job_id not in seen:
            seen.append(label.job_id)
    return seen


def main() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "court-maps").mkdir(exist_ok=True)
    only = None
    variants = []
    for arg in sys.argv[1:]:
        if arg.startswith("--jobs="):
            only = arg.split("=", 1)[1].split(",")
        else:
            variants.append(arg)
    todo = only or jobs()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as pool:
        for variant in variants:
            results = dict(pool.map(run, [(variant, job) for job in todo], chunksize=4))
            failed = {job: r for job, r in results.items() if isinstance(r, str)}
            path = OUT / f"{variant}.json"
            if only and path.exists():
                results = {**json.loads(path.read_text()), **results}
            path.write_text(json.dumps(results))
            print(variant, "clips", len(results), "failed", len(failed), list(failed.items())[:3], flush=True)


if __name__ == "__main__":
    main()

"""Pair the two arms' reports shot by shot and describe, for each labeled shot that got worse,
what each arm's observations held around it.

    PYTHONPATH=. python scripts/detector_diagnosis/paired.py

Writes OUT/paired.json: one row per labeled shot with both arms' state, the matched shots'
evidence and per-arm observation counts in the shot's window.
"""
from __future__ import annotations

import json
from pathlib import Path

MAIN = Path("/Users/ishaanmehta/Documents/ballform")
ARMS = MAIN / "eval" / "staging" / "speed" / "detector-precision"
DIRS = {"B": ARMS / "fp32-main", "N": ARMS / "epoch10-model"}
OUT = MAIN / "eval" / "staging" / "detector-diagnosis"


def rim_at(frames, frame):
    """The most confident rim box (x1, y1, x2, y2) on the sampled frame nearest ``frame`` that has one."""
    best = None
    for f in frames:
        if f.get("rims") and (best is None or abs(f["frame"] - frame) < abs(best["frame"] - frame)):
            best = f
    return max(best["rims"], key=lambda r: r[0])[1] if best else None


def window_stats(inputs: dict, release_s: float) -> dict:
    from replay_swaps import is_bib_ball
    fps, width, height = inputs["fps"], inputs["width"], inputs["height"]
    lo, hi = (release_s - .6) * fps, (release_s + 3.) * fps
    frames = [f for f in inputs["player_frames"] if lo <= f["frame"] <= hi]
    events = {}
    for f in frames:
        for kind, conf, _ in f.get("events", []):
            e = events.setdefault(kind, [0, 0.])
            e[0] += 1
            e[1] = max(e[1], conf)
    around = [f for f in inputs["player_frames"] if (release_s - .5) * fps <= f["frame"] <= (release_s + .5) * fps]
    role = {}
    for f in around:
        for kind, conf, _ in f.get("events", []):
            role[kind] = max(role.get(kind, 0.), conf)
    balls = [f["ball"] for f in frames if f.get("ball") is not None]
    flight = [f["ball"] for f in frames if f.get("ball") is not None and f["frame"] >= release_s * fps]
    near = bib = 0
    last_near = None
    for f in frames:
        ball = f.get("ball")
        if ball is None or f["frame"] < release_s * fps:
            continue
        rim = rim_at(frames, f["frame"])
        if rim is None:
            continue
        x1, y1, x2, y2 = rim
        w = x2 - x1
        aspect = width / height
        if abs(ball.x - (x1 + x2) / 2) <= 1.5 * w and y1 - 1.5 * w * aspect <= ball.y <= y2 + 1.5 * w * aspect:
            near += 1
            last_near = f["frame"]
            bib += is_bib_ball(ball, f, width, height)
    return {"sampled": len(frames), "rim_frames": sum(bool(f.get("rims")) for f in frames),
            "ball_frames": len(balls), "flight_ball_frames": len(flight),
            "ball_near_rim_frames": near, "near_rim_bib_balls": bib,
            "bib_frames": events.get("ball_in_basket", [0, 0.])[0], "bib_peak": round(events.get("ball_in_basket", [0, 0.])[1], 2),
            "role_peaks": {k: round(v, 2) for k, v in role.items() if k != "ball_in_basket"},
            "possession_frames": sum(bool(f.get("possession")) for f in around)}


def main() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from app import evaluation as EV
    from app.analyzer import load_scoring_inputs
    reports = {arm: json.loads((d / "report.json").read_text()) for arm, d in DIRS.items()}
    indexed = {arm: EV._index(r)[0] for arm, r in reports.items()}
    rows = []
    cache: dict = {}

    def inputs(arm, job):
        if (arm, job) not in cache:
            if len(cache) > 8:
                cache.clear()
            cache[arm, job] = load_scoring_inputs(DIRS[arm] / "runs" / job / "scoring_inputs.pkl.gz")
        return cache[arm, job]

    for key, before in indexed["B"].items():
        after = indexed["N"].get(key)
        if after is None:
            continue
        a, b = EV._shot_state(before), EV._shot_state(after)
        row = {"job": key[0], "label_release_s": key[1], "label_outcome": before["outcome"].split(" / ")[0],
               "label_type": before["shot_type"].split(" / ")[0], "B": a, "N": b,
               "B_pred": {"release_s": before["predicted_release_s"], "outcome": before["outcome"].split(" / ")[1],
                          "type": before["shot_type"].split(" / ")[1]},
               "N_pred": {"release_s": after["predicted_release_s"], "outcome": after["outcome"].split(" / ")[1],
                          "type": after["shot_type"].split(" / ")[1]}}
        changed = (a["found"] != b["found"] or a["right"] != b["right"] or a["type_right"] != b["type_right"])
        row["changed"] = changed
        for arm, pred in (("B", row["B_pred"]), ("N", row["N_pred"])):
            result = json.loads((DIRS[arm] / "runs" / key[0] / "result.json").read_text())
            shot = next((s for s in result["shots"] if pred["release_s"] is not None
                         and abs(s["release_s"] - pred["release_s"]) < 1e-6), None)
            if shot:
                pred["evidence"] = shot["evidence"]
                pred["path"] = (shot.get("attempt") or {}).get("path", "arc")
                pred["outcome_confidence"] = shot.get("outcome_confidence")
            pred["rim_detected_frames"] = result["diagnostics"].get("rim_detected_frames")
            pred["rim_source"] = result["diagnostics"].get("rim_source")
            pred["all_shots"] = [(s["release_s"], s["outcome"], s.get("shot_type")) for s in result["shots"]]
            pred["obs"] = window_stats(inputs(arm, key[0]), key[1])
        rows.append(row)
    (OUT / "paired.json").write_text(json.dumps(rows, indent=1))
    both = [r for r in rows if r["B"]["found"] and r["N"]["found"]]
    judged = [r for r in both if r["B"]["judged"]]
    print("pairs", len(rows), "found", sum(r["B"]["found"] for r in rows), "->", sum(r["N"]["found"] for r in rows),
          "lost", sum(r["B"]["found"] and not r["N"]["found"] for r in rows),
          "gained", sum(not r["B"]["found"] and r["N"]["found"] for r in rows))
    print("outcome right in both-found", sum(r["B"]["right"] for r in judged), "->", sum(r["N"]["right"] for r in judged),
          "lost", sum(r["B"]["right"] and not r["N"]["right"] for r in judged),
          "gained", sum(not r["B"]["right"] and r["N"]["right"] for r in judged))


if __name__ == "__main__":
    main()

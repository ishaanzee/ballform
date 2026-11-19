"""Match a shooter's free-throw signature to the player templates in form_db.json.

The model: one free throw of a player is that player's own form plus shot-to-shot variation,
and the variation has the same covariance for every player (pooled over all of them, since
no player has enough free throws to estimate his own). The distance to a player is then the
difference in units of that variation, a Mahalanobis distance, so a measurement that wanders
from shot to shot counts little and two that move together are not counted twice.

- A template from few free throws is uncertain. Its measurements are pulled toward the
  average player by how much of the spread between templates is sampling noise, and the
  distance to it allows for the noise that is left.
- How settled the closest player is comes from redrawing the shooter's free throws within
  the shot-to-shot variation and counting how often each player comes first.

scripts/formdb/build.py builds the templates.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.form_signature import FEATURES, JOINTS, SKELETON_TIMES

DB_PATH = Path(__file__).with_name("form_db.json")
# Shoulder width over torso length. Side-on broadcast free throws measure 0.17-0.27, oblique ones 0.37+.
MAX_SIDE_SHOULDER_WIDTH = 0.35
MAX_DRIFT = 0.3   # torso lengths the feet may move in the frame in the 0.8 s before release
SIDES = ("near", "far")
COVARIANCE_SHRINK = 0.5   # of the pooled shot-to-shot covariance toward its diagonal
MIN_WITHIN = 0.05         # smallest shot-to-shot sd used, as a share of the spread between players
DRAWS = 400               # redraws of the shooter's free throws for how settled the ranking is
# Smallest difference worth telling a shooter about, by unit.
MIN_DIFFERENCE = {"°": 5.0, "torso": 0.1, "s": 0.08}
# feature -> (what to do when yours is lower than the player's, what to do when it is higher)
ADVICE = {
    "set_elbow_deg": ("Keep your shooting arm more open at the set point", "Fold your shooting arm more at the set point"),
    "set_height": ("Bring the ball higher before you push", "Start your push from a lower set point"),
    "set_forward": ("Set the ball further out in front of your face", "Bring your set point closer to your head"),
    "release_elbow_deg": ("Extend your elbow more fully through the release", "Release with a little more bend left in the elbow"),
    "release_height": ("Reach higher at release", "Release lower and more out in front"),
    "release_arm_deg": ("Finish with your arm more upright", "Finish with your arm reaching more toward the rim"),
    "extend_time_s": ("Slow the push from set point to release", "Push from set point to release faster"),
    "lift_time_s": ("Bring the ball up more slowly", "Bring the ball up faster"),
    "knee_bend_deg": ("Bend your knees less", "Bend your knees more"),
    "knee_lead_s": ("Start your knee bend earlier before the release", "Time your knee bend closer to the release"),
    "trunk_lean_deg": ("Lean a little more toward the rim at release", "Stay more upright at release"),
    "follow_hold_s": ("Hold your follow-through longer", "Drop your follow-through sooner"),
}


def _median(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return float(np.median(kept)) if kept else None


def _spread(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return float(np.std(kept, ddof=1)) if len(kept) >= 2 else None


def median_features(reps: Sequence[dict]) -> dict[str, float | None]:
    return {name: _median([r["features"].get(name) for r in reps]) for name in FEATURES}


def median_skeleton(reps: Sequence[dict]) -> list[dict | None]:
    frames = []
    for i in range(len(SKELETON_TIMES)):
        seen = [r["skeleton"][i] for r in reps if len(r.get("skeleton") or []) > i and r["skeleton"][i]]
        frames.append({joint: [round(float(np.median([f[joint][k] for f in seen])), 3) for k in (0, 1)]
                       for joint in JOINTS} if seen else None)
    return frames


def _build_view(players: Sequence[dict]) -> dict:
    entries = [{"name": p["name"], "hand": p.get("hand", "right"), "reps": len(p["reps"]),
                "features": median_features(p["reps"]),
                "spread": {name: _spread([r["features"].get(name) for r in p["reps"]]) for name in FEATURES},
                "counts": {name: sum(r["features"].get(name) is not None for r in p["reps"]) for name in FEATURES},
                "skeleton": median_skeleton(p["reps"])} for p in players]
    features = {}
    for name in FEATURES:
        medians = [e["features"][name] for e in entries if e["features"][name] is not None]
        spreads = [e["spread"][name] for e in entries if e["spread"][name] is not None]
        if len(medians) < 2 or not spreads:
            continue
        between, within = float(np.std(medians, ddof=1)), float(np.sqrt(np.mean(np.square(spreads))))
        if between <= 1e-9:
            continue
        within = max(within, MIN_WITHIN * between)
        # The templates spread out by their own sampling noise too; what is left is how much players differ.
        noise = float(np.mean([within ** 2 / e["counts"][name] for e in entries if e["counts"][name]]))
        features[name] = {"scale": round(between, 4), "within": round(within, 4),
                          "weight": round(between ** 2 / (between ** 2 + within ** 2), 3),
                          "mean": float(np.mean(medians)), "true": math.sqrt(max(between ** 2 - noise, 0.0))}
    names = list(features)
    for entry in entries:
        # Pulled toward the average player by the share of a template's value that is sampling noise.
        entry["template"] = {}
        for name in names:
            value, info, count = entry["features"][name], features[name], entry["counts"][name]
            keep = info["true"] ** 2 / (info["true"] ** 2 + info["within"] ** 2 / count) if count else 0.0
            entry["template"][name] = None if value is None else round(info["mean"] + keep * (value - info["mean"]), 4)
    # Pooled shot-to-shot covariance: each free throw's difference from its own player's mean.
    residuals = []
    for player in players:
        rows = np.asarray([[np.nan if r["features"].get(n) is None else r["features"][n] for n in names]
                           for r in player["reps"]], dtype=float).reshape(-1, len(names))
        counts = np.isfinite(rows).sum(axis=0)
        means = np.asarray([np.mean(column[np.isfinite(column)]) if np.isfinite(column).any() else np.nan for column in rows.T])
        centred = (rows - means) * np.sqrt(np.where(counts > 1, counts / np.maximum(counts - 1, 1), np.nan))
        residuals.append(centred)
    residuals = np.concatenate(residuals) if residuals else np.zeros((0, len(names)))
    covariance = np.zeros((len(names), len(names)))
    for i in range(len(names)):
        for j in range(len(names)):
            both = np.isfinite(residuals[:, i]) & np.isfinite(residuals[:, j])
            covariance[i, j] = float(np.mean(residuals[both, i] * residuals[both, j])) if both.sum() >= 2 else 0.0
    sd = np.asarray([features[n]["within"] for n in names])
    scale = np.sqrt(np.clip(np.diag(covariance), 1e-18, None))
    # As correlations, shrunk toward none, on the pooled sd of each measurement.
    covariance = (1 - COVARIANCE_SHRINK) * covariance / np.outer(scale, scale) * np.outer(sd, sd) if len(names) else covariance
    covariance[np.diag_indices(len(names))] = sd ** 2
    view = {"features": {n: {k: features[n][k] for k in ("scale", "within", "weight")} for n in names},
            "covariance": [[round(float(v), 8) for v in row] for row in covariance], "players": entries}
    # How far apart two players typically are: the scale of the similarity score.
    apart = [d for a in entries for b in entries if a is not b
             for d in [_distance(a["template"], b, view)[0]] if d is not None]
    view["typical_distance"] = round(float(np.median(apart)), 4) if apart else None
    return view


def build_db(players: Sequence[dict], min_reps: int = 2) -> dict:
    """players: [{"name", "hand", "reps": [signature, ...]}] -> the form_db.json content.

    One set of templates per camera side: "near" when the shooting arm is on the camera's
    side of the body, "far" when it is on the other. A broadcast sees a shooter from one side
    at each basket, and the same free throw measures differently from the two."""
    views = {}
    for side in SIDES:
        split = [{**p, "reps": [r for r in p["reps"] if r.get("arm_side", "near") == side]} for p in players]
        views[side] = _build_view([p for p in split if len(p["reps"]) >= min_reps])
    return {"version": 3, "shot": "free throw", "views": views}


def load_db(path: Path = DB_PATH) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _metric(player: dict, view: dict, names: Sequence[str]) -> np.ndarray:
    """Inverse covariance of one free throw's difference from this player's template, on the
    measurements ``names``: shot-to-shot variation plus what is uncertain in a template made
    from ``counts`` free throws."""
    index = [list(view["features"]).index(name) for name in names]
    wider = np.sqrt(1 + 1 / np.asarray([max(player["counts"][name], 1) for name in names], dtype=float))
    return np.linalg.inv(np.asarray(view["covariance"], dtype=float)[np.ix_(index, index)] * np.outer(wider, wider))


def _distance(mine: dict, player: dict, view: dict) -> tuple[float | None, dict[str, float]]:
    """Distance from a shooter's measurements to a player's template in units of shot-to-shot
    variation (root mean square over the measurements both have), and each measurement's own
    squared difference in those units."""
    names = [n for n in view["features"] if mine.get(n) is not None and player["template"].get(n) is not None]
    if not names:
        return None, {}
    difference = np.asarray([mine[n] - player["template"][n] for n in names])
    inverse = _metric(player, view, names)
    squared = float(difference @ inverse @ difference) / len(names)
    own = difference ** 2 * (1 + 1 / np.asarray([max(player["counts"][n], 1) for n in names])) ** -1 \
        / np.asarray([view["features"][n]["within"] ** 2 for n in names])
    return math.sqrt(max(squared, 0.0)), dict(zip(names, (float(v) for v in own)))


def _first_shares(mine: dict, reps: int, view: dict, draws: int = DRAWS) -> dict[str, float]:
    """Share of redraws in which each player is the closest, when the shooter's measurements
    are redrawn within the shot-to-shot variation of ``reps`` free throws."""
    names = [n for n in view["features"] if mine.get(n) is not None]
    players = [p for p in view["players"] if all(p["template"].get(n) is not None for n in names)]
    if not names or not players:
        return {}
    index = [list(view["features"]).index(name) for name in names]
    covariance = np.asarray(view["covariance"], dtype=float)[np.ix_(index, index)]
    centre = np.asarray([mine[n] for n in names])
    samples = np.random.default_rng(0).multivariate_normal(centre, covariance / max(reps, 1), size=draws, method="cholesky")
    distances = np.empty((len(players), draws))
    for row, player in enumerate(players):
        difference = samples - np.asarray([player["template"][n] for n in names])
        distances[row] = np.einsum("ij,jk,ik->i", difference, _metric(player, view, names), difference)
    first = np.bincount(np.argmin(distances, axis=0), minlength=len(players)) / draws
    return {player["name"]: float(share) for player, share in zip(players, first)}


def _format(name: str, value: float) -> str:
    unit = FEATURES[name][1]
    return f"{value:.0f}°" if unit == "°" else f"{value:.2f} s" if unit == "s" else f"{value:.2f} torso lengths"


def feedback(mine: dict, player: dict, view: dict, limit: int = 3) -> list[dict]:
    """The measured differences that matter most for looking like ``player``, largest first.
    The numbers quoted are the player's measured medians, not the template pulled toward the
    average player."""
    features = view["features"]
    _, parts = _distance(mine, player, view)
    notes = []
    for name in sorted(parts, key=parts.get, reverse=True):
        yours, theirs = mine[name], player["features"][name]
        # Inside the player's own rep-to-rep variation there is nothing to change.
        if abs(yours - theirs) <= max(player["spread"].get(name) or 0.0, features[name]["within"],
                                      MIN_DIFFERENCE[FEATURES[name][1]]):
            continue
        advice = ADVICE[name][0 if yours < theirs else 1]
        notes.append({"feature": name, "label": FEATURES[name][0], "yours": round(yours, 3), "theirs": round(theirs, 3),
                      "text": f"{advice}: yours is {_format(name, yours)}, {player['name']}'s is {_format(name, theirs)}."})
        if len(notes) == limit:
            break
    return notes


def _comparison(mine: dict, player: dict, features: dict) -> list[dict]:
    return [{"feature": name, "label": FEATURES[name][0], "unit": FEATURES[name][1],
             "yours": None if mine[name] is None else round(mine[name], 3),
             "theirs": player["features"].get(name), "weight": features[name]["weight"]} for name in features]


def match(reps: Sequence[dict], db: dict | None = None, detail: int = 5) -> dict | None:
    """Rank the database players by similarity to these reps. The ``detail`` closest carry
    what to change to look like them, the measurements side by side and their skeleton.
    None without reps or a database."""
    db = db if db is not None else load_db()
    if not reps or not db:
        return None
    sides = [r.get("arm_side", "near") for r in reps]
    side = max(SIDES, key=sides.count)
    view = (db.get("views") or {}).get(side)
    if not view or not view["players"] or not view["features"] or not view.get("typical_distance"):
        return None
    reps = [r for r, s in zip(reps, sides) if s == side]
    mine, features = median_features(reps), view["features"]
    ranked = []
    shares = _first_shares(mine, len(reps), view)
    for player in view["players"]:
        distance, _ = _distance(mine, player, view)
        if distance is not None:
            # 100 is identical; 37 is as alike as two typical players are to each other.
            ranked.append(({"name": player["name"], "distance": round(distance, 3),
                            "similarity": round(100 * math.exp(-(distance / view["typical_distance"]) ** 2)),
                            "first_share": round(shares.get(player["name"], 0.0), 3), "reps": player["reps"]}, player))
    if not ranked:
        return None
    ranked.sort(key=lambda entry: entry[0]["distance"])
    for entry, player in ranked[:detail]:
        entry.update(feedback=feedback(mine, player, view), features=_comparison(mine, player, features),
                     skeleton=player["skeleton"])
    widths = [r["shoulder_width"] for r in reps if r.get("shoulder_width") is not None]
    notes = []
    if widths and float(np.median(widths)) > MAX_SIDE_SHOULDER_WIDTH:
        notes.append("This clip is not a side view, and the player templates are. Film from the side, level with "
                     "the free-throw line, or the match mostly reflects the camera angle.")
    other = (db.get("views") or {}).get(SIDES[1 - SIDES.index(side)]) or {"players": []}
    if len(other["players"]) > len(view["players"]):
        notes.append(f"Only {len(view['players'])} of {len(other['players'])} players have templates from this side. "
                     "Film from the side " + ("opposite" if side == "near" else "of") + " your shooting hand to "
                     "be compared with all of them.")
    drifts = [r["placement"]["drift"] for r in reps if (r.get("placement") or {}).get("drift") is not None]
    if drifts and float(np.median(drifts)) > MAX_DRIFT:
        notes.append("The camera or your feet moved during the free throws. The measurements follow your body, "
                     "but a moving camera blurs the pose; a still camera measures better.")
    leading = sorted(ranked, key=lambda entry: entry[0]["first_share"], reverse=True)[:2]
    if shares and leading[0][0]["first_share"] < 0.5:
        notes.append("The closest player is not settled by these free throws: redrawing them within normal "
                     "shot-to-shot variation puts " + " and ".join(
                         f"{entry['name']} first {round(100 * entry['first_share'])}% of the time" for entry, _ in leading)
                     + ". More free throws in the clip narrow it down.")
    if len(reps) < 3:
        notes.append(f"Based on {len(reps)} free throw{'s' if len(reps) != 1 else ''}. Five or more in one clip "
                     "gives a steadier match.")
    consistency = []
    for name, info in features.items():
        spread = _spread([r["features"].get(name) for r in reps])
        if spread is not None:
            consistency.append({"feature": name, "label": FEATURES[name][0], "unit": FEATURES[name][1],
                                "yours": round(spread, 3), "players": info["within"]})
    return {"shot": db.get("shot", "free throw"), "reps": len(reps), "arm_side": side,
            "release_times_s": [r["release_s"] for r in reps],
            "placements": [r.get("placement") for r in reps], "matches": [entry for entry, _ in ranked],
            "consistency": consistency, "notes": notes,
            "skeleton": {"times": list(SKELETON_TIMES), "yours": median_skeleton(reps)}}

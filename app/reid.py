"""Player identities repaired after tracking: a track that changed player is split, and a
player who was lost and tracked again under a new number gets the old one back.

The online tracker (app/tracking.py) follows motion from frame to frame. It loses a player
who is hidden or leaves the picture, and when two players cross it can carry on with the
wrong one. Both are repaired here, once the whole camera segment is known:

- Split. A track whose jersey goes from one team's colour to the other's has changed
  player. With a calibrated court, so has one whose floor position jumps further than a
  player can run.
- Join. A later fragment is given an earlier fragment's identity when the two are never in
  the picture together, wear the same uniform, the player could have covered the floor
  between them in the time, and they look alike. If two earlier fragments fit about
  equally well, the fragment keeps its own number: a duplicate label is a smaller error
  than a wrong name.

How a player looks is the colour of the jersey and of twelve strips along the arms, legs
and feet, plus the head: skin, sleeves, tights, socks and shoes are what differ between
teammates. Colour cannot name a player on its own (teammates often look alike), but it can
choose between the few players who were out of sight at the time.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from app.court_map import teams as split_teams
from app.models import PoseFrame

VISIBLE = .5
MIN_TORSO_PX = 12.
# Strips along a limb: (from, to, start, end as fractions of the limb, half width in torso lengths).
REGIONS = {
    "upper_arm_l": ("left_shoulder", "left_elbow", .35, .9, .05), "upper_arm_r": ("right_shoulder", "right_elbow", .35, .9, .05),
    "forearm_l": ("left_elbow", "left_wrist", .15, .8, .04), "forearm_r": ("right_elbow", "right_wrist", .15, .8, .04),
    "shorts_l": ("left_hip", "left_knee", .05, .4, .07), "shorts_r": ("right_hip", "right_knee", .05, .4, .07),
    "thigh_l": ("left_hip", "left_knee", .7, .95, .05), "thigh_r": ("right_hip", "right_knee", .7, .95, .05),
    "shin_l": ("left_knee", "left_ankle", .2, .75, .04), "shin_r": ("right_knee", "right_ankle", .2, .75, .04),
    "foot_l": ("left_knee", "left_ankle", 1.05, 1.2, .05), "foot_r": ("right_knee", "right_ankle", 1.05, 1.2, .05),
}
HEAD_RADIUS = .12          # torso lengths around the nose
LOOK_SIZE = 3 * (len(REGIONS) + 1)


def body_look(lab: np.ndarray, pose: PoseFrame) -> tuple[float | None, ...] | None:
    """Colour of each body region of a pose in one frame (OpenCV 8-bit Lab image), three
    values per region in REGIONS order and then the head; None where a region is not seen."""
    return body_looks(lab, [pose])[0]


_STEPS = {(start, end): np.linspace(start, end, 9) for _, _, start, end, _ in REGIONS.values()} | {(0, 1): np.linspace(0, 1, 9)}
_ACROSS = np.array((-1, -.5, 0, .5, 1))


def body_looks(lab: np.ndarray, poses: list[PoseFrame]) -> list[tuple[float | None, ...] | None]:
    """body_look for every pose of a frame.

    A region's colour is the median Lab value (0-1) over a 9 x 5 grid of pixels along its
    limb: nine steps from the strip's start to its end, five across from one half width to
    the other. It is None when the limb is under 2 px long or fewer than 20 of the 45 pixels
    are in the picture. All strips of all poses are sampled in one pass: a frame of ten
    players has about 150, and one at a time they were most of the frame loop's appearance
    time. The pixels are whole 8-bit numbers, so the median is exact however it is found.
    """
    height, width = lab.shape[:2]
    looks: list[list[float | None] | None] = [None] * len(poses)
    starts, ends, steps, halves, owners = [], [], [], [], []
    for index, pose in enumerate(poses):
        at = {name: (p[0] * width, p[1] * height) for name, p in pose.landmarks.items()
              if p[2] >= VISIBLE and all(math.isfinite(v) for v in p)}
        if any(name not in at for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")):
            continue
        ls, rs, lh, rh = (np.array(at[name]) for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
        torso = float(np.linalg.norm((ls + rs) / 2 - (lh + rh) / 2))
        if torso < MIN_TORSO_PX:
            continue
        looks[index] = [None] * LOOK_SIZE
        for slot, (a, b, start, end, half) in enumerate(REGIONS.values()):
            if a in at and b in at:
                starts.append(at[a]), ends.append(at[b]), steps.append(_STEPS[start, end])
                halves.append(half * torso), owners.append((index, 3 * slot))
        nose = pose.landmarks.get("nose")
        if nose is not None and nose[2] >= .3:
            x, y, radius = nose[0] * width, nose[1] * height, HEAD_RADIUS * torso
            starts.append((x - radius, y - 0)), ends.append((x + radius, y + 0)), steps.append(_STEPS[0, 1])
            halves.append(radius), owners.append((index, 3 * len(REGIONS)))
    if starts:
        a = np.array(starts, dtype=float)
        along = np.array(ends, dtype=float) - a
        length = np.sqrt(along[:, 0] * along[:, 0] + along[:, 1] * along[:, 1])
        long_enough = np.flatnonzero(length >= 2)
        a, along, length = a[long_enough], along[long_enough], length[long_enough]
        across = np.stack([-along[:, 1], along[:, 0]], axis=1) / length[:, None]
        offsets = _ACROSS[None, :] * np.array(halves)[long_enough, None]
        # start + step * along + k * half width * across, for every strip, k and step.
        points = ((a[:, None, :] + np.array(steps)[long_enough][:, :, None] * along[:, None, :])[:, None, :, :]
                  + (offsets[:, :, None] * across[:, None, :])[:, :, None, :])
        xs = np.rint(points[..., 0]).astype(int).reshape(len(a), 45)
        ys = np.rint(points[..., 1]).astype(int).reshape(len(a), 45)
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        counts = inside.sum(axis=1)
        values = lab[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)].astype(np.int16)
        values[~inside] = 256  # sorts after every colour value
        values.sort(axis=1)
        rows = np.arange(len(a))
        # The median of the samples inside the picture: the middle one, or the two middle ones' mean.
        medians = (values[rows, np.maximum(counts - 1, 0) // 2].astype(float) + values[rows, counts // 2]) / 2
        colours = medians / 255.
        for row, strip in enumerate(long_enough):
            if counts[row] >= 20:
                index, slot = owners[strip]
                looks[index][slot:slot + 3] = [round(float(v), 3) for v in colours[row]]
    return [None if look is None else tuple(look) for look in looks]


# Spread (1.4826 x the median absolute difference) between two sightings of the same player a
# second apart, per region as (lightness, a, b): jersey, then REGIONS, then head. Measured
# on 120 broadcast clips (docs/game-mode.md). Lightness moves with the light and the pose,
# so it counts for much less than hue.
LOOK_SCALE = 1.5           # the same player's looks differ by a median 1.5 of these; with it a true pair reads about 1
NOISE = np.array([
    (.067, .009, .021),                                              # jersey
    (.063, .012, .018), (.063, .012, .018),                          # upper arms
    (.061, .012, .022), (.061, .012, .022),                          # forearms
    (.052, .010, .017), (.052, .010, .017),                          # shorts
    (.077, .012, .022), (.077, .012, .022),                          # thighs
    (.059, .008, .018), (.059, .008, .018),                          # shins
    (.114, .012, .024), (.114, .012, .024),                          # feet
    (.064, .012, .024),                                              # head
]).reshape(-1) * LOOK_SCALE
MIN_SHARED = 9             # colour values two fragments must both have to be compared
MIN_SIGHTINGS = 5          # of a region, for its colour to count; of a fragment, to be judged at all
TEAM_SHARE = .4            # a jersey within this share of the two uniforms' distance of one of them wears it
TEAM_WINDOW_S = .3         # the uniform is read as the majority over this long each way
MIN_TEAM_RUN_S = .4        # a change of uniform shorter than this is another player passing in front
MIN_END_RUN_S = .25        # ... unless the track starts or ends with it
JUMP_FT = 8.               # a floor position this much further on than running allows: a different player
RUN_FT_S = 25.             # no player covers the floor faster
EDGE_S = .5                # a fragment's floor position at its start or end is its median over this long
USUAL_FT, USUAL_FT_S = 4., 8.   # how far players usually are from where they were lost: 4 ft plus 8 ft/s
MAX_COST = 1.6             # a join costlier than this is not made (1 is a typical true join)
MAX_COST_UNPLACED = 1.1    # ... without floor positions, where only the look speaks
MARGIN = .35               # another candidate within this cost: do not guess


def _nanmedian(values: np.ndarray) -> np.ndarray:
    """Median down the first axis ignoring nan; nan where a column has nothing else."""
    empty = ~np.isfinite(values).any(axis=0)
    median = np.nanmedian(np.where(empty, 0., values), axis=0)
    median[empty] = np.nan
    return median


@dataclass
class _Fragment:
    track: int
    poses: list[PoseFrame]
    frames: np.ndarray           # (n,)
    look: np.ndarray             # (n, 3 + LOOK_SIZE): jersey then body_look, nan where unseen
    floor: np.ndarray            # (n, 2) court feet, nan where unknown

    def median_look(self) -> np.ndarray:
        look = _nanmedian(self.look)
        look[np.isfinite(self.look).sum(axis=0) < MIN_SIGHTINGS] = np.nan
        return look

    def edge_floor(self, frame: int, before: bool, fps: float) -> np.ndarray | None:
        """Median floor position over the EDGE_S up to (before) or from this frame."""
        span = EDGE_S * fps
        near = ((self.frames <= frame) & (self.frames >= frame - span)) if before else (
            (self.frames >= frame) & (self.frames <= frame + span))
        points = self.floor[near & np.isfinite(self.floor[:, 0])]
        return np.median(points, axis=0) if len(points) else None


def _row(pose: PoseFrame) -> list[float]:
    jersey = pose.appearance if pose.appearance is not None else (math.nan,) * 3
    look = pose.look if pose.look is not None else (None,) * LOOK_SIZE
    return [*jersey, *(math.nan if v is None else v for v in look)]


def _fragment(track: int, poses: list[PoseFrame], floors: list) -> _Fragment:
    return _Fragment(track, poses, np.asarray([p.frame for p in poses]),
                     np.asarray([_row(p) for p in poses], dtype=float).reshape(-1, 3 + LOOK_SIZE),
                     np.asarray([(math.nan, math.nan) if f is None else f for f in floors], dtype=float).reshape(-1, 2))


def _cut(fragment: _Fragment, at: list[int]) -> list[_Fragment]:
    """The fragment cut before each index in ``at``."""
    edges = [0, *sorted(set(at)), len(fragment.poses)]
    return [_Fragment(fragment.track, fragment.poses[a:b], fragment.frames[a:b], fragment.look[a:b], fragment.floor[a:b])
            for a, b in zip(edges, edges[1:]) if b > a]


def look_distance(a: np.ndarray, b: np.ndarray) -> float | None:
    """How unlike two median looks are, in units of the difference between two sightings of
    one player (root mean square over the colour values both have), or None with too few."""
    shared = np.isfinite(a) & np.isfinite(b)
    if shared.sum() < MIN_SHARED:
        return None
    return float(np.sqrt(np.mean(((a - b)[shared] / NOISE[shared]) ** 2)))


_SHORTS = [3 * (1 + list(REGIONS).index(name)) for name in ("shorts_l", "shorts_r")]


def _uniform_reading(look: np.ndarray) -> np.ndarray:
    """Per sighting, the uniform's colour: the middle of the jersey and the two shorts legs,
    channel by channel, where at least two of them are seen. One reading alone is often
    something else (an arm across the chest, the number, a player in front)."""
    parts = np.stack([look[:, :3]] + [look[:, i:i + 3] for i in _SHORTS])        # (3, n, 3)
    reading = _nanmedian(parts)
    reading[np.isfinite(parts[:, :, 0]).sum(axis=0) < 2] = np.nan
    return reading


def _uniforms(fragments: list[_Fragment]) -> list[np.ndarray]:
    colours = {}
    for index, fragment in enumerate(fragments):
        reading = _uniform_reading(fragment.look)
        reading = reading[np.isfinite(reading[:, 0])]
        if len(reading) >= 10:
            colours[index] = np.median(reading, axis=0)
    return split_teams(colours)[1]


def _wearing(look: np.ndarray, uniforms: list[np.ndarray]) -> np.ndarray:
    """Per sighting, which uniform (0 or 1) is worn, or -1 when that is not clear: the
    jersey and each shorts leg that is seen (at least two of the three) must all be that
    uniform's colour."""
    if not uniforms:
        return np.full(len(look), -1)
    apart = float(np.linalg.norm(uniforms[0] - uniforms[1]))
    parts = np.stack([look[:, :3]] + [look[:, i:i + 3] for i in _SHORTS])                    # (3, n, 3)
    distance = np.stack([np.linalg.norm(parts - uniform, axis=2) for uniform in uniforms])  # (2, 3, n)
    seen = np.isfinite(distance[0])
    worn = np.full(look.shape[0], -1)
    for k in (0, 1):
        worn[(seen.sum(axis=0) >= 2) & np.all(~seen | (distance[k] <= TEAM_SHARE * apart), axis=0)] = k
    return worn


def _uniform_changes(fragment: _Fragment, uniforms: list[np.ndarray], fps: float) -> list[int]:
    """Indices where the fragment's jersey goes from one uniform to the other and stays."""
    worn = _wearing(fragment.look, uniforms)
    frames = fragment.frames
    if len(set(worn[worn >= 0])) < 2:
        return []
    window = TEAM_WINDOW_S * fps
    smooth = np.full(len(worn), -1)
    for i, frame in enumerate(frames):
        near = worn[(np.abs(frames - frame) <= window) & (worn >= 0)]
        if len(near):
            ones = int(near.sum())
            smooth[i] = -1 if 2 * ones == len(near) else int(2 * ones > len(near))
    runs: list[list[int]] = []      # [uniform, first index, last index]
    for i, value in enumerate(smooth):
        if value < 0:
            continue
        if runs and runs[-1][0] == value:
            runs[-1][2] = i
        else:
            runs.append([int(value), i, i])
    # A short run inside the track is someone passing in front; at either end it is where the
    # track came from, or went to, another player.
    long = [run for k, run in enumerate(runs) if (frames[run[2]] - frames[run[1]]) / fps >= (
        MIN_END_RUN_S if k in (0, len(runs) - 1) else MIN_TEAM_RUN_S)]
    return [b[1] for a, b in zip(long, long[1:]) if a[0] != b[0]]


def _floor_jumps(fragment: _Fragment, fps: float) -> list[int]:
    """Indices where the floor position is suddenly further on than a player can run."""
    cuts = []
    known = np.isfinite(fragment.floor[:, 0])
    for i in range(1, len(fragment.frames)):
        before = fragment.floor[max(0, i - 5):i][known[max(0, i - 5):i]]
        after = fragment.floor[i:i + 5][known[i:i + 5]]
        if len(before) < 3 or len(after) < 3:
            continue
        seconds = (fragment.frames[i] - fragment.frames[i - 1]) / fps
        if np.linalg.norm(np.median(after, axis=0) - np.median(before, axis=0)) > JUMP_FT + RUN_FT_S * (seconds + 4 / fps):
            cuts.append(i)
    # One jump shows as a run of neighbouring indices: cut once, in its middle.
    groups: list[list[int]] = []
    for i in cuts:
        if groups and i - groups[-1][-1] <= 5:
            groups[-1].append(i)
        else:
            groups.append([i])
    return [group[len(group) // 2] for group in groups]


def _join_cost(a: _Fragment, b: _Fragment, looks: dict[int, np.ndarray], teams: dict[int, int], fps: float
               ) -> float | None:
    """Cost of b being the player of a, where b lies after a or wholly inside one of a's gaps;
    None when it cannot be. About 1 for a typical true join."""
    start, end = b.frames[0], b.frames[-1]
    inside = (a.frames >= start) & (a.frames <= end)
    if inside.any() or a.frames[0] > start:
        return None
    if teams.get(id(a)) is not None and teams.get(id(b)) is not None and teams[id(a)] != teams[id(b)]:
        return None
    look = look_distance(looks[id(a)], looks[id(b)])
    if look is None:
        return None
    before, after = a.frames[a.frames < start], a.frames[a.frames > end]
    moved, placed = 0., True
    for a_frame, b_frame, a_before in ((before[-1], start, True), (after[0] if len(after) else None, end, False)):
        if a_frame is None:
            continue
        here = a.edge_floor(a_frame, a_before, fps)
        there = b.edge_floor(b_frame, not a_before, fps)
        if here is None or there is None:
            placed = False
            continue
        seconds = abs(b_frame - a_frame) / fps
        distance = float(np.linalg.norm(here - there))
        if distance > JUMP_FT + RUN_FT_S * seconds:
            return None
        moved = max(moved, distance / (USUAL_FT + USUAL_FT_S * seconds))
    cost = math.sqrt((look ** 2 + moved ** 2) / 2) if placed else look
    return cost if cost <= (MAX_COST if placed else MAX_COST_UNPLACED) else None


def _merge(a: _Fragment, b: _Fragment) -> _Fragment:
    order = np.argsort(np.concatenate([a.frames, b.frames]), kind="stable")
    poses = a.poses + b.poses
    return _Fragment(a.track, [poses[i] for i in order], np.concatenate([a.frames, b.frames])[order],
                     np.concatenate([a.look, b.look])[order], np.concatenate([a.floor, b.floor])[order])


def reidentify(frames: list[dict], fps: float, next_id: int,
               floor: Callable[[PoseFrame], tuple[float, float] | None] | None = None) -> dict:
    """Repair the track ids of one camera segment in place (see the module text). ``floor``
    gives a pose's floor position in court feet where the court is calibrated. New ids, for
    the parts split off, start at ``next_id``. Returns {"split": how many tracks were cut,
    "joined": {old id: kept id}, "joins": [(kept id, joined id, frame found again, cost)],
    "next_id": the next unused id}."""
    by_track: dict[int, tuple[list, list]] = {}
    for frame in frames:
        for pose in frame["players"]:
            if pose.track_id is not None:
                poses, floors = by_track.setdefault(pose.track_id, ([], []))
                poses.append(pose)
                floors.append(floor(pose) if floor is not None else None)
    if not any(pose.look is not None for poses, _ in by_track.values() for pose in poses):
        return {"split": 0, "joined": {}, "joins": [], "next_id": next_id}    # measured before looks were kept
    fragments = [_fragment(track, poses, floors) for track, (poses, floors) in by_track.items()]
    uniforms = _uniforms(fragments)

    split = 0
    pieces: list[_Fragment] = []
    for fragment in fragments:
        parts = _cut(fragment, _uniform_changes(fragment, uniforms, fps))
        parts = [piece for part in parts for piece in _cut(part, _floor_jumps(part, fps))]
        split += len(parts) > 1
        for part in parts[1:]:
            part.track = next_id
            next_id += 1
            for pose in part.poses:
                pose.track_id = part.track
        pieces += parts

    def describe(fragment: _Fragment) -> None:
        looks[id(fragment)] = fragment.median_look()
        worn = _wearing(fragment.look, uniforms)
        worn = worn[worn >= 0]
        teams[id(fragment)] = (int(2 * worn.sum() > len(worn)) if len(worn) >= MIN_SIGHTINGS
                               and abs(2 * worn.sum() - len(worn)) >= .5 * len(worn) else None)

    looks: dict[int, np.ndarray] = {}
    teams: dict[int, int | None] = {}
    active = [piece for piece in pieces if len(piece.poses) >= MIN_SIGHTINGS]
    for fragment in active:
        describe(fragment)
    costs: dict[tuple[int, int], float | None] = {}

    def cost(a: _Fragment, b: _Fragment) -> float | None:
        key = (id(a), id(b))
        if key not in costs:
            costs[key] = _join_cost(a, b, looks, teams, fps)
        return costs[key]

    joined: dict[int, int] = {}
    log: list[tuple[int, int, int, float]] = []     # kept id, joined id, frame it was found again, cost
    while True:
        options = [(value, i, j) for i, a in enumerate(active) for j, b in enumerate(active)
                   if i != j and (value := cost(a, b)) is not None]
        best = None
        for value, i, j in sorted(options):
            a, b = active[i], active[j]
            # Another identity for b, or another fragment that would take the same place in a.
            rivals = [v for v, i2, j2 in options if v < value + MARGIN and (
                (j2 == j and i2 != i) or
                (i2 == i and j2 != j and not set(active[j2].frames.tolist()).isdisjoint(b.frames.tolist())))]
            if not rivals:
                best = (i, j)
                break
        if best is None:
            break
        a, b = active[best[0]], active[best[1]]
        merged = _merge(a, b)
        for pose in b.poses:
            pose.track_id = a.track
        joined = {old: (a.track if kept == b.track else kept) for old, kept in joined.items()}
        joined[b.track] = a.track
        log.append((a.track, b.track, int(b.frames[0]), round(costs[(id(a), id(b))], 2)))
        active = [f for f in active if f is not a and f is not b] + [merged]
        describe(merged)
    return {"split": split, "joined": joined, "next_id": next_id, "joins": log}

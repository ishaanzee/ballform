"""The ball's flight in feet, from one calibrated camera: release height, arc, entry angle and
whether the shot came down short or long.

One camera does not see depth. Gravity pins it only in principle: on broadcast footage,
moving a whole path a foot nearer the camera changes its fit by half a pixel, so a free
three-dimensional fit lands several feet off. Instead the flight is taken to lie in the
vertical plane from the shooter's spot on the floor to the rim, which is where a shot is
aimed. Each detection of the ball is then one point in that plane (its camera ray cut by the
plane), and the points are fitted with a straight line along the floor and a parabola in
height. What a single camera cannot give is how far left or right of the rim the ball
passed: that is the direction the plane takes away.

Heights are calibrated on the rim. A floor homography fixes the camera only through
assumptions about the lens, and the camera it gives reads heights a few per cent low. The
rim is 10 ft up in every gym, so each clip's heights are scaled until the rim's detected
position reads 10 ft. The parabola's curvature is left free; it should come out as gravity,
and a fit where it does not is not reported.

Court feet: x across the court from the lane's centre line, y from the baseline, z up.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from app.court import Camera, camera_from_homography

RIM_TYPES = {"layup", "dunk", "layup or dunk", "tip"}

GRAVITY = 32.174            # ft/s²
RIM_HEIGHT = 10.0
BALL_RADIUS = 0.39          # 29.5 in circumference
CLEAR_OF_RIM = RIM_HEIGHT + BALL_RADIUS   # above this on the way down the ball has touched nothing
MIN_RIM_FRAMES = 10
RIM_SCALE_RANGE = (0.85, 1.1)   # plausible ratio of the camera model's rim height to 10 ft
MIN_SHOT_FT = 4.0           # nearer the rim than this there is no arc to fit
START_AFTER_S = 0.03        # after the release, when the hand is off the ball
WINDOW_S = 2.2
FIRST_S = 0.33              # the fit starts from this much flight and grows detection by detection
MIN_POINTS = 6
OFF_PATH_FT = 0.6           # a detection further off the path is not the ball in free flight
# What a fit must show to be reported.
MIN_PLANE_ANGLE_DEG = 20.0  # between the camera's line of sight and the plane of the shot
GRAVITY_RANGE = (24.0, 40.0)
MIN_SPAN_S = 0.45
MAX_REACH_S = 0.35          # from the last detection used to the rim
# Spread of the short/long reading on made shots, which pass within about 0.4 ft of the rim's centre.
DEPTH_SD_FT = 0.5
FLIGHT_METRICS = ("release_height_ft", "apex_height_ft", "launch_angle_deg", "entry_angle_deg",
                  "release_speed_ft_s", "flight_time_s", "rim_depth_ft")


def cameras(court_map) -> dict[int, Camera]:
    """The camera of every reliably mapped frame of a court map (app/camera_motion.py)."""
    found = {}
    for number, mapping in court_map.frames.items():
        if not mapping.reliable:
            continue
        try:
            camera = camera_from_homography(np.linalg.inv(mapping.image_to_court), court_map.width, court_map.height)
        except np.linalg.LinAlgError:
            continue
        if camera is not None:
            found[number] = camera
    return found


def _rim_boxes(rims, frames) -> dict[int, Sequence[float]]:
    if isinstance(rims, Mapping):
        return {f: box for f, box in rims.items() if box is not None}
    return {f: rims for f in frames} if rims is not None else {}


def height_scale(cams: Mapping[int, Camera], rims, size: tuple[int, int], rim_xy: Sequence[float]) -> float | None:
    """Ratio of the height the camera model gives the rim to its true 10 ft, on the median
    over frames. The model's height is where the ray through the detected rim's centre
    passes closest to the vertical line over the rim's floor point. ``rims`` holds rim boxes
    (x, y, width, height as fractions of the frame) by frame, or one box for a fixed camera.
    None when the rim was seen in too few mapped frames or reads implausibly."""
    width, height = size
    foot, up, heights = np.array([rim_xy[0], rim_xy[1], 0.0]), np.array([0.0, 0.0, 1.0]), []
    for frame, box in _rim_boxes(rims, cams).items():
        camera = cams.get(frame)
        if camera is None:
            continue
        ray = camera.ray(((box[0] + box[2] / 2) * width, (box[1] + box[3] / 2) * height))
        offset = camera.center - foot
        along, across = float(up @ ray), 1 - float(up @ ray) ** 2
        if across < 1e-9:
            continue
        heights.append(float(up @ offset) + (along * float(up @ offset) - float(ray @ offset)) / across * along)
    if len(heights) < MIN_RIM_FRAMES:
        return None
    scale = float(np.median(heights)) / RIM_HEIGHT
    return scale if RIM_SCALE_RANGE[0] <= scale <= RIM_SCALE_RANGE[1] else None


def in_plane(camera: Camera, pixel: Sequence[float], spot: Sequence[float], toward: np.ndarray) -> tuple[float, float, float] | None:
    """Where the camera ray through ``pixel`` cuts the vertical plane through ``spot`` along
    the unit floor direction ``toward``: (feet along the floor from the spot, height, sine
    of the angle between the ray and the plane). None when the ray runs along the plane."""
    normal = np.array([-toward[1], toward[0], 0.0])
    ray = camera.ray(pixel)
    facing = float(normal @ ray)
    if abs(facing) < 1e-6:
        return None
    distance = float(normal @ (np.array([spot[0], spot[1], 0.0]) - camera.center)) / facing
    if distance <= 0:
        return None
    point = camera.center + distance * ray
    return float((point[:2] - np.asarray(spot)) @ toward), float(point[2]), abs(facing)


@dataclass(frozen=True)
class Flight:
    """along(t) = start + speed * t; height(t) = height0 + rise * t - gravity / 2 * t², with
    t in seconds from the release."""
    start: float
    speed: float
    height0: float
    rise: float
    gravity: float
    points: int
    first_s: float
    last_s: float
    height_error_ft: float
    along_error_ft: float

    def height(self, t: float) -> float:
        return self.height0 + self.rise * t - self.gravity / 2 * t * t

    def along(self, t: float) -> float:
        return self.start + self.speed * t

    def comes_down_through(self, height: float) -> float | None:
        """Seconds after the release when the ball descends through ``height``."""
        inside = self.rise ** 2 - 2 * self.gravity * (height - self.height0)
        return (self.rise + math.sqrt(inside)) / self.gravity if self.gravity > 0 and inside >= 0 else None


def _parabola(t: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.c_[np.ones(len(t)), t, -0.5 * t * t], z, rcond=None)[0]


def _line(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.c_[np.ones(len(t)), t], s, rcond=None)[0]


def fit_flight(times: Sequence[float], along: Sequence[float], heights: Sequence[float]) -> Flight | None:
    """Fit the free flight that starts with the first detections: the longest run one path
    explains, growing detection by detection and stopping when two in a row fall off it (the
    rim, the backboard, a hand), then cut back to before the ball could touch the rim."""
    t, s, z = (np.asarray(v, dtype=float) for v in (times, along, heights))
    first = int(np.searchsorted(t, t[0] + FIRST_S)) + 1 if len(t) else 0
    if first < MIN_POINTS or first > len(t):
        return None
    end, misses = first, 0
    curve, line = _parabola(t[:end], z[:end]), _line(t[:end], s[:end])
    for i in range(first, len(t)):
        expected = (curve[0] + curve[1] * t[i] - 0.5 * curve[2] * t[i] ** 2, line[0] + line[1] * t[i])
        if math.hypot(z[i] - expected[0], s[i] - expected[1]) > OFF_PATH_FT:
            misses += 1
            if misses >= 2:
                break
            continue
        misses, end = 0, i + 1
        curve, line = _parabola(t[:end], z[:end]), _line(t[:end], s[:end])
    for _ in range(3):
        curve = _parabola(t[:end], z[:end])
        inside = curve[1] ** 2 - 2 * curve[2] * (CLEAR_OF_RIM - curve[0])
        if curve[2] <= 0 or inside < 0:
            break
        clear = int(np.searchsorted(t[:end], (curve[1] + math.sqrt(inside)) / curve[2], side="right"))
        if clear == end or clear < MIN_POINTS:
            break
        end = clear
    curve, line = _parabola(t[:end], z[:end]), _line(t[:end], s[:end])
    fitted_z = curve[0] + curve[1] * t[:end] - 0.5 * curve[2] * t[:end] ** 2
    return Flight(float(line[0]), float(line[1]), float(curve[0]), float(curve[1]), float(curve[2]), end,
                  float(t[0]), float(t[end - 1]), float(np.std(z[:end] - fitted_z)),
                  float(np.std(s[:end] - line[0] - line[1] * t[:end])))


def shot_flight(balls: Sequence, cams: Mapping[int, Camera], size: tuple[int, int], release_s: float,
                spot: Sequence[float], rim_xy: Sequence[float], scale: float) -> tuple[dict | None, str]:
    """Flight measurements of one shot, or None and why not. ``balls`` are detections with
    frame, time_s and x, y as fractions of the frame; ``spot`` is the shooter's floor spot
    and ``scale`` the clip's height scale (height_scale)."""
    width, height = size
    spot, rim_xy = np.asarray(spot, dtype=float), np.asarray(rim_xy, dtype=float)
    distance = float(np.linalg.norm(rim_xy - spot))
    if distance < MIN_SHOT_FT:
        return None, "the shot was taken at the rim"
    toward = (rim_xy - spot) / distance
    points = []
    for ball in balls:
        if not release_s + START_AFTER_S <= ball.time_s <= release_s + WINDOW_S or ball.frame not in cams:
            continue
        cut = in_plane(cams[ball.frame], (ball.x * width, ball.y * height), spot, toward)
        if cut is not None:
            points.append((ball.time_s - release_s, cut[0], cut[1] / scale, cut[2]))
    if len(points) < MIN_POINTS:
        return None, "the ball was seen in too few frames after the release"
    points.sort()
    times, along, heights, facing = (np.asarray(v) for v in zip(*points))
    angle = math.degrees(math.asin(min(1.0, float(np.median(facing)))))
    if angle < MIN_PLANE_ANGLE_DEG:
        return None, f"the camera looks along the line of the shot ({angle:.0f}° off it)"
    flight = fit_flight(times, along, heights)
    if flight is None:
        return None, "the ball was not followed far enough after the release"
    if not GRAVITY_RANGE[0] < flight.gravity < GRAVITY_RANGE[1]:
        return None, f"the path does not curve as a falling ball's does ({flight.gravity:.0f} ft/s², gravity is 32.2)"
    if flight.last_s - flight.first_s < MIN_SPAN_S:
        return None, f"the ball was followed for only {flight.last_s - flight.first_s:.2f} s of flight"
    arrival = flight.comes_down_through(RIM_HEIGHT)
    if arrival is None:
        return None, "the fitted path does not reach rim height"
    if arrival - flight.last_s > MAX_REACH_S:
        return None, f"the ball was lost {arrival - flight.last_s:.2f} s before it reached the rim"
    fall = flight.gravity * arrival - flight.rise
    return {
        "release_height_ft": round(flight.height(0.0), 1),
        "apex_height_ft": round(flight.height0 + flight.rise ** 2 / (2 * flight.gravity), 1),
        "launch_angle_deg": round(math.degrees(math.atan2(flight.rise, flight.speed)), 1),
        "entry_angle_deg": round(math.degrees(math.atan2(fall, flight.speed)), 1),
        "release_speed_ft_s": round(math.hypot(flight.speed, flight.rise), 1),
        "flight_time_s": round(arrival, 2),
        # Along the line from the shooter to the rim: negative short of the rim's centre, positive past it.
        "rim_depth_ft": round(flight.along(arrival) - distance, 1),
        "fit": {"gravity_ft_s2": round(flight.gravity, 1), "points": flight.points,
                "followed_s": round(flight.last_s - flight.first_s, 2), "height_error_ft": round(flight.height_error_ft, 2),
                "along_error_ft": round(flight.along_error_ft, 2), "plane_angle_deg": round(angle), "height_scale": round(scale, 3)},
    }, ""


def add_flight_metrics(shots: Sequence, balls: Sequence, court_map, rims) -> None:
    """Add each shot's flight to its game metrics, next to the floor measurements they need
    (app/game.add_court_metrics): the shooter's spot defines the plane of the shot."""
    cams = cameras(court_map)
    court, size = court_map.court, (court_map.width, court_map.height)
    # The rim tracked for scoring is the one the play is at; it is over one basket or the other.
    scales = {end: height_scale(cams, rims, size, rim_xy)
              for end, rim_xy in (("near", court.rim), ("far", (-court.rim[0], court.dims["length"] - court.rim[1])))}
    for shot in shots:
        game = shot.game
        if game is None:
            continue
        metrics = game["metrics"]
        for key in FLIGHT_METRICS:   # present only when measured; the evidence says why not
            metrics.pop(key, None)
        game.pop("flight_fit", None)
        spot = game.get("shooter_floor_ft")
        if getattr(shot, "shot_type", None) in RIM_TYPES:
            continue   # a layup, dunk or tip has no arc to fit
        if spot is None:
            game["evidence"].append("Ball flight: unavailable without the shooter's spot on the floor.")
            continue
        # The basket of the half the shooter stands in (the template is symmetric under a half turn).
        length = court.dims["length"]
        rim = court.rim if spot[1] <= length / 2 else (-court.rim[0], length - court.rim[1])
        scale = scales["near" if spot[1] <= length / 2 else "far"]
        if scale is None:
            game["evidence"].append("Ball flight: unavailable because the rim was not seen in enough calibrated frames "
                                    "to set the height scale.")
            continue
        found, why = shot_flight(balls, cams, size, shot.release_s, spot, rim, scale)
        if found is None:
            game["evidence"].append(f"Ball flight: unavailable because {why}.")
            continue
        fit = found.pop("fit")
        metrics.update(found)
        game["flight_fit"] = fit
        depth = found["rim_depth_ft"]
        where = ("at the rim's centre" if abs(depth) < 0.05 else f"{abs(depth):.1f} ft {'short of' if depth < 0 else 'past'} "
                 "the rim's centre")
        game["evidence"].append(
            f"Ball flight: {fit['points']} detections over {fit['followed_s']:.2f} s fitted in the vertical plane from the "
            f"shooter to the rim (heights within {fit['height_error_ft']:.2f} ft, fitted gravity {fit['gravity_ft_s2']:.1f} "
            f"ft/s² against 32.2, heights scaled by 1/{fit['height_scale']:.3f} so the rim reads 10 ft). It came down "
            f"through rim height {where} along that line, give or take about {DEPTH_SD_FT} ft; how far left or right "
            "it passed cannot be seen from one camera.")

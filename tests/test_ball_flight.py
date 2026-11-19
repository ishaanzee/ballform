import math
from types import SimpleNamespace

import numpy as np
import pytest

from app import ball_flight
from app.ball_flight import GRAVITY, add_flight_metrics, fit_flight, height_scale, in_plane, shot_flight
from app.court import Camera, template
from app.models import Detection

SIZE = (1920, 1080)
FPS = 60
COURT = template("nba")
RIM = np.array([*COURT.rim, 10.0])


def camera(centre=(-110.0, 50.0, 38.0), look=(0.0, 18.0, 6.0), focal=4200.0):
    """A broadcast camera high on the sideline, looking at the lane."""
    centre = np.asarray(centre, dtype=float)
    forward = np.asarray(look, dtype=float) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    k = np.array([[focal, 0.0, SIZE[0] / 2], [0.0, focal, SIZE[1] / 2], [0.0, 0.0, 1.0]])
    return Camera(k, np.stack([right, down, forward]), centre)


def pixel(cam, point):
    image = cam.k @ cam.r @ (np.asarray(point, dtype=float) - cam.center)
    return image[:2] / image[2]


def shot(cam, spot=(-6.0, 29.0), release_height=8.5, time_to_rim=1.25, depth=0.0, squash=1.0, release_s=1.0, noise=0.0):
    """Detections of a ball that leaves ``release_height`` over ``spot`` and comes down through
    rim height ``depth`` feet past the rim's centre. ``squash`` scales every height, as a
    camera model that reads heights low would see them."""
    spot = np.asarray(spot, dtype=float)
    distance = float(np.linalg.norm(RIM[:2] - spot))
    toward = (RIM[:2] - spot) / distance
    speed = (distance + depth) / time_to_rim
    rise = (10.0 - release_height + GRAVITY / 2 * time_to_rim ** 2) / time_to_rim
    rng, balls = np.random.default_rng(3), []
    for frame in range(round((release_s + time_to_rim + 0.5) * FPS)):
        t = frame / FPS - release_s
        if t < -0.1:
            continue
        # After the rim the ball drops straight down through the net.
        flight = min(t, time_to_rim)
        point = np.array([*(spot + toward * speed * flight), release_height + rise * flight - GRAVITY / 2 * flight ** 2])
        if t > time_to_rim:
            point[2] -= 12.0 * (t - time_to_rim)
        point[2] *= squash
        u, v = pixel(cam, point) + rng.normal(0, noise, 2)
        balls.append(Detection(frame, frame / FPS, u / SIZE[0], v / SIZE[1], 0.9))
    return balls, {"distance": distance, "rise": rise, "speed": speed}


def rim_boxes(cam, frames, squash=1.0):
    u, v = pixel(cam, RIM * [1, 1, squash])
    return {f: (u / SIZE[0] - 0.01, v / SIZE[1] - 0.005, 0.02, 0.01) for f in frames}


def test_a_ray_is_cut_by_the_plane_of_the_shot():
    cam = camera()
    toward = np.array([0.0, -1.0])
    along, height, facing = in_plane(cam, pixel(cam, (-6.0, 20.0, 12.0)), (-6.0, 29.0), toward)
    assert (along, height) == pytest.approx((9.0, 12.0), abs=1e-6) and 0.5 < facing <= 1
    # A camera standing in the plane sees it edge on.
    edge_on = camera(centre=(-6.0, 120.0, 30.0), look=(-6.0, 10.0, 8.0))
    assert in_plane(edge_on, pixel(edge_on, (-6.0, 20.0, 12.0)), (-6.0, 29.0), toward) is None


def test_flight_is_measured_in_feet():
    cam = camera()
    balls, truth = shot(cam, depth=-1.0)
    cams = {b.frame: cam for b in balls}
    found, why = shot_flight(balls, cams, SIZE, 1.0, (-6.0, 29.0), COURT.rim, 1.0)
    assert why == ""
    assert found["release_height_ft"] == pytest.approx(8.5, abs=0.1)
    assert found["apex_height_ft"] == pytest.approx(8.5 + truth["rise"] ** 2 / (2 * GRAVITY), abs=0.1)
    assert found["launch_angle_deg"] == pytest.approx(math.degrees(math.atan2(truth["rise"], truth["speed"])), abs=0.5)
    assert found["entry_angle_deg"] == pytest.approx(
        math.degrees(math.atan2(GRAVITY * 1.25 - truth["rise"], truth["speed"])), abs=0.5)
    assert found["flight_time_s"] == pytest.approx(1.25, abs=0.02)
    assert found["rim_depth_ft"] == pytest.approx(-1.0, abs=0.1)
    assert found["fit"]["gravity_ft_s2"] == pytest.approx(GRAVITY, abs=0.3)
    # The net is not part of the flight: detections after the rim are left out.
    assert found["fit"]["followed_s"] < 1.25


def test_pixel_noise_moves_the_depth_by_inches():
    cam = camera()
    balls, _ = shot(cam, depth=0.5, noise=1.5)
    found, _ = shot_flight(balls, {b.frame: cam for b in balls}, SIZE, 1.0, (-6.0, 29.0), COURT.rim, 1.0)
    assert found["rim_depth_ft"] == pytest.approx(0.5, abs=0.3)


def test_heights_are_scaled_until_the_rim_reads_ten_feet():
    cam = camera()
    balls, _ = shot(cam, squash=0.96)
    cams = {b.frame: cam for b in balls}
    scale = height_scale(cams, rim_boxes(cam, cams, squash=0.96), SIZE, COURT.rim)
    assert scale == pytest.approx(0.96, abs=0.003)
    # One box for a fixed camera reads the same.
    assert height_scale(cams, next(iter(rim_boxes(cam, cams, squash=0.96).values())), SIZE, COURT.rim) == pytest.approx(scale)
    raw, _ = shot_flight(balls, cams, SIZE, 1.0, (-6.0, 29.0), COURT.rim, 1.0)
    fixed, _ = shot_flight(balls, cams, SIZE, 1.0, (-6.0, 29.0), COURT.rim, scale)
    assert raw["fit"]["gravity_ft_s2"] == pytest.approx(0.96 * GRAVITY, abs=0.3) and raw["rim_depth_ft"] < -0.3
    assert fixed["fit"]["gravity_ft_s2"] == pytest.approx(GRAVITY, abs=0.3)
    assert fixed["rim_depth_ft"] == pytest.approx(0.0, abs=0.1) and fixed["release_height_ft"] == pytest.approx(8.5, abs=0.1)
    # Too few rim sightings, or a rim that reads nowhere near 10 ft, set no scale.
    assert height_scale(cams, dict(list(rim_boxes(cam, cams).items())[:5]), SIZE, COURT.rim) is None
    assert height_scale(cams, rim_boxes(cam, cams, squash=0.7), SIZE, COURT.rim) is None
    assert height_scale(cams, None, SIZE, COURT.rim) is None


def test_a_flight_that_cannot_be_trusted_is_not_reported():
    cam = camera()
    balls, _ = shot(cam)
    cams = {b.frame: cam for b in balls}
    assert "at the rim" in shot_flight(balls, cams, SIZE, 1.0, (1.0, 7.0), COURT.rim, 1.0)[1]
    assert "too few frames" in shot_flight(balls[:8], cams, SIZE, 1.0, (-6.0, 29.0), COURT.rim, 1.0)[1]
    lost = [b for b in balls if b.time_s < 1.6]   # the ball leaves the picture 0.65 s before the rim
    assert "before it reached the rim" in shot_flight(lost, cams, SIZE, 1.0, (-6.0, 29.0), COURT.rim, 1.0)[1]
    # Slow motion: the ball falls at a quarter of gravity.
    slow = [Detection(b.frame, 1.0 + (b.time_s - 1.0) * 2, b.x, b.y, b.confidence) for b in balls]
    frames = {b.frame: cam for b in slow}
    assert "falling ball" in shot_flight(slow, frames, SIZE, 1.0, (-6.0, 29.0), COURT.rim, 1.0)[1]
    # A camera behind the shooter looks along the shot.
    behind = camera(centre=(-10.0, 110.0, 30.0), look=(0.0, 10.0, 8.0))
    along, _ = shot(behind)
    assert "looks along the line of the shot" in shot_flight(
        along, {b.frame: behind for b in along}, SIZE, 1.0, (-6.0, 29.0), COURT.rim, 1.0)[1]
    assert fit_flight([0.0, 0.1], [0.0, 1.0], [8.0, 9.0]) is None


def _court_map(cam, frames):
    projection = cam.k @ cam.r @ np.c_[np.eye(3), -cam.center]
    to_court = np.linalg.inv(projection[:, [0, 1, 3]])
    mapping = SimpleNamespace(reliable=True, image_to_court=to_court)
    return SimpleNamespace(frames={f: mapping for f in frames}, width=SIZE[0], height=SIZE[1], court=COURT)


def _game_shot(spot, shot_type="jump shot"):
    game = {"metrics": {"rim_depth_ft": 9.9}, "evidence": [], "flight_fit": {"stale": True}}
    if spot is not None:
        game["shooter_floor_ft"] = list(spot)
    return SimpleNamespace(game=game, release_s=1.0, shot_type=shot_type)


def test_flight_is_added_to_the_shots_of_a_calibrated_game():
    cam = camera()
    balls, _ = shot(cam, depth=0.8, squash=0.97)
    frames = [b.frame for b in balls]
    court_map, rims = _court_map(cam, frames), rim_boxes(cam, frames, squash=0.97)
    jump, layup, unplaced, unscored = (_game_shot((-6.0, 29.0)), _game_shot((-6.0, 29.0), "layup"), _game_shot(None),
                                       SimpleNamespace(game=None, release_s=1.0, shot_type="jump shot"))
    add_flight_metrics([jump, layup, unplaced, unscored], balls, court_map, rims)
    metrics = jump.game["metrics"]
    assert set(ball_flight.FLIGHT_METRICS) <= set(metrics)
    assert metrics["rim_depth_ft"] == pytest.approx(0.8, abs=0.15) and metrics["release_height_ft"] == pytest.approx(8.5, abs=0.15)
    assert jump.game["flight_fit"]["height_scale"] == pytest.approx(0.97, abs=0.005)
    assert "0.8 ft past the rim's centre" in jump.game["evidence"][-1] and "left or right" in jump.game["evidence"][-1]
    # Nothing is left over from an earlier pass, and a shot without an arc or a spot gets none.
    for other in (layup, unplaced):
        assert not set(ball_flight.FLIGHT_METRICS) & set(other.game["metrics"]) and "flight_fit" not in other.game
    assert layup.game["evidence"] == [] and "shooter's spot" in unplaced.game["evidence"][0]
    add_flight_metrics([jump], balls, court_map, None)
    assert "rim_depth_ft" not in jump.game["metrics"] and "height scale" in jump.game["evidence"][-1]

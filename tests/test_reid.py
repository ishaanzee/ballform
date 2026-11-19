import cv2
import numpy as np

from app.models import PoseFrame
from app.reid import LOOK_SIZE, REGIONS, body_look, look_distance, reidentify

FPS = 30.
RED, BLACK = (.5, .72, .66), (.2, .52, .5)      # two uniforms (Lab, 0-1) that differ in hue
SKIN = {"a": (.55, .56, .60), "b": (.35, .55, .57), "c": (.70, .54, .58)}


def look_of(uniform, skin, sleeve=None):
    values = []
    for name in REGIONS:
        colour = uniform if name.startswith("shorts") else sleeve if sleeve and name.startswith("forearm") else skin
        values += list(colour)
    return tuple(values + list(skin))


def sightings(track, frames, uniform, skin, floor=None, sleeve=None):
    poses = []
    for frame in frames:
        pose = PoseFrame(frame, frame / FPS, {}, track, uniform)
        pose.look = look_of(uniform, skin, sleeve)
        pose.at = floor
        poses.append(pose)
    return poses


def segment(*groups):
    by_frame = {}
    for pose in (p for group in groups for p in group):
        by_frame.setdefault(pose.frame, []).append(pose)
    return [{"frame": frame, "players": players} for frame, players in sorted(by_frame.items())]


def bystanders(frames=range(0, 150)):
    """Two players per team who are tracked throughout, so the uniforms are known."""
    return [sightings(90, frames, RED, (.6, .5, .5)), sightings(91, frames, RED, (.3, .5, .5)),
            sightings(92, frames, BLACK, (.6, .5, .5)), sightings(93, frames, BLACK, (.3, .5, .5))]


def test_body_look_reads_each_region():
    image = np.full((400, 300, 3), (40, 40, 40), np.uint8)
    cv2.line(image, (100, 220), (100, 300), (0, 0, 255), 12)       # left thigh and shin in red
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    marks = {"left_shoulder": (100, 100), "right_shoulder": (160, 100), "left_hip": (100, 200), "right_hip": (160, 200),
             "left_knee": (100, 260), "left_ankle": (100, 320), "right_knee": (160, 260)}
    pose = PoseFrame(0, 0., {name: (x / 300, y / 400, .9) for name, (x, y) in marks.items()})
    look = body_look(lab, pose)
    assert len(look) == LOOK_SIZE
    names = list(REGIONS)
    shin, other_thigh = 3 * names.index("shin_l"), 3 * names.index("thigh_r")
    red = cv2.cvtColor(np.uint8([[[0, 0, 255]]]), cv2.COLOR_BGR2LAB)[0, 0] / 255
    assert np.allclose(look[shin:shin + 3], red, atol=.01)
    assert not np.allclose(look[other_thigh:other_thigh + 3], red, atol=.1)
    assert look[3 * names.index("shin_r")] is None                  # no right ankle
    assert look[-3:] == (None, None, None)                          # no nose


def test_body_look_needs_the_torso():
    lab = np.zeros((100, 100, 3), np.uint8)
    assert body_look(lab, PoseFrame(0, 0., {"left_shoulder": (.5, .5, .9)})) is None


def test_look_distance_needs_shared_regions():
    base = np.array((*RED, *look_of(RED, SKIN["a"])))
    assert look_distance(base, base) == 0
    assert look_distance(base, np.array((*RED, *look_of(RED, SKIN["b"])))) > 1
    sparse = np.full_like(base, np.nan)
    sparse[:3] = base[:3]
    assert look_distance(base, sparse) is None


def test_a_track_that_changes_uniform_is_split():
    switched = sightings(1, range(0, 60), RED, SKIN["a"]) + sightings(1, range(60, 120), BLACK, SKIN["a"])
    found = reidentify(segment(switched, *bystanders()), FPS, 100)
    assert found["split"] == 1
    assert {p.track_id for p in switched[:60]} == {1} and {p.track_id for p in switched[60:]} == {100}
    assert found["next_id"] == 101


def test_a_passing_player_in_front_does_not_split():
    track = (sightings(1, range(0, 60), RED, SKIN["a"]) + sightings(1, range(60, 66), BLACK, SKIN["a"])
             + sightings(1, range(66, 120), RED, SKIN["a"]))
    assert reidentify(segment(track, *bystanders()), FPS, 100)["split"] == 0


def test_a_lost_player_gets_the_old_number_back():
    before = sightings(1, range(0, 40), RED, SKIN["a"])
    after = sightings(7, range(100, 140), RED, SKIN["a"])
    found = reidentify(segment(before, after, *bystanders()), FPS, 100)
    assert found["joined"] == {7: 1} and {p.track_id for p in after} == {1}


def test_the_look_chooses_between_two_lost_teammates():
    lost_a, lost_b = sightings(1, range(0, 40), RED, SKIN["a"]), sightings(2, range(0, 40), RED, SKIN["b"])
    back_b, back_a = sightings(7, range(100, 140), RED, SKIN["b"]), sightings(8, range(100, 140), RED, SKIN["a"])
    found = reidentify(segment(lost_a, lost_b, back_a, back_b, *bystanders()), FPS, 100)
    assert found["joined"] == {7: 2, 8: 1}


def test_two_teammates_who_look_alike_are_not_guessed():
    lost_a, lost_b = sightings(1, range(0, 40), RED, SKIN["a"]), sightings(2, range(0, 40), RED, SKIN["a"])
    back = sightings(7, range(100, 140), RED, SKIN["a"])
    found = reidentify(segment(lost_a, lost_b, back, *bystanders()), FPS, 100)
    assert found["joined"] == {} and {p.track_id for p in back} == {7}


def test_the_floor_chooses_when_the_look_cannot():
    lost_a = sightings(1, range(0, 40), RED, SKIN["a"], floor=(-20., 10.))
    lost_b = sightings(2, range(0, 40), RED, SKIN["a"], floor=(20., 30.))
    back = sightings(7, range(55, 100), RED, SKIN["a"], floor=(18., 28.))
    found = reidentify(segment(lost_a, lost_b, back, *bystanders()), FPS, 100, lambda pose: pose.at)
    assert found["joined"] == {7: 2}


def test_an_opponent_or_a_player_still_in_view_is_never_joined():
    opponent = sightings(1, range(0, 40), BLACK, SKIN["a"])
    in_view = sightings(2, range(0, 140), RED, SKIN["a"])
    back = sightings(7, range(100, 140), RED, SKIN["a"])
    found = reidentify(segment(opponent, in_view, back, *bystanders()), FPS, 100)
    assert found["joined"] == {}


def test_a_floor_jump_splits_and_the_far_part_is_not_rejoined():
    track = sightings(1, range(0, 60), RED, SKIN["a"], floor=(0., 10.)) + sightings(1, range(60, 120), RED, SKIN["a"], floor=(0., 40.))
    found = reidentify(segment(track, *bystanders()), FPS, 100, lambda pose: pose.at)
    assert found["split"] == 1 and found["joined"] == {}
    assert {p.track_id for p in track[60:]} == {100}


def test_poses_measured_without_looks_are_left_alone():
    track = sightings(1, range(0, 60), RED, SKIN["a"]) + sightings(1, range(60, 120), BLACK, SKIN["a"])
    for pose in track:
        pose.look = None
    found = reidentify(segment(track), FPS, 100)
    assert found == {"split": 0, "joined": {}, "joins": [], "next_id": 100}

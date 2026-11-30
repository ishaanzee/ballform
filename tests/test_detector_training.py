import numpy as np
import pytest

from app import basketball
from scripts import build_detector_dataset as build
from scripts import train_detector as train


def test_schema_matches_the_shipped_detector():
    assert train.OUTPUTS == 11
    assert {slot for slot, name in train.SCHEMA.items() if name.startswith("ball")} == basketball.BALL_CLASSES
    assert {slot for slot, name in train.SCHEMA.items() if name.startswith("player")} == basketball.PLAYER_CLASSES
    assert train.SCHEMA[basketball.RIM_CLASS] == "rim" and train.SCHEMA[basketball.REFEREE_CLASS] == "referee"
    assert train.SCHEMA[basketball.POSSESSION_CLASS] == "player-in-possession"
    assert build.CLASS_NAMES == train.SCHEMA


def test_head_rows_return_to_category_ids():
    names = [train.SCHEMA[slot] for slot in sorted(train.SCHEMA)]   # rfdetr's order: ascending category id
    rows = train.schema_rows(names)
    assert rows == [None, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    weight = np.arange(11 * 3, dtype=np.float32).reshape(11, 3)     # 10 classes + rfdetr's spare slot
    bias = np.arange(11, dtype=np.float32)
    new_weight, new_bias = train.reorder_head(weight, bias, rows)
    assert new_weight.shape == (11, 3)
    assert (new_weight[1] == weight[0]).all() and (new_weight[10] == weight[9]).all()
    assert new_bias[10] == bias[9]
    # Slot 0 is unused in the shipped model: it must never score.
    assert not new_weight[0].any() and new_bias[0] <= -20


def test_head_rows_tolerate_a_missing_class_and_reject_an_unknown_one():
    names = [name for slot, name in sorted(train.SCHEMA.items()) if slot != 8]
    rows = train.schema_rows(names)
    assert rows[8] is None and rows[9] == 7 and rows[10] == 8
    with pytest.raises(ValueError):
        train.schema_rows(["ball", "hoop"])


def test_ball_matching_uses_centres():
    truth = [100., 100., 112., 112.]
    assert train.same_object(truth, [103., 103., 117., 117.], ball=True)
    assert not train.same_object(truth, [140., 100., 152., 112.], ball=True)
    assert not train.same_object([0., 0., 100., 100.], [60., 0., 160., 100.], ball=False)
    found = [(1, .9, 101., 101., 113., 113.), (1, .6, 100., 100., 112., 112.), (1, .5, 300., 300., 312., 312.)]
    matched, false = train.match([truth], found, ball=True)
    assert matched == [True] and false == 1      # the duplicate across views is one object
    assert train.GROUPS["ball"] == {1}           # ball-in-basket boxes the hoop, so it is scored apart


def test_groups_come_from_the_game_or_video():
    assert build.group_of("FIXED youtube:AXZdluPH6s8 Duke vs Elon") == "yt:AXZdluPH6s8"
    assert build.group_of("BKN@OKC 2026-02-20 ESPN event 401810663 Q2 10:30") == "game:BKN@OKC 2026-02-20"
    assert build.group_of("ESPN event 401810663 Q2") == "event:401810663"
    assert build.group_of("Same clip. Q2 10:29") is None


def test_splits_keep_each_game_or_video_whole():
    clips = {}
    for g in range(40):
        for c in range(3):
            clips[f"b{g}_{c}"] = {"group": f"game:{g}", "fixed": False}
    for v in range(9):
        for c in range(4):
            clips[f"f{v}_{c}"] = {"group": f"yt:{v}", "fixed": True}
    build.assign_splits(clips)
    by_group = {}
    for clip in clips.values():
        by_group.setdefault(clip["group"], set()).add(clip["split"])
    assert all(len(splits) == 1 for splits in by_group.values())
    fixed = [next(iter(by_group[f"yt:{v}"])) for v in range(9)]
    assert fixed.count("test") == 2 and fixed.count("valid") == 1


def _ball(x, y, score=.8, r=8.):
    return {"x": x, "y": y, "r": r, "score": score, "cls": 1, "box": [x - r, y - r, x + r, y + r]}


def test_tracks_need_several_sure_detections_and_movement():
    info = {"height": 1080, "stride": 1, "fps": 30., "analyzed": list(range(12))}
    moving = {f: [_ball(100 + 20 * f, 500 - 10 * f, .3 if f == 5 else .8)] for f in range(12) if f != 6}
    tracks = build.build_tracks(moving, info)
    assert len(tracks) == 1 and len(tracks[0]) == 11
    still = {f: [_ball(400, 300)] for f in range(12)}
    assert build.build_tracks(still, info) == []          # a 'ball' that never moves is not a track
    lone = {3: [_ball(400, 300, .4)]}
    assert build.build_tracks(lone, info) == []           # nor is a single weak detection


def test_predictions_interpolate_only_between_sure_detections():
    info = {"height": 1080, "stride": 1, "fps": 30., "analyzed": list(range(12))}
    balls = {f: [_ball(100 + 20 * f, 500, .3 if f == 5 else .8)] for f in range(12) if f != 6}
    tracks = build.build_tracks(balls, info)
    sure = build.predictions(tracks, 4, 1)[0]
    assert sure["kind"] == "track"
    weak, missing = build.predictions(tracks, 5, 1)[0], build.predictions(tracks, 6, 1)[0]
    assert weak["kind"] == missing["kind"] == "interp"
    assert missing["x"] == pytest.approx(220) and weak["x"] == pytest.approx(200)
    assert build.predictions(tracks, 20, 1) == []         # outside the track: nothing is claimed


def test_interpolated_ball_must_be_redetected_near_its_predicted_spot():
    pred = {"kind": "interp", "x": 200., "y": 300., "r": 8., "span": 40.}
    near = [(1, .35, 196., 296., 212., 312.)]
    far = [(1, .9, 400., 296., 416., 312.)]
    assert build.confirm(pred, near, "interp") is not None
    assert build.confirm(pred, far, "interp") is None
    assert build.confirm({**pred, "kind": "track"}, near, "track") is None   # a tracked ball needs 0.5 again


def test_still_spots_are_found_and_kept_out_of_tracks():
    info = {"height": 1080, "stride": 1, "fps": 30., "analyzed": list(range(60))}
    balls = {f: [_ball(900, 100, .7), _ball(100 + 15 * f, 600)] for f in range(60)}
    clusters, used = build.static_clusters(balls, info)
    assert len(clusters) == 1 and clusters[0]["x"] == pytest.approx(900)
    tracks = build.build_tracks(balls, info, skip=used)
    assert len(tracks) == 1 and all(c["y"] == 600 for c in tracks[0].values())


def test_net_zone_covers_the_net_below_the_ring():
    rim = [100., 50., 160., 70.]
    zone = build.net_zone(rim)
    assert build.inside((130, 110), zone) and not build.inside((130, 140), zone)
    assert build.inside((130, 140), build.under_net(rim))
    assert build.far_from({"x": 400., "y": 60.}, rim) and not build.far_from({"x": 200., "y": 60.}, rim)


def test_side_crop_fragments_are_dropped():
    width = 1920                      # side crops are x 0-1152 and 768-1920
    cut_by_left_crop = [4, .9, 1000., 300., 1151., 700.]
    cut_by_right_crop = [4, .9, 769., 300., 900., 700.]
    whole = [4, .9, 800., 300., 1000., 700.]
    assert build.whole_view([cut_by_left_crop, cut_by_right_crop, whole], width) == [whole]


def test_unattended_balls_are_not_ball_labels():
    assert build.STILL["ball_resting"].startswith("false")
    assert build.STILL["ball_held"] == build.STILL["ball_in_play"] == "ball"
    assert build.STILL["unsure"] == "unclear"


def test_blind_sets_are_named_for_exclusion():
    assert set(build.BLIND_FILES) >= {"holdout.csv", "holdout2.csv", "holdout3.csv", "holdout4.csv",
                                      "fixed-holdout.csv"}
    assert set(build.BLIND_STAGING) == {"holdout4", "fixed-holdout"}


def test_resume_picks_the_furthest_readable_checkpoint(tmp_path):
    epochs = {"last.ckpt": 7, "checkpoint_4.ckpt": 5, "checkpoint_best_total.pth": 9, "last_ema.pth": 9}
    read = lambda path: epochs[path.name]
    assert train.resume_point(tmp_path, read) == (None, 0)               # an empty folder starts fresh
    for name in epochs:
        (tmp_path / name).write_bytes(b"x")
    assert train.resume_point(tmp_path, read) == (tmp_path / "last.ckpt", 7)   # weights-only .pth files never count
    epochs["last.ckpt"] = None                                           # unreadable: the older archive is used
    assert train.resume_point(tmp_path, read) == (tmp_path / "checkpoint_4.ckpt", 5)
    assert train.completed_epochs(tmp_path / "last.ckpt") is None        # not a checkpoint at all


def test_training_plan_follows_the_resume_flag(tmp_path):
    read = lambda path: 3
    assert train.training_plan(tmp_path, 40, True, read) == ("fresh", None, 0)
    (tmp_path / "last.ckpt").write_bytes(b"x")
    assert train.training_plan(tmp_path, 40, False, read) == ("fresh", None, 0)   # without --resume: start over
    assert train.training_plan(tmp_path, 40, True, read) == ("resume", tmp_path / "last.ckpt", 3)
    assert train.training_plan(tmp_path, 3, True, read) == ("export", tmp_path / "last.ckpt", 3)


def test_train_arguments_include_resume(monkeypatch):
    seen = []
    monkeypatch.setattr(train, "train", seen.append)   # main() looks the function up when it builds the parser
    train.main(["train", "--output", "out", "--resume", "--epochs", "3", "--device", "mps"])
    train.main(["train", "--output", "out"])
    assert [(a.resume, a.epochs, a.device) for a in seen] == [(True, 3, "mps"), (False, 40, "cuda")]


def test_wandb_run_id_is_kept_for_a_resumed_run(tmp_path, monkeypatch):
    first = train.wandb_environment(tmp_path, "m640", fresh=True, environ={})
    assert first["WANDB_RUN_ID"].startswith("m640-") and first["WANDB_RESUME"] == "allow"
    assert first["WANDB_BASE_URL"] == train.WANDB_HOST
    assert first["WANDB_DISABLE_CODE"] == first["WANDB_DISABLE_GIT"] == "true"
    again = train.wandb_environment(tmp_path, "m640", environ={"WANDB_BASE_URL": "https://example.test"})
    assert again["WANDB_RUN_ID"] == first["WANDB_RUN_ID"]              # a restart continues the same run
    assert again["WANDB_BASE_URL"] == "https://example.test"
    assert train.wandb_environment(tmp_path, "m640", fresh=True, environ={})["WANDB_RUN_ID"] != first["WANDB_RUN_ID"]
    seen = []
    monkeypatch.setattr(train, "train", seen.append)
    train.main(["train", "--output", "out", "--wandb", "--multi-scale", "off"])
    assert (seen[0].wandb, seen[0].wandb_project, seen[0].wandb_run, seen[0].multi_scale) == (
        True, "ballform-detector", None, "off")


def test_an_early_stopped_run_exports_when_resumed(tmp_path):
    read = lambda path: 12
    (tmp_path / "last.ckpt").write_bytes(b"x")
    assert train.training_plan(tmp_path, 30, True, read)[0] == "resume"
    (tmp_path / train.EARLY_STOP_MARKER).write_text("{}")
    assert train.training_plan(tmp_path, 30, True, read) == ("export", tmp_path / "last.ckpt", 12)
    assert train.training_plan(tmp_path, 30, False, read) == ("fresh", None, 0)


def test_version_2_hoop_area_and_corrected_marks():
    from scripts import build_detector_dataset_v2 as v2

    reach = v2.extended([100, 50, 160, 70])
    assert reach == [70, 5, 190, 154]                    # half a rim width each side, from above the ring to under the net
    record = {"group": "yt:jzIBSgQpt-Q", "boxes": [{"cls": 10, "src": "rim_manual", "box": [20.0, 220.0, 52.0, 234.0]},
                                                   {"cls": 10, "src": "rim_fixed", "box": [20.0, 220.0, 52.0, 234.0]}]}
    fixed = v2.fixed_hoops(record)
    assert fixed["boxes"][0]["box"] == [21.0, 223.0, 51.0, 234.0] and fixed["boxes"][1]["box"] == [20.0, 220.0, 52.0, 234.0]
    assert v2.fixed_hoops({"group": "yt:other", "boxes": []}) == {"group": "yt:other", "boxes": []}


def test_export_check_tolerates_swapped_queries_but_not_changed_detections():
    logits = np.full((4, 3), -8.)
    logits[0, 1], logits[2, 0] = 2., 1.
    boxes = np.array([[.1, .1, .05, .05], [.5, .5, .1, .1], [.7, .2, .05, .05], [.3, .8, .1, .1]])
    order = [2, 1, 0, 3]                                            # two queries change places
    assert train.set_difference(logits, boxes, logits[order], boxes[order]) < 1e-9
    moved = boxes[order].copy()
    moved[0] += .05                                                 # one detection's box differs
    assert train.set_difference(logits, boxes, logits[order], moved) > .04
    quiet = np.full((4, 3), -8.)
    assert train.set_difference(quiet, boxes, quiet, boxes[order]) == 0.

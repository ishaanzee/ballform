import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "labeling"))
import pbp  # noqa: E402
import weak  # noqa: E402


def play(period, clock_s, **fields):
    return SimpleNamespace(period=period, clock_s=clock_s, **fields)


def test_shot_types_from_espn():
    cases = {"Jump Shot": "jump shot", "Step Back Jump Shot": "jump shot", "Turnaround Fade Away Jump Shot": "jump shot",
             "Driving Floating Jump Shot": "floater", "Driving Floating Bank Jump Shot": "floater",
             "Driving Finger Roll Layup": "layup", "Alley Oop Layup Shot": "layup", "Layup Shot Putback": "layup",
             "Cutting Dunk Shot": "dunk", "Tip Dunk Shot": "dunk", "Putback Dunk Shot": "dunk", "Tip Shot": "tip",
             "Turnaround Hook Shot": "", "Hook Driving Bank": ""}
    for espn, label in cases.items():
        assert weak.shot_type_of(espn) == label, espn
    assert weak.shot_type_of("Made Shot", "LeBron James makes 26-foot three point jumper") == "jump shot"
    assert weak.shot_type_of("Made Shot", "makes two point shot") == ""


def test_blocked_from_the_text():
    assert weak.is_blocked("Egor Demin blocks Isaiah Joe 's 2-foot running layup")
    assert not weak.is_blocked("Isaiah Joe misses 2-foot running layup")
    assert not weak.is_blocked("Jarrett Allen makes dunk (Evan Mobley assists)")


def test_isolation_filter():
    shots = [play(1, 600), play(1, 596), play(1, 580), play(1, 574.9), play(2, 580), play(2, 500)]
    # 600/596 are 4 s apart; 580 and 574.9 are 5.1 s apart; period 2's 580 is another period.
    assert weak.isolated(shots) == [False, False, True, True, True, True]
    assert weak.isolated(shots, gap_s=6) == [False, False, False, False, True, True]
    assert weak.isolated([]) == []


def test_resets_in_a_shot_clock_run():
    run = [(10.0, 9.), (11.0, 8.), (12.0, 24.), (13.0, 24.), (14.0, 23.), (15.0, 22.), (16.0, None), (17.0, 20.)]
    found = weak.find_resets(run)
    assert [(r.before_t, r.after_t, r.value_from, r.value_to) for r in found] == [(11.0, 12.0, 8., 24.)]
    assert found[0].t == 11.5
    # An offensive rebound sets 14; a misread that goes up to no fresh count is not a reset.
    assert [r.value_to for r in weak.find_resets([(0, 6.), (1, 14.), (2, 13.)])] == [14.]
    assert weak.find_resets([(0, 11.), (1, 17.), (2, 9.)]) == []
    # 24 held after a make, then counting: one reset, not two.
    assert len(weak.find_resets([(0, 3.), (0.1, 24.), (0.2, 24.), (1.2, 24.), (2.2, 23.)])) == 1
    # Samples too far apart are not compared.
    assert weak.find_resets([(0, 5.), (4.0, 24.)]) == []
    # 0.1 s samples inside the second give the reset to 0.05 s.
    fine = weak.find_resets([(11.0, 8.), (11.1, 8.), (11.2, 8.), (11.3, 24.), (11.4, 24.), (12.0, 24.)])
    assert fine[0].t == pytest.approx(11.25)


def test_the_reset_nearest_the_play_is_picked():
    resets = [weak.Reset(9.5, 10.5, 3., 24.), weak.Reset(19.5, 20.5, 7., 24.), weak.Reset(22.0, 23.0, 20., 14.)]
    reset, n = weak.pick_reset(resets, 21.0)
    assert (reset.t, n) == (20.0, 2)
    assert weak.pick_reset(resets, 13.0)[0].t == 10.0
    assert weak.pick_reset(resets, 30.0) == (None, 0)


def test_release_timing():
    assert weak.release_from_reset(100.0, "jump shot", made=False) == pytest.approx(98.35)
    assert weak.release_from_reset(100.0, "jump shot", made=True) == pytest.approx(98.54)
    assert weak.release_from_reset(100.0, "layup", made=True) == pytest.approx(99.05)
    assert weak.release_from_reset(100.0, "hook", made=False) == pytest.approx(100.0 - weak.OFFSETS[""][1])
    for kind in ("jump shot", "floater", "layup", "dunk", "tip", ""):
        made, missed = weak.OFFSETS[kind]
        assert 0.2 < made < missed < 2.5   # a make is reset sooner than a miss


def test_clip_window():
    assert weak.clip_window(50.0, 0.0, 200.0) == (46.0, 7.0)          # room: release 4 s in
    assert weak.clip_window(50.0, 47.5, 200.0) == (47.5, 7.0)         # a cut 2.5 s before: start there
    assert weak.clip_window(50.0, 0.0, 52.6) == (45.6, 7.0)           # a cut 2.6 s after: shift earlier
    assert weak.clip_window(50.0, 47.0, 53.0) == (47.0, 6.0)          # 6 s between cuts: a shorter clip
    assert weak.clip_window(50.0, 48.5, 200.0) is None                # under 2 s before the release
    assert weak.clip_window(50.0, 0.0, 52.0) is None                  # under 2.5 s after it


def test_confidence():
    assert weak.confidence_of("shot_clock_reset", 1, True, True) == "high"
    assert weak.confidence_of("shot_clock_reset", 1, False, None) == "high"
    assert weak.confidence_of("shot_clock_reset", 2, False, None) == "medium"
    assert weak.confidence_of("shot_clock_reset", 1, True, False) == "medium"
    assert weak.confidence_of("game_clock", 0, False, None) == "low"


def test_job_ids_are_stable_and_distinct():
    a, b = weak.job_id_of("401810870", "101"), weak.job_id_of("401810870", "102")
    assert a == weak.job_id_of("401810870", "101") and a != b
    assert len(a) == 12 and int(a, 16) >= 0


def test_exclusion_list(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "job_id,release_s,outcome,shot_type,distance_ft,zone,shooter,source,notes\n"
        "aaaaaaaaaaaa,3.1,made,layup,,,,,WAS@LAL 2026-03-30 ESPN event 401810953 Q1 6:45 'x'. Trimmed from YouTube fED_h7XPWGY at 171.61s\n"
        "bbbbbbbbbbbb,3.1,made,layup,,,,,LAL@HOU 2026-03-18 game 0022501007 Q4 58.4 'Doncic'\n"
        "cccccccccccc,3.1,made,layup,,,,,FIXED youtube:dQw4w9WgXcQ wall camera\n")
    claims = tmp_path / "claims"
    for name in ("401909286", "check-401909834", "yt-19jN-0DEzRU", "check-yt-a-OWa-NFNQ0"):
        (claims / name).mkdir(parents=True)
    staged = tmp_path / "holdout4"
    staged.mkdir()
    (staged / "401909850.csv").write_text("")
    (staged / "401909868.first.csv").write_text("")
    found = weak.excluded_games([labels, tmp_path / "missing.csv"], [claims, tmp_path / "no-claims"], [staged])
    assert found["events"] == {"401810953", "401909286", "401909834", "401909850", "401909868"}
    assert found["tags"] == {"WAS@LAL 2026-03-30", "LAL@HOU 2026-03-18"}
    assert {"fED_h7XPWGY", "dQw4w9WgXcQ", "19jN-0DEzRU", "a-OWa-NFNQ0"} <= found["videos"]
    assert "401810953" in weak.why_excluded("401810953", "", None, found)
    assert weak.why_excluded("401909868", "", None, found)               # staged for the holdout
    assert weak.why_excluded("401000000", "LAL@HOU 2026-03-18", None, found)  # labeled before ESPN ids were noted
    assert weak.why_excluded("401000000", "BOS@NYK 2026-01-01", "fED_h7XPWGY", found)
    assert weak.why_excluded("401000000", "BOS@NYK 2026-01-01", "zzzzzzzzzzz", found) is None


def test_the_repo_label_files_are_all_excluded():
    excluded = weak.current_exclusions()
    for name in ("labels.csv", "holdout.csv", "holdout2.csv", "holdout3.csv", "holdout4.csv"):
        import csv
        with (weak.EVAL_DIR / name).open(newline="") as handle:
            for row in csv.DictReader(handle):
                tag = weak.pbp_tag(row["notes"])
                event = weak.EVENT_IN_NOTES.search(row["notes"])
                if tag:
                    assert weak.why_excluded(event.group(1) if event else "0", tag, None, excluded), row["job_id"]


def segment(start, end, period, clock_start, away, home, shot_clock):
    samples = [{"t": float(t), "period": period, "clock": clock_start - (t - start), "away": away, "home": home,
                "shot_clock": shot_clock(t)} for t in range(start, end + 1)]
    return {"start": float(start), "end": float(end), "period": period, "clock_start": clock_start,
            "clock_end": clock_start - (end - start)}, samples


def test_plan_game_times_a_shot_from_its_reset_and_counts_drops():
    game = pbp.Game("401000001", "BOS", "NYK", "Celtics", "Knicks", "2026-01-01", "", "")

    def fg(index, clock_s, made, text, kind, away, home, team="BOS", points=2):
        return pbp.Play(index, 1, pbp.format_clock(clock_s), clock_s, away, home, team, text, kind, 25, 10, True,
                        made, points, distance=9, zone="paint", shooter="#0 BOS (A B)", sequence=str(index))

    plays = [fg(1, 600, False, "A B misses 9-foot jump shot", "Jump Shot", 0, 0),          # footage, reset at 112.3
             fg(2, 500, True, "A B makes layup", "Layup Shot", 2, 0),                      # no footage
             fg(3, 300, False, "A B misses jump shot", "Jump Shot", 2, 0),                 # two attempts 3 s apart
             fg(4, 297, False, "A B misses tip shot", "Tip Shot", 2, 0),
             fg(5, 200, False, "C D blocks A B 's 2-foot layup", "Layup Shot", 2, 0)]      # blocked: game clock
    seg1, samples1 = segment(100, 125, 1, 610., 0, 0, lambda t: 24. if t >= 113 else 20. - (t - 100))
    seg2, samples2 = segment(200, 220, 1, 305., 2, 0, lambda t: 15.)
    seg3, samples3 = segment(300, 320, 1, 210., 2, 0, lambda t: 20. - (t - 300))
    timeline = {"video": "/x/abcdefghijk.mp4", "fps": 59.94, "frames": 30000, "duration": 500.,
                "segments": [seg1, seg2, seg3], "samples": samples1 + samples2 + samples3}
    asked = []

    def dense(intervals):
        asked.extend(intervals)
        return {i: {"t": 112.0 + i / 10, "shot_clock": 8. if i <= 3 else 24.} for i in range(11)}

    rows, info = weak.plan_game(game, plays, timeline, lambda segs: {}, dense)
    assert asked == [(112.0, 113.0)]
    assert info["drops"]["no_footage"] == 1 and info["drops"]["not_isolated"] == 2
    assert info["covered"] == 4 and info["score_agrees"] == 4 and "dropped_game" not in info
    miss, block = rows
    assert (miss["outcome"], miss["shot_type"], miss["timing_source"], miss["confidence"]) == \
        ("missed", "jump shot", "shot_clock_reset", "high")
    assert float(miss["release_source_s"]) == pytest.approx(112.35 - 1.65, abs=0.011)
    assert float(miss["clip_start_s"]) == pytest.approx(112.35 - 1.65 - 4.0, abs=0.011)
    assert float(miss["release_s"]) == pytest.approx(4.0, abs=0.011) and miss["blocked"] == 0
    assert miss["notes"].startswith("BOS@NYK 2026-01-01 ESPN event 401000001 Q1 10:00 ")
    assert (block["blocked"], block["timing_source"], block["confidence"]) == (1, "game_clock", "low")
    assert float(block["release_source_s"]) == pytest.approx(310.0 - weak.CLOCK_OFFSET_BLOCKED, abs=0.011)
    # A refit of the offsets reaches finished rows: the release is recomputed from the stored reset.
    again = weak.retime(dict(miss, release_s="0", notes=miss["notes"]))
    assert again["release_s"] == miss["release_s"] and again["notes"] == miss["notes"]
    assert float(weak.retime(block)["release_s"]) == pytest.approx(float(block["release_s"]), abs=0.011)
    assert set(weak.COLUMNS) <= set(miss) | {"notes"}


def test_plan_game_drops_a_game_whose_bug_disagrees_with_espn():
    game = pbp.Game("401000002", "BOS", "NYK", "Celtics", "Knicks", "2026-01-02", "", "")
    plays = [pbp.Play(i, 1, pbp.format_clock(600 - 30 * i), 600 - 30 * i, 10 + 2 * i, 7, "BOS", "A makes layup",
                      "Layup Shot", 25, 3, True, True, 2, sequence=str(i)) for i in range(5)]
    segs = [segment(100 + 40 * i, 120 + 40 * i, 1, 610. - 30 * i, 50, 60, lambda t: 12.) for i in range(5)]
    timeline = {"video": "/x/abcdefghijk.mp4", "fps": 59.94, "frames": 30000, "duration": 500.,
                "segments": [s for s, _ in segs], "samples": [x for _, xs in segs for x in xs]}
    rows, info = weak.plan_game(game, plays, timeline, lambda segs: {}, lambda intervals: {})
    assert rows == [] and info["agreement"] == 0 and "dropped_game" in info
    assert info["drops"]["score_mismatch"] == 5


def test_repeated_frames_are_dropped_before_the_cut_check():
    import numpy as np
    rng = np.random.default_rng(0)
    distinct = rng.integers(0, 255, (30, 90, 160), dtype=np.uint8)
    doubled = np.repeat(distinct, 2, axis=0)             # a 30 fps source shown at 60 fps
    frames, fps = weak.without_repeats(doubled, 59.94)
    assert len(frames) == 30 and fps == pytest.approx(29.97)
    assert np.array_equal(frames, distinct)
    same, rate = weak.without_repeats(distinct, 59.94)   # a true 60 fps clip is left alone
    assert same is distinct and rate == 59.94

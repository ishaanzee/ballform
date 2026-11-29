#!/usr/bin/env python3
"""Weak labels at scale: one NBA game in, machine-labeled shot clips out. No one looks at a frame.

    W="uv run --inexact --with pyobjc-framework-Vision --with pyobjc-framework-Quartz python scripts/labeling/weak.py"
    $W games 2026-01-10 2026-01-11           # ESPN events on those dates that may be used
    $W run 401810400 401810401               # play-by-play, video, scorebug, timing, clips, rows
    $W collect                               # every game's rows in one CSV (weak.csv)
    $W analyze --balanced --limit 300        # Ballform on the clips (one process; resumable)
    $W score                                 # Ballform against the weak labels, with intervals
    $W validate-clips                        # the timing rules on the hand-labeled dev clips
    $W validate <rows.csv>                   # weak rows of a hand-labeled game against its labels

What a row is. Make/miss, shot type, distance, zone and shooter come from ESPN's
play-by-play (pbp.py). The release time comes from the scorebug: the shot clock is reset
when the ball goes through or comes off the rim, so release = reset - a flight time that
depends on the shot and on make or miss (OFFSETS). The reset is found on the 1 s scorebug
timeline (scorebug.py) and then read every 0.1 s inside that second. A shot with no reset
to read (a block, an airball, the shot clock switched off late in a period, a bug whose shot
clock the OCR cannot read) is timed from the bug's game clock instead and marked low
confidence. Each kept shot becomes a 7 s clip with no camera cut and the release about 4 s
in (clips.py's format), stored as a job folder.

What is dropped, in this order, and counted per game in games/<event>/status.json:
no footage of the play; the bug's score in that footage disagrees with ESPN; another
field-goal attempt within ISOLATION_S of game clock (their resets cannot be told apart);
no cut-free span long enough; a camera cut found in the finished clip.
A whole game is dropped when the bug's score fits ESPN for fewer than GAME_AGREEMENT of
its plays (wrong video, or a bug the OCR cannot read).

Games in any eval/*.csv, claimed under eval/staging/claims or staged in
eval/staging/holdout4 are refused (checked again as each game starts), so weak labels never
leak a test game into training. The full-game video is deleted once its clips are cut.
Everything is kept under eval/staging/weak (BALLFORM_WEAK_DIR to change it); a rerun skips
finished games and finished steps.

Columns: eval/labels.csv's nine, then game_id (ESPN event), play_id (ESPN sequence
number), period, clock, blocked (1 or 0), timing_source (shot_clock_reset or game_clock),
confidence (high, medium or low), video_id, clip_start_s and release_source_s (seconds in
the YouTube video), duration_s, reset_s and clock_ref_s (when the shot clock was reset, and
when the bug's game clock read ESPN's clock, in the clip) and espn_type.
app.evaluation reads the file as it is (ballform-eval --labels <weak.csv> --jobs <weak>/jobs).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402
import pbp  # noqa: E402
import scorebug  # noqa: E402
import video  # noqa: E402

ROOT = pbp.ROOT
EVAL_DIR = ROOT / "eval"
WEAK_DIR = Path(os.environ.get("BALLFORM_WEAK_DIR") or EVAL_DIR / "staging" / "weak")

# Seconds from release to the shot-clock reset, by weak shot type: (made, missed). The operator
# resets a make as the ball drops through and a miss once it has come off the rim, about 0.2 s
# later. Medians over 77 isolated dev shots (weak.py validate-clips, 2026-11-26), which are also
# the shots the timing is checked on; the misses agree with the 2026-11-06 figures (1.64 s for
# jump shots, 1.0-1.15 s for layups). Floaters, dunks and misses at the rim have 2-8 shots each;
# tips and hook shots ('') had none and are guesses.
OFFSETS = {"jump shot": (1.46, 1.65), "floater": (1.45, 1.75), "layup": (0.95, 1.15), "dunk": (0.35, 0.75),
           "tip": (0.5, 0.7), "": (1.2, 1.4)}
# Seconds from release to the moment the bug's game clock reads ESPN's clock for the play, for
# shots with no reset to read (medians over 71 and 18 dev shots). The spread is wide, 10th to 90th
# percentile 0.5 to 2.4 s (ESPN's clock is hand-keyed), hence low confidence.
CLOCK_OFFSET = 1.5
CLOCK_OFFSET_BLOCKED = 1.8
ISOLATION_S = 5.0        # no other field-goal attempt this close in game clock
RESET_BEFORE_S = 4.5     # a play's reset is searched this long before the bug shows its ESPN clock
RESET_AFTER_S = 3.5      # ... and this long after
GAME_AGREEMENT = 0.8     # share of a game's plays whose bug score must fit ESPN
CLIP_S = 7.0
LEAD_S = 4.0             # release this far into the clip
MIN_BEFORE_S = 2.0       # a shorter clip must still hold this much before the release
MIN_AFTER_S = 2.5        # ... and this much after it
DENSE_STEP_S = 0.1

HEADER = ["job_id", "release_s", "outcome", "shot_type", "distance_ft", "zone", "shooter", "source", "notes"]
EXTRA = ["game_id", "play_id", "period", "clock", "blocked", "timing_source", "confidence", "video_id",
         "clip_start_s", "duration_s", "release_source_s", "reset_s", "clock_ref_s", "espn_type"]
COLUMNS = HEADER + EXTRA
DROPS = ["no_footage", "score_mismatch", "not_isolated", "no_cut_free_span", "cut_in_clip",
         "encode_failed"]


# ---------------------------------------------------------------- pure logic

def shot_type_of(espn_type: str, text: str = "") -> str:
    """ESPN's shot type ('Driving Floating Jump Shot', 'Cutting Dunk Shot', 'Tip Shot') as one of
    the label types. Hook shots get '' (the labeling convention leaves them empty)."""
    words = f"{espn_type} {text}".lower()
    kind = espn_type.lower()
    if "hook" in kind:
        return ""
    if "dunk" in kind:  # 'Tip Dunk Shot' and 'Putback Dunk Shot' too: a catch-and-slam is a dunk
        return "dunk"
    if "layup" in kind or "finger roll" in kind:  # 'Layup Shot Putback': the hand labels call it a layup
        return "layup"
    if re.search(r"\btip\b|putback", kind):
        return "tip"
    if "layup" in kind or "finger roll" in kind:
        return "layup"
    if "floating" in kind or "floater" in kind:
        return "floater"
    if "jump" in kind or "fade" in kind or "pullup" in kind or "step back" in kind or "bank" in kind:
        return "jump shot"
    # A type that names no shot ("Made Shot"): fall back on the text.
    for word, label in (("hook", ""), ("tip", "tip"), ("dunk", "dunk"), ("layup", "layup"), ("floating", "floater"),
                        ("jump", "jump shot"), ("three point", "jump shot")):
        if word in words:
            return label
    return ""


def is_blocked(text: str) -> bool:
    """ESPN writes a blocked attempt as '<defender> blocks <shooter> 's 2-foot layup'."""
    return bool(re.search(r"\bblocks\b", text or "", re.I))


def isolated(shots: list, gap_s: float = ISOLATION_S) -> list[bool]:
    """For each field-goal attempt (objects with .period and .clock_s), whether no other attempt
    of the same period is within ``gap_s`` of game clock."""
    out = []
    for i, p in enumerate(shots):
        out.append(not any(j != i and q.period == p.period and abs(q.clock_s - p.clock_s) < gap_s
                           for j, q in enumerate(shots)))
    return out


@dataclass
class Reset:
    before_t: float   # last sample still on the old count
    after_t: float    # first sample showing the new one
    value_from: float
    value_to: float

    @property
    def t(self) -> float:
        return (self.before_t + self.after_t) / 2


def find_resets(samples: list[tuple[float, float | None]], max_gap_s: float = 2.6) -> list[Reset]:
    """Shot-clock resets in time-ordered (video time, shot clock) samples of one continuous piece
    of footage. A reset is a count that goes up to a fresh 24 or 14 (22-24 or 13-14 once a
    second has run off). Samples with no shot clock are skipped; a pair further apart than
    ``max_gap_s`` is not compared (something was not read in between)."""
    out = []
    last = None
    for t, value in samples:
        if value is None:
            continue
        if last is not None and t - last[0] <= max_gap_s:
            fresh = 22 <= value <= 24 or 13 <= value <= 14
            if fresh and value > last[1] + 0.5:
                out.append(Reset(last[0], t, last[1], value))
        last = (t, value)
    return out


def pick_reset(resets: list[Reset], play_t: float, before_s: float = RESET_BEFORE_S,
               after_s: float = RESET_AFTER_S) -> tuple[Reset | None, int]:
    """The reset belonging to a play whose ESPN clock shows on the bug at ``play_t``: the one
    nearest to it inside the window. Returns (reset, how many were in the window)."""
    near = [r for r in resets if play_t - before_s <= r.t <= play_t + after_s]
    if not near:
        return None, 0
    return min(near, key=lambda r: abs(r.t - play_t)), len(near)


def reset_offset(shot_type: str, made: bool) -> float:
    return OFFSETS.get(shot_type, OFFSETS[""])[0 if made else 1]


def release_from_reset(reset_t: float, shot_type: str, made: bool) -> float:
    return reset_t - reset_offset(shot_type, made)


def clip_window(release: float, lo: float, hi: float, length: float = CLIP_S, lead: float = LEAD_S,
                min_before: float = MIN_BEFORE_S, min_after: float = MIN_AFTER_S) -> tuple[float, float] | None:
    """(start, duration) of a clip inside the cut-free span [lo, hi] with the release ``lead``
    seconds in when there is room, shifted or shortened when there is not, or None when the
    span cannot hold ``min_before`` before the release and ``min_after`` after it."""
    if release - min_before < lo or release + min_after > hi:
        return None
    start = max(lo, release - lead)
    end = min(hi, start + length)
    start = max(lo, min(start, end - length))
    return round(start, 3), round(end - start, 3)


def confidence_of(timing_source: str, resets_in_window: int, made: bool, score_changed: bool | None) -> str:
    """high: one reset in the window and, for a make, the bug's score went up after it.
    medium: a reset, but another one nearby or a make whose score change was not seen.
    low: timed from the game clock."""
    if timing_source != "shot_clock_reset":
        return "low"
    if resets_in_window > 1 or (made and score_changed is False):
        return "medium"
    return "high"


def job_id_of(event: str, play_id: str) -> str:
    """A stable 12-hex job id for a play, so a rerun cuts the same job."""
    return hashlib.sha1(f"weak:{event}:{play_id}".encode()).hexdigest()[:12]


EVENT_IN_NOTES = re.compile(r"ESPN event (\d{6,})")
EVENT_NAME = re.compile(r"(?<!\d)(\d{9})(?!\d)")


def excluded_games(csv_paths: list[Path], claim_dirs: list[Path], staged_dirs: list[Path]) -> dict[str, set[str]]:
    """Games weak labels must not touch: {'events': ESPN ids, 'tags': 'AAA@BBB YYYY-MM-DD',
    'videos': YouTube ids}. From the notes of every row of the label CSVs, the names under the
    claims folders ('401909286', 'check-401909286', 'yt-<id>') and the files staged for a
    holdout ('401909286.csv', '401909286.first.csv')."""
    events, tags, videos = set(), set(), set()
    for path in csv_paths:
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                notes = row.get("notes") or ""
                events.update(EVENT_IN_NOTES.findall(notes))
                found = pbp_tag(notes)
                if found:
                    tags.add(found)
                videos.update(re.findall(r"[Yy]ou[Tt]ube:? ?([A-Za-z0-9_-]{11})\b", notes))
    for folder in claim_dirs + staged_dirs:
        if not folder.exists():
            continue
        for name in os.listdir(folder):
            events.update(EVENT_NAME.findall(name))
            found = re.match(r"(?:check-)?yt-([A-Za-z0-9_-]{11})", name)
            if found:
                videos.add(found.group(1))
    return {"events": events, "tags": tags, "videos": videos}


TAG = re.compile(r"^([A-Z]{2,4}@[A-Z]{2,4} \d{4}-\d{2}-\d{2})\b")


def pbp_tag(notes: str) -> str:
    found = TAG.match(notes or "")
    return found.group(1) if found else ""


def why_excluded(event: str, tag: str, video_id: str | None, excluded: dict[str, set[str]]) -> str | None:
    if str(event) in excluded["events"]:
        return f"ESPN event {event} is labeled, claimed or staged"
    if tag and tag in excluded["tags"]:
        return f"{tag} is in a label file"
    if video_id and video_id in excluded["videos"]:
        return f"video {video_id} is labeled or claimed"
    return None


def wilson_pct(part: int, whole: int) -> str:
    from app.evaluation import wilson
    if not whole:
        return "0/0"
    lo, hi = wilson(part, whole)
    return f"{part}/{whole} ({100 * part / whole:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}])"


# ---------------------------------------------------------------- exclusion (files)

def main_checkout() -> Path:
    """The main checkout when this is a git worktree under <repo>/.claude/worktrees, else ROOT.
    Other agents claim games in the main checkout's eval/staging."""
    parts = ROOT.parts
    if ".claude" in parts:
        return Path(*parts[:parts.index(".claude")])
    return ROOT


def current_exclusions() -> dict[str, set[str]]:
    roots = {ROOT / "eval", main_checkout() / "eval"}
    csvs = [p for root in roots for p in sorted(root.glob("*.csv"))]
    claims = [root / "staging" / "claims" for root in roots]
    staged = [root / "staging" / name for root in roots for name in ("holdout4", "dev", "holdout3", "fixed-holdout")]
    return excluded_games(csvs, claims, staged)


# ---------------------------------------------------------------- per-game steps

def log(event: str, message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {event}: {message}", flush=True)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "w") as out:
        json.dump(data, out, indent=1)
    os.replace(tmp, path)


def video_rank(found: dict) -> tuple:
    """Longest first among uploads up to 40 minutes. The 50-minute playoff 'EXTENDED' uploads are
    the same 17 minutes of play followed by press conferences (seen on the 2026 Finals), so they
    rank last: three times the download for no more shots."""
    return (found["duration"] <= 2400, found["duration"])


def best_video(game: pbp.Game, tries: int = 4) -> dict | None:
    """The NBA channel's upload of the game (video.py's rules), longest first; None if there is
    none. Search failures (rate limits) are retried with a growing pause."""
    away, home = game.away_name.upper(), game.home_name.upper()
    words = video.date_words(game.date)[0]
    queries = [f"{away} at {home} FULL GAME HIGHLIGHTS {words}", f"EXTENDED {away} at {home} {words}",
               f"NBA {away} at {home} highlights {words}"]
    judged: dict[str, bool] = {}
    good, full_rounds = [], 0
    for attempt in range(tries):
        answered = 0
        for query in queries:
            try:
                batch = video.search(query)
            except subprocess.TimeoutExpired:
                batch = []
            answered += len(batch) >= 8  # a throttled search answers with a few results, or none
            for found in batch:
                if found["id"] not in judged:
                    judged[found["id"]] = video.judge(found, game)[0]
                    if judged[found["id"]]:
                        good.append(found)
        full_rounds += answered == len(queries)
        if good and (answered == len(queries) or attempt):
            return max(good, key=video_rank)
        if full_rounds >= 2:
            return None  # YouTube's search varies from call to call: two full rounds found nothing
        time.sleep(10 * (attempt + 1))
    if good:
        return max(good, key=video_rank)
    raise RuntimeError("YouTube search gave no results (rate limited?); rerun later")


def download(video_id: str, dest: Path) -> Path | None:
    """video.py's download (three tries of its own). None when YouTube refuses: the caller backs off."""
    target = dest / f"{video_id}.mp4"
    return target if video.download(video_id, dest) == 0 and target.exists() else None


def timeline_of(source: Path, event: str, out: Path, workers: int, region: list[int] | None = None) -> dict:
    if not out.exists():
        scorebug.build(argparse.Namespace(video=source, event=event, step=1.0, workers=workers, out=out,
                                          region=region, full=False, fresh=False))
    return json.loads(out.read_text())


def dense_readings(source: Path, timeline: dict, intervals: list[tuple[float, float]], cache_path: Path,
                   workers: int) -> dict[int, dict]:
    """The scorebug read every DENSE_STEP_S inside the given (start, end) video intervals:
    {frame: {'t', 'shot_clock', 'clock', 'away', 'home'}}; cached per game."""
    fps = timeline["fps"]
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    step = max(1, round(DENSE_STEP_S * fps))
    wanted = set()
    for start, end in intervals:
        first, last = int(round(start * fps)), int(round(end * fps))
        wanted.update(range(first, min(last, timeline["frames"] - 1) + 1, step))
    todo = sorted(f for f in wanted if str(f) not in cache)
    if todo:
        region = tuple(timeline["region"]) if timeline.get("region") else None
        found = scorebug.ocr_parallel(str(source), todo, region, workers)
        for frame, obs in found.items():
            r = scorebug.parse_reading(obs)
            cache[str(frame)] = {"t": round(frame / fps, 3), "shot_clock": r.shot_clock, "clock": r.clock,
                                 "away": r.away, "home": r.home}
        write_json(cache_path, cache)
    return {int(k): v for k, v in cache.items() if int(k) in wanted}


def segment_samples(timeline: dict) -> list[tuple[dict, list[dict]]]:
    samples = timeline["samples"]
    return [(seg, [s for s in samples if seg["start"] <= s["t"] <= seg["end"]]) for seg in timeline["segments"]]


def footage(play: pbp.Play, game: pbp.Game, segs: list[tuple[dict, list[dict]]], slack: float = 2.0) -> list[dict]:
    """Where a play shows in the video (scorebug.match's rule): one entry per bug segment whose
    clock passes the play's, with the video time the bug reads the play's clock and whether the
    bug's score there is ESPN's before or after the play."""
    hits = []
    for seg, seg_samples in segs:
        if seg["period"] != play.period:
            continue
        if not (seg["clock_end"] - slack <= play.clock_s <= seg["clock_start"] + 1.0):
            continue
        t, how = scorebug.clock_time(seg_samples, play.clock_s)
        if t is None:
            t = seg["end"]
        scored = play.made and play.points or 0
        before = (play.away_score - scored * (play.team == game.away), play.home_score - scored * (play.team == game.home))
        after = (play.away_score, play.home_score)
        seen = {(s["away"], s["home"]) for s in seg_samples if s["away"] is not None}
        hits.append({"t": t, "seg": seg, "samples": seg_samples, "ok": bool(seen & {before, after}),
                     "before": before, "after": after})
    return hits


def score_change_after(samples: list[dict], t: float, before: tuple, after: tuple, within_s: float = 8.0) -> bool | None:
    """Whether the bug's score goes from ``before`` to ``after`` between t - 1.5 and t + within_s.
    None when the bug's score was not read on both sides."""
    window = [s for s in samples if t - 6 <= s["t"] <= t + within_s and s["away"] is not None]
    if not window:
        return None
    was = any((s["away"], s["home"]) == before for s in window if s["t"] <= t + 2)
    now = any((s["away"], s["home"]) == after for s in window if s["t"] >= t - 1.5)
    if not was and not now:
        return None
    return was and now


def clock_offset(blocked: bool) -> float:
    return CLOCK_OFFSET_BLOCKED if blocked else CLOCK_OFFSET


def release_in_clip(row: dict) -> float:
    """A row's release (seconds into its clip) from its timing reference and the current offsets."""
    if row["timing_source"] == "shot_clock_reset":
        return release_from_reset(float(row["reset_s"]), row["shot_type"], row["outcome"] == "made")
    return float(row["clock_ref_s"]) - clock_offset(str(row["blocked"]) == "1")


NOTES_SPLIT = " Trimmed from YouTube "


def notes_of(prefix: str, row: dict) -> str:
    """A row's notes: ``prefix`` is pbp.note_prefix (game, play, score)."""
    how = (f"shot clock reset at {row['reset_s']}s in the clip minus {reset_offset(row['shot_type'], row['outcome'] == 'made'):g}s"
           if row["timing_source"] == "shot_clock_reset" else
           f"bug game clock reading {row['clock']} at {row['clock_ref_s']}s in the clip minus "
           f"{clock_offset(str(row['blocked']) == '1'):g}s (no shot-clock reset to read)")
    return (f"{prefix}{NOTES_SPLIT}{row['video_id']} at {row['clip_start_s']}s, "
            f"duration {row['duration_s']}s. WEAK label (scripts/labeling/weak.py, no one looked at the frames): "
            f"outcome, type and distance from ESPN; release from the {how}. Confidence: release "
            f"{row['confidence']}; outcome high.")


def retime(row: dict) -> dict:
    """The row with its release recomputed from the stored reset (or bug-clock time) and the
    current offsets, so a refit of OFFSETS reaches rows whose video is gone."""
    release = release_in_clip(row)
    out = dict(row, release_s=f"{release:.2f}", release_source_s=f"{float(row['clip_start_s']) + release:.2f}")
    out["notes"] = notes_of(row["notes"].split(NOTES_SPLIT)[0], out)
    return out


def status_path(event: str) -> Path:
    return WEAK_DIR / "games" / str(event) / "status.json"


def rows_path(event: str) -> Path:
    return WEAK_DIR / "rows" / f"{event}.csv"


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "w", newline="") as out:
        writer = csv.writer(out, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([row.get(k, "") for k in COLUMNS])
    os.replace(tmp, path)


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def plan_game(game: pbp.Game, all_plays: list[pbp.Play], timeline: dict, cuts_for, dense_for) -> tuple[list[dict], dict]:
    """Decide every field-goal attempt of a game: a clip to cut (a row without its job yet) or a
    drop reason. ``cuts_for(segments)`` returns {segment key: [cut times]} and
    ``dense_for(intervals)`` the 0.1 s scorebug readings; both touch the video, so they are passed in."""
    shots = [p for p in all_plays if p.field_goal]
    alone = isolated(shots)
    segs = segment_samples(timeline)
    counts = {k: 0 for k in DROPS}
    stage = []
    covered = agree = 0
    for p, lone in zip(shots, alone):
        hits = footage(p, game, segs)
        if not hits:
            counts["no_footage"] += 1
            continue
        covered += 1
        good = [h for h in hits if h["ok"]]
        agree += bool(good)
        if not good:
            counts["score_mismatch"] += 1
            continue
        if not lone:
            counts["not_isolated"] += 1
            continue
        stage.append((p, good[0]))
    info = {"field_goals": len(shots), "covered": covered, "score_agrees": agree,
            "agreement": round(agree / covered, 3) if covered else 0.}
    if not covered or agree / covered < GAME_AGREEMENT:
        info["dropped_game"] = f"bug score fits ESPN on {agree} of {covered} plays with footage"
        return [], {**info, "drops": counts}
    # Coarse resets on the 1 s timeline, then every 0.1 s inside each one's second.
    coarse = {}
    intervals = []
    for p, hit in stage:
        resets = find_resets([(s["t"], s["shot_clock"]) for s in hit["samples"]])
        reset, n = pick_reset(resets, hit["t"])
        coarse[p.index] = (reset, n)
        if reset is not None:
            intervals.append((reset.before_t, reset.after_t))
    dense = dense_for(intervals) if intervals else {}
    cut_map = cuts_for([hit["seg"] for _, hit in stage])
    rows = []
    for p, hit in stage:
        shot_type = shot_type_of(p.type, p.text)
        blocked = is_blocked(p.text)
        reset, n = coarse[p.index]
        reset_t = None
        if reset is not None and not blocked:
            inside = sorted((v["t"], v["shot_clock"]) for v in dense.values()
                            if reset.before_t - 1e-6 <= v["t"] <= reset.after_t + 1e-6)
            fine = find_resets([(reset.before_t, reset.value_from)] + inside + [(reset.after_t, reset.value_to)])
            reset_t = fine[0].t if fine else reset.t
            release, source = release_from_reset(reset_t, shot_type, bool(p.made)), "shot_clock_reset"
        else:
            release, source = hit["t"] - clock_offset(blocked), "game_clock"
        seg = hit["seg"]
        cuts = cut_map.get(f"{seg['start']}-{seg['end']}", [])
        _, lo, hi = scorebug.safe_start(release, seg, cuts)
        window = clip_window(release, max(0., lo), min(hi, timeline["duration"] - 0.05))
        if window is None:
            counts["no_cut_free_span"] += 1
            continue
        start, duration = window
        changed = score_change_after(hit["samples"], reset_t if reset_t is not None else hit["t"],
                                     hit["before"], hit["after"]) if p.made else None
        row = {"job_id": job_id_of(game.event, p.sequence or str(p.index)), "release_s": f"{release - start:.2f}",
               "outcome": "made" if p.made else "missed", "shot_type": shot_type,
               "distance_ft": "" if p.distance is None else f"{p.distance:g}", "zone": p.zone or "",
               "shooter": p.shooter, "source": "espn_pbp", "game_id": game.event,
               "play_id": p.sequence or str(p.index), "period": p.period, "clock": p.clock, "blocked": int(blocked),
               "timing_source": source, "confidence": confidence_of(source, n, bool(p.made), changed),
               "video_id": Path(timeline["video"]).stem, "clip_start_s": f"{start:.3f}",
               "release_source_s": f"{release:.2f}", "reset_s": "" if reset_t is None else f"{reset_t - start:.2f}",
               "clock_ref_s": f"{hit['t'] - start:.2f}", "espn_type": p.type, "duration_s": f"{duration:g}"}
        row["notes"] = notes_of(pbp.note_prefix(game, p), row)
        rows.append(row)
    return rows, {**info, "drops": counts}


def without_repeats(frames, fps: float, same: float = 0.3):
    """Frames with repeats of the previous frame taken out, and the frame rate that leaves. A
    30 fps source cut to 59.94 fps shows every frame twice; the cut test compares a frame's
    change with the median change around it, which is then zero, so every fast pan read as a
    cut (52 of 138 clips of the first full game). A clip with few repeats comes back unchanged."""
    import numpy as np
    if len(frames) < 4:
        return frames, fps
    change = np.abs(frames[1:].astype(np.int16) - frames[:-1].astype(np.int16)).mean(axis=(1, 2))
    keep = np.concatenate([[True], change > same])
    if keep.mean() > 0.8:
        return frames, fps
    return frames[keep], fps * float(keep.mean())


def cut_clip(source: Path, row: dict, jobs_dir: Path) -> str | None:
    """Cut one row's clip into its job folder and check it for camera cuts. Returns a drop
    reason, or None when the job is ready (or already was)."""
    job_dir = jobs_dir / row["job_id"]
    target = job_dir / "input.mp4"
    if not (target.exists() and (job_dir / "settings.json").exists()):
        job_dir.mkdir(parents=True, exist_ok=True)
        tmp = job_dir / "input.tmp.mp4"
        try:
            clips.encode(source, float(row["clip_start_s"]), float(row["duration_s"]), tmp, preset="veryfast")
        except RuntimeError:
            shutil.rmtree(job_dir, ignore_errors=True)
            return "encode_failed"
        fps, first, frames = clips.small_frames(tmp)
        frames, fps = without_repeats(frames, fps)
        if any(clips.is_cut(r) for r in clips.analyze_cuts(frames, fps)):
            shutil.rmtree(job_dir, ignore_errors=True)
            return "cut_in_clip"
        os.replace(tmp, target)
        (job_dir / "settings.json").write_text(json.dumps(clips.SETTINGS))
    return None


def process_game(event: str, allow_excluded: bool = False, workers: int = 6, keep_video: bool = False,
                 video_id: str | None = None, encoders: int = 3, cut: bool = True,
                 retry_no_video: bool = False, stage: str = "all", ocr_step: float = 1.0) -> dict:
    """Every step for one game; safe to rerun. Returns the game's status. ``stage`` "ocr" does
    only the scorebug reading and the plan (games/<event>/plan.json), for a video already
    downloaded: with BALLFORM_GPU_LOCK set (a command that runs its arguments holding a lock,
    such as 'python3 eval/staging/speed/gpulock.py'), the full run does that stage in a child
    process under the lock, so Apple Vision shares the accelerator in short turns."""
    event = str(event)
    path = status_path(event)
    status = json.loads(path.read_text()) if path.exists() else {"event": event}
    if status.get("done") and not (retry_no_video and (status.get("skipped") or "").startswith("no NBA-channel")):
        return status
    for stale in ("skipped", "done", "finished"):  # a retried game starts over
        status.pop(stale, None)

    def finish(**fields) -> dict:
        status.update(fields, done=True, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        write_json(path, status)
        log(event, status.get("skipped") or f"{status.get('rows', 0)} rows")
        return status

    summary = pbp.fetch(event)
    game = pbp.game_info(summary, event)
    status["game"] = game.tag
    if not allow_excluded:
        why = why_excluded(event, game.tag, None, current_exclusions())
        if why:
            return finish(skipped=f"excluded: {why}")
    all_plays = pbp.plays(summary)
    video_id = video_id or status.get("video_id")
    if video_id and status.get("video_id") != video_id:
        status.update(video_id=video_id, video_title="(given with --video)")
        write_json(path, status)
    if not video_id:
        found = best_video(game)
        if found is None:
            return finish(skipped="no NBA-channel upload found")
        video_id = found["id"]
        status.update(video_id=video_id, video_title=found["title"], video_minutes=round(found["duration"] / 60, 1))
        write_json(path, status)
    if not allow_excluded:
        why = why_excluded(event, game.tag, video_id, current_exclusions())
        if why:
            return finish(skipped=f"excluded: {why}")
    timeline_path = WEAK_DIR / "scorebug" / f"{video_id}.json"
    source = WEAK_DIR / "video" / f"{video_id}.mp4"
    if not source.exists() and stage in ("ocr", "ocr-pre", "cut"):
        return status  # those parts never download
    if not source.exists():
        log(event, f"{game.tag}: downloading {video_id}")
        if download(video_id, WEAK_DIR / "video") is None:
            status["download_failures"] = status.get("download_failures", 0) + 1
            write_json(path, status)
            log(event, "download failed; rerun later")
            return status
    if "video_minutes" not in status:
        status["video_minutes"] = round(clips.probe(source)["duration"] / 60, 1)
        write_json(path, status)
    cuts_cache = timeline_path.with_suffix(".cuts.json")
    dense_cache = path.with_name("dense.json")

    def plan(timeline: dict) -> tuple[list[dict], dict]:
        return plan_game(
            game, all_plays, timeline,
            lambda segs: scorebug.segment_cuts(timeline["video"], _unique(segs), cuts_cache) if segs else {},
            lambda intervals: dense_readings(source, timeline, intervals, dense_cache, workers))

    plan_path = path.with_name("plan.json")
    if stage == "fetch":  # play-by-play and video only: downloads can run ahead of the lock
        status["fetched"] = True
        write_json(path, status)
        return status
    if stage == "ocr-pre":
        scorebug.build(argparse.Namespace(video=source, event=event, step=float(ocr_step), workers=workers,
                                          out=timeline_path, region=None, full=False, fresh=False))
        timeline_path.unlink(missing_ok=True)  # only the per-frame OCR cache is wanted
        return status
    lock = shlex.split(os.environ.get("BALLFORM_GPU_LOCK", ""))
    if stage == "all" and lock and not plan_path.exists():
        child = lock + [sys.executable, str(Path(__file__).resolve()), "run", event, "--workers", str(workers),
                        "--video", video_id] + (["--allow-excluded"] if allow_excluded else [])
        # A long video is read in two turns (every 2nd second, then all: the OCR cache keeps each
        # frame), so no turn holds the lock for long.
        minutes = clips.probe(source)["duration"] / 60
        for step in ([2] if minutes > 25 else []) if not timeline_path.exists() else []:
            subprocess.call(child + ["--stage", "ocr-pre", "--ocr-step", str(step)])
        if subprocess.call(child + ["--stage", "ocr"]) or not plan_path.exists():
            raise RuntimeError("the scorebug stage failed")
    if stage == "cut" and not plan_path.exists():
        return status
    if stage in ("all", "cut") and plan_path.exists():
        saved = json.loads(plan_path.read_text())
        rows, info = saved["rows"], saved["info"]
        if saved.get("wide_bug"):
            status["wide_bug"] = True
    else:
        timeline = timeline_of(source, event, timeline_path, workers)
        rows, info = plan(timeline)
        region = timeline.get("region")
        if info.get("dropped_game") and region and not status.get("wide_bug"):
            # A one-row bug wider than scorebug.locate's box (ESPN's and ABC's: the away score sits
            # far from the clock): read the whole width of the bug's rows once more before giving up.
            width = scorebug.video_info(source)[2]
            for stale in (timeline_path, timeline_path.with_suffix(".ocr.json"), dense_cache):
                stale.unlink(missing_ok=True)
            log(event, f"{info['dropped_game']}; reading the bug again across the frame's width")
            timeline = timeline_of(source, event, timeline_path, workers, [0, region[1], width, region[3]])
            status["wide_bug"] = True
            rows, info = plan(timeline)
        write_json(plan_path, {"rows": rows, "info": info, "wide_bug": bool(status.get("wide_bug"))})
        if stage == "ocr":
            return status
    status.update(info)
    kept = []
    if not cut:  # rows only, to check the timing against hand labels
        kept = rows
    elif rows:
        jobs_dir = WEAK_DIR / "jobs"
        with ThreadPoolExecutor(encoders) as pool:
            for row, why in zip(rows, pool.map(lambda r: cut_clip(source, r, jobs_dir), rows)):
                if why:
                    status["drops"][why] += 1
                else:
                    kept.append(row)
    write_rows(rows_path(event), kept)
    if not keep_video:
        source.unlink(missing_ok=True)
    made = sum(r["outcome"] == "made" for r in kept)
    return finish(rows=len(kept), made=made, missed=len(kept) - made, blocked=sum(int(r["blocked"]) for r in kept),
                  by_confidence={c: sum(r["confidence"] == c for r in kept) for c in ("high", "medium", "low")})


def _unique(segs: list[dict]) -> list[dict]:
    seen, out = set(), []
    for seg in segs:
        key = (seg["start"], seg["end"])
        if key not in seen:
            seen.add(key)
            out.append(seg)
    return out


# ---------------------------------------------------------------- commands

def cmd_run(args) -> int:
    refused = [0]  # downloads YouTube refused in a row, across games
    stop = [False]

    def one(event):
        if stop[0]:
            return {"event": event, "again": True}
        try:
            status = process_game(event, args.allow_excluded, args.workers, args.keep_video,
                                  encoders=args.encoders, cut=not args.no_clips,
                                  retry_no_video=args.retry_no_video, stage=args.stage,
                                  ocr_step=args.ocr_step, video_id=args.video)
        except SystemExit as exc:  # the labeling tools exit on bad input; keep the batch going
            log(event, f"failed: {exc}")
            return {"event": event, "failed": True}
        except Exception as exc:
            log(event, f"failed: {type(exc).__name__}: {exc}")
            return {"event": event, "failed": True}
        fetched = args.stage == "fetch" and status.get("fetched")
        if status.get("done") or args.stage in ("ocr", "ocr-pre", "cut") or fetched:
            refused[0] = 0
            if (status.get("video_id") and not status.get("skipped") and args.pause
                    and (fetched or (args.stage == "all" and not status.get("fetched")))):
                time.sleep(args.pause)  # be gentle with YouTube between games
            return status
        if args.stop_on_refusal:
            log(event, "YouTube refused the download; stopping (--stop-on-refusal)")
            stop[0] = True
            return {"event": event, "again": True}
        # YouTube refused the download (rate limit, "confirm you're not a bot"). It refuses some
        # videos and serves the next, so go on to another game, after a pause that grows while
        # refusals keep coming; the game is tried again on the next pass.
        refused[0] += 1
        pause = min(args.backoff * refused[0], 30.)
        log(event, f"YouTube refused the download; waiting {pause:.0f} min, then on to the next game")
        time.sleep(pause * 60)
        return {"event": event, "again": True}

    results = {}
    todo = list(args.events)
    for round_number in range(args.download_tries):
        with ThreadPoolExecutor(args.parallel) as pool:
            for event, result in zip(todo, pool.map(one, todo)):
                results[event] = result
        todo = [event for event in todo if results[event].get("again")]
        if not todo or stop[0]:
            break
    done = [r for r in results.values() if r.get("done") and not r.get("skipped")]
    print(f"{len(done)} of {len(results)} games gave rows: {sum(r.get('rows', 0) for r in done)} shots"
          + (f"; {len(todo)} still refused by YouTube: {' '.join(todo)}" if todo else ""))
    return 0


def espn_events(date: str) -> list[dict]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date.replace('-', '')}"
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.loads(response.read())
    out = []
    for e in data.get("events", []):
        state = ((e.get("status") or {}).get("type") or {}).get("state")
        out.append({"event": e["id"], "name": e.get("shortName", ""), "final": state == "post"})
    return out


def cmd_games(args) -> int:
    excluded = current_exclusions()
    for date in args.dates:
        for e in espn_events(date):
            away, _, home = e["name"].partition(" @ ")
            tag = f"{pbp.nba_abbr(away)}@{pbp.nba_abbr(home)} {date}"
            why = why_excluded(e["event"], tag, None, excluded)
            done = status_path(e["event"]).exists()
            flag = "excluded" if why else "not final" if not e["final"] else "done" if done else "ok"
            print(f"{e['event']}\t{tag}\t{flag}")
    return 0


def all_rows() -> list[dict]:
    """Every game's rows, each release recomputed with the current offsets (see retime)."""
    rows = []
    for path in sorted((WEAK_DIR / "rows").glob("*.csv")):
        rows += [retime(row) for row in read_rows(path)]
    return rows


def cmd_collect(args) -> int:
    rows = all_rows()
    out = args.out or WEAK_DIR / "weak.csv"
    write_rows(out, rows)
    games = {r["game_id"] for r in rows}
    made = sum(r["outcome"] == "made" for r in rows)
    print(f"{out}: {len(rows)} shots from {len(games)} games: {made} made, {len(rows) - made} missed, "
          f"{sum(r['blocked'] == '1' for r in rows)} blocked; confidence "
          + ", ".join(f"{c} {sum(r['confidence'] == c for r in rows)}" for c in ("high", "medium", "low")))
    statuses = [json.loads(p.read_text()) for p in sorted((WEAK_DIR / "games").glob("*/status.json"))]
    used = [s for s in statuses if s.get("done") and "field_goals" in s]
    total = sum(s["field_goals"] for s in used)
    if total:
        print(f"{len(used)} games with a video, {total} field-goal attempts:")
        in_dropped = sum(s["field_goals"] for s in used if s.get("dropped_game"))
        print(f"  in games dropped for a scorebug that disagrees with ESPN: {in_dropped} ({100 * in_dropped / total:.1f}%)")
        for reason in DROPS:
            n = sum(s["drops"].get(reason, 0) for s in used if not s.get("dropped_game"))
            print(f"  {reason}: {n} ({100 * n / total:.1f}%)")
        print(f"  kept: {sum(s.get('rows', 0) for s in used)} ({100 * sum(s.get('rows', 0) for s in used) / total:.1f}%)")
    for reason in sorted({s["skipped"].split(":")[0] for s in statuses if s.get("skipped")}):
        print(f"  games skipped, {reason}: {sum(1 for s in statuses if (s.get('skipped') or '').startswith(reason))}")
    print("by kind of upload (makes / misses / blocked among the misses):")
    for kind in ("highlights", "playoff EXTENDED", "full game"):
        part = [s for s in used if source_kind(s) == kind and not s.get("dropped_game")]
        if part:
            n, made = sum(s.get("rows", 0) for s in part), sum(s.get("made", 0) for s in part)
            attempts = sum(s["field_goals"] for s in part)
            print(f"  {kind}: {len(part)} games, {n} shots of {attempts} attempts ({100 * n / attempts:.0f}%), "
                  f"{n / len(part):.0f} a game: {made} makes / {n - made} misses ({100 * (n - made) / max(n, 1):.0f}% misses) / "
                  f"{sum(s.get('blocked', 0) for s in part)} blocked")
    return 0


def source_kind(status: dict) -> str:
    """What kind of upload a game's rows came from, by its length: a highlight package (under
    40 min), a playoff 'EXTENDED' upload (highlights, then press conferences) or a full game."""
    minutes = status.get("video_minutes") or 0
    return "full game" if minutes >= 70 else "playoff EXTENDED" if minutes >= 40 else "highlights"


def cmd_analyze(args) -> int:
    """Ballform on weak clips, one after another in this process, into --runs. Skips clips that
    already have a result there."""
    from app import evaluation as EV
    runs = args.runs
    rows = [r for r in all_rows() if (WEAK_DIR / "jobs" / r["job_id"] / "input.mp4").exists()]
    order = sorted(rows, key=lambda r: hashlib.sha1(r["job_id"].encode()).hexdigest())  # a fixed shuffle
    if args.balanced:  # makes and misses in turn, so a partial run holds as many misses as it can
        rank: dict[str, int] = {}
        keyed = []
        for row in order:
            rank[row["outcome"]] = rank.get(row["outcome"], 0) + 1
            keyed.append((rank[row["outcome"]], row["outcome"] == "made", row))
        order = [row for _, _, row in sorted(keyed, key=lambda k: k[:2])]
    done = 0
    started = time.time()
    for row in order:
        if args.limit and done >= args.limit:
            break
        if args.minutes and done and time.time() - started + (time.time() - started) / done > args.minutes * 60:
            break  # the next clip would run past the turn
        job = row["job_id"]
        if (runs / job / "result.json").exists():
            continue
        if shutil.disk_usage(runs if runs.exists() else runs.parent).free < args.min_free_gb * 1e9:
            print(f"under {args.min_free_gb:g} GB free: stopping", file=sys.stderr)
            return 3
        try:
            result = EV.rerun(job, WEAK_DIR / "jobs", runs, None)
            if not (runs / job / "result.json").exists():
                (runs / job / "result.json").write_text(json.dumps(result))
            if not args.keep_review_video:  # 14 MB a clip, and nobody watches thousands of them
                (runs / job / "annotated.mp4").unlink(missing_ok=True)
        except Exception as exc:
            (runs / job).mkdir(parents=True, exist_ok=True)
            (runs / job / "error.txt").write_text(f"{type(exc).__name__}: {exc}")
            print(f"  {job}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        done += 1
        print(f"[{time.strftime('%H:%M:%S')}] {done} analyzed ({(time.time() - started) / done:.0f} s each): {job}",
              flush=True)
    return 0


def score_groups(rows: list[dict], runs: Path, tolerance: float, low_tolerance: float) -> dict:
    """Ballform's saved results against weak rows, as {group: summary}. A weak row is matched to
    the predicted shot nearest its release within ``tolerance`` (``low_tolerance`` for rows timed
    from the game clock). Predictions matching no weak row are not called false: a clip can hold
    a tip or putback the play-by-play does not list."""
    groups: dict[str, dict] = {}

    def bump(name: str, key: str, n: int = 1):
        groups.setdefault(name, {}).setdefault(key, 0)
        groups[name][key] += n

    for row in rows:
        result_path = runs / row["job_id"] / "result.json"
        if not result_path.exists():
            continue
        shots = json.loads(result_path.read_text()).get("shots") or []
        release = float(row["release_s"])
        tol = tolerance if row["timing_source"] == "shot_clock_reset" else low_tolerance
        near = [s for s in shots if s.get("release_s") is not None and abs(s["release_s"] - release) <= tol]
        shot = min(near, key=lambda s: abs(s["release_s"] - release)) if near else None
        names = ["all", "blocked" if row["blocked"] == "1" else "unblocked",
                 ("made" if row["outcome"] == "made" else "missed"),
                 ("missed, unblocked" if row["outcome"] == "missed" and row["blocked"] != "1" else None),
                 f"confidence {row['confidence']}", f"type {row['shot_type'] or 'none'}"]
        call = {"made": "made", "likely made": "made", "missed": "missed"}.get((shot or {}).get("outcome", ""))
        for name in filter(None, names):
            bump(name, "shots")
            bump(name, "extra_predictions", len(shots) - (shot is not None))
            if shot is None:
                continue
            bump(name, "found")
            if call is not None:
                bump(name, "called")
                bump(name, "called_right", call == row["outcome"])
                bump(name, "misses_called_made", call == "made" and row["outcome"] == "missed")
                bump(name, "makes_called_missed", call == "missed" and row["outcome"] == "made")
            bump(name, "found_and_called_right", call == row["outcome"])
            if row["shot_type"]:
                predicted = shot.get("shot_type") or ""
                bump(name, "typed")
                bump(name, "type_right", predicted == row["shot_type"]
                     or (predicted == "layup or dunk" and row["shot_type"] in ("layup", "dunk")))
                rim = {"layup", "dunk", "tip", "layup or dunk"}
                bump(name, "shot_vs_rim_right", (predicted in rim) == (row["shot_type"] in rim))
            distance = ((shot.get("game") or {}).get("metrics") or {}).get("shot_distance_ft")
            if row["distance_ft"] and distance is not None:
                groups[name].setdefault("distance_errors", []).append(distance - float(row["distance_ft"]))
    return groups


def print_scores(groups: dict) -> None:
    order = ["all", "unblocked", "blocked", "made", "missed", "missed, unblocked"]
    for name in order + sorted(k for k in groups if k not in order):
        g = groups.get(name)
        if not g:
            continue
        n = g["shots"]
        print(f"{name}: {n} weak shots")
        print(f"  found (recall):           {wilson_pct(g.get('found', 0), n)}")
        print(f"  found and called right:   {wilson_pct(g.get('found_and_called_right', 0), n)}")
        print(f"  make/miss called:         {wilson_pct(g.get('called', 0), g.get('found', 0))}")
        print(f"  make/miss right if called:{wilson_pct(g.get('called_right', 0), g.get('called', 0))}  "
              f"(misses called made {g.get('misses_called_made', 0)}, makes called missed {g.get('makes_called_missed', 0)})")
        if g.get("typed"):
            print(f"  shot type right:          {wilson_pct(g.get('type_right', 0), g['typed'])}; "
                  f"shot vs rim {wilson_pct(g.get('shot_vs_rim_right', 0), g['typed'])}")
        errors = g.get("distance_errors")
        if errors:
            print(f"  distance: n {len(errors)}, median abs error {statistics.median(abs(e) for e in errors):.1f} ft, "
                  f"bias {statistics.fmean(errors):+.1f} ft")
        print(f"  other predicted shots in these clips: {g.get('extra_predictions', 0)} "
              f"({g.get('extra_predictions', 0) / n:.2f} per clip; not all false)")


def cmd_score(args) -> int:
    rows = all_rows()
    groups = score_groups(rows, args.runs, args.tolerance, args.low_tolerance)
    if not groups:
        print("no analyzed weak clips yet (weak.py analyze)")
        return 1
    print(f"Ballform against weak labels: {groups['all']['shots']} analyzed of {len(rows)} weak shots; matched within "
          f"{args.tolerance} s ({args.low_tolerance} s for game-clock timing); 95% Wilson intervals")
    print_scores(groups)
    if args.out:
        write_json(args.out, groups)
    return 0


PLAY_IN_NOTES = re.compile(r"ESPN event (\d+) Q(\d) (\S+) ")


def cmd_validate(args) -> int:
    """Weak rows of hand-labeled games against the hand labels. Rows pair by game, period and
    clock (the hand notes quote ESPN's), and their clips line up through the YouTube times in the
    notes ('Trimmed from YouTube <id> at <start>s')."""
    weak = [retime(r) for path in args.weak for r in read_rows(path)]
    hand = {}
    start_re = re.compile(r"Trimmed from YouTube (\S+?)[ ,(].{0,200}?\bat ([\d.]+) ?s")
    n_hand = 0
    with args.labels.open(newline="") as handle:
        for row in csv.DictReader(handle):
            found = PLAY_IN_NOTES.search(row.get("notes") or "")
            if not found or not row.get("release_s"):
                continue
            n_hand += 1
            hand.setdefault((found.group(1), int(found.group(2)), pbp.parse_clock(found.group(3))), []).append(row)
    events = {r["game_id"] for r in weak}
    in_games = sum(len(v) for k, v in hand.items() if k[0] in events)
    errors, outcome, kinds, by_type = [], [0, 0], [0, 0], {}
    unmatched = 0
    for r in weak:
        rows = hand.get((r["game_id"], int(r["period"]), pbp.parse_clock(r["clock"])))
        if not rows:
            unmatched += 1
            continue
        source_release = float(r["release_source_s"])
        best = None
        for h in rows:
            start = start_re.search(h["notes"])
            if start and start.group(1).strip("'\"") == r["video_id"]:
                error = source_release - (float(start.group(2)) + float(h["release_s"]))
                if best is None or abs(error) < abs(best[1]):
                    best = (h, error)
        h = best[0] if best else rows[0]
        if best:
            errors.append((best[1], r))
        outcome[0] += h["outcome"] == r["outcome"]
        outcome[1] += h["outcome"] in ("made", "missed")
        if h["shot_type"] and r["shot_type"]:
            kinds[0] += h["shot_type"] == r["shot_type"]
            kinds[1] += 1
    print(f"{len(weak)} weak rows in {len(events)} games; those games have {in_games} hand-labeled shots with an "
          f"ESPN play; {len(weak) - unmatched} weak rows pair with a hand label")
    print(f"  make/miss agrees: {wilson_pct(*outcome)}; shot type agrees: {wilson_pct(*kinds)}")
    for name, pick in (("shot-clock reset", lambda r: r["timing_source"] == "shot_clock_reset"),
                       ("  high confidence", lambda r: r["confidence"] == "high"),
                       ("  medium confidence", lambda r: r["confidence"] == "medium"),
                       ("game clock", lambda r: r["timing_source"] == "game_clock"),
                       ("blocked", lambda r: r["blocked"] == "1")):
        part = [e for e, r in errors if pick(r)]
        if part:
            a = sorted(abs(e) for e in part)
            print(f"  release error, {name}: n {len(part)}, median {statistics.median(part):+.2f} s, median abs "
                  f"{statistics.median(a):.2f} s, 90th pct abs {a[int(.9 * (len(a) - 1))]:.2f} s, within 0.75 s "
                  f"{wilson_pct(sum(x <= .75 for x in a), len(a))}")
    for e, r in sorted(errors, key=lambda x: -abs(x[0]))[:args.worst]:
        print(f"    {e:+.2f} s  {r['job_id']} {r['game_id']} Q{r['period']} {r['clock']} {r['outcome']} "
              f"{r['shot_type']} {r['timing_source']} {r['confidence']} blocked={r['blocked']}")
    return 0


def read_clip_bug(path: Path, cache: Path, workers: int = 6) -> dict:
    """The scorebug read every DENSE_STEP_S through a whole clip: {'region', 'fps', 'samples': [{'t',
    'shot_clock', 'clock', 'period', 'away', 'home'}]}; cached in ``cache``."""
    if cache.exists():
        return json.loads(cache.read_text())
    fps, count, width, height = scorebug.video_info(path)
    probe = [int(count * (0.05 + 0.9 * k / 5)) for k in range(6)]
    region = scorebug.locate(scorebug.ocr_parallel(str(path), probe, None, workers), width, height)
    samples = []
    if region is not None:
        frames = list(range(0, count, max(1, round(DENSE_STEP_S * fps))))
        found = scorebug.ocr_parallel(str(path), frames, region, workers)
        for frame in frames:
            r = scorebug.parse_reading(found.get(frame, []))
            samples.append({"t": round(frame / fps, 3), "shot_clock": r.shot_clock, "clock": r.clock,
                            "period": r.period, "away": r.away, "home": r.home})
    data = {"region": region, "fps": fps, "samples": samples}
    write_json(cache, data)
    return data


def error_line(name: str, errors: list[float]) -> str:
    a = sorted(abs(e) for e in errors)
    return (f"  release error, {name}: n {len(errors)}, median {statistics.median(errors):+.2f} s, median abs "
            f"{statistics.median(a):.2f} s, 90th pct abs {a[int(.9 * (len(a) - 1))]:.2f} s, within 0.5 s "
            f"{wilson_pct(sum(x <= .5 for x in a), len(a))}, within 0.75 s {wilson_pct(sum(x <= .75 for x in a), len(a))}")


def cmd_validate_clips(args) -> int:
    """The weak timing and labels on hand-labeled clips, each clip standing in for the game video:
    the play is the one the hand notes quote (ESPN event, period, clock), the scorebug is read
    every 0.1 s through the clip, and the same isolation, reset and offset rules give a release
    to compare with the hand one. No download: this is how the offsets were measured."""
    by_job: dict[str, list[dict]] = {}
    with args.labels.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("release_s"):
                by_job.setdefault(row["job_id"], []).append(row)
    games: dict[str, tuple] = {}
    stats = {k: 0 for k in ("hand shots", "with an ESPN play", "play found", "isolated", "bug read", "clock in clip",
                            "reset found")}
    outcome, kinds = [0, 0], [0, 0]
    errors: list[tuple[float, dict]] = []
    raw: dict[str, list[float]] = {}
    diffs = []
    for job, rows in sorted(by_job.items()):
        for row in rows:
            stats["hand shots"] += 1
            found = PLAY_IN_NOTES.search(row["notes"])
            if not found:
                continue
            stats["with an ESPN play"] += 1
            event, period, clock = found.group(1), int(found.group(2)), pbp.parse_clock(found.group(3))
            if event not in games:
                summary = pbp.fetch(event)
                shots = [p for p in pbp.plays(summary) if p.field_goal]
                games[event] = (shots, isolated(shots))
            shots, alone = games[event]
            same = [(p, lone) for p, lone in zip(shots, alone) if p.period == period and p.clock_s == clock]
            if len(same) != 1:  # none, or two attempts in one second: which one the row is cannot be told
                continue
            play, lone = same[0]
            stats["play found"] += 1
            weak_type = shot_type_of(play.type, play.text)
            espn_outcome = "made" if play.made else "missed"
            if row["outcome"] in ("made", "missed"):
                outcome[0] += row["outcome"] == espn_outcome
                outcome[1] += 1
                if row["outcome"] != espn_outcome:
                    diffs.append(f"{job} @{row['release_s']}: hand {row['outcome']}, ESPN '{play.text}'")
            if row["shot_type"] and weak_type:
                kinds[0] += row["shot_type"] == weak_type
                kinds[1] += 1
            if not lone or len(rows) > 1:
                continue
            stats["isolated"] += 1
            clip = args.jobs / job / "input.mp4"
            cache = args.cache / f"{job}.json"
            if not cache.exists() and (args.cached_only or not clip.exists()):
                continue
            bug = read_clip_bug(clip, cache)
            samples = [s for s in bug["samples"] if s["clock"] is not None]
            if len(samples) < 10:
                continue
            stats["bug read"] += 1
            t_play, how = scorebug.clock_time(samples, play.clock_s)
            if t_play is None or how.startswith("segment starts"):
                continue
            stats["clock in clip"] += 1
            resets = find_resets([(s["t"], s["shot_clock"]) for s in bug["samples"]], max_gap_s=0.5)
            reset, n = pick_reset(resets, t_play)
            blocked = is_blocked(play.text)
            hand = float(row["release_s"])
            info = {"job": job, "type": weak_type, "outcome": espn_outcome, "blocked": blocked, "play": play.text}
            if reset is not None:
                raw.setdefault("blocked" if blocked else weak_type or "none", []).append(reset.t - hand)
                if not blocked:
                    raw.setdefault(f"{weak_type or 'none'}, {espn_outcome}", []).append(reset.t - hand)
            raw.setdefault("game clock" + (", blocked" if blocked else ""), []).append(t_play - hand)
            if reset is not None and not blocked:
                stats["reset found"] += 1
                estimate, source = release_from_reset(reset.t, weak_type, bool(play.made)), "shot_clock_reset"
            else:
                estimate, source = t_play - clock_offset(blocked), "game_clock"
            errors.append((estimate - hand, dict(info, source=source, n=n)))
    print(f"{args.labels}: " + ", ".join(f"{v} {k}" for k, v in stats.items()))
    print(f"  ESPN make/miss agrees with the hand label: {wilson_pct(*outcome)}; mapped shot type: {wilson_pct(*kinds)}")
    for line in diffs:
        print(f"    differs: {line}")
    for name, pick in (("shot-clock reset", lambda i: i["source"] == "shot_clock_reset"),
                       ("  one reset in the window", lambda i: i["source"] == "shot_clock_reset" and i["n"] == 1),
                       ("  makes", lambda i: i["source"] == "shot_clock_reset" and i["outcome"] == "made"),
                       ("  misses", lambda i: i["source"] == "shot_clock_reset" and i["outcome"] == "missed"),
                       ("game clock", lambda i: i["source"] == "game_clock"),
                       ("  blocked", lambda i: i["source"] == "game_clock" and i["blocked"])):
        part = [e for e, i in errors if pick(i)]
        if part:
            print(error_line(name, part))
    print("  seconds from the hand release to the reset (or to the bug showing ESPN's clock), by weak type:")
    for name, values in sorted(raw.items()):
        values = sorted(values)
        print(f"    {name:<20} n {len(values):3d}  median {statistics.median(values):+.2f}  "
              f"10th-90th pct {values[int(.1 * (len(values) - 1))]:+.2f} to {values[int(.9 * (len(values) - 1))]:+.2f}"
              + (f"  (OFFSETS made, missed: {OFFSETS[name]})" if name in OFFSETS else ""))
    for e, i in sorted(errors, key=lambda x: -abs(x[0]))[:args.worst]:
        print(f"    {e:+.2f} s  {i['job']} {i['source']} {i['outcome']} {i['type']} resets {i['n']}: {i['play'][:70]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="make weak rows and clips for ESPN events")
    r.add_argument("events", nargs="+")
    r.add_argument("--parallel", type=int, default=1, help="games at once (default 1)")
    r.add_argument("--workers", type=int, default=6, help="OCR processes per game (default 6)")
    r.add_argument("--allow-excluded", action="store_true",
                   help="also take labeled games: only to validate against their hand labels, in another folder")
    r.add_argument("--keep-video", action="store_true", help="do not delete the full-game video")
    r.add_argument("--encoders", type=int, default=3, help="clips encoded at once per game (default 3)")
    r.add_argument("--no-clips", action="store_true", help="rows only, no clips (for validate)")
    r.add_argument("--backoff", type=float, default=2.0,
                   help="minutes to wait after YouTube refuses a download, times the refusals in a row, "
                        "at most 30 (default 2)")
    r.add_argument("--download-tries", type=int, default=3, help="passes over the games YouTube refused (default 3)")
    r.add_argument("--stage", choices=["all", "fetch", "ocr", "ocr-pre", "cut"], default="all",
                   help="all (default), or one part of it so a wrapper can hold a shared GPU lock only for the "
                        "scorebug reading: fetch (play-by-play and download), ocr (scorebug and plan; ocr-pre "
                        "with --ocr-step reads a long video's frames ahead), cut (clips and rows)")
    r.add_argument("--ocr-step", type=float, default=1.0, help=argparse.SUPPRESS)
    r.add_argument("--video", help="YouTube id to use instead of searching (one event): for the NBA channel's "
                                   "full 'Classic Game' uploads, which keep the misses and are not titled by date")
    r.add_argument("--pause", type=float, default=0., help="seconds to wait after each game with a download")
    r.add_argument("--stop-on-refusal", action="store_true",
                   help="stop the whole batch the first time YouTube refuses a download")
    r.add_argument("--retry-no-video", action="store_true",
                   help="search again for games where no upload was found (YouTube's search varies)")
    g = sub.add_parser("games", help="list ESPN events on the given dates (YYYY-MM-DD)")
    g.add_argument("dates", nargs="+")
    c = sub.add_parser("collect", help="write every game's rows to one CSV and print the totals")
    c.add_argument("--out", type=Path)
    a = sub.add_parser("analyze", help="run Ballform on weak clips (one process)")
    a.add_argument("--runs", type=Path, default=EVAL_DIR / "runs-weak")
    a.add_argument("--limit", type=int, default=0, help="stop after this many new clips")
    a.add_argument("--keep-review-video", action="store_true", help="keep each run's annotated.mp4")
    a.add_argument("--min-free-gb", type=float, default=10., help="stop when the disk has less free (default 10)")
    a.add_argument("--minutes", type=float, default=0.,
                   help="stop before a clip that would run past this many minutes (a turn under a shared GPU lock)")
    a.add_argument("--balanced", action="store_true",
                   help="take misses and makes in turn (the uploads are mostly makes), instead of a plain shuffle")
    s = sub.add_parser("score", help="Ballform's saved results against the weak rows")
    s.add_argument("--runs", type=Path, default=EVAL_DIR / "runs-weak")
    s.add_argument("--tolerance", type=float, default=0.75)
    s.add_argument("--low-tolerance", type=float, default=2.0)
    s.add_argument("--out", type=Path)
    v = sub.add_parser("validate", help="weak rows of hand-labeled games against the hand labels")
    v.add_argument("weak", type=Path, nargs="+")
    v.add_argument("--labels", type=Path, default=EVAL_DIR / "labels.csv")
    v.add_argument("--worst", type=int, default=10)
    k = sub.add_parser("validate-clips", help="the weak timing on hand-labeled clips (reads their scorebug)")
    k.add_argument("--labels", type=Path, default=EVAL_DIR / "labels.csv")
    k.add_argument("--jobs", type=Path, default=ROOT / "data" / "jobs")
    k.add_argument("--cache", type=Path, default=WEAK_DIR / "clip-ocr")
    k.add_argument("--cached-only", action="store_true", help="only clips whose scorebug is already read")
    k.add_argument("--worst", type=int, default=10)
    args = parser.parse_args(argv)
    pbp.PBP_DIR = WEAK_DIR / "pbp"  # play-by-play cached with the rest of the weak data
    return {"run": cmd_run, "games": cmd_games, "collect": cmd_collect, "analyze": cmd_analyze,
            "score": cmd_score, "validate": cmd_validate, "validate-clips": cmd_validate_clips}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

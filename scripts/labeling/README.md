# labeling toolkit

How to turn one NBA game into labeled 7 s clips for `eval/*.csv`. Read `eval/README.md`
once for what the columns mean. Run every command from the repo root. Each tool has `--help`.

```bash
L="uv run --inexact python scripts/labeling"
OCR="uv run --inexact --with pyobjc-framework-Vision --with pyobjc-framework-Quartz python scripts/labeling"
```

Measured on the pilot game (WAS@LAL 2026-03-30, 15 min video): find 3 s, download 52 s,
scorebug 38 s, match 46 s (cut scan; cached after), cut 10 s per clip, cuts 2 s, sheets 1-3 s.

## procedure

1. **Play-by-play.** `$L/pbp.py <event> > eval/staging/pbp/<event>.txt`. The first line gives the
   game tag for notes (`WAS@LAL 2026-03-30`, NBA abbreviations; ESPN's WSH/GS/NY/NO/SA/UTAH are
   already converted). Each shot row has a play number `#`, period, clock, score after the play
   (away-home), team, result, `dist`, `zone`, ESPN x/y, ESPN type and text. Rows starting `.` are
   nearby rebounds and fouls. `dist` is the stated feet; `*` marks a layup/dunk/tip with no stated
   feet, measured from the coordinates. `zone` `!` means ESPN's exact 2-or-3 call overrode the
   whole-foot coordinates on the arc.
2. **Find the video.** `$L/video.py find <event>`. Use the `BEST` id (NBA channel only). `NONE`: tell
   the coordinator and take another game.
3. **Download.** `$L/video.py download <yt id> eval/staging/video`. If it stalls, rerun it. An unfinished
   download stays `<yt id>.mp4.part`, and the rerun resumes it.
4. **Scorebug timeline.** `$OCR/scorebug.py eval/staging/video/<yt id>.mp4 --event <event>`. It prints
   one line per segment (a stretch with the bug on and the clock running continuously). Long gaps are
   replays, cutaways or footage without a bug.
5. **Match.** `$L/scorebug.py match eval/staging/scorebug/<yt id>.json <event> --covered-only > eval/staging/scorebug/<event>_match.txt`.
   For each play with footage: `time` (video seconds when the bug clock reads the ESPN clock), the
   cut-free span around it, whether the bug score agrees with ESPN, and a suggested `clip start`
   for a 7 s clip with the shot about 4 s in. `WARNING` means less than 7 s without a camera cut.
6. **Choose clips.** Aim for the number of clips the coordinator gave you. Prefer, in order: misses
   (we need far more misses than makes), rim attempts (layups, dunks, tips, putbacks, blocked
   shots), corner threes, both teams. Each clip: one continuous camera angle, 7.0 s, the shot 2-5 s
   in, ending at least 2 s after the ball reaches the rim. Skip replays (slow motion, or the bug
   missing) and clips with no free 7 s; 5-6 s is acceptable when the action fits. One or two clips
   with no shot (passes, dribbling, a scramble) per game are useful.
7. **Cut.** `$L/clips.py cut eval/staging/video/<yt id>.mp4 <start> 7.0` prints the new job id. The
   clip's time t is source time start + t.
8. **Check for cuts.** `$L/clips.py cuts <job>` must end `no camera cuts` (flash frames are fine).
   Otherwise look at the flagged frames, `rm -r data/jobs/<job>`, and cut again with a better start
   or a shorter duration.
9. **Look.** `$L/frames.py <job> --overview --out eval/draft-frames/<job>_overview.jpg` (a tile every
   0.25 s). Find every attempt in it. Then for each attempt:
   - release: `$L/frames.py <job> --at <t> --window 0.5 --out eval/draft-frames/<job>_release.jpg`
     (every frame; add `--crop x1,y1,x2,y2` in source pixels around the shooter to enlarge; the
     command prints the tile-to-source scale);
   - outcome: the same around the rim, `--step 2 --crop ...` around the rim, `..._rim.jpg`.
   Every tile is captioned `f<frame> <time>s`; those are the times to label (frame / 59.94). The
   release is the first frame where the ball has left the fingertips: note the last frame on the
   fingertips and the first free one. A make: the ball goes down through the net, the bug score
   changes, the shot clock resets. A miss: off the rim or glass and away, or blocked.
10. **Details.** `$L/pbp.py <event> --play <#>` prints distance, zone, shooter (`#23 LAL (LeBron
    James)`: add the jersey colour) and the exact start of the notes.
11. **Write rows** with `rows.py add` (never edit the CSV by hand), one call per attempt, into
    `eval/staging/<split>/<event>.csv`, where `<split>` is the one the coordinator gave you (dev ->
    `eval/labels.csv`, holdout3 -> `eval/holdout3.csv`, fixed -> `eval/fixed.csv`):
    ```bash
    $L/rows.py add eval/staging/dev/401810953.csv --job 1a2b3c4d5e6f --release 2.85 --outcome missed \
      --shot-type "jump shot" --distance 26 --zone above_break_three --shooter "#15 LAL gold (Austin Reaves)" \
      --source espn_pbp --notes "WAS@LAL 2026-03-30 ESPN event 401810953 Q1 6:45 '...' (Step Back Jump Shot; x=37 y=24), away-home 9-11. Trimmed from YouTube fED_h7XPWGY at 171.61s, duration 7.0s ..."
    ```
12. **Check.** `$L/rows.py check eval/staging/<split>/<event>.csv` must say OK.
13. **Clean up.** Once all clips are cut and checked: `rm eval/staging/video/<yt id>.mp4` (550 MB
    each; 30 agents share one disk). Delete jobs you abandoned. Leave the jobs you labeled.
14. **Commit** only after an independent second labeler has checked your rows:
    `$L/rows.py commit eval/staging/<split>/<event>.csv eval/<target>.csv -m "label six WAS@LAL 2026-03-30 clips"`.
    It waits for a lock, checks the rows, appends them, refuses job ids already in any `eval/*.csv`,
    commits only that CSV and prints the hash. Never `git add`/`git commit` label files by hand.

## conventions

- Label every attempt in a clip, by either team, including putbacks and tips that are not in the
  play-by-play. ESPN often splits one putback into miss + offensive rebound + make, or logs a tip
  you cannot see: label what the frames show and say so in the notes.
- `release_s`: when the ball leaves the fingertips, to 0.05 s.
- `outcome`: `made`, `missed` or `unclear`. A blocked shot is `missed`.
- `shot_type`: `jump shot`, `floater`, `layup`, `dunk` or `tip`. Leave it empty for hook shots (the
  existing convention) and when unsure. A catch-and-slam putback is a `dunk` even when ESPN says tip dunk.
- `distance_ft` comes from the play-by-play (`dist`), and only on the row of the play-by-play
  attempt; `zone` comes from the coordinates (`zone`); `source` is `espn_pbp` whenever
  `distance_ft` is set. Attempts not in the play-by-play get no distance and no source.
- `shooter`: `#<number> <TEAM> <jersey colour> (<name>)`.
- `notes` begin `AAA@BBB YYYY-MM-DD ESPN event <id> Q<period> <clock> '<pbp text>' (<ESPN type>; x=.. y=..), away-home <score>. Trimmed from YouTube <id> at <start>s, duration <d>s ...`,
  then the frame evidence for release and outcome with the contact sheet paths
  (`eval/draft-frames/<job>_release.jpg`), and end with `Confidence: release <high|medium|low>; outcome <...>.`
  The score is the one after the play, as `pbp.py` prints it.
- A clip with no shot is one row with only `job_id` and `notes`.
- Staging rows go to `eval/staging/<split>/<event_or_video_id>.csv` (`eval/staging/` is gitignored).
- Label from the frames before Ballform has seen the clip. Do not run Ballform on your clips.

## weak labels at scale (`weak.py`)

Machine labels for training and for large evaluations: no one looks at a frame. Never put them in
`eval/*.csv`, and never use them as a blind test: the hand-labeled holdouts stay the reference.

```bash
W="uv run --inexact --with pyobjc-framework-Vision --with pyobjc-framework-Quartz python scripts/labeling/weak.py"
$W games 2026-01-07 2026-01-21     # ESPN events on those dates: ok / excluded / done
$W run 401810026 401810376         # one game after another; safe to stop and rerun
$W collect                         # eval/staging/weak/weak.csv, and what each filter dropped
$W analyze --balanced              # Ballform on the clips, one process, into eval/runs-weak/
$W score                           # Ballform against the weak labels, with 95% intervals
$W validate-clips                  # the timing rules on the hand-labeled dev clips
uv run --inexact python scripts/train_outcome_model.py --weak eval/staging/weak/weak.csv --out /tmp/candidate.json
```

The last line retrains the make/miss model with the analyzed `high` and `medium` weak shots as extra
games. Write it to a scratch file and replace `app/outcome_model.json` only if dev (replay) and
every blind holdout (`--summary-only`) are at least as good.

What `run` does for one ESPN event, with everything under `eval/staging/weak/` (gitignored):

1. Refuses a game that is in any `eval/*.csv`, claimed under `eval/staging/claims/` or staged in
   `eval/staging/holdout4/` (by ESPN id, by `AAA@BBB date` and by YouTube id; read again as each game
   starts, in this checkout and in the main one when run from a worktree).
2. Play-by-play, the NBA channel's upload and the 1 s scorebug timeline, as in the procedure above.
   A 50-minute playoff "EXTENDED" upload is taken last: it is the same 17 minutes of play followed
   by press conferences.
3. Keeps a field-goal attempt when the play has footage, the bug's score there is ESPN's, and no
   other attempt is within 5 s of game clock. A game where the bug's score fits ESPN on under 80% of
   the plays with footage is dropped whole (after one more read across the frame's full width, for
   ESPN's and ABC's wide bug).
4. Times the release from the shot-clock reset nearest the moment the bug shows ESPN's clock
   (4.5 s before to 3.5 s after), read every 0.1 s inside the second the 1 s timeline puts it in:
   release = reset - `OFFSETS[type]` (made, missed). A blocked shot, or one with no reset to read, is
   timed from the bug's game clock instead and marked `low`.
5. Cuts a 7 s clip with the release 4 s in and no camera cut (shorter when a cut is near, never under
   2 s before the release and 2.5 s after), as `eval/staging/weak/jobs/<job>/`, and checks the
   finished clip for cuts. The job id is a hash of the event and play, so a rerun makes the same job.
6. Writes `rows/<event>.csv` and `games/<event>/status.json` (counts per drop reason), then deletes
   the video.

Columns: the nine of `eval/labels.csv`, then `game_id`, `play_id` (ESPN sequence number), `period`,
`clock`, `blocked`, `timing_source` (`shot_clock_reset` or `game_clock`), `confidence`, `video_id`,
`clip_start_s`, `duration_s`, `release_source_s`, `reset_s`, `clock_ref_s`, `espn_type`.
`confidence` is about the release time only: `high` is one reset in the window and, for a make, the
bug's score going up after it; `medium` is a reset with another one nearby or a make whose score
change was not seen; `low` is game-clock timing. The release is recomputed from `reset_s` (or
`clock_ref_s`) every time the rows are read, so refitting `OFFSETS` reaches rows whose video is gone.
`ballform-eval --labels eval/staging/weak/weak.csv --jobs eval/staging/weak/jobs` reads the file as it
is, but its precision and false shots mean little there: a clip can hold a tip or putback that the
play-by-play does not list. `weak.py score` reports per group (blocked or not, made or missed,
confidence, type) and counts those extra predictions without calling them false.

**Using the clips: do not read make/miss off a clip's own scorebug.** A clip ends about 3 s after the
release, and the bug's score goes up 3 to 5 s after it, so in most clips of a make the score has not
changed by the last frame (18 of 48 weak makes were called "missed" by eye for that reason on
2026-11-28; see "checked by eye" below). The outcome is the `outcome` column, from the play-by-play;
the frames show a make only as the ball dropping through the net.

Measured on 2026-11-26 against the dev hand labels (`weak.py validate-clips`: each hand-labeled
clip stands in for the game video, and the play is the one its notes quote):

- **Make/miss and type.** ESPN's make/miss is the hand label's on 418 of 423 shots whose play could
  be told from the notes (98.8%, 95% interval 97.3-99.5), and the mapped shot type on 397 of 411
  (96.6%). Four of the five make/miss differences are the matching, not ESPN: the row is a putback
  or a tip the play-by-play does not list, and its notes quote the rebound or the earlier miss
  first. One is a real disagreement (`9d42b5437803`: ESPN logs a missed floater, the hand label a
  make). The 2026-11-06 count was 347 of 348. `Layup Shot Putback` maps to `layup` and
  `Tip Dunk Shot` to `dunk`, as the hand labels have them; hook shots get no type.
- **Release from the shot-clock reset.** 107 dev shots are alone in their clip, isolated in the
  play-by-play and show their play's clock on the bug. 77 have a reset to read (and are not
  blocked): median error 0.00 s, median absolute error 0.19 s, 65 within 0.5 s (84%), 70 within the
  evaluation's 0.75 s (91%, interval 82-96): 45 of 46 makes and 25 of 31 misses (the six misses that are off were not looked at in the frames).
- **The offsets** are the medians of those same 77 shots, so that error is in-sample: jump shots
  1.46 s after the release for a make and 1.65 s for a miss (48 shots), layups 0.95 and 1.15 (15),
  dunks 0.35 and 0.75 (7), floaters 1.45 and 1.75 (6). The misses match the 2026-11-06 figures
  (1.64 s for jump shots, 1.0 s for layups); a make is reset about 0.2 s sooner, as the ball drops
  through. Tips and hook shots had no example and their offsets are guesses.
- **Release from the game clock** (30 shots with no reset, 18 of them blocked): median absolute
  error 0.48 s, 19 within 0.75 s (63%), 10 of the 18 blocks. The bug shows ESPN's clock a median
  1.5 s after the release (1.8 s for a block), 10th to 90th percentile 0.5 to 2.4 s. These rows are
  `low`: good for "this clip holds one blocked shot", not for scoring a release time.
- **End to end** on one dev game (PHI@SAC 2026-03-19): 192 field-goal attempts, 92 with footage, 41
  rows, 40 of them makes. Only one pairs with one of that game's 8 hand labels (the hand labels are
  misses, putbacks and blocks; the weak rows are isolated makes), so the clips above are the check.

The first batch, the night of 2026-11-26: two new games only (NYK@SAS 2026-06-05, PHI@CLE
2025-11-05), because YouTube refused every download but one from 00:15 on ("confirm you're not a
bot"; several agents were downloading from the same address). Of their 350 field-goal attempts:
157 had no footage (45%), 4 a bug score that disagrees with ESPN (1%), 26 another attempt within
5 s (7%), 68 no cut-free span (19%), none a cut in the finished clip; 95 were kept (27%): 82 makes
and 13 misses, 5 of them blocked; 58 `high`, 14 `medium`, 23 `low`. That is 36 and 59 rows a game
(41 on the dev game), against the 38 forecast, and 1 to 7 misses a game. A 15-minute game took
10 minutes on a loaded machine: download 1-2, timeline 1.5, clips the rest (14 MB each).

- ESPN's and ABC's bug: the timeline reads its clock and score (after the full-width read), but not
  its shot clock, so 20 of the 36 Finals rows are `low`. SAS@NYK 2026-06-08 was dropped for score
  disagreement before the full-width read existed and has not been rerun.
- Ballform on those 95 clips (`weak.py score`, code at 62f9ae0 plus this pipeline; 95% intervals; two
  games, so the intervals are too narrow): found 65 (68%, 59-77), found and called right 61 (64%,
  54-73), make/miss right on 61 of the 62 it called. Unblocked 64 of 90 found (71%), blocked 1 of
  5; makes 59 of 82 (72%), misses 6 of 13, unblocked misses 5 of 8. Shot type right on 54 of 64. 18
  of the 72 reset-timed clips got no shot at all from Ballform; the two looked at (contact sheets)
  show the shot where the weak row puts it, during a pan to the basket. Where Ballform did find a
  shot near a reset-timed row, it was within 0.75 s of the weak release in 48 of 54 clips.



Gotchas:

- Apple Vision cannot load its models inside a sandboxed shell; the OCR then failed without a word
  and every frame read as "no bug". `scorebug.py` now raises instead.
- YouTube's search differs from call to call and under load answers with a few results, so `run`
  searches again before deciding a game has no upload (`--retry-no-video` for games already skipped).
  When YouTube refuses a download ("confirm you're not a bot") `run` waits (2 minutes, longer while refusals keep coming), goes on to the next game and comes back to the refused ones in a later pass.
- The uploads are highlight packages: nearly every kept shot is a make. Count misses, not shots, when
  judging how far a batch goes.

### where the misses are (2026-11-28)

`weak.py collect` prints the make/miss balance per kind of upload. So far: highlight package (one
game) 53 makes to 6 misses; playoff "EXTENDED" (one game) 29 to 7. Neither will ever supply misses.

The NBA channel also posts whole games: about 70 "NBA Classic Game" / "Full Game" uploads of 80 to
135 minutes, 1080p at 30 frames a second, every possession in them. They are not titled by date, so
`run` takes the video id by hand (`weak.py run <event> --video <id>`). Eleven are from 2019 on, with
a current scorebug:

| ESPN event | YouTube id | game |
| --- | --- | --- |
| 401585262 | sN8v9Uus6xw | DAL@ATL 2024-01-26 |
| 401704974 | 5U9k1U6nN-g | LAL@GSW 2024-12-25 |
| 401657188 | qAeUUwn-A8s | MIN@DEN 2024-05-19 |
| 401541187 | 0t7tajp0Bok | MIL@MIA 2023-04-24 |
| 401429890 | Cm4PtLhM1pQ | BKN@BOS 2022-04-17 |
| 401360778 | cRqEjm_OF1E | GSW@LAL 2022-03-05 |
| 401360849 | 4Pc01w1n9Mg | BKN@ORL 2022-03-15 |
| 401360238 | J6RT3BHHvPU | GSW@NYK 2021-12-14 |
| 401326991 | LPDnemFoqVk | GSW@LAL 2021-05-19 |
| 401326994 | 3fT6aYz2N9w | MEM@GSW 2021-05-21 |
| 401161100 | 7DT_8xZwDRU | LAC@LAL 2019-12-25 |

All eleven, run on 2026-11-29:

| game | attempts | with footage | rows | makes | misses | blocked | high / medium / low |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DAL@ATL 2024-01-26 | 182 | 165 | 136 | 75 | 61 | 6 | 123 / 2 / 11 |
| LAL@GSW 2024-12-25 | 180 | 174 | 106 | 45 | 61 | 5 | 76 / 13 / 17 |
| MIN@DEN 2024-05-19 | 162 | 156 | 96 | 30 | 66 | 8 | 78 / 4 / 14 |
| MIL@MIA 2023-04-24 | 184 | 184 | 107 | 49 | 58 | 4 | 87 / 6 / 14 |
| BKN@BOS 2022-04-17 | 167 | 166 | 116 | 58 | 58 | 6 | 56 / 51 / 9 |
| GSW@LAL 2022-03-05 | 181 | 181 | 139 | 68 | 71 | 8 | 63 / 62 / 14 |
| BKN@ORL 2022-03-15 | 183 | 164 | 123 | 59 | 64 | 7 | 84 / 25 / 14 |
| GSW@NYK 2021-12-14 | 160 | 159 | 124 | 45 | 79 | 7 | 53 / 36 / 35 |
| GSW@LAL 2021-05-19 | 174 | 174 | 139 | 60 | 79 | 11 | 109 / 10 / 20 |
| MEM@GSW 2021-05-21 | 192 | 192 | 128 | 59 | 69 | 7 | 97 / 12 / 19 |
| LAC@LAL 2019-12-25 | 181 | 181 | 105 | 46 | 59 | 8 | 79 / 10 / 16 |

So 120 rows a game and 55% misses (725 of 1,319), against 54 rows and 10% misses for a highlight
package and 36 rows and 14% for a playoff "EXTENDED" upload: one full game holds as many weak
misses as about 12 highlight packages. Of the 1,946 attempts 50 had no footage, 59 a score
mismatch, 247 another attempt within 5 s, 253 no cut-free span and 18 a cut in the clip; 1,319
were kept (68%). Two games (BKN@BOS, GSW@LAL 2022) needed the full-width bug read, and they and
GSW@NYK have many `medium` rows. With the four highlight uploads the whole batch is 1,501 weak
shots from 15 games: 755 makes, 746 misses, 88 of them blocked; 991 `high`, 272 `medium`, 238
`low`. A full game costs a
2.5 GB download (4 minutes), two GPU-lock turns for its scorebug (a few minutes each) and 6
minutes of cutting. The source is 30 fps, so every frame of a clip appears twice; the finished-clip
cut check drops the repeats first (before that fix it threw away 52 of the first game's 138 clips
as cuts). Searches for third-party full games, condensed games and "all possessions" cuts found
fan re-uploads only, which stay out.

### Ballform on the batch (2026-11-29)

`weak.py score` on all 1,501 clips (code at 47bfaf5 plus this pipeline, shipped make/miss model;
95% intervals; matched within 0.75 s, 2 s for game-clock rows; results in `eval/runs-weak/47bfaf5/`).

| weak shots | n | found | found and called right | make/miss right when called |
| --- | --- | --- | --- | --- |
| all | 1,501 | 1,176 (78.3%, 76.2-80.4) | 1,025 (68.3%, 65.9-70.6) | 1,025 of 1,066 (96.2%, 94.8-97.2) |
| unblocked | 1,413 | 1,140 (80.7%, 78.5-82.7) | 998 (70.6%) | 998 of 1,036 (96.3%) |
| blocked | 88 | 36 (40.9%, 31.2-51.4) | 27 (30.7%) | 27 of 30 |
| made | 755 | 606 (80.3%, 77.3-82.9) | 537 (71.1%) | 537 of 558 (96.2%), 21 makes called missed |
| missed | 746 | 570 (76.4%, 73.2-79.3) | 488 (65.4%) | 488 of 508 (96.1%), 20 misses called made |
| missed, unblocked | 658 | 534 (81.2%, 78.0-84.0) | 461 (70.1%) | 461 of 478 (96.4%), 17 misses called made |
| `high` rows only | 991 | 800 (80.7%, 78.2-83.1) | 697 (70.3%) | 697 of 722 (96.5%) |
| `medium` rows | 272 | 218 (80.1%) | 200 (73.5%) | 200 of 204 |
| `low` rows | 238 | 158 (66.4%) | 128 (53.8%) | 128 of 140 |

By weak type, found: jump shots 758 of 932 (81.3%), floaters 94 of 109, layups 255 of 359 (71.0%),
dunks 37 of 57 (64.9%), tips 0 of 4. Shot type is right on 978 of 1,144 (85.5%; floaters 45 of
94), shot against rim finish on 1,067 (93.3%). Ballform predicted 313 other shots in these clips
(0.21 a clip); some are tips and putbacks the play-by-play does not list, so that is not a
false-shot count. The `low` rows score lower partly because their release time is loose. Blocked
shots are the gap, as on the dev set (41% found), then finishes at the rim.

The make/miss model was retrained three times with these shots as extra games
(`train_outcome_model.py --weak`, at 230, 498 and all 1,017 weak shots that carry its measurements,
the last with 536 makes and 481 misses) and not replaced. Replayed on the saved runs, the last
candidate gave on the four blind holdouts (summaries only) 210 found-and-called-right of 285 with
5 wrong calls and 3 misses called made, against the shipped model's 212, 4 and 3 (better by one
on the first holdout, level on the third, worse on the second and fourth); on dev 379 of 477
against 402. Leave-one-game-out on the weak shots themselves the model is right on 912 of 935
calls against the rules' 896 of 928. Not at least as good everywhere, so `app/outcome_model.json`
is unchanged.

### checked by eye (2026-11-28)

61 of the 95 first-batch rows (24 `high`, all 14 `medium`, 23 `low`), each looked at by a checker
(Claude Sonnet sub-agents reading contact sheets: frames 0.1 s apart over 3 s with the weak release at
a random place, then the next 3 s; the checker was told the kind of shot and the shooter, not the
release or the outcome). Per level:

| level | rows | release placed by the checker | within 0.75 s of the weak release | median abs. difference |
| --- | --- | --- | --- | --- |
| high | 24 | 19 | 17 (89%, 69-97) | 0.25 s |
| medium | 14 | 11 | 11 (100%, 74-100) | 0.12 s |
| low | 23 | 16 | 13 (81%, 57-93) | 0.40 s |

- The 15 releases not placed: 12 are a finish in traffic or a release at the clip's first tiles (a
  shot is under way, the ball cannot be seen at 640 px a tile), two are a shot at the right time
  whose shooter the checker read as the other team's, and one `low` row shows no attempt in the 3 s
  looked at. The two `high` rows that are off: a reset read 1.8 s late on ABC's Finals bug, and a
  15-foot running pull-up the checker places 1.1 s later than the row.
- **Make/miss: no error confirmed, and the eye check cannot measure it on these clips.** The checkers
  called 15 of the 43 outcomes they judged differently from the row (plus 3 on shots they only partly
  saw), every time "missed" for a weak make, 16 of the 18 three-pointers, because the score had not
  changed when the clip ended. The scorebug's own score in the source timeline goes up by the shot's
  points 3 to 5 s after the release in 12 of the 18, and in the other 6 the next score read is a later
  one that includes the basket (a cut to the next play, or a free throw added). One of the 18 was looked at again in the frames (`s000`: the
  ball drops, the defence takes it out of bounds, the bug still reads the old score 3 s after the
  release). All 12 weak misses the checkers judged were called missed. So a 7 s clip ends before the
  bug confirms a make: anything that reads make/miss off the clip's own scorebug will call makes
  missed.

The same check on 33 rows of the first full game (DAL@ATL 2024-01-26; 20 `high`, both `medium`, 11
`low`; checkers told that the bug's score lags): release within 0.75 s on 17 of 18 placed `high`
rows (94%, median difference 0.20 s), 1 of 2 `medium` and 6 of 8 `low`. The checkers disagreed on 4
of 25 outcomes (three weak makes called missed, one weak miss called made); the bug's score over
the next 9 s agrees with the weak row in all four. One `low` row's clip does not hold its shot at
all (the basket was already on the bug when the clip starts: game-clock timing several seconds
late). Both samples together, 94 rows: release within 0.75 s on 34 of 37 placed `high` rows (92%),
12 of 13 `medium`, 19 of 24 `low`; no make/miss error confirmed; 2 of 34 `low` clips without their
shot.

### the shared GPU lock and YouTube (2026-11-28)

- `BALLFORM_GPU_LOCK` (for example `python3 eval/staging/speed/gpulock.py`) makes `run` do its
  scorebug reading in a child process under that lock, a long video in two turns. `--stage fetch`,
  `ocr` and `cut` do one part each, so a wrapper can download ahead, read several games' bugs in one
  turn and cut afterwards.
- `BALLFORM_YTDLP_ARGS` is put in front of every yt-dlp call. With yt-dlp 2026.11.23,
  `--ignore-config --js-runtimes node --remote-components ejs:github` downloads without any account
  cookies; `--pause` waits between games and `--stop-on-refusal` ends the batch at the first refusal.

## fixed-camera footage (non-NBA)

No play-by-play or scorebug: download with `video.py download`, find shots in
`frames.py --overview` sheets of the source cut into pieces, and cut with
`clips.py cut <source> <start> <dur> --keep-source-format --camera elevated` (or `courtside`).
Notes start `FIXED youtube:<11-char id> ...`; `distance_ft` only from a tape measure (`source` `tape`).

## gotchas

- ESPN coordinates: x 0-50 across the court with the rim at x=25, y feet toward half court with
  the rim at y=1 (fitted on 7139 shots: stated feet match the distance to (25, 1) with 0.38 ft mean
  error). Old notes with x=-134 y=211 are NBA-stats coordinates (tenths of a foot), not ESPN's.
- ESPN's clock is often 1-4 s off the broadcast clock, and the bug score can trail ESPN by a few
  seconds. `time` is a pointer: find the actual release in the frames.
- Bug segments are not camera-cut free: broadcasts cut to close-ups and replays while the bug stays
  on. `match` scans for cuts, but always run `clips.py cuts` on the finished clip.
- Flash photography makes single bright frames; `cuts` labels them `flash`. Mention a flash frame
  next to the release in the notes.
- Some stretches have no bug at all (the pilot video's first 148 s): their plays print `no footage`
  even though they are in the video. You may still use them by reading the arena clock above the
  backboard in the frames and the order of plays; say so in the notes.
- The clock stops after fouls and (late in periods) after makes, so several samples can show the
  play's clock; `time` is the first.
- The scorebug OCR needs the `--with pyobjc...` flags (`$OCR`); everything else runs in the venv. The
  first OCR run on a machine compiles Apple's models once (~30 s). OCR is cached next to the timeline.
- `dist` with `*` is from coordinates (rim attempts the text gives no feet for); use it, it is
  play-by-play data. Floaters and other shots with no stated feet get no distance.

# labeled test set

Hand labels for scoring Ballform: does it find each shot, call make/miss right, name the shot type, and measure the distance. `ballform-eval` compares finished jobs against `labels.csv`.

## which clips

Aim for about 50 shots across 30–40 clips. The mix matters more than the count:

| clips | camera profile | what they test | distance truth |
| --- | --- | --- | --- |
| ~20 broadcast possessions, from full-game or condensed-game video | moving broadcast, court calibrated | detection, make/miss, shot type, feet | NBA.com play-by-play |
| ~10 of your own pickup or practice shots, fixed camera | stationary courtside or elevated, court calibrated | the same on non-broadcast footage | tape measure |
| ~8 form clips of your own shooting | stationary courtside, form mode | release detection and make/miss | none |
| 3–5 clips with no shot: passes, dribbling, a rebound scramble | any | false shots | none |

- **Do not use highlight reels.** They are nearly all makes, so they cannot show whether a miss is ever called a make. Get at least 15 misses in total.
- **Get rim attempts.** Layups, dunks, floaters and putbacks have never been checked on real footage. Include at least 8 of them.
- Add a few corner threes and a couple of possessions where both hoops are visible.
- **Trim before uploading.** Keep one continuous possession of 5–15 s that ends about 2 s after the ball reaches the rim, with no replays or cuts. Labels are times in the uploaded file, so label the trimmed clip.
- **Distance from play-by-play.** NBA.com play-by-play gives each shot's distance in feet ("26' 3PT Pull-Up Jump Shot"), measured to the basket like Ballform's `shot_distance_ft`. It is rounded to the foot, so errors under about 1 ft mean nothing. The two-or-three call there is exact.
- **Distance from a tape measure.** For your own footage, measure from the spot on the floor directly under the rim's centre (5 ft 3 in from the baseline on NBA, NCAA and high-school courts) to the shooter's feet. Chalk or tape marks at known distances before you film make this easy.

## how to label a clip

1. Run the trimmed clip through the app as you normally would: game mode, the right camera profile, and court calibration with 5 or more landmarks when you want distances. The job saves its settings to `data/jobs/<job id>/settings.json`, so it can be rerun the same way later.
2. Copy the job id (the folder name under `data/jobs/`).
3. **Label from the original clip, before looking at Ballform's output.** Otherwise you will anchor on its answer. Step through it frame by frame in a player that shows milliseconds, such as IINA, mpv or VLC.
4. Add one row per shot attempt to `labels.csv`:

| column | value |
| --- | --- |
| `job_id` | the job folder name |
| `release_s` | seconds into the clip when the ball leaves the fingertips; 0.1 s precision is plenty. Leave empty for a clip with no shot (one row per such clip). |
| `outcome` | `made`, `missed`, or `unclear` when you cannot tell (for example the video cuts away). A blocked shot is `missed`. |
| `shot_type` | `jump shot`, `floater`, `layup`, `dunk` or `tip`; empty if unsure |
| `distance_ft` | from play-by-play or a tape; leave empty rather than guess |
| `zone` | `paint`, `midrange`, `corner_three` or `above_break_three`; empty if unsure |
| `shooter` | who shot, e.g. `#11 NYK white`, so you can check the shooter by eye |
| `source` | where the distance came from: `nba_pbp`, `tape` |
| `notes` | anything odd: screen, heavy occlusion, camera zoom |

Label every attempt in the clip, including tips and putbacks. A rim rattle or rebound is part of the same attempt.

Example:

```csv
job_id,release_s,outcome,shot_type,distance_ft,zone,shooter,source,notes
0a1b2c3d4e5f,6.8,made,jump shot,25,above_break_three,#11 NYK,nba_pbp,
a1b2c3d4e5f6,3.2,missed,layup,,paint,#7 white,,contested at the rim
a1b2c3d4e5f6,4.1,made,tip,,paint,#23 dark,,putback
f0e1d2c3b4a5,,,,,,,,no shot: passes around the arc
```

## keep some clips back

Once thresholds are tuned against these clips, they stop being an honest test. Put about a third of the rows in `holdout.csv` (same columns) and only score it occasionally, without tuning against its per-shot errors. Score every holdout with `--summary-only` (see [holdouts](#holdouts)).

`holdout2.csv` is a blind second holdout made on 2026-10-06, after `holdout.csv` had been scored once following a day of tuning: 88 rows (82 attempts, 6 no-shot clips) in 54 broadcast clips from ten 2025-26 games in neither other file (GSW@SAS 11-12, CHI@POR 11-19, MIA@DAL 12-03, PHX@GSW 12-20, BOS@IND 01-12, MIN@SAS 01-17, MEM@DEN 02-11, ORL@LAL 02-24, DEN@UTA 03-02, HOU@MIN 03-25), labeled before any Ballform output existed for them. Nothing has been tuned against it; score it rarely and never tune against its per-shot errors.

`holdout3.csv` is a blind third holdout made on 2026-10-16: 61 clips (90 shots, 7 no-shot clips) from ten 2025-26 games in no other file (GSW@IND 11-01, DEN@NOP 11-19, BKN@MIL 11-29, UTA@MEM 12-12, DAL@SAC 12-27, CHA@LAC 01-12, MEM@CHA 03-21, ORL@BOS 04-12, and the playoff games TOR@CLE 04-20 and SAS@OKC 05-20), labeled from the frames before Ballform had seen them, with `scripts/labeling/`. Treat it like `holdout2.csv`.

`holdout4.csv` is a blind fourth holdout started on 2026-11-06 from games of the 2026-27 season, a new season with new broadcast graphics and rosters, labeled from the frames before Ballform had seen them and checked by an independent second labeler before commit (the first games committed that night: SAC@NOP 10-29, CHI@BOS 10-26 and CHA@BKN 10-21, 20 clips with 23 shots and 3 no-shot clips; more games were still being checked, and their staged rows are in `eval/staging/holdout4/`). Score it with `--summary-only` and treat it like `holdout2.csv`.

`fixed-holdout.csv` holds blind fixed-camera clips from public amateur videos that are not in `fixed.csv`, started on 2026-11-06 because `fixed.csv` had become a dev set (its first videos were still being labeled and checked at the end of that night; staged rows are in `eval/staging/fixed-holdout/` until they are committed with `rows.py commit`). Score it with `--labels eval/fixed-holdout.csv --summary-only`.

`fixed.csv` holds non-broadcast footage: 45 clips from five public fixed-camera videos of adult games (notes start `FIXED youtube:<id>`; `ballform-eval` groups them by video). Their jobs use the courtside or elevated profile at the source frame rate (25-30 fps), and have no distances or zones. Score it with `--labels eval/fixed.csv`.

New broadcast clips are labeled with the toolkit in `scripts/labeling/` (see its README): play-by-play, the NBA channel's full-game upload, scorebug OCR to line the two up, cut-free clips, contact sheets, and locked commits of the rows.

## running it

```bash
uv run --inexact ballform-eval                       # score the saved job results
uv run --inexact ballform-eval --rerun               # re-analyze every labeled clip with the current code
uv run --inexact ballform-eval --labels eval/holdout.csv --summary-only
uv run --inexact ballform-eval --replay               # rescore the last rerun's measurements (no inference)
uv run --inexact ballform-eval --replay --compare eval/baseline-<date>.json   # and pair it with an earlier report
uv run --inexact python -m app.evaluation --compare-reports before.json after.json   # two saved reports, no scoring
```

`--rerun` writes to `eval/runs/` and leaves the jobs untouched. The models are loaded once for the whole run. With `--overlap` the next clip's frame loop starts while the last clip follows its court, is scored and has its review video encoded (no model runs in any of that): the same results (identical result, observations, court file and saved measurements on three dev clips) 4% sooner (154 s against 161 s), but each clip's recorded stage times then include the other clip's work, so leave it off when the timings matter. It also saves each clip's frame-loop measurements (`scoring_inputs.pkl.gz`), and `--replay` rescores those with the current scoring code in seconds, in parallel, without running any model. Replay is valid for changes after inference (shots, outcomes, game and court metrics); rerun after changing detection, pose or tracking. The court followed through camera motion is the slow part of a replay, so it is cached next to each run (`court_map-<key>.pkl`), keyed on the landmarks, the run's measurements, the video and the court-following code: the first replay after a court change builds every map again, later ones read them. On 64 dev clips with 8 workers, on a machine busy with other jobs, the first replay took 87 s and the next 18 s; before the court was followed from one pass over each clip (2026-11-28, `docs/performance.md`) the first took 227 s, with the same 108 shot rows. That change altered `camera_motion.py`, which is part of the cache key, so the first replay after it builds the maps once more. Court landmarks in a job's `settings.json` are refit on every replay. Jobs without them use the automatic calibration in `court_landmarks.json`, made by `scripts/auto_court_landmarks.py` (run it for newly labeled clips; `--labels eval/holdout.csv` for the holdout), so distance and zone are scored without hand calibration; see `docs/court-calibration.md`. Each run prints a summary and per-shot lines, and writes `eval/report.json`. Copy that report to `eval/baseline-<date>.json` before changing code, so you can compare afterwards with `--compare` (below). Jobs made before `settings.json` existed are rerun without their rim or court calibration, and the script says so.

What the summary means:

- **primary:** `found_and_called_right` is the labeled shots that were found *and* given the right make/miss call, out of all labeled shots: detection and outcome in one number, so a change that trades one for the other shows up. A label marked `unclear`, or with no outcome, can never be called right; it lowers every run the same. `false_shots_per_minute` is false shots per minute of footage over the clips scored. Clip lengths come from the job's result, the rerun's frame count on `--replay`, or the video; `clips_without_duration` counts clips where all three failed, and they are left out of the rate.
- **intervals:** each proportion is followed by its 95% Wilson interval in percent, `[low-high]`, also saved in `report.json` under `summary.interval_95_pct`. They are wide: about ±3 points on the dev set's 428 shots, ±5 on the 233 shots of the three holdouts together, ±8–10 on one holdout. A 1–3 point move between two summaries may be noise or a real change, and the intervals cannot tell which; the paired test below often can.
- **detection:** recall is labeled shots found; precision is predictions that were real shots. Shots match when their release times are within 0.75 s.
- **outcome:** coverage is how often Ballform made a call instead of "unknown"; accuracy is scored only on those calls, and `likely made` counts as a make. `misses_called_made` is the number to watch.
- **shot_type:** accuracy scores the five types exactly (`layup or dunk` counts for either). `shot_vs_rim` scores only the coarse split: rim finishes (layup, dunk, tip) against shots (jump shot, floater). Keep labeling the fine type; the coarse split is what is worth reading until each type has enough examples.
- **distance_ft:** mean and median absolute error, and the bias (positive means Ballform measures too long), on shots where both a label and a measurement exist.

### comparing two runs

`--compare <report.json>` pairs this run's shots with an earlier report of the same labels: labeled shots by job and label time, false shots by job and predicted release time (one to one, closest first, within `--tolerance`). For each metric it prints the gains (shots right in this run and not in the other; for false shots, ones gone), the losses, both totals, and the exact two-sided McNemar p value: how often a split of the changed shots at least this uneven would happen if each change were as likely to help as to hurt. Shots that did not change do not count, so the test sees much smaller effects than the intervals do: 6 gains and no losses is p = 0.03, though recall moves by only 6 shots in 428. The metrics are `found` (recall), `outcome_right_found_in_both` (make/miss right, on shots both runs found), `found_and_called_right`, `fine_type_right_found_in_both` and `false_shots`. Shots from one game are not independent, so read a p value near 0.05 as a hint rather than proof. The result is saved in the report under `paired`.

`python -m app.evaluation --compare-reports before.json after.json` compares two saved reports the same way, scoring nothing. Reports list every clip they scored; older ones show only clips with a shot row, so a false shot in a clip missing from either report is left out of the comparison, and the output says how many were.

### holdouts

Score holdouts with `--summary-only`. It prints only the summary, the clips that failed and why, and the paired result when `--compare` is given, and writes a report without the per-shot and per-game sections, so there are no holdout shots to read or tune against. `--compare` needs the per-shot rows of the other run, so pair a holdout run with a full report kept from an earlier run, such as `holdout2-2026-10-16.json`, without reading its shots; only counts are printed.

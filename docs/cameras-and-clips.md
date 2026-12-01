# cameras and clips

## clip tips

For form work, keep the shooting arm, ball, feet, rim, and net visible, with the shooter the tallest person in the frame and room above the head for the ball's arc. A side view is best for release and arc; a rear-oblique view is better for alignment. 60 fps and 1080p are a good target. A phone three to six feet high is usually enough. Do not digitally zoom halfway through the possession.

For game footage, short continuous half-court possessions are the sweet spot. NBA skycam and elevated pickup clips are supported, but replays, cuts, graphics, extreme zooms, and a rim that disappears behind the broadcast edit are still hard problems. A five-on-five clip is fine even when the UI says 1-on-1; the analyzer still tries to identify the ball carrier and the primary contesting defender.

Moving-broadcast game footage needs no court marking. The basketball detector labels players, referees and everyone else, and each detected player or referee box can vouch for only one pose. A spectator or duplicate pose overlapping a real player therefore cannot pass as a player. A playing-area polygon is optional and only offered for fixed cameras (elevated or courtside). If you draw one, keep it convex and cover the playable area, not the benches. A foot within about a body width of the edge still counts, so a player standing on the line is kept. Moving-camera analyses ignore a polygon: it is fixed in image coordinates, so it cannot follow a pan, and on test clips it cut a player standing on the sideline in roughly 10% of player detections. People standing just off the court can still pass as players when the detector calls them players, for example a bench player in warmups on the baseline.

## camera choices

There are three camera profiles. `Stationary courtside` is the default.

`Stationary courtside` is the cleanest choice when you want make/miss.

The rim no longer needs marking. In game mode, the basketball detector's rim class finds a snug box around the hoop ring on every frame, whatever the camera profile. The frames are linked into one hoop per camera segment, one-off false detections are dropped, and jitter is smoothed with a local line fit. It restarts after camera cuts. On four test clips it found the rim on every game frame. It called all four shots made, which close-ups of the ball passing through the net confirm; three of them previously had no outcome at all. Form mode reads the rim the same way, from the same detector on every frame, and uses a hoop only when the ball is seen falling at it (within a rim width above or below the ring): the detector also boxes hoop-like things nobody shoots at, such as a floodlight bar behind an outdoor court. Without such a hoop there is no rim and outcomes stay unknown until one is marked. Dragging a box in the preview still overrides the detection: it is fixed on stationary cameras and tracked from that frame on a moving one. Reports say whether the rim was `detected` or `marked` under `diagnostics.rim_source`. With several hoops in view, a moving camera uses the one detected more strongly. A fixed camera uses the one the ball drops onto or is lifted to, so a gym's neighbouring hoops are skipped; if no shot reaches any hoop, it falls back to the strongest. When a fixed camera's full frames show no steady rim (a small hoop at the edge of a 720p frame, an outdoor gooseneck hoop), zoomed tiles of six sampled frames are searched instead (`diagnostics.rim_tile_search`). Mark the rim if the wrong hoop is chosen. Form mode was checked on 15 public single-shooter clips; what it found and missed is in [form-validation.md](form-validation.md).

Both fixed profiles (courtside and elevated) also look at the footage at its own resolution. The basketball detector reads a 640×640 image, so a full 1080p frame reaches it shrunk 3× and each side crop 1.7×. A fixed camera says where to look closer: its hoops stay where they were first seen, and the ball is near where the tracker last had it. So two 640-pixel squares are cut from the source frame, unscaled, and detected in one batched call (`app/native_crops.py`): one around the hoop nearest the ball, on frames where the full frame shows no confident ball or did not box that hoop, and one around the ball's predicted position, on frames with no confident full-frame ball while the tracker held one in the last 0.3 s. A hoop counts once the detector has boxed it three times, or the tile search found it. A ball found only in these crops below 0.65 confidence can continue a track but not start one, since a head or a net fills more of a crop than of a frame. A moving camera gets none of this. Reports count the crops under `diagnostics.native_crops`.

A fixed camera also skips a still false ball by default: the static ball filter (`app/ball_select.py`), which is the default on a moving camera as well since the broadcast rerun of 2026-11-27 (`docs/game-mode.md`, measured accuracy). On one test video a spare ball lying beside the court was boxed at 0.8 on every frame, so no crop searched for the ball in play and 9 of that video's 11 shots were missed; with the filter 2 are. `BALLFORM_STATIC_BALL_FILTER=0` turns the filter off for every profile.

Measured on the 45 fixed-camera dev clips (`eval/fixed.csv`, five videos, 44 shots, 9,456 analyzed frames) against commit `62f9ae0`, 2026-11-27:

| | before | native crops | native crops + static filter (the default) |
|---|---|---|---|
| shots found | 31 of 44 | 32 | 39 |
| found and outcome right | 24 | 25 | 32 |
| false shots | 4 | 3 | 3 |
| make/miss called, right | 26, 24 | 27, 25 | 34, 32 |
| misses called made | 1 | 2 | 2 |
| frames with a ball, four videos without the spare ball | 67.6% | 72.4% | 72.3% |
| frames with a detector rim box | 55.4% | 58.7% | 58.7% |
| frames with a scoring rim | 81.0% | 83.6% | 83.6% |
| detector calls per frame | 2.06 | 2.75 | 2.95 |
| seconds per clip, ten clips, shared machine | 45.2 | 58.1 (1.29x) | 60.6 (1.34x) |

Paired, no shot was lost and none changed for the worse; the eight found are seven on the spare-ball video (the filter) and one on the 720p wall camera (the crops), which was then called made though it missed. The crops recovered 15% of the frames that had no ball (4% on the 720p wall camera, 18–26% on the other videos), fewer than the 27–38% (12% on the wall camera) that a crop around the ball's interpolated position finds in gaps of up to 0.5 s: in the frame loop the prediction is not always right, and 38% of the frames still without a ball come after the tracker lost it for more than 0.3 s, when no ball crop is cut. Upsampled crops (480 or 320 source pixels) found no more than the unscaled one. The outdoor gooseneck hoop and the hoops at the edge of the 720p frame are still not boxed by the detector at source resolution (a rim box on 6% and 4% of those frames). These clips have been tuned on and behave like about seven independent samples, and the filter's gain on them comes from one video.

The blind fixed-camera set (`eval/fixed-holdout.csv` as it stood on 2026-11-27: 52 clips, 48 shots), scored once per version, summary only, nothing tuned on it:

| | before | native crops | native crops + static filter (the default) |
|---|---|---|---|
| shots found | 12 of 48 (25%) | 15 (31%) | 19 (40%) |
| found and outcome right | 5 | 7 | 8 |
| false shots | 0 | 0 | 0 |
| make/miss called, right | 6, 5 | 9, 7 | 10, 8 |
| misses called made | 1 | 2 | 2 |

So both parts carry over to unseen footage (three shots from the crops, four more from the filter), and unseen fixed-camera footage is far harder than the dev clips suggest: 40% of shots found against 89%. The intervals are wide (19 of 48 is 27–54%), and with summaries only the changes cannot be paired shot by shot.

### a detector for fixed cameras

Game mode on the `courtside` and `elevated` profiles runs `models/basketball-rfdetr-fixed.onnx` in place of the shipped `models/basketball-rfdetr.onnx`, for every detector session of the job: the full frame, the side crops, the source-resolution crops, the hoop search and the prefetch session. The `moving` profile always runs the shipped detector, and so do form mode and the free-throw match, which were not scored with the other one. `BALLFORM_FIXED_BALL_MODEL=0` turns the choice off; `BALLFORM_BALL_MODEL=<path>` still names one file for every job and wins over both. Neither then downloads anything.

The file is the second retrained RF-DETR-M (`docs/detector-finetune.md`, version 2), an export in the shipped input and output schema. Its weights are published (Apache-2.0, see `NOTICE.md`) at <https://github.com/ishaanzee/ballform/releases/download/detector-fixed-v2/basketball-rfdetr-fixed-v2.onnx> (121 MB, SHA-256 `573898cd1f621c82a37c0362f8f0ac7cab316f80a83b9446410e56022de7b60a`; pinned as `FIXED_MODEL_URL` and `FIXED_MODEL_SHA256` in `app/basketball.py`).

The first courtside or elevated game job downloads the file when `models/` has none, and keeps it only if its hash is the pinned one. Nothing is downloaded when the server starts or preloads its models, or by a `moving`, form or free-throw-match job. If the download fails (offline, a stalled transfer, a file that is not the pinned one), the job still runs, on the shipped detector, and `vision.fixed_ball_model_fallback` in its result says why; the next such job tries again. A file already at that path is used as it is, whatever its hash, and is never replaced: that is how a newer retrain is dropped in. `vision.fixed_ball_model` says which a job ran, `published` (the pinned download) or `local` (any other file); it is null when the job ran another detector. A local file is not checked before it is loaded, so a damaged one fails the job; delete it to get the published one back. `models/` is not in git. Sessions are kept per file, so a server that sees both kinds of footage holds both detectors; the fixed one is loaded by the first fixed-camera game job, not at startup, in the analysis process or in the server with `BALLFORM_ANALYSIS_PROCESS=0`. Each result names the detector it ran under `vision.ball_model`, with the first 12 hex digits of the file's SHA-256 under `vision.ball_model_sha256`.

Why per profile. The blind fixed-camera set (`eval/fixed-holdout.csv`, 156 clips, 155 shots, 13 videos), each detector scored once, summary only (shipped on 2026-11-29, version 2 on 2026-11-30):

| 155 shots | shipped | version 2 |
|---|---|---|
| shots found | 60 | 69 |
| found and outcome right | 18 | 44 |
| false shots | 13 | 5 |
| make/miss right, of those called | 18 of 24 | 44 of 48 |
| shot type right | 28 of 52 | 37 of 61 |

On the broadcast dev set (`eval/labels.csv`, 484 shots) the same file is behind the shipped detector: shots found 430 → 413, found and called right 414 → 379, false shots 40 → 53. So it is never used for `moving`. With summaries only, the fixed-camera changes cannot be paired shot by shot, and each side is a single run.

`Pickup / elevated wide view` is for a fixed, wide, elevated camera. It tracks players and the ball, and reports make/miss when the rim is detected or marked.

`Moving broadcast + tracked rim` is the profile for NBA and other broadcast footage, meaning a continuous pan or moderate zoom. The detected rim follows the hoop through pans, zooms and cuts. It can score the rim crossing, use net motion as supporting evidence, and place the green make pulse over the moving hoop. If you mark the rim instead, a local CSRT tracker follows your box forward and backward from that frame; a hard cut, a lost track or an implausible jump then ends outcome scoring rather than producing a confident-looking lie.

The make classifier wants a visible downward crossing through the rim. If the ball vanishes at the hoop, it can call a **likely make** only when the descending path projects through the rim and localized net motion arrives afterward. Net movement by itself never turns an airball into a make. Green animation means the analyzer found a verified or likely make; it is not a broadcast replay graphic.


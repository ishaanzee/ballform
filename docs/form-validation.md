# form mode on single-shooter phone footage

Form mode and the free-throw player match were run on 15 clips of one shooter filmed by a phone or a tripod camera, hand-labeled first. **The clips are public YouTube uploads standing in for customer footage**; none is the owner's own. The fixes described here were developed on these same clips, so the "after" numbers are in-sample: expect less on new footage until a second, untouched set is scored.

Measured 2026-11-27 on the code of the commit that adds this file (parent `62f9ae0`). "Before" is `62f9ae0`.

## clips

Nine videos, 15 clips of 9 to 30 s, 67 shots. Each was cut without re-timing; black bars were cropped off two.

| clip | source id | shooter | place | camera | fps, size | shots | notes |
|---|---|---|---|---|---|---|---|
| U3A_a, U3A_b | `U3AEgYZL2mk` | adult, right | outdoor court | side-on, shooting-arm side | 30, 1280×720 | 9, 7 | free throws; the ball's arc leaves the top of the frame |
| 4Zu_a | `4ZuL8j_uMgk` | adult, right | gym | side-on, off-hand side | 30, 960×540 | 1 | free throw demonstration, ball held overhead for 5 s; hoop out of frame |
| 4Zu_b | same | same | gym | 45° from the front | 30, 960×540 | 1 | same; follow-through held for 4 s |
| HAz_a, HAz_b | `HAzHwo-yfS4` | high school (16), right | gym | 45° from behind, handheld | 30, 1280×720 | 3, 4 | free throws; a rebounder under the basket and other people in view |
| qU4_a, qU4_b | `qU4kxIw9SP8` | adult, left | gym | side-on, shooting-arm side | 30, 1920×1080 | 3, 4 | free throws; dark striped ball; ball held at the set point for over a second |
| tqx_a | `tqxXJhxF_rk` | adult, right | gym | side-on, wide (shooter a quarter of the frame's height) | 30, 1920×1080 | 4 | jump shots |
| 73m_a, 73m_b | `73-mJTBVo28` | adult, right | outdoor court | from behind | 60, 1280×720 | 4, 6 | form shots close to the hoop |
| FSa_a, FSa_b | `FSatGmadDZ4` | adult, right | outdoor pavilion | side-on, shooting-arm side | 60, 1920×1080 | 5, 5 | set shots; the hoop shot at is out of frame, another backboard is in it |
| 0v7_a | `0v7O_lIYd7o` | youth, right | gym | 45° from the front, elevated and wide | 30, 1280×720 | 4 | free-throw contest; a rebounder and two adults nearer the camera |
| uuI_a | `uuIrsGH9WtU` | youth, right | gym | 45° from behind, portrait | 30, 408×720 | 7 | catch and shoot from a shooting machine, its net around the hoop |

What the set lacks: only one left-hander and one off-hand-side view (a single shot), two youth videos (neither side-on), one handheld clip, no driveway, no clip longer than 30 s. Free throws filmed side-on come from three videos (U3A, qU4, 4Zu), and 4Zu is one shot.

## method

Each clip was labeled from contact sheets of its frames before Ballform saw it: every shot's release (the frame the ball leaves the fingertips, about ±0.04 s), make, miss or unclear, and the shooting hand. Of 67 shots, 37 are made, 5 missed and 25 unclear (the hoop out of frame, hidden by a shooting machine's net, or the clip ending first).

Each clip then went through the HTTP API as the page sends it (`POST /api/jobs`, `mode=form`, `camera=courtside`, the labeled hand, no rim), and the free-throw clips through `mode=form_match`. A shot is found when a reported release is within 0.5 s of a labeled one. For "marked rim", a rim box was dragged by hand on the ten clips whose hoop is in frame, and the saved measurements of the same run were scored against it with net motion measured around that box, as the frame loop does; this is the same code path without a second inference pass. Scoring changes made after a run were applied by replaying that run's saved measurements (`BALLFORM_SAVE_SCORING_INPUTS`), which reproduced the server's own result exactly where both existed. After the last change four jobs went through the API again on the committed code (HAz_a and qU4_b in form mode, qU4_b in the match, tqx_a with a marked rim) and gave the replayed results shot for shot.

## form mode: before and after

| clip | shots found (false shots) before | after | median release error after, s | make/miss, automatic rim, after: right / wrong / not called | marked rim, after |
|---|---|---|---|---|---|
| U3A_a | 8/9 (0) | 9/9 (0) | 0.01 | 0 / 0 / 9 | 8 / 1 / 0 |
| U3A_b | 6/7 (0) | 7/7 (0) | 0.03 | 0 / 0 / 6 | 1 / 0 / 5 |
| 4Zu_a | 0/1 (0) | 1/1 (0) | 0.09 | hoop out of frame | |
| 4Zu_b | 0/1 (0) | 1/1 (0) | 0.28 | hoop out of frame | |
| HAz_a | 0/3 (0) | 3/3 (0) | 0.03 | 3 / 0 / 0 | 1 / 0 / 2 |
| HAz_b | 0/4 (0) | 4/4 (0) | 0.03 | 3 / 0 / 1 | 0 / 0 / 4 |
| qU4_a | 0/3 (0) | 3/3 (0) | 0.06 | 0 / 0 / 3 | 0 / 0 / 3 |
| qU4_b | 0/4 (0) | 3/4 (0) | 0.02 | 0 / 0 / 3 | 0 / 0 / 3 |
| tqx_a | 0/4 (0) | 4/4 (0) | 0.04 | 3 / 0 / 0 | 3 / 0 / 0 |
| 73m_a | 0/4 (1) | 4/4 (0) | 0.06 | 3 / 1 / 0 | 4 / 0 / 0 |
| 73m_b | 1/6 (2) | 5/6 (0) | 0.03 | 0 / 0 / 5 | 4 / 0 / 1 |
| FSa_a | 0/5 (0) | 5/5 (0) | 0.07 | hoop out of frame | |
| FSa_b | 0/5 (0) | 5/5 (0) | 0.06 | hoop out of frame | |
| 0v7_a | 0/4 (1) | 1/4 (0) | 0.01 | outcomes unclear | |
| uuI_a | 0/7 (0) | 5/7 (0) | 0.02 | outcomes unclear | |

| | before | after |
|---|---|---|
| shots found | 15 of 67 | 60 of 67 |
| false shots | 4 | 0 |
| release error, median / worst | 0.06 s / 0.08 s (15 shots, all late) | 0.03 s / 0.28 s (60 shots) |
| release within 0.1 s | 15 of 15 | 55 of 60 |
| found shots with elbow and upper-arm angles | 14 | 48 |
| found shots with a launch angle | 15 (about 10° low) | 42 |
| make/miss, automatic rim (found shots with a labeled outcome) | 0 right, 0 wrong, 14 not called | 12 right, 1 wrong, 27 not called |
| make/miss, marked rim (ten clips) | 9 right, 0 wrong, 5 not called | 21 right, 1 wrong, 18 not called |
| misses called made | 0 | 0 |
| makes called missed | 0 | 1 automatic, 1 marked |

Only five labeled shots are misses, so "no miss called made" says little. Before, form mode found a shot on two of the nine videos; on the others it reported nothing at all.

Game mode is unchanged: `ballform-eval --replay` on the dev set (`labels.csv`, 344 clips, 477 shots) and the fixed-camera set (`fixed.csv`, 45 clips) wrote byte-identical reports with the old and the new code. The holdout sets were not touched.

## are the angles right?

Checked by hand on release frames, measuring joint positions on an enlarged frame with a coordinate grid:

- **Launch angle.** U3A, first free throw: about 45° from the ball's positions over the first two frames of flight. Reported 31.4° before, 47.4° after. Across U3A's 16 free throws it reads 42–51° after (27–35° before); the usual figure for a free throw is around 50°.
- **Elbow angle and upper-arm elevation at release.** qU4_a, second free throw (1080p, shooter 40% of the frame's height): 157° and 29° by hand, 155° and 23° reported. U3A_a, first free throw (720p, shooter a third of the frame's height): 169° and 59° by hand, 143° and 39° reported. The pose model lags a fast arm in a small, blurred image, and the elbow opens about 13° per frame at 30 fps, so one frame of release timing moves the number by that much. Treat elbow angle at release as good to about 10° on a large, sharp shooter and 20–25° low on a small one; the follow-through extension (the straightest the arm gets, 164–172° on U3A) is steadier.
- From behind (73m, HAz) the image-plane arm angles do not describe the arm: HAz reads 92–134° at release for an arm that is nearly straight. They are only comparable between shots of the same clip.

## free-throw player match

Seven clips, 32 free throws (FSa's set shots included; HAz and 4Zu are not the side-on single-shooter clip the match asks for, and were run to see what happens).

| clip | free throws found before | after | release error after, s | closest players after (similarity) | rep-to-rep spread after: set elbow / release elbow / knee bend / lean |
|---|---|---|---|---|---|
| U3A_a | 9/9 | 9/9 | 0.00 to 0.05 | Sengun 60, Brunson 36, Sabonis 23 | 1.4° / 4.5° / 4.2° / 1.1° |
| U3A_b | 7/7 | 7/7 | −0.03 to 0.03 | Sengun 58, Brunson 36, Sabonis 22 | 3.1° / 3.4° / 2.1° / 1.2° |
| qU4_a | 3/3 | 3/3 | 0.01 to 0.07 | Sengun 13, Sabonis 7, Brunson 6 | 1.0° / 4.3° / 1.3° / 0.3° |
| qU4_b | 3/4 | 4/4 | 0.00 to 0.06 | Sengun 9, Sabonis 5, Brunson 4 | 0.6° / 12.0° / 1.9° / 1.2° |
| FSa_a | 5/5 | 5/5 | 0.00 to 0.06 | Sabonis 62, Brunson 24, Sengun 24 | 0.8° / 2.7° / 3.1° / 1.0° |
| HAz_a | 0/3 | 3/3 | 0.02 to 0.09 | Sengun 70, Brunson 50, Sabonis 43 | 6.7° / 5.0° / 1.7° / 0.5° |
| 4Zu_a | 0/1 | 0/1 | | | |

Free throws found: 27 of 32 before, 31 of 32 after; no false ones either time. Release error after: median 0.03 s, worst 0.09 s. "After" was computed with the committed code from the poses each job saved.

- **Stable across reps.** The spread between one shooter's free throws is about what the templates' players have between their own (8.0° set elbow, 3.6° release elbow, 4.1° knee bend, 1.2° lean). Release elbow is the noisiest: 2.7–5.0°, and 12° on qU4_b.
- **Stable across clips.** The two clips of each shooter give the same three players in the same order, with similarities within 4 points.
- **Every clip was filmed from the shooting-hand side**, where only 4 of 27 players have templates, so "closest player" was a choice among four. The match says so in its notes.
- **HAz is 45° from behind and gets no warning**: its shoulder width measures 0.348 torso lengths, just under the 0.35 that triggers "not a side view", and it scores the highest similarity of all (70). That number reflects the camera angle, not the shooter. Before, the match measured nobody on this clip, because the pose followed the rebounder.
- qU4 holds the ball at the set point for over a second. Without the held-set-point change (item 8 below) the same poses gave 2 of 3 and 2 of 4 there.
- 4Zu_a, the one off-hand-side clip, is not found: a demonstration with the ball held overhead for 5 s.

## job time

Measured through the API on a shared machine (Apple silicon, load average 7–17 on 12 cores, GPU in use by other jobs), so these are upper bounds, not what an idle Mac does:

| | before | after |
|---|---|---|
| form mode, 30 s clip (900 analyzed frames) | 93–110 s | 121–171 s, median 155 s (115–131 s on three later jobs at load 9) |
| wall time per second of video | 3.5× | 5.3× |
| free-throw match, 30 s clip | 162–216 s | 174–189 s |
| upload (local file) / report page and video download | 0.03 s / 0.1–0.2 s | same |

The added time is the basketball detector on every frame: 205 ms per frame while the GPU was shared, against 28.5 ms measured on an idle one in [performance.md](performance.md), which would add about 26 s to a 30 s clip instead of the 55 s seen here. At the measured rate a 5-minute session takes about 26 minutes of analysis; the person's time to pick the hand, start the job, watch the review video and send the report is not included and was not measured.

Since 2026-11-28 the detector no longer adds its time to the pose model's: it reads ahead on its own threads ([performance.md](performance.md), "form mode and the player match"). On an idle machine the 30 s form job measured 42.1 s before that change; the change was timed as before-and-after pairs on a shared machine, which was nearly idle for two of them:

| | before | after |
|---|---|---|
| form mode, 03N_a, 30 s, machine nearly idle | 42.5 s | 26.4 s (29.6 s with one detector session) |
| form mode, FSa_a, 30 s, machine nearly idle | 48.0 s | 29.2 s (32.2 s with one detector session) |
| form mode, 8 s cuts of four clips, 13 pairs, CPU loaded | | 1.53x as fast (1.22 to 1.62) |
| the same form job run a second time on the clip (detections reused), 9 pairs | | 2.8x as fast as before |
| free-throw match, 8 s cuts, 4 pairs, CPU loaded | | 1.26x as fast (0.98 to 1.37) |

## speed changes of 2026-11-28: checked against these clips

The same 15 clips and labels, scored the same way, so everything here is in-sample too. The code before the speed work was run again first: it reproduces the tables above shot for shot (60 of 67 found, no false shot, release error 0.03 s median and 0.28 s worst, 55 within 0.1 s, 48 with arm angles, 42 with a launch angle, make/miss 12 right, 1 wrong, 27 not called), and each shot's release, outcome and angles are equal to the saved runs of the validation work.

**The changes that are on by default change nothing.** Overlapping the detector with the pose model, decoding on a third thread, the faster running median and reading a clip's detections back for a second job leave the frame loop's measurements (ball, poses, rims, net flow on every frame) bit for bit the same, and so every shot, release time, outcome and angle. Checked by comparing those measurements between the code before and after: with the detector running live on the whole of 03N_a, FSa_a, U3A_a, qU4_b and on the first 8 s of 03N_a, FSa_a, U3A_a, qU4_b (overlap, two sessions and the reused second job), and with the detector's objects replayed from the old code's run on 15 of the 15 labeled clips (0v7_a, 4Zu_a, 4Zu_b, 73m_a, 73m_b, FSa_a, FSa_b, HAz_a, HAz_b, U3A_a, U3A_b, qU4_a, qU4_b, tqx_a, uuI_a). The detector itself gives the same objects from run to run and from either session (120 frames).

**The player match** with the new code gives the table above: on the 6 rerun (U3A_a, U3A_b, 4Zu_a, qU4_a, qU4_b, FSa_a; HAz_a was not) the free throws found, their release times, the three closest players and their similarities are those of the table (U3A_a 9/9, Sengun 60 Brunson 36 Sabonis 23; U3A_b 7/7, Sengun 58 Brunson 36 Sabonis 22; qU4_a 3/3, Sengun 13 Sabonis 7 Brunson 6; qU4_b 4/4, Sengun 9 Sabonis 5 Brunson 4; FSa_a 5/5, Sabonis 62 Brunson 24 Sengun 24). The frame loop's measurements in match mode were compared directly on the first 8 s of FSa_a, HAz_a, U3A_a, qU4_b: identical.

**Levers that trade accuracy**, each run on the clips with the detector's objects held fixed (they leave the detector itself alone) and compared with the unchanged code shot by shot:

| lever | detector frames skipped | shots found (of those the unchanged code finds) | shots added | make/miss calls changed | release moved (shots; largest) | elbow angle at release moved (shots; 90th percentile; largest) | upper-arm elevation moved | launch angle moved |
|---|---|---|---|---|---|---|---|---|
| detector on every second frame while arms and ball are down (the option), 15 clips | 9% | 59 of 60 | 0 | 0 | 4 of 59; 0.04 s | 14 of 47; 2.7°; 11.9° | 14 of 47; 1.5°; 12.1° | 2 of 41; 0.0°; 1.7° |
| the same, also while no ball is seen, 11 clips | 19% | 42 of 44 | 2 | 0 | 7 of 42; 0.05 s | 17 of 34; 11.7°; 48.7° | 17 of 34; 9.7°; 28.3° | 4 of 37; 0.0°; 1.7° |
| detector on every second frame throughout, 11 clips | 50% | 42 of 44 | 1 | 5 | 28 of 42; 0.19 s | 33 of 33; 46.6°; 75.1° | 33 of 33; 18.8°; 39.6° | 28 of 34; 2.1°; 79.9° |
| 15 analyzed frames a second (detector and pose), 15 clips | half of all frames | 58 of 60 | 5 (3 false) | 0 | 47 of 58; 0.16 s | 46 of 46; 29.2°; 53.1° | 46 of 46; 12.4°; 28.0° | 36 of 40; 2.0°; 55.3° |

Only the first is in the code, as `BALLFORM_FORM_IDLE_STRIDE=2`, off by default. The idle rule has two constants (both arms and the ball below the shoulders, for half a second); they were set before these runs and left as set, but these are the clips the rule was first tried on, along with the two looser versions in the table.

Why even the mildest one moves angles: the pose model is shown a crop around the shooter that is kept until the shooter leaves it, and it follows the person from frame to frame. When the detector skips a frame the crop can change one frame later than it did, and from then on every landmark sits a few pixels elsewhere (2 to 4 px at the median on a 720p clip, 15 px at the 95th percentile). The elbow opens about 13° a frame through the release, so a release that moves by one frame, or a wrist that moves by a few pixels, moves the elbow angle by degrees. The same sensitivity is why elbow angle at release is only good to about 10° in the first place.

The idle option shot by shot, on all 15 clips: every shot not listed has the same release, outcome and angles as before; 1 shot was lost, none added and no make/miss call changed. Angles in degrees, at release unless named otherwise.

- 4Zu_a, shot released at 12.01 s: release -0.01s
- 4Zu_b, shot released at 4.83 s: elbow -1.8, upper arm +2.0, set-point elbow -7.6, follow-through extension +0.5
- HAz_a, shot released at 4.20 s: elbow -2.2, upper arm -1.4, set-point elbow -0.6, follow-through extension -0.5
- HAz_a, shot released at 15.65 s: elbow +1.3, upper arm +1.4, set-point elbow -3.4, follow-through extension -1.9
- HAz_a, shot released at 24.69 s: release +0.03s, launch -1.0, elbow -10.1, upper arm -2.4, set-point elbow +6.1, follow-through extension +0.7
- HAz_b, shot released at 5.77 s: elbow +1.8, upper arm +1.2, set-point elbow -5.4, follow-through extension +0.5
- HAz_b, shot released at 13.55 s: elbow +0.6, upper arm -1.5, set-point elbow +3.8, follow-through extension +0.5
- HAz_b, shot released at 21.12 s: elbow +4.5, upper arm +5.4, set-point elbow -2.3, follow-through extension +1.3
- HAz_b, shot released at 28.46 s: release +0.04s, launch -1.7, elbow +11.9, upper arm +12.1, set-point elbow +0.1, follow-through extension -2.2
- qU4_a, shot released at 22.39 s: elbow +1.4, upper arm +0.7, set-point elbow -1.6, follow-through extension -2.2
- tqx_a, shot released at 20.03 s: elbow +8.0, upper arm +3.4, set-point elbow +2.4, follow-through extension -0.3
- tqx_a, shot released at 27.86 s: elbow -2.2, upper arm -1.0, set-point elbow -1.2, follow-through extension -1.3
- 73m_a, shot released at 23.50 s: elbow -9.2, upper arm +1.2, set-point elbow -9.2, follow-through extension +4.5
- FSa_b, shot released at 19.66 s: elbow -0.2, upper arm +0.5, set-point elbow +0.6, follow-through extension -0.2
- FSa_b, shot released at 24.89 s: release -0.02s, elbow +2.7, upper arm -0.5, set-point elbow +0.3, follow-through extension +1.0
- 0v7_a, shot released at 26.19 s: not found with the option

## what was wrong, and what changed

Each was found on these clips and is covered by a test.

1. **No ball, no shot** (`app/analyzer.py`, form frame loop). Form mode followed the ball with a generic COCO sports-ball class. It saw 3 balls in 840 frames of qU4 (dark ball), none in flight on HAz, tqx or 4Zu, and lost the ball at the net on U3A. With no arc there was no shot and no arm measurement. Form mode now reads the ball from the basketball detector game mode uses (2 to over 100 times as many detections: U3A 352 to 771, qU4 3 to 383), and a shot the ball track still misses is taken from the shooting arm alone (`add_pose_reps`, using the player match's rep finder): arm angles, no launch angle, no outcome.
2. **The wrong person** (`_lead_player`, `_pose_window`). The pose model reads one person, the first it finds. On HAz it followed the rebounder under the basket for the whole clip. The pose model is now shown the frame around the tallest player the basketball detector boxes. (Reading several poses and keeping the largest was tried first and dropped: the pose model invented a "person" on a backboard, larger than the shooter.)
3. **Arc above the frame** (`left_through_top`, `returns_from_top`). A phone framed on shooter and hoop cuts off the top of the arc. A ball out of the top for over 0.35 s lost the shot (one on each U3A clip); now the arc carries on across the hole when the ball comes back where its sideways speed puts it, and a ball that never comes back (FSa, hoop out of frame) is still a shot.
4. **Launch angle about 10° low** (`_trajectory_release_angle`). A straight line through the ball's first 0.3 s gives the mean climb, which gravity has already slowed. The fit now includes the fall and takes the slope at the release.
5. **A floodlight as the rim** (`track_detected_rims`, `needs_ball`). On U3A the only "hoop" the detector found was a floodlight bar; the real hoop, side-on against a grey building, is never detected. Form mode now uses a hoop only when the ball is seen falling at it, so U3A has no automatic rim rather than a wrong one. (Scoring against the lamp called all nine makes missed in one intermediate run.)
6. **Release early once the held ball is tracked** (`find_release`). Following the ball in the hands exposed a contact test that ended as the ball rolled up the fingers, 0.09–0.16 s early. The ball is now in the hand while its centre is within the hand's reach of the wrist (2.6 ball radii). Where no hand is seen on the ball (from behind), the release is where the ball climbs fastest, not the start of the track.
7. **Arcs that are not shots** (`_thrown_by_shooter`, flight check in `analyze_shots`). A better ball track also shows dribbles, the rebounder's pass back, bounces off the rim and floor, the ball dipping at the set point, and an empty net boxed as a ball. An arc is kept when the arm shows a shot there, or when it could be one: it rises at least 0.55 torso lengths, starts no lower than the shoulders, is going up, and where the arm is visible the hand is on it at or above the shoulder.
8. **Ball held at the set point** (`app/form_signature.py`, `_reps`). The rep finder looked for the push only in the first 0.6 s after the wrist rose above the nose; qU4 holds the ball there for over a second. It now also takes the first push later in the raise. This changes the player match too (it only adds free throws where none was found in that raise). Form mode also relaxes the rep finder's "pose jump" bound from 0.08 s to a frame and a half: real pushes at 30 fps measured 0.06–0.07 s.

## what still fails

- **Make/miss is mostly not called.** With the automatic rim, 27 of 40 are left unknown: the side-on hoop is not detected at all on U3A and qU4 (no rim), and on 73m_b the hoop is boxed on one frame only. Marking the rim helps where the camera is fixed (U3A_a 8 of 9, 73m 8 of 9) but not on a handheld clip (HAz, a fixed box against a moving hoop: 1 of 7) and not where the ball is lost in flight (qU4, none).
- **Two makes called missed.** 73m_a (from behind, automatic rim): a make read as crossing inside the rim and coming back up. U3A_a (marked rim): the ball hung in a net that swung beyond the rim's edge and was read as falling beside the net. Both come from the shared outcome rules, which were left alone.
- **Shooter not the tallest person** (0v7, 3 of 4 missed): adults nearer the camera are measured instead of the child.
- **Seven shots missed**: 0v7 (3), uuI (2, a catch-and-shoot from behind with the arm hidden and the ball lost against the machine's net), qU4_b (1, neither ball nor arm), 73m_b (1).
- **Release 0.28 s late on 4Zu_b** (front view) and 0.11–0.16 s late on four others, all five timed from the arm rather than from hand and ball. Of the 60 found shots, 30 are timed from the hand leaving the ball, 25 from the arm (18 of them with no ball arc at all) and 5 from the ball's fastest climb.
- **Launch angle missing on 18 found shots**: those found from the arm alone.
- A demonstration that holds the ball overhead at the top edge of the frame (4Zu_a) only works because the arm shows the shot; its ball arc is discarded.
- The player match still has the 0.08 s pose-jump bound, set on its templates.

## filming advice these results support

- **One shooter, and the shooter is the tallest person in the frame.** Keep rebounders, parents and the next court's players smaller in the frame than the shooter, or out of it.
- **Tripod or a propped phone, not handheld**, if make/miss matters: a marked rim is a fixed box.
- **Side-on at about the free-throw line extended, the whole body in frame, with headroom**: leave at least a third of the frame above the head so the ball's climb is seen. The top of a high arc may leave the frame.
- **For make/miss, get the hoop in frame and expect to mark it.** A hoop seen side-on was not found automatically on either side-on video that showed one. For form review alone the hoop is not needed.
- **1080p, shooter at least 40% of the frame's height.** Arm angles were within 10° there and 20° or more off on a 720p clip with a smaller shooter. 60 fps was not shown to help or hurt here (the two 60 fps videos are analyzed at 30).
- **An ordinary orange ball**; the dark striped ball was lost in flight on every shot.
- **For the player match, film from the side opposite the shooting hand.** Every public free-throw clip found was filmed from the shooting-hand side, where only 4 of the 27 players have templates.

# detector fine-tune

Everything needed to retrain the ball/rim detector on Ballform's own frames, short of the training run itself (2026-11-27). The second dataset and run are under "version 2". It is item 1 of [accuracy-roadmap.md](accuracy-roadmap.md). The full run was started on this Mac on 2026-11-29 (see "resuming after a restart").

- `scripts/build_detector_dataset.py` builds the dataset (pseudo-labels, contact sheets, review, COCO export).
- `scripts/train_detector.py` trains RF-DETR-M from COCO weights, exports ONNX in the shipped schema and compares old and new models.
- The dataset is in `~/Documents/ballform-detector-data/dataset` (1.3 GB, outside git), with the caches, contact sheets and reviewers' verdicts beside it.

## the schema, and one thing about it

The shipped model takes a 1×3×640×640 normalized image and returns `dets` (1×300×4) and `labels` (1×300×11); the logit index is the Roboflow category id: 0 unused, 1 ball, 2 ball-in-basket, 3 number, 4 player, 5 player-in-possession, 6 player-jump-shot, 7 player-layup-dunk, 8 player-shot-block, 9 referee, 10 rim. The new export has the same names, shapes and order, and loads through `app/basketball.py` on the CPU, Core ML and MLX backends (checked on a smoke-test model: raw outputs agree to 4e-4).

**Ball-in-basket is not a ball box.** In the shipped model's output it boxes the hoop and net with a ball in it: as wide as the rim (median 1.02 rim widths) and 0.55–1.15 rim widths tall, often next to a separate class-1 box on the ball itself. `app/basketball.py` treats both classes as ball candidates, which is how an empty net becomes a "ball" as wide as the hoop. The dataset keeps the two apart: class 1 is always a tight box on the ball.

## what is labeled, and how

Frames come from the dev clips only: `eval/labels.csv` (broadcast), `eval/fixed.csv` and the fixed-camera clips staged for it in `eval/staging/fixed/` (not committed yet, source set `fixed_staged`; `--no-staged` leaves them out). Every clip of the blind sets (`holdout*.csv`, `fixed-holdout.csv`, `eval/staging/holdout4`, `eval/staging/fixed-holdout`) is refused by job id and by game or video; none of their results were read.

| class | label source | rule |
|---|---|---|
| ball (1) | `track` | a detection of 0.6 or more inside a confident moving track (5 such detections, not standing still), found again at 0.5 in a native-resolution 640 crop; the box is the crop's |
| | `interp` | no sure detection in this frame, but the frame lies between two sure detections of one track at most 8 analyzed frames apart, and the native crop at the interpolated spot finds a ball at 0.3 or more near it |
| | `static` | a ball held or dribbled on one spot for a second or more: each such spot was looked at by a reviewer; detected at 0.5 and found again in the crop |
| ball in a net | checked by eye | every ball the rules above put inside a net (356 frames) was shown to a reviewer; 281 were kept |
| ball-in-basket (2) | `basket_checked` | a ball confirmed by eye inside the net, and the shipped detector also fires the class there (its box) |
| rim (10) | `rim_fixed`, `rim_manual` | fixed cameras: every hoop of the nine videos was marked by hand once (far hoops and side baskets included); where the detector re-finds a hoop in a clip, its box is used (`rim_fixed`), else the hand-marked box (`rim_manual`) |
| | `rim_frame` | broadcast: full-view detection at 0.5 and native-crop re-detection at 0.3 must agree |
| number, player and its four roles, referee (3–9) | `distill` | the shipped detector's own boxes at 0.5 (full view and side crops): **left as in the original** |

A frame is only used when the state of every ball candidate in it is known. Frames with a predicted ball that the crop did not confirm, a ball candidate of 0.4 or more that no track explains, an uncertain rim, or a ball at the rim whose basket state is unclear are left out, not exported with a missing label. No ball is ever labeled from a single detection; a lone detection confirmed twice (0.6 full view, 0.6 native crop) was tried and dropped after review (2 of 16 were faces or arms).

**A ball lying unattended is background.** Spare balls on the floor, on a rack or by a wall are not labeled, following the brief (a ball on the floor is one of the still false balls). Most are never detected, so they cannot be labeled completely, and the app wants the ball in play. A ball in a player's hands is labeled however still it is.

The saved eval runs hold no per-frame `ball_candidates` (they predate that field): for clips with a saved run the tracked ball is the timeline; the 45 fixed clips without one got a dense detector pass at about 15 frames a second.

## composition

3,402 frames: 1,950 fixed-camera (57%) and 1,452 broadcast.

| | clips | frames | train | valid | test |
|---|---|---|---|---|---|
| fixed, `fixed.csv` (5 videos) | 44 | 1,165 | 659 | 292 | 214 |
| fixed, staged (4 videos) | 34 | 785 | 591 | 0 | 194 |
| broadcast, `labels.csv` (62 games) | 332 | 1,452 | 1,092 | 146 | 214 |
| all | 410 | 3,402 | 2,342 | 438 | 622 |

Split by game or video, never by frame (seeded draw): 6 fixed videos and 47 games train, 1 video and 6 games validate, 2 videos and 9 games test. Fixed test videos: `RghuA5Af5LI` (courtside, outdoor) and `a-OWa-NFNQ0` (elevated gym); validation: `AXZdluPH6s8`.

| boxes | fixed | broadcast |
|---|---|---|
| ball, `track` | 1,487 | 1,074 |
| ball, `interp` | 449 | 303 |
| ball, `static` | 41 | 75 |
| ball-in-basket | 16 | 12 |
| rim, re-detected | 1,560 | 1,410 |
| rim, hand-marked | 2,148 | n/a |
| player | 16,596 | 12,014 |
| player-in-possession / jump-shot / layup-dunk / shot-block | 115 / 61 / 7 / 7 | 138 / 123 / 59 / 175 |
| referee | 1,350 | 3,531 |
| number | 2,565 | 5,915 |

Frames were picked per clip for release (within 0.2 s of a labeled release on fixed clips: 561 frames), the ball near a rim (906), interpolated balls (576) and the hard negatives, then at random.

| hard negatives (frames) | fixed | broadcast | what it is |
|---|---|---|---|
| `net_fp` | 323 | 396 | the shipped detector fires a ball class on an empty net while the ball is tracked elsewhere |
| `hand_under_net` | 251 | 192 | a wrist or the top of a player box under an empty net (a hand is really there in about 22% of the fixed and 68% of the broadcast ones, see below) |
| `empty_net` | 1,781 | 851 | any rim with the ball at least 2.5 rim widths away (includes the two above) |
| `still_false` | 245 | 7 | a still spot the detector calls a ball: an unattended ball on the floor (205 fixed), a box, bench or folder (40 fixed, 1 broadcast), crowd (4), a scorebug logo (2) |
| rim with no ball anywhere | 0 | 0 | dropped: see below |

No still false ball on a referee or a stanchion turned up among the 122 still spots. Broadcast still-false frames are few because the frame also needs a known ball, and the saved runs hold only the one ball the tracker chose.

## measured label quality

Reviewers (Sonnet sub-agents, four at a time) judged contact sheets: a context panel and a zoom per box. Planted decoys (boxes moved off their object) measured whether they looked: **27 of 27 ball decoys and 11 of 11 rim decoys were rejected.** I checked 43 of their verdicts against my own reading (7 still spots, 12 balls, 12 empty nets, 12 balls in nets) and agreed on all of them, apart from two blurred balls they marked unsure. They are conservative on motion blur: of the 6 ball boxes they rejected, at least 3 look to me like blurred balls in flight. So the ball rates below lean high. Rates are over the sampled boxes still in the final dataset, with 95% Wilson intervals.

| source | checked | wrong | unsure | error rate |
|---|---|---|---|---|
| ball `track`, fixed | 49 | 3 | 1 | 6.1% (2.1–16.5) |
| ball `track`, broadcast | 49 | 0 | 1 | 0% (0–7.3) |
| ball `interp`, fixed | 49 | 1 | 1 | 2.0% (0.4–10.7) |
| ball `interp`, broadcast | 48 | 2 | 6 | 4.2% (1.2–14.0) |
| ball `static`, fixed / broadcast | 9 / 50 | 0 / 0 | 0 | 0% (0–29.9) / 0% (0–7.1) |
| all ball boxes | 254 | 6 | 9 | 2.4% |
| ball-in-basket (every one in the sample: 28 of 28) | 28 | 0 | 2 | 0% (0–12.1) |
| rim re-detected, fixed / broadcast | 39 / 34 | 0 / 0 | 0 | 0% (0–9.0) / 0% (0–10.2) |
| rim hand-marked | 33 | 0 | 5 (faint far hoops) | 0% (0–10.4) |
| player | 50 | 1 | 1 | 2.0%; 6 more span two players |
| player-in-possession / jump-shot | 29 / 28 | 1 / 0 | 0 | 3.4% / 0% |
| player-layup-dunk | 20 | 4 | 0 | 20% (jump shots called layups) |
| player-shot-block | 18 | 6 | 1 | 33% (the shooter, not the blocker) |
| referee | 29 | 6 | 1 | 21% (photographers, staff, a player) |
| number | 26 | 0 | 2 | 0% (0–12.9) |

588 boxes in all. The role, referee and number rows are the shipped detector's own errors, carried over on purpose; nothing in this dataset improves those classes, and the role classes should be expected to stay as noisy as they are.

| hard negatives | checked | a ball was at the net | error rate |
|---|---|---|---|
| `net_fp`, fixed / broadcast | 118 / 60 | 1 / 0 | 0.8% (0.1–4.6) / 0% (0–6.0) |
| `hand_under_net`, fixed / broadcast | 119 / 60 | 0 / 0 | 0% (0–3.1) / 0% (0–6.0) |
| `empty_net`, fixed / broadcast | 59 / 29 | 1 / 0 | 1.7% (0.3–9.0) / 0% (0–11.7) |
| still spots (all 122 looked at) | 122 | n/a | 84 a ball in hand or in play, 10 a ball at rest, 23 not a ball, 5 unclear (left out) |

Whole frames, with the ball and rim boxes drawn, checked for anything missing: **no missing rim in 120 frames** (hoops seen faintly through a mesh curtain are not labeled). A ball in play or in a hand with no box: 0 of 30 broadcast frames, 1 of 30 fixed frames (a bystander holding a second ball), 1 more unsure in each. Unattended balls with no box (the convention above) were seen in 7 of the 30 fixed frames.

What the review changed:

- **Balls in a net: 75 of 356 not confirmed (36 no ball, 39 unsure), frames dropped.** The first round found 22 of 57 ball-in-basket labels on an empty hoop: the shipped detector keeps calling an empty net a ball (class 1, at native resolution too) for many frames after a real ball went through, so a track into the net proves nothing. Every in-net ball is now checked by eye, and ball-in-basket needs that check.
- **Lone confident detections dropped** (2 of 16 wrong).
- **"Rim with no ball anywhere" dropped.** These were frames where the full view, the side crops and a native-resolution sweep of the whole frame found no ball at 0.2. A ball in play was visible in 10 of 60 (12 more unsure): what the detector cannot see, it cannot rule out. Listed in `review/dropped_sources.json`.
- **Unattended balls made background** after they turned out to be labeled in some frames and not in others.

## what is weak or not verified

- **Ball-in-basket has 28 boxes.** The retrained model will probably fire it rarely. That removes the empty-net false balls, and with them most of the `ball_in_basket` evidence the shot code reads. Score a retrained model with `ballform-eval` before swapping it in; if the evidence matters, label makes by hand (the eval notes give the frame of most makes) and add them.
- **Each reviewer verdict is one look by one model.** The decoys show attention, not accuracy on hard cases; the 281 in-net balls kept rest on a single verdict each.
- **Hand-marked far hoops** are 20–30 px wide and marked to about ±3 px; 5 of 33 were too faint for the reviewer to confirm.
- **Fixed footage is nine videos.** Frames from one camera are close to copies of each other; 1,950 frames are worth far fewer.
- **The comparison split is pseudo-labeled by the old model.** Its ball recall there is inflated (a `track` label exists because it fired); `interp` balls and hand-marked rims are the fairer rows. The real test is `ballform-eval` on the blind sets, once, summary only.
- Hard-negative mining for referee and stanchion false balls found none; crowd false balls on broadcast are 4 frames.

## version 2 (2026-11-30)

The first retrain (epoch 10 of the run on the dataset above) scored worse than the shipped detector on the dev set end to end: 400 found and 322 found-and-called-right of 484, against 430 and 414. The diagnosis (`scripts/detector_diagnosis/`) put it down to ball-in-basket no longer firing (28 training boxes), balls at the rim or in the net no longer detected, and shooters losing their player and role boxes at the release. `scripts/build_detector_dataset_v2.py` adds frames for each and exports `~/Documents/ballform-detector-data/dataset-v2`; `dataset` is unchanged. All new frames are broadcast dev clips (`eval/labels.csv`), go through the same `plan()` (blind clips refused) and inherit their game's split.

| added | candidates | used | how |
|---|---|---|---|
| ball-in-basket after a labeled release | 793 frames: up to 3 per shot where the baseline run (`detector-precision/fp32-main`) fired the class at 0.3, the first frames of the firing | 269 | the shipped detector rerun on the frame; every one looked at; label = its box where a ball really is on the rim or in the net (136), plus the tight ball box where the reviewer accepted it (120); 30 have ball-in-basket only (ball hidden in the net or no good tight box); 119 are verified empty nets |
| balls at the net the first retrain lost | 497 frames (`detector-diagnosis/net-balls/frames.json`) | 58 | the same check; 42 tight ball boxes, 43 ball-in-basket boxes, 10 verified empty nets |
| frames around labeled releases | 1,755 frames (about 0.07 s and 0.2 s before and after each release) | 1,263 | the shipped detector's player, role, referee and number boxes at 0.5, ball and rim by the rules above; not reviewed, except the 161 whose ball sat in a net zone (138 confirmed) |
| native 640 crops around hand-marked far hoops | | 300 | train only, 60 frames from each of the five train videos that have such a hoop (at most 60 px wide); the window is off-centre by a seeded jitter and the frame's boxes are cut to it |

**What the eye check found: the shipped detector's ball-in-basket is mostly an empty net.** Of 631 frames where it fired at 0.3 in the first frames after a labeled release, a ball was on the rim or in the net in 178, not in 434, and 19 stayed unclear. Of the 388 "ball at the net" frames of the diagnosis that could be checked, the ball was there in 136 and the tight box was on a ball in 102; 242 of those boxes were on net cords, hands or heads. The class is now labeled only where a ball is; the first frames after a make, when the net still swings, are negatives, as in the first dataset. A detector trained this way fires the class on fewer frames per make than the shipped one, by design; whether the shot code gets enough of it is what the end-to-end score says.

**An empty net is only used when the frame's ball is known:** exactly one ball candidate of 0.5 or more elsewhere, found again at native resolution, and looked at in a second round (129 of 149 accepted). 434 verified empty nets had no such ball and were left out, not exported with a ball missing. Also left out: 56 frames with a ball inside the net where ball-in-basket was silent, 31 with two ball candidates at the hoop, and what the reviewers could not decide (34 after a second look).

**The ball in release frames.** The first dataset's rule holds: every confident moving track that covers the frame must put the ball on a sure detection or between two (1,224 frames). Where the tracks say nothing, the frame is still used if the baseline run's own tracker holds a ball on that very frame at 0.5 and the detector finds it again at 0.5 in the app's views and at 0.5 at native resolution (39 frames, source `release`, tag `release_relaxed`). With no ball established (24), a ball not found again (98) or a second, unexplained candidate (119), the frame is left out. A reviewed sample of the release frames' balls: `release` 33 of 39 right, 3 wrong, 3 unsure; `track` 27 of 30, 1 wrong; `interp` 28 of 30, none wrong.

**Hand-marked hoops.** The two marks of `jzIBSgQpt-Q` were checked on all eight clips: both sat on the ring, one about 5 px left of it, not on the net. They were tightened (`[20,220,52,234]` to `[21,223,51,234]`, `[1213,250,1247,264]` to `[1219,251,1250,265]`; the old file is `review/manual_hoops.v1.json`). The marks of the other eight videos were looked at too and left as they are.

Reviewers were Sonnet sub-agents, four at a time, as before. Round a: 1,181 hoop tiles (context, clean zoom, zoom with the boxes). Planted decoys (the same hoop a second before the release, with the boxes of the real frame): 58 of 59 called empty (1 unsure), 19 of 19 moved ball boxes rejected. Round a2: the 209 they left unsure, on larger tiles with the frame before; 24 of 24 decoys caught. Round b: 289 ball boxes; 41 of 41 moved boxes rejected. My own reading of 40 round-a verdicts, made before seeing theirs, agreed on 31 for the hoop and 34 for the box; they were unsure on 6 of the 9, a closer look put them right on 2, and 1 was a motion-blurred ball at the rim they called no ball. They never said "ball" where I saw none. Of 36 round-b verdicts I agreed on 32 (1 the risky way: a dark blur they accepted).

5,292 frames: 2,250 fixed-camera and 3,042 broadcast.

| | train fixed | train broadcast | valid fixed | valid broadcast | test fixed | test broadcast | all |
|---|---|---|---|---|---|---|---|
| frames | 1,550 | 2,273 | 292 | 290 | 408 | 479 | 5,292 |
| ball | 1,356 | 2,246 | 292 | 286 | 408 | 474 | 5,062 |
| ball-in-basket | 7 | 150 | 9 | 17 | 0 | 29 | 212 |
| rim | 2,822 | 2,222 | 584 | 286 | 602 | 478 | 6,994 |
| player | 11,092 | 18,738 | 2,668 | 2,327 | 3,635 | 3,821 | 42,281 |
| player-in-possession | 68 | 157 | 41 | 12 | 18 | 20 | 316 |
| player-jump-shot | 45 | 269 | 0 | 38 | 16 | 63 | 431 |
| player-layup-dunk | 6 | 108 | 0 | 23 | 1 | 34 | 172 |
| player-shot-block | 5 | 361 | 2 | 55 | 0 | 58 | 481 |
| referee | 740 | 5,695 | 316 | 666 | 335 | 1,096 | 8,848 |
| number | 1,132 | 9,751 | 875 | 1,065 | 649 | 2,048 | 15,520 |

The train fixed column includes the 300 hoop crops. Splits are the first dataset's (54 groups train, 7 valid, 11 test).

Rebuild: `candidates`, `detect` (GPU; stops after `--minutes`, run again until it reports all clips done), `label`, `sheets a`, verdicts into `review/v2a/verdicts/*.jsonl`, `sheets a2` and its verdicts, `apply a`, `label`, `sheets b`, verdicts, `apply b`, `label`, `export`.

### the second run

`scripts/run_detector_finetune_v2.sh` trains on `dataset-v2` into `~/Documents/ballform-detector-data/runs/m640-v2` (W&B run `m640-v2`), up to 30 epochs, stopping when validation mAP has not improved for 6 (`train --early-stop 6`), and then runs the test-split comparison, the dev set end to end and the outcome-model refit (`after-training.log`). It is the same launcher with other settings, so everything under "resuming after a restart" holds; start it again with

```bash
cd ~/Documents/ballform/.claude/worktrees/finetune && nohup scripts/run_detector_finetune_v2.sh </dev/null >/dev/null 2>&1 &
```

**It starts from the first run's best weights** (`runs/m640/keep-epoch20/checkpoint_best_ema.pth`, epoch 19, validation mAP 0.595), not from COCO (`train --warm-start`). The ten classes and their order are the same, and the load was checked: all 510 tensors of the checkpoint, the 11-row classification head among them, arrive unchanged (`train` refuses to start otherwise). Only weights are taken; the optimizer and LR schedule are new. No frame of the validation or test games was in the first run's training set, since the splits are the same. A run that early stopping ended leaves `stopped-early.json`, and running the command again then exports and does not train on.

## train

```bash
uv run --with "rfdetr[train,loggers]" --with onnx --with onnxsim \
    python scripts/train_detector.py train \
    --data ~/Documents/ballform-detector-data/dataset \
    --output ~/Documents/ballform-detector-data/runs/m640 \
    --epochs 40 --batch-size 4 --grad-accum 4 --device cuda
```

Use `--device mps` on the Mac; on a 24 GB GPU `--batch-size 16 --grad-accum 1`. It downloads the COCO RF-DETR-M weights (386 MB) to `~/Documents/ballform-detector-data/weights/`, trains at 640 (the COCO weights are 576; rfdetr interpolates the position embeddings), keeps the best checkpoint by validation mAP, and writes `basketball-rfdetr-ballform.onnx` with a check that the export matches the trained model to 1e-2 and loads through `app/basketball.py`. On a rented GPU, copy the `dataset` folder (1.3 GB) and this repository; `export --checkpoint ... --onnx ...` redoes the export from a checkpoint.

### resuming after a restart

The run on this Mac goes through `scripts/run_detector_finetune.sh` (40 epochs, batch 4, grad-accum 4, MPS, output `~/Documents/ballform-detector-data/runs/m640`). If the Mac was restarted, or the run is otherwise not going, start it again with the same command; it continues from the last finished epoch:

```bash
cd ~/Documents/ballform/.claude/worktrees/finetune && nohup scripts/run_detector_finetune.sh </dev/null >/dev/null 2>&1 &
```

(The script is on the `detector-finetune-run` branch; use the path of whichever checkout holds it.) It refuses to start twice. It runs `train --resume --wandb` under `caffeinate -i`, retries a minute after a failure, and gives up after five failures in a row with no new epoch. The log is `train.log` in the output folder, one line per finished epoch goes to `epochs.jsonl`, and `run.pid` holds the PID of the loop (`kill` it to stop the run; the trainer stops with it). Once a minute it also checks for a run that is alive but not training: critically low system memory, no batch finished for five minutes, or steps over ten times the typical time for five minutes each put a `WARNING` line in the log. It does not kill anything on its own. Closing the lid or sleeping only pauses the run. A restart or a kill loses the epoch in progress, nothing more.

How resuming works, checked in rfdetr 1.12.1 (the launcher pins that version, and torch and Lightning with it): after every epoch, validation included, rfdetr rewrites `last.ckpt` (0.5 GB), a full Lightning checkpoint with the weights, optimizer, LR schedule, EMA weights, epoch count and best score so far; every tenth epoch it also keeps `checkpoint_<epoch>.ckpt`. `train --resume` passes the furthest readable one of these as `resume=`, falls back to an older one if `last.ckpt` cannot be read, starts fresh if there is none, and goes straight to the export if all epochs are done. The `.pth` files (`checkpoint_best_*.pth`, `last_ema.pth`) are weights only and are not resumed from. Tested by killing a 3-epoch run during epoch 2: it restarted at epoch 2, kept the first epoch's rows in `metrics.csv`, and exported. Resume with the settings the run started with; the LR schedule depends on `--epochs`.

### memory on MPS

The first launch stalled at step 250: the process had grown to 30 GB on this 36 GB Mac and was swapping. The cause is rfdetr's multi-scale training (on by default): each batch is resized to one of eleven sizes, 480 to 800 for this model, and the MPS allocator keeps the buffers of every size it has met. Measured over the same batches, the unchanged run went from 9 GB to 21 GB in 80 steps and was still climbing; with `torch.mps.empty_cache()` called whenever the input size changes it stays between 9 and 16.5 GB for 250 steps (process footprint 11–17 GB) at the same speed. That call is now built into `train` (`--keep-mps-cache` turns it off).

**The recipe is unchanged**: multi-scale on, batch 4, grad-accum 4. Four data workers were no faster than two (the GPU is the limit). Batch 8 with grad-accum 2 was slower per image (2.1 against about 3 images a second) and passed 22 GB within ten steps. `--multi-scale off` exists (always 640, about 12 GB) but is not used. The launcher sets `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.8` (22.5 GB): past that, training fails with an out-of-memory error and the retry loop resumes it, where the default lets it swap.

### Weights & Biases

`train --wandb` logs to project `ballform-detector` on `https://api.forge.coreweave.com` (the host `wandb login` stored in `~/.netrc`), run name = the output folder's name (`m640`). It sends the per-step losses, the per-epoch validation metrics and a short config (model, epochs, batch size, grad-accum, learning rate, multi-scale, class names, image count): no images, checkpoints, code, git state, console output or machine description. The run id is kept in `wandb-run-id.txt` in the output folder, so a resumed training continues the same W&B run; checked by killing a 3-epoch test during epoch 2 (one run, epochs 1 to 3).

rfdetr numbers the ten classes 0–9 in training and has a spare eleventh slot. The export moves each classification row to its category id and leaves slot 0 dead (bias −20), which is the shipped layout. `tests/test_detector_training.py` covers that mapping.

Then compare on the held-out split and score the blind sets:

```bash
uv run python scripts/train_detector.py compare \
    --new ~/Documents/ballform-detector-data/runs/m640/basketball-rfdetr-ballform.onnx --split test
```

It runs both models the way the app does (full view, plus the side crops when the full view has no ball at 0.65) at the app's 0.25 threshold and reports, per class and per camera kind, labeled boxes found, false positives, ball recall by label source, and false balls on each kind of hard negative.

The shipped model on the test split (622 frames), the baseline a retrained one must beat:

| shipped model, test split | fixed (408 frames) | broadcast (214 frames) |
|---|---|---|
| balls found, `interp` labels | 109 of 127 (86%) | 38 of 51 (75%) |
| balls found, `track` labels (inflated: the label exists because it fired) | 277 of 277 | 158 of 158 |
| ball detections on no labeled ball | 57 | 51 |
| rims found | 203 of 602 (34%) | 214 of 214 |
| ball-in-basket detections with no ball in the basket | 131 | 40 |
| empty-net frames with a false ball at the net | 135 of 340 | 43 of 114 |

On the fixed test videos it finds a third of the hoops (the hand-marked far and edge-on ones are what it misses) and puts a ball in an empty net in two frames of five.

## smoke test and estimates

The script was run end to end on this Mac on 2026-11-27: 48 images, 1 epoch, batch 4 on MPS, export, schema check, load through `app/basketball.py` on CPU, Core ML and MLX, and `compare` on the test split. The 12-step model is not a result; it only shows the path works.

**Measured:** 8.9 s per step at batch 4 on MPS (0.45 images a second), validation at 1.5 images a second. The Mac was badly overloaded at the time (load average about 165, other jobs on the GPU), so this is a floor for its speed, not what an idle M3 Pro does; that was not measured.

A full run is 2,342 training images × 40 epochs = 93,680 image passes, plus 40 validation passes of 438 images.

**The run started 2026-11-29, epoch 1:** 24.8 minutes (588 batches of 4, then 32 s of validation), 1.6 images a second with one other analysis job on the GPU, so about 16.5 hours for 40 epochs, not the 61 below. Validation mAP 50:95 after epoch 1 is 0.351. GPU memory peaked at 15.4 GB.

| where | speed | time | cost |
|---|---|---|---|
| this Mac, as loaded as it was | 0.45 img/s measured | about 61 hours | none, but it holds the GPU the other jobs share |
| T4 16 GB | 3–5 img/s assumed | 6–9 hours | about $2–6 at $0.35–0.60/h |
| A10 24 GB | 8–12 img/s assumed | 2.5–4 hours | about $2–5 at $0.75–1.10/h |
| RTX 4090 24 GB | 18–25 img/s assumed | 1.2–2 hours | about $0.50–1.50 at $0.34–0.69/h |

The rented-GPU speeds are assumptions for a 33.5 M-parameter DINOv2-S detector at 640 with mixed precision, not measurements, and could be off by a factor of two either way; prices are list prices seen in late 2026 (RunPod and Vast.ai for the 4090, Modal's per-second rates for the T4 and A10) and were not confirmed on the day. Allow half an hour of setup and upload. Either way the run is under $10. Time the first epoch before committing to the rest.

## licence position of new weights

- The `rfdetr` package and the RF-DETR-M COCO weights are Apache-2.0 (Roboflow; the XL, 2XL and smaller "plus" models are under a different licence and are not used). Weights fine-tuned from them can be released under Apache-2.0, like the model they replace.
- Nothing from Ultralytics goes into them, so the AGPL that covers this repository does not attach to the weights file.
- The pseudo-labels of the distilled classes are outputs of `ortizeg/basketball-rf-detr-m-640` (Apache-2.0, trained on a CC BY 4.0 dataset). Keep that attribution in `NOTICE.md` and say the new weights were distilled from it.
- The frames are from NBA broadcasts and public YouTube videos of amateur games. Ballform does not own them; the dataset stays local and is not redistributed. Whether weights trained on such frames can be published is the same open question as for any model trained on footage one does not own: fine for local use, a decision for the owner before publishing them. This is not legal advice.
- **Published on 2026-12-01, by the owner's decision.** The version 2 weights are released under Apache-2.0 at <https://github.com/ishaanzee/ballform/releases/download/detector-fixed-v2/basketball-rfdetr-fixed-v2.onnx> (SHA-256 `573898cd1f621c82a37c0362f8f0ac7cab316f80a83b9446410e56022de7b60a`). The dataset is still not redistributed.
- `NOTICE.md` carries the attribution, and the URL and SHA-256 are pinned as `FIXED_MODEL_URL` and `FIXED_MODEL_SHA256` in `app/basketball.py`, next to the shipped detector's, which is unchanged. A later version needs a new release, a new pin and a new line in `NOTICE.md`.

## rebuild the dataset

```bash
uv run python scripts/build_detector_dataset.py plan      # clips, groups, splits; refuses blind clips
uv run python scripts/build_detector_dataset.py dense     # detector pass for fixed clips with no saved run
uv run python scripts/build_detector_dataset.py select    # tracks, still spots, frames to label
uv run python scripts/build_detector_dataset.py crops     # native-resolution re-detections
uv run python scripts/build_detector_dataset.py label
uv run python scripts/build_detector_dataset.py sheets round1          # contact sheets + manifest
uv run python scripts/build_detector_dataset.py review round1          # after verdicts are in round1/verdicts/*.jsonl
uv run python scripts/build_detector_dataset.py export
```

`dense` and `crops` run the shipped detector (one process; about 25,000 calls). With `fast_rfdetr` importable they use the MLX backend. The review inputs that decide labels are `review/manual_hoops.json` (hand-marked hoops per fixed video), `review/static_verdicts.json` (still spots), `review/net_balls.json` (balls in nets) and `review/dropped_sources.json`; the sheets and verdicts of rounds 0–3 are in `review/`.

## version 2: result (2026-11-30)

The second run stopped after epoch 16 of 30 (no better validation mAP for 6 epochs); the best was epoch 10, mAP 50:95 0.655 (0.596 after its first epoch). Its export is `runs/m640-v2/basketball-rfdetr-ballform.onnx`; the comparison tables are `compare.log` (dataset-v2 test split) and `compare-first-dataset.log` beside it.

On the dataset-v2 test split it finds 28 of 29 ball-in-basket boxes (shipped: 26) with 25 firings on no labeled ball in the basket (shipped: 199), 180 of 185 interpolated balls (154), 24 of 26 eye-checked balls at the net (25), and puts a false ball on 23 of 556 empty nets (204). The role classes are still found less often (player-jump-shot 63 of 79 against 76, layup-dunk 23 of 35 against 34, in-possession 27 of 38 against 36), and fixed-camera rims come with 216 detections on no labeled rim (14).

**End to end on the dev set it is still behind the shipped detector**, though ahead of the first retrain (`eval/staging/speed/detector-precision/v2-model/`, paired with `fp32-main`):

| 484 labeled shots | shipped | first retrain | second | gains / losses against shipped |
|---|---|---|---|---|
| found | 430 | 400 | 413 | 14 / 31 |
| make/miss right, found in both | 386 of 398 | | 367 of 398 | 4 / 23 |
| found and called right | 414 | 322 | 379 | 16 / 51 |
| shot type right, found in both | 334 of 389 | | 321 of 389 | 12 / 25 |
| false shots | 40 | 30 | 53 | 12 gone / 25 new |

The outcome model refit leave-one-game-out on each detector's own runs: shipped 379 right of 389 called (429 shots found by the refit's matching), second 369 right of 382 called (412 shots), AUC 0.987 and 0.983. So about 9 of the 19 make/miss losses go away with an outcome model fitted to the new detector; the 17 fewer shots found and the 13 more false shots do not. Neither `app/outcome_model.json` nor the shipped detector file was changed.

The export check compares detections as sets where the query order differs: two near-tied proposals can swap places between PyTorch and ONNX Runtime, which the old query-by-query check reported as a 2.4 difference on a correct export.

## version 3 (2026-12-01)

### why the second retrain trails on broadcast

The same swap replays as the first diagnosis, shipped run against the second retrain's run (`scripts/detector_diagnosis/replay_swaps.py` with `DIAGNOSIS_NEW_ARM=v2-model`, then `attribute_arm.py`; outputs in `eval/staging/detector-diagnosis-v2/`). One piece of the shipped run's observations is put into the retrained run and the clip rescored, with no inference. The unswapped replays reproduce both reports exactly, and swapping all five pieces gives the shipped result back (430 found, 414 right, 40 false shots). The counts below say how many of each loss a single piece undoes; a loss can be undone by more than one piece.

| undone by the shipped run's | 31 lost shots | 25 new false shots | 23 lost make/miss calls | 25 lost type calls |
|---|---|---|---|---|
| players (poses and player boxes) | 14 (8 by nothing else) | 7 | 1 | 13 (9) |
| chosen ball | 11 (6) | 14 (9) | 9 (4) | 10 (4) |
| ball-in-basket events | 5 (2) | 8 (6) | 10 (5) | 4 (3) |
| rim boxes | 4 (2) | 3 | 6 (3) | 4 |
| role events and possession boxes | 3 | 0 | 0 | 1 |
| no single piece | 4 | 1 | 4 | 1 |

Examples: players `0ab32365534b@7.4`, `ec0725d265ab@3.67`, `67630e50f99d@5.2` (type); ball `c1d6a277c582@4.2`, `52f31361eb4e@1.55`, `0c861a04c04f@2.07` (false shot); ball-in-basket `dc73543b4b21@4.85`, `22679dd92917@3.47` (false shot), `5c660594d407@3.8` (call); rims `87a81243f5e5@3.9`, `2e683f3c5b9a@4.05` (call). Seven of the lost shots have a new false shot within 2.5 s in the same clip: the shot was found at another time. 21 of the 23 lost calls are "unknown", not a wrong call. The lost type calls are layups and dunks read as tips or floaters (15) and floaters read as jump shots (5).

The 14 gained shots are layups, tips and dunks at the rim (9 of 14 found as rim attempts): put into the shipped run, the retrained ball-in-basket events find 6 of them, its players 3, its ball 2 to 3, its rims 2. The 12 removed false shots come from its ball-in-basket events (5), ball (5), players (5) and rims (4), mostly overlapping.

What is behind each piece:

- **Players: the shooter is not a player.** Of 2,404 shooter boxes of the shipped run within 0.4 s of a labeled release, the retrained run has neither a pose nor a player box on 371 (shipped: 46). The cause is a label rule. Versions 1 and 2 kept a player or role box only where one class reached 0.5. The shipped detector splits many shooters between classes (jump-shot 0.4, layup-dunk 0.3, player 0.2), so in the 1,263 release frames of version 2, 272 people it plainly sees (class scores adding up to 0.5 or more) were exported as background, 190 of them with a role class at 0.3 or more. The retrained model learned to drop them.
- **Role classes are not the cause**, although they score lower (jump-shot found 53% as often at the app's 0.3 cut, layup-dunk 40%): giving the retrained run the shipped role events restores 3 shots and 1 type call.
- **Ball: it finds more balls, and they are real.** After labeled releases the retrained run holds a ball on 1,730 frames where the shipped run has none, against 472 the other way. In a sample looked at by eye (30 tiles), 12 or 13 of the 17 retrained-only balls were balls in play; 2 or 3 of the 13 shipped-only ones were (the rest: a cooler, a clipboard, heads, a shoe). The shot code reads the fuller track differently (second arcs and tips after a shot). This is not a labeling error and nothing in the dataset was changed for it.
- **Ball-in-basket fires on more shots**, makes and misses alike: at 0.5 on 92% of labeled makes and 65% of misses, against 80% and 52%, and for more frames. The shot code takes it as the ball reaching the basket, which makes rim attempts out of rebounds (6 false shots) and finds 6 shots the shipped run missed. 155 of the 184 labels on version 2's new frames have the ball inside the net or hidden in it, so the definition was not widened by the labels; the class is simply sharper than the shipped one, and the outcome model was fitted to the shipped one.
- **Rim boxes are about 5% shorter** (2.5% narrower) than the shipped detector's on the same frame. The broadcast rim label was the native-resolution crop's box, which is 6% shorter than the full-view box the app works with.

**Thresholds.** The retrained detector's ball scores are about 0.04 higher on the same ball (0.07 on fixed cameras), its rim scores 0.04 higher (0.22 on fixed cameras: 0.92 against 0.69), its role scores 0.05 to 0.11 lower. Applying a per-model cut to the saved retrained run does not close the gap: a ball cut of 0.5, 0.6 or 0.7 leaves 413 found and takes false shots from 53 to 50, 50 and 46 while found-and-called-right falls from 379 to 378, 377 and 372; a ball-in-basket cut of 0.6 or 0.7 loses shots (411, 408 found) for 52 and 46 false shots. A lower role cut cannot recover more than the 3 shots the shipped role events recover. These cuts were applied after tracking, so they approximate a real threshold. No app default was changed.

**Not confirmed: fixed-camera rims.** The second retrain's 216 rim detections on no labeled rim are on the two fixed test videos. Nothing in the dev results ties a loss to them (the fixed dev set improved), and hard negatives could only come from the training videos, where the model already fits the hand marks. Left as it was; it stays a risk for fixed footage the model has not seen.

### what changed in the data

`scripts/build_detector_dataset_v3.py` exports `~/Documents/ballform-detector-data/dataset-v3`; `dataset` and `dataset-v2` are unchanged, and the splits and the blind-set refusal are the same.

- **People are labeled per person.** The detections of one person (boxes overlapping the surest one by IoU 0.6) make one label with the surest class and its box. It is kept when that class reaches 0.5, as before, or when it is a role class and the person's class scores add up to 0.5 (source `distill_split`: 489 boxes). All 6,468 frames were relabeled from the cached detections.
- **Broadcast rims take the full-view box** where the full view has the rim at 0.5 (4,416 of 4,441; source `rim_full`).
- **1,476 more frames around labeled releases** (0.3 s and 0.13 s before and after, and the release itself; 2,203 candidates), labeled by version 2's release rule. A ball in a net zone that nobody looked at leaves the frame out (200 frames), as does anything else the rule is unsure of.

Review (`review/v3a`, three Sonnet sub-agents, 358 person tiles): 53 of 58 misplaced boxes were rejected (the other five landed on unlabeled spectators or were called partial or unsure). I read 24 tiles before seeing their verdicts and agreed on 20, with no disagreement on whether a person was there except one tile I called no person and they called partial.

| people boxes | checked | not a person | covers under half a body | spans two people |
|---|---|---|---|---|
| one class at 0.5 (as before) | 60 | 0 | 0 | 16 |
| split, role class surest (used) | 140 | 1 (0.7%, 0.1–3.9) | 1 | 56 |
| split, plain player or referee, broadcast (not used) | 60 | 5 (8%) | 4 | 19 |
| split, plain player or referee, fixed (not used) | 40 | 12 (30%) | 15 | 5 |

The split rule was first applied to every people class; the review found bags, chairs and half bodies among the plain players and referees, so it is used for the role classes only. "Spans two people" is as common among the boxes kept as before (players overlap at the basket), so it is not held against the new ones. Whether the role is the right one was not judged; the role labels stay as noisy as the shipped detector makes them.

6,768 frames: 2,250 fixed-camera (unchanged) and 4,518 broadcast.

| | train fixed | train broadcast | valid fixed | valid broadcast | test fixed | test broadcast | all |
|---|---|---|---|---|---|---|---|
| frames | 1,550 | 3,357 | 292 | 440 | 408 | 721 | 6,768 |
| ball | 1,356 | 3,330 | 292 | 436 | 408 | 716 | 6,538 |
| ball-in-basket | 7 | 150 | 9 | 17 | 0 | 29 | 212 |
| rim | 2,822 | 3,287 | 584 | 436 | 602 | 718 | 8,449 |
| player | 11,092 | 27,676 | 2,668 | 3,555 | 3,635 | 5,739 | 54,365 |
| player-in-possession | 74 | 270 | 45 | 23 | 21 | 35 | 468 |
| player-jump-shot | 65 | 538 | 0 | 74 | 19 | 128 | 824 |
| player-layup-dunk | 10 | 243 | 0 | 52 | 4 | 70 | 379 |
| player-shot-block | 12 | 691 | 3 | 95 | 2 | 104 | 907 |
| referee | 740 | 8,501 | 316 | 1,015 | 335 | 1,653 | 12,560 |
| number | 1,132 | 14,526 | 875 | 1,653 | 649 | 3,109 | 21,944 |

Rebuild: `candidates`, `detect` (GPU; run again until it reports all clips done), `label`, `sheets`, verdicts into `review/v3a/verdicts/*.jsonl`, `review`, `export`.

### the third run

`scripts/run_detector_finetune_v3.sh` trains on `dataset-v3` into `~/Documents/ballform-detector-data/runs/m640-v3` (W&B run `m640-v3`), up to 30 epochs with early stopping after 6, from the second run's best weights (`runs/m640-v2/checkpoint_best_ema.pth`; same classes, head checked at load). Afterwards it runs, by itself, the test-split comparisons on dataset-v3 and dataset-v2, the broadcast dev set (`detector-precision/v3-model`, paired with `fp32-main`), the fixed-camera dev set (`fixed-v3`, paired with `fixed-shipped`, and compared with `fixed-v2`) and the outcome-model refit; the log is `after-training.log`. Everything under "resuming after a restart" holds. Start it again with

```bash
cd ~/Documents/ballform/.claude/worktrees/finetune && nohup scripts/run_detector_finetune_v3.sh </dev/null >/dev/null 2>&1 &
```

## version 3: result (2026-12-02)

The third run stopped after epoch 16 of 30; the best was epoch 10, validation mAP 50:95 0.660 on dataset-v3's validation split (0.626 after its first epoch; not comparable with the second run's 0.655, whose split had other labels). Export: `runs/m640-v3/basketball-rfdetr-ballform.onnx`; tables: `compare.log` (dataset-v3 test split) and `compare-v2-dataset.log`.

End to end on the dev sets (`detector-precision/v3-model` paired with `fp32-main`; `fixed-v3` paired with `fixed-shipped`):

| broadcast dev, 484 labeled shots | shipped | second | third | third, gains / losses against shipped |
|---|---|---|---|---|
| found | 430 | 413 | 421 | 11 / 20 |
| make/miss right, found in both | 397 of 409 | | 376 of 409 | 5 / 26 |
| found and called right | 414 | 379 | 383 | 12 / 43 |
| shot type right, found in both | 340 of 399 | | 339 of 399 | 13 / 14 |
| false shots | 40 | 53 | 46 | 13 gone / 19 new |

| fixed dev, 44 labeled shots | shipped | second | third | third against shipped | third against second |
|---|---|---|---|---|---|
| found | 39 | 41 | 40 | 3 / 2 | 0 / 1 |
| found and called right | 32 | 35 | 34 | 6 / 4 | 1 / 2 |
| shot type right, found in both | 30 of 36 | | 28 of 36 | 2 / 4 | 3 / 3 (31 of 39 both) |
| false shots | 3 | 1 | 0 | 3 gone / 0 new | 1 gone / 0 new |

The outcome model refit leave-one-game-out on the third run's own measurements: 384 right of 393 called (420 shots found by the refit's matching), AUC 0.989. Shipped: 379 of 389 (429 shots); second: 369 of 382 (412). `app/outcome_model.json`, the shipped detector and `models/basketball-rfdetr-fixed.onnx` were not changed.

What the data changes did: the shooter is missing as a player on 160 of the shipped run's 2,404 shooter boxes (second: 371, shipped: 46), and the type calls are level with the shipped detector's (13 gains, 14 losses, where the second had 12 and 25). Lost shots went from 31 to 20 and new false shots from 25 to 19. The make/miss calls did not move with the shipped outcome model (26 lost), as expected: the ball-in-basket class and the fuller ball track were left as they are, and the outcome model is fitted to the shipped detector's. With a model fitted to the new detector the calls are at least as good as the shipped pair's.

On the test splits the third model is like the second on balls, ball-in-basket and broadcast rims. On dataset-v2's test split it finds more of the role classes than the second did (jump-shot 67 of 79 against 63, layup-dunk 26 of 35 against 23, in-possession 27 of 38, the same), still under the shipped model's 76, 34 and 36. Three things on the two fixed test videos are worse than the second model: false balls at empty nets (27 of 340 frames against 6; shipped 135), jump-shot detections on no labeled shooter (87 against 23) and rim detections on no labeled rim (325 against 216; shipped 14).

**Against the goal** (at least the shipped detector on broadcast dev, and the second run's fixed-camera gain): not met with the shipped outcome model. Broadcast: 9 fewer shots found, 31 fewer found and called right, 6 more false shots; none of the differences in found, type or false shots is beyond chance on its own (p 0.15, 1.0, 0.38), the make/miss one is. Fixed: the gain over the shipped detector holds (40 found against 39, 34 called right against 32, no false shot against 3) and is one shot short of the second run's. What still blocks it: the shot code and the outcome model read a ball-in-basket class and a ball track that are sharper than the ones they were tuned on. That is downstream of the detector; the outcome refit alone closes the make/miss gap, and the shots found (20 lost, 11 gained) and false shots need the same look at the shot code.

### shot code and learned models for the wide-input detector (2026-12-04)

Work on saved measurements only (`eval/staging/speed/efficiency/wide-shotcode`), replayed with the shipped detector's run beside the wide one's. The 344 dev clips were split in two by the first hex digit of md5(job id); causes were looked for and changes chosen on the even half (180 clips, 243 shots) and the odd half (164 clips, 241 shots) was scored once at the end.

**Causes on the even half** (wide against shipped, same code: 8 shots lost and 6 gained, 12 new false shots and 11 gone, 8 type calls lost and 6 gained). Each difference was traced to the rule that decided it and to the piece of detector output that undoes it when swapped back.

| cause | lost | new false | type lost |
|---|---|---|---|
| far hoop not kept: boxed at 0.64 (under the 0.7 kept-by-time cut), or its track starting on the frame the first hoop's ended (1e79, 887d) | 2 | 0 | 0 |
| ball-in-basket fires at other moments: before the release or at the make it splits one attempt in two or makes a tip of a held ball (64af, 7794, 8af8, 9796, 6eba); missing on an empty-net firing the shipped run used as "reached the basket" (76d9, 9d9b) | 3 | 5 | 3 |
| fuller ball track: a hand passed in flight, a batted rebound kept as blocked, an arc release 0.4 s early (0ab3, c467, 781d; cd59 not traced further) | 1 | 4 | 2 |
| hand on the ball after a make the rules did not call (8452, dc46, e93e) | 0 | 3 | 0 |
| shooter without a pose or contact (ec07, 5213; types 2616, 4504, 6763) | 2 | 0 | 3 |

The same mechanisms run the other way for the 6 gained shots and 11 removed false shots, so on this half only the far hoop and the make/miss call are one-sided.

**Changes.** (1) `HOOP_IN_VIEW_CONFIDENCE` 0.7 to 0.6: the cut encoded the 1280 detector's confidence on a far hoop (0.72; the wide one gives 0.64 to 0.66). (2) Two hoops kept by time may share the one frame of the handover. (3) A make by the learned outcome call ends the possession as one by the rules does (`live_after_makes`). (4) `app/outcome_model-wide.json` and `app/shot_verifier-wide.json`, trained on the wide, wide fast-pose and shipped runs of the dev clips together (`--more-runs`; a game's rows from all three are held out together), used on a camera following play when `BALLFORM_BALL_WIDE_SIZE` is set or `BALLFORM_SHOT_MODELS=wide` (for a replay); the verifier is then on unless `BALLFORM_SHOT_VERIFIER=0`. The shipped pair is untouched and the default.

**Result**, each half scored by models trained on the other half only, against the shipped detector with unchanged code (whose outcome model was trained on these clips, so its called-right count is in-sample):

| | found | found and called right | false shots |
|---|---|---|---|
| shipped, unchanged code (in-sample model) | 216 + 214 = 430 | 210 + 204 = 414 | 22 + 18 = 40 |
| shipped, new code and shipped models | 430 | 414 | 21 + 17 = 38 |
| shipped, new code, other-half outcome model | 216 + 213 | 192 + 197 = 389 | 22 + 17 |
| wide before | 214 + 212 = 426 | 198 + 192 = 390 | 23 + 29 = 52 |
| wide, new code, other-half models, verifier | 215 + 212 = 427 | 190 + 196 = 386 | 18 + 24 = 42 |
| wide fast pose before | 210 + 213 = 423 | 194 + 193 = 387 | 23 + 29 = 52 |
| wide fast pose, the same | 212 + 213 = 425 | 189 + 196 = 385 | 16 + 23 = 39 |

(even + odd.) Found is level. Called-right is level with the shipped detector only when both use a model that never saw the clips (386 against 389; leave-one-game-out on all dev: 379 of 427 found against 383 of 429); the 414 is not reached. On the untouched half the wide detector still makes 24 false shots against 18, and without the verifier 29: the 17 new false shots there were not looked at, and nothing found on the even half explains an excess that the even half does not have. Fixed cameras (`eval/fixed.csv`, shipped detector) are unchanged: 41 found, 35 called right, 1 false shot.


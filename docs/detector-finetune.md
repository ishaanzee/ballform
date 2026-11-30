# detector fine-tune

Everything needed to retrain the ball/rim detector on Ballform's own frames, short of the training run itself (2026-11-27). It is item 1 of [accuracy-roadmap.md](accuracy-roadmap.md). The full run was started on this Mac on 2026-11-29 (see "resuming after a restart").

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
- When new weights ship, `NOTICE.md` and the pinned URL and SHA-256 in `app/basketball.py` need updating; neither is changed here.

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

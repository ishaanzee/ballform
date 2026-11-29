# models, memory and performance

Game mode defaults to YOLO26s-pose and offers YOLO26m-pose in the model selector. YOLO26s was about 11% faster on the current 10-second sample, with similar shot detection; compare more clips before treating that as a general result. Only one analysis runs at a time. Game analysis also uses overlapping wide-view crops and a basketball-trained RF-DETR Medium detector. The full-frame pose view and both side crops retain their original input sizes; at the default `accurate` speed setting no frames or crop views are skipped (the faster settings and what they cost are under [speed settings](#speed-settings)). When side-crop ball detection is needed, it runs alongside pose inference. The app is intended for Apple silicon with 36 GB RAM (16 GB should work with smaller clips). The downloaded JSON report now breaks out pose, ball, rim tracking, frame processing, and review-video times. Pose and ball times are subsets of frame processing and can overlap, so do not add them to the total. Wide-view analysis is offline processing, not real-time playback.

On Apple-silicon Macs, the basketball detector now uses ONNX Runtime's Core ML provider by default, running it on CPU + GPU (`MLComputeUnits=CPUAndGPU`) without INT8 quantization or changing the input size. This transformer ran about 2.6x faster per call on the GPU than on the Neural Engine (46 ms vs 119 ms on an M3 Pro). On the 10-second moving-broadcast sample, the whole analysis took 80.1s versus 98.5s with CPU + Neural Engine, with an identical shot result; frame processing fell from 56.9s to 45.8s. `ALL` processed frames about as fast but took 46s instead of 25s to load. Set `BALLFORM_COREML_UNITS` to `ALL`, `CPUAndNeuralEngine` or `CPUOnly` to compare; each setting keeps its own cache. Other systems use CPU, and an automatic Core ML initialization or inference failure falls back to CPU. To force the previous path, start the app with `BALLFORM_BALL_BACKEND=cpu uv run uvicorn app.main:app --reload`; `BALLFORM_BALL_BACKEND=coreml` explicitly requests Core ML and fails rather than falling back. The report records the requested and actual backend. The first run compiles a cache under `models/coreml-cache/` and can take longer to start; later runs reuse it. Core ML may still leave some operations on CPU. The detector can be compared on every frame and crop with `uv run python scripts/benchmark_ball_backends.py /path/to/clip.mp4`. On the current 10-second sample, the cached Core ML run took 101.82s versus 172.68s with CPU, with identical shot and diagnostic report fields; compare more clips before generalizing that result.

On the fixed-camera profiles the detector also reads up to two source-resolution 640-pixel crops per frame, around a steady hoop and the ball's predicted position, batched into one call beside the side crops (`app/native_crops.py`, measured accuracy in `docs/cameras-and-clips.md`). On the 45 fixed-camera clips that is 0.68 more detector images per frame on 52% of frames, and with the static ball filter now on for these profiles the side crops run on 63% of frames instead of 53%: 2.95 detector images per frame against 2.06 (+43%). Ten of those clips (two per video), run twice with each code version in turn on a machine other jobs were sharing, took 45.2 s per clip before, 58.1 s with the crops (1.29x) and 60.6 s with the filter as well (1.34x); per clip the slowdown ran from 1.13x to 1.65x, highest where the filter makes the side crops run on every frame and where a hoop the full frame never boxes is cropped on every frame. It has not been timed on an idle machine. A moving camera runs none of this: six broadcast clips gave byte-identical observations and shots before and after.

The fastest basketball detector is an optional MLX + Metal port of the same RF-DETR model: `fast_rfdetr`, from the companion [kernelopt](https://github.com/ishaanzee/kernelopt) project. Install it into this environment with:

```bash
uv pip install --python .venv/bin/python "fast-rfdetr @ git+https://github.com/ishaanzee/kernelopt"
```

If you work on `kernelopt` yourself, install your checkout instead with `-e ../kernelopt`.

When it is installed, `BALLFORM_BALL_BACKEND=auto` (the default) uses it on Apple silicon. The two side crops of a frame run as one batched GPU call. Set `BALLFORM_BALL_BACKEND=coreml` to use ONNX Runtime + Core ML instead, or `mlx` to require the port. If the package is missing or fails, `auto` falls back to Core ML and records why in `vision.ball_backend_fallback`.

The port is a pure speedup. On four test clips, its ball detections, possession boxes, players, ball handler and shot results were identical to the Core ML path. It matched all 1082 confident objects on 120 other frames. Measured in Ballform, it takes 28.5 ms per call versus 48.4 ms (kernelopt's separate full-1080p-frame benchmark measured 28.2 ms versus 50.9 ms), and the two side crops take 54.5 ms together versus 96.8 ms. End to end, analyses were 13–29% faster, and waits on side-crop detection fell from 5–9 s per clip to under 0.6 s.

Two caveats:
- A plain `uv sync` removes packages that are not in the lockfile. Use `uv sync --inexact`, or rerun the install command above. Otherwise analyses quietly fall back to Core ML.
- The port reproduces this environment's `cv2.resize` bit for bit (OpenCV 4.14 with KleidiCV on arm64). Changing the OpenCV build changes the golden preprocessing.

On a Mac using MPS pose and the Core ML basketball detector, game mode now keeps one additional frame in flight. A second detector session examines the next frame while the current frame's pose, tracking, and annotation finish; tracking and scoring still consume frames in source order. This preserves the full input resolution and analyzed frame rate. Set `BALLFORM_FRAME_PIPELINE=1` when starting the server to disable the overlap, or `BALLFORM_FRAME_PIPELINE=2` to request it explicitly. The report records the actual pipeline depth and any fallback. On the same 10-second moving-broadcast clip, the two-frame pipeline took 83.50s versus 102.48s with one frame; both runs produced identical observation files and shot results. More in-flight frames are not automatically faster because detector calls can contend for the same compute hardware.

The server loads the game pose model and both detector sessions once and reuses them for every job, instead of reloading them per analysis; Core ML otherwise spends about 12s preparing each detector session on every load. On startup it preloads and warms the default models in the background (about 10s); a job submitted during that time waits until preloading finishes. On the 10-second sample this cut a job from 80.1s to about 55s with identical observations. Set `BALLFORM_PRELOAD=0` to load models on the first job instead. Each report lists any models loaded during that job under `vision.models_loaded_this_job`.

Game pose can run on the Neural Engine while the basketball detector uses the GPU. Export the pose weights once:

```bash
YOLO_AUTOINSTALL=False uv run --with onnx --with onnxslim --with onnxconverter-common \
    python scripts/export_pose_coreml.py yolo26s-pose yolo26m-pose
```

This writes fixed-shape fp16 ONNX files to `models/`, which the app then uses automatically. fp16 matters: the Neural Engine only runs fp16 programs, and an fp32 model silently runs on the CPU at about the same speed as CPU-only. The exports fit 16:9 footage. Other aspect ratios keep using PyTorch pose call by call, so every input matches the original preprocessing. On the 10-second sample, frame processing fell from 45.0s to 30.0s and the job from 54.0s to 38.9s. The shot, make frame, shooter and defender were unchanged. fp16 keypoints moved the shot-space score from 97.9 to 97.4 (separation 2.997 vs 2.977 torso lengths) and changed which track ID labelled the same ball handler on 18 end-of-clip frames. Set `BALLFORM_POSE_BACKEND=torch` to use PyTorch/MPS pose, or `coreml` to fail rather than fall back. Reports record `vision.pose_backend` and any fallback.

Pose on the Neural Engine is now the slowest part of a frame, so one side crop also runs on the GPU. While the Neural Engine does the full view and the left crop, the GPU does the right crop with the same fp16 weights (about 16 ms instead of 20 ms). It only does this on frames where the GPU is not also running side-crop ball detection. Putting both side crops on the GPU, or using it on every frame, made the GPU the bottleneck, because the ball detector runs there too; on the four test clips that was no faster than before. With the split, frame processing fell by 9–14%. GPU and Neural Engine fp16 differ slightly: keypoints moved by 1 px at the 95th percentile and 2–3 px at the 99th. Ball handlers, shots, shooters, defenders and outcomes were unchanged. One shot-space score moved from 91.3 to 89.8 (separation 2.714 vs 2.680 torso lengths). Set `BALLFORM_SIDE_POSE_UNITS=CPUAndNeuralEngine` to keep all three passes on the Neural Engine. Reports record `vision.side_crop_pose_units` and `diagnostics.parallel_pose_frames`.

The review video is decoded, drawn and encoded once, after analysis. It used to be encoded three times: an MPEG-4 file during the frame loop, a second one with the review overlays, and a final H.264 copy. The overlays are now drawn on freshly decoded source frames and piped straight into ffmpeg's VideoToolbox hardware encoder (`h264_videotoolbox`, constant quality 65). If that fails, it falls back to libx264, and without ffmpeg to OpenCV's MPEG-4 writer. The report records `performance.review_video_encoder`. VideoToolbox at that setting matched libx264 CRF 22 closely (SSIM 0.985 vs 0.988 against the source), with larger files (14 MB vs 11 MB on the reference clip). The video step fell from about 4.4 s to 1.5 s, and frame processing lost the per-frame MPEG-4 write. Observations, shots and the drawn overlays were identical.

Together, on the four 7.5–10 s broadcast test clips with a detected rim, a job fell from 28.4, 19.0, 22.1 and 27.6 s to 20.5, 14.2, 16.7 and 21.3 s. On the reference clip with a marked rim it fell from 32.8 s to 25.0 s (two runs each).

The ball-handler highlight is decoded after all frames are analyzed rather than frame by frame. Each tracked player, plus "nobody", is scored on every frame from wrist contact with the ball, a low ball beside the body (mid-dribble), and the basketball detector's player-in-possession class. The most consistent sequence over the whole clip wins (`app/possession.py`). Keeping a handler is free. Picking up a loose ball is cheap, so a catch-and-shoot still registers. Taking the ball from another player costs more, so a few frames of a defender's hand near the ball do not relabel the dribbler. Future frames also let passes switch on the catch, and the handler ends while a shot or pass is in flight. `observations.json` keeps the previous frame-by-frame result as `handler_online`, and `BALLFORM_HANDLER=online` restores it for the review video.

Wrist contact counts in full only when the ball is within about 0.4 torso lengths of a wrist, and fades to nothing at 0.9. A loose ball bouncing past a player's hand in the image, such as after a make, therefore no longer reads as possession. When two hands are near the ball, the clearly closer one takes the credit. Players the detector sees but pose estimation misses, usually because a teammate or defender hides them, also compete for the ball. When one of them is holding it, the highlight shows nobody rather than moving to the visible neighbour.

After all frames are analyzed, player tracks are stitched within each camera segment. The frame-by-frame tracker can split one player into several IDs when the ball or arms hide the jersey colour it matches on, or when the player crouches. Two fragments join when they never appear on the same frame and every switch between them is a short, plausible continuation: at most 0.5s, a small jump and a similar body scale. Stitching is deliberately conservative. A missed join leaves a duplicate label, but a wrong one would swap two players. Player labels in the review video are drawn after stitching, and reports record the count under `diagnostics.tracks_stitched`. Longer losses, and tracks that changed player, are handled afterwards ([player identities](player-identity.md)). A camera cut is confirmed one sampled frame late, so the cut's first frame is now re-tracked with fresh IDs instead of carrying the previous shot's.

You can experiment with other local Ultralytics checkpoints:

```bash
export BALLFORM_YOLO_MODEL=/path/to/model.pt
```

Form mode reads the ball and the rim from the basketball detector as game mode does; `BALLFORM_YOLO_MODEL` puts it back on a generic checkpoint with a rim sampled from 15 frames, which is also the fallback when the detector cannot be loaded. The replacement ball model needs COCO class 32 (`sports ball`). A bigger generic checkpoint is not automatically better on NBA broadcasts or pickup footage, so compare its annotated output before trusting it.


## speed settings

Game analysis takes a speed setting. A job chooses it with the `speed` form field of `POST /api/jobs` (Analysis speed on the page); a job that names none gets `BALLFORM_SPEED`, and `accurate` when that is unset. The job's `settings.json` keeps the choice and the result reports the setting and every lever it ran with under `analysis_speed`, with the frames analyzed. Form modes always run in full, and so do fixed cameras: the faster settings are applied on the moving-camera profile only (why is at the end of this section).

| setting | what it does | frames analyzed | time | shots found | found and called right | false shots |
|---|---|---|---|---|---|---|
| `accurate` (default) | every frame at 30 fps, three pose views, side ball crops | 100% | 1.0x | dev 430/484, holdouts 255/304 | dev 414/484, holdouts 229/304 | dev 40, holdouts 37 |
| `balanced` | 30 fps while a shot is going up or reaching a rim, 15 fps otherwise | 72% (dev), 71% (holdouts) | 1.48x (1.27-1.80) | dev 421/484 (+1/-10, p 0.012), holdouts 250/304 (+3/-8, p 0.23) | dev 405/484 (+2/-11, p 0.022), holdouts 226/304 (+4/-7, p 0.55) | dev 40 (4 gone, 4 new), holdouts 35 (4 gone, 2 new) |
| `fast` | the same with 7.5 fps otherwise | 53% (dev), 52% (holdouts) | 2.06x (1.58-2.87) | dev 416/484 (+3/-17, p 0.003), holdouts 242/304 (+5/-18, p 0.011) | dev 398/484 (+3/-19, p < 0.001), holdouts 220/304 (+8/-17, p 0.11) | dev 41 (6 gone, 7 new), holdouts 36 (5 gone, 4 new) |

In brackets: shots gained and lost against `accurate` on the same clips, and the exact McNemar p of that split. Dev is `eval/labels.csv` (344 clips, 484 shots); holdouts are the four blind broadcast sets pooled (222 clips, 304 shots: `holdout`, `holdout2`, `holdout3` and the 56 clips of `holdout4` that have a saved default run), scored summary-only. So `balanced` costs about 2 shots in 100 on dev and 1-2 on the holdouts, and `fast` about 3 in 100 on dev and 3-4 on the holdouts. Neither called a miss a make on dev more often than `accurate` (0); on the holdouts `accurate` has 4 such calls, `balanced` 6 and `fast` 6. **The default stays `accurate`**: no lever measured as free, so nothing was moved into it.

Both settings only change which frames are analyzed. `app/speed.py` (`in_play`) says a shot is in play when the detector fires a shooting class (jump-shot, layup-dunk, ball-in-basket) or the ball is in a zone around a rim (1.5 rim widths to each side, 3 above, 2 below); full rate is held for 0.3 s after. The frame loop asks about a frame after the one before the last has been processed, so the switch to full rate lags by up to two idle steps. The review video shows the evenly spaced idle-rate frames.

The saving depends on the footage. The labeled clips are single possessions that end in a shot, so a shot is in play for much of each: `balanced` analyzed 50-99% of the frames of a clip (median 71%) and `fast` 25-97% (median 53%). Time is proportional to frames analyzed (on the reference clip, 2.4 s plus 0.114 s per frame, fitted on the two fixed rates, predicted the adaptive run within 1%). Footage with long stretches without a shot approaches the idle rate, 2x for `balanced` and 4x for `fast`: the one timed clip with no shot ran 1.8x at `balanced` and 2.9x at `fast`. That has not been measured on full games.

### what each lever costs

Every lever was measured alone against the default; `BALLFORM_SPEED_LEVERS` (for example `analyzed_fps=15,pose_views=full`) sets them on top of a setting, and is how these were run. Accuracy is on dev unless it says otherwise, as count (gained/lost against the default on the same clips, McNemar p); 95% intervals are in `eval/staging/speed/levers/tables.md`. Time is the whole job with the review video on broadcast clips, as the geometric mean of the per-clip speedups and their range.

Timed on three broadcast clips (10, 5 and 7 s; the 5 s one has no shot): each arm against the default in the same warm process and round, order alternating between rounds, three rounds for the settings and main levers and one for the rest. The first rounds ran while other jobs loaded the CPU and the later ones on a quiet machine; the ratios agree, and agree with the idle-machine times of 2026-11-28 on one broadcast and one fixed clip (15 fps 2.0x and 2.1x, full-view pose 1.4x and 1.3x, no side ball crops 1.2x and 1.3x, all three 3.6x and 3.2x). On three fixed-camera clips, two rounds each, the rate levers gave 1.43x (15 fps between shots; 1.25-1.55), 1.75x (7.5 fps; 1.44-2.06) and 1.71x (15 fps throughout; 1.41-1.90).

| lever | time | found | found and called right | false shots | verdict |
|---|---|---|---|---|---|
| default | 1.0x | 430/484 [86-91] | 414/484 [82-88] | 40 | |
| 15 fps between shots (`idle_fps=15`) | 1.48x (1.27-1.80) | 421 (+1/-10, p 0.012) | 405 (+2/-11, p 0.022) | 40 (+4/-4) | `balanced` |
| 7.5 fps between shots (`idle_fps=7.5`) | 2.06x (1.58-2.87) | 416 (+3/-17, p 0.003) | 398 (+3/-19, p < 0.001) | 41 (+6/-7) | `fast` |
| 5 fps between shots (`idle_fps=5`), 79 clips | 43% of frames | 74/98 (+0/-14, p < 0.001) | 67/98 (+0/-18, p < 0.001) | 4 | too slow to see a shot start |
| 15 fps throughout (`analyzed_fps=15`) | 1.81x (1.69-1.93) | 411 (+4/-23, p < 0.001) | 369 (+5/-50, p < 0.001) | 42 (+13/-15) | worse than `fast` at the same cost |
| 10 fps throughout (`analyzed_fps=10`), 79 clips | 33% of frames | 77/98 (+1/-12, p 0.003) | 64/98 (+1/-22, p < 0.001) | 5 | no |
| no side ball crops (`side_ball_after=0`) | 1.18x (1.11-1.28) | 424 (+1/-7, p 0.07) | 391 (+3/-26, p < 0.001) | 32 (+9/-1, p 0.02) | no: 5 points for a tenth of the time |
| side ball crops after 3 frames without the ball (`side_ball_after=3`), 29 clips | 1.00x (one clip) | 28/31 (+1/-1) | 25/31 (+1/-2) | 0 | saves nothing |
| pose on the full view only (`pose_views=full`), 40 clips | 1.23x (1.11-1.31) | 43/47 (+0/-0) | 40/47 (+1/-1) | 0 (+1/-0) | shot type 28/41 (+0/-3); too few clips to adopt |
| pose side crops only for players the full view missed (`pose_views=auto`), 40 clips | 1.06x (0.97-1.18) | 43/47 (+0/-0) | 40/47 (+1/-1) | 0 (+1/-0) | shot type 26/41 (+0/-5); saves little |
| pose on the two side crops only (`pose_views=sides`), 40 clips | not timed | 42/47 (+0/-1) | 40/47 (+1/-1) | 0 (+1/-0) | not timed |
| 7.5 fps between shots and pose on the full view only, 38 clips | not timed | 38/47 (+0/-5, p 0.06) | 36/47 (+1/-5) | 1 | the two do not add up: no |
| all three of 2026-11-28 (15 fps, full-view pose, no side ball crops), 218 clips | 3.00x (2.75-3.32) | 250/308 (+2/-30, p < 0.001) | 228/308 (+2/-46, p < 0.001) | 15 (+10/-6) | no: 14 points |
| fixed cameras, default (`eval/fixed.csv`, 45 clips) | 1.0x | 39/44 [76-95] | 32/44 [58-84] | 4 | |
| fixed cameras: 15 fps between shots | 1.43x (1.25-1.55) | 39/44 (+0/-0) | 32/44 (+0/-0) | 4 (+0/-0) | shot type 29/38 (+0/-2); not applied: no holdout |
| fixed cameras: 7.5 fps between shots | 1.75x (1.44-2.06) | 35/44 (+0/-4, p 0.13) | 31/44 (+0/-1) | 2 (+2/-0) | not applied |
| fixed cameras: no native crops (`native_crops=0`) | 1.29x measured the other way (above) | 38/44 (+0/-1) | 31/44 (+0/-1) | 4 (+1/-1) | no: they are there for the fixed holdout, where they found 15 of 48 shots against 12 |
| fixed cameras: pose on the full view only, 43 clips | not timed | 37/41 (+1/-0) | 30/41 (+1/-0) | 3 (+0/-0) | too few clips to adopt |
| smaller pose model (yolo26n, Core ML fp16), 40 clips | 1.15x (one clip) | 39/47 (+0/-4, p 0.13) | 35/47 (+0/-5, p 0.06) | 4 (+0/-3) | no |
| pose inputs 960 / 640 (from 1280 / 960) | 1.19x (one clip; the full view alone 1.07x, the side crops alone 1.14x) | not measured | | | no: little time for an unknown cost |
| detector input below 640 | | | | | not possible without a new export |

What the table says:

- **A lower frame rate everywhere costs make/miss calls, not just shots.** At 15 fps 19 fewer shots are found but 45 fewer are found and called right: of the shots found at both rates, 31 lost their call or got it wrong and 3 gained it. The holdouts agree: found 240/304 (+5/-20, p 0.004), found and called right 210/304 (+12/-31, p 0.005). Keeping 30 fps only around the shot keeps the calls (outcome right on shots found both ways: +1/-4 at `fast`), which is why `fast` analyzes about as many frames as 15 fps throughout and loses a third as much.
- **The idle rate has a floor.** 7.5 fps between shots loses 14 shots of 484; 5 fps lost 14 of 98 (the switch to full rate waits for up to two idle steps, 0.4 s at 5 fps).
- **Which frames count as "in play" matters less than expected.** Wider tests (any loose or raised ball; the ball above every player; any shot class and a wider rim zone) kept 77-87% of the frames against 72% and found no more shots on the 79-clip subset; on all of dev the widest one tried (82% of frames) found 425 and called 404 right, against 421 and 405.
- **Side ball crops are worth their time.** Without them the ball is only seen at the full frame's scale, and the make/miss call is lost or wrong on 19 more of the shots found either way; false shots drop by 8, far short of making up for it.
- **Pose views cannot be cut without more evidence.** On 40 clips the full view alone found the same shots, but named 3 fewer shot types, and combined with the adaptive rate it lost 5 shots of 47; the three levers together at 15 fps lost 21 more shots than 15 fps alone on 218 clips (+2/-21).
- **The detector cannot run smaller.** `basketball-rfdetr.onnx` has a fixed 1x3x640x640 input and learned position embeddings for its 40x40 patch grid (1601 x 384), and the MLX port hard-codes that grid and its 20x20 windows. A smaller input needs the embeddings interpolated and a new export from the training checkpoint, which is not in this repository, and a detector trained at 640 would need checking at the new size.
- Measuring net motion at the hoop over one 30 fps step at every rate (`speed.Pace.before`: the skipped frame one step back is kept for it) was worth 3 more shots called right at 15 fps and 1 at the adaptive rate.

### how this was measured, and what was not

The GPU was shared with four other jobs during these runs and was free for a few minutes an hour, so the accuracy numbers come from rerunning the real frame loop without the models, in two ways described in `eval/staging/speed/levers/README.md`: the frame-rate and side-crop levers from the per-frame measurements saved by the default runs of 2026-11-27 (replaying those runs at their own rate reproduced them on 63 of 63 clips), and the pose levers from model outputs cached by input image on 40 dev clips. Both run every stateful step (ball choice, tracking, cuts, net flow, scoring) for real.

Not measured:

- **Fixed cameras beyond the 45 dev clips.** The two rate levers ran on `eval/fixed.csv` from cached model outputs (the rows above): 15 fps between shots changed no shot of 44 and 7.5 fps lost 4. The fixed holdout was not run (it needs a default run under the GPU lock to cache from), and a setting is not offered on evidence from a dev set alone. So `balanced` and `fast` are not applied on the courtside and elevated profiles: a job that asks for one there runs in full, and its result says so (`analysis_speed.setting_applied` is false). `MEASURED_PROFILES` in `app/speed.py` is the switch once the holdout is scored.
- **Pose views beyond 40 broadcast dev clips**, and on any holdout. They need model outputs the saved runs do not keep.
- **The accuracy of smaller pose inputs.** That lever and the yolo26n pose model were taken out of the code again; `eval/staging/speed/levers/pose-size-and-nano-levers.patch` puts them back for measuring.
- **20 fps**: on 60 fps footage it needs frames the saved 30 fps runs never analyzed.
- **Full games.** Every number here is on clips of one possession; neither the saving nor the accuracy on footage with long stretches without a shot was measured.
- The 72 newer clips of `holdout4` have no saved default run to pair with.
- Timing is three rounds per broadcast clip for the settings and main levers, two per fixed clip, and one round on one clip for the levers marked so; the first broadcast round ran under heavy CPU load from other jobs.


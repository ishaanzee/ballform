# models, memory and performance

Game mode defaults to YOLO26s-pose and offers YOLO26m-pose in the model selector. YOLO26s was about 11% faster on the current 10-second sample, with similar shot detection; compare more clips before treating that as a general result. Only one analysis runs at a time. Game analysis also uses overlapping wide-view crops and a basketball-trained RF-DETR Medium detector. The full-frame pose view and both side crops retain their original input sizes; no frames or crop views are skipped. When side-crop ball detection is needed, it runs alongside pose inference. The app is intended for Apple silicon with 36 GB RAM (16 GB should work with smaller clips). The downloaded JSON report now breaks out pose, ball, rim tracking, frame processing, and review-video times. Pose and ball times are subsets of frame processing and can overlap, so do not add them to the total. Wide-view analysis is offline processing, not real-time playback.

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


## long footage: scan first, analyze the windows

A full game or a practice session used to get the whole frame loop on every frame: about 3.5x real time, so a 30-minute video took close to two hours. Game-mode footage of `BALLFORM_WINDOWED_MIN_S` seconds or more (default 120) is now scanned first, and the frame loop runs only where the scan saw a shot could be (`app/windows.py`). Shorter clips do not run any of this: four labeled clips (two broadcast, two fixed-camera) gave byte-identical `observations.json`, the same `result.json` apart from timings and review videos that decode to the same frames before and after the change. `BALLFORM_WINDOWED=0` analyzes every frame of any video, `=1` scans a clip of any length.

**The scan** runs the basketball detector alone on the full frame, 10 times a second of video (every third analyzed frame), with no pose, no side crops and no native crops, decoding on a second thread. A scanned frame is marked when:

- a ball is at a hoop: within two rim widths either side of a boxed rim, from four rim widths above it to half a rim width below it, and of the size a ball has at that hoop's distance (its box 0.3 to 1 rim widths across; a ball is 0.24 m, a rim 0.45 m). Every shot the scorer keeps on a moving camera ends there, because an arc has to reach a basket to count;
- the detector's ball-in-basket class fires at 0.4 or more;
- on a fixed camera only, a ball followed from scanned frame to scanned frame has risen five of its own diameters within 0.8 s. A fixed camera's far hoop is often too small for the full frame to box, and there the image moves only when the ball does. Also on a fixed camera only, a hoop boxed on ten scanned frames counts on every frame (hands and the ball hide it as a shot arrives), and a "ball" detected in one spot on 15 scanned frames spread over 10 s or more is scenery and marks nothing: on the gym test video an empty net was read as a ball in the basket again and again, and without this rule 71% of that video was inside windows instead of 56% (at the paddings first tried, 4 s and 3 s).

The detector's jump-shot, layup-dunk and shot-block classes are not used: they fire through ordinary play, and with them 98% of the broadcast test video was inside windows.

**Windows.** Each mark is padded 3 s before and 2.5 s after, and windows closer than 1.5 s are merged. On the dev shots, having the second before the release inside the window needed at most 2.4 s before the first mark, and having the half second after the outcome needed at most 1.6 s after the last one (2.1 s on fixed cameras). The frame loop skips the frames between windows in the decoder and, at each window's first frame, starts over everything it carries from frame to frame (ball track, player identities, ball handler, static-ball history, hoop memory, cut detector, net-motion reference), exactly as it does at a camera cut; scoring gets the window's first frame as a cut. Frame numbers and times are never renumbered, so every shot is reported at its time in the source video. A fixed camera's court calibration still holds across windows; a moving camera's is followed only inside the window its calibration frame is in, as it was only followed inside one camera shot before.

**Review video.** One file holding the windows one after another, each frame stamped with its source time, because that is cheaper than the alternatives: it decodes the source once and encodes only analyzed frames, where a full-length video would encode the skipped footage too (about 5 GB for an hour of 1080p, at the reference clip's 14 MB per 10 s) and per-window clips would start an encoder per window. `result.json` gets `windowed.windows` (each window's source start and end and where it starts in the review video), and the shot buttons, the court map and the client report's thumbnails map source times through it. `diagnostics.scan` records the scan's coverage: frames scanned, marks by reason, windows, seconds and share of the video inside them.

**Recall of the scan on the dev sets.** Measured without running a model, from the full-frame detections the 2026-11-27 baseline rerun saved for every frame (static ball filter on), sampled at the scan rate: these are what the scan's detector call returns on those frames. A shot counts when the baseline found it (its release within 0.75 s of the label) and both its release frame and its outcome frame (the end of the shot where no outcome was timed) are inside one window.

| scan rate | broadcast dev, of 430 shots found today | fixed-camera dev, of 38 | dev clip frames inside windows |
|---|---|---|---|
| 30 per second | 430 | 38 | 92% / 83% |
| 15 | 430 | 37 | 90% / 80% |
| **10 (used)** | **430** | **36** | 89% / 77% |
| 6 | 430 | 35 | 88% / 75% |
| 5 | 430 | 36 | 86% / 74% |
| 3 | 421 | 30 | 83% / 66% |

At 10 a second that is 466 of 468 (99.6%), and 465 also have the second before the release and the half second after the outcome inside the window. Of all labeled shots, found today or not, 481 of 484 broadcast and 39 of 44 fixed-camera releases are inside a window. The two misses are both jump shots in the outdoor courtside 4v4 video (`d253`, `52bb`): no hoop is boxed in either clip (the full analysis has none there either and leaves both outcomes unknown), and the full frame sees the small far ball too rarely on the way up for its rise to be followed: 0.4 s apart in one clip, twice in the whole flight in the other. A fixed camera whose hoop and ball are both too small for the full frame is the scan's blind spot; the frame loop sees them through its side crops and native crops, which the scan does not run. Counting side-crop balls where the baseline ran them, and following a ball across 0.5 s unseen, the simulation marks both. Lower thresholds (a rise of four diameters, balls from 0.25, 0.5 s unseen) also mark both, but they were found on these two clips and add three to four points to the share of the gym video inside windows, so they are not used. The dev clips are trimmed around one possession, so their coverage says nothing about speed; they are the recall test.

Removing every frame outside the windows from the same saved measurements, marking each window's start as a cut and rescoring (a replay, so the frame loop's trackers are not restarted at a window as a real run restarts them): on broadcast dev, shots found 430 → 430, false shots 40 → 40, shot type right 353 → 353, make/miss right 414 → 412 (two misses left unknown: clip-wide baselines such as the net-motion reference are computed over the analyzed frames only), distances measured 210 → 208 (the court is followed only in the window its calibration frame is in). On fixed-camera dev, 38 → 36 found (the two clips above, which have no mark at all), make/miss right 31 → 31, false shots 4 → 3. With 1.5 s after the last mark instead of 2.5 s, five make/miss calls were lost.

**Scan cost.** One detector call per scanned frame: 31 ms on an otherwise quiet machine (9,002 frames of the 1080p broadcast video in 283 s, MLX detector), which at 10 scanned frames a second is 0.31x real time, about a tenth of the full analysis. Skipping an unanalyzed 1080p frame in the decoder costs about 5 ms (1.4 ms at 720p), and the video is decoded three times (scan, frame loop, review video).

**Long continuous footage: full analysis against windowed.** Three-minute test videos cut from real continuous sources without re-encoding (`eval/staging/speed/windowed/videos/`), all run with the MLX detector and Core ML pose, automatic rim, no court calibration. A shot matches when the two runs release within 0.75 s; the shooter is the same when the two runs' shooter boxes at the release overlap by half.

| | NBA broadcast, moving camera (`broadcast_okc_180s`) | high-school game from the stands, fixed camera (`fixed_stands_180s`) |
|---|---|---|
| source | 180 s of one continuous broadcast feed (live play, free throws, close-ups; 42 camera cuts) | 180 s of one continuous wide shot from the top of the stands |
| scan marks | 61 ball at rim, 6 ball in basket, of 1,801 scanned frames | 14 ball at rim, 1 ball rising, of 1,801 |
| windows | 12, 85.7 s | 8, 51.0 s |
| frames given the full frame loop | 2,571 of 5,402 (47.6%) | 1,529 of 5,401 (28.3%) |
| shots, full analysis | 9 | 2 |
| shots, windowed | 9 | 1 |
| in both, same release time | 9 (all to the frame) | 1 |
| same make/miss call | 9 of 9 (7 made, 2 missed) | 1 of 1 (unknown in both) |
| same shot type | 9 of 9 | 1 of 1 |
| same shooter | 8 of 8 (neither run named one for the ninth) | neither run named one |
| only in the full analysis | none | 1, outside every window (below) |
| only in the windowed analysis | none | none |

The one shot the stands video loses is a "jump shot, outcome unknown" at 157.0 s. In its frames a player holds the ball in the corner and passes it on, and the ball the tracker follows then jumps to a detection at the top of the stands; it looks like a false shot, though nobody has labeled this video. Whatever it is, the scan could not have found it: from the top of the stands the full frame saw the ball on 4 of the 45 scanned frames around it, with no hoop boxed on those frames, while the frame loop's side crops and native crops saw it on nearly every one. Simulated from the full run's saved detections, adding the side crops to the scan still does not mark it (the ball neither rises nor reaches a hoop) and raises the frames inside windows from 28% to 62%, so the scan stays on the full frame. The same simulation with the full frame alone reproduced the real scan exactly (15 marks, the same 8 windows).

**Speed.** Every model call ran under the machine-wide GPU lock, one lock turn at a time. The machine was shared throughout (load average near 30), so per-frame costs are well above the usual 100-120 ms and moved between turns; read the ratios with the per-frame costs beside them.

| | broadcast | stands |
|---|---|---|
| full analysis, wall time | 1,312 s (7.3x real time) | 811 s (4.5x) |
| its frame loop per frame | 213 ms | 143 ms |
| windowed analysis, wall time | 572 s (3.2x real time) | 354 s (2.0x) |
| of which the scan | 87 s (48 ms per scanned frame) | 53 s (29 ms) |
| its frame loop per analyzed frame | 162 ms | 130 ms in the first turn |
| review video | 144 s full, 59 s windowed | 32 s full, 26 s windowed |
| measured speedup | 2.3x | 2.3x |
| speedup at one per-frame cost | 1.8x | about 2.9x |
| share of frames in the frame loop | 47.6% | 28.3% |

How these were taken, since the lock allows turns of under ten minutes. The broadcast windowed run was one turn. The broadcast full run took three turns, giving the lock up between frames and taking it again; time waiting for the lock is left out. The stands runs were split with the frame ranges handed to the analyzer in place of the scan's windows: the windowed arm as the scan plus the first seven windows in one turn and the eighth window in another, the full arm as three ranges of 65-70 s overlapping by 10 s, with each shot taken from the range whose middle holds it and the summed time scaled by 5,401 / 6,001 for the frames analyzed twice. "At one per-frame cost" removes what the sharing and the splitting added: for the broadcast it prices the full run's frame loop at the windowed run's 162 ms a frame; for the stands it drops the second windowed turn's repeat of the decoder skip through the first 4,980 frames (its 190 frames took 92 s) and prices those frames at the first turn's 130 ms.

The gain is the share of frames skipped, less the scan (about 0.3x real time on a quiet machine, a tenth of the full analysis) and the decoder's walk over skipped frames. Continuous NBA play puts a shot every 20 s and nearly half the frames in windows, so it gains less than two times. The fixed camera's footage gained more. Neither test video has a timeout, a half-time or a warm-up in it; those are skipped whole, so a full recording should gain more than these slices, which has not been measured.

**Limits and what is not proven.**

- Fixed cameras far from the court are the scan's weak side. It reads only the full frame, where a far ball is a few pixels: two of the 38 fixed-camera dev shots found today are outside every window, and on the stands video the scan marked 15 frames in three minutes. A shot there is found when the ball is seen at a boxed hoop or rising; a shot whose ball the full frame barely sees is missed, and the report cannot say that it was. Running the side crops, or a native crop at each steady hoop, in the scan is the remedy to try next; in simulation the side crops found one of the two dev misses (both with a 0.5 s follow gap), and on the stands video they doubled the frames in windows.
- Only two long videos were compared end to end, three minutes each, with 9 and 2 shots; a third (a gym camera above one basket) was scanned but not compared. A slice of a real broadcast and a slice of a real game; no concatenated clips, no labels, no practice session, nothing longer than three minutes, and no 720p or 60 fps footage end to end. A 30-60 minute video has not been run: its memory use, its review video and its scoring time across a hundred windows are untested.
- Thresholds were chosen on the dev sets and on the two test videos' scans: the ball-in-basket floor of 0.4 (one dev shot needs it below 0.5), the ball-to-rim size range, the still-ball rule (seen acting on one video) and the paddings. None has been checked on a holdout.
- The dev replay does not restart the frame loop's trackers at a window; the two long videos do, and agree, but that is 10 matched shots.
- Clip-wide quantities are computed over the analyzed frames only: the net-motion baseline, the make/miss model's clip context, the hoop chosen per window. Two dev make/miss calls became unknown that way.
- Court calibration with windows was not run. A fixed camera keeps its calibration across windows and a moving camera's reaches only the window its calibration frame is in (as it reached only one camera shot before); the automatic calibration takes its sample frames from inside windows. Distances on long footage are unmeasured.
- The web page and the client report map source times into the windowed review video; that was tested as arithmetic, not in a browser.
- Skipped frames are still decoded (about 5 ms each at 1080p on the loaded machine, three passes). Seeking past long gaps would save most of that but was not tried, because frame-exact seeking is not guaranteed for every file.

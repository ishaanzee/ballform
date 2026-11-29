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

## form mode and the player match

Both run two models on every analyzed frame: the basketball detector on the GPU (MLX, about 28 ms a call) and MediaPipe pose on the CPU (XNNPACK), shown the part of the frame around the shooter. Form mode uses the lite pose model, the player match the heavy one its templates were measured with. Until 2026-11-28 the two ran one after the other on the frame loop's thread.

**Where the time went** (2026-11-28, 30 s clips of 900 analyzed frames, cProfile and per-stage timers, on a machine other jobs were also using; on an idle one the same form job took 42.1 s, 37.5 s of it the frame loop):

| stage | form mode, 03N_a | player match, U3A_a |
|---|---|---|
| basketball detector, per frame | 25.6 s (27 ms) | 32.8 s (36 ms) |
| MediaPipe pose, per frame | 7.7 s (8.5 ms, lite) | 48.9 s (54 ms, heavy) |
| net flow at the rim | 1.3 s | not separated |
| decoding | 1.0 s | 0.7 s |
| colour conversions, crop, ball and shooter choice | 0.3 s | not separated |
| hoop search before the loop (6 seeks and 6 full frames, then 36 zoomed tiles when those show no steady hoop) | 1.3 s with the tiles | 0.5 s without |
| scoring | 2.4 s, 1.9 s of it the rep finder's running median | 2.2 s, 1.9 s of it the same median |
| signatures and camera tilt (the match itself takes milliseconds) | | 2.4 s, 1.9 s of it the same median again |
| review video | 2.0 s | 2.3 s |
| whole job | 44.2 s under the profiler | 107.5 s |

The detector was about 60% of a form job and 70% of its frame loop, and nothing else ran while it did. The match is slower for one reason: the heavy pose model costs six times the lite one on the CPU, and it too waited for the detector. A `sample` of the process shows the CPU side as XNNPACK kernels and little else; decoding, colour conversion and cropping are a few percent.

**What changed, all without changing a measurement** (`app/form_loop.py`):

- The detector reads ahead on its own threads while the pose model reads the current frame, and frames are decoded on another thread. Two detector sessions take alternate frames, two frames ahead (the second session is the one game mode prefetches with): a single session leaves the GPU idle while its call is on the CPU. Frames are consumed in source order and every detector call sees the image it saw before, so the frame loop's measurements (ball, poses, rims, net flow) are bit for bit the same ([form-validation.md](form-validation.md) lists the clips this was checked on). A frame now costs what the detector costs; with one session the loop stands waiting for it 13 to 18 ms of every frame, which is how much slower the pose model could be before it mattered. The decoding thread was not timed on its own: it can only matter when the loop is not waiting for the detector, as in a second job on a clip. `BALLFORM_FORM_DETECTORS=1` uses one session; `BALLFORM_FRAME_PIPELINE=1` goes back to one model at a time.
- The rep finder's running median is one array operation instead of one call per frame: scoring fell from 0.7 s to under 0.1 s (from 3.6 s to 0.2 s while the machine was loaded).
- A second job on the same file in the same server process (the player match after the form review, the other shooting hand, a rim marked after a first look) reads the detector's objects back instead of running the detector again, and skips the hoop search. The file is recognised by its SHA-256, one clip is kept, in memory only. `BALLFORM_FORM_REUSE=0` turns it off.

Reports record this under `performance.form_loop`: the number of detector sessions, detector and pose seconds (work on separate threads, which overlap), the seconds the loop waited for the detector, and frames reused or skipped.

**Measured.** Every timing below was taken under the machine-wide GPU lock, but on a machine whose CPU other jobs were using, heavily for most runs (12 cores; the load average is given with each table). Where it was loaded the seconds are upper bounds and the ratios are what to read. Before and after ran as alternating pairs, each code version in its own warm process.

Form mode, whole 30 s clips, each pair on its own row (load average 7 to 60):

| clip | job before | after, one detector session | after, two sessions (the default) | frame loop before / one session / two | load average during: before / one / two | measurements |
|---|---|---|---|---|---|---|
| 03N_a, 1280×720 at 30 fps | 42.5 s | 29.6 s, 1.44x | 26.4 s, 1.61x | 37.9 s / 25.8 s / 22.6 s | 14 / 13 / 10 | identical |
| 03N_a, 1280×720 at 30 fps | 69.5 s | 42.6 s, 1.63x | not run | 54.1 s / 29.8 s | 55 / 58 | identical |
| U3A_a, 1280×720 at 30 fps | 44.2 s | 34.1 s, 1.30x | 37.0 s, 1.20x | 40.7 s / 25.9 s / 26.1 s | 7 / 13 / 54 | identical |
| U3A_a, 1280×720 at 30 fps | 61.3 s | 41.9 s, 1.46x | not run | 46.8 s / 29.7 s | 60 / 55 | identical |
| qU4_b, 1920×1080 at 30 fps | 62.4 s | 32.1 s, 1.95x | 29.8 s, 2.09x | 53.0 s / 25.6 s / 23.2 s | 52 / 33 / 24 | identical |
| qU4_b, 1920×1080 at 30 fps | 78.2 s | 44.7 s, 1.75x | not run | 52.5 s / 29.6 s | 48 / 54 | identical |
| FSa_a, 1920×1080 at 60 fps | 48.0 s | 32.2 s, 1.49x | 29.2 s, 1.65x | 40.6 s / 25.8 s / 22.8 s | 15 / 12 / 9 | identical |
| median of the pairs | | 1.49x (1.30 to 1.95), 7 pairs | 1.63x (1.20 to 2.09), 4 pairs | | | |

Form mode, the first 8 s of four clips, so that several pairs fit in one hold of the lock (3 to 4 pairs a clip for the overlap, 3 to 4 for the second session, 2 to 3 for the second job; load average 29 to 122; the measurements were identical in every run; seconds are medians, the ratio is the median of the paired ratios):

| 8 s cut | before | after, one detector session | after, two sessions (the default) | second job on the clip | frame loop, ms a frame: before / one session / two / second job |
|---|---|---|---|---|---|
| 03N_a, 720p at 30 fps | 16.9 s | 12.1 s, 1.42x | 10.8 s, 1.57x | 7.0 s, 2.44x | 50 / 33 / 28 / 19 |
| U3A_a, 720p at 30 fps | 17.1 s | 11.7 s, 1.46x | 10.6 s, 1.59x | 6.7 s, 2.72x | 51 / 34 / 28 / 18 |
| qU4_b, 1080p at 30 fps | 16.9 s | 13.2 s, 1.46x | 13.8 s, 1.44x | 8.0 s, 2.56x | 50 / 33 / 28 / 19 |
| FSa_a, 1080p at 60 fps | 17.8 s | 12.1 s, 1.43x | 12.1 s, 1.49x | 7.8 s, 2.83x | 51 / 32 / 28 / 16 |
| all pairs (median) | | 1.43x over 13 pairs | 1.53x over 13 pairs | 2.82x over 9 pairs | |

With one session the frame loop went from the detector's time plus the pose model's to the detector's alone, about 1.5x; the job gains less (1.42 to 1.46x by clip) because the hoop search and the review video are untouched. A second job on the same clip does not run the detector at all and is bound by the pose model: 16 to 19 ms a frame, and the job is 2.4 to 2.8x as fast as the first one was before.

The pairs taken while the machine was nearly idle (load average 9 to 15) are the ones to compare with the 42.1 s baseline of 2026-11-28: 03N_a took 42.5 s before, 29.6 s with one session and 26.4 s with two (frame loop 37.9, 25.8 and 22.6 s); FSa_a took 48.0 s before, 32.2 s with one session and 29.2 s with two (frame loop 40.6, 25.8 and 22.8 s). The second detector session is worth the difference between the last two numbers: on the nearly idle machine the frame loop went from 28.7 to 25.2 ms a frame on 03N_a and 28.7 to 25.3 ms a frame on FSa_a, and on the 8 s cuts with the CPU contended from 32 to 34 ms a frame to 28 ms (the job from 1.43x the old one to 1.53x). The detector gives the same objects from either session, and the measurements were identical in every run.

The player match is bound by the heavy pose model, so it gains the detector's share and no more, and the second detector session does nothing for it. How much that share is depends on what else the CPU is doing: on the 8 s cuts the pose model took 60 to 195 ms a frame against the detector's 36 to 45 ms:

| 8 s cut, player match | job before | job after | frame loop, ms a frame: before / after | measurements |
|---|---|---|---|---|
| U3A_a, 720p at 30 fps | 63.1 s | 54.9 s, 1.15x | 224 / 199 | identical |
| qU4_b, 1080p at 30 fps | 74.8 s | 54.5 s, 1.37x | 239 / 174 | identical |
| FSa_a, 1080p at 60 fps | 78.8 s | 80.2 s, 0.98x | 240 / 276 | identical |
| HAz_a, 720p at 30 fps | 25.9 s | 19.0 s, 1.36x | 97 / 70 | identical |
| all pairs (median of 4; range) | | 1.26x (0.98 to 1.37) | | |

Whole 30 s clips in the player match, at a load average of 25 to 56:

| clip | pairs | job before | job after | frame loop, ms a frame: before / after | pose model, ms a frame: before / after | load average during: before / after | measurements |
|---|---|---|---|---|---|---|---|
| U3A_a, 1280×720 at 30 fps | 1 | 195.1 s | 56.0 s, 3.48x | 205 / 58 | 167 / 57 | 56 / 25 | identical |

Read the pose column before the ratio: where the pose model ran at different speeds in the two runs of a pair, the load changed between them and the ratio is not the change's. What holds in every run is the structure: after the change the frame loop costs what the pose model costs, and before it cost that plus the detector's 36 to 45 ms.

**An option that trades accuracy: `BALLFORM_FORM_IDLE_STRIDE=2`.** While the shooter's arms and the ball have been below the shoulders for half a second, the detector reads every second frame; the pose model still reads every frame, and the first frame with an arm or the ball above the shoulders, no pose or no ball seen puts the detector back on every frame (`form_loop.IdleSchedule`). It runs with one detector session, as it was measured. On the 15 validation clips it skipped 9% of the detector's frames (0 to 22% by clip: they are dense, a shot every 3 to 7 s; a session with a walk to the ball between shots has more to skip). 59 of the 60 shots were still found and none added: the one lost is the only shot found on 0v7_a, the clip where adults nearer the camera are measured instead of the child. No make/miss call changed, 4 release times moved by a frame, and elbow or upper-arm angles moved on 14 of 47 shots (90th percentile 2.7° and 1.5°, largest 11.9° and 12.1°; shot by shot in [form-validation.md](form-validation.md)). Its time was not measured separately; it can save at most the share of detector frames it skips. It is off by default.

**Measured and not adopted:**

- *Detector on every second frame throughout* (pose on every frame): half the detector calls, but the ball is then placed between detections by interpolation and the pose crop follows a box half as fresh: on 11 clips 2 of 44 shots were lost and 1 added, 5 make/miss calls were lost, the release moved on 28 of 42 shots (median 0.03 s, largest 0.19 s) and the elbow angle at release on all of them (median 11.8°, 90th percentile 47°).
- *15 analyzed frames a second*: half of everything, and the release is then known to 0.07 s. On the 15 clips: 3 false shots where there were none, 2 shots lost and 5 added, 50 releases within 0.1 s instead of 55, elbow angle at release moved by a median of 13.7°.
- *Skipping the pose model* on frames where nothing is being shot: the pose model is no longer on the critical path (the loop waits for the detector 10 to 15 s a clip), so this saves nothing in form mode, and the rep finder reads every frame's pose.
- *Batching two or three frames into one detector call*: 37.5 to 41.7 ms a frame against 44 ms one at a time on the loaded machine, but the batched outputs differ from single calls (by about 1e-6), so results would no longer be reproducible against the one-at-a-time path.
- *MediaPipe's GPU delegate* for the heavy model: 24.6 ms a frame against 100 to 146 ms on the CPU, both on the loaded machine, with landmarks 0.9 px from the CPU's at the median, 3.7 px at the 95th percentile and 70 px on single frames (120 frames of a 720p clip). It needs four-channel images and a GL context, which the server process avoids on purpose, and it puts the pose model on the same GPU as the detector: about 28 + 25 ms a frame, which is what the heavy model costs on a quiet CPU beside the detector anyway. Its effect on the match's measurements was not scored. Not adopted.
- *Two heavy pose models side by side*: one inference does not use all the cores (two at once gave 61 ms a frame of throughput against 139 to 146 ms for one, on the loaded machine), but the pose model follows the person from frame to frame, so a clip can only be split in time, and the second half would start without the first half's shooter and tracking state. Not built.
- *The full pose model instead of the heavy one* for the match: 28.5 ms a frame against 100 to 146 ms on the loaded machine, but its landmarks sit 5.3 px from the heavy model's at the median and 27 px at the 95th percentile on a 720p clip, and the templates were measured with the heavy model. Its effect on the match was not scored. Form mode already uses the lightest model (16.6 ms a frame in the same test).
- *The hoop search* costs 42 detector calls only when the full frames show no steady hoop, which is when its zoomed tiles are needed; when they do show one it stops after six. Nothing to skip without changing which hoop is found.
- *The review video* (2.2 s idle, decode, draw, hardware encode) is shared with game mode and was left alone.

Game mode is unchanged: four saved game jobs (two moving-broadcast, one elevated, one courtside) gave byte-identical observations, shots, game summaries and diagnostics with the code before and after.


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

The server loads the game pose model and both detector sessions once and reuses them for every job, instead of reloading them per analysis; Core ML otherwise spends about 12s preparing each detector session on every load. On startup it preloads and warms the default models in the background (about 10s); a job submitted during that time waits until preloading finishes. The models live in an analysis process beside the server (see [around the frame loop](#around-the-frame-loop)), so the server answers while they load. On the 10-second sample this cut a job from 80.1s to about 55s with identical observations. Set `BALLFORM_PRELOAD=0` to load models on the first job instead. Each report lists any models loaded during that job under `vision.models_loaded_this_job`.

Game pose can run on the Neural Engine while the basketball detector uses the GPU. Export the pose weights once:

```bash
YOLO_AUTOINSTALL=False uv run --with onnx --with onnxslim --with onnxconverter-common \
    python scripts/export_pose_coreml.py yolo26s-pose yolo26m-pose
```

This writes fixed-shape fp16 ONNX files to `models/`, which the app then uses automatically. fp16 matters: the Neural Engine only runs fp16 programs, and an fp32 model silently runs on the CPU at about the same speed as CPU-only. The exports fit 16:9 footage. Other aspect ratios keep using PyTorch pose call by call, so every input matches the original preprocessing. On the 10-second sample, frame processing fell from 45.0s to 30.0s and the job from 54.0s to 38.9s. The shot, make frame, shooter and defender were unchanged. fp16 keypoints moved the shot-space score from 97.9 to 97.4 (separation 2.997 vs 2.977 torso lengths) and changed which track ID labelled the same ball handler on 18 end-of-clip frames. Set `BALLFORM_POSE_BACKEND=torch` to use PyTorch/MPS pose, or `coreml` to fail rather than fall back. Reports record `vision.pose_backend` and any fallback.

Pose on the Neural Engine is now the slowest part of a frame, so one side crop also runs on the GPU. While the Neural Engine does the full view and the left crop, the GPU does the right crop with the same fp16 weights (about 16 ms instead of 20 ms). It only does this on frames where the GPU is not also running side-crop ball detection. Putting both side crops on the GPU, or using it on every frame, made the GPU the bottleneck, because the ball detector runs there too; on the four test clips that was no faster than before. With the split, frame processing fell by 9–14%. GPU and Neural Engine fp16 differ slightly: keypoints moved by 1 px at the 95th percentile and 2–3 px at the 99th. Ball handlers, shots, shooters, defenders and outcomes were unchanged. One shot-space score moved from 91.3 to 89.8 (separation 2.714 vs 2.680 torso lengths). Set `BALLFORM_SIDE_POSE_UNITS=CPUAndNeuralEngine` to keep all three passes on the Neural Engine. Reports record `vision.side_crop_pose_units` and `diagnostics.parallel_pose_frames`.

The review video is decoded, drawn and encoded once, after analysis. It used to be encoded three times: an MPEG-4 file during the frame loop, a second one with the review overlays, and a final H.264 copy. The overlays are now drawn on freshly decoded source frames and piped straight into ffmpeg's VideoToolbox hardware encoder (`h264_videotoolbox`, constant quality 65). If that fails, it falls back to libx264, and without ffmpeg to OpenCV's MPEG-4 writer. The report records `performance.review_video_encoder`. VideoToolbox at that setting matched libx264 CRF 22 closely (SSIM 0.985 vs 0.988 against the source), with larger files (14 MB vs 11 MB on the reference clip). The video step fell from about 4.4 s to 1.5 s, and frame processing lost the per-frame MPEG-4 write. Observations, shots and the drawn overlays were identical.

Together, on the four 7.5–10 s broadcast test clips with a detected rim, a job fell from 28.4, 19.0, 22.1 and 27.6 s to 20.5, 14.2, 16.7 and 21.3 s. On the reference clip with a marked rim it fell from 32.8 s to 25.0 s (two runs each).

The frame loop now overlaps consecutive frames, with byte-identical results. A game-mode frame needs pose passes on the Neural Engine (two, or three while the GPU runs side ball crops), the detector and a pose pass or ball crops on the GPU, and CPU work on the loop's own thread: the frame's Lab conversion, jersey and body-region colours, tracking and net flow. Before, on the 10-second sample (93 ms a frame in that run, with other jobs on the machine), that thread spent 76 ms of each frame inside detection, nearly all of it waiting for pose inference, and then 17 ms on the CPU work with nothing queued on either accelerator; the Neural Engine and the GPU were each busy two thirds of the time. Now:

- A frame's detector crops and pose passes start as soon as the previous frame's poses and ball are known (`CourtVision.start`, then `finish`), and the previous frame's appearance and tracking are done while they run. What starting a frame reads (the previous ball, the hoops seen, the static-ball history, a camera cut) is settled by then.
- The full view and the left crop each have a Neural Engine worker thread. Measured alone, a frame without side ball crops took 45 ms with two workers against 57–63 ms with one. A frame with side ball crops is bounded by the GPU at about 90 ms either way.
- A reader thread decodes the video, makes the gray and Lab images and hands each frame to the detector, two frames ahead of the loop. Under a speed setting that chooses frames from what the earlier ones showed (`balanced`, `fast`), only the decoding runs ahead and the frames are chosen in order, so those settings analyze the frames they did before.
- Body-region colours are sampled for every player of a frame in one pass, and the jersey colour grouping works column by column: 4.9 ms of CPU a frame for both instead of 12.6. A frame's duplicate poses are merged from one overlap matrix.

Every pass runs on the compute unit it ran on before, so no result changes: `observations.json` and the report's shots, game summary and diagnostics were byte-identical before and after on 30 clips (20 broadcast, 10 fixed-camera; 6,175 analyzed frames, 32 shots). `BALLFORM_FRAME_PIPELINE=3` is what `auto` now selects with the MLX or Core ML detector; `2` keeps decoding and the two conversions on the loop's own thread, and `1` also runs the detector there. The report's `performance.frame_loop_thread_seconds` gives the loop thread's time per stage; `vision_finish` is its wait for the accelerators.

Timed as before/after pairs, each clip analyzed by both versions back to back in warm processes. On a quiet machine the 10-second sample's frame loop fell from 74.6 to 51.6 ms a frame and its job from 24.2 s to 17.4 s. A job took a median 0.76 of the time on 20 broadcast clips (0.64–0.81) and 0.83 on 10 fixed-camera clips (0.78–0.92); those gain less because side and source-resolution ball crops keep the GPU busy on most of their frames. Nearly all of this comes from the first two changes: the overlap took the loop to 0.82 of its time and the second Neural Engine worker to 0.92 of that. The reader thread and the cheaper appearance work measure the same on a quiet machine (the reader thread about 1% slower; `BALLFORM_FRAME_PIPELINE=2` turns it off) and count when other work competes for the CPU: on a busy machine (twelve busy-loop processes on top of other jobs, load average over 120) three clips took 0.46, 0.51 and 0.61 of the time, and 0.52, 0.88 and 0.60 without the reader thread. The GPU is now in use 97–99% of the frame loop and the Neural Engine 53–65% (each was about two thirds before), so what is left is GPU work. Queuing the next frame's Neural Engine passes before its turn was also measured, and dropped: 2% slower on a quiet machine.

Merged with the work around the frame loop, the form-mode loop and the speed settings (2026-11-29), the same six clips three times each took a median 0.77 of the time (the 10-second sample 24.4 s to 17.8 s, 75.3 to 53.3 ms a frame), 22 game clips and three form-mode clips gave identical output with the default setting, and `balanced` and `fast` gave the same output with and without the overlap on six clips (the sample: 16.3 s to 11.4 s and 11.6 s to 8.1 s).

Automatic court calibration used to stop waiting for its fits as soon as those still running could not overturn the acceptance, so which frame's calibration was kept depended on how long the frame loop took: with the faster loop a 7-second clip could end with three of ten fits unfinished where the slower loop had none, and one clip of four kept another frame (release height 8.0 against 8.5 ft). It now waits for every sampled frame's fit, up to the same 30 s, so the result does not depend on the loop's speed: with that, the four clips' `court.json`, calibration and shots are identical before and after the overlap. On a quiet machine the wait was 0.01 s on all four (the fits were done when the loop ended; jobs took 0.76-0.78 of the time), and 5.5 s on one of them while other jobs had the load average near 100 (48.6 s against 43.2 s with the early stop and 73.4 s before the overlap). `BALLFORM_COURT_EARLY_STOP=1` brings the early stop back. The timing tables, the per-change measurements and the comparisons are in `eval/staging/speed/lossless-frame-loop.md` (not committed).

The ball-handler highlight is decoded after all frames are analyzed rather than frame by frame. Each tracked player, plus "nobody", is scored on every frame from wrist contact with the ball, a low ball beside the body (mid-dribble), and the basketball detector's player-in-possession class. The most consistent sequence over the whole clip wins (`app/possession.py`). Keeping a handler is free. Picking up a loose ball is cheap, so a catch-and-shoot still registers. Taking the ball from another player costs more, so a few frames of a defender's hand near the ball do not relabel the dribbler. Future frames also let passes switch on the catch, and the handler ends while a shot or pass is in flight. `observations.json` keeps the previous frame-by-frame result as `handler_online`, and `BALLFORM_HANDLER=online` restores it for the review video.

Wrist contact counts in full only when the ball is within about 0.4 torso lengths of a wrist, and fades to nothing at 0.9. A loose ball bouncing past a player's hand in the image, such as after a make, therefore no longer reads as possession. When two hands are near the ball, the clearly closer one takes the credit. Players the detector sees but pose estimation misses, usually because a teammate or defender hides them, also compete for the ball. When one of them is holding it, the highlight shows nobody rather than moving to the visible neighbour.

After all frames are analyzed, player tracks are stitched within each camera segment. The frame-by-frame tracker can split one player into several IDs when the ball or arms hide the jersey colour it matches on, or when the player crouches. Two fragments join when they never appear on the same frame and every switch between them is a short, plausible continuation: at most 0.5s, a small jump and a similar body scale. Stitching is deliberately conservative. A missed join leaves a duplicate label, but a wrong one would swap two players. Player labels in the review video are drawn after stitching, and reports record the count under `diagnostics.tracks_stitched`. Longer losses, and tracks that changed player, are handled afterwards ([player identities](player-identity.md)). A camera cut is confirmed one sampled frame late, so the cut's first frame is now re-tracked with fresh IDs instead of carrying the previous shot's.

You can experiment with other local Ultralytics checkpoints:

```bash
export BALLFORM_YOLO_MODEL=/path/to/model.pt
```

Form mode reads the ball and the rim from the basketball detector as game mode does; `BALLFORM_YOLO_MODEL` puts it back on a generic checkpoint with a rim sampled from 15 frames, which is also the fallback when the detector cannot be loaded. The replacement ball model needs COCO class 32 (`sports ball`). A bigger generic checkpoint is not automatically better on NBA broadcasts or pickup footage, so compare its annotated output before trusting it.

## around the frame loop

What a person waits on besides per-frame inference: the server coming up, the upload, the stages after the last frame, the page noticing a result, and the development tools. All of this was measured on 2026-11-28 while other jobs kept the machine busy (load averages of 45 to 180 on 12 cores), so the absolute times are several times those of an idle machine. Most comparisons ran the old code and the new in turn under the same load (the tables say which did not), and accelerator work held the shared GPU lock. Every change here leaves results as they were; how that was checked is given with each. The tables are in `eval/staging/speed/everything-else/`.

**The analysis runs in its own process** (`app/worker.py`). The server's request threads share Python's interpreter lock with everything else in its process, and creating an ONNX Runtime session holds that lock from start to finish: while the three Core ML pose sessions loaded, a second thread ticking every 5 ms got no time for 1.57 s, 1.97 s and 0.56 s in a row (4.2 of the 6.8 s the warm preload took). A request arriving then waits for the rest of that session (stalls of 1.6-2.6 s had been seen that day; the two server runs here saw 0.55 s and 0.74 s), and the analysis itself, which is Python between model calls, competed with every request for the same lock. Now the server hands each job to a child process that holds the models and reports progress over a pipe. The server no longer imports PyTorch, Ultralytics or MediaPipe, so it answers sooner: importing `app.main` took a median 9.0 s before and 0.8 s after in one set of seven starts of each in turn, and 7.0 s and 2.1 s in a second set an hour later (1.6 s before on a machine that was nearly idle). With real requests against a server started under the GPU lock, the old code then the new, the reference clip uploaded the moment the server answered and again once it was warm (load average about 100): the first request was answered 9.0 s after the process started before and 1.7 s after; the page and its script took 462 and 355 ms before, while the preload had the lock, and 3 ms each after; the slowest status poll of the whole run was 741 ms before and 383 ms after, with 73 and 52 polls of about 6,000 over 100 ms (on a machine that busy a poll is also simply late). The models were ready no sooner: the first result came 118 s and 122 s after start. Both servers wrote the same `observations.json`, `court.json` and result (timings aside) for the clip, four jobs in all; the review video's bytes differ from run to run with either code, because the hardware encoder's do. A failed analysis is raised again in the server with its type and message; if the process itself dies (a crash in native code, or killed for memory) that job fails with a message saying so and the next one starts a new process. It ends with the server, also when the server is killed. `BALLFORM_ANALYSIS_PROCESS=0` runs the analyzer inside the server as before. The preload itself is not shorter: 4.2 of its 6.8 s is Core ML session creation, which cannot overlap on threads for the reason above.

**Uploads are written once.** The framework parsed the multipart body into a temporary file, handing every 64 KB to a thread, and the server then copied that file into the job folder 1 MB at a time. `POST /api/jobs` now reads the request as it arrives and writes the video straight into its job folder. A 189 MB clip sent from the same machine took 11.3 s before (9.5-11.9, three uploads) and 2.0 s after (1.7-2.1); the 9 MB reference clip 0.25 s and 0.06 s. Side by side in one process, three runs of each in turn: 2.6-3.2 s against 0.6-0.8 s. The file on disk is the file sent, byte for byte. The options are checked as before and a refused upload leaves nothing behind.

**Seeks.** `capture.set(cv2.CAP_PROP_POS_FRAMES, n)` is exact but makes the decoder start again from the keyframe before `n`. On a 7 s 1080p60 broadcast clip, ten seeks spread over the clip took 5.1 s, reading all 420 frames in order 2.2 s, and stepping over them without converting 1.3 s. `app/video.py` reads chosen frames by stepping forward over short gaps and seeking over long ones, timing both on the video in hand. On 45 labeled clips and five sampling patterns it returned the same pixels as a seek for all 1,755 frames, including the 17 past the end that neither can read, in 392 s against 1,033 s. It is used where the rim stages sample a clip (the fixed-camera hoop search and the fixed rim): on eight fixed-camera clips, with a detector stand-in so that only the reading is timed, the hoop search's six frames took a median 2.4-2.8 s a clip before and 0.9-1.9 s after, and the fixed rim's fifteen frames 6.7-6.8 s and 0.9-1.7 s (two rounds of each in turn), with the same frames shown to the detector. A marked rim tracked backward on a moving camera did one seek per frame; it now reads runs of frames (256 MB at a time) and hands them out last first: on two 420-frame broadcast clips with the rim marked two thirds of the way in, tracking took 198-441 s before and 37-99 s after (two rounds, about a quarter of the time in each), with the same box on every frame.

**The court is followed from one pass over the clip.** Following the calibrated court through camera motion (`app/camera_motion.py`) read the clip with ten seeks for the static graphics, one to the marked frame and one per 90 frames going backward: on twelve dev clips the seeks were 90 s of 177 s. The camera shot is now read once, in order, keeping the 960-pixel gray of each analyzed frame (half a megabyte each, at most 512 MB, beyond which the old path is used), and the forward and backward chains run on two threads. The same twelve clips took 80 s, with identical mappings on every frame (status, inliers and the homography's bytes). This stage was 12-13 s of a 67-73 s analysis on the busy machine (median 4.0 s of 28 s in the saved dev reruns). It is also the slow part of a first `ballform-eval --replay`: 64 dev clips with 8 workers took 227 s uncached before and 87 s after, 18 s cached either way, with the same summary and the same 108 shot rows.

**The review video uses three threads.** Decoding, drawing and the encoder's pipe each took about a third of the stage, and the first and last wait outside the interpreter lock. Frames are now decoded a few ahead of the drawing and written a few behind it, in the same order, and frames between analyzed ones are skipped without being converted. On three 7 s 1080p60 clips, three renders each, twice, old and new in turn under the GPU lock: a median 8.1 s before and 5.1 s after (the load average was about 150, which leaves threads little to gain; in the first of the two rounds the medians were 8.0 s and 4.2 s, in the second 8.2 s and 7.5 s). Every frame handed to the encoder is identical (SHA-1 over all of them, per clip).

**Together**, in the server comparison above, the warm job's stages outside the frame loop took 36.0 s before (court following 19.8 s, the rest of scoring 2.1 s, the review video 14.2 s) and 15.2 s after (8.4, 1.7 and 5.1 s). The job went from 101.6 s to 74.4 s, of which the frame loop, which this work does not touch, was 64.9 s and 58.4 s.

**The court fit builds its hypotheses as arrays.** `court_detect.propose` named each hypothesis's template lines in Python lists, one entry per hypothesis: on frames with many straight lines that was most of the time. The names are now built once and repeated as arrays, and two matrix inverses that did not change were taken out of the refinement loop. On 24 frames of eight dev clips the fit took 407 s before and 289 s after in total (median 11.8 s and 7.5 s a frame on the busy machine), and on the six rendered frames the tests use 135-176 s before and 84-121 s after. Every proposal is identical: landmarks, homography and diagnostics. In an analysis the fit already ran beside the frame loop and cost no time (0.03-0.05 s of waiting after the last frame); this helps the page's Auto-detect button, `scripts/auto_court_landmarks.py` (which now also fits `--workers` clips at once on the cores less two, instead of four) and the tests.

**Reruns can overlap, for little.** `ballform-eval --rerun` already loaded the models once for all clips. With `--overlap` it also starts the next clip's frame loop when the current one's is over, while the current clip follows its court, is scored and has its review video encoded; no model runs in any of that. Three dev clips took 160.8 s one at a time and 154.0 s overlapped (one run each way under the GPU lock, after the changes above had already shortened those stages), with the same result, `observations.json`, `court.json` and saved measurements for every clip. That is 4%, and each clip's recorded stage times then include the other clip's work, so it is off unless asked for.

**Smaller things.** The page polled a running job once a second, so a finished analysis waited half a second on average to be shown; it polls every 250 ms (a poll took 3-4 ms of the server's time). With a cleanup policy set, the scan of the job folders after each analysis (0.7-1.1 s for 981 jobs, 12 GB) ran before the next queued clip started; it has its own thread now. `uv run pytest -q` works in a fresh checkout without `--extra dev` (the development tools are also a dependency group); the suite, now 636 tests, is no quicker in one process (53, 80 and 82 s of CPU in three runs, against 56 s for the 615 tests before in one), but its tests are independent: `uv run --with pytest-xdist pytest -q -n 6` ran it in 90-92 s when one process took 237 s on the busy machine.

**Measured and left alone.**

- Model preload (6.8 s warm): bounded by Core ML session creation, see above. Caching ONNX Runtime's optimized graph might shorten it but could hand Core ML a different program, so it was not tried.
- Scoring and observations with the court map in hand: Python over every player on every frame (the floor trajectories' Kalman filter and smoother about 38% of it, `observations.json` about 12%). It was 1.7-2.1 s of the 74-102 s warm jobs above, and no single step dominates.
- The client report (0.5-0.8 s for three shots on the busy machine): three seeks into the review video, one per shot, too far apart to step between; reading them through `app/video.py` made no measurable difference, so it was left as it was.
- Whole-clip court calibration during an analysis: its worker pool starts and its fits run beside the frame loop; the wait after the last frame was 0.03-0.05 s.
- The labeling tools: scorebug OCR already reads frames in parallel processes and caches each frame's text, the cut scan and the play-by-play are cached, and contact sheets step through the clip rather than seek. On a staged 300 s broadcast video: cutting a 7 s clip 18-22 s (the x264 encode, whose settings define the clips), the cut check 2.3-3.7 s, an overview sheet 4.3-6.2 s, a release or rim sheet 1.6-3.2 s. Scorebug OCR and the play-by-play fetch were not timed: no full-game video is on disk and Apple Vision is not installed in the project environment.
- Entry points: `ballform-eval --help` 0.7 s, `ballform-report --help` 0.6 s, `ballform-share --help` 0.4 s, `ballform-clean-jobs --help` 0.1 s (medians of seven, busy machine); none imports a model library.
- What the page fetches: the result arrives inside the status poll that reports completion (22 KB), the court map is 20 KB (2-10 ms once the files are in the cache) and the video streams.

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

### looking ahead for shots (`lookahead=1`, 2026-12-04)

`balanced` and `fast` lose shots because full rate starts after a shot has been seen: the gather and release are read at the idle rate, and so is part of the flight (the shooting class fires at the release, full rate is held 0.3 s, and the loop is back at the idle rate until the ball nears the rim). The `lookahead` lever (`BALLFORM_SPEED_LEVERS=lookahead=1` on top of `fast` or `balanced`; off in every setting) decides before the frame loop gets there. `app/lookahead.py` (`Ahead`) reads the video 1.5 s ahead of the frame loop and runs the detector on the idle rate's frames as they are read. Each of those frames with a shooting class (jump-shot, layup-dunk, from 0.3) puts the loop at full rate from 0.5 s before it to 0.3 s after; each with the ball at a hoop (the long-footage scan's test, or the ball in `in_play`'s rim zone) from 1.5 s before to 0.3 s after. Elsewhere the loop runs at the idle rate, and `in_play`'s own switch stays on. No detector call is added (the detections made ahead are the loop's own for those frames, and the detector thread keeps running beside pose), and nothing is decoded twice; the cost is 1.5 s of analyzed-rate frames held in memory (46 frames: about 290 MB at 1080p).

On dev (344 clips, 484 shots), rerun with the models (`mlx` detector, `coreml` pose on every clip), `balanced` rerun on the same code beside it:

| setting | frames analyzed | time | found | found and called right | make/miss right of found | false shots |
|---|---|---|---|---|---|---|
| `accurate` | 100% | 1.0x | 430 | 414 | 414/430 | 40 |
| `balanced` | 72% | 1.53x (1.27-1.82) | 421 (+1/-10, p 0.012) | 405 (+2/-11, p 0.022) | 405/421 | 40 (4 gone, 4 new) |
| `fast` (replayed, as in the table above) | 53% | 2.22x (1.57-3.21) | 416 (+3/-17, p 0.003) | 398 (+3/-19, p < 0.001) | 398/416 | 41 (6 gone, 7 new) |
| `fast` with `lookahead=1` | 77% | 1.68x (1.12-3.17) | 429 (+0/-1, p 1.0) | 414 (+1/-1, p 1.0) | 414/429 | 39 (1 gone) |

Time is the whole job on the same three clips as above, three rounds each in one warm process with the order alternating, under load from other jobs; there is nothing to add for the look-ahead, which runs inside the frame loop. Per clip the look-ahead ran 1.34x and 1.12x on the two clips with shots (`balanced` 1.55x and 1.27x, `fast` 2.18x and 1.57x) and 3.17x on the one without (`balanced` 1.82x, `fast` 3.21x): time follows the frames analyzed, as before. No setting called a miss a make. Rerunning the frame loop from the saved default runs gave the same counts as the models did, for the look-ahead and for `balanced`.

The four blind broadcast holdouts pooled (222 clips, 304 shots, as for the settings above), scored once with the setting frozen, summary-only, by rerunning the frame loop from the saved default runs; on dev that rerun reproduced the run with the models shot for shot (and `accurate` 430 / 414 / 40), and on the holdouts the same code reproduced the three rows of the settings table:

| setting | frames analyzed | found | found and called right | false shots | misses called made |
|---|---|---|---|---|---|
| `accurate` | 100% | 255/304 | 229/304 | 37 | 4 |
| `balanced` | 71% | 250 (+3/-8, p 0.23) | 226 (+4/-7, p 0.55) | 35 (4 gone, 2 new) | 6 |
| `fast` | 53% | 242 (+5/-18, p 0.011) | 220 (+8/-17, p 0.11) | 36 (5 gone, 4 new) | 6 |
| `fast` with `lookahead=1` | 76% | 255 (+0/-0) | 228 (+0/-1, p 1.0) | 36 (1 gone) | 4 |

So the look-ahead keeps the shots, on dev (`balanced` loses 10 and `fast` 17; it loses 1) and on the holdouts (8 and 18; none), and is not as fast as `balanced` on clips of one possession, where it analyzes 76-77% of the frames against 71-72%. It is as fast as `fast` where no shot is near. It is not a setting: it has not been run on full games, and on clips it sits between `accurate` and `balanced` in time.

The one shot still lost (`76d9081679f1` at 3.4 s, a miss whose make/miss call `accurate` does not get either): the shooting class is first seen ahead at 3.2 s and the ball at the hoop at 4.0 s, so full rate starts at 2.5 s, and the gather before that is read at 7.5 fps. A 2.0 s lead before the hoop finds it, for 83-86% of the frames.

What was tried, on the 39 dev clips (61 shots) where `balanced` or `fast` changes anything, by rerunning the frame loop from the saved default runs (as above; the marks computed from the saved full-frame detections equal a real 640 scan's on 39 of 39 clips):

| variant (7.5 fps idle unless it says) | frames | found (of 54) | found and called right (of 49) |
|---|---|---|---|
| `balanced` / `fast` | 72% / 53% (all dev) | +1/-10, +3/-17 | +2/-11, +3/-19 |
| shooting-class marks only, 0.5 s before to 1.5 s after | 65% (5 fps idle) | +0/-6 | +0/-6 |
| shooting-class marks only, from 1.0 / 0.5 / 0.3 s before | 68% / 62% / 59% | +1/-7, +1/-9, +1/-10 | |
| ball-at-hoop marks only, 2.0 / 1.5 / 1.0 s before | 83% / 79% / 74% | +0/-0, +0/-2, +0/-2 | +1/-1, +1/-2, +1/-2 |
| both; hoop lead 2.0 s, class lead 1.0 s | 86% | +0/-0 | +1/-1 |
| both; hoop lead 1.5 s, class lead 0.5 s (**chosen**) | 79% | +0/-1 | +1/-1 |
| both; hoop lead 1.0 s | 75-77% | +0/-2 to -3 | +1/-2 to -3 |
| shooting-class marks only, with `in_play`'s own switch off | | +2/-12 | |
| 5 fps idle, hoop lead 1.0 / 0.5 s | 78% / 74% | +0/-1, +0/-2 | +0/-3, +0/-4 |
| 3 fps idle, hoop lead 0.5 s | 71% | +0/-4 | +0/-7 (p 0.016) |
| 15 fps instead of full rate in the stretches before a ball at a hoop (2.0 s) | 69% | +0/-6 | +1/-8 (p 0.039) |

- **The lead before a ball at a hoop is what finds the shots, and it is what costs.** A broadcast ball is near some rim much of the time: the hoop marks with no lead already cover about half of the dev frames, and 1.5 s before each brings the setting to 77%. Shooting-class marks alone are cheap and not enough (the class does not fire on every shot, and not on the idle rate's frames of every one that it fires on).
- **A lower idle rate saves nothing here and costs make/miss calls**: with the stretches planned, 5 fps analyzed as many frames as 7.5 and lost 3-4 calls of 49.
- **A separate scan pass before the frame loop was built first and dropped.** It chose the same frames, but the detector running alone cost 7.1 s on a 10 s clip that takes 47 s in full (71 ms a scanned frame against the frame loop's detector overlapping pose), even with every scanned frame's detections reused by the loop: 1.17x where `balanced` ran 1.42x in the same process. A scan at a smaller detector input (the variable-size port, 448 / 384: 21 / 18 ms a frame against 37) cannot be reused and missed 38% / 55% of the hoop marks and 48% / 60% of the class marks of the 640 scan on the same frames, so it was not scored.

## long footage: scan first, analyze the windows

A full game or a practice session used to get the whole frame loop on every frame: about 3.5x real time, so a 30-minute video took close to two hours. Game-mode footage from the moving camera profile of `BALLFORM_WINDOWED_MIN_S` seconds or more (default 120) is now scanned first, and the frame loop runs only where the scan saw a shot could be (`app/windows.py`). The fixed profiles (courtside, elevated) are analyzed whole unless `BALLFORM_WINDOWED=1` asks for windows: on the two fixed test videos below the windowed result kept 15 of the 17 shots the full analysis found, against 9 of 9 on the broadcast one, because the scan reads only the full frame. Shorter clips do not run any of this: four labeled clips (two broadcast, two fixed-camera) gave byte-identical `observations.json`, the same `result.json` apart from timings and review videos that decode to the same frames before and after the change. `BALLFORM_WINDOWED=0` analyzes every frame of any video, `=1` scans a clip of any length and any profile. Windows work with the overlapped frame loop and with the `balanced` and `fast` speed settings (the scan and the window starts follow the setting's frame rate; the review video shows the idle-rate frames inside the windows).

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

| | NBA broadcast, moving camera (`broadcast_okc_180s`) | high-school game from the top of the stands, fixed (`fixed_stands_180s`) | gym camera above one basket, fixed (`fixed_gym_180s`) |
|---|---|---|---|
| source, 180 s each | one continuous broadcast feed: live play, free throws, close-ups, 42 camera cuts | one continuous wide shot of the whole court | one continuous wide shot, the near hoop large, the far hoop small |
| scan marks, of 1,800 scanned frames | 61 ball at rim, 6 ball in basket | 14 ball at rim, 1 ball rising | 79 ball at rim, 43 ball rising |
| windows | 12, 85.7 s | 8, 51.0 s | 8, 89.5 s |
| frames given the full frame loop | 2,571 of 5,402 (47.6%) | 1,529 of 5,401 (28.3%) | 2,682 of 5,396 (49.7%) |
| shots, full analysis | 9 | 2 | 15 |
| shots, windowed | 9 | 1 | 16 |
| in both | 9, released on the same frame | 1, same frame | 14, within 0.04 s |
| same make/miss call | 9 of 9 | 1 of 1 (unknown in both) | 12 of 14 |
| same shot type | 9 of 9 | 1 of 1 | 14 of 14 |
| same shooter, where both name one | 8 of 8 | neither names one | 10 of 10 |
| only in the full analysis | none | 1, outside every window | 1, outside every window |
| only in the windowed analysis | none | none | 2, both inside windows |

So 24 of the 26 shots the full analysis found are in the windowed result (92%), all 9 on the broadcast and 15 of 17 on the two fixed cameras, which is below the 99% the scan reaches on the dev clips. What the differences are:

- **Stands, 157.0 s, full only**: a "jump shot, outcome unknown". In its frames a player holds the ball in the corner and passes it on, and the tracked ball then jumps to a detection at the top of the stands; it looks like a false shot, though nobody has labeled this video. The scan could not have found it either way: from the top of the stands the full frame saw the ball on 4 of the 45 scanned frames around it, with no hoop boxed on those frames, while the frame loop's side crops and native crops saw it on nearly every one.
- **Gym, 32.2 s, full only**: a jump shot at the far hoop, released one second after a window ended. The far hoop is never boxed, so only a rising ball can mark it, and the full frame saw the far ball on only a few scanned frames, rising about 2.6 of its diameters between them. (The full analysis calls it made, apparently from a still "ball" its crops read in the near hoop's empty net.)
- **Gym, windowed only**: a second attempt 0.3 s after a matched layup at 164.6 s, and a jump shot at 176.7 s. Both are inside windows, so they come from tracking starting over at the window, not from the scan. The same goes for the two make/miss calls that differ: one unknown became made, one made became unknown.

Adding the side crops to the scan was simulated on the stands video from the full run's saved detections: it still does not mark the 157.0 s shot (the ball neither rises nor reaches a hoop) and raises the frames inside windows from 28% to 62%, so the scan stays on the full frame. The same simulation with the full frame alone reproduced the real scan exactly (15 marks, the same 8 windows).

**Speed.** Every model call ran under the machine-wide GPU lock, one lock turn at a time. The machine was shared throughout (load average near 30 for the first two videos, lighter for the gym), so per-frame costs moved between turns; read the ratios with the per-frame costs beside them.

| | broadcast | stands | gym |
|---|---|---|---|
| full analysis, wall time | 1,312 s (7.3x real time) | 811 s (4.5x) | 584 s (3.2x) |
| its frame loop per frame | 213 ms | 143 ms | 102 ms |
| windowed analysis, wall time | 572 s (3.2x real time) | 354 s (2.0x) | 319 s (1.8x) |
| of which the scan | 87 s (48 ms per scanned frame) | 53 s (29 ms) | 52 s (29 ms) |
| its frame loop per analyzed frame | 162 ms | 130 ms in the first turn | 96 and 90 ms |
| review video | 144 s full, 59 s windowed | 32 s full, 26 s windowed | 30 s full, 14 s windowed |
| measured speedup | 2.3x | 2.3x | 1.8x |
| speedup at one per-frame cost | 1.8x | about 2.9x | about 1.9x |
| share of frames in the frame loop | 47.6% | 28.3% | 49.7% |

The table's runs predate the overlapped frame loop. After merging with it, the windowed broadcast run was repeated once on a quieter machine: 215 s in one lock turn (1.2x real time; scan 53 s, frame loop 148 s for the same 2,571 frames, 58 ms a frame, review video 12 s), with the same 12 windows and the same 9 shots, releases, outcomes and types. The full run was not repeated, so there is no new ratio; the scan is now a quarter of the windowed run, where it was a seventh.

How these were taken, since the lock allows turns of under ten minutes. The broadcast windowed run was one turn. The broadcast full run took three turns, giving the lock up between frames and taking it again; time waiting for the lock is left out. The stands and gym runs were split with frame ranges handed to the analyzer in place of the scan's windows: the windowed arm as the scan plus the first windows in one turn and the rest in a second, the full arm as three ranges of 65-70 s overlapping by 10 s, with each shot taken from the range whose middle holds it and the summed time scaled by the frames in the video over the frames analyzed (5,401 / 6,001 on the stands). The full arm of those two videos therefore also starts its tracking over twice, at 55 s and 110 s. "At one per-frame cost" removes what the sharing and the splitting added: for the broadcast it prices the full run's frame loop at the windowed run's 162 ms a frame; for the two fixed videos it drops the second windowed turn's repeat of the decoder's walk to its first window (on the stands that turn's 190 frames took 92 s after 4,980 skipped ones) and, on the stands, prices those frames at the first turn's 130 ms.

The gain is the share of frames skipped, less the scan (0.3x real time, a tenth of the full analysis on a quiet machine) and the decoder's walk over skipped frames. Continuous play is dense: the broadcast has a shot every 20 s and the gym one every 12 s, so about half their frames are inside windows and they run under twice as fast. The stands video, with a third of its frames in windows, gained more. None of the three has a timeout, a half-time or a warm-up in it; those are skipped whole, so a full recording should gain more than these slices, which has not been measured. The "several times faster" hoped for needs footage sparser than any of these three minutes.

**Limits and what is not proven.**

- Fixed cameras are the scan's weak side, which is why windows are not automatic for them. It reads only the full frame, where a far ball is a few pixels: two of the 38 fixed-camera dev shots found today are outside every window, and each fixed test video lost one of the full analysis's shots that way. A shot there is found when the ball is seen at a boxed hoop or rising; one whose ball the full frame barely sees, or at a far hoop that is never boxed, is missed, and the report cannot say that it was. Running a native crop at each hoop in the scan (also a hoop the tile search finds) is the remedy to try next; side crops alone found one of the two dev misses in simulation (both with a 0.5 s follow gap) and doubled the frames in windows on the stands video.
- Starting the trackers over at each window changes results inside windows: on the gym video two extra shots and two of 14 make/miss calls. The dev replay cannot show this, since it does not restart the trackers.
- Three long videos were compared end to end, three minutes each, 26 shots in all, none labeled: which of the differing shots are real is read from the frames, not known. No practice session, nothing longer than three minutes, no 720p or 60 fps footage. A 30-60 minute video has not been run: its memory use, its review video and its scoring time across a hundred windows are untested.
- Thresholds were chosen on the dev sets and on two test videos' scans: the ball-in-basket floor of 0.4 (one dev shot needs it below 0.5), the ball-to-rim size range, the still-ball rule (seen acting on one video) and the paddings. None has been checked on a holdout.
- Clip-wide quantities are computed over the analyzed frames only: the net-motion baseline, the make/miss model's clip context, the hoop chosen per window. Two dev make/miss calls became unknown that way.
- Court calibration with windows was not run. A fixed camera keeps its calibration across windows and a moving camera's reaches only the window its calibration frame is in (as it reached only one camera shot before); the automatic calibration takes its sample frames from inside windows. Distances on long footage are unmeasured.
- The web page and the client report map source times into the windowed review video; that was tested as arithmetic, not in a browser.
- Skipped frames are still decoded (about 5 ms each at 1080p on the loaded machine, three passes). Seeking past long gaps would save most of that but was not tried, because frame-exact seeking is not guaranteed for every file.

## detector kernels and precision, scored on the dev set (2026-11-30)

Three reruns of `eval/labels.csv` (344 clips, 484 shots), each paired shot by shot with the first (`eval/staging/speed/detector-precision/`):

| detector | found | found and called right | false shots | shot type right |
|---|---|---|---|---|
| fp32, kernels before | 430 | 414 | 40 | 353 |
| fp32, faster matmul kernels (kernelopt `55a45db`) | 430 | 414 | 40 | 353 |
| fp16 (`BALLFORM_BALL_PRECISION=fp16`) | 430 | 411 | 43 | 352 |

- **Faster fp32 matmul kernels**: a custom matmul 5-10% faster than MLX's on the model's shapes with bias, GELU, residual + LayerNorm and the head transpose fused in, about 1.5 ms a call (30.1 to 28.4 ms, alternated on a shared GPU; 8% at batch 3). Raw outputs move by up to 1.2e-3 in a logit; no shot, outcome, type or false shot changed on the dev set (0 gains, 0 losses on every metric). They are kernelopt's default now. Where the time goes and the GPU's ceiling (6.1 TFLOPS with no memory traffic, against 4.2-4.7 in the model's matmuls) are in kernelopt's README and `rfdetr/op_profile.py`, `rfdetr/peak_probe.py`.
- **fp16** is about 12% faster a call (24.9 against 28.2 ms in kernelopt's benchmark) and finds the same 430 shots, but every other change went the wrong way: make/miss 1 gain and 4 losses (p 0.38), 3 more false shots (p 0.25), 1 shot type lost. None is significant on its own. It stays off by default and is not part of any speed setting.

## pose and lost-ball crops as levers (2026-12-03)

Where a default game job's frame loop went, warm, M3 Pro: pose cost about twice the detector.
Each frame read three large pose images (full frame and left crop on the Neural Engine, 42 ms
for the pair because the Neural Engine does not run two at once; right crop on the GPU, 16 ms)
beside one 28 ms detector call, plus two side detector crops (54 ms batched) on the roughly
27% of frames with no ball in the full frame.

Levers, all off by default (`BALLFORM_SPEED_LEVERS`):

- `pose_views=players`: one pose crop fitted to the players the detector boxed, shaped to one
  of the two exports, started on the detector's read-ahead thread.
- `side_ball_crops=one`: one side crop for a lost ball (the predicted ball's side, else a
  hoop's side, else the two in turn).
- `pose_views=players+ball`: adds a 608x640 pose crop at the ball (needs
  `models/yolo26s-pose-608x640-fp16.onnx`).
- `side_ball_crops=near`: one 448 px source-resolution detector crop at the predicted ball
  (needs a detector port that takes other input sizes; branch `varres` of the port).

Frame loop, seconds, a 10 s broadcast clip / a 7 s fixed-camera clip:

| | broadcast | fixed |
|---|---|---|
| default | 19.6 | 18.5 |
| players | 13.6 | 13.4 |
| players, one | 11.8 | 11.3 |
| players+ball, near | 9.4 | 8.8 |

Dev sets, paired against the default (broadcast 484 shots, fixed 44):

| | found | found and called right | shot type right | false shots |
|---|---|---|---|---|
| broadcast: players, one | 430 -> 426 | 414 -> 408 (+5/-11, p 0.21) | 348 -> 339 of 411 (p 0.14) | 40 -> 35 |
| broadcast: players+ball, near | 430 -> 419 | 414 -> 392 (+5/-27, p <0.001) | 342 -> 330 of 402 | 40 -> 44 |
| fixed: players, one | 41 -> 42 | 35 -> 36 | 32 -> 28 of 40 (p 0.125) | 1 -> 0 |
| fixed: players+ball, near | 41 -> 42 | 35 -> 34 | 31 -> 30 of 39 | 1 -> 0 |

What was decided:

- `players, one` is about 1.6x on the frame loop. Nothing it costs is significant, but every
  count that moved on broadcast moved down except false shots, so it stays a lever, not the
  default. Not scored on the blind sets.
- `near` is rejected. On the 98 broadcast clips it changed, alone it took found-and-called-right
  from 145 to 129. Cause (branch `near-diag`): the small crop finds the same ball with a
  different confidence or a box a few pixels off (13 of 21 regressions; scoring cuts at 0.45),
  or keeps re-finding a false object the track was sitting on (3). A gated variant
  (`near-sure`) scores like `one` and is 1-6% faster than it; not adopted.
- `players+ball` did not recover what `players` lost (145 -> 140 against 145 -> 139 on those
  clips) and costs a second pose read.
- Form mode with a smaller detector input (branch `form-detector-size`,
  `BALLFORM_FORM_DETECTOR_SIZE`): up to 1.9x at 384, but even 576 moves the release on half the
  shots and the elbow angle by a median 4.7 degrees. Stays at 640; table in
  `docs/form-validation.md` on that branch.

## what the frame loop waits on with the fast levers (2026-12-04)

Traced per frame (`BALLFORM_TRACE=1`, `scripts/critical_path/trace_job.py` and
`trace_report.py`) with the wide detector (640x384) and `pose_views=players,side_ball_crops=one`,
warm, M3 Pro, nothing else on the GPU.

- Nothing in the loop is serial that need not be. The next frame's pose started before this
  frame's `record()` ended in 292 of 292 frames; appearance (5 ms a frame) runs inside the wait
  for that pose. Pose is submitted on the detector thread and waits only for its own frame's
  detection. A deeper read-ahead (`BALLFORM_READ_AHEAD=4`) gives 1.01x and identical output;
  the default stays at 2.
- A frame with the ball in view takes 21-23 ms: the pose run on the Neural Engine (23 ms)
  against a 19.5 ms detector on the GPU.
- A frame with no sure ball (26% of that clip) takes 48 ms: the side crop cannot start before
  the previous frame's ball is chosen, and then shares the GPU with the read-ahead detector
  (crop 31.5 ms alone, 47 ms shared).
- The pose export kept two nearest-neighbour upsamples in float32 between casts; Core ML ran
  them on the CPU (20 of 407 operations) and cut the Neural Engine program around them. That was the long pole, not the
  schedule.

Switches, all off by default, all change output slightly:

- `BALLFORM_POSE_EXPORTS=<dir>`: pose exports rewritten by `scripts/pose_resize_on_engine.py`
  (upsample kept in float16). Neural Engine run 25.3 -> 14.3 ms at 736x1280, 20.6 -> 12.7 ms
  at 928x960. On 296 frames of four clips: 9334 against 9338 people, 6 cross the 0.3 cut,
  keypoints move 0.02 px on average (p99 0.6 px, 9 of 122,099 more than 5 px).
- `BALLFORM_BALL_ENGINES=gpu+ne-lost` (needs `BALLFORM_BALL_COREML`): the frame after one with
  no sure ball is detected on the Neural Engine, leaving the GPU to the side crop.
- `BALLFORM_BALL_ENGINES=gpu+ne-spare`: two read-ahead threads; the Neural Engine also takes
  every sixth frame (`BALLFORM_BALL_NE_EVERY`), and a frame goes by the frame two before it, so
  the choice still follows the detections alone and a clip gives the same result every run.

Frame loop, ms per frame, three interleaved rounds in one warm process, no training running:

| | broadcast 10 s | broadcast 7 s | b282 | 76d9 |
|---|---|---|---|---|
| as shipped (identical output) | 28.5 | 25.1 | 29.8 | 28.3 |
| read-ahead 4 (identical output) | 28.4 | 24.7 | | |
| fast pose exports | 27.5 | 23.9 | 28.5 | 27.5 |
| lost-ball routing alone | | | 27.5 | 26.7 |
| fast pose + lost-ball routing | 24.7 | 22.8 | 25.6 | 24.8 |
| fast pose + spare routing | 22.3 | 20.3 (one round) | 23.1 | 23.1 |
| detector on the Neural Engine, pose on the GPU | 28.4 | 25.0 | | |

Shots were the same as shipped except: spare routing moved one release by a frame on the 7 s
clip, and the last row moved a release on each clip. Every row gives the same output on every
run. None of the switches is scored on the dev set. With both engines loaded evenly the first clip could reach
about 20.5 ms (GPU: detector 19.5 ms and crop 31.5 ms; Neural Engine: pose 14.3 ms and detector
16.8 ms); the rest is the two detectors' pre- and post-processing and the GPU shared between
detector and crop.

## the combined stack on the dev and blind sets (2026-12-04)

The stack, moving camera only, every piece off by default: the wide detector
(`BALLFORM_BALL_MODEL=<runs/m640x384-v3w export> BALLFORM_BALL_WIDE_SIZE=640x384`, which also
selects the shot code's wide models and the shot verifier), `BALLFORM_SPEED_LEVERS=pose_views=players,side_ball_crops=one`,
`BALLFORM_POSE_EXPORTS=<dir>` and `BALLFORM_BALL_ENGINES=gpu+ne-lost` with `BALLFORM_BALL_COREML=<program>`
(coremltools on the import path; the files used are under `~/Documents/ballform-detector-data/engine-exports/`).
It needs the variable-size branch of the detector port (`varres`).

Frame loop: 24.9 ms a frame, median over the 344 dev clips as recorded during the accuracy run
on a shared machine; the shipped default was 65 ms on the 10 s reference clip.

Paired against the shipped default:

| | found | found and called right | shot type right | false shots |
|---|---|---|---|---|
| broadcast dev, 484 shots | 430 -> 424 (+15/-21, p 0.41) | 414 -> 405 (+22/-31, p 0.27) | 337 -> 326 of 399 | 40 -> 21 (29 gone, 10 new) |
| blind broadcast sets pooled, 304 shots | 255 -> 263 (+19/-11) | 229 -> 225 (+24/-28) | +21/-16 | 37 -> 28 (20 gone, 11 new) |

The dev row flatters both sides' learned models (each was trained on dev clips); the blind row
is the fair one. It was read once, summary-only, with real models, on the 222 holdout clips
that have a saved default run (per set: found 51->57, 69->68, 74->76, 61->62; called right
45->49, 65->59, 66->66, 53->51; false 3->5, 10->11, 14->6, 10->6). Make/miss on shots found
both ways: 9 gained, 17 lost. No pooled difference is significant. Not included: the
look-ahead rate (above), which only chooses frames and has its own blind row.

Timed back to back in warm processes, two rounds that agreed within 1%, four broadcast clips
(10 s, 7 s, 5.7 s, 7 s), whole job / frame loop in seconds:

| | 913adea22347 | 0978013ca460 | b282fa8293fe | 76d9081679f1 |
|---|---|---|---|---|
| shipped default | 20.6 / 18.7 | 13.5 / 12.1 | 12.9 / 11.6 | 15.5 / 14.0 |
| stack | 9.5 / 7.5 | 6.4 / 5.0 | 5.7 / 4.5 | 6.8 / 5.3 |
| stack + look-ahead (`BALLFORM_SPEED=fast`, `lookahead=1`) | 8.7 / 7.8 | 6.1 / 5.3 | 5.7 / 5.0 | 3.9 / 3.3 |

The stack is 2.1-2.3x on the job and 2.4-2.6x on the frame loop; the look-ahead adds little
where a shot is in play for most of the clip and 1.7x on the last clip. With the look-ahead on
the stack, dev: found 425, found and called right 404, false shots 20 (against the stack
alone: found +3/-2, called right +5/-6, false 3 gone and 2 new). Not read on the blind sets
in combination.

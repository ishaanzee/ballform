"""Fine-tune RF-DETR-M on Ballform's own frames and export it as a drop-in for the shipped detector.

    train    RF-DETR-M from COCO weights on the COCO-format dataset, then export
    export   a training checkpoint -> ONNX with the shipped model's input/output schema
    compare  old and new ONNX models over a held-out split: recall and false positives per class

The shipped model (ortizeg/basketball-rf-detr-m-640) takes a 1x3x640x640 normalized image and returns
`dets` (1x300x4, cxcywh in 0-1) and `labels` (1x300x11 logits) where the logit index is the Roboflow
category id (0 unused, 1 ball ... 10 rim). rfdetr trains with contiguous 0-based labels and a spare
last slot, so `export` moves the classification rows back to those ids. See docs/detector-finetune.md.

Training needs the rfdetr package, which is not a Ballform dependency:

    uv run --with "rfdetr[train,loggers]" --with onnx --with onnxsim \
        python scripts/train_detector.py train --data ~/Documents/ballform-detector-data/dataset \
        --output ~/Documents/ballform-detector-data/runs/m640

`train --resume` continues from the checkpoint rfdetr leaves in the output folder after every epoch
(scripts/run_detector_finetune.sh runs it in a retry loop).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import secrets
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.basketball import BasketballDetector, preprocess  # noqa: E402

RESOLUTION = 640
QUERIES = 300
# Output index -> class, as in the shipped model.
SCHEMA = {1: "ball", 2: "ball-in-basket", 3: "number", 4: "player", 5: "player-in-possession",
          6: "player-jump-shot", 7: "player-layup-dunk", 8: "player-shot-block", 9: "referee", 10: "rim"}
OUTPUTS = len(SCHEMA) + 1
BALLS, PLAYERS, RIM = {1, 2}, {4, 5, 6, 7, 8}, 10
DEFAULT_DATA = Path.home() / "Documents/ballform-detector-data/dataset"
DEFAULT_WEIGHTS = Path.home() / "Documents/ballform-detector-data/weights/rf-detr-medium.pth"
WANDB_PROJECT = "ballform-detector"
WANDB_HOST = "https://api.forge.coreweave.com"   # where `wandb login` put the credentials (~/.netrc)


# ---------------------------------------------------------------- schema

def schema_rows(class_names):
    """For each of the 11 output slots, the trained label index that belongs there (or None).

    `class_names` is the trained label order: rfdetr numbers the dataset's categories 0..n-1 by
    ascending category id."""
    by_name = {name: index for index, name in enumerate(class_names)}
    unknown = set(by_name) - set(SCHEMA.values())
    if unknown:
        raise ValueError(f"Dataset classes outside the detector schema: {sorted(unknown)}")
    return [by_name.get(SCHEMA.get(slot)) for slot in range(OUTPUTS)]


def reorder_head(weight, bias, rows, dead_bias=-20.):
    """Classification weight/bias with each schema slot filled from its trained row.

    Slots with no trained class (slot 0, or a class absent from the dataset) get zero weights and
    a large negative bias, so their sigmoid score is ~0 and they can never be selected."""
    weight, bias = np.asarray(weight), np.asarray(bias)
    new_weight = np.zeros((len(rows), weight.shape[1]), weight.dtype)
    new_bias = np.full(len(rows), dead_bias, bias.dtype)
    for slot, row in enumerate(rows):
        if row is not None:
            new_weight[slot], new_bias[slot] = weight[row], bias[row]
    return new_weight, new_bias


def dataset_class_names(data):
    """Trained label order of a COCO dataset directory."""
    coco = json.loads((Path(data) / "train/_annotations.coco.json").read_text())
    return [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]


# ---------------------------------------------------------------- train

def subset(data, out, limit):
    """A small copy of the dataset (symlinked images) for a smoke test."""
    for split in ("train", "valid", "test"):
        coco = json.loads((Path(data) / split / "_annotations.coco.json").read_text())
        images = coco["images"][:: max(1, len(coco["images"]) // limit)][:limit]
        keep = {image["id"] for image in images}
        coco["images"] = images
        coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep]
        folder = Path(out) / split
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        for image in images:
            os.symlink(Path(data).resolve() / split / image["file_name"], folder / image["file_name"])
        (folder / "_annotations.coco.json").write_text(json.dumps(coco))
    return Path(out)


def completed_epochs(path):
    """Epochs finished in a full Lightning checkpoint, or None when the file cannot be resumed from."""
    try:
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if not checkpoint.get("optimizer_states") or "state_dict" not in checkpoint:
            return None
        # rfdetr saves at the end of a training epoch, where Lightning's `epoch` is still that epoch's index.
        return int(checkpoint["epoch"]) + 1
    except Exception as error:  # a truncated or foreign file: fall back to an older checkpoint
        print(f"cannot resume from {path}: {error}")
        return None


def resume_point(output, read=completed_epochs):
    """(checkpoint, epochs finished) for the furthest readable full checkpoint in `output`, or (None, 0).

    rfdetr overwrites `last.ckpt` after every epoch and keeps `checkpoint_<epoch>.ckpt` every tenth; both
    hold the weights, the optimizer, the LR schedule, the EMA weights and the best score so far. The
    `.pth` files beside them hold weights only and are never resumed from."""
    output = Path(output)
    best = (None, 0)
    for path in [output / "last.ckpt", *sorted(output.glob("checkpoint_*.ckpt"))]:
        if path.is_file():
            done = read(path)
            if done is not None and done > best[1]:
                best = (path, done)
    return best


EARLY_STOP_MARKER = "stopped-early.json"


def training_plan(output, epochs, resume, read=completed_epochs):
    """What `train` should do: ("fresh" | "resume" | "export", checkpoint, epochs already finished).

    A run that early stopping ended leaves `stopped-early.json`; resuming it exports, it does not
    train on."""
    checkpoint, done = resume_point(output, read) if resume else (None, 0)
    if checkpoint is None:
        return "fresh", None, 0
    stopped = (Path(output) / EARLY_STOP_MARKER).exists()
    return ("export" if done >= epochs or stopped else "resume"), checkpoint, done


def head_matches(model, checkpoint_path):
    """True when the model's classification head is the checkpoint's, row for row (a warm start
    that kept the classes, not one whose head was re-initialised)."""
    import torch

    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["model"]
    head = model.model.model.class_embed
    return (tuple(saved["class_embed.weight"].shape) == tuple(head.weight.shape)
            and bool(torch.equal(saved["class_embed.weight"], head.weight.detach().cpu()))
            and bool(torch.equal(saved["class_embed.bias"], head.bias.detach().cpu())))


def wandb_environment(output, name, fresh=False, environ=None):
    """Environment variables for a W&B run that continues across restarts, and uploads numbers only.

    rfdetr's W&B logger takes a project and a run name but no run id, so a restarted training would
    open a new run each time. The id is kept in `wandb-run-id.txt` in the output folder and handed to
    wandb through its environment; a fresh training in the same folder gets a new id."""
    environ = os.environ if environ is None else environ
    id_file = Path(output) / "wandb-run-id.txt"
    if fresh or not id_file.exists():
        id_file.write_text(f"{name}-{secrets.token_hex(4)}\n")
    settings = {"WANDB_RUN_ID": id_file.read_text().strip(), "WANDB_RESUME": "allow",
                "WANDB_BASE_URL": environ.get("WANDB_BASE_URL", WANDB_HOST),
                # Metrics and the settings below only: no code, git state, console output, package
                # list or machine description. rfdetr logs no images and no checkpoints to W&B.
                "WANDB_DISABLE_CODE": "true", "WANDB_DISABLE_GIT": "true", "WANDB_CONSOLE": "off",
                "WANDB_X_SAVE_REQUIREMENTS": "false", "WANDB_X_DISABLE_META": "true", "WANDB_SILENT": "true"}
    return settings


def _time_training(record, output=None, every=50, release_mps=True, settings=None):
    """Make rfdetr's Lightning trainer report seconds per step (one batch) into `record`.

    With `output`, also print a line every `every` steps and append one line per finished epoch to
    `epochs.jsonl` there, so a run that is restarted keeps its timings.

    On MPS it also hands cached GPU buffers back whenever the input size changes (`release_mps`).
    Multi-scale training feeds eleven sizes from 320 to 960; the MPS allocator keeps the buffers of
    every size it has seen, and without this the process grew past 30 GB within 250 steps."""
    import pytorch_lightning as pl
    import rfdetr.training as training   # RFDETR.train() imports build_trainer from here when called
    import torch

    on_mps = lambda module: module.device.type == "mps"
    gigabytes = lambda: torch.mps.driver_allocated_memory() / 2 ** 30

    class StepTimer(pl.Callback):
        size, peak, epoch_peak, sizes, slow_since = None, 0., 0., (), 0

        def heartbeat(self, took=None):
            """`heartbeat` in the output folder: the typical step time and since when steps have been
            ten times slower (0 if they are not). Its age says when the last batch finished; the
            launcher reads it to notice a stalled run."""
            steps = record.get("step_seconds", [])
            typical = float(np.median(steps)) if len(steps) >= 20 else 0.
            if took is not None:
                slow = typical and took > 10 * typical
                self.slow_since = (self.slow_since or int(time.time() - took)) if slow else 0
            if output is not None:
                (Path(output) / "heartbeat").write_text(f"{typical:.3f} {self.slow_since}\n")

        def on_validation_batch_end(self, trainer, module, *args, **kwargs):
            self.heartbeat()

        def on_fit_start(self, trainer, module):
            for logger in trainer.loggers:   # the recipe, as the W&B run's config
                if settings and type(logger).__name__ == "WandbLogger":
                    logger.experiment.config.update(settings, allow_val_change=True)

        def on_train_epoch_start(self, trainer, module):
            self.epoch_started, self.epoch_steps, self.validation_took = time.perf_counter(), [], None
            self.epoch_peak = 0.

        def on_train_batch_start(self, trainer, module, batch, batch_idx):
            self.started = time.perf_counter()

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            took = time.perf_counter() - self.started
            record.setdefault("step_seconds", []).append(took)
            self.epoch_steps.append(took)
            self.heartbeat(took)
            memory = ""
            if on_mps(module):
                size = tuple(batch[0].tensors.shape[-2:])
                self.peak = max(self.peak, gigabytes())
                self.epoch_peak = max(self.epoch_peak, self.peak)
                self.sizes = (*self.sizes, size[-1])
                if release_mps and size != self.size:
                    torch.mps.empty_cache()
                self.size = size
                memory = f", GPU memory peak {self.peak:.1f} GB (input sizes {min(self.sizes)}-{max(self.sizes)})"
            if output is not None and (batch_idx + 1) % every == 0:
                print(f"epoch {trainer.current_epoch + 1}/{trainer.max_epochs} step {batch_idx + 1}/"
                      f"{trainer.num_training_batches}: {np.median(self.epoch_steps[-every:]):.2f} s/step, "
                      f"{(time.perf_counter() - self.epoch_started) / 60:.1f} min into the epoch{memory}", flush=True)
                self.peak, self.sizes = 0., ()

        def on_validation_start(self, trainer, module):
            self.validation = time.perf_counter()
            if release_mps and on_mps(module):
                torch.mps.empty_cache()

        def on_validation_end(self, trainer, module):
            self.validation_took = time.perf_counter() - self.validation
            if on_mps(module):
                self.epoch_peak = max(self.epoch_peak, gigabytes())
                if release_mps:
                    torch.mps.empty_cache()
            record.setdefault("validation_seconds", []).append(self.validation_took)

        def on_train_epoch_end(self, trainer, module):   # validation has already run inside the epoch
            if output is None or not self.epoch_steps:
                return
            metrics = {key: float(value) for key, value in trainer.callback_metrics.items() if key.startswith("val/")}
            line = {"epoch": trainer.current_epoch + 1, "steps": len(self.epoch_steps),
                    "seconds_per_step": float(np.median(self.epoch_steps)),
                    "epoch_seconds": time.perf_counter() - self.epoch_started,
                    "validation_seconds": self.validation_took, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "gpu_memory_peak_gb": round(self.epoch_peak, 2) if on_mps(module) else None, **metrics}
            with open(Path(output) / "epochs.jsonl", "a") as log:
                log.write(json.dumps(line) + "\n")
            print("epoch done", json.dumps(line), flush=True)

    build = training.build_trainer

    def build_with_timer(*args, **kwargs):
        trainer = build(*args, **kwargs)
        trainer.callbacks.append(StepTimer())
        return trainer

    training.build_trainer = build_with_timer


def train(args):
    from rfdetr import RFDETRMedium

    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    data = Path(args.data).expanduser()
    if args.limit:
        data = subset(data, output / "subset", args.limit)
    class_names = dataset_class_names(data)
    schema_rows(class_names)  # fail before training, not after
    weights = Path(args.weights).expanduser()
    weights.parent.mkdir(parents=True, exist_ok=True)
    # COCO weights are trained at 576; rfdetr interpolates the position embeddings to the 640 grid.
    if args.warm_start:
        # Start from an earlier fine-tune of the same ten classes (weights only: a new optimizer
        # and LR schedule). The head must come over unchanged, or the classes would be shuffled.
        warm = Path(args.warm_start).expanduser()
        model = RFDETRMedium(resolution=RESOLUTION, pretrain_weights=str(warm), num_classes=len(class_names))
        if not head_matches(model, warm):
            raise SystemExit(f"{warm}: classification head does not match the dataset's {len(class_names)} classes")
        weights = warm
    else:
        model = RFDETRMedium(resolution=RESOLUTION, pretrain_weights=str(weights))
    action, checkpoint, done = training_plan(output, args.epochs, args.resume)
    if action == "export":
        print(f"{checkpoint} has all {done} of {args.epochs} epochs: nothing left to train, exporting", flush=True)
    else:
        print(f"resuming from {checkpoint} after epoch {done} of {args.epochs}" if action == "resume"
              else f"training from {weights}, {args.epochs} epochs", flush=True)
        timing = {}
        tracking = {}
        if args.wandb:
            name = args.wandb_run or output.name
            os.environ.update(wandb_environment(output, name, fresh=action == "fresh"))
            tracking = {"wandb": True, "project": args.wandb_project, "run": name}
            print(f"W&B run {os.environ['WANDB_RUN_ID']} in project {args.wandb_project} at "
                  f"{os.environ['WANDB_BASE_URL']}", flush=True)
        import importlib.metadata
        recipe = {"model": "RF-DETR-M", "rfdetr": importlib.metadata.version("rfdetr"), "resolution": RESOLUTION, "epochs": args.epochs,
                  "batch_size": args.batch_size, "grad_accum": args.grad_accum, "lr": args.lr,
                  "multi_scale": args.multi_scale, "device": args.device, "classes": class_names,
                  "dataset": data.name, "initial_weights": str(weights), "early_stop_patience": args.early_stop,
                  "train_images": len(json.loads((data / "train/_annotations.coco.json").read_text())["images"])}
        _time_training(timing, output, args.log_every, not args.keep_mps_cache, recipe)
        started = time.time()
        # checkpoint_interval=10 is rfdetr's default, set here because resuming depends on it: last.ckpt
        # is rewritten after every epoch and checkpoint_<epoch>.ckpt kept every tenth. (At 1, rfdetr
        # drops last.ckpt and keeps a 0.5 GB file per epoch instead.)
        model.train(dataset_dir=str(data), output_dir=str(output), epochs=args.epochs, batch_size=args.batch_size,
                    grad_accum_steps=args.grad_accum, lr=args.lr, resolution=RESOLUTION, device=args.device,
                    num_workers=args.workers, tensorboard=False, progress_bar=None if args.quiet else "tqdm",
                    checkpoint_interval=10, multi_scale=args.multi_scale, **tracking,
                    **({"early_stopping": True, "early_stopping_patience": args.early_stop} if args.early_stop else {}),
                    **({"resume": str(checkpoint)} if action == "resume" else {}))
        timing["wall_seconds"] = time.time() - started
        _, trained = resume_point(output)
        if args.early_stop and 0 < trained < args.epochs:
            # Validation mAP did not improve for `early_stop` epochs. Marked, so that running the same
            # command again exports the best checkpoint and does not train on.
            (output / EARLY_STOP_MARKER).write_text(json.dumps({"epochs_trained": trained, "of": args.epochs,
                                                                "patience": args.early_stop}))
            print(f"stopped early after epoch {trained} of {args.epochs}", flush=True)
        steps = timing.get("step_seconds", [])
        warm = steps[2:] if len(steps) > 4 else steps
        timing.update(steps=len(steps), batch_size=args.batch_size, device=args.device, resumed_after_epoch=done,
                      seconds_per_step=float(np.median(warm)) if warm else None,
                      images_per_second=args.batch_size / float(np.median(warm)) if warm else None)
        timing.pop("step_seconds", None)
        (output / "timing.json").write_text(json.dumps(timing, indent=1))
        print("timing", json.dumps(timing))
    # Export the best checkpoint of the run (rfdetr keeps the better of the regular and EMA weights),
    # not whatever the last step left in memory.
    best = output / "checkpoint_best_total.pth"
    if best.exists():
        model = RFDETRMedium(resolution=RESOLUTION, pretrain_weights=str(best), num_classes=len(class_names))
    onnx_path = export_model(model, class_names, output / "basketball-rfdetr-ballform.onnx", check_frames(data))
    verify(onnx_path, args.verify_frame)
    return onnx_path


def check_frames(data, count=6):
    """A few validation images spread over the split, to check an export on real detections."""
    files = sorted((Path(data) / "valid").glob("*.jpg"))
    return [cv2.imread(str(path)) for path in files[:: max(1, len(files) // count)][:count]]


# ---------------------------------------------------------------- export

def set_difference(ref_logits, ref_boxes, logits, boxes, floor=-1.1):
    """Largest gap between two models' detections taken as sets: for every (query, class) scoring
    over `floor` (a sigmoid of 0.25, the app's threshold) in one, the nearest in the other by box
    and that class's logit. 0.0 when neither has any.

    The decoder's queries are the encoder's 300 best proposals; two near-tied proposals can swap
    places between PyTorch and ONNX Runtime, which moves whole rows without changing a detection."""
    worst = 0.
    for a_logits, a_boxes, b_logits, b_boxes in ((ref_logits, ref_boxes, logits, boxes), (logits, boxes, ref_logits, ref_boxes)):
        for query, category in zip(*np.nonzero(a_logits > floor)):
            gap = np.abs(b_boxes - a_boxes[query]).max(axis=1) + np.abs(b_logits[:, category] - a_logits[query, category])
            worst = max(worst, float(gap.min()))
    return worst


def export_model(model, class_names, target, frames=()):
    """Write `target` with the shipped schema from an rfdetr model whose head is in training order.
    `frames`: images to check the export on, besides a noise image."""
    import torch

    network = model.model.model
    head = network.class_embed
    rows = schema_rows(class_names)
    if head.out_features != len(class_names) + 1:
        raise ValueError(f"Head has {head.out_features} outputs for {len(class_names)} classes")
    # Reference outputs in training order, to check the exported file against below.
    probes = [np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8), *frames]
    network.eval()
    references = []
    with torch.no_grad():
        for probe in probes:
            reference = network(torch.from_numpy(preprocess(probe)).to(head.weight.device, head.weight.dtype))
            references.append((reference["pred_logits"].float().cpu().numpy(), reference["pred_boxes"].float().cpu().numpy()))
    weight, bias = reorder_head(head.weight.detach().cpu().numpy(), head.bias.detach().cpu().numpy(), rows)
    # Only the decoder's classification layer feeds `labels`; the encoder proposal heads rank
    # queries by their best class and stay as trained.
    replacement = torch.nn.Linear(head.in_features, OUTPUTS)
    with torch.no_grad():
        replacement.weight.copy_(torch.from_numpy(weight))
        replacement.bias.copy_(torch.from_numpy(bias))
    network.class_embed = replacement.to(head.weight.device, head.weight.dtype)
    target = Path(target)
    work = target.parent / "export"
    exported = Path(model.export(output_dir=str(work), shape=(RESOLUTION, RESOLUTION), opset_version=17,
                                 batch_size=1, verbose=False))
    shutil.copyfile(exported, target)
    import onnxruntime as ort
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    used = [slot for slot, row in enumerate(rows) if row is not None]
    worst, detections = 0., 0
    for probe, (ref_logits, ref_boxes) in zip(probes, references):
        dets, labels = session.run(["dets", "labels"], {"input": preprocess(probe)})
        for slot, row in enumerate(rows):
            if row is None and labels[..., slot].max() > -10:
                raise SystemExit(f"Unused output {slot} can score")
        trained = ref_logits[0][:, [rows[slot] for slot in used]]     # the trained rows, in schema order
        exported = labels[0][:, used]
        by_query = max(float(np.abs(dets - ref_boxes).max()), float(np.abs(exported - trained).max()))
        # Query by query where the order held; else detection by detection (see set_difference).
        worst = max(worst, by_query if by_query <= 1e-2 else set_difference(trained, ref_boxes[0], exported, dets[0]))
        detections += int((exported > -1.1).any(axis=1).sum())
    if worst > 1e-2:
        raise SystemExit(f"Exported ONNX differs from the trained model by {worst:.4f}")
    print(f"export matches the trained model (max difference {worst:.2e} over {len(probes)} images, "
          f"{detections} detections); classes moved to their schema slots")
    (target.with_suffix(".json")).write_text(json.dumps({"classes": SCHEMA, "trained_order": class_names,
                                                         "resolution": RESOLUTION}, indent=1))
    return target


def export(args):
    from rfdetr import RFDETRMedium

    model = RFDETRMedium(resolution=RESOLUTION, pretrain_weights=str(Path(args.checkpoint).expanduser()),
                         num_classes=len(dataset_class_names(Path(args.data).expanduser())))
    target = export_model(model, dataset_class_names(Path(args.data).expanduser()), Path(args.onnx).expanduser(),
                          check_frames(Path(args.data).expanduser()))
    verify(target, args.verify_frame)


def verify(path, frame_path=None, backends=("cpu",)):
    """The ONNX file has the shipped schema and loads and runs through app/basketball.py."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = [(i.name, list(i.shape)) for i in session.get_inputs()]
    outputs = {o.name: list(o.shape) for o in session.get_outputs()}
    if inputs != [("input", [1, 3, RESOLUTION, RESOLUTION])]:
        raise SystemExit(f"Unexpected ONNX input {inputs}")
    if outputs != {"dets": [1, QUERIES, 4], "labels": [1, QUERIES, OUTPUTS]}:
        raise SystemExit(f"Unexpected ONNX outputs {outputs}")
    frame = cv2.imread(str(frame_path)) if frame_path else None
    if frame is None:
        frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    for backend in backends:
        detector = BasketballDetector(path, backend=backend)
        found = detector.detect(frame)
        print(f"verified {path}: schema ok, app.basketball backend={detector.backend} returned {len(found)} objects")
    return True


# ---------------------------------------------------------------- compare

class OnnxModel:
    def __init__(self, path, backend="cpu"):
        self.detector = BasketballDetector(Path(path).expanduser(), backend=backend)

    def __call__(self, image, threshold):
        """[(class, score, x1, y1, x2, y2)] in pixels, the app's decode with every class kept."""
        detector = self.detector
        if detector.session is None:
            raw = [np.asarray(v) for v in detector._fast.raw(image)]
        else:
            raw = detector.session.run(None, {detector.session.get_inputs()[0].name: preprocess(image)})
        boxes = next(v for v in raw if v.shape[-1] == 4)[0]
        logits = next(v for v in raw if v.shape[-1] == OUTPUTS)[0]
        scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        height, width = image.shape[:2]
        found = []
        for query, category in zip(*np.nonzero(scores >= threshold)):
            if category == 0:
                continue
            cx, cy, w, h = boxes[query]
            found.append((int(category), float(scores[query, category]), (cx - w / 2) * width, (cy - h / 2) * height,
                          (cx + w / 2) * width, (cy + h / 2) * height))
        return found


def app_views(model, image, threshold):
    """What the app runs: the full view, and the two 60%-wide side crops when it has no ball at 0.65."""
    found = model(image, threshold)
    if any(c in BALLS and s >= .65 for c, s, *_ in found):
        return found
    height, width = image.shape[:2]
    crop = round(width * .60)
    for x1, x2 in ((0, crop), (width - crop, width)):
        for c, s, a, b, cc, d in model(image[:, x1:x2], threshold):
            if c in BALLS:  # the app takes only balls from the side crops
                found.append((c, s, a + x1, b, cc + x1, d))
    return found


def iou(a, b):
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def same_object(truth, box, ball):
    if not ball:
        return iou(truth, box) >= .5
    # Balls are ~10-25 px: a centre inside the labeled ball counts, as the app tracks centres.
    radius = max(truth[2] - truth[0], truth[3] - truth[1]) / 2
    centre = np.hypot((truth[0] + truth[2] - box[0] - box[2]) / 2, (truth[1] + truth[3] - box[1] - box[3]) / 2)
    return iou(truth, box) >= .3 or centre <= max(radius, 3.)


# Ball-in-basket is not pooled with ball: it boxes the hoop and net with a ball in it, not the ball.
GROUPS = {"ball": {1}, "rim": {RIM}, "player (any role)": PLAYERS, "referee": {9}, "number": {3},
          **{name: {slot} for slot, name in SCHEMA.items() if slot in (2, 5, 6, 7, 8)}}


def match(truths, found, ball):
    """Greedy one-to-one matching, best score first. Returns (matched truth flags, unmatched detections)."""
    matched, false = [False] * len(truths), 0
    merged = []
    for det in sorted(found, key=lambda d: -d[1]):  # one detection per object across classes and views
        if not any(same_object(det[2:], other[2:], ball) for other in merged):
            merged.append(det)
    for det in merged:
        hit = next((i for i, truth in enumerate(truths) if not matched[i] and same_object(truth, det[2:], ball)), None)
        if hit is None:
            false += 1
        else:
            matched[hit] = True
    return matched, false


def net_zone(rim):
    x1, y1, x2, y2 = rim
    w = x2 - x1
    return x1 - .15 * w, y1 - .3 * (y2 - y1), x2 + .15 * w, y2 + w


def evaluate(model, data, split, threshold, views, limit=None):
    coco = json.loads((Path(data) / split / "_annotations.coco.json").read_text())
    by_image = collections.defaultdict(list)
    for annotation in coco["annotations"]:
        x, y, w, h = annotation["bbox"]
        by_image[annotation["image_id"]].append((annotation["category_id"], [x, y, x + w, y + h],
                                                 annotation.get("source", "")))
    images = coco["images"][:: max(1, len(coco["images"]) // limit)][:limit] if limit else coco["images"]
    stats = collections.defaultdict(lambda: collections.Counter())
    for image in images:
        frame = cv2.imread(str(Path(data) / split / image["file_name"]))
        found = app_views(model, frame, threshold) if views == "app" else model(frame, threshold)
        kind, truths = image.get("kind", "all"), by_image[image["id"]]
        for scope in (kind, "all"):
            stats[(scope, "images")]["n"] += 1
            for name, classes in GROUPS.items():
                ball = classes == {1}
                wanted = [(box, source) for c, box, source in truths if c in classes]
                matched, false = match([box for box, _ in wanted], [d for d in found if d[0] in classes], ball)
                row = stats[(scope, name)]
                row["labeled"] += len(wanted)
                row["found"] += sum(matched)
                row["false"] += false
                if name == "ball":
                    for (_, source), hit in zip(wanted, matched):
                        stats[(scope, f"ball labeled by {source}")]["labeled"] += 1
                        stats[(scope, f"ball labeled by {source}")]["found"] += hit
            # The app takes both ball classes as ball candidates, so either one firing where no
            # ball (or no ball in the basket) is labeled is a false ball to it.
            balls = [d for d in found if d[0] in BALLS]
            ball_truths = [box for c, box, _ in truths if c == 1]
            basket_truths = [box for c, box, _ in truths if c == 2]

            def real(d):
                return (any(same_object(t, d[2:], True) for t in ball_truths) if d[0] == 1
                        else any(iou(t, d[2:]) >= .5 for t in basket_truths))

            for tag in {t.split(":")[0] for t in image.get("tags", [])}:
                row = stats[(scope, f"hard negative: {tag}")]
                row["frames"] += 1
                if tag in ("net_fp", "hand_under_net", "empty_net"):
                    zones = [net_zone(box) for c, box, _ in truths if c == RIM]
                    wrong = sum(any(z[0] <= (d[2] + d[4]) / 2 <= z[2] and z[1] <= (d[3] + d[5]) / 2 <= z[3] for z in zones)
                                and not real(d) for d in balls)
                else:
                    wrong = sum(not real(d) for d in balls)
                row["false balls"] += wrong
                row["frames with a false ball"] += bool(wrong)
    return {" / ".join(key): dict(value) for key, value in sorted(stats.items())}


def compare(args):
    data = Path(args.data).expanduser()
    report = {"split": args.split, "threshold": args.threshold, "views": args.views, "models": {}}
    for label, path in (("old", args.old), ("new", args.new)):
        report["models"][label] = evaluate(OnnxModel(path, args.backend), data, args.split, args.threshold,
                                           args.views, args.limit)
    old, new = report["models"]["old"], report["models"]["new"]
    print(f"{args.split} split, threshold {args.threshold}, views {args.views}")
    print(f"{'scope / class':58} {'labeled':>8} {'old found':>10} {'new found':>10} {'old false':>10} {'new false':>10}")
    for key in old:
        a, b = old[key], new.get(key, {})
        if "labeled" in a:
            recall = lambda row: f"{row.get('found', 0)} ({row.get('found', 0) / max(a['labeled'], 1):.0%})"
            print(f"{key:58} {a['labeled']:>8} {recall(a):>10} {recall(b):>10} "
                  f"{a.get('false', ''):>10} {b.get('false', ''):>10}")
        elif "frames" in a:
            print(f"{key:58} {a['frames']:>8} frames; false balls old {a.get('false balls', 0)} "
                  f"new {b.get('false balls', 0)}; frames with one old {a.get('frames with a false ball', 0)} "
                  f"new {b.get('frames with a false ball', 0)}")
    if args.report:
        Path(args.report).expanduser().write_text(json.dumps(report, indent=1))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train", help="fine-tune from COCO weights, then export")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--output", required=True)
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="COCO RF-DETR-M weights (downloaded if absent)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4, help="batch-size x grad-accum should be 16")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda", help="cuda, mps or cpu")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, help="smoke test: train on this many images per split")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--multi-scale", default="per-batch", choices=("per-batch", "off"),
                   help="per-batch (rfdetr's default): each batch at one of eleven sizes, 320-960; off: always 640")
    p.add_argument("--log-every", type=int, default=50, help="steps between progress lines")
    p.add_argument("--keep-mps-cache", action="store_true",
                   help="do not release cached MPS buffers when the input size changes (to measure the growth)")
    p.add_argument("--wandb", action="store_true",
                   help="log metrics to Weights & Biases; a resumed training continues the same W&B run")
    p.add_argument("--wandb-project", default=WANDB_PROJECT)
    p.add_argument("--wandb-run", help="W&B run name (default: the output folder's name)")
    p.add_argument("--resume", action="store_true",
                   help="continue from the checkpoint in --output if there is one (same settings as the first run)")
    p.add_argument("--early-stop", type=int, default=0, metavar="EPOCHS",
                   help="stop when validation mAP has not improved for this many epochs (0: never)")
    p.add_argument("--warm-start", help="weights of an earlier fine-tune of the same classes to start from "
                                        "(a .pth; default: the COCO weights)")
    p.add_argument("--verify-frame", help="an image to run through app/basketball.py after export")
    p.set_defaults(run=train)
    p = commands.add_parser("export", help="checkpoint -> ONNX in the shipped schema")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA), help="dataset the checkpoint was trained on (class order)")
    p.add_argument("--onnx", required=True)
    p.add_argument("--verify-frame")
    p.set_defaults(run=export)
    p = commands.add_parser("compare", help="old vs new model on a held-out split")
    p.add_argument("--old", default="models/basketball-rfdetr.onnx")
    p.add_argument("--new", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--split", default="test", choices=("valid", "test"))
    p.add_argument("--threshold", type=float, default=.25, help="the app's decode threshold")
    p.add_argument("--views", default="app", choices=("app", "full"))
    p.add_argument("--backend", default="cpu", choices=("cpu", "coreml", "mlx", "auto"))
    p.add_argument("--limit", type=int)
    p.add_argument("--report", help="write the full comparison as JSON")
    p.set_defaults(run=compare)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    main()

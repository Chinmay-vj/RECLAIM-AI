"""Synthetic benchmark fixture creation and bounded native trainer trials."""

from copy import deepcopy
import csv
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
import yaml

from .detection_data import FIELDS, SPLITS, read_json
from .detection_fixtures import synthetic_config
from .training import _atomic_json
from .yolo11s_performance import DeviceTelemetry, TrainingProbe, WindowComplete, synchronize
from .yolo11s_training import AUGMENTATION, FIXED, installed_architecture

SPLIT_COUNTS = {"train": 160, "val": 24, "test": 8}


def make_benchmark_fixture(dataset, root, benchmark, seed):
    fixture = synthetic_config(dataset, root)
    settings = fixture.settings
    settings["snapshot_id"] = "synthetic_yolo11s_benchmark_v1"
    settings["annotation"]["version"] = "benchmark_pcb_xywh_v1"
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    counts = {}
    types = [(1024, 1024), (1024, 1024), (1024, 768), (768, 1024), (1024, 512),
             (640, 960), (896, 640), (512, 1024)]
    dimensions = set()
    for split_no, split in enumerate(SPLITS):
        rows = []
        desired = round(SPLIT_COUNTS[split] * benchmark["fixture"]["target_mean_boxes_per_image"][split])
        density = rng.integers(14, 55, size=SPLIT_COUNTS[split])
        empty_count = max(1, round(SPLIT_COUNTS[split] * .04))
        density[:empty_count] = 0
        active = np.flatnonzero(density)
        density[active] = np.maximum(1, np.rint(density[active] * desired / density.sum()).astype(int))
        delta = desired - int(density.sum())
        for i in range(abs(delta)):
            density[active[i % len(active)]] += 1 if delta > 0 else -1
        rng.shuffle(density)
        for index, objects in enumerate(density):
            stem = f"pcb_fixture_{split}_{index:04}"
            width, height = types[int(rng.choice(len(types), p=[.32, .32, .08, .08, .06, .05, .05, .04]))]
            dimensions.add((width, height))
            low_frequency = Image.fromarray(rng.integers(18, 97, (24, 24), dtype=np.uint8))
            base = np.array(low_frequency.resize((width, height), Image.Resampling.BILINEAR), dtype=np.int16)
            offsets = np.array([int(rng.integers(-5, 30)), int(rng.integers(8, 50)), int(rng.integers(-10, 22))])
            noise = rng.integers(-24, 25, (height, width, 3), dtype=np.int16)
            rgb = np.clip(base[:, :, None] + offsets + noise, 0, 255).astype(np.uint8)
            image = Image.fromarray(rgb)
            draw = ImageDraw.Draw(image)
            for _ in range(36):
                x0, y0 = int(rng.integers(width)), int(rng.integers(height))
                x1, y1 = int(rng.integers(width)), int(rng.integers(height))
                draw.line([(x0, y0), (x0, y1), (x1, y1)], fill=(116, 112, 65),
                          width=int(rng.integers(1, 4)))
            lines, classes = [], set()
            for j in range(int(objects)):
                class_id = (index * 3 + j + split_no) % 13
                scale = rng.choice([.012, .030, .071], p=[.60, .30, .10])
                w = float(scale * rng.uniform(.7, 1.3))
                h = float(scale * rng.uniform(.65, 1.2))
                x, y = float(rng.uniform(.06, .94)), float(rng.uniform(.06, .94))
                bounds = ((x - w / 2) * width, (y - h / 2) * height,
                          (x + w / 2) * width, (y + h / 2) * height)
                draw.rectangle(bounds, fill=(36 + class_id * 9, 39 + class_id * 5, 34 + class_id * 8),
                               outline=(174, 169, 132))
                lines.append(f"{class_id} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n")
                classes.add(class_id)
            img = Path("images", split, stem + ".jpg")
            label = Path("labels", split, stem + ".txt")
            for name in (img, label):
                (root / name.parent).mkdir(parents=True, exist_ok=True)
            image.save(root / img, quality=int(rng.integers(80, 95)))
            data = "".join(lines).encode()
            (root / label).write_bytes(data)
            rows.append({
                "task": "detection", "dataset_id": settings["source_id"], "sample_id": sha256(stem.encode()).hexdigest(),
                "split": split, "original_split": split, "relative_source_path": img.as_posix(),
                "image_path": str(root / img), "original_annotation_path": label.as_posix(),
                "derived_annotation_path": label.as_posix(), "source_group_id": stem, "group_id": stem,
                "physical_board_group_id": stem, "exact_group_id": "", "review_status": "provisional_accepted",
                "licence_readiness": "synthetic_only", "detection_class_ids": ";".join(map(str, sorted(classes))),
                "image_sha256": sha256((root / img).read_bytes()).hexdigest(),
                "annotation_sha256": sha256(data).hexdigest(),
            })
        with (root / settings["manifests"][split]).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(FIELDS))
            writer.writeheader()
            writer.writerows(rows)
        settings["expected"][split] = {"images": len(rows), "boxes": int(density.sum())}
        counts[split] = {"images": len(rows), "boxes": int(density.sum()), "empty": int(np.count_nonzero(density == 0)),
                         "mean_boxes": float(density.mean()), "max_boxes": int(density.max())}
    return fixture, {"seed": seed, "splits": counts, "dimensions": sorted(dimensions),
                     "assumptions": "Aggregate sizes and counts only. Mixed JPEG quality, correlated color textures, "
                     "noise, procedural traces and rectangles. Box scale mixture 60/30/10 percent at relative centers "
                     "around 1.2/3.0/7.1 percent; true size distribution was unavailable."}


def safe_result(metrics, minimum_headroom):
    return (metrics.get("status") == "completed" and metrics.get("measurement_optimizer_updates", 0) >= 2
            and metrics.get("measurement_amp_overflow_skips", 1) == 0
            and metrics.get("amp_final_scale", 0) >= metrics.get("amp_initial_scale", 1)
            and metrics.get("conservative_gpu_headroom_fraction") is not None
            and metrics["conservative_gpu_headroom_fraction"] >= minimum_headroom)


def review_amp_trial(trial, minimum_headroom):
    """Cross-check older hook-only receipts against the observed scaler backoffs."""
    reviewed = dict(trial)
    if reviewed.get("status") == "completed" and not reviewed.get("optimizer_count_method"):
        initial, final = reviewed["amp_initial_scale"], reviewed["amp_final_scale"]
        if final < initial:
            # A trial has fewer than 2,000 updates, so native growth cannot mask a backoff.
            backoffs = round(math.log2(initial / final))
            reviewed["unadjusted_post_step_hooks"] = reviewed["optimizer_updates"]
            reviewed["optimizer_updates"] = reviewed["optimizer_attempts"] - backoffs
            reviewed["amp_overflow_skips"] = backoffs
            if reviewed["nominal_accumulation"] > 2:
                reviewed["measurement_optimizer_updates"] = reviewed["optimizer_updates"]
                reviewed["measurement_amp_overflow_skips"] = backoffs
            reviewed["optimizer_count_method"] = "fused hooks corrected by observed scaler backoffs"
    reviewed["safe"] = safe_result(reviewed, minimum_headroom)
    return reviewed


def benchmark_trial(config, args):
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.cfg import get_cfg

    path = args.dataset.resolve(strict=True)
    inventory = read_json(path.with_name("inventory.json"))
    if (path.name != "dataset.yaml" or inventory.get("snapshot") != "synthetic_yolo11s_benchmark_v1"
            or not all(row["dataset_id"] == "synthetic_yolo11s" and row["licence_readiness"] == "synthetic_only"
                       for row in inventory["samples"])):
        raise PermissionError("Phase 4.3 trials accept only the staged synthetic benchmark receipt")
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    if Path(spec["path"]).resolve() != path.parent or spec["train"] != "images/train" or spec["val"] != "images/val":
        raise PermissionError("Benchmark YAML refers outside the synthetic cache")
    from .config import load_config
    workspace = load_config().workspace_root.resolve()
    if not path.is_relative_to(workspace / "preprocessing_cache/yolo11s/synthetic"):
        raise PermissionError("Benchmark data is outside the synthetic staging root")
    opts = {**FIXED, **config["production"]["options"], **config["augmentation"]}
    opts.update(model=str(installed_architecture(config)), pretrained=False, warmup_epochs=0,
                imgsz=args.imgsz, batch=args.batch, workers=args.workers, device="0", epochs=2,
                close_mosaic=0, patience=0, data=str(path), save=False, verbose=False,
                project=str(args.output.parent), name=args.output.stem, exist_ok=False)
    assert opts.keys() >= AUGMENTATION
    get_cfg(overrides=opts)
    torch.set_num_threads(2)
    initial_free, total = torch.cuda.mem_get_info()
    start = perf_counter()
    probe = TrainingProbe(args.output, warmup=args.warmup, updates=args.updates)
    trial = {"imgsz": args.imgsz, "batch": args.batch, "workers": args.workers, "status": "completed",
             "initial_device_used_bytes": total - initial_free}
    with DeviceTelemetry() as telemetry:
        try:
            trainer = DetectionTrainer(overrides=opts)
            probe.attach(trainer)

            def check_batch(trainer):
                if trainer.train_loader.batch_size != args.batch:
                    raise torch.cuda.OutOfMemoryError("Native OOM recovery lowered the requested batch")
            trainer.add_callback("on_train_batch_start", check_batch)
            try:
                trainer.train()
            except WindowComplete:
                pass
            if probe.ended is None:
                raise RuntimeError("Native training did not finish the bounded measurement window")
            train_telemetry = telemetry.metrics()
            if args.validate:
                synchronize(trainer)
                started = perf_counter()
                trainer.validate()
                synchronize(trainer)
                trial["measured_validation_seconds"] = perf_counter() - started
                trial["validation_images_per_second"] = len(trainer.test_loader.dataset) / trial["measured_validation_seconds"]
            trial.update(probe.metrics(trainer))
            trial["train_device_telemetry"] = train_telemetry
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" in str(exc).casefold() or isinstance(exc, torch.cuda.OutOfMemoryError):
                trial.update(status="oom", error=str(exc))
            else:
                trial.update(status="error", error=str(exc))
        trial.update(telemetry.metrics())
    if trial["status"] == "completed":
        reserved_bound = trial["initial_device_used_bytes"] + trial["peak_reserved_bytes"]
        bound = max(reserved_bound, trial.get("peak_total_device_used_bytes") or 0)
        trial["conservative_gpu_headroom_fraction"] = (total - bound) / total
    trial["total_seconds"] = perf_counter() - start
    _atomic_json(args.output, trial)
    print(f"{trial['status']} | {args.imgsz}px batch {args.batch} workers {args.workers} "
          f"| {trial.get('train_images_per_second', 0):.2f} img/s | {trial['total_seconds']:.1f}s", flush=True)


def recommend(trials, resolutions):
    """Rank safe trials per size, using repeat-confirmed throughput conservatively."""
    recommendations = {}
    for size in resolutions:
        safe = [row for row in trials if row["imgsz"] == size and row["safe"]]
        if not safe:
            recommendations[str(size)] = None
            continue
        highest = max(row["batch"] for row in safe)
        confirmed = [row for row in safe if row["stage"] == "confirmation"]
        if confirmed:
            winner = max(confirmed, key=lambda row: row["train_images_per_second"])
            original = next(r for r in safe if r["trial"] == winner["compared_trial"])
            rate = min(winner["train_images_per_second"], original["train_images_per_second"])
            stable = abs(winner["throughput_change_fraction"]) <= .20
        else:
            # A failed repeat excludes that configuration from provisional recommendations.
            excluded = {(r["batch"], r["workers"]) for r in trials
                        if r["imgsz"] == size and r["stage"] == "confirmation" and not r["safe"]}
            options = [r for r in safe if (r["batch"], r["workers"]) not in excluded]
            if not options:
                recommendations[str(size)] = None
                continue
            winner = max(options, key=lambda row: row["train_images_per_second"])
            rate, stable = winner["train_images_per_second"], None
        recommendations[str(size)] = {
            "imgsz": size, "batch": winner["batch"], "workers": winner["workers"],
            "maximum_safe_tested_batch": highest, "trial": winner["trial"],
            "repeat_confirmed": bool(confirmed), "stable_within_20_percent": stable,
            "train_images_per_second": rate, "validation_images_per_second": winner.get("validation_images_per_second"),
            "conservative_gpu_headroom_fraction": winner["conservative_gpu_headroom_fraction"],
            "peak_allocated_bytes": winner["peak_allocated_bytes"], "peak_reserved_bytes": winner["peak_reserved_bytes"],
            "peak_total_device_used_bytes": winner["peak_total_device_used_bytes"],
            "gpu_utilization_mean_percent": winner["gpu_utilization_mean_percent"],
            "first_batch_seconds": winner["first_batch_seconds"],
        }
    options = [row for row in recommendations.values() if row and row["repeat_confirmed"]
               and row["validation_images_per_second"] and row["stable_within_20_percent"]]
    if not options:
        options = [row for row in recommendations.values() if row and row["repeat_confirmed"]
                   and row["validation_images_per_second"]]
    return {"status": "provisional", "by_resolution": recommendations,
            "provisional": max(options, key=lambda row: row["train_images_per_second"], default=None),
            "selection_rule": "Prefer safe repeat-confirmed configurations with <=20% throughput difference, "
                              "rank by slower measured rate; choose resolution for compute planning only."}


def estimate_training(candidate, overhead_seconds, train_images, val_images):
    train = train_images / candidate["train_images_per_second"]
    val = val_images / candidate["validation_images_per_second"]
    init = candidate["first_batch_seconds"]
    return {
        "inputs": {"train_images": train_images, "val_images": val_images,
                   "train_images_per_second": candidate["train_images_per_second"],
                   "val_images_per_second": candidate["validation_images_per_second"],
                   "one_time_initialization_seconds": init, "epoch_overhead_seconds": overhead_seconds},
        "assumptions": "Real planning range is unmeasured: train wall times 1.30–2.00×, validation "
                       "1.10–1.50×, and fixed initialization/checkpoint/logging unchanged.",
        "durations": [
            {"epochs": n, "synthetic_baseline_seconds": init + n * (train + val + overhead_seconds),
             "planning_low_seconds": init + n * (1.3 * train + 1.1 * val + overhead_seconds),
             "planning_high_seconds": init + n * (2 * train + 1.5 * val + overhead_seconds)}
            for n in (1, 25, 50, 100)
        ],
    }

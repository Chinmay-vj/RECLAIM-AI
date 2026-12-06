"""Validate and launch standard Ultralytics YOLO11s detection configurations."""

from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.request import urlopen

import torch
import yaml
from ultralytics import __version__ as ultralytics_version
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel, yaml_model_load
from ultralytics.utils import ROOT as ULTRALYTICS_ROOT
from ultralytics.utils.metrics import Metric

from .academic_use import academic_use_decision, require_academic_use
from .config import _read_yaml
from .detection_data import (cache_budget, cache_identity, cache_lock, load_inventory,
                             read_json, signature, stage_dataset, verify_cached_audit)
from .detection_fixtures import create_synthetic, synthetic_config
from .devices import resolve_device
from .scientific_discovery.downloader import file_hash
from .scientific_discovery.inventory import atomic_write
from .training import _atomic_json

IMPLEMENTATION_VERSION = "8.4.227"
RESOLUTION_EXPERIMENT = "phase-4-5-2-yolo11s-960"
METRIC = "validation_map50_95"
OPTIONS = {
    "epochs", "patience", "optimizer", "lr0", "lrf", "momentum", "warmup_bias_lr", "weight_decay",
    "cos_lr", "warmup_epochs", "amp", "seed", "deterministic", "nbs", "close_mosaic",
}
AUGMENTATION = {"fliplr", "flipud", "degrees", "translate", "scale", "hsv_h", "hsv_s", "hsv_v",
                "mosaic", "shear", "perspective", "mixup", "cutmix"}
VAL_METRICS = {"precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
               "map50": "metrics/mAP50(B)", "map50_95": "metrics/mAP50-95(B)"}
LOSS_NAMES = ("box_loss", "cls_loss", "dfl_loss")
FIXED = {"task": "detect", "mode": "train", "split": "val", "val": True, "save": True,
         "plots": False, "augment": False, "augmentations": [], "cache": False, "multi_scale": 0.0}


def installed_architecture(config):
    # Ultralytics resolves the sibling yolo11.yaml and infers scale s from this name.
    directory = ULTRALYTICS_ROOT / "cfg/models/11"
    if not (directory / "yolo11.yaml").is_file():
        raise ValueError("The installed Ultralytics package is missing the standard YOLO11 architecture")
    return directory / config["architecture"]


def architecture_fingerprint(definition):
    fields = {key: value for key, value in definition.items() if key != "yaml_file"}
    return sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def keys(section, expected, name):
    if not isinstance(section, Mapping) or set(section) != expected:
        raise ValueError(f"{name} keys must be exactly {sorted(expected)}")


def integer(value, minimum, label):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def number(value, low, high, label):
    if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{label} must be finite and within [{low}, {high}]")


def resolution(value):
    integer(value, 64, "imgsz")
    if value % 32:
        raise ValueError("imgsz must be a multiple of the maximum detection stride (32)")


def validate_model_config(config):
    expected = {"schema_version", "architecture", "task", "class_count", "selection_metric",
                "dataset_config", "progress_interval_seconds", "synthetic", "production", "augmentation"}
    keys(config, expected | ({"experiment"} if "experiment" in config else set()),
         "model configuration")
    if (config["schema_version"], config["architecture"], config["task"], config["class_count"], config["selection_metric"]
            ) != (1, "yolo11s.yaml", "detect", 13, METRIC):
        raise ValueError("Expected the standard YOLO11s 13-class detector and mAP50-95 selection")
    if not isinstance(config["dataset_config"], str) or not config["dataset_config"].strip():
        raise ValueError("A dataset configuration path is required")
    number(config["progress_interval_seconds"], 0.1, 3600, "progress_interval_seconds")
    keys(config["synthetic"], {"initialization", "options"}, "synthetic")
    keys(config["production"], {"initialization", "weights", "weights_source", "options",
                                "candidate_imgsz", "selected"}, "production")
    if (config["synthetic"]["initialization"], config["production"]["initialization"], config["production"]["weights"]
            ) != ("random", "coco_pretrained", "yolo11s.pt"):
        raise ValueError("Synthetic initialization must be random; production uses the official local yolo11s.pt")
    candidates = config["production"]["candidate_imgsz"]
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("Production requires image-size candidates")
    for size in candidates:
        resolution(size)
    if candidates != sorted(set(candidates)):
        raise ValueError("Image-size candidates must be unique and ascending")
    selected = config["production"]["selected"]
    keys(selected, {"imgsz", "batch", "workers", "device"}, "selected production settings")
    resolution(selected["imgsz"])
    integer(selected["batch"], 1, "production batch")
    integer(selected["workers"], 0, "production workers")
    if selected["imgsz"] not in candidates or selected["device"] != "cuda":
        raise ValueError("Selected production settings must use a candidate resolution and CUDA")
    if "experiment" in config and (config["experiment"] != RESOLUTION_EXPERIMENT
                                    or selected != {"imgsz": 960, "batch": 8, "workers": 2, "device": "cuda"}):
        raise ValueError("Resolution experiment requires its fixed 960 px configuration")
    source = config["production"]["weights_source"]
    keys(source, {"revision", "sha256", "bytes"}, "pretrained weight source")
    if not re.fullmatch(r"[a-f0-9]{40}", source["revision"]) or not re.fullmatch(r"[a-f0-9]{64}", source["sha256"]):
        raise ValueError("Official weights require a pinned commit and SHA-256")
    integer(source["bytes"], 1, "pretrained weight bytes")

    augmentation = config["augmentation"]
    keys(augmentation, AUGMENTATION, "augmentation")
    for name in ("fliplr", "flipud", "translate", "scale", "hsv_h", "hsv_s", "hsv_v", "mosaic", "mixup", "cutmix"):
        number(augmentation[name], 0, 1, name)
    number(augmentation["degrees"], 0, 180, "degrees")
    number(augmentation["shear"], 0, 180, "shear")
    number(augmentation["perspective"], 0, .001, "perspective")
    for mode in ("synthetic", "production"):
        opts = config[mode]["options"]
        keys(opts, OPTIONS | ({"imgsz", "batch", "workers"} if mode == "synthetic" else set()), mode)
        for name, lower in (("epochs", 1), ("patience", 0), ("seed", 0), ("nbs", 1), ("close_mosaic", 0)):
            integer(opts[name], lower, name)
        for name in ("amp", "cos_lr", "deterministic"):
            if type(opts[name]) is not bool:
                raise ValueError(f"{name} must be boolean")
        if opts["optimizer"] != "AdamW":
            raise ValueError("AdamW is required so Ultralytics honors the configured learning rate")
        for name in ("lr0", "lrf", "momentum", "warmup_bias_lr", "weight_decay"):
            number(opts[name], 0, 1, name)
        number(opts["warmup_epochs"], 0, opts["epochs"], "warmup_epochs")
        if not opts["lr0"] or not opts["lrf"] or opts["momentum"] == 1 or opts["close_mosaic"] > opts["epochs"]:
            raise ValueError("Invalid learning rate, AdamW beta1, or mosaic close epoch")
        if opts["close_mosaic"] and not augmentation["mosaic"]:
            raise ValueError("close_mosaic requires nonzero mosaic")
        if mode == "synthetic":
            if opts["close_mosaic"]:
                raise ValueError("Synthetic smoke mode does not apply mosaic")
            resolution(opts["imgsz"])
            integer(opts["batch"], 1, "batch")
            integer(opts["workers"], 0, "workers")
        get_cfg(overrides={**FIXED, **opts, **augmentation})
    return config


def load_model_config(path):
    return validate_model_config(_read_yaml(path))


def training_options(config, mode, *, imgsz=None, batch=None, workers=None, device=None):
    if mode not in {"synthetic", "production"}:
        raise ValueError("Unknown training data scope")
    opts = {**FIXED, **config[mode]["options"]}
    if mode == "synthetic":
        # The small fixture exercises the loader and detector without random transformations.
        opts.update(dict.fromkeys(AUGMENTATION, 0.0))
    else:
        opts.update(config["augmentation"])
        selected = config["production"]["selected"]
        requested = {"imgsz": imgsz, "batch": batch, "workers": workers, "device": device}
        if any(value is not None and value != selected[key] for key, value in requested.items()):
            raise ValueError("Production overrides must match the selected configuration")
        opts.update({key: selected[key] for key in ("imgsz", "batch", "workers")})
        device = selected["device"]
    opts.update({k: v for k, v in {"imgsz": imgsz, "batch": batch, "workers": workers}.items() if v is not None})
    resolution(opts["imgsz"])
    integer(opts["batch"], 1, "batch")
    integer(opts["workers"], 0, "workers")
    resolved = resolve_device(device or "auto")
    if resolved.type == "cpu" and (opts["workers"] or opts["amp"]):
        raise ValueError("CPU mode requires workers=0 and AMP disabled in the configuration")
    opts["device"] = "0" if resolved.type == "cuda" else "cpu"
    get_cfg(overrides=opts)
    return opts


def selection_contract():
    if ultralytics_version != IMPLEMENTATION_VERSION:
        raise ValueError("Revalidate Ultralytics detector fitness and callbacks after a version change")
    metric = Metric()
    # Probe the four basis vectors for [precision, recall, mAP50, mAP50-95].
    weights = []
    for index in range(4):
        metric.mean_results = lambda index=index: [float(i == index) for i in range(4)]
        weights.append(metric.fitness())
    if weights != [0, 0, 0, 1]:
        raise ValueError(f"Installed detector fitness differs from validation mAP50-95: {weights}")
    return {"metric": METRIC, "ultralytics": ultralytics_version, "fitness_weights_p_r_map50_map50_95": weights,
            "native_best_tie_policy": "last epoch with tied maximum fitness", "selection_split": "val"}


def inspect_architecture(config, classes):
    """Use the installed architecture YAML and one seeded, CPU-only inference check."""
    if set(classes) != set(range(config["class_count"])):
        raise ValueError("Class IDs do not match the canonical taxonomy")
    options = config["synthetic"]["options"]
    definition = yaml_model_load(installed_architecture(config))
    if definition["scale"] != "s":
        raise ValueError("Installed architecture loader did not choose YOLO11s scale")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 2))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(options["seed"])
            model = DetectionModel(deepcopy(definition), ch=3, nc=len(classes), verbose=False).eval()
        size = options["imgsz"]
        with torch.inference_mode():
            output = model(torch.zeros(1, 3, size, size))
        decoded = output[0] if isinstance(output, tuple) else output
    finally:
        torch.set_num_threads(threads)
    head = model.model[-1]
    strides = [int(s) for s in head.stride]
    anchors = sum((size // stride) ** 2 for stride in strides)
    if (type(head).__name__, head.nc, strides, tuple(decoded.shape)) != (
            "Detect", len(classes), [8, 16, 32], (1, 4 + len(classes), anchors)):
        raise ValueError("Unexpected detection head, strides or output shape")
    if not torch.isfinite(decoded).all():
        raise ValueError("Non-finite outputs from the architecture smoke forward")
    return {
        "architecture": config["architecture"], "scale": definition["scale"],
        "scale_factors_depth_width_max_channels": definition["scales"]["s"],
        "definition_sha256": architecture_fingerprint(definition),
        "backbone": definition["backbone"], "neck_and_head": definition["head"],
        "module_counts": {name: sum(type(m).__name__ == name for m in model.modules())
                          for name in ("Conv", "C3k2", "SPPF", "C2PSA", "Upsample", "Concat", "Detect")},
        "detection_sources": head.f, "strides": strides, "head": type(head).__name__, "reg_max": head.reg_max,
        "class_count": head.nc, "class_mapping": classes, "raw_channels_per_location": head.no,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "forward": {"device": "cpu", "input_shape": [1, 3, size, size],
                    "output_shape": list(decoded.shape), "finite": True, "seed": options["seed"]},
        "input_size_rule": "Square candidate sizes are stride-32 aligned; dynamic spatial architecture.",
        "candidate_imgsz": config["production"]["candidate_imgsz"],
        "selection": selection_contract(),
    }


def validate_benchmark(config, benchmark):
    required = {"schema_version", "execute_in_phase", "resolutions", "batches", "workers",
                "strategy", "fixture", "metrics", "limitations"}
    keys(benchmark, required | ({"execution"} if "execution" in benchmark else set()), "benchmark")
    if (benchmark["schema_version"], benchmark["execute_in_phase"]) != (1, "4.3"):
        raise ValueError("Benchmark belongs to Phase 4.3")
    if benchmark["resolutions"] != config["production"]["candidate_imgsz"]:
        raise ValueError("Benchmark sizes differ from model candidates")
    for name, lower in (("batches", 1), ("workers", 0)):
        values = benchmark[name]
        if not isinstance(values, list) or len(values) < 2:
            raise ValueError(f"Benchmark {name} requires multiple candidates")
        for value in values:
            integer(value, lower, name)
        if values != sorted(set(values)):
            raise ValueError(f"Benchmark {name} must be unique and ascending")
    strategy = benchmark["strategy"]
    keys(strategy, {"batch_sweep", "batch_sweep_workers", "worker_sweep", "max_worker_sweep_pairs",
                    "min_gpu_headroom_fraction", "oom_recovery"}, "benchmark strategy")
    if (strategy["batch_sweep"], strategy["worker_sweep"], strategy["oom_recovery"]) != (
            "ascending_until_oom_or_headroom_floor", "only_promising_safe_resolution_batch_pairs",
            "restart_trial_in_fresh_process_and_retain_last_safe_batch"):
        raise ValueError("Unsupported adaptive sweep or OOM recovery policy")
    integer(strategy["max_worker_sweep_pairs"], 1, "max_worker_sweep_pairs")
    integer(strategy["batch_sweep_workers"], 0, "batch_sweep_workers")
    number(strategy["min_gpu_headroom_fraction"], .01, .99, "min_gpu_headroom_fraction")
    if (strategy["batch_sweep_workers"] not in benchmark["workers"]
            or strategy["max_worker_sweep_pairs"] > len(benchmark["resolutions"])):
        raise ValueError("Invalid adaptive worker-sweep limits")
    if "execution" in benchmark:
        execution = benchmark["execution"]
        keys(execution, {"warmup_batches", "measurement_optimizer_cycles", "trial_timeout_seconds",
                         "worker_sweep_pairs", "confirmation_pairs"}, "benchmark execution")
        for key, minimum in (("warmup_batches", 1), ("measurement_optimizer_cycles", 2),
                             ("trial_timeout_seconds", 10), ("worker_sweep_pairs", 1),
                             ("confirmation_pairs", 1)):
            integer(execution[key], minimum, key)
        if (execution["worker_sweep_pairs"] > strategy["max_worker_sweep_pairs"]
                or execution["confirmation_pairs"] > len(benchmark["resolutions"])):
            raise ValueError("Execution sweep limits exceed the adaptive plan")
    fixture = benchmark["fixture"]
    keys(fixture, {"scope", "density_source", "dimensions_source", "target_mean_boxes_per_image", "distribution"},
         "benchmark fixture")
    if fixture["scope"] != "synthetic_only":
        raise ValueError("Benchmark fixture must be synthetic only")
    keys(fixture["target_mean_boxes_per_image"], {"train", "val", "test"}, "benchmark density")
    for value in fixture["target_mean_boxes_per_image"].values():
        number(value, 1, math.inf, "target_mean_boxes_per_image")
    metrics = {"actual_optimizer_updates", "amp_overflow_skips_if_available", "train_images_per_second",
               "validation_images_per_second", "data_loading_seconds", "first_batch_seconds",
               "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "gpu_headroom_fraction",
               "oom_events", "estimated_full_training_seconds"}
    if set(benchmark["metrics"]) != metrics or len(benchmark["metrics"]) != len(metrics):
        raise ValueError("Benchmark metrics are incomplete or duplicated")
    return benchmark


def benchmark_candidate(dataset, model_config=None):
    receipt = read_json(dataset.project_root / "reports/phase_4_3/recommended_configuration.json")
    if model_config and model_config.get("experiment") == RESOLUTION_EXPERIMENT:
        return receipt["by_resolution"]["960"]
    return receipt["provisional"]


def real_preflight(dataset, model_config=None):
    """Check the existing detection approval receipts without walking the dataset."""
    config = dataset.settings
    freeze = read_json(dataset.path("freeze_receipt"))
    baseline = read_json(dataset.path("readiness_receipt"))
    technical = read_json(dataset.project_root / "reports/phase_4_1_technical/technical_readiness.json")
    smoke = read_json(dataset.project_root / "reports/phase_4_3/technical_readiness.json")
    approval = read_json(dataset.path("authorization_evidence"))
    source = config["source_id"]
    shared_rights = _read_yaml(dataset.project_root / "configs/dataset_readiness_sources.yaml")[source]
    snapshot = config["snapshot_id"]
    if (freeze["split_version"] != snapshot or approval["identity"]["split_version"] != snapshot
            or freeze["snapshot_version"] != technical["freeze_version"]
            or baseline["snapshot_version"] != freeze["snapshot_version"]
            or any(technical["manifest_fingerprints"].get(split) != freeze["manifest_and_input_sha256"][path]
                   for split, path in config["manifests"].items())):
        raise ValueError("Phase 4.1 readiness and frozen detection snapshot differ")
    copyright_verified = (freeze["source_provenance"][source]["training_rights"] == shared_rights["training_rights"] == "READY"
                  and approval["primary"]["internal_academic_training_authorized"] is True)
    decision = academic_use_decision(dataset.project_root, config, freeze, approval)
    dataset_ready = (technical["dataset_configuration"] == technical["dataset_technical"] == smoke["dataset_technical"]
                     == "READY" and smoke["freeze_version"] == freeze["snapshot_version"]
                     and smoke["manifest_fingerprints"] == technical["manifest_fingerprints"]
                     and not baseline["computer_vision"]["task_issues"]["detection"])
    model_ready = smoke["model_configuration"] == smoke["synthetic_training"] == "READY"
    if model_config is not None:
        provisional = benchmark_candidate(dataset, model_config)
        selected = model_config["production"]["selected"]
        model_ready = model_ready and provisional["repeat_confirmed"] and provisional["stable_within_20_percent"] and all(
            selected[key] == provisional[key] for key in ("imgsz", "batch", "workers"))
    training_gate = baseline["readiness"]["yolo11s_training"]["status"]
    frozen_gate = freeze["readiness_decisions"]["yolo11s_training"]["status"]
    return {"snapshot": snapshot, "freeze_version": freeze["snapshot_version"],
            "manifest_fingerprints": technical["manifest_fingerprints"],
            "authorization": "READY" if copyright_verified else "CONDITIONAL",
            "verified_copyright_authorization": "DOCUMENTED" if copyright_verified else "UNVERIFIED",
            "academic_use_policy": decision,
            "dataset_technical": "READY" if dataset_ready else "BLOCKED",
            "model_technical": "READY" if model_ready else "BLOCKED",
            "legacy_production_gate": training_gate, "frozen_production_gate": frozen_gate,
            "production_training": "READY" if decision["status"] == "APPROVED" and dataset_ready and model_ready
            else "BLOCKED"}


def require_real_preflight(state):
    require_academic_use(state.get("academic_use_policy", {"status": "PENDING"}))
    if state["production_training"] != "READY":
        raise PermissionError("Real YOLO11s use is closed by the existing technical readiness gates")


def checkpoint_improved(previous, current):
    """Native best.pt is updated on ties as well as strict improvements."""
    return previous is None or current >= previous


class TrainingProgress:
    """Consume native trainer events. Print on a time throttle and persist epoch metrics."""

    def __init__(self, directory, interval, *, elapsed_clock=monotonic, printer=print, best=None,
                 controlled_batch=None):
        self.directory = directory
        self.interval = interval
        self.clock = elapsed_clock
        self.printer = printer
        self.best = best
        self.controlled_batch = controlled_batch
        self.epoch = None
        self.epochs_logged = 0

    def emit(self, message, record=None):
        self.printer(message, flush=True)
        if record is not None:
            with (self.directory / "progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")

    def start(self, trainer):
        if self.controlled_batch is not None:
            self.track_optimizer(trainer)
        self.started = self.last_batch_log = self.clock()
        self.emit(f"Training started at epoch {trainer.start_epoch + 1}/{trainer.epochs}",
                  {"event": "training_started", "start_epoch": trainer.start_epoch + 1, "epochs": trainer.epochs})

    def epoch_start(self, trainer):
        self.epoch = trainer.epoch
        self.epoch_started = self.clock()
        self.batches = self.images = 0
        self.optimizer_attempts = self.optimizer_updates = self.amp_overflow_skips = 0
        self.emit(f"Epoch {self.epoch + 1}/{trainer.epochs} started")

    def track_optimizer(self, trainer):
        if not trainer.amp:
            raise RuntimeError("Native AMP did not pass for the controlled CUDA experiment")
        step_hooks = 0

        def stepped(*_args):
            nonlocal step_hooks
            step_hooks += 1

        trainer.optimizer.register_step_post_hook(stepped)
        native_step = trainer.optimizer_step

        def observed_step():
            before = step_hooks
            scale = trainer.scaler.get_scale()
            native_step()
            self.optimizer_attempts += 1
            if trainer.scaler.get_scale() < scale:
                # Fused AdamW can invoke callbacks even when AMP suppresses its update.
                self.amp_overflow_skips += 1
            elif step_hooks > before:
                self.optimizer_updates += 1

        def require_controlled_batch(active):
            if active.train_loader.batch_size != self.controlled_batch:
                raise RuntimeError("Native batch resize would invalidate the controlled experiment")

        trainer.optimizer_step = observed_step
        trainer.add_callback("on_train_batch_start", require_controlled_batch)

    @staticmethod
    def losses(values):
        if isinstance(values, Mapping):
            return {key: float(values[key]) for key in LOSS_NAMES}
        return dict(zip(LOSS_NAMES, (float(value) for value in values), strict=True))

    @staticmethod
    def memory(trainer):
        if trainer.device.type == "cuda":
            return {"allocated_mib": torch.cuda.memory_allocated(trainer.device) / 2**20,
                    "reserved_mib": torch.cuda.memory_reserved(trainer.device) / 2**20}
        return {"allocated_mib": 0.0, "reserved_mib": 0.0}

    def batch_end(self, trainer):
        # Only single-device runs are supported. The loader may have a short final batch.
        loader = trainer.train_loader
        total = len(loader)
        remaining = len(loader.dataset) - self.images
        images = min(loader.batch_size, remaining)
        self.images += max(0, images)
        self.batches += 1
        now = self.clock()
        if not (self.batches in (1, total) or now - self.last_batch_log >= self.interval):
            return
        self.last_batch_log = now
        epoch_elapsed = max(now - self.epoch_started, 1e-6)
        eta = epoch_elapsed * max(0, total - self.batches) / self.batches
        losses, memory = self.losses(trainer.loss_items), self.memory(trainer)
        lr = trainer.optimizer.param_groups[0]["lr"]
        self.emit(f"Epoch {self.epoch + 1}/{trainer.epochs} batch {self.batches}/{total} "
                  f"box {losses['box_loss']:.4g} cls {losses['cls_loss']:.4g} dfl {losses['dfl_loss']:.4g} "
                  f"lr {lr:.4g} elapsed {now - self.started:.1f}s epoch ETA {eta:.1f}s "
                  f"{self.images / epoch_elapsed:.1f} img/s "
                  f"CUDA {memory['allocated_mib']:.0f}/{memory['reserved_mib']:.0f} MiB allocated/reserved")

    def train_epoch_end(self, trainer):
        self.training_seconds = max(self.clock() - self.epoch_started, 1e-6)

    def checkpoint(self, trainer):
        current = float(trainer.metrics[VAL_METRICS["map50_95"]])
        if not math.isfinite(current) or not math.isclose(current, float(trainer.fitness), abs_tol=1e-12):
            raise RuntimeError("Native best-checkpoint fitness no longer matches validation mAP50-95")
        improved = checkpoint_improved(self.best, current)
        if improved:
            self.best = current
            self.emit(f"Best checkpoint updated at epoch {trainer.epoch + 1}: validation mAP50-95 {current:.6f}")
        _atomic_json(self.directory / "checkpoint_receipt.json",
                     {"last": signature(trainer.last), "epoch": trainer.epoch + 1,
                      "effective_batch": trainer.batch_size,
                      "selection_metric": METRIC, "best_value": self.best})

    def epoch_end(self, trainer):
        # Native final_eval invokes this event with an extra step for the saved best model.
        if trainer.epoch != self.epoch:
            return
        self.epochs_logged += 1
        now = self.clock()
        elapsed = now - self.started
        eta = elapsed / self.epochs_logged * max(0, trainer.epochs - trainer.epoch - 1)
        validation = {name: float(trainer.metrics[key]) for name, key in VAL_METRICS.items()}
        record = {"event": "epoch_completed", "epoch": trainer.epoch + 1, "batch_count": self.batches,
                  "images": self.images, "elapsed_seconds": elapsed, "eta_seconds": eta,
                  "train_images_per_second": self.images / self.training_seconds,
                  "train_loss": self.losses(trainer.tloss), "validation": validation,
                  "validation_loss": {k: float(v) for k, v in trainer.metrics.items() if k.startswith("val/")},
                  "learning_rates": {k: float(v) for k, v in trainer.lr.items()}, "cuda": self.memory(trainer),
                  "best_map50_95": self.best}
        if self.controlled_batch is not None:
            record.update(optimizer_attempts=self.optimizer_attempts, optimizer_updates=self.optimizer_updates,
                          amp_overflow_skips=self.amp_overflow_skips, accumulation_end=trainer.accumulate,
                          native_amp=bool(trainer.amp))
        self.emit(f"Epoch {trainer.epoch + 1}/{trainer.epochs} complete "
                  + " ".join(f"{k} {v:.4f}" for k, v in validation.items())
                  + f" | elapsed {elapsed:.1f}s ETA {eta:.1f}s", record)

    def end(self, trainer):
        self.emit(f"Training complete after epoch {trainer.epoch + 1}",
                  {"event": "training_completed", "epoch": trainer.epoch + 1, "best_map50_95": self.best})

    def attach(self, trainer):
        events = {"on_train_start": self.start, "on_train_epoch_start": self.epoch_start,
                  "on_train_batch_end": self.batch_end, "on_train_epoch_end": self.train_epoch_end,
                  "on_model_save": self.checkpoint, "on_fit_epoch_end": self.epoch_end,
                  "on_train_end": self.end}
        if events.keys() - trainer.callbacks.keys():
            raise ValueError("Installed trainer is missing required progress callbacks")
        for name, callback in events.items():
            trainer.add_callback(name, callback)


def validate_resume(saved, expected, checkpoint, receipt):
    if saved != expected:
        changed = sorted(key for key in expected.keys() | saved.keys() if saved.get(key) != expected.get(key))
        raise ValueError(f"Resume configuration or provenance differs: {', '.join(changed)}")
    if (receipt["selection_metric"] != METRIC or receipt["last"] != signature(checkpoint)
            or receipt["effective_batch"] != expected["options"]["batch"]
            or not 0 < receipt["epoch"] < expected["options"]["epochs"]):
        raise ValueError("last.pt does not match the recorded resumable checkpoint")


def pretrained_receipt(path, expected_digest, production):
    if path is None or expected_digest is None:
        raise ValueError("Supply an existing official yolo11s.pt and its verified --weights-sha256")
    source = production["weights_source"]
    if expected_digest != source["sha256"]:
        raise ValueError("Expected digest differs from the pinned official SHA-256")
    path = Path(path).resolve(strict=True)
    if (path.name != production["weights"] or not path.is_file()
            or path.stat().st_size != source["bytes"] or file_hash(path) != expected_digest):
        raise ValueError("Local official weight filename or SHA-256 mismatch")
    return {"path": str(path), "sha256": expected_digest, "revision": source["revision"]}


def prepare_pretrained_weights(dataset, config, destination):
    require_real_preflight(real_preflight(dataset, config))
    production = config["production"]
    source = production["weights_source"]
    destination = Path(destination).resolve()
    if destination.name != production["weights"]:
        raise ValueError("Destination must be named yolo11s.pt")
    if not destination.is_relative_to(dataset.workspace):
        raise ValueError("Store the official checkpoint in the configured SSD workspace")
    if destination.exists():
        return pretrained_receipt(destination, source["sha256"], production)
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/Ultralytics/YOLO11/resolve/{source['revision']}/{production['weights']}"
    pending = None
    try:
        digest = sha256()
        count = 0
        with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output:
            pending = Path(output.name)
            with urlopen(url, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    count += len(block)
                    if count > source["bytes"]:
                        raise ValueError("Official download exceeded its pinned size")
                    output.write(block)
                    digest.update(block)
        if count != source["bytes"] or digest.hexdigest() != source["sha256"]:
            raise ValueError("Official weight download failed its pinned size or SHA-256 check")
        # Publish without replacing a separately prepared checkpoint.
        import os
        try:
            os.link(pending, destination)
        except FileExistsError:
            return pretrained_receipt(destination, source["sha256"], production)
        return {"path": str(destination), "sha256": source["sha256"], "revision": source["revision"]}
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def production_gpu_preflight(dataset, model_config=None):
    if not torch.cuda.is_available():
        return {"status": "BLOCKED", "reason": "CUDA unavailable"}
    free, total = torch.cuda.mem_get_info(0)
    benchmark = benchmark_candidate(dataset, model_config)
    threshold = read_json(dataset.project_root / "reports/phase_4_3/benchmark_results.json")[
        "configuration"]["strategy"]["min_gpu_headroom_fraction"]
    minimum = benchmark["peak_reserved_bytes"] + math.ceil(total * threshold)
    return {"status": "READY" if free >= minimum else "BLOCKED", "name": torch.cuda.get_device_name(0),
            "free_bytes": free, "total_bytes": total, "required_free_bytes": minimum,
            "minimum_headroom_fraction": threshold, "basis": "Phase 4.3 peak reserved plus device headroom",
            "benchmark_resolution": benchmark["imgsz"], "benchmark_peak_reserved_bytes": benchmark["peak_reserved_bytes"]}


def verify_experiment_cache(project, dataset, config, state, pretrained):
    """Validate the baseline's staged train/val bytes by their existing cache receipts."""
    require_real_preflight(state)
    run = project.checkpoints_dir / "yolo11s/phase-4-4-yolo11s"
    baseline = read_json(run / "run_config.json")
    completion = read_json(run / "completed.json")
    options = training_options(config, "production")
    if (completion["status"] != "complete" or completion["test_used"] or baseline["scope"] != "production"
            or baseline["pretrained"] != pretrained or baseline["snapshot"] != state["snapshot"]
            or baseline["freeze_version"] != state["freeze_version"]
            or baseline["architecture"] != config["architecture"] or baseline["selection_metric"] != METRIC
            or baseline["architecture_sha256"] != architecture_fingerprint(yaml_model_load(installed_architecture(config)))
            or baseline["classes"] != list(dataset.classes.values())
            or baseline["ultralytics"] != ultralytics_version or baseline["pytorch"] != torch.__version__
            or baseline["options"] != dict(options, imgsz=640, batch=16)):
        raise ValueError("960 px experiment differs from the baseline control or pretrained receipt")
    staged_yaml = Path(_read_yaml(run / "args.yaml")["data"]).resolve(strict=True)
    root = staged_yaml.parent
    if not root.is_relative_to(dataset.cache.resolve()) or root.name != baseline["cache_key"][:32]:
        raise ValueError("Baseline staging directory does not match the cache receipt")
    native = _read_yaml(staged_yaml)
    spec = {"path": root.as_posix(), "train": "images/train", "val": "images/val",
            "names": dataset.classes, "nc": len(dataset.classes)}
    if any(native[key] != value for key, value in spec.items()):
        raise ValueError("Baseline dataset YAML differs from the expected training/validation layout")
    inventory = read_json(root / "inventory.json")
    if any(inventory[key] != baseline[key] for key in ("cache_key", "snapshot")):
        raise ValueError("Baseline SSD inventory identity mismatch")
    manifest_receipts = {}
    counts = dict.fromkeys(("train", "val"), 0)
    expected_paths = {split: {kind: set() for kind in ("images", "labels")} for split in counts}
    for split in counts:
        digest = file_hash(dataset.project_root / dataset.settings["manifests"][split])
        if any(entry[split] != digest for entry in
               (baseline["manifests"], state["manifest_fingerprints"], inventory["manifests"])):
            raise ValueError(f"Frozen {split} fingerprint differs from baseline staging")
        manifest_receipts[split] = digest
    for row in inventory["samples"]:
        split = row["split"]
        if split not in counts:
            continue
        counts[split] += 1
        for kind, key, digest_key in (("images", "cached_image", "image_sha256"),
                                      ("labels", "cached_label", "annotation_sha256")):
            name = row[key]
            path = root / name
            entry = inventory["files"][name]
            if (path.parent != root / kind / split or path.resolve() != path
                    or entry["sha256"] != row[digest_key] or signature(path) != entry["signature"]
                    or name in expected_paths[split][kind]):
                raise ValueError(f"Invalid cached {split} input: {path}")
            expected_paths[split][kind].add(name)
    for split, count in counts.items():
        if count != dataset.settings["expected"][split]["images"]:
            raise ValueError(f"Incorrect cached image count for {split}")
        for kind in ("images", "labels"):
            files = {path.relative_to(root).as_posix() for path in (root / kind / split).iterdir()}
            if files != expected_paths[split][kind]:
                raise ValueError(f"Unexpected cached files in {kind}/{split}")
    return {"spec": spec, "cache_key": inventory["cache_key"], "snapshot": inventory["snapshot"],
            "manifests": manifest_receipts, "counts": counts}


def run_training(project, dataset, config, *, run_name, scope=None, resume=False, imgsz=None,
                 batch=None, workers=None, device=None, weights=None, weights_sha256=None, observer=None):
    """Explicit future execution only. No training is performed by Phase 4.2 inspection."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_name):
        raise ValueError("Use a simple run name up to 64 characters")
    experiment = config.get("experiment")
    if experiment and run_name != experiment:
        raise ValueError(f"Resolution experiment requires run name {experiment}")
    runs = project.checkpoints_dir.resolve() / "yolo11s"
    directory = runs / run_name
    if directory.resolve() != directory or (resume and not directory.is_dir()):
        raise ValueError("Invalid existing YOLO11s run directory")
    if not resume and directory.exists():
        raise ValueError("Run already exists. Choose a fresh run name or explicitly resume")
    receipt_path = directory / "run_config.json"
    saved = read_json(receipt_path) if resume else None
    if saved:
        if (directory / "completed.json").exists():
            raise ValueError("Completed YOLO11s runs cannot be resumed")
        if any(value is not None for value in (scope, imgsz, batch, workers, device, weights, weights_sha256)):
            raise ValueError("Resume uses recorded settings and accepts no training overrides")
        scope = saved["scope"]
        old_opts = saved["options"]
        imgsz, batch, workers = (old_opts[key] for key in ("imgsz", "batch", "workers"))
        device = "cpu" if old_opts["device"] == "cpu" else "cuda"
        if saved["pretrained"]:
            weights = saved["pretrained"]["path"]
            weights_sha256 = saved["pretrained"]["sha256"]
    if scope not in {"synthetic", "production"}:
        raise ValueError("Explicit synthetic or production scope required")
    if experiment and scope != "production":
        raise ValueError("The controlled resolution experiment requires production scope")
    academic = None
    if scope == "production":
        state = real_preflight(dataset, config)
        require_real_preflight(state)
        academic = state["academic_use_policy"]
        print(academic["warnings"][0], flush=True)
        if production_gpu_preflight(dataset, config)["status"] != "READY":
            raise RuntimeError("Available GPU memory is below the production preflight requirement")
    options = training_options(config, scope, imgsz=imgsz, batch=batch, workers=workers, device=device)
    selection_contract()
    pretrained = pretrained_receipt(weights, weights_sha256, config["production"]) if scope == "production" else None
    reused = verify_experiment_cache(project, dataset, config, state, pretrained) if experiment else None
    if scope == "synthetic" and (weights is not None or weights_sha256 is not None):
        raise ValueError("Synthetic smoke runs cannot load weights")
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    with cache_lock(directory / ".run.lock"):
        if reused:
            inputs = {"snapshot": reused["snapshot"], "manifests": reused["manifests"],
                      "freeze_version": state["freeze_version"], "cache_key": reused["cache_key"]}
            print(f"Reusing verified SSD train/val cache: {reused['counts']}", flush=True)
        elif scope == "synthetic":
            fixture_path = directory / "synthetic_inputs"
            if (fixture_path.resolve() != fixture_path
                    or any(fixture_path.is_relative_to(path) for path in (dataset.dataset_root, dataset.label_root))):
                raise ValueError("Synthetic fixture directory overlaps a restricted dataset root")
            active = synthetic_config(dataset, fixture_path) if resume else create_synthetic(dataset, fixture_path)
            inventory = load_inventory(active, fixture=True)
        else:
            active = dataset
            inventory = load_inventory(active)
            verify_cached_audit(active, inventory, print)
            plan = cache_budget(active, inventory)
            if not plan["within_available_space"] or not plan["within_budget"]:
                raise ValueError("Real-data staging exceeds the configured storage limits")
        if not reused:
            inputs = {"snapshot": active.settings["snapshot_id"], "manifests": inventory.fingerprints,
                      "freeze_version": inventory.freeze_version, "cache_key": cache_identity(active, inventory)}
        model_path = installed_architecture(config)
        definition = yaml_model_load(model_path)
        expected = {"scope": scope, "architecture": config["architecture"], "options": options,
                    "architecture_sha256": architecture_fingerprint(definition),
                    **inputs, "classes": list(dataset.classes.values()), "pretrained": pretrained,
                    "selection_metric": METRIC, "model_config": config,
                    "ultralytics": ultralytics_version, "pytorch": torch.__version__}
        if academic is not None:
            expected["academic_use_policy"] = academic
        checkpoint = directory / "weights" / "last.pt"
        checkpoint_state = None
        if resume:
            checkpoint_state = read_json(directory / "checkpoint_receipt.json")
            validate_resume(saved, expected, checkpoint, checkpoint_state)
        if reused:
            data_yaml = directory / "train_val.yaml"
            if resume:
                if data_yaml.resolve() != data_yaml or _read_yaml(data_yaml) != reused["spec"]:
                    raise ValueError("Resume train/validation dataset YAML differs from the verified cache")
            else:
                atomic_write(data_yaml, lambda stream: yaml.safe_dump(reused["spec"], stream))
            data_yaml = str(data_yaml)
        else:
            data_yaml = stage_dataset(active, inventory)["yaml"]
        if not resume:
            _atomic_json(receipt_path, expected)
        args = {**options, "data": data_yaml, "project": str(runs), "name": run_name, "exist_ok": True,
                "model": str(model_path),
                "pretrained": pretrained["path"] if pretrained else False}
        if resume:
            # Native resume restores immutable training arguments and optimizer/scaler state from last.pt.
            args = {"model": str(checkpoint), "resume": str(checkpoint), "data": data_yaml,
                    "device": options["device"], "save_dir": str(directory), "mode": "train", "task": "detect"}
        from ultralytics.models.yolo.detect import DetectionTrainer
        execution = nullcontext()
        if scope == "production":
            from .yolo11s_performance import offline_ultralytics
            execution = offline_ultralytics()
        with execution:
            trainer = DetectionTrainer(overrides=args)
            if trainer.save_dir.resolve() != directory:
                raise ValueError("Ultralytics did not use the reserved run directory")
            initial_best = checkpoint_state["best_value"] if checkpoint_state else None
            TrainingProgress(directory, config["progress_interval_seconds"], best=initial_best,
                             controlled_batch=options["batch"] if experiment else None).attach(trainer)
            if observer is not None:
                if scope != "synthetic":
                    raise ValueError("Diagnostic trainer observers are synthetic-only")
                observer.attach(trainer)
            trainer.train()
        _atomic_json(directory / "completed.json", {"status": "complete", "test_used": False,
                                                   "best": str(trainer.best), "last": str(trainer.last)})

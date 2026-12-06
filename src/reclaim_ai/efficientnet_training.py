"""Synthetic and approved-manifest EfficientNet-B0 training and resume."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .classification_data import ClassificationDataset, prepare_cache, synthetic_manifests
from .config import _read_yaml
from .devices import resolve_device
from .logging_utils import flush_logger
from .reproducibility import seed_everything
from .training import CheckpointManager, EpochProgress, _atomic_json


def training_batch(model, optimizer, scaler, images, labels, device, amp, *,
                   non_blocking=True, channels_last=False, class_weights=None):
    images = images.to(device, non_blocking=non_blocking,
                       memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    labels = labels.to(device, non_blocking=non_blocking)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, enabled=amp):
        loss = nn.functional.cross_entropy(model(images), labels, weight=class_weights)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.detach()


def timings_stage(logger, timings, name, operation, sync=None):
    logger.info("Initialization started: %s", name)
    flush_logger(logger)
    start = perf_counter()
    value = operation()
    if sync:
        sync()
    timings[name] = round(perf_counter() - start, 6)
    logger.info("Initialization completed: %s in %.3fs", name, timings[name])
    flush_logger(logger)
    return value


def validate_settings(settings):
    if settings["architecture"] != "efficientnet_b0" or settings["initialization"] != "random":
        raise ValueError("This batch supports EfficientNet-B0 with random initialization")
    for field, low, high in (("batch_size", 2, 32), ("image_size", 64, 224),
                             ("num_workers", 0, 8), ("max_cache_mib", 1, 10240)):
        count = settings[field]
        if type(count) is not int or not low <= count <= high:
            raise ValueError(f"{field} must be an integer in {low}..{high}")
    sizes = settings["synthetic"]
    if (set(sizes) != {"train", "val", "test"}
            or any(type(count) is not int or not 4 <= count <= 256 for count in sizes.values())
            or sizes["train"] % settings["batch_size"] == 1):
        raise ValueError("Invalid synthetic sample counts or singleton training minibatch")
    if not math.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0:
        raise ValueError("Invalid learning rate")
    if not math.isfinite(settings["weight_decay"]) or settings["weight_decay"] < 0:
        raise ValueError("Invalid weight decay")


def validate_production_settings(settings):
    expected = {
        "initialization": "imagenet",
        "weights": "IMAGENET1K_V1",
        "image_size": 224,
        "num_classes": 4,
        "optimizer": "adamw",
        "scheduler": "cosine_annealing",
        "class_weight_strategy": "balanced",
        "early_stopping_patience": 10,
        "selection_metric": "validation_macro_f1",
        "amp": True,
    }
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError("Production settings must use ImageNet EfficientNet-B0, 224px, 4 classes, "
                         "cosine annealing, patience 10, validation macro F1 and AMP")
    for field, low, high in (("batch_size", 2, 64), ("num_workers", 0, 8), ("max_epochs", 1, 50)):
        count = settings.get(field)
        if type(count) is not int or not low <= count <= high:
            raise ValueError(f"Production {field} must be an integer in {low}..{high}")
    for field, allow_zero in (("backbone_learning_rate", False), ("classifier_learning_rate", False),
                              ("weight_decay", True)):
        value = settings.get(field)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or (value < 0 if allow_zero else value <= 0)):
            raise ValueError(f"Invalid production {field}")


def training_class_weights(samples, num_classes):
    """Return counts and balanced weights using training rows only."""
    counts = Counter(sample.label for sample in samples)
    if set(counts) != set(range(num_classes)):
        raise ValueError("Every canonical class must occur in the training split")
    weights = [len(samples) / (num_classes * counts[index]) for index in range(num_classes)]
    return counts, weights


def evaluate(model, loader, device, amp):
    model.eval()
    loss, correct, total = 0.0, 0, 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
                batch_loss = nn.functional.cross_entropy(logits, labels, reduction="sum")
            loss += batch_loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.numel()
    return {"loss": loss / total, "accuracy": correct / total, "samples": total}


def evaluate_production(model, loader, device, num_classes, amp):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels_on_device = labels.to(device, non_blocking=device.type == "cuda")
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
                loss_sum += nn.functional.cross_entropy(logits, labels_on_device, reduction="sum").item()
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels_on_device).sum().item()
            total += labels.numel()
            bins = torch.bincount(
                (labels * num_classes + predictions.cpu()), minlength=num_classes**2
            )
            confusion += bins.reshape(num_classes, num_classes)
    if total == 0:
        raise ValueError("Cannot evaluate an empty classification split")
    true_positive = confusion.diag().to(torch.float64)
    denominator = 2 * true_positive + confusion.sum(dim=0) - true_positive + confusion.sum(dim=1) - true_positive
    class_f1 = torch.where(denominator > 0, 2 * true_positive / denominator, 0)
    return {"loss": loss_sum / total, "accuracy": correct / total,
            "macro_f1": class_f1.mean().item(), "samples": total}


def run_real(project, settings, logger, *, run_dir, cache_dir, device_preference, epochs,
             resume, snapshot, classes, rows):
    """Train approved frozen manifests, selecting checkpoints only on validation macro F1."""
    validate_settings(settings)
    production = settings["production"]
    validate_production_settings(production)
    if type(epochs) is not int or not 1 <= epochs <= production["max_epochs"]:
        raise ValueError(f"Real training epochs must be in 1..{production['max_epochs']}")
    if set(classes) != set(range(production["num_classes"])):
        raise ValueError("Expected the four frozen classification classes")
    if set(rows) != {"train", "val", "test"} or any(not rows[split] for split in rows):
        raise ValueError("Frozen manifests must contain non-empty train, validation and test splits")
    if any(sample.label not in classes for split in rows.values() for sample in split):
        raise ValueError("Frozen manifest contains a label outside the canonical classes")

    start = perf_counter()
    timings = {}
    device = timings_stage(logger, timings, "device", lambda: resolve_device(device_preference))
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else lambda: None
    if device.type == "cuda":
        timings_stage(logger, timings, "cuda_context", torch.cuda.init, sync)
        torch.cuda.reset_peak_memory_stats(device)
    timings_stage(logger, timings, "random_seed", lambda: seed_everything(project.seed))

    input_digest = sha256(json.dumps(
        {split: [(sample.digest, sample.label) for sample in samples]
         for split, samples in rows.items()}, sort_keys=True
    ).encode()).hexdigest()
    amp = production["amp"] and device.type == "cuda"
    configuration = {
        "mode": "train-real", "snapshot": snapshot, "settings": settings,
        "device": str(device), "amp": amp,
        "class_names": [classes[index] for index in range(production["num_classes"])],
        "input_sha256": input_digest, "trainer_schema_version": 1,
    }
    run_config = run_dir / "run_config.json"
    if resume:
        if not run_config.is_file() or json.loads(run_config.read_text(encoding="utf-8")) != configuration:
            raise ValueError("Checkpoint run configuration does not match the requested real-data run")
    elif run_dir.exists():
        raise ValueError("Run directory already exists; use --resume or a unique --run-name")
    else:
        run_dir.mkdir(parents=True)
        _atomic_json(run_config, configuration)

    cached_rows, cache_stats = timings_stage(
        logger, timings, "ssd_cache",
        lambda: prepare_cache(rows, cache_dir, settings["max_cache_mib"] * 1024**2, logger))
    datasets = timings_stage(
        logger, timings, "dataset_objects",
        lambda: {split: ClassificationDataset(samples, production["image_size"])
                 for split, samples in cached_rows.items()})

    def loader(split, seed):
        options = {}
        if production["num_workers"]:
            options = {"persistent_workers": True, "prefetch_factor": 2}
        return DataLoader(
            datasets[split], batch_size=production["batch_size"], shuffle=split == "train",
            num_workers=production["num_workers"], pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(seed), **options,
        )

    validation, test = timings_stage(
        logger, timings, "evaluation_loaders",
        lambda: (loader("val", project.seed), loader("test", project.seed)))

    def initialize_model():
        model = efficientnet_b0(weights=EfficientNet_B0_Weights[production["weights"]])
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, production["num_classes"])
        return model.to(device)

    model = timings_stage(logger, timings, "imagenet_model_and_device", initialize_model, sync)
    classifier_parameters = list(model.classifier.parameters())
    classifier_ids = {id(parameter) for parameter in classifier_parameters}
    backbone_parameters = [parameter for parameter in model.parameters() if id(parameter) not in classifier_ids]
    if not backbone_parameters or not classifier_parameters:
        raise ValueError("EfficientNet-B0 must expose separate backbone and classifier parameters")
    _, weights = training_class_weights(cached_rows["train"], production["num_classes"])
    class_weights = torch.tensor(
        weights,
        dtype=torch.float32, device=device,
    )

    def initialize_optimizer():
        optimizer = torch.optim.AdamW(
            [{"params": backbone_parameters, "lr": production["backbone_learning_rate"], "name": "backbone"},
             {"params": classifier_parameters, "lr": production["classifier_learning_rate"], "name": "classifier"}],
            weight_decay=production["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=production["max_epochs"])
        scaler = torch.amp.GradScaler(device.type, init_scale=128, enabled=amp)
        return optimizer, scheduler, scaler

    optimizer, scheduler, scaler = timings_stage(
        logger, timings, "optimizer_scheduler_scaler", initialize_optimizer)
    checkpoints = CheckpointManager(run_dir, mode="max", run_name=run_dir.name)
    first_epoch = 1
    if resume:
        metadata = timings_stage(
            logger, timings, "checkpoint_resume",
            lambda: checkpoints.resume(model, optimizer, scheduler=scheduler, scaler=scaler), sync)
        first_epoch = metadata.epoch + 1
    if first_epoch > epochs:
        raise ValueError("Choose a target epoch beyond the last completed checkpoint")
    history_path = run_dir / "metrics.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if resume and history_path.is_file() else []
    stale_epochs = (checkpoints.last_metadata.epoch - checkpoints.best_metadata.epoch
                    if resume and checkpoints.last_metadata and checkpoints.best_metadata else 0)

    for epoch in range(first_epoch, epochs + 1):
        train = loader("train", project.seed + epoch)
        progress = EpochProgress(logger, run_name=run_dir.name, total_epochs=epochs,
                                 total_batches=len(train), device=device)
        progress.start_epoch(epoch)
        model.train()
        epoch_start = perf_counter()
        first_batch_wait = None
        examples = 0
        skipped_updates = 0
        for batch, (images, labels) in enumerate(train, 1):
            if batch == 1:
                first_batch_wait = perf_counter() - epoch_start
                logger.info("Epoch %d first input batch ready in %.3fs", epoch, first_batch_wait)
                flush_logger(logger)
            examples += labels.numel()
            previous_scale = scaler.get_scale()
            loss = training_batch(model, optimizer, scaler, images, labels, device, amp,
                                  class_weights=class_weights)
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite real-data training loss")
            skipped_updates += scaler.get_scale() < previous_scale
            progress.batch(batch, {"cross_entropy": loss.item()})
        sync()
        train_seconds = perf_counter() - epoch_start
        optimizer_updates = len(train) - skipped_updates
        if optimizer_updates == 0:
            raise ValueError("Every mixed-precision optimizer update was skipped")

        validation_metrics = evaluate_production(
            model, validation, device, production["num_classes"], amp)
        scheduler.step()
        saved = checkpoints.save(
            model, optimizer, epoch=epoch, metric_name=production["selection_metric"],
            metric_value=validation_metrics["macro_f1"], scheduler=scheduler, scaler=scaler)
        stale_epochs = 0 if saved.is_best else stale_epochs + 1
        means = progress.end_epoch(validation_metrics=validation_metrics,
                                   checkpoint_metadata=asdict(saved))
        throughput = examples / train_seconds
        history.append({
            "epoch": epoch, "training_loss": means["cross_entropy"],
            "validation": validation_metrics, "first_batch_wait_seconds": first_batch_wait,
            "train_seconds": train_seconds, "train_images_per_second": throughput,
            "samples": examples, "optimizer_updates": optimizer_updates,
            "overflow_skips": skipped_updates,
            "learning_rates_next_epoch": [group["lr"] for group in optimizer.param_groups],
            "early_stopping_stale_epochs": stale_epochs,
            "peak_allocated_mib": (torch.cuda.max_memory_allocated(device) / 1024**2
                                   if device.type == "cuda" else None),
        })
        _atomic_json(history_path, history)
        logger.info("Epoch %d throughput %.2f images/s; validation macro F1 %.4f; stale epochs %d/%d",
                    epoch, throughput, validation_metrics["macro_f1"], stale_epochs,
                    production["early_stopping_patience"])
        flush_logger(logger)
        if stale_epochs >= production["early_stopping_patience"]:
            logger.info("Early stopping after epoch %d", epoch)
            flush_logger(logger)
            break

    best_payload = timings_stage(
        logger, timings, "best_checkpoint_restore",
        lambda: torch.load(checkpoints.best_metadata.path, map_location=device, weights_only=True), sync)
    model.load_state_dict(best_payload["model_state_dict"])
    test_metrics = timings_stage(
        logger, timings, "held_out_test_evaluation",
        lambda: evaluate_production(model, test, device, production["num_classes"], amp), sync)
    result = {
        "mode": "train-real", "snapshot": snapshot, "device": str(device), "amp": amp,
        "architecture": settings["architecture"], "initialization": production["initialization"],
        "initialization_seconds": timings, "resumed_from_epoch": first_epoch - 1,
        "cache": cache_stats, "epochs": history, "best_checkpoint": asdict(checkpoints.best_metadata),
        "test_best_checkpoint": test_metrics, "total_seconds": perf_counter() - start,
    }
    _atomic_json(run_dir / "training.json", result)
    return result


def run(project, settings, logger, *, run_dir, device_preference, epochs, resume=False):
    validate_settings(settings)
    if not 1 <= epochs <= 5:
        raise ValueError("Synthetic runs are capped at five epochs")
    start = perf_counter()
    timings = {}
    workspace = project.workspace_root or project.project_root / ".cache"
    cache = (workspace / settings["cache"]).resolve()
    classes = _read_yaml(project.project_root / "configs/taxonomies.yaml")["classification_classes"]
    if set(classes) != {0, 1, 2, 3}:
        raise ValueError("Expected the four frozen classification classes")
    identity = {"synthetic_fixture_version": 1, "seed": project.seed,
                "samples": settings["synthetic"], "image_size": settings["image_size"],
                "classes": [classes[key] for key in sorted(classes)]}
    fixture_id = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    device = timings_stage(logger, timings, "device", lambda: resolve_device(device_preference))
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else lambda: None
    if device.type == "cuda":
        timings_stage(logger, timings, "cuda_context", torch.cuda.init, sync)
        torch.cuda.reset_peak_memory_stats(device)
    timings_stage(logger, timings, "random_seed", lambda: seed_everything(project.seed))
    amp = settings["amp"] and device.type == "cuda"
    rows = timings_stage(logger, timings, "synthetic_fixture", lambda: synthetic_manifests(
        cache / "fixtures" / fixture_id, settings["synthetic"], classes, settings["image_size"], project.seed))
    input_digest = sha256(json.dumps({split: [(sample.digest, sample.label) for sample in samples]
                                     for split, samples in rows.items()}, sort_keys=True).encode()).hexdigest()
    configuration = {"mode": "synthetic", "fixture": fixture_id, "settings": settings,
                     "device": str(device), "amp": amp, "class_names": identity["classes"],
                     "input_sha256": input_digest, "trainer_schema_version": 1}
    run_config = run_dir / "run_config.json"
    if resume:
        if json.loads(run_config.read_text(encoding="utf-8")) != configuration:
            raise ValueError("Checkpoint run configuration does not match the requested synthetic run")
    elif run_dir.exists():
        raise ValueError("Run directory already exists; use --resume or a unique --run-name")
    else:
        run_dir.mkdir(parents=True)
        _atomic_json(run_config, configuration)
    rows, cache_stats = timings_stage(logger, timings, "ssd_cache", lambda: prepare_cache(
        rows, cache / "synthetic_images", settings["max_cache_mib"] * 1024**2, logger))
    datasets = timings_stage(logger, timings, "dataset_objects",
                             lambda: {split: ClassificationDataset(data, settings["image_size"])
                                      for split, data in rows.items()})

    def loader(split, seed):
        return DataLoader(datasets[split], batch_size=settings["batch_size"], shuffle=split == "train",
                          num_workers=settings["num_workers"], pin_memory=device.type == "cuda",
                          generator=torch.Generator().manual_seed(seed))

    validation, test = timings_stage(logger, timings, "evaluation_loaders",
                                     lambda: (loader("val", project.seed), loader("test", project.seed)))
    model = timings_stage(logger, timings, "model_and_device",
                          lambda: efficientnet_b0(weights=None, num_classes=len(classes)).to(device), sync)

    def optimizers():
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                      weight_decay=settings["weight_decay"])
        return (optimizer, torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.9),
                torch.amp.GradScaler(device.type, init_scale=128, enabled=amp))

    optimizer, scheduler, scaler = timings_stage(logger, timings, "optimizer_scheduler_scaler", optimizers)
    checkpoints = CheckpointManager(run_dir, run_name=run_dir.name)
    first_epoch = 1
    if resume:
        metadata = timings_stage(logger, timings, "checkpoint_resume", lambda: checkpoints.resume(
            model, optimizer, scheduler=scheduler, scaler=scaler), sync)
        first_epoch = metadata.epoch + 1
    if first_epoch > epochs:
        raise ValueError("Choose a target epoch beyond the last completed checkpoint")
    history_path = run_dir / "metrics.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if resume and history_path.is_file() else []
    for epoch in range(first_epoch, epochs + 1):
        train = loader("train", project.seed + epoch)
        progress = EpochProgress(logger, run_name=run_dir.name, total_epochs=epochs,
                                 total_batches=len(train), device=device)
        progress.start_epoch(epoch)
        model.train()
        epoch_start = perf_counter()
        first_batch_wait = None
        examples = 0
        skipped_updates = 0
        for batch, (images, labels) in enumerate(train, 1):
            if batch == 1:
                first_batch_wait = perf_counter() - epoch_start
                logger.info("Epoch %d first input batch ready in %.3fs", epoch, first_batch_wait)
                flush_logger(logger)
            examples += labels.numel()
            previous_scale = scaler.get_scale()
            loss = training_batch(model, optimizer, scaler, images, labels, device, amp)
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite synthetic training loss")
            skipped_updates += scaler.get_scale() < previous_scale
            progress.batch(batch, {"cross_entropy": loss.item()})
        sync()
        train_seconds = perf_counter() - epoch_start
        optimizer_updates = len(train) - skipped_updates
        if optimizer_updates == 0:
            raise ValueError("Every mixed-precision optimizer update was skipped")
        metrics = evaluate(model, validation, device, amp)
        scheduler.step()
        saved = checkpoints.save(model, optimizer, epoch=epoch, metric_name="validation_accuracy",
                                 metric_value=metrics["accuracy"], scheduler=scheduler, scaler=scaler)
        means = progress.end_epoch(validation_metrics=metrics, checkpoint_metadata=asdict(saved))
        history.append({"epoch": epoch, "training_loss": means["cross_entropy"], "validation": metrics,
                        "first_batch_wait_seconds": first_batch_wait, "train_seconds": train_seconds,
                        "train_images_per_second": examples / train_seconds, "samples": examples,
                        "optimizer_updates": optimizer_updates, "overflow_skips": skipped_updates,
                        "learning_rate_next_epoch": optimizer.param_groups[0]["lr"],
                        "peak_allocated_mib": (torch.cuda.max_memory_allocated(device)/1024**2
                                               if device.type == "cuda" else None)})
        _atomic_json(history_path, history)
    result = {"mode": "synthetic", "device": str(device), "amp": amp, "architecture": settings["architecture"],
              "initialization_seconds": timings, "resumed_from_epoch": first_epoch-1, "cache": cache_stats,
              "epochs": history, "test_last_checkpoint": evaluate(model, test, device, amp),
              "total_seconds": perf_counter()-start}
    _atomic_json(run_dir / "benchmark.json", result)
    return result


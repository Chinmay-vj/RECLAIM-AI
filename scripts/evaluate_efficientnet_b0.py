"""Evaluate the frozen Phase 3.6 EfficientNet-B0 run on its approved split."""

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import __version__ as torchvision_version
from torchvision.models import efficientnet_b0

from train_efficientnet_b0 import load_production_data
from reclaim_ai.classification_data import ClassificationDataset
from reclaim_ai.config import load_config
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.phase_3_6 import analyze, deliver

RUN = "etidv2-effb0"
SNAPSHOT = "etid_v2_only_v1_661e85b011"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_run(project, folder):
    config, history, training, index = (
        read_json(folder / name)
        for name in ("run_config.json", "metrics.json", "training.json", "checkpoints.json")
    )
    settings = config["settings"]
    production = settings["production"]
    require(production["snapshot_id"] == SNAPSHOT and settings["architecture"] == "efficientnet_b0"
            and production["image_size"] == 224 and production["num_classes"] == 4
            and production["expected_samples"] == {"train": 9562, "val": 2087, "test": 2087},
            "Unexpected production training configuration")
    require(all(config[key] == training[key] for key in ("mode", "snapshot", "device", "amp"))
            and config["mode"] == "train-real" and config["trainer_schema_version"] == 1
            and training["architecture"] == settings["architecture"]
            and training["initialization"] == production["initialization"],
            "Training summary disagrees with run configuration")
    epochs = len(history)
    require(epochs > 0 and history == training["epochs"] and
            [row["epoch"] for row in history] == list(range(1, epochs + 1)),
            "Training history is missing, inconsistent, or discontinuous")
    early = history[-1]["early_stopping_stale_epochs"] >= production["early_stopping_patience"]
    require(epochs == production["max_epochs"] or (early and epochs < production["max_epochs"]),
            f"Training incomplete after {epochs} epochs with no recorded early stopping")
    historical = training.get("test_best_checkpoint")
    require(historical and historical["samples"] == production["expected_samples"]["test"]
            and all(np.isfinite(historical[key]) for key in ("loss", "accuracy", "macro_f1")),
            "Training did not publish a complete final test evaluation")
    best_row = max(history, key=lambda row: row["validation"]["macro_f1"])
    require(index["run_name"] == RUN and index["mode"] == "max"
            and index["best"] == training["best_checkpoint"], "Checkpoint index disagrees with training")
    data = load_production_data(project, production)
    digest = sha256(json.dumps(
        {split: [(row.digest, row.label) for row in rows] for split, rows in data["rows"].items()},
        sort_keys=True,
    ).encode()).hexdigest()
    require(data["snapshot"] == config["snapshot"] and digest == config["input_sha256"]
            and list(data["classes"].values()) == config["class_names"],
            "Approved snapshot inputs disagree with the recorded run fingerprint or class order")
    require(all(row["samples"] == data["split_counts"]["train"]
                and row["validation"]["samples"] == data["split_counts"]["val"] for row in history),
            "Epoch counts disagree with the approved dataset")
    model = efficientnet_b0(weights=None, num_classes=len(data["classes"]))
    checkpoint_info = {}
    for name, row in (("last", history[-1]), ("best", best_row)):
        path = folder / f"{name}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        metadata = index[name]
        require(payload["run_name"] == RUN and payload["format_version"] == 1
                and metadata["epoch"] == row["epoch"] and metadata["is_best"] == (name == "best")
                and metadata["metric_name"] == production["selection_metric"]
                and metadata["metric_value"] == row["validation"]["macro_f1"]
                and all(payload[key] == metadata[key] for key in
                        ("epoch", "metric_name", "metric_value", "created_at_utc")),
                f"Inconsistent checkpoint metadata in {path.name}")
        model.load_state_dict(payload["model_state_dict"], strict=True)
        require(all(torch.isfinite(t).all() for t in model.state_dict().values()),
                f"Non-finite weights in {path.name}")
        checkpoint_info[name] = dict(metadata, sha256=file_hash(path), bytes=path.stat().st_size)
        del payload
    summary = {
        "run": RUN, "status": "training_complete", "snapshot_id": SNAPSHOT,
        "freeze_version": data["snapshot"], "input_sha256": digest, "run_config": config,
        "checkpoints": checkpoint_info, "epoch_count": epochs, "early_stopping": early,
        "best_validation": best_row["validation"], "saved_test": historical,
        "training_accuracy": best_row.get("training_accuracy"),
        "training_duration_seconds": training["total_seconds"],
        "wall_seconds_per_epoch_equivalent": training["total_seconds"] / epochs,
        "mean_training_epoch_seconds": float(np.mean([r["train_seconds"] for r in history])),
        "training_images_per_second": sum(r["samples"] for r in history) / sum(r["train_seconds"] for r in history),
        "training_peak_allocated_mib": max(r["peak_allocated_mib"] for r in history),
        "amp_overflow_skips": sum(r["overflow_skips"] for r in history),
        "class_counts": data["class_counts"],
    }
    return model, data, history, summary


def cached_dataset(rows, cache, inventory, size):
    cached = []
    for row in rows:
        path = cache / row.digest
        info = path.stat()
        require(not path.is_symlink() and inventory.get(row.digest) == [info.st_size, info.st_mtime_ns],
                f"SSD cache entry changed or is unverified: {row.digest}")
        cached.append(replace(row, path=path))
    return ClassificationDataset(cached, size)


@torch.inference_mode()
def predict(model, dataset, device, amp, production, seed, progress):
    loader = DataLoader(dataset, batch_size=production["batch_size"], shuffle=False,
                        num_workers=production["num_workers"], pin_memory=True,
                        generator=torch.Generator().manual_seed(seed))
    start = perf_counter()
    logits = []
    loss = 0.0
    for batch, (images, labels) in enumerate(loader, 1):
        targets = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=amp):
            output = model(images.to(device, non_blocking=True))
            loss += nn.functional.cross_entropy(output, targets, reduction="sum").item()
        logits.append(output.float().cpu().numpy())
        elapsed = perf_counter() - start
        progress(f"Test batch {batch}/{len(loader)} | ETA {elapsed * (len(loader) - batch) / batch:.1f}s"
                 f" | GPU allocated {torch.cuda.memory_allocated(device) / 2**20:.0f} MiB")
    return np.concatenate(logits), loss / len(dataset)


def timing_summary(milliseconds):
    return dict(mean_ms=float(np.mean(milliseconds)), median_ms=float(np.median(milliseconds)),
                p95_ms=float(np.percentile(milliseconds, 95)))


@torch.inference_mode()
def benchmark(model, dataset, device, amp, seed):
    labels = np.array([row.label for row in dataset.rows])
    rng = np.random.default_rng(seed)
    indices = np.concatenate([rng.choice(np.flatnonzero(labels == label), 16, replace=False)
                              for label in np.unique(labels)])
    rng.shuffle(indices)
    preprocess, inputs = [], []
    for index in indices:
        start = perf_counter()
        image, _ = dataset[index]
        preprocess.append((perf_counter() - start) * 1000)
        inputs.append(image.unsqueeze(0))
    inputs = [image.to(device) for image in inputs]
    torch.cuda.synchronize(device)
    with torch.autocast("cuda", enabled=amp):
        for image in inputs[:10]:
            model(image)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        forward = []
        for image in inputs:
            start = perf_counter()
            model(image)
            torch.cuda.synchronize(device)
            forward.append((perf_counter() - start) * 1000)
    return {
        "gpu": torch.cuda.get_device_name(device), "batch_size": 1, "samples": len(inputs),
        "warmup_forwards": 10, "amp": amp, "subset_manifest_indices": indices.tolist(),
        "gpu_forward": timing_summary(forward), "cpu_preprocessing": timing_summary(preprocess),
        "forward_images_per_second": 1000 / np.mean(forward),
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "method": ("Synchronized batch-one wall time with inputs resident on CUDA. Peak memory includes "
                   "model, autocast cache and the preloaded subset. CPU timings include SSD read, decode, "
                   "resize and normalize. GPU timings exclude CPU processing and host-to-device transfer."),
    }


def main():
    start = perf_counter()

    def progress(message):
        print(f"[{perf_counter() - start:7.1f}s] {message}", flush=True)

    project = load_config()
    root = project.project_root
    folder = root / "models/checkpoints/efficientnet_b0" / RUN
    progress("Verifying training completion, approved split fingerprint and both checkpoints")
    torch.set_num_threads(1)
    model, data, history, summary = verify_run(project, folder)
    progress(f"Verified {summary['epoch_count']} epochs and best epoch {summary['checkpoints']['best']['epoch']}")
    config = summary["run_config"]
    settings = config["settings"]
    production = settings["production"]
    workspace = project.workspace_root or root / ".cache"
    cache = (workspace / settings["cache"]).resolve() / "approved" / data["snapshot"]
    inventory = read_json(cache / "cache_index.json")
    test = cached_dataset(data["rows"]["test"], cache, inventory, production["image_size"])
    validation = cached_dataset(data["rows"]["val"], cache, inventory, production["image_size"])
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda:0")
    amp = config["amp"]
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    model = model.to(device).eval()
    output = root / "reports/phase_3_6" / RUN
    prediction_file = output / "predictions/test_logits.npz"
    fingerprint = json.dumps({"checkpoint": summary["checkpoints"]["best"]["sha256"],
                              "input": summary["input_sha256"], "amp": amp}, sort_keys=True)
    if prediction_file.exists():
        progress("Loading saved test logits")
        with np.load(prediction_file, allow_pickle=False) as saved:
            require(saved["fingerprint"].item() == fingerprint, "Saved prediction provenance mismatch")
            logits, loss = saved["logits"], saved["loss"].item()
        summary["test_prediction_source"] = "reused saved logits"
    else:
        progress("Starting the single deterministic test pass")
        logits, loss = predict(model, test, device, amp, production, project.seed, progress)
        require(np.isfinite(logits).all() and np.isfinite(loss), "Non-finite test outputs")
        prediction_file.parent.mkdir(parents=True, exist_ok=True)
        pending = prediction_file.with_suffix(".tmp.npz")
        np.savez_compressed(pending, logits=logits, loss=loss, fingerprint=fingerprint)
        pending.replace(prediction_file)
        summary["test_prediction_source"] = "single deterministic CUDA pass"
    progress("Calculating performance, calibration and error metrics")
    names = config["class_names"]
    labels = np.array([row.label for row in test.rows])
    require(logits.shape == (len(labels), len(names)) and np.isfinite(logits).all(),
            "Test logits have invalid dimensions or values")
    analysis = analyze(labels, logits, names)
    summary["test"] = dict(analysis["test"], loss=loss)
    require(summary["test"]["samples"] == summary["saved_test"]["samples"], "Test count mismatch")
    summary["difference_from_saved_test"] = {
        metric: summary["test"][metric] - summary["saved_test"][metric]
        for metric in ("accuracy", "macro_f1", "loss")
    }
    summary["software"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                           "torchvision": torchvision_version, "cuda": torch.version.cuda,
                           "numpy": np.__version__, "seed": project.seed}
    progress("Benchmarking batch-one GPU inference and CPU preprocessing on 64 validation images")
    timings = benchmark(model, validation, device, amp, project.seed)
    timings["checkpoint_bytes"] = summary["checkpoints"]["best"]["bytes"]
    deliver(output, history, summary, analysis, timings, progress, start)
    progress(f"Phase 3.6 complete. Report saved to {output / 'report.md'}")


if __name__ == "__main__":
    main()

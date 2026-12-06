"""Stage synthetic-only EfficientNet-B0 performance measurements on CUDA."""

import argparse
from dataclasses import dataclass, asdict
import gc
import json
from pathlib import Path
import statistics
import subprocess
import sys
import threading
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_b0

from reclaim_ai.classification_data import ClassificationDataset, prepare_cache, synthetic_manifests
from reclaim_ai.config import load_config
from reclaim_ai.efficientnet_training import training_batch
from reclaim_ai.logging_utils import configure_logging, flush_logger
from reclaim_ai.reproducibility import seed_everything
from reclaim_ai.training import _atomic_json


@dataclass(frozen=True)
class Case:
    batch: int = 32
    workers: int = 0
    pin: bool = True
    non_blocking: bool = True
    persistent: bool = True
    prefetch: int = 2
    channels_last: bool = False
    cudnn_benchmark: bool = False


def log(logger, message, *args):
    logger.info(message, *args)
    flush_logger(logger)


def gpu_probe(stop, samples):
    while not stop.is_set():
        try:
            result = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                    timeout=3, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            utilization, memory = map(int, result.stdout.strip().split(","))
            samples.append((utilization, memory))
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        stop.wait(.4)


def measure(dataset, case, warmup, measured, logger):
    start = perf_counter()
    seed_everything(42, deterministic=not case.cudnn_benchmark)
    device = torch.device("cuda:0")
    model = efficientnet_b0(weights=None, num_classes=4).to(device)
    if case.channels_last:
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    loader = DataLoader(dataset, batch_size=case.batch, shuffle=False, drop_last=True,
                        num_workers=case.workers, pin_memory=case.pin,
                        **({"persistent_workers": case.persistent, "prefetch_factor": case.prefetch}
                           if case.workers else {}))
    torch.cuda.synchronize()
    initialization = perf_counter() - start
    updates = 0

    def stepped(*args):
        nonlocal updates
        updates += 1

    optimizer.register_step_post_hook(stepped)
    begin = perf_counter()
    iterator = iter(loader)
    first = next(iterator)
    first_latency = perf_counter() - begin
    model.train()

    def advance(data):
        training_batch(model, optimizer, scaler, *data, device, True,
                       non_blocking=case.non_blocking, channels_last=case.channels_last)

    advance(first)
    for _ in range(warmup - 1):
        advance(next(iterator))
    torch.cuda.synchronize()
    warmup_updates = updates
    warm_allocated = torch.cuda.max_memory_allocated()
    warm_reserved = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    waits, utilization_samples, events = [], [], []
    stop = threading.Event()
    sampler = threading.Thread(target=gpu_probe, args=(stop, utilization_samples), daemon=True)
    sampler.start()
    log(logger, "Warm-up complete; measuring %d batches", measured)
    started = perf_counter()
    try:
        for index in range(measured):
            begin = perf_counter()
            data = next(iterator)
            waits.append(perf_counter()-begin)
            left, right = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            left.record()
            advance(data)
            right.record()
            events.append((left, right))
            if (index + 1) % 6 == 0 or index + 1 == measured:
                log(logger, "Measured batches submitted %d/%d", index+1, measured)
        torch.cuda.synchronize()
        seconds = perf_counter() - started
    finally:
        stop.set()
        sampler.join()
    memory = {"allocated_mib": max(warm_allocated, torch.cuda.max_memory_allocated())/1024**2,
              "reserved_mib": max(warm_reserved, torch.cuda.max_memory_reserved())/1024**2}
    reuse = None
    if case.workers:
        # Exhaust the iterator so restarting matches the end of a real epoch.
        # Cases use a bounded sampler to keep this drain small.
        for _ in iterator:
            pass
        begin = perf_counter()
        del iterator
        iterator = iter(loader)
        next(iterator)
        reuse = perf_counter() - begin
    model.eval()
    evaluation = iterator if case.workers else iter(loader)
    for _ in range(2):
        images, labels = next(evaluation)
        with torch.inference_mode(), torch.autocast("cuda"):
            model(images.to(device, non_blocking=case.non_blocking,
                            memory_format=torch.channels_last if case.channels_last else torch.contiguous_format))
    torch.cuda.synchronize()
    evaluated_updates = updates - warmup_updates
    started = perf_counter()
    for _ in range(10):
        images, labels = next(evaluation)
        with torch.inference_mode(), torch.autocast("cuda"):
            model(images.to(device, non_blocking=case.non_blocking,
                            memory_format=torch.channels_last if case.channels_last else torch.contiguous_format))
    torch.cuda.synchronize()
    validation_rate = 10*case.batch/(perf_counter()-started)
    del evaluation, iterator, loader
    return {**asdict(case), "status": "ok", "warmup_batches": warmup, "measured_batches": measured,
            "measured_seconds": seconds, "images_per_second": measured*case.batch/seconds,
            "batch_ms": seconds*1000/measured, "gpu_step_ms": statistics.mean(a.elapsed_time(b) for a,b in events),
            "loader_wait_ms": statistics.mean(waits)*1000, "first_batch_seconds": first_latency,
            "initialization_seconds": initialization, "next_epoch_first_batch_seconds": reuse,
            **memory, "warmup_skips": warmup-warmup_updates, "amp_skips": measured-evaluated_updates,
            "optimizer_updates": evaluated_updates, "validation_images_per_second": validation_rate,
            "utilization_samples": len(utilization_samples),
            "mean_gpu_utilization_percent": statistics.mean(x[0] for x in utilization_samples) if utilization_samples else None,
            "device_peak_used_mib": max((x[1] for x in utilization_samples), default=None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = load_config()
    logger = configure_logging(project)
    torch.cuda.init()
    torch.set_num_threads(2)
    root = ((project.workspace_root or project.project_root/".cache") /
            "preprocessing_cache/efficientnet_b0/performance_v1").resolve()
    rows = synthetic_manifests(root/"fixtures", {"train": 3072}, range(4), 224, project.seed)
    rows, cache = prepare_cache(rows, root/"images", 512*1024**2, logger)
    dataset = ClassificationDataset(rows["train"], 224)
    device = torch.cuda.get_device_properties(0)
    if args.output.is_file():
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if (report.get("gpu") != device.name or report.get("image_size") != 224
                or report.get("seed") != project.seed or report.get("torch") != str(torch.__version__)):
            raise ValueError("Existing benchmark output does not match the current GPU/runtime")
        results = report["results"]
        log(logger, "Resuming staged benchmark from %d recorded trials", len(results))
    else:
        results = []
        report = {"gpu": device.name, "total_device_mib": device.total_memory/1024**2,
                  "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
                  "image_size": 224, "seed": project.seed, "cache": cache, "results": results}

    def trial(label, case, warmup=4, measured=24):
        log(logger, "%s %s", label, case)
        for existing in results:
            if (existing.get("trial") == label
                    and all(existing.get(key) == value for key, value in asdict(case).items())
                    and existing.get("warmup_batches") == warmup
                    and existing.get("measured_batches") == measured):
                log(logger, "Reusing completed trial %s", label)
                return {key: value for key, value in existing.items() if key != "trial"}
        subset = torch.utils.data.Subset(dataset, range(case.batch * max(warmup + measured, 12)))
        try:
            row = measure(subset, case, warmup, measured, logger)
        except torch.cuda.OutOfMemoryError:
            row = {**asdict(case), "status": "oom"}
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        results.append({"trial": label, **row})
        _atomic_json(args.output, report)
        return row

    def select(rows):
        eligible = [
            (case, row) for case, row in rows
            if row["status"] == "ok" and row["amp_skips"] == 0 and row["warmup_skips"] == 0
            and row["reserved_mib"] < report["total_device_mib"]*.8
            and (row["device_peak_used_mib"] is None
                 or row["device_peak_used_mib"] < report["total_device_mib"]*.8)
        ]
        if not eligible:
            raise RuntimeError("No stable benchmark configuration with GPU memory headroom")
        return max(eligible, key=lambda item: item[1]["images_per_second"])

    batch_cases = [(case, trial("batch_sweep", case))
                   for case in (Case(batch=n) for n in (8, 16, 32, 64))]
    batch = select(batch_cases)[0].batch
    worker_cases = [(Case(batch=batch), next(row for case,row in batch_cases if case.batch == batch))]
    for workers in (2,4,8):
        case = Case(batch=batch, workers=workers)
        worker_cases.append((case, trial("worker_sweep", case)))

    all_candidates = batch_cases + worker_cases[1:]
    stable_candidates = sorted(
        ((case, row) for case, row in all_candidates
         if row["status"] == "ok" and row["amp_skips"] == 0 and row["warmup_skips"] == 0
         and row["reserved_mib"] < report["total_device_mib"]*.8
         and (row["device_peak_used_mib"] is None
              or row["device_peak_used_mib"] < report["total_device_mib"]*.8)),
        key=lambda item: item[1]["images_per_second"], reverse=True,
    )
    finalists = []
    seen = set()
    for case, _ in stable_candidates:
        identity = (case.batch, case.workers)
        if identity not in seen:
            finalists.append(case)
            seen.add(identity)
        if len(finalists) == 2:
            break
    confirmations = []
    for index, case in enumerate(finalists, 1):
        for repeat in (1, 2):
            confirmations.append((case, trial(
                f"confirmation_{index}_{repeat}", case, warmup=6, measured=32)))
    confirmed = [(case, row) for case, row in confirmations
                 if row["status"] == "ok" and row["amp_skips"] == 0 and row["warmup_skips"] == 0
                 and row["reserved_mib"] < report["total_device_mib"]*.8
                 and (row["device_peak_used_mib"] is None
                      or row["device_peak_used_mib"] < report["total_device_mib"]*.8)]
    averages = {}
    for case in finalists:
        matches = [row for candidate, row in confirmed if candidate == case]
        if len(matches) == 2:
            averages[case] = statistics.mean(row["images_per_second"] for row in matches)
    if not averages:
        raise RuntimeError("No finalist passed both stable confirmation runs")
    winner = max(averages, key=averages.get)
    confirmation_rows = [row for case, row in confirmations if case == winner]
    validation_rate = statistics.mean(row["validation_images_per_second"] for row in confirmation_rows)
    train_seconds = 11166 * 50 / averages[winner]
    validation_seconds = 2381 * 50 / validation_rate
    loader_startup = statistics.mean(row["first_batch_seconds"] for row in confirmation_rows)
    train_loader_startup = loader_startup * 50
    validation_loader_startup = loader_startup if winner.workers else 0
    report["recommended"] = asdict(winner)
    report["recommendation_measurements"] = {
        "confirmed_training_images_per_second": averages[winner],
        "confirmed_validation_images_per_second": validation_rate,
        "confirmation_runs": len(confirmation_rows),
        "allocated_mib_max": max(row["allocated_mib"] for row in confirmation_rows),
        "reserved_mib_max": max(row["reserved_mib"] for row in confirmation_rows),
        "device_peak_used_mib_max": max(
            (row["device_peak_used_mib"] for row in confirmation_rows
             if row["device_peak_used_mib"] is not None), default=None),
        "initialization_seconds_mean": statistics.mean(
            row["initialization_seconds"] for row in confirmation_rows),
        "first_batch_seconds_mean": loader_startup,
        "amp_skips": sum(row["amp_skips"] for row in confirmation_rows),
        "optimizer_updates": sum(row["optimizer_updates"] for row in confirmation_rows),
        "training_images": 11166,
        "validation_images": 2381,
        "epochs": 50,
        "estimated_training_hours": (train_seconds + train_loader_startup) / 3600,
        "estimated_validation_hours": (validation_seconds + validation_loader_startup) / 3600,
        "estimated_total_hours": (
            train_seconds + train_loader_startup + validation_seconds + validation_loader_startup
        ) / 3600,
        "estimated_training_loader_startup_minutes": train_loader_startup / 60,
    }
    _atomic_json(args.output, report)


if __name__ == "__main__":
    main()


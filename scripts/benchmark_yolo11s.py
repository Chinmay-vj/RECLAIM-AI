"""Run the adaptive Phase 4.3 CUDA benchmark using only staged synthetic data."""

import argparse
import csv
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import perf_counter

os.environ["YOLO_OFFLINE"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.detection_data import load_config_file, load_inventory, read_json, stage_dataset
from reclaim_ai.training import _atomic_json
from reclaim_ai.yolo11s_benchmark import make_benchmark_fixture, review_amp_trial, safe_result
from reclaim_ai.yolo11s_training import load_model_config, real_preflight, validate_benchmark


def environment(project):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Phase 4.3 benchmark")
    env = {
        "cuda": torch.version.cuda, "pytorch": torch.__version__, "ultralytics": version("ultralytics"),
        "gpu": torch.cuda.get_device_name(0), "ssd_free_bytes": shutil.disk_usage(project.workspace_root).free,
        "cpu_logical_threads": os.cpu_count(),
    }
    free, total = torch.cuda.mem_get_info()
    env.update(cuda_free_bytes=free, cuda_total_bytes=total)
    for key, command in (
        ("nvidia_gpu", ["--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv"]),
        ("gpu_processes", ["--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv"]),
    ):
        process = subprocess.run(["nvidia-smi", *command], capture_output=True, text=True, timeout=10)
        env[key] = process.stdout.splitlines() if process.returncode == 0 else None
    get_process = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=15)
    env["ollama_processes"] = [line for line in get_process.stdout.splitlines() if "ollama" in line.casefold()]
    return env


def launch_trial(args, root, env, timeout):
    with subprocess.Popen(args, cwd=root, env=env, start_new_session=os.name != "nt") as worker:
        try:
            return worker.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Terminate only this benchmark process and its loader descendants.
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(worker.pid), "/T", "/F"],
                               capture_output=True, check=False)
            else:
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait()
            raise


def run_benchmark(root, folder, data, benchmark, progress, prior_results=()):
    execution, strategy = benchmark["execution"], benchmark["strategy"]
    minimum = strategy["min_gpu_headroom_fraction"]
    upper_bound = (len(benchmark["resolutions"]) * len(benchmark["batches"])
                   + execution["worker_sweep_pairs"] * (len(benchmark["workers"]) - 1)
                   + execution["confirmation_pairs"])
    results = [review_amp_trial(row, minimum) for row in prior_results]

    def trial(stage, size, batch, workers, confirm=False):
        for row in results:
            if (row["stage"], row["imgsz"], row["batch"], row["workers"]) == (stage, size, batch, workers):
                return row
        index = len(results) + 1
        output = folder / f"trial_{index:02}.json"
        progress(f"Trial {index}/{upper_bound} upper bound | {stage} | {size}px, batch {batch}, workers {workers}")
        args = [sys.executable, "-u", str(root / "scripts/yolo11s_performance_worker.py"), "trial",
                "--output", str(output), "--dataset", str(data), "--imgsz", str(size), "--batch", str(batch),
                "--workers", str(workers), "--updates", str(execution["measurement_optimizer_cycles"]),
                "--warmup", str(execution["warmup_batches"])]
        if confirm:
            args.append("--validate")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", YOLO_OFFLINE="true", OMP_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", MLFLOW_DISABLE_AGENT_HINT="1")
        try:
            exit_code = launch_trial(args, root, env, execution["trial_timeout_seconds"])
            result = read_json(output) if output.is_file() else {
                "imgsz": size, "batch": batch, "workers": workers, "status": "error",
                "error": f"Worker exited {exit_code} without a measurement receipt"}
        except subprocess.TimeoutExpired:
            result = {"imgsz": size, "batch": batch, "workers": workers, "status": "timeout",
                      "error": "Trial exceeded its configured wall-time limit"}
        result.update(stage=stage, trial=index, safe=safe_result(result, minimum))
        results.append(result)
        _atomic_json(folder / "sweep_progress.json", results)
        rate, headroom = result.get("train_images_per_second"), result.get("conservative_gpu_headroom_fraction")
        progress(f"Trial {index} {result['status']}; safe={result['safe']}"
                 + (f", {rate:.2f} img/s, {headroom:.1%} conservative headroom" if rate and headroom is not None else ""))
        return result

    def best(values):
        return max((row for row in values if row["safe"]),
                   key=lambda row: row["train_images_per_second"], default=None)

    for size in benchmark["resolutions"]:
        for batch in benchmark["batches"]:
            row = trial("batch", size, batch, strategy["batch_sweep_workers"])
            if (row["status"] != "completed"
                    or row.get("conservative_gpu_headroom_fraction", -1) < minimum):
                progress(f"Stopping the {size}px batch sweep at batch {batch} ({row['status']})")
                break
    baseline = [b for size in benchmark["resolutions"]
                if (b := best(r for r in results if r["imgsz"] == size and r["stage"] == "batch"))]
    if not baseline:
        raise RuntimeError("No batch met the GPU headroom and optimizer criteria")
    for pair in sorted(baseline, key=lambda row: -row["train_images_per_second"])[:execution["worker_sweep_pairs"]]:
        for workers in benchmark["workers"]:
            if workers != pair["workers"]:
                trial("workers", pair["imgsz"], pair["batch"], workers)
    finalists = [b for size in benchmark["resolutions"]
                 if (b := best(r for r in results if r["imgsz"] == size and r["stage"] != "confirmation"))]
    candidates = sorted(finalists, key=lambda row: -row["train_images_per_second"])
    for row in candidates[:execution["confirmation_pairs"]]:
        repeat = trial("confirmation", row["imgsz"], row["batch"], row["workers"], confirm=True)
        if repeat["safe"]:
            repeat["compared_trial"] = row["trial"]
            repeat["throughput_change_fraction"] = repeat["train_images_per_second"] / row["train_images_per_second"] - 1
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/phase_4_3"))
    parser.add_argument("--continue-sweep", action="store_true", help="Complete missing trials on the same fixture")
    args = parser.parse_args()
    start = perf_counter()

    def progress(message):
        print(f"[{perf_counter() - start:7.1f}s] {message}", flush=True)

    project = load_config()
    root = project.project_root
    config = load_model_config(root / "configs/yolo11s.yaml")
    benchmark = validate_benchmark(config, _read_yaml(root / "configs/yolo11s_benchmark.yaml"))
    if args.continue_sweep:
        previous = read_json(args.output / "benchmark_results.json")
        if previous["configuration"] != benchmark:
            raise ValueError("Continuation requires the recorded benchmark configuration")
        folder = Path(previous["run_directory"]).resolve()
        if not folder.is_relative_to(project.workspace_root.resolve() / "phase_4_3"):
            raise ValueError("Benchmark work directory is outside the SSD Phase 4.3 root")
        progress("Continuing on the same synthetic fixture and reusing existing trial receipts")
        previous["trials"] = run_benchmark(root, folder, previous["staged"]["yaml"], benchmark, progress,
                                           previous["trials"])
        previous["elapsed_seconds"] += perf_counter() - start
        write_results(args.output, previous)
        progress("Adaptive sweep continuation complete")
        return
    dataset = load_config_file(root / config["dataset_config"], project)
    readiness = real_preflight(dataset)
    progress("Consolidated environment and synthetic-isolation preflight")
    env = environment(project)
    progress(f"{env['gpu']} | CUDA {env['cuda']} | {env['cuda_free_bytes'] / 2**20:.0f} MiB free "
             f"| SSD {env['ssd_free_bytes'] / 2**30:.1f} GiB free | Ollama processes {len(env['ollama_processes'])}")
    folder = project.workspace_root / "phase_4_3" / datetime.now().strftime("run-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    progress("Generating deterministic textured JPEGs and variable-density labels once")
    fixture, characteristics = make_benchmark_fixture(dataset, folder / "fixtures", benchmark, project.seed)
    checked = load_inventory(fixture, fixture=True, progress=progress)
    staged = stage_dataset(fixture, checked, progress)
    progress(f"Fixture staged under synthetic cache key {staged['cache_key']}")
    results = run_benchmark(root, folder, staged["yaml"], benchmark, progress)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {"environment": env, "authorization_baseline": readiness, "fixture": characteristics,
               "staged": staged, "trials": results, "run_directory": str(folder),
               "elapsed_seconds": perf_counter() - start, "configuration": benchmark}
    write_results(args.output, payload)
    progress("Adaptive sweep complete; JSON and CSV receipts saved")


def write_results(output, payload):
    _atomic_json(output / "benchmark_results.json", payload)
    columns = ("trial", "stage", "status", "safe", "imgsz", "batch", "workers", "native_batch",
               "nominal_effective_batch", "nominal_accumulation", "train_images_per_second",
               "validation_images_per_second", "mean_batch_seconds", "first_batch_seconds",
               "data_loading_seconds", "preprocess_host_seconds", "peak_allocated_bytes", "peak_reserved_bytes",
               "peak_total_device_used_bytes", "gpu_utilization_mean_percent", "conservative_gpu_headroom_fraction",
               "measurement_optimizer_updates", "measurement_amp_overflow_skips", "total_seconds")
    with (output / "benchmark_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(payload["trials"])


if __name__ == "__main__":
    main()

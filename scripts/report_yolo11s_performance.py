"""Assemble Phase 4.3 receipts from measured smoke and adaptive benchmark runs."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

os.environ["YOLO_OFFLINE"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.config import load_config
from reclaim_ai.detection_data import read_json
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.training import _atomic_json
from reclaim_ai.yolo11s_benchmark import estimate_training, recommend, review_amp_trial


def smoke_and_resume(folder, project, run_name):
    from ultralytics.nn.tasks import load_checkpoint
    run = project.checkpoints_dir / "yolo11s" / run_name
    smoke = read_json(folder / "smoke_training.json")
    resumed = read_json(folder / "resume_validation.json")
    receipt = read_json(run / "run_config.json")
    done = read_json(run / "completed.json")
    epoch_events = [event for line in (run / "progress.jsonl").read_text().splitlines()
                    if (event := json.loads(line))["event"] == "epoch_completed"]
    assert receipt["scope"] == "synthetic" and receipt["pretrained"] is None and done["test_used"] is False
    assert smoke["paused"] and not resumed["paused"] and [e["epoch"] for e in epoch_events] == [1, 2]
    assert resumed["start_epoch_zero_based"] == 1 and resumed["optimizer_state_entries_at_start"] > 0
    assert resumed["scheduler_initial_epoch"] == smoke["scheduler_final_epoch"] == 0
    assert resumed["scheduler_final_epoch"] == 1
    assert abs(epoch_events[1]["learning_rates"]["lr/pg0"] - .000505) < 1e-10
    assert resumed["amp_initial_scale"] == smoke["amp_final_scale"]
    artifacts = {}
    for key in ("best", "last"):
        file = Path(done[key])
        assert file.parent.resolve() == (run / "weights").resolve()
        model, payload = load_checkpoint(file, device="cpu")
        head = model.model[-1]
        assert head.nc == 13 and list(map(int, head.stride)) == [8, 16, 32]
        assert list(model.names.values()) == receipt["classes"]
        assert sum(parameter.numel() for parameter in model.parameters()) == 9432823
        artifacts[key] = {"path": str(file), "sha256": file_hash(file), "size_bytes": file.stat().st_size,
                          "stride": list(map(int, head.stride)), "parameters": 9432823,
                          "optimizer_stripped_after_completion": payload.get("optimizer") is None}
    for epoch in (smoke, resumed):
        assert epoch["finite_model_output"] and epoch["finite_gradients_on_successful_steps"]
        assert epoch["optimizer_updates"] > 0 and epoch["max_sample_parameter_change"] > 0
    overhead = median(max(0, event["elapsed_seconds"] - event["images"] / event["train_images_per_second"]
                          - phase["validation"][0]["seconds"])
                      for event, phase in zip(epoch_events, (smoke, resumed), strict=True))
    smoke.update({"run": str(run), "complete_across_resume": True, "epoch_metrics": epoch_events,
                  "checkpoint_artifacts": artifacts, "total_optimizer_updates": smoke["optimizer_updates"]
                  + resumed["optimizer_updates"], "total_amp_overflow_skips": smoke["amp_overflow_skips"]
                  + resumed["amp_overflow_skips"], "native_amp_probe": "Random local YOLO26n YAML numerical AMP probe",
                  "initial_amp_scale_policy": "1024 for controlled synthetic trials; saved scaler restored on resume",
                  "live_callbacks_verified": True, "estimated_epoch_checkpoint_and_logging_seconds": overhead})
    resumed.update({"fresh_process": True, "same_dataset_manifest_fingerprints": receipt["manifests"],
                    "optimizer_restored": True, "scaler_restored": True,
                    "scheduler": "Native schedule reconstructed at restored epoch; no serialized scheduler state",
                    "resume_lr_verified": epoch_events[1]["learning_rates"]["lr/pg0"], "final_checkpoints": artifacts})
    return smoke, resumed, overhead


def final_report(folder, receipts, recommendation, estimates, smoke, resume, readiness, tests):
    def rounded(row, key, unit=1):
        value = row.get(key)
        return f"{value / unit:.2f}" if value is not None else "—"

    columns = "\n".join(
        f"| {r['stage']} | {r['imgsz']} | {r['batch']} | {r['workers']} | {rounded(r,'train_images_per_second')} "
        f"| {rounded(r,'validation_images_per_second')} | {rounded(r,'peak_allocated_bytes',2**20)} "
        f"| {rounded(r,'peak_reserved_bytes',2**20)} | {rounded(r,'peak_total_device_used_bytes',2**20)} "
        f"| {rounded(r,'conservative_gpu_headroom_fraction',.01)} | {rounded(r,'gpu_utilization_mean_percent')} "
        f"| {r.get('measurement_optimizer_updates', '—')} | {r.get('measurement_amp_overflow_skips', '—')} "
        f"| {r['status']}, {'safe' if r['safe'] else 'excluded'} |" for r in receipts["trials"])
    candidate = recommendation["provisional"]
    rec_rows = "\n".join(
        f"| {r['imgsz']} | {r['batch']} | {r['maximum_safe_tested_batch']} | {r['workers']} "
        f"| {r['train_images_per_second']:.2f} | {r['conservative_gpu_headroom_fraction']:.1%} "
        f"| {'yes' if r['repeat_confirmed'] else 'no'} |"
        for r in recommendation["by_resolution"].values() if r)
    durations = "\n".join(
        f"| {r['epochs']} | {r['synthetic_baseline_seconds'] / 60:.2f} | "
        f"{r['planning_low_seconds'] / 60:.2f}–{r['planning_high_seconds'] / 60:.2f} |"
        for r in estimates["durations"])
    environment = receipts["environment"]
    report = f"""# Phase 4.3 — YOLO11s synthetic smoke and GPU benchmark

**Synthetic execution complete.** Dataset technical readiness is **{readiness['dataset_technical']}**,
model configuration readiness is **{readiness['model_configuration']}**, and synthetic training readiness
is **{readiness['synthetic_training']}**. Real-data authorization is **{readiness['authorization']}** and
production training remains **{readiness['production_training']}**.

The {environment['gpu']} reported {environment['cuda_total_bytes'] / 2**20:.0f} MiB total CUDA memory and
{environment['cuda_free_bytes'] / 2**20:.0f} MiB free at preflight. SSD free space was
{environment['ssd_free_bytes'] / 2**30:.1f} GiB. The run used PyTorch {environment['pytorch']},
CUDA {environment['cuda']} and Ultralytics {environment['ultralytics']}.
The environment receipt includes detected process names and available GPU data.
Windows did not expose reliable GPU memory per process for the listed desktop applications.
No unrelated processes were stopped.

## Smoke training and resume

The same random-initialized 128px, batch-2 smoke run completed two epochs across two processes.
The first process deliberately paused after native `last.pt` and `best.pt` were saved.
The second process resumed epoch two using the same synthetic manifests. It restored
{resume['optimizer_state_entries_at_start']} optimizer state entries and scaler state,
and reconstructed the cosine schedule at the resumed epoch. Epoch-two LR was
{resume['resume_lr_verified']:.6f}. Both final checkpoint files deserialized with the expected
13 classes and strides. Native finalization strips optimizer state from completed checkpoints.

There were {smoke['total_optimizer_updates']} actual optimizer updates across
{smoke['batches'] + resume['batches']} batches, with {smoke['total_amp_overflow_skips']} observed AMP
overflows. Parameter samples changed in both processes. Successful-step gradients, outputs and
all recorded losses were finite. Native AMP used a local random-YAML numerical probe. The bounded
synthetic tests used a documented initial scaler value of 1024 and never downloaded weights.
The first attempt stalled in the optional MLflow integration before training. The completed smoke
and benchmark runs disable optional integrations and outbound socket connections.
Validation metrics were finite. The tiny fixture's mAP is not a measure of detection quality.

The live logs included epoch/batch indices, box/class/DFL loss, validation precision/recall/mAP,
LR, ETA, throughput, CUDA allocated/reserved memory, checkpoint updates and completion.
Native results CSV and structured progress JSONL are in the ignored smoke run directory.

## Adaptive benchmark

The SSD fixture was generated once from metadata-derived dimensions and density, with textured JPEGs,
13 classes, varied boxes and valid negatives. Counts were
{', '.join(f'{k} {v["images"]} images/{v["boxes"]} boxes' for k, v in receipts["fixture"]["splits"].items())}.
No real images or annotation content were read. The auxiliary test fixtures were unused.

Two initial batches warmed up each trial. The timed window included two nominal optimizer cycles,
native augmentation, loader waits, transfer, forward/backward and actual AdamW steps. Native
warmup scheduling was disabled for this bounded comparison. Nominal effective batch was 64.
Windows worker startup plus model/data initialization is included in time to first batch.
Loader wait includes parent-visible starvation; worker CPU decode and augmentation cannot be
separated from worker-side prefetch. The reported parent preprocessing time includes transfer
submission and normalization overhead.

| Stage | px | Batch | Workers | Train img/s | Val img/s | Allocated MiB | Reserved MiB | Device peak MiB | Headroom % | GPU use % | Updates | AMP skips | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
{columns}

GPU utilization is an NVML sample mean over the trial, including initialization. PyTorch memory
peaks cover the training process. Device peaks are sampled separately. Conservative headroom
uses the larger of sampled total-device usage or initial device usage plus peak PyTorch reservation.
Only completed trials with at least two observed updates, no measured AMP skips and at least 15%
headroom qualify. Process isolation releases CUDA resources after every trial. The sweep stops
increasing a resolution's batch once a trial is unsafe. Validation was timed on confirmation trials.

## Provisional compute settings

| Resolution | Candidate batch | Maximum safe tested batch | Workers | Train img/s | Headroom | Repeated |
|---|---:|---:|---:|---:|---:|---|
{rec_rows}

The provisional compute default is **{candidate['imgsz']}px, batch {candidate['batch']},
{candidate['workers']} workers, AMP enabled**. Repeated configurations use the slower measured
training rate. This measures bounded synthetic workloads. Higher resolution can preserve more
small-object pixels, while its throughput and memory cost are measurable here. Authorized
validation is needed to determine the accuracy-versus-compute tradeoff.

## Training time estimates

Estimate uses 2,283 training and 496 validation images per epoch with measured YOLO11s rates,
first-batch initialization once, and checkpoint/logging overhead of approximately
{estimates['inputs']['epoch_overhead_seconds']:.2f} s/epoch inferred from the smoke timer residual.
The planning band applies unmeasured 1.30–2.00× training and 1.10–1.50× validation time factors
for real-data uncertainty. It excludes final test evaluation and assumes no early stopping.

| Epochs | Synthetic baseline (minutes) | Real-data planning range (minutes) |
|---:|---:|---:|
{durations}

{tests}. Adaptive sweep wall time was {receipts['elapsed_seconds']:.1f} s.
Phase 4.4 production execution remains gated on authorization. The provisional receipt is
available for later review. No production training was attempted.
"""
    (folder / "report.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="phase-4-3-smoke-offline")
    args = parser.parse_args()
    start = perf_counter()
    project = load_config()
    folder = project.project_root / "reports/phase_4_3"
    print("Verifying smoke, resume, native checkpoints and benchmark receipts", flush=True)
    smoke, resume, overhead = smoke_and_resume(folder, project, args.run_name)
    benchmark = read_json(folder / "benchmark_results.json")
    with (folder / "benchmark_results.csv").open(newline="", encoding="utf-8") as file:
        table = list(csv.DictReader(file))
    assert len(table) == len(benchmark["trials"])
    assert [int(r["trial"]) for r in table] == [r["trial"] for r in benchmark["trials"]]
    minimum = benchmark["configuration"]["strategy"]["min_gpu_headroom_fraction"]
    benchmark["trials"] = [review_amp_trial(row, minimum) for row in benchmark["trials"]]
    _atomic_json(folder / "benchmark_results.json", benchmark)
    with (folder / "benchmark_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(benchmark["trials"])
    recommendation = recommend(benchmark["trials"], benchmark["configuration"]["resolutions"])
    if recommendation["provisional"] is None:
        raise ValueError("No safe confirmation with validation throughput")
    estimates = estimate_training(recommendation["provisional"], overhead, 2283, 496)
    readiness = dict(benchmark["authorization_baseline"], model_configuration="READY",
                     synthetic_training="READY", live_callbacks_verified=True, resume_verified=True,
                     real_data_staged=False, production_training="BLOCKED", phase_4_4_production="BLOCKED")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", YOLO_OFFLINE="true",
               PYTHONPATH=str(project.project_root / "src"))
    print("Running focused measurement, resume and authorization tests", flush=True)
    result = subprocess.run([sys.executable, "-u", "-m", "pytest", "-q", "tests/test_yolo11s_performance.py",
                             "tests/test_yolo11s_training.py"],
                            cwd=project.project_root, env=env, text=True, encoding="utf-8", capture_output=True)
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError(result.stderr or "Focused benchmark tests failed")
    tests = result.stdout.strip().splitlines()[-1]
    readiness["tests"] = tests
    resume["incompatible_resume_rejected_by_focused_tests"] = True
    for name, content in (("smoke_training", smoke), ("resume_validation", resume),
                          ("recommended_configuration", recommendation), ("training_time_estimates", estimates),
                          ("technical_readiness", readiness)):
        _atomic_json(folder / f"{name}.json", content)
    final_report(folder, benchmark, recommendation, estimates, smoke, resume, readiness, tests)
    print(f"Phase 4.3 reports verified and written in {perf_counter()-start:.1f}s. Production remains blocked.", flush=True)


if __name__ == "__main__":
    main()

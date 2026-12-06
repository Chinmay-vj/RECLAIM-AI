"""Inspect or explicitly launch RECLAIM-AI YOLO11s detection training."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

os.environ.setdefault("YOLO_OFFLINE", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.detection_data import load_config_file, read_json
from reclaim_ai.training import _atomic_json
from reclaim_ai.yolo11s_training import (inspect_architecture, load_model_config,
                                       prepare_pretrained_weights, pretrained_receipt, production_gpu_preflight,
                                       real_preflight, require_real_preflight, run_training,
                                       validate_benchmark, verify_experiment_cache)


def write_report(output, config, benchmark, architecture, readiness, tests, elapsed, root):
    fixture = benchmark["fixture"]
    size_record = read_json(root / fixture["dimensions_source"])["datasets"]["pcb_component_hr"]
    dimensions = size_record["by_image_type"]["detection_image"]
    density = read_json(root / fixture["density_source"])["identity"]["splits"]
    for split, target in fixture["target_mean_boxes_per_image"].items():
        actual = density[split]["boxes"] / density[split]["images"]
        if abs(actual - target) > .0051:
            raise ValueError(f"Benchmark density for {split} differs from the verified split")
    _atomic_json(output / "model_configuration.json", config)
    _atomic_json(output / "architecture_summary.json", architecture)
    _atomic_json(output / "hyperparameter_candidates.json", {
        "status": "provisional", "production": config["production"], "augmentation": config["augmentation"],
        "benchmark": benchmark, "dimension_evidence_scope": "upstream local raw audit, not selected split only",
        "cached_dimensions": {key: dimensions[key] for key in ("width", "height")},
        "optimizer_scaling": "AdamW uses beta1=momentum. Nominal accumulation is max(round(nbs/batch),1). "
                             "Weight decay scales by batch*accumulate/nbs. Warmup ramps accumulation from 1.",
    })
    _atomic_json(output / "technical_readiness.json", readiness)
    names = "\n".join(f"| {i} | {name} |" for i, name in sorted(architecture["class_mapping"].items()))
    options = "\n".join(f"| {key} | {value} |" for key, value in config["production"]["options"].items())
    aug = "\n".join(f"| {key} | {value} |" for key, value in config["augmentation"].items())
    report = f"""# Revised Phase 4.2 — YOLO11s architecture and configuration

**Model configuration READY for controlled synthetic Phase 4.3 work.**
Dataset technical readiness is **{readiness['dataset_technical']}**.
Real-data authorization is **{readiness['authorization']}**, and production training is
**{readiness['production_training']}**. The previous dataset readiness receipt was preserved.
This phase performed one seeded CPU inference check, without optimizer construction or updates.

## Architecture

The installed YOLO11s YAML uses scale s with depth 0.5, width 0.5 and max-channels factor 1024.
The backbone stacks stride-2 convolution and C3k2 stages through P5 and ends in SPPF and C2PSA.
The neck upsamples and concatenates P5→P4→P3, then downsamples and fuses P3→P4→P5.
Native Detect consumes layers 16, 19 and 22 at strides **8, 16 and 32**.
It has 13 class scores and four box distributions with 16 bins each per location, for
77 raw channels. There is no additional P2 head. The constructed model has
**{architecture['parameters']:,} parameters**, of which {architecture['trainable_parameters']:,}
require gradients. A seeded 128 × 128 CPU input produced finite decoded output
`{architecture['forward']['output_shape']}`. Candidate square resolutions 640, 960 and 1280
are stride-compatible. Only the provisional 128-pixel inference check was executed.

| ID | Canonical class |
|---:|---|
{names}

## Production hyperparameter candidates

| Config key | Candidate |
|---|---:|
{options}

Production intends the official COCO-pretrained `yolo11s.pt`. The runner requires an existing
local file with a verified SHA-256 and records that fingerprint. Production batch and worker count
are unset. Synthetic smoke mode uses random initialization, 128 pixels, two images per batch,
zero workers, two epochs and FP32 by default.

Ultralytics uses AdamW with beta1 from `momentum` and beta2 0.999. Nominal accumulation is
`max(round(nbs / batch), 1)`, nominal effective batch is batch times accumulation for a single GPU,
and warmup ramps accumulation from one. Actual updates can vary with short final batches, native
small-dataset accumulation limits or AMP skips. The implementation scales weight decay by
`batch × nominal_accumulation / nbs` for its decay group. The base learning rate is explicit
and uses cosine scheduling. The configured zero bias warmup LR avoids the larger native bias default.
Deterministic mode is enabled where the backend supports it.

## PCB augmentation candidates

| Native setting | Value |
|---|---:|
{aug}

Flips account for board orientation. Rotation is limited to ±10 degrees, translation to 5%,
and the scale perturbation to ±20% to limit loss of small boxes at crop boundaries.
HSV value jitter provides limited brightness variation. Hue and saturation jitter are conservative
to preserve board and component colors. There is no separate contrast pipeline.
Mosaic is limited to probability 0.25 and closes for the final 10 planned epochs.
MixUp, CutMix, shear and perspective are disabled. Additional Albumentations are disabled.
Phase 4.2 did not measure augmentation effects. The runner uses training augmentations only
on the training split. Validation uses its native evaluation preprocessing.

## Execution and checkpoints

```powershell
& C:/RECLAIM-AI-Workspace/.venv/Scripts/python.exe -u scripts/train_yolo11s.py --inspect-config
& C:/RECLAIM-AI-Workspace/.venv/Scripts/python.exe -u scripts/train_yolo11s.py --preflight-real
```

The future execution modes are `--synthetic --run-name NAME`, `--train-real --run-name NAME`
with explicit candidate resolution, batch, workers and authenticated local weights, and
`--resume --run-name NAME`. New runs reserve their own checkpoint directories. Resume requires
a compatible run receipt, a matching incomplete last checkpoint, the same data and architecture
fingerprints, and the recorded batch. Real runs recheck both readiness gates before staging or
initializing a model.

The installed detector fitness coefficients for precision, recall, mAP50 and mAP50–95
are **[0, 0, 0, 1]**. Native `best.pt` therefore selects maximum validation mAP50–95
and replaces the checkpoint on ties. Native `last.pt` is the recovery checkpoint.
The test split is absent from checkpoint and hyperparameter selection. The callbacks emit
throttled batch progress, validation metrics, learning rates, CUDA memory, loss, timing and
checkpoint events, plus epoch JSONL and native results CSV. Callback behavior was checked with
synthetic events. Live training behavior is pending Phase 4.3.

## Phase 4.3 benchmark plan

Use resolutions 640, 960 and 1280, candidate batches 2, 4, 8 and 16, and worker counts 0, 2, 4 and 8.
Sweep increasingly large batches at two workers until OOM or the 15% memory-headroom floor.
Retain safe pairs, then tune workers on at most three promising pairs. Run each failed trial in a
fresh process before retesting. Record actual optimizer updates, AMP overflow skips where measurable,
training and validation throughput, data-loading and first-batch times, peak CUDA allocated and
reserved memory, headroom, OOM events, and estimated full duration.

Future fixtures are synthetic. The cached upstream inventory reports typical 1024 × 1024 tiles
with dimensions ranging from {dimensions['width']['min']} to {dimensions['width']['max']} in width
and {dimensions['height']['min']} to {dimensions['height']['max']} in height. Mean box targets
are {fixture['target_mean_boxes_per_image']}. Match the cached size and density ranges when generating
the benchmark fixture. Synthetic timing does not establish real-data throughput.

## Verification

{tests}

Consolidated architecture and focused verification took {elapsed:.2f} seconds.
No pretrained weights were downloaded. No real data were staged, and no training or benchmark ran.
"""
    (output / "report.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("inspect-config", "preflight-real", "prepare-weights", "synthetic", "train-real", "resume", "report"):
        modes.add_argument(f"--{mode}", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    for option in ("imgsz", "batch", "workers"):
        parser.add_argument(f"--{option}", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--weights-sha256")
    args = parser.parse_args()
    start = perf_counter()

    def progress(message):
        print(f"[{perf_counter() - start:6.2f}s] {message}", flush=True)

    try:
        project = load_config()
        root = project.project_root
        progress("Validating model and dataset configuration")
        config = load_model_config(args.config or root / "configs/yolo11s.yaml")
        dataset = load_config_file(root / config["dataset_config"], project)
        overrides = {key: getattr(args, key) for key in
                     ("imgsz", "batch", "workers", "device", "weights", "weights_sha256")}
        if args.synthetic or args.train_real or args.resume:
            if not args.run_name:
                parser.error("Training and resume modes require --run-name")
            scope = "synthetic" if args.synthetic else "production" if args.train_real else None
            run_training(project, dataset, config, run_name=args.run_name, scope=scope,
                         resume=args.resume, **overrides)
            return
        allowed = {"weights", "weights_sha256"} if args.preflight_real else {"weights"} if args.prepare_weights else set()
        if args.run_name or any(value is not None for key, value in overrides.items() if key not in allowed):
            parser.error("Inspection and preflight modes do not accept training overrides")
        if args.prepare_weights:
            destination = args.weights or dataset.workspace / "pretrained/yolo11s.pt"
            result = prepare_pretrained_weights(dataset, config, destination)
            print(json.dumps(result, indent=2), flush=True)
            return
        if args.preflight_real:
            progress("Checking academic-use policy, technical receipts and current GPU memory")
            state = real_preflight(dataset, config)
            state["gpu"] = production_gpu_preflight(dataset, config)
            if (args.weights is None) != (args.weights_sha256 is None):
                parser.error("Supply both --weights and --weights-sha256 to verify pretrained weights")
            if args.weights and state["academic_use_policy"]["status"] == "APPROVED":
                state["pretrained_weights"] = pretrained_receipt(args.weights, args.weights_sha256,
                                                                 config["production"])
            else:
                state["pretrained_weights"] = "PENDING"
            if config.get("experiment") and state["production_training"] == "READY" and isinstance(state["pretrained_weights"], dict):
                state["reused_cache"] = verify_experiment_cache(project, dataset, config, state, state["pretrained_weights"])
            state["launch_readiness"] = ("READY" if state["production_training"] == state["gpu"]["status"] == "READY"
                                         and isinstance(state["pretrained_weights"], dict) else "BLOCKED")
            print(json.dumps(state, indent=2), flush=True)
            require_real_preflight(state)
            if state["launch_readiness"] != "READY":
                raise ValueError("Final launch preflight requires verified local weights and sufficient GPU memory")
            return
        benchmark = validate_benchmark(config, _read_yaml(root / "configs/yolo11s_benchmark.yaml"))
        progress("Constructing random 13-class YOLO11s and checking one CPU forward pass")
        architecture = inspect_architecture(config, dataset.classes)
        if args.inspect_config:
            print(json.dumps({"model": config, "architecture": architecture, "benchmark": benchmark}, indent=2),
                  flush=True)
            return
        readiness = dict(real_preflight(dataset), model_configuration="READY",
                         phase_4_3_synthetic="READY", live_callbacks_verified=False, training_executed=False,
                         benchmark_executed=False, pretrained_weights_downloaded=False,
                         pretrained_fingerprint=None, real_data_staged=False)
        progress("Running focused configuration, isolation, checkpoint and callback tests")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), env.get("PYTHONPATH", "")))
        # The freshly constructed model above is the architecture fixture for this run.
        env["RECLAIM_YOLO11S_ARCHITECTURE_CHECK"] = json.dumps(architecture)
        tests = subprocess.run([sys.executable, "-u", "-m", "pytest", "-q", "tests/test_yolo11s_training.py"],
                               cwd=root, env=env, capture_output=True, text=True, encoding="utf-8")
        print(tests.stdout, end="", flush=True)
        if tests.stderr:
            print(tests.stderr, file=sys.stderr, flush=True)
        if tests.returncode:
            raise ValueError("Focused YOLO11s tests failed")
        test_summary = tests.stdout.strip().splitlines()[-1]
        readiness["focused_tests"] = test_summary
        output = root / "reports/phase_4_2"
        progress("Writing architecture, candidate and technical readiness receipts")
        write_report(output, config, benchmark, architecture, readiness, test_summary, perf_counter() - start, root)
        progress("Phase 4.2 complete. Production training remains blocked")
    except (KeyError, OSError, TypeError, ValueError, SyntaxError, RuntimeError) as exc:
        parser.exit(2, f"YOLO11s: {exc}\n")


if __name__ == "__main__":
    main()

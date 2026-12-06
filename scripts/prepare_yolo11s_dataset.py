"""YOLO11s detection dataset preflight and authorized or synthetic preparation."""

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from packaging.requirements import Requirement
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.config import load_config
from reclaim_ai.detection_data import cache_budget, load_config_file, load_inventory, stage_dataset, verify_cached_audit
from reclaim_ai.detection_fixtures import create_synthetic
from reclaim_ai.training import _atomic_json


def runtime_preflight():
    result = {"pytorch": torch.__version__, "cuda_build": torch.version.cuda,
              "cuda_available": torch.cuda.is_available(),
              "supported_yolo11_family": "ultralytics>=8.3,<9"}
    try:
        distribution = metadata.distribution("ultralytics")
    except metadata.PackageNotFoundError:
        result.update(ultralytics=None, compatibility="MISSING",
                      missing_requirements=["ultralytics>=8.3,<9"])
        return result
    active = [Requirement(item) for item in distribution.requires or ()]
    active = [item for item in active if item.marker is None or item.marker.evaluate({"extra": ""})]
    missing = []
    for item in active:
        try:
            installed = metadata.version(item.name)
            if installed not in item.specifier:
                missing.append(f"{item} (installed {installed})")
        except metadata.PackageNotFoundError:
            missing.append(str(item))
    if distribution.version not in Requirement("ultralytics>=8.3,<9").specifier:
        missing.append(f"ultralytics>=8.3,<9 (installed {distribution.version})")
    result.update(ultralytics=distribution.version, torchvision=metadata.version("torchvision")
                  if not any(item.startswith("torchvision") for item in missing) else None,
                  declared_pytorch_requirements=[str(item) for item in active if item.name == "torch"],
                  compatibility="COMPATIBLE" if not missing else "INCOMPATIBLE",
                  missing_requirements=missing)
    if result["cuda_available"]:
        result["gpu"] = torch.cuda.get_device_name(0)
    return result


def run_preflight(config, progress):
    progress("Validating frozen manifest schema, taxonomy, paths and split boundaries")
    inventory = load_inventory(config, progress=progress)
    audit = verify_cached_audit(config, inventory, progress)
    progress("Calculating real SSD budget without copying images or reading label contents")
    budget = cache_budget(config, inventory)
    runtime = runtime_preflight()
    storage_ok = budget["within_budget"] and budget["within_available_space"]
    runtime_ok = runtime["compatibility"] == "COMPATIBLE" and runtime["cuda_available"]
    readiness = {
        "authorization": inventory.authorization,
        "dataset_technical": "READY" if storage_ok else "BLOCKED",
        "dataset_technical_scope": "Frozen manifests, cached audit evidence, annotations and storage plan",
        "dataset_configuration": "READY",
        "model_configuration": "PENDING",
        "model_configuration_reason": "Production resolution, batch size, epochs and workers are future-phase selections",
        "production_training": "BLOCKED",
        "real_data_staged": False, "audit_cache": audit, "runtime": runtime,
        "runtime_preflight": "READY" if runtime_ok else "BLOCKED",
        "manifest_fingerprints": inventory.fingerprints, "freeze_version": inventory.freeze_version,
    }
    progress(f"Authorization {inventory.authorization}, dataset technical {readiness['dataset_technical']}, "
             f"CUDA {runtime['cuda_available']}, Ultralytics {runtime['ultralytics']}")
    return inventory, budget, readiness


def run_synthetic(config, progress):
    fixture_root = config.workspace / "preprocessing_cache/yolo11s_fixtures"
    if not fixture_root.resolve().is_relative_to(config.workspace):
        raise ValueError("Synthetic fixtures escape the configured workspace")
    for source in (config.dataset_root, config.label_root):
        if fixture_root.resolve().is_relative_to(source):
            raise ValueError("Synthetic fixture output overlaps real source inputs")
    progress("Generating 9 deterministic synthetic images and normalized labels")
    fixture = create_synthetic(config, fixture_root)
    inventory = load_inventory(fixture, fixture=True, progress=progress)
    first = stage_dataset(fixture, inventory, progress)
    second = stage_dataset(fixture, inventory, progress)
    if second["hits"] != 2 * len(inventory.samples) or second["misses"]:
        raise ValueError("Warm synthetic run did not reuse every staged file")
    return {"images": len(inventory.samples), "boxes": sum(second["box_counts"].values()),
            "classes": len(fixture.classes), "first_run": first, "warm_run": second}


def write_report(output, config, budget, readiness, synthetic, elapsed):
    _atomic_json(output / "dataset_configuration.json",
                 {**config.settings, "class_mapping": config.classes, "workspace": str(config.workspace),
                  "resolved_dataset_root": str(config.dataset_root), "resolved_label_root": str(config.label_root),
                  "resolved_cache": str(config.cache), "freeze_version": readiness["freeze_version"]})
    _atomic_json(output / "cache_budget.json", budget)
    _atomic_json(output / "technical_readiness.json", readiness)
    _atomic_json(output / "synthetic_validation.json", synthetic)
    boxes = "\n".join(f"| {split} | {counts['images']:,} | {counts['boxes']:,} |"
                       for split, counts in config.settings["expected"].items())
    classes = "\n".join(f"| {class_id} | {name} |" for class_id, name in sorted(config.classes.items()))
    mib = lambda value: f"{value / 2**20:,.2f} MiB"
    report = f"""# Revised Phase 4.1 — YOLO11s detection preparation

**Implementation and synthetic validation complete.** Dataset authorization remains
**{readiness['authorization']}**. Dataset technical preflight is **{readiness['dataset_technical']}**
for manifest, cached integrity and SSD planning. The production model configuration remains
**{readiness['model_configuration']}** and production training remains **BLOCKED**.

## Frozen dataset

Snapshot `{config.settings['snapshot_id']}` and readiness freeze `{readiness['freeze_version']}`.

| Split | Images | Bounding boxes |
|---|---:|---:|
{boxes}

The 3,275 images and 104,282 boxes came from the frozen manifests and Phase 2.9 evidence.
All 13 classes appear in every split. This preflight reused {readiness['audit_cache']['hits']:,}
current image audit cache hits with zero image rechecks. The Phase 2.9 receipt establishes
derived-label compatibility and box counts. This preflight checks paths and file metadata,
and avoids reading the real labels or decoding the real images.
[Frozen readiness receipt](../phase_2_9/training_readiness.json) · [Prior authorization](../phase_4_1/report.md)

| ID | Canonical class |
|---:|---|
{classes}

## Configuration and staging

`configs/yolo11s_dataset.yaml` defines snapshot, manifest paths, taxonomy, scope and cache policy.
Override the dataset root, derived label root and SSD workspace with CLI flags when necessary.
The loader validates path containment and pairing and checks image hashes and identity groups
for split contamination. The staged YAML uses Ultralytics `images/<split>` and `labels/<split>`
with stable sample-ID filenames. Its accompanying inventory preserves source paths,
class IDs, grouping metadata and SHA-256 fingerprints.

The frozen derived annotations already use normalized YOLO center/size coordinates. The cache
preserves bytes after strict validation. Invalid class IDs, non-finite or nonpositive dimensions,
out-of-bound boxes, and duplicate float32 rows fail preparation. Empty files are accepted only for
the synthetic fixture configuration. Reference resize, letterbox, flip and inverse-coordinate functions
are tested separately. Ultralytics is responsible for runtime image transforms.

The cache publishes files atomically and identifies entries by the snapshot, manifests, annotation
policy, configuration, and content fingerprints. Warm reads use size and modification time receipts.
After an interrupted run, unreceipted complete files are recovered by SHA-256. A per-entry lock
prevents competing preparers. Runtime settings such as epochs, image size and workers are pending.

## SSD plan

| Measure | Estimated size |
|---|---:|
| Image payload | {mib(budget['images_bytes'])} |
| Annotation payload | {mib(budget['annotations_bytes'])} |
| Allocation and receipt overhead | {mib(budget['estimated_overhead_bytes'])} |
| Estimated entry footprint | {mib(budget['estimated_footprint_bytes'])} |
| Atomic copy allowance | {mib(budget['temporary_copy_allowance_bytes'])} |
| Effective entry budget | {mib(budget['maximum_cache_bytes'])} |
| SSD available at preflight | {mib(budget['available_bytes'])} |
| Required free-space reserve ({budget['reserve_percent']}% of volume capacity) | {mib(budget['safety_reserve_bytes'])} |

The default per-entry budget derives from the planned footprint plus an atomic copy allowance.
Allocation and inventory overhead are conservatively estimated from allocation-unit size and file count.
The cache and free-space limits are checked before copying. Nothing from the frozen dataset was staged.

## Synthetic validation and runtime

- Synthetic coverage included {synthetic['images']} images, {synthetic['boxes']} boxes, all 13 classes,
  three aspect ratios, mixed object sizes and valid empty labels across three splits.
- First stage reported {synthetic['first_run']['hits']} hits, {synthetic['first_run']['misses']} copies and
  {synthetic['first_run']['recovered']} recovered files. Warm reuse reported
  {synthetic['warm_run']['hits']} hits and {synthetic['warm_run']['misses']} copies.
- Focused tests exercised label validity, geometry, cache invalidation, interrupted recovery, low
  storage limits and authorization. The installed Ultralytics loader accepted the staged synthetic
  labels, including empty files and small objects.
- PyTorch `{readiness['runtime']['pytorch']}`, Ultralytics `{readiness['runtime']['ultralytics']}`,
  dependencies **{readiness['runtime']['compatibility']}**, CUDA **{readiness['runtime']['cuda_available']}**.
- Focused test result `{synthetic['focused_tests']}`.

```powershell
& C:/RECLAIM-AI-Workspace/.venv/Scripts/python.exe -u scripts/prepare_yolo11s_dataset.py --preflight
& C:/RECLAIM-AI-Workspace/.venv/Scripts/python.exe -u scripts/prepare_yolo11s_dataset.py --synthetic
```

The consolidated preflight, synthetic run and focused verification took {elapsed:.2f} seconds.
Phase 4.2 can use the synthetic infrastructure after it is separately initiated. Real-data staging
and production training remain gated on authorization and future production model preflight.
"""
    (output / "report.md").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("preflight", "synthetic", "stage-real", "report"):
        mode.add_argument(f"--{option}", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--label-root", type=Path)
    args = parser.parse_args()
    start = perf_counter()

    def progress(message):
        print(f"[{perf_counter() - start:7.2f}s] {message}", flush=True)

    try:
        project = load_config()
        root = project.project_root
        progress("Initializing YOLO11s dataset configuration")
        config = load_config_file(args.config or root / "configs/yolo11s_dataset.yaml", project,
                                  workspace=args.workspace, dataset_root=args.dataset_root,
                                  label_root=args.label_root)
        if args.synthetic:
            print(json.dumps(run_synthetic(config, progress), indent=2), flush=True)
            return
        inventory, budget, readiness = run_preflight(config, progress)
        if args.stage_real:
            print(json.dumps(stage_dataset(config, inventory, progress), indent=2), flush=True)
        elif args.preflight:
            print(json.dumps({"cache_budget": budget, "technical_readiness": readiness}, indent=2), flush=True)
        else:
            synthetic = run_synthetic(config, progress)
            progress("Running focused detection preparation tests")
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), env.get("PYTHONPATH", "")])
            tests = subprocess.run([sys.executable, "-u", "-m", "pytest", "-q",
                                    "tests/test_yolo11s_dataset.py"], cwd=root, env=env,
                                   capture_output=True, text=True, encoding="utf-8")
            print(tests.stdout, end="", flush=True)
            if tests.stderr:
                print(tests.stderr, file=sys.stderr, flush=True)
            if tests.returncode:
                raise ValueError("Focused detection tests failed")
            synthetic["focused_tests"] = tests.stdout.strip().splitlines()[-1]
            progress("Writing technical report and machine-readable receipts")
            output = root / "reports/phase_4_1_technical"
            write_report(output, config, budget, readiness, synthetic, perf_counter() - start)
            progress(f"Revised Phase 4.1 complete. Reports in {output}")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"Detection preparation failed: {exc}\n")


if __name__ == "__main__":
    main()

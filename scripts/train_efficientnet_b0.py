"""Prepare approved SSD inputs or train EfficientNet-B0 on synthetic or real data."""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.classification_data import frozen_manifests, prepare_cache
from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.devices import resolve_device
from reclaim_ai.efficientnet_training import (
    run, run_real, training_class_weights, validate_settings, validate_production_settings,
)
from reclaim_ai.logging_utils import configure_logging


def load_production_data(project, production):
    validate_production_settings(production)
    snapshot, classes, rows = frozen_manifests(project.project_root, production["snapshot_id"])
    expected = production["expected_samples"]
    counts = {split: len(samples) for split, samples in rows.items()}
    if counts != expected or set(rows) != {"train", "val", "test"}:
        raise ValueError(f"Authorized snapshot counts {counts} do not match production expectation {expected}")
    class_counts = {}
    for split, samples in rows.items():
        counts_by_class = {class_id: sum(sample.label == class_id for sample in samples) for class_id in classes}
        if any(count == 0 for count in counts_by_class.values()):
            raise ValueError(f"Authorized {split} split is missing a canonical class")
        class_counts[split] = {str(class_id): count for class_id, count in counts_by_class.items()}
    training_counts, weights = training_class_weights(rows["train"], production["num_classes"])
    return {
        "snapshot": snapshot,
        "classes": classes,
        "rows": rows,
        "split_counts": counts,
        "class_counts": class_counts,
        "training_counts": training_counts,
        "weights": weights,
    }


def production_preflight(project, production, device_preference):
    data = load_production_data(project, production)
    device = resolve_device(device_preference)
    amp_enabled = production["amp"] and device.type == "cuda"
    if not amp_enabled:
        raise ValueError("Production requires CUDA with AMP enabled")
    return {
        "status": "READY",
        "snapshot_id": production["snapshot_id"],
        "snapshot_version": data["snapshot"],
        "split_counts": data["split_counts"],
        "class_counts": data["class_counts"],
        "training_derived_class_weights": {
            str(class_id): round(data["weights"][class_id], 12)
            for class_id in range(production["num_classes"])
        },
        "training_weight_source_counts": {
            str(class_id): data["training_counts"][class_id]
            for class_id in range(production["num_classes"])
        },
        "device": str(device),
        "amp_enabled": amp_enabled,
        "checkpoint_selection_split": "val",
        "test_used_for_selection": False,
        "cache_prepared": False,
        "training_started": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--synthetic", action="store_true")
    modes.add_argument("--prepare-real", action="store_true", help="Prepare SSD cache only after freeze approval")
    modes.add_argument("--train-real", action="store_true", help="Train only after dataset approval and readiness")
    modes.add_argument("--preflight-real", action="store_true",
                       help="Validate the authorized production snapshot without preparing or training")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--epochs", type=int, help="Total target epochs, including resumed epochs")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        project = load_config()
        settings = _read_yaml(args.config or project.project_root / "configs/efficientnet_b0.yaml")
        validate_settings(settings)
        if args.preflight_real:
            if args.resume or args.run_name or args.epochs is not None:
                parser.error("--preflight-real does not accept run, resume, or epoch arguments")
            result = production_preflight(project, settings["production"], args.device or project.device)
        elif args.train_real:
            production = settings["production"]
            validate_production_settings(production)
            epochs = args.epochs if args.epochs is not None else production["max_epochs"]
            if not 1 <= epochs <= production["max_epochs"]:
                parser.error(f"Real training epochs must be in 1..{production['max_epochs']}")
            if not args.run_name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_name):
                parser.error("Real training requires a simple --run-name")
        elif not args.preflight_real:
            epochs = args.epochs if args.epochs is not None else 1
        if args.preflight_real:
            pass
        elif args.prepare_real:
            if args.resume:
                parser.error("--resume is not valid with --prepare-real")
            data = load_production_data(project, settings["production"])
            snapshot, rows = data["snapshot"], data["rows"]
            logger = configure_logging(project)
            workspace = project.workspace_root or project.project_root / ".cache"
            _, result = prepare_cache(rows, (workspace / settings["cache"]).resolve() / "approved" / snapshot,
                                      settings["max_cache_mib"] * 1024**2, logger)
        elif args.train_real:
            data = load_production_data(project, settings["production"])
            snapshot, classes, rows = data["snapshot"], data["classes"], data["rows"]
            logger = configure_logging(project)
            workspace = project.workspace_root or project.project_root / ".cache"
            result = run_real(
                project, settings, logger,
                run_dir=project.checkpoints_dir / "efficientnet_b0" / args.run_name,
                cache_dir=(workspace / settings["cache"]).resolve() / "approved" / snapshot,
                device_preference=args.device or project.device, epochs=epochs, resume=args.resume,
                snapshot=snapshot, classes=classes, rows=rows,
            )
        else:
            if not args.run_name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_name):
                parser.error("Synthetic runs require a simple --run-name")
            logger = configure_logging(project)
            result = run(project, settings, logger, run_dir=project.checkpoints_dir/"efficientnet_b0"/args.run_name,
                         device_preference=args.device or project.device, epochs=epochs, resume=args.resume)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"EfficientNet-B0 preflight failed: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


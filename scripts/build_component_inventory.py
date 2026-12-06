"""Build a local component inventory from a source image or Phase 4 detection JSON."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.component_inventory import (
    CONFIG as INVENTORY_CONFIG, build_inventories, load_inventory_settings, phase6_handoff, read_receipts,
)
from reclaim_ai.ocr_contract import error, write_json
from reclaim_ai.ocr_worker_client import CONFIG as OCR_CONFIG, OCRWorker, load_settings, validate_settings


def run_detector(image, output, device, config):
    """Wait for the detector process to exit before starting PaddleOCR."""
    receipt_path = output / "detector_output.json"
    pending = receipt_path.with_suffix(".pending")
    command = [sys.executable, "-u", str(ROOT / "scripts/predict_yolo11s.py"), str(Path(image).resolve()),
               "--device", device, "--output-dir", str(output / "crops"), "--crops",
               "--padding", str(config["crop_padding"])]
    start = perf_counter()
    try:
        with pending.open("wb") as capture:
            subprocess.run(command, cwd=ROOT, stdout=capture, check=True, timeout=config["detector_timeout_seconds"])
        rows = read_receipts(pending, config["max_detection_json_bytes"])
        pending.replace(receipt_path)
    finally:
        pending.unlink(missing_ok=True)
    return rows, receipt_path, perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--detections", type=Path)
    source.add_argument("--image", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inventory-config", type=Path, default=INVENTORY_CONFIG)
    parser.add_argument("--ocr-config", type=Path, default=OCR_CONFIG)
    parser.add_argument("--ocr-python")
    parser.add_argument("--detector-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--ocr-device", choices=("cpu", "gpu:0"))
    parser.add_argument("--ocr-mode", choices=("rotation", "adaptive"))
    parser.add_argument("--max-crops", type=int)
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--cache-dir")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--cpu-fallback", action="store_true")
    parser.add_argument("--ocr-class", action="append", type=int, choices=range(13), default=[])
    parser.add_argument("--skip-class", action="append", type=int, choices=range(13), default=[])
    parser.add_argument("--ocr-detection", action="append", default=[])
    args = parser.parse_args()
    output = args.output_dir.resolve()
    started = perf_counter()
    try:
        config = load_inventory_settings(args.inventory_config)
        settings = load_settings(args.ocr_config)
        for key, value in (("ocr_python", args.ocr_python), ("device", args.ocr_device), ("mode", args.ocr_mode),
                           ("max_crops", args.max_crops), ("max_candidates", args.max_candidates),
                           ("timeout_seconds", args.timeout)):
            if value is not None:
                settings[key] = value
        if args.cache_dir:
            settings["cache"]["directory"] = args.cache_dir
        if args.no_cache:
            settings["cache"]["enabled"] = False
        if args.cpu_fallback:
            settings["cpu_fallback"] = True
        for label, values, allowed in (("classes", args.ocr_class, True), ("classes", args.skip_class, False),
                                       ("detections", args.ocr_detection, True)):
            config["overrides"].setdefault(label, {}).update(dict.fromkeys(values, allowed))
        validate_settings(settings)
        output.mkdir(parents=True, exist_ok=True)
        if args.image:
            print(f"Running detector on {args.detector_device}; OCR starts after detector exit",
                  file=sys.stderr, flush=True)
            receipts, source_path, detector_seconds = run_detector(args.image, output, args.detector_device, config)
        else:
            source_path = args.detections.resolve()
            receipts = read_receipts(source_path, config["max_detection_json_bytes"])
            detector_seconds = None
        with OCRWorker(settings) as worker:
            inventories, timings = build_inventories(receipts, worker, config, source_path.parent)
        receipt = output / "inventory.json"
        handoff = output / "phase_6_handoff.json"
        write_json(receipt, inventories)
        write_json(handoff, [phase6_handoff(row) for row in inventories])
        timings.update(detector_process_seconds=detector_seconds, cli_end_to_end_seconds=perf_counter() - started)
        # Keep profiling and worker metadata without copying all candidate results again.
        response = timings.pop("worker_response")
        timings["worker"] = {key: response[key] for key in ("status", "error", "metrics", "cache")} if response else None
        profile = output / "processing_metrics.json"
        write_json(profile, timings)
        partial = any(row["processing_status"] == "partial" for row in inventories)
        print(json.dumps({"status": "partial" if partial else "complete", "inventory": str(receipt),
                          "phase_6_handoff": str(handoff), "metrics": str(profile),
                          "components": sum(row["component_count"] for row in inventories)}), flush=True)
        return 2 if partial else 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        issue = error("inventory_processing_error", exc)
        print(json.dumps({"status": "error", "error": issue}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

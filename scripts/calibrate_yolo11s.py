"""Run a validation-only confidence calibration for the frozen YOLO11s baseline."""

import gzip
import json
from pathlib import Path

import yaml

from evaluate_yolo11s import collect
from reclaim_ai.config import load_config
from reclaim_ai.detection_data import load_config_file, read_json
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.yolo11s_training import real_preflight, require_real_preflight


def load_predictions(root, run, output, inventory, staged_val, path):
    baseline_dir = root / "reports/phase_4_5"
    baseline = read_json(baseline_dir / "evaluation_metrics.json")
    expected = baseline["prediction_provenance"]
    checkpoint = run / "weights/best.pt"
    if (file_hash(checkpoint) != expected["checkpoint_sha256"]
            or inventory["manifests"]["val"] != expected["validation_manifest_sha256"]
            or inventory["cache_key"] != expected["cache_key"] or expected["nms_iou"] != .7):
        raise ValueError("Checkpoint, validation manifest or NMS differs from the baseline")
    expanded = output / "validation_predictions.json.gz"
    with gzip.open(baseline_dir / "validation_predictions.json.gz", "rt", encoding="utf-8") as stream:
        prior = json.load(stream)
    if prior["fingerprint"] != expected:
        raise ValueError("Phase 4.5 prediction provenance differs from its evaluation receipt")
    effective = baseline["effective_max_det"]
    affected = sum(len(row["scores"]) >= effective and min(row["scores"]) >= .05 for row in prior["records"])
    if expanded.exists():
        with gzip.open(expanded, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        if data["fingerprint"] != dict(expected, max_det=4096):
            raise ValueError("Calibration prediction cache provenance mismatch")
        source = "reused expanded calibration cache"
    elif affected or expected["confidence_floor"] > .05:
        print(f"Phase 4.5 has {affected} cap-hit tiles inside the sweep. Starting one expanded CUDA pass.", flush=True)
        data = collect(checkpoint, path, staged_val, output, max_det=4096)
        data["fingerprint"] = dict(expected, max_det=4096)
        temporary = expanded.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            json.dump(data, stream, allow_nan=False)
        temporary.replace(expanded)
        source = "one expanded GPU validation pass"
    else:
        data, source = prior, "reused Phase 4.5 validation predictions"
    cap = effective if data is prior else 4096
    capped = [min(row["scores"]) for row in data["records"] if len(row["scores"]) >= cap]
    if any(score >= .05 for score in capped):
        raise ValueError("Calibration predictions still saturate the detection cap within the sweep")
    return data, {"source": source, "baseline_tiles_capped_within_sweep": affected,
                  "effective_max_det": cap, "maximum_cached_detections": max(len(x["scores"]) for x in data["records"]),
                  "cap_hit_tiles": len(capped), "highest_cap_hit_minimum_score": max(capped, default=None),
                  "maximum_predictions_within_sweep": max(sum(s >= .05 for s in r["scores"]) for r in data["records"])}


def main():
    from time import perf_counter

    start = perf_counter()
    project = load_config()
    root = project.project_root
    output = root / "reports/phase_4_5_1"
    output.mkdir(exist_ok=True)
    run = root / "models/checkpoints/yolo11s/phase-4-4-yolo11s"
    print("Verifying the existing research-use scope and validation provenance", flush=True)
    config = load_config_file(root / "configs/yolo11s_dataset.yaml", project)
    state = real_preflight(config)
    require_real_preflight(state)
    receipt = read_json(run / "run_config.json")
    done = read_json(run / "completed.json")
    path = Path(yaml.safe_load((run / "args.yaml").read_text())["data"]).resolve()
    if done["status"] != "complete" or done["test_used"] or not path.is_relative_to(config.cache.resolve()):
        raise ValueError("Unexpected run completion or SSD cache scope")
    inventory = read_json(path.with_name("inventory.json"))
    val = [row for row in inventory["samples"] if row["split"] == "val"]
    if (len(val) != 496 or inventory["snapshot"] != state["snapshot"]
            or inventory["manifests"]["val"] != state["manifest_fingerprints"]["val"]
            or inventory["cache_key"] != receipt["cache_key"]):
        raise ValueError("Unexpected validation provenance")
    data, capture = load_predictions(root, run, output, inventory, val, path)
    from reclaim_ai.yolo11s_calibration import calibrate
    calibrate(output, config.classes, val, path.parent, data, capture, start)


if __name__ == "__main__":
    main()

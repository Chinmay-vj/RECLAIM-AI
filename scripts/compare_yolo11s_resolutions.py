"""Compare the frozen 640 and 960 px checkpoints without touching the test split."""

import gzip
import json
from pathlib import Path
from time import perf_counter

import yaml

from evaluate_yolo11s import collect
from reclaim_ai.config import load_config
from reclaim_ai.detection_data import load_config_file, read_json
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.yolo11s_training import load_model_config, real_preflight, require_real_preflight


def read_predictions(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def main():
    start = perf_counter()
    project = load_config()
    root = project.project_root
    output = root / "reports/phase_4_5_3"
    output.mkdir(exist_ok=True)
    runs = root / "models/checkpoints/yolo11s"
    baseline = runs / "phase-4-4-yolo11s"
    run = runs / "phase-4-5-2-yolo11s-960"
    model_config = load_model_config(root / "configs/yolo11s_960.yaml")
    config = load_config_file(root / model_config["dataset_config"], project)
    state = real_preflight(config, model_config)
    require_real_preflight(state)
    print("Verifying completed checkpoints, experiment controls and frozen validation provenance", flush=True)
    base_config, candidate = (read_json(r / "run_config.json") for r in (baseline, run))
    if (candidate["scope"] != "production" or candidate["model_config"] != model_config
            or candidate["options"] != dict(base_config["options"], imgsz=960, batch=8)
            or candidate["manifests"]["val"] != state["manifest_fingerprints"]["val"]
            or candidate["manifests"]["train"] != state["manifest_fingerprints"]["train"]
            or any(candidate[key] != base_config[key] for key in ("snapshot", "freeze_version", "cache_key",
                                                                   "architecture_sha256", "classes", "pretrained",
                                                                   "selection_metric", "ultralytics", "pytorch"))):
        raise ValueError("Experiment differs from the recorded baseline controls")
    for folder in (baseline, run):
        done = read_json(folder / "completed.json")
        if (done["test_used"] or done["status"] != "complete"
                or Path(done["best"]).resolve() != (folder / "weights/best.pt").resolve()):
            raise ValueError("Missing completed validation-selected checkpoint")
    original = root / "reports/phase_4_5_1"
    base = read_predictions(original / "validation_predictions.json.gz")
    if (base["fingerprint"]["checkpoint_sha256"] != file_hash(baseline / "weights/best.pt")
            or base["fingerprint"]["validation_manifest_sha256"] != candidate["manifests"]["val"]
            or base["fingerprint"]["cache_key"] != candidate["cache_key"]
            or any(base["fingerprint"][k] != v for k, v in
                   {"imgsz": 640, "batch": 16, "confidence_floor": .001, "nms_iou": .7,
                    "max_det": 4096, "amp": "FP16"}.items())):
        raise ValueError("Baseline expanded cache does not match the controlled protocol")
    train_val = yaml.safe_load((run / "train_val.yaml").read_text())
    cache = Path(train_val["path"]).resolve()
    if ("test" in train_val or not cache.is_relative_to(config.cache.resolve())
            or cache.name != candidate["cache_key"][:32]):
        raise ValueError("Unexpected experiment SSD cache or test path")
    inventory = read_json(cache / "inventory.json")
    val = [row for row in inventory["samples"] if row["split"] == "val"]
    if len(val) != 496 or inventory["manifests"]["val"] != candidate["manifests"]["val"]:
        raise ValueError("Validation inventory differs from the frozen run")
    checkpoint = run / "weights/best.pt"
    fingerprint = dict(base["fingerprint"], checkpoint_sha256=file_hash(checkpoint), imgsz=960)
    destination = output / "validation_predictions_960.json.gz"
    if destination.exists():
        new = read_predictions(destination)
        if new["fingerprint"] != fingerprint:
            raise ValueError("Saved 960 px predictions differ from the protocol")
        print("Reusing the saved 960 px predictions", flush=True)
    else:
        print("Running one 960 px CUDA validation pass using the matched 640 px evaluation protocol", flush=True)
        new = collect(checkpoint, cache / "dataset.yaml", val, output, max_det=4096, imgsz=960)
        new["fingerprint"] = fingerprint
        pending = destination.with_suffix(".tmp")
        with gzip.open(pending, "wt", encoding="utf-8") as stream:
            json.dump(new, stream, allow_nan=False)
        pending.replace(destination)
    for capture in (base, new):
        if any(len(row["scores"]) >= 4096 and min(row["scores"]) >= .05 for row in capture["records"]):
            raise ValueError("A prediction cap affects the calibration sweep")
    from reclaim_ai.yolo11s_resolution_evaluation import compare
    compare(output, baseline, run, base, new, config.classes, val, cache, original, start)


if __name__ == "__main__":
    main()

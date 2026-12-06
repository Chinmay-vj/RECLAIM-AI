"""Seal the development selection and run a single evaluation on held-out test tiles."""

import gzip
import json
from pathlib import Path

import yaml

from evaluate_yolo11s import collect
from reclaim_ai.config import load_config, _read_yaml
from reclaim_ai.detection_data import load_config_file, read_json, signature
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.training import _atomic_json
from reclaim_ai.yolo11s_training import real_preflight, require_real_preflight


def main():
    project = load_config()
    root = project.project_root
    out = root / "reports/phase_4_6"
    out.mkdir(exist_ok=True)
    lock_path = root / "configs/yolo11s_final.yaml"
    lock = _read_yaml(lock_path)
    checkpoint = root / lock["checkpoint"]
    run = checkpoint.parents[1]
    receipt = read_json(run / "run_config.json")
    config = load_config_file(root / "configs/yolo11s_dataset.yaml", project)
    gate = real_preflight(config)
    require_real_preflight(gate)
    recommendation = read_json(root / "reports/phase_4_5_3/model_recommendation.json")
    baseline = read_json(root / "reports/phase_4_5/evaluation_metrics.json")
    if not (lock["classes"] == config.classes and lock["checkpoint_sha256"] == file_hash(checkpoint)
            and lock["snapshot"] == receipt["snapshot"] == gate["snapshot"]
            and lock["freeze_version"] == receipt["freeze_version"] == gate["freeze_version"]
            and receipt["manifests"] == gate["manifest_fingerprints"] and lock["best_epoch"] == baseline["best_epoch"] == 86
            and receipt["options"]["imgsz"] == lock["imgsz"] == 640 and recommendation["recommended_model"] == "640 px"
            and lock["confidence"] == recommendation["recommended_confidence"] == .31
            and lock["class_thresholds"] is None and lock["nms_iou"] == .7 and lock["max_det"] == 4096
            and lock["evaluation"] == {"confidence_floor": .001, "match_iou": .5, "batch": 16,
                                       "precision": "CUDA_FP16", "split": "test"}):
        raise ValueError("Final lock differs from the validated development selection")
    selection = dict(configuration_sha256=file_hash(lock_path), checkpoint_sha256=lock["checkpoint_sha256"],
                     checkpoint=lock["checkpoint"], selection= recommendation, best_epoch=86,
                     test_used_for_selection=False, snapshot=lock["snapshot"], seal="before_test_access")
    sealed = out / "model_selection.json"
    if sealed.is_file():
        if read_json(sealed) != selection:
            raise ValueError("Final model selection is already sealed with a different configuration")
    else:
        _atomic_json(sealed, selection)
        _atomic_json(out / "final_model_configuration.json", lock)
    print("Model selection sealed. Verifying the held-out test inventory and cached signatures.", flush=True)
    manifest = root / config.settings["manifests"]["test"]
    if file_hash(manifest) != receipt["manifests"]["test"]:
        raise ValueError("Frozen test manifest digest differs from training receipt")
    staged_yaml = Path(yaml.safe_load((run / "args.yaml").read_text())["data"]).resolve()
    cache = staged_yaml.parent
    inventory = read_json(cache / "inventory.json")
    if (not cache.is_relative_to(config.cache.resolve()) or inventory["cache_key"] != receipt["cache_key"]
            or inventory["manifests"]["test"] != receipt["manifests"]["test"]):
        raise ValueError("Test cache provenance mismatch")
    rows = [row for row in inventory["samples"] if row["split"] == "test"]
    if len(rows) != 496:
        raise ValueError("Unexpected frozen test tile count")
    for row in rows:
        for key, directory, digest in (("cached_image","images","image_sha256"),("cached_label","labels","annotation_sha256")):
            name = row[key]
            entry = inventory["files"][name]
            path = cache / name
            if (path.parent != cache / directory / "test" or path.resolve() != path
                    or row[digest] != entry["sha256"] or signature(path) != entry["signature"]):
                raise ValueError("One of the staged test inputs differs from the frozen receipt")
    expected_files = {str((cache / row["cached_image"]).resolve()) for row in rows}
    if len(expected_files) != 496 or {str(path) for path in (cache / "images/test").iterdir()} != expected_files:
        raise ValueError("Test image directory contains missing or extra files")
    predictions = out / "test_predictions.json.gz"
    marker = out / "test_inference_started.json"
    identity = {"checkpoint":lock["checkpoint_sha256"], "test_manifest":receipt["manifests"]["test"],
                "configuration":selection["configuration_sha256"],"images":496}
    if predictions.exists():
        with gzip.open(predictions,"rt",encoding="utf-8") as stream:
            collected = json.load(stream)
        if collected["identity"] != identity:
            raise ValueError("Saved test prediction fingerprint differs")
        print("Reusing the one saved test pass", flush=True)
    else:
        with marker.open("x",encoding="utf-8") as stream:
            json.dump(identity,stream)
        collected = collect(checkpoint, staged_yaml, rows, out, max_det=4096, imgsz=640, split="test")
        collected["identity"] = identity
        temporary = predictions.with_suffix(".tmp")
        with gzip.open(temporary,"wt",encoding="utf-8") as stream:
            json.dump(collected,stream,allow_nan=False)
        temporary.replace(predictions)
    from reclaim_ai.yolo11s_final_evaluation import report_test
    report_test(out, lock, collected, rows, cache, run, root)


if __name__ == "__main__":
    main()

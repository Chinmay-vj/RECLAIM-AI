"""Finalize the sealed Phase 4 test evaluation from its saved predictions."""

import csv
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from reclaim_ai.component_detection import FINAL_CONFIGURATION, read_final_config
from reclaim_ai.detection_data import load_config_file, read_json
from reclaim_ai.config import load_config
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.training import _atomic_json
from reclaim_ai.yolo11s_calibration import BOOTSTRAPS, SEED, bootstrap, contribution, intervals, joined_groups
from reclaim_ai.yolo11s_evaluation import count_metrics, plot_results, render_examples, table
from reclaim_ai.yolo11s_resolution_evaluation import operating_point

OUTPUT = ROOT / "reports/phase_4_6"


def verified_cache(config):
    settings = load_config_file(ROOT / "configs/yolo11s_dataset.yaml", load_config())
    snapshot = config["snapshot"]
    manifest_root = ROOT / "datasets/metadata" / snapshot
    freeze = read_json(ROOT / "reports/phase_2_9/dataset_freeze.json")
    manifests = {split: manifest_root / f"detection_{split}.csv" for split in ("train", "val", "test")}
    hashes = {split: file_hash(path) for split, path in manifests.items()}
    if (freeze["dataset_version"] != snapshot or freeze["snapshot_version"] != config["freeze_version"]
            or any(freeze["manifest_and_input_sha256"][path.relative_to(ROOT).as_posix()] != hashes[split]
                   for split, path in manifests.items())):
        raise ValueError("Frozen detection manifests differ from the freeze receipt")
    checkpoint = ROOT / config["checkpoint"]
    run = read_json(checkpoint.parents[1] / "run_config.json")
    selection_path = OUTPUT / "model_selection.json"
    selection = read_json(selection_path)
    started_path = OUTPUT / "test_inference_started.json"
    capture_path = OUTPUT / "test_predictions.json.gz"
    identity = {"checkpoint": file_hash(checkpoint), "configuration": file_hash(FINAL_CONFIGURATION),
                "test_manifest": hashes["test"], "images": 496}
    if (identity["checkpoint"] != config["checkpoint_sha256"] or run["manifests"] != hashes
            or run["snapshot"] != snapshot or run["freeze_version"] != config["freeze_version"]
            or selection["configuration_sha256"] != identity["configuration"]
            or selection["checkpoint_sha256"] != identity["checkpoint"]
            or selection["checkpoint"] != config["checkpoint"] or selection["snapshot"] != snapshot
            or selection["best_epoch"] != config["best_epoch"] or selection["test_used_for_selection"] is not False
            or selection["seal"] != "before_test_access" or read_json(started_path) != identity
            or not selection_path.stat().st_mtime_ns <= started_path.stat().st_mtime_ns <= capture_path.stat().st_mtime_ns):
        raise ValueError("Test cache lacks consistent pre-test lock evidence")
    if config["evaluation"] != {"batch": 16, "confidence_floor": .001, "match_iou": .50,
                                 "precision": "CUDA_FP16", "split": "test"}:
        raise ValueError("Unexpected locked evaluation protocol")
    with gzip.open(capture_path, "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    records = data["records"]
    if data["identity"] != identity or len(records) != identity["images"]:
        raise ValueError("Test prediction cache provenance or length differs")
    cache = Path(records[0]["image"]).resolve().parents[2]
    if not cache.is_relative_to(settings.cache.resolve()):
        raise ValueError("Test predictions are outside the configured staging cache")
    inventory = read_json(cache / "inventory.json")
    if inventory["snapshot"] != snapshot or inventory["manifests"] != hashes or inventory["cache_key"] != run["cache_key"]:
        raise ValueError("Staging inventory differs from the frozen run")
    with manifests["test"].open(newline="", encoding="utf-8-sig") as stream:
        frozen = {row["sample_id"]: row for row in csv.DictReader(stream)}
    staged = {str((cache / row["cached_image"]).resolve()): row
              for row in inventory["samples"] if row["split"] == "test"}
    if len(frozen) != 496 or len(staged) != 496 or {row["image"] for row in records} != set(staged):
        raise ValueError("Test images do not match the staged and frozen inventories")
    aligned = []
    for record in records:
        row = staged[record["image"]]
        source = frozen.pop(row["sample_id"])
        if any(row[key] != source[key] for key in source):
            raise ValueError("Staged sample metadata differs from the frozen manifest")
        label = cache / row["cached_label"]
        if file_hash(label) != source["annotation_sha256"]:
            raise ValueError("Staged label differs from the frozen manifest")
        targets = [int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()]
        if sorted(targets) != sorted(record["target_classes"]):
            raise ValueError("Cached annotation classes differ from frozen labels")
        aligned.append(source)
    if sum(len(row["target_classes"]) for row in records) != 17331:
        raise ValueError("Unexpected frozen annotation count")
    return data, aligned, hashes, identity


def cluster_intervals(records, aligned, errors, classes, threshold):
    arrays = [np.zeros((len(records), classes), dtype=int) for _ in range(5)]
    actual, predicted, hits, small, small_hits = arrays
    for i, (row, error) in enumerate(zip(records, errors, strict=True)):
        targets = np.array(row["target_classes"], dtype=int)
        keep = np.asarray(row["scores"]) >= threshold
        predictions = np.asarray(row["pred_classes"], dtype=int)[keep]
        matched = np.ones(len(targets), dtype=bool)
        matched[error["missed"]] = False
        boxes = np.asarray(row["target_boxes"]).reshape(-1, 4)
        is_small = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(1) < 32**2
        for dest, values in zip(arrays, (targets, predictions, targets[matched], targets[is_small],
                                         targets[matched & is_small]), strict=True):
            dest[i] = np.bincount(values, minlength=classes)
    groups = joined_groups(aligned)
    group_count = len(np.unique(groups))
    return {"method": "Whole connected-group percentile bootstrap of fixed-confidence metrics",
            "groups": group_count, "replicates": BOOTSTRAPS, "rng_seed": SEED + 1,
            "grouping_fields": ["group_id", "source_group_id", "physical_board_group_id",
                                "exact_group_id", "image_sha256"],
            "samples_with_explicit_physical_board_group": sum(bool(r["physical_board_group_id"]) for r in aligned),
            "ci95": intervals(bootstrap({"test": contribution(*arrays)}, groups)["test"]),
            "limitations": "Conditional on observed groups and locked model. AP intervals were not computed. "
                           "Physical-board independence remains incompletely established."}


def representative_predictions(folder, records, aligned, errors, names, confidence):
    from PIL import Image, ImageDraw

    ordered = sorted(range(len(records)), key=lambda i: (
        len(records[i]["target_classes"]), aligned[i]["sample_id"]))
    examples = []
    for quantile in (.25, .50, .75):
        i = ordered[round(quantile * (len(ordered) - 1))]
        row = records[i]
        with Image.open(row["image"]) as source:
            image = source.convert("RGB")
        draw = ImageDraw.Draw(image)
        kept = np.flatnonzero(np.asarray(row["scores"]) >= confidence)
        false = set(errors[i]["false"])
        for j, p in enumerate(kept):
            color = "#FF5678" if j in false else "#00C9FF"
            box = row["pred_boxes"][p]
            draw.rectangle(box, outline=color, width=2)
            draw.text(box[:2], names[row["pred_classes"][p]], fill=color, stroke_width=2, stroke_fill="black")
        filename = f"prediction_support_p{int(quantile * 100)}.png"
        image.save(folder / filename)
        examples.append({"file": filename, "sample_id": aligned[i]["sample_id"], "annotated": len(row["target_classes"]),
                         "predicted": len(kept), "category": "annotation_support_quantile"})
    return examples


def main():
    start = perf_counter()
    config = read_final_config()
    print("Checking the frozen inventory and sealed test cache", flush=True)
    data, aligned, hashes, identity = verified_cache(config)
    records = data["records"]
    names = list(config["classes"].values())
    confidence = config["confidence"]
    print(f"Cache verified in {perf_counter() - start:.1f}s. Scoring 496 cached records.", flush=True)
    # Keep the prior evaluator's definitions and use one matching pass.
    op, per_class, errors, actual, predicted = operating_point(
        records, len(names), confidence, include_counts=True)
    op["true_positives"] = op["annotation_count"] - op["false_negatives"]
    op["aggregate_counting_bias"] = op["prediction_count"] - op["annotation_count"]
    op["aggregate_counting_bias_rate"] = op["aggregate_counting_bias"] / op["annotation_count"]
    native = data["native"]
    precision, recall = native["metrics/precision(B)"], native["metrics/recall(B)"]
    standard = {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall),
                "map50": native["metrics/mAP50(B)"], "map75": native["map75"],
                "map50_95": native["metrics/mAP50-95(B)"]}
    classes, counting = [], []
    for i, name in enumerate(names):
        counts = per_class[i]
        tp = counts["annotation_count"] - counts["false_negatives"]
        classes.append({"class_id": i, "class_name": name, **data["native_classes"][str(i)],
                        "support": counts["annotation_count"], "operating_tp": tp,
                        "operating_fp": counts["false_positives"], "operating_fn": counts["false_negatives"],
                        "operating_precision": tp / counts["prediction_count"] if counts["prediction_count"] else None,
                        "operating_recall": tp / counts["annotation_count"] if counts["annotation_count"] else None,
                        "counting_mae": counts["mae"]})
        counting.append({"class_name": name, **count_metrics(actual[:, i], predicted[:, i])})
    counting.append({"class_name": "All components", **count_metrics(actual.sum(1), predicted.sum(1))})
    _atomic_json(OUTPUT / "test_evaluation_metrics.json", {
        "standard": standard, "operating_point": op, "confidence": confidence, "matching_iou": .50,
        "images": len(records), "classes": names, "speed_ms_per_image": data["speed_ms_per_image"],
        "inference_pass_seconds": data["pass_elapsed_seconds"], "cache_reused": True})
    table(OUTPUT / "classwise_test_metrics.csv", classes)
    table(OUTPUT / "counting_metrics.csv", counting)
    _atomic_json(OUTPUT / "uncertainty_analysis.json", cluster_intervals(records, aligned, errors, len(names), confidence))
    print(f"Metrics and group intervals ready at {perf_counter() - start:.1f}s. Rendering figures.", flush=True)
    plot_results(OUTPUT / "figures", None, None, names, np.asarray(op["confusion_matrix_true_rows"]),
                 actual, predicted, [{"size": size, **metrics} for size, metrics in op["object_sizes"].items()],
                 classes, confidence=confidence, split="Test", pr_curves=data["pr_curves"])
    folder = OUTPUT / "prediction_examples"
    index = render_examples(folder, records, errors, names,
                            {r["image"]: a["sample_id"] for r, a in zip(records, aligned, strict=True)},
                            confidence=confidence)
    index.extend(representative_predictions(folder, records, aligned, errors, names, confidence))
    _atomic_json(folder / "index.json", index)
    _atomic_json(OUTPUT / "test_evaluation_receipt.json", {
        "status": "complete", "selection_receipt_sha256": file_hash(OUTPUT / "model_selection.json"),
        "test_start_receipt_sha256": file_hash(OUTPUT / "test_inference_started.json"),
        "configuration": config["evaluation"], "identity": identity, "frozen_manifest_sha256": hashes,
        "annotations": 17331, "classes": len(names), "prediction_cache_sha256": file_hash(OUTPUT / "test_predictions.json.gz"),
        "metrics_sha256": file_hash(OUTPUT / "test_evaluation_metrics.json"),
        "protocol_evidence": "Recovered matching selection, test-start and cache identities with local timestamp ordering.",
        "prediction_cache_reused": True, "new_inference_run": False,
        "physical_board_independence": "incompletely established"})
    print(f"Offline test finalization complete in {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

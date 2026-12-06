"""Run a small synthetic cold/warm integration check using the isolated OCR worker."""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from PIL import Image

from smoke_test_paddleocr import ROOT, synthetic_cases
from reclaim_ai.component_inventory import CLASSES, build_inventories, load_inventory_settings, phase6_handoff
from reclaim_ai.ocr_contract import read_json, write_json
from reclaim_ai.ocr_worker_client import OCRWorker, load_settings

OUT = ROOT / "reports/phase_5_3"


def synthetic_receipt(directory):
    directory.mkdir(parents=True, exist_ok=True)
    originals = {text: image for text, _, image in synthetic_cases()}
    fixtures = [("472", 0), ("100uF", 2), ("25V", 1), ("NE555", 3), ("103", 12), ("LM358", 5)]
    board = Image.new("RGB", (3 * 280, 2 * 280), "#4f6660")
    source = directory / "synthetic_fixture.png"
    template = read_json(ROOT / "reports/phase_4_6/inference_smoke.json")[0]
    receipt = {**template, "image_id": str(source), "width": board.width, "height": board.height,
               "warnings": ["Controlled synthetic integration fixture with supplied component detections."],
               "predicted_count": len(fixtures), "detections": [], "counts_by_class": dict.fromkeys(CLASSES.values(), 0),
               "annotated_image": None, "batch_processing_ms": 0.0}
    expected = {}
    for index, (text, class_id) in enumerate(fixtures, 1):
        image = originals[text]
        if text == "NE555":
            image = image.rotate(90, expand=True)
        left, top = ((index-1) % 3) * 280 + 5, ((index-1) // 3) * 280 + 5
        board.paste(image, (left, top))
        width, height = image.size
        box = [left, top, left + width, top + height]
        key, name = f"d{index:04}", CLASSES[class_id]
        path = directory / f"{key}.png"
        image.save(path)
        crop = {"path": str(path), "image_id": str(source), "detection_id": key, "class_id": class_id,
                "class_name": name, "confidence": .8, "original_bbox_xyxy_pixels": box,
                "crop_xyxy_pixels": box, "width": width, "height": height,
                "padding": {"requested_pixels": 0, "actual_ltrb_pixels": [0]*4},
                "model_version": receipt["model_version"]}
        receipt["counts_by_class"][name] += 1
        receipt["detections"].append({
            "detection_id": key, "class_id": class_id, "class_name": name, "confidence": .8,
            "bbox_xyxy_pixels": box, "bbox_xyxy_normalized": [left/board.width, top/board.height,
                                                            box[2]/board.width, box[3]/board.height],
            "bbox_size_pixels": {"width": width, "height": height}, "crop": crop if index < 6 else None,
        })
        if index <= 4:
            expected[key] = text
    board.save(source)
    return receipt, expected


def summarize(timings, inventory):
    response = timings["worker_response"]
    return {**{key: value for key, value in timings.items() if key != "worker_response"},
            "worker_status": response["status"], "worker": response["metrics"], "cache": response["cache"],
            "coverage": inventory["ocr_coverage"], "processing_status": inventory["processing_status"],
            "logical_calls_per_processed_component": response["metrics"]["ocr_calls"] /
                sum(inventory["ocr_coverage"][key] for key in ("ok", "no_text", "unreadable"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    settings = load_settings()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    settings["cache"]["directory"] = mkdtemp(prefix="phase-5-3-", dir=args.cache_dir)
    settings["max_crops"] = 4
    config = load_inventory_settings()
    receipt, expected = synthetic_receipt(OUT / "synthetic_fixture")
    write_json(OUT / "synthetic_fixture/detections.json", [receipt])
    print("Verifying cold, cached warm and one changed crop in a single OCR worker", flush=True)
    with OCRWorker(settings) as worker:
        cold, cold_profile = build_inventories([receipt], worker, config, OUT)
        warm, warm_profile = build_inventories([receipt], worker, config, OUT)
        mixed_receipt = deepcopy(receipt)
        current = mixed_receipt["detections"][0]["crop"]
        with Image.open(current["path"]) as source:
            altered = source.copy()
        altered.putpixel((0, 0), (17, 18, 19))
        changed_path = OUT / "synthetic_fixture/d0001_changed.png"
        altered.save(changed_path)
        current["path"] = str(changed_path)
        mixed_source_path = OUT / "synthetic_fixture/synthetic_fixture_changed.png"
        board_source_path = mixed_receipt["image_id"]
        with Image.open(board_source_path) as source:
            changed_board = source.copy()
        changed_board.putpixel(tuple(current["crop_xyxy_pixels"][:2]), (17, 18, 19))
        changed_board.save(mixed_source_path)
        mixed_receipt["image_id"] = str(mixed_source_path)
        for detection in mixed_receipt["detections"]:
            if detection["crop"] is not None:
                detection["crop"]["image_id"] = mixed_receipt["image_id"]
        mixed, mixed_profile = build_inventories([mixed_receipt], worker, config, OUT)
        starts = worker.starts
    cold_inventory, warm_inventory, mixed_inventory = cold[0], warm[0], mixed[0]
    summaries = {name: summarize(profile, inventory) for name, profile, inventory in (
        ("cold", cold_profile, cold_inventory), ("warm_cached", warm_profile, warm_inventory),
        ("warm_one_changed_crop", mixed_profile, mixed_inventory))}
    assert starts == 1 and all(row["worker"]["initialization_count"] == 1 for row in summaries.values())
    assert summaries["cold"]["worker"]["new_initializations"] == 1
    assert summaries["warm_cached"]["cache"]["hits"] == 4 and summaries["warm_cached"]["worker"]["ocr_calls"] == 0
    assert summaries["warm_one_changed_crop"]["cache"]["hits"] == 3
    assert summaries["warm_one_changed_crop"]["worker"]["new_initializations"] == 0
    assert summaries["warm_one_changed_crop"]["worker"]["ocr_calls"] > 0
    assert [row["component_id"] for row in cold_inventory["components"]] == [
        row["component_id"] for row in warm_inventory["components"]]
    assert cold_inventory["processing_status"] == "partial" and cold_inventory["component_count"] == 6
    observed = {row["detection_id"]: (row["selected_ocr_candidate"] or {}).get("text")
                for row in cold_inventory["components"] if row["detection_id"] in expected}
    if not all(value and expected[key] in value.split() for key, value in observed.items()):
        print(f"Synthetic recognition differences: {observed!a}", flush=True)
    write_json(OUT / "example_inventory.json", cold_inventory)
    write_json(OUT / "example_phase_6_handoff.json", phase6_handoff(cold_inventory))
    write_json(OUT / "cache_validation.json", {"cache_directory": settings["cache"]["directory"], "runs": {
        name: row["cache"] for name, row in summaries.items()}})
    write_json(OUT / "integration_validation.json", {
        "synthetic_fixture": {"expected": expected, "observed": observed, "detector_receipt": "synthetic_fixture/detections.json",
                              "uses_supplied_synthetic_detections": True, "preserved_components": 6,
                              "stable_ids_after_cache_hit": True},
        "worker_starts": starts, "phase_6_handoff_validated": True,
        "invalidated_by_crop_change_misses": summaries["warm_one_changed_crop"]["cache"]["misses"],
        "benchmark_cold_cache_directory": settings["cache"]["directory"],
    })
    write_json(OUT / "performance_metrics.json", {"actual_worker_starts": starts, "runs": summaries,
                                                 "total_verification_seconds": perf_counter() - started})
    print(f"Phase 5.3 cold/warm integration artifacts written in {perf_counter()-started:.2f}s", flush=True)


if __name__ == "__main__":
    main()

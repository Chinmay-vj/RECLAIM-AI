"""Focused tests for the locked detector and OCR crop contract."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from reclaim_ai.component_detection import (
    ComponentDetector, FINAL_CONFIGURATION, FINAL_DIRECTORY, ROOT, crop_box, letterbox,
    read_final_config, read_image, restore_boxes,
)
from reclaim_ai.scientific_discovery.downloader import file_hash

REPORT = ROOT / "reports/phase_4_6"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_selection_and_evaluation_integrity():
    config = read_final_config()
    selection = read(REPORT / "model_selection.json")
    receipt = read(REPORT / "test_evaluation_receipt.json")
    assert len(config["classes"]) == 13
    assert config["classes"][2] == "Electrolytic Capacitor"
    assert config["classes"][10] == "Switch/Button"
    assert selection["checkpoint_sha256"] == file_hash(ROOT / config["checkpoint"])
    assert selection["configuration_sha256"] == file_hash(FINAL_CONFIGURATION)
    assert receipt["identity"] == read(REPORT / "test_inference_started.json")
    assert receipt["selection_receipt_sha256"] == file_hash(REPORT / "model_selection.json")
    assert receipt["metrics_sha256"] == file_hash(REPORT / "test_evaluation_metrics.json")
    assert receipt["prediction_cache_sha256"] == file_hash(REPORT / "test_predictions.json.gz")
    assert receipt["annotations"] == 17331
    metrics = read(REPORT / "test_evaluation_metrics.json")["operating_point"]
    assert metrics["true_positives"] + metrics["false_negatives"] == receipt["annotations"]
    assert metrics["true_positives"] + metrics["false_positives"] == metrics["prediction_count"]


def test_projection_clipping_and_crops(tmp_path):
    image = Image.new("RGB", (80, 40))
    batch, transform = letterbox(image)
    assert batch.shape == (3, 640, 640)
    assert np.allclose(restore_boxes([[-5, 152, 80, 200]], transform, image.size), [[0, 0, 10, 5]])
    edges, padding = crop_box([0, 0, 10, 5], image.size, 4)
    assert edges == [0, 0, 14, 9]
    assert padding["actual_ltrb_pixels"] == [0, 0, 4, 4]
    detector = ComponentDetector.__new__(ComponentDetector)
    detector.config = read_final_config()
    detector.backend, detector.device = "pytorch", torch.device("cpu")
    boxes = np.array([[-5, 152, 80, 200, .75, 3], [0, 0, 4, 4, .85, 3]])
    result = detector.format_result(image, "synthetic", transform, boxes, 1.0,
                                    destination=tmp_path, annotate=True, crops=True, padding=4)
    assert result["predicted_count"] == result["counts_by_class"]["IC"] == 1
    detection = result["detections"][0]
    assert detection["bbox_xyxy_normalized"] == [0, 0, .125, .125]
    crop = detection["crop"]
    assert crop["image_id"] == result["image_id"]
    assert crop["detection_id"] == detection["detection_id"]
    assert crop["original_bbox_xyxy_pixels"] == detection["bbox_xyxy_pixels"]
    with Image.open(crop["path"]) as file:
        assert file.size == (crop["width"], crop["height"]) == (14, 9)
    assert Path(result["annotated_image"]).is_file()
    schema = read(REPORT / "inference_output_schema.json")
    assert set(schema["required"]) == result.keys()
    assert set(schema["$defs"]["detection"]["required"]) == detection.keys()
    assert set(schema["$defs"]["component_crop"]["required"]) == crop.keys()
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    empty = detector.format_result(image, "empty", transform, np.empty((0, 6)), 1.0)
    assert empty["detections"] == []
    assert not any(empty["counts_by_class"].values())


def test_invalid_inputs(tmp_path):
    path = tmp_path / "bad.png"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Unable to decode"):
        read_image(path)
    with pytest.raises(ValueError, match="positive"):
        read_image(Image.new("RGB", (0, 5)))
    config = tmp_path / "wrong.yaml"
    config.write_text(FINAL_CONFIGURATION.read_text().replace("confidence: 0.31", "confidence: 0.5"))
    with pytest.raises(ValueError, match="locked"):
        read_final_config(config)
    with pytest.raises(ValueError, match="Unsupported device"):
        ComponentDetector(device="different")


def test_verified_runtime_smoke():
    import onnx

    torch.set_num_threads(2)
    export = read(FINAL_DIRECTORY / "export_metadata.json")
    model = FINAL_DIRECTORY / "detector.onnx"
    assert file_hash(model) == export["onnx_sha256"]
    assert export == read(REPORT / "export_validation.json")
    onnx.checker.check_model(str(model))
    path = Path(read(REPORT / "inference_smoke.json")[0]["image_id"])
    assert path.parent.name == "val"
    backends = [("pytorch", "cpu"), ("onnx", "cpu")]
    if torch.cuda.is_available():
        backends.append(("pytorch", "cuda"))
    else:
        pytest.fail("CUDA is required for this workspace's detector acceptance test")
    results = []
    for backend, device in backends:
        detector = ComponentDetector(backend=backend, device=device)
        actual, synthetic = detector.predict_batch([path, Image.new("RGB", (80, 40))])
        assert synthetic["width"] == 80 and synthetic["height"] == 40
        assert actual["predicted_count"] == sum(actual["counts_by_class"].values()) > 0
        assert actual["device"].startswith(device)
        results.append(actual)
    for actual in results[1:]:
        expected = results[0]
        assert actual["counts_by_class"] == expected["counts_by_class"]
        for a, b in zip(actual["detections"], expected["detections"], strict=True):
            assert a["class_id"] == b["class_id"]
            assert a["confidence"] == pytest.approx(b["confidence"], abs=.0005)
            assert a["bbox_xyxy_pixels"] == pytest.approx(b["bbox_xyxy_pixels"], abs=.1)

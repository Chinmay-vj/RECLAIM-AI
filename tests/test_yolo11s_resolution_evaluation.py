"""Focused validation of the controlled 640 and 960 px comparison."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reclaim_ai.yolo11s_resolution_evaluation import aligned_records, operating_point

ROOT = Path(__file__).resolve().parents[1] / "reports/phase_4_5_3"


def record(box, coordinate=None):
    return {"image":"val/image.jpg","shape":[1024,1024], "target_classes":[0],
            "target_boxes":[box], "pred_boxes":[box if coordinate is None else coordinate],
            "pred_classes":[0], "scores":[.9]}


def test_common_native_coordinates_and_divergence_rejection():
    baseline = record([0,0,20,20])
    candidate = record([0,0,21,20])
    result, maximum = aligned_records({"records":[baseline]}, {"records":[candidate]}, [baseline["image"]])
    assert maximum == 1
    assert result[1][0]["target_boxes"] == baseline["target_boxes"]
    with pytest.raises(ValueError, match="diverged"):
        aligned_records({"records":[baseline]}, {"records":[record([0,0,23,20])]}, [baseline["image"]])


def test_duplicate_prediction_is_false_positive_and_count_error():
    row = record([0,0,20,20])
    for key in ("pred_boxes", "pred_classes", "scores"):
        row[key] += row[key]
    result, classes, examples = operating_point([row], 1, .25)
    assert result["false_positives"] == result["duplicate_false_positives"] == 1
    assert result["mae"] == classes[0]["mae"] == 1
    assert len(examples[0]["duplicate"]) == 1


def test_saved_receipts_match_original_assessment_and_figures():
    a = json.loads((ROOT/"assessment_metrics.json").read_text())
    b = json.loads((ROOT.parent/"phase_4_5_1/assessment_metrics.json").read_text())
    assert a["n_tiles"] == 199 and a["n_groups"] == 24
    for name, earlier in (("A_640_default","baseline"),("B_640_calibrated","balanced")):
        for metric in ("counting_mae","counting_rmse","precision","recall","small_object_recall"):
            assert a["operating_points"][name][metric] == pytest.approx(b["operating_points"][earlier]["metrics"][metric])
    full = json.loads((ROOT/"evaluation_metrics.json").read_text())
    for model in ("640","960"):
        m = full["full_validation_at_0.25"][model]
        assert np.array(m["confusion_matrix_true_rows"])[:-1].sum() == 17445
    images = list((ROOT/"figures").glob("*.png"))
    assert len(images) == 4
    for image in images:
        with Image.open(image) as frame:
            frame.verify()

"""Focused tests for the frozen OCR evaluation and annotation contract."""

from copy import deepcopy
import pytest

from reclaim_ai.ocr_contract import write_json
from reclaim_ai.ocr_evaluation import (
    confidence_diagnostics, file_sha, load_references, normalize, score, summarize, verify_release_files,
)


def test_normalization_preserves_case_and_no_character_replacement():
    assert normalize("  cafe\u0301   25V ") == "café 25V"
    assert normalize("1O3 I S B") != normalize("103 1 5 8")
    assert normalize("25v") != normalize("25V")


def reference(text="472", legibility="readable", partition="calibration", group="g1"):
    return {"reference": text, "legibility": legibility, "partition": partition,
            "group_id": group, "class_name": "Resistor", "orientation_ccw": 90, "crop_id": group}


def prediction(text="472", confidence=.9, *, ambiguous=False, alternatives=(), error=False):
    return {"text": text, "confidence": confidence, "ambiguous": ambiguous,
            "alternatives": alternatives, "worker_error": error}


def test_raw_normalized_and_alternative_metrics_keep_denominators():
    pairs = [(reference(), prediction(" 472 ")),
             (reference("472", group="g2"), prediction("A22", ambiguous=True, alternatives=["472"])),
             (reference("103", group="g3"), prediction("", None, error=True))]
    results = summarize(pairs)
    assert results["raw"]["exact_match"]["value"] == 0
    assert results["normalized"]["exact_match"]["value"] == pytest.approx(1/3)
    assert results["normalized"]["character_error_rate"] == {"numerator": 5, "denominator": 9, "value": 5/9}
    assert results["normalized"]["alternative_only_recovery"]["value"] == pytest.approx(1/3)
    assert results["normalized"]["accuracy_among_accepted_readable"]["value"] == 1
    assert results["abstention"]["numerator"] == 2
    assert results["worker_errors"] == 1


def test_negative_and_excluded_references_are_distinct():
    pairs = [(reference("", "no_visible_text"), prediction("A22", .95, ambiguous=True)),
             (reference("", "unreadable"), prediction("A22", .95)),
             (reference("4", "partial"), prediction("4"))]
    results = summarize(pairs)
    assert results["blank_false_recognition"]["value"] == 1
    assert results["unreadable_false_acceptance"]["value"] == 1
    assert results["raw"]["exact_match"]["value"] is None
    assert results["reference_exclusions"] == {"partial": 1}


def test_original_orientation_and_rotation_are_scored_from_same_observation():
    original = {"candidate_id": "original:0", "text": "EgA", "mean_confidence": .4}
    selected = {"candidate_id": "original:270", "text": "25V", "mean_confidence": .9}
    observed = {"status": "ok", "observation": {"selected": selected, "candidates": [original, selected]}}
    result, confidence = score([reference("25V", partition="held_out_assessment")], {"g1": observed})
    assert result["original_orientation"]["held_out_assessment"]["overall"]["raw"]["exact_match"]["value"] == 0
    assert result["rotation_only"]["held_out_assessment"]["overall"]["raw"]["exact_match"]["value"] == 1
    assert confidence["readable"] == 0 and confidence["threshold_sweep"] == []


def test_threshold_diagnostics_use_calibration_and_do_not_choose_a_threshold():
    data = [(reference(group=f"g{i % 12}"), prediction() if i < 21 else prediction("A22", .6))
            for i in range(24)]
    data.extend((reference("", status), prediction("", None))
                for status in ("no_visible_text", "unreadable") for _ in range(3))
    data.extend((reference(partition="held_out_assessment"), prediction("788", .99)) for _ in range(15))
    result = confidence_diagnostics(data)
    assert result["status"] == "calibration_diagnostics_available"
    assert result["incorrect_scored_readings"] == 3
    assert result["threshold_sweep"][0]["incorrect_accepted"] == 3
    assert result["threshold_sweep"][-1]["correct_rejected"] == 21
    assert result["selected_threshold"] is None and not result["production_configuration_changed"]


def test_annotations_must_match_packet_and_verified_reference(tmp_path):
    manifest = tmp_path / "manifest.json"
    sample = {"crop_id": "x", "source_id": "s", "class_name": "Resistor"}
    write_json(manifest, {"dataset_id": "packet", "samples": [sample]})
    record = {**sample, "review_status": "verified", "reviewer": "reviewer", "annotator": "annotator",
              "orientation_ccw": 0, "legibility": "readable", "transcription": "472",
              "text_regions": [{"order": 0, "text": "472"}]}
    exported = {"schema_version": 1, "dataset_id": "packet", "manifest_sha256": file_sha(manifest),
                "annotations": [record]}
    file = tmp_path / "references.json"
    write_json(file, exported)
    results, excluded = load_references(file, manifest)
    assert results[0]["reference"] == "472" and results[0]["independent_second_reviewer"]
    assert excluded == {"not_submitted": 0}
    broken = deepcopy(exported)
    broken["annotations"][0]["reviewer"] = ""
    write_json(file, broken)
    with pytest.raises(ValueError, match="reviewer IDs"):
        load_references(file, manifest)
    broken["annotations"][0]["review_status"] = "draft"
    write_json(file, broken)
    assert load_references(file, manifest) == ([], {"draft": 1, "not_submitted": 0})
    exported["manifest_sha256"] = "wrong"
    write_json(file, exported)
    with pytest.raises(ValueError, match="frozen crop packet"):
        load_references(file, manifest)


def test_configuration_lock_detects_changed_bytes(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("mode: rotation")
    frozen = {"locked_file_sha256": {"config.yaml": file_sha(path)}}
    verify_release_files(tmp_path, frozen)
    path.write_text("mode: adaptive")
    with pytest.raises(ValueError, match="Release input changed"):
        verify_release_files(tmp_path, frozen)

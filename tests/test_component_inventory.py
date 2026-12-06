"""Deterministic marking, inventory, cache and isolated process contract checks."""

from copy import deepcopy
import sys

from PIL import Image
import pytest
import yaml

from reclaim_ai.component_inventory import (
    CLASSES, build_inventories, load_inventory_settings, phase6_handoff, validate_inventory,
)
from reclaim_ai.component_markings import interpret_observation, interpret_text
from reclaim_ai.ocr_contract import CACHE_METRICS, REQUEST, ROOT, VERSION, error, validate, worker_failure
from reclaim_ai.ocr_pipeline import OCRPipeline
from reclaim_ai.ocr_worker_client import OCRWorker, load_settings


@pytest.mark.parametrize(("text", "ohms"), [("103", 10000), ("472", 4700), ("1002", 10000),
                                            ("4R7", 4.7), ("4.7", 4.7), ("000", 0), ("R47", .47)])
def test_resistance_codes(text, ohms):
    result = interpret_text(text, "Resistor")
    assert result["state"] == "parsed_candidate"
    assert [(row["value"], row["unit"]) for row in result["specifications"]] == [(ohms, "ohm")]
    assert not interpret_text(text, "Diode")["specifications"]


def test_capacitor_frequency_and_class_context():
    parsed = interpret_text("100µF 25V", "Electrolytic Capacitor")
    assert {(row["value"], row["unit"]) for row in parsed["specifications"]} == {(100, "uF"), (25, "V")}
    assert not interpret_text("104", "Capacitor")["specifications"]
    assert interpret_text("104", "Capacitor", ceramic_numeric=True)["specifications"][0]["value"] == 100000
    assert not interpret_text("104 105", "Capacitor", ceramic_numeric=True)["specifications"]
    assert not interpret_text("104", "Electrolytic Capacitor", ceramic_numeric=True)["specifications"]
    assert interpret_text("16.000MHz", "Oscillator")["specifications"][0]["unit"] == "MHz"
    assert not interpret_text("16000", "Oscillator")["specifications"]
    assert not interpret_text("25V", "Connector")["specifications"]


def test_part_candidates_and_unsupported_markings_preserve_raw_text():
    parsed = interpret_text(" NE555   TI  2421 ", "IC")
    assert parsed["raw_text"] == " NE555   TI  2421 "
    assert parsed["candidate_part_numbers"] == ["NE555"]
    assert {row["token"] for row in parsed["unresolved_tokens"]} == {"TI", "2421"}
    assert interpret_text("01C", "Resistor")["state"] == "unsupported"
    assert not interpret_text("1O3 -103", "Resistor")["specifications"]
    assert interpret_text("", "IC")["state"] == "no_text"
    assert interpret_text("A7", "Transistor")["unresolved_tokens"][0]["kind"] == "possible_short_device_marking"
    assert interpret_text("1N4148", "Diode")["candidate_part_numbers"] == ["1N4148"]
    assert interpret_text("SOT-23", "Transistor")["unresolved_tokens"][0]["kind"] == "possible_package_marking_token"


def test_ambiguous_candidates_preserve_incompatible_values_and_alternatives():
    candidates = [{"candidate_id": str(i), "text": text, "rotation_ccw": i*90}
                  for i, text in enumerate(("472", "A22", "103"))]
    result = interpret_observation({"candidates": candidates, "ambiguous": True}, "Resistor")
    assert result["ambiguous"] and result["state"] == "ambiguous"
    assert [row["raw_text"] for row in result["readings"]] == ["472", "A22", "103"]
    assert {row["value"] for row in result["candidate_electrical_specifications"]} == {4700, 10000}
    assert result["identity_verification_status"] == "unverified"


@pytest.fixture
def settings(tmp_path):
    config = load_settings()
    config["device"] = "cpu"
    config["cache"]["directory"] = str(tmp_path / "cache")
    return config


class FakeBackend:
    def __init__(self, device):
        self.device = device

    def predict(self, _pixels):
        return [{"text": "472", "confidence": .95, "polygon_xy_pixels": [[0, 0], [2, 0], [2, 2], [0, 2]]}]


def pipeline(settings):
    return OCRPipeline(settings, backend_factory=FakeBackend, identity_factory=lambda s, p: {
        "mode": s["mode"], "device": s["device"], "preprocessing": p,
        "model_version": "fake-test-model", "models": {}})


def create_image(path, color="white"):
    Image.new("RGB", (16, 16), color).save(path)
    return path


def job(path, name, offset=(0, 0)):
    x, y = offset
    return {"id": name, "path": str(path), "crop_box": [x, y, x+16, y+16],
            "crop_size": [16, 16], "source_size": [100, 100]}


def request(*jobs):
    return {"schema_version": VERSION, "request_id": "focused", "jobs": list(jobs)}


def test_cache_reuse_remaps_offset_and_reuses_initialized_backend(settings, tmp_path):
    path = create_image(tmp_path / "same.png")
    service = pipeline(settings)
    try:
        cold = service.process(request(job(path, "a", (1, 2))))
        warm = service.process(request(job(path, "b", (5, 8))))
        assert cold["cache"]["misses"] == 1 and cold["metrics"]["initialization_count"] == 1
        assert warm["cache"]["hits"] == warm["cache"]["calls_avoided"] == 1
        assert warm["metrics"]["ocr_calls"] == warm["metrics"]["new_initializations"] == 0
        polygon = warm["results"][0]["observation"]["selected"]["regions"][0]["polygon_source_xy_pixels"]
        assert polygon[0] == [5, 8]
        storage = service.cache.connection.execute("SELECT payload FROM observations").fetchone()[0]
        assert b"polygon_source_xy_pixels" not in storage
        new_path = create_image(tmp_path / "uncached.png", "black")
        mixed = service.process(request(job(new_path, "c")))
        assert mixed["metrics"]["new_initializations"] == 0 and mixed["metrics"]["ocr_calls"] == 1
    finally:
        service.close()


def test_cache_invalidation_and_lru_eviction(settings, tmp_path):
    settings["cache"]["max_entries"] = 1
    path = create_image(tmp_path / "same.png")
    service = pipeline(settings)
    service.process(request(job(path, "a")))
    service.close()
    settings["mode"] = "adaptive"
    service = pipeline(settings)
    try:
        refreshed = service.process(request(job(path, "a")))
        assert refreshed["cache"]["invalidations"] == refreshed["cache"]["misses"] == 1
        next_image = create_image(tmp_path / "different.png", "black")
        evicted = service.process(request(job(next_image, "b")))
        assert evicted["cache"]["evictions"] == evicted["cache"]["entries"] == 1
        assert evicted["cache"]["payload_bytes"] <= settings["cache"]["max_bytes"]
    finally:
        service.close()


def test_component_worker_isolates_bad_crop_and_handles_empty(settings, tmp_path):
    class EmptyBackend(FakeBackend):
        def predict(self, _pixels):
            return []

    service = pipeline(settings)
    service.backend_factory = EmptyBackend
    try:
        valid = create_image(tmp_path / "valid.png")
        response = service.process(request(job(tmp_path / "missing.png", "a"), job(valid, "b")))
        assert response["status"] == "partial"
        assert [item["status"] for item in response["results"]] == ["error", "no_text"]
        assert response["results"][1]["observation"]["selected"] is None
    finally:
        service.close()


def detection_receipt(tmp_path):
    config = yaml.safe_load((ROOT / "configs/yolo11s_final.yaml").read_text())
    image = create_image(tmp_path / "source.png")
    box = [0, 0, 16, 16]
    receipt = {"image_id": str(image), "width": 16, "height": 16, "model_version": config["model_version"],
               "checkpoint_sha256": config["checkpoint_sha256"], "backend": "pytorch", "device": "cpu",
               "inference_configuration": {key: config[key] for key in ("imgsz", "confidence", "nms_iou",
                   "max_det", "preprocessing", "coordinates", "postprocessing")},
               "predicted_count": 4, "counts_by_class": dict.fromkeys(CLASSES.values(), 0), "detections": [],
               "batch_processing_ms": 0, "annotated_image": None, "warnings": []}
    for i, k in enumerate((0, 0, 12, 3)):
        name, key = CLASSES[k], f"d{i}"
        crop = {"path": str(image), "image_id": str(image), "detection_id": key, "class_id": k,
                "class_name": name, "confidence": .8, "original_bbox_xyxy_pixels": box, "crop_xyxy_pixels": box,
                "width": 16, "height": 16, "padding": {"requested_pixels": 0, "actual_ltrb_pixels": [0]*4},
                "model_version": config["model_version"]}
        receipt["detections"].append({"detection_id": key, "class_id": k, "class_name": name, "confidence": .8,
            "bbox_xyxy_pixels": box, "bbox_xyxy_normalized": [0, 0, 1, 1],
            "bbox_size_pixels": {"width": 16, "height": 16}, "crop": crop if i < 3 else None})
        receipt["counts_by_class"][name] += 1
    return receipt


class InlineWorker:
    def __init__(self, service, settings):
        self.settings = settings
        self.service = service

    def run(self, jobs):
        return self.service.process(request(*jobs))


def test_inventory_partial_counts_stable_ids_schema_and_handoff(settings, tmp_path):
    settings["max_crops"] = 1
    receipt = detection_receipt(tmp_path)
    service = pipeline(settings)
    worker = InlineWorker(service, settings)
    config = load_inventory_settings()
    try:
        first, _ = build_inventories([receipt], worker, config, tmp_path)
        second, _ = build_inventories([receipt], worker, config, tmp_path)
        inventory = first[0]
        assert inventory["inventory_id"] == second[0]["inventory_id"]
        assert inventory["component_count"] == sum(inventory["classwise_counts"].values()) == 4
        assert inventory["processing_status"] == "partial"
        assert [row["skipped_reason"] for row in inventory["components"]] == [
            None, "request_crop_budget", "provisional_class_policy", "crop_unavailable"]
        skipped = inventory["components"][-1]
        assert skipped["recognition_confidence"] is None and skipped["crop_dimensions"] is None
        assert skipped["candidate_electrical_specifications"] == []
        assert inventory["components"][0]["text_polygons"][0]["source"][0] == [0, 0]
        handoff = phase6_handoff(inventory)
        assert handoff["schema_version"] == 2
        assert handoff["source_image"] == inventory["source_image"]
        assert handoff["source_image_fingerprint"] == inventory["source_image_fingerprint"]
        assert handoff["detector_observation_count"] == sum(handoff["detector_counts_by_class"].values()) == 4
        assert handoff["evidence_layers"]["externally_verified_evidence"] is None
        assert "raw_marking_observations" in handoff["components"][-1]["missing_information"]
        assert handoff["retrieval_status"] == "pending_authoritative_verification"
        assert handoff["components"][0]["raw_marking_observations"][0]["text"] == "472"
        assert handoff["components"][0]["candidate_electrical_specifications"][0]["value"] == 4700
        broken = deepcopy(inventory)
        broken["component_count"] = 0
        with pytest.raises(ValueError, match="counts"):
            validate_inventory(broken)
        config["overrides"] = {"classes": {0: False, 12: True}}
        overridden, _ = build_inventories([receipt], worker, config, tmp_path)
        assert overridden[0]["components"][2]["ocr_status"] == "ok"
    finally:
        service.close()


def test_inventory_missing_worker_results_preserves_components(settings, tmp_path):
    class FailureWorker:
        def __init__(self):
            self.settings = settings

        def run(self, jobs):
            return worker_failure("broken", error("worker_timeout", "deadline"))

    inventories, _ = build_inventories([detection_receipt(tmp_path)], FailureWorker(),
                                      load_inventory_settings(), tmp_path)
    components = inventories[0]["components"]
    assert len(components) == 4
    assert components[0]["processing_errors"][0]["code"] == "worker_timeout"
    assert components[0]["ocr_status"] == "error" and components[0]["selected_ocr_candidate"] is None


def test_inventory_keeps_unreadable_components_and_unknowns(settings, tmp_path):
    class UnreadableBackend(FakeBackend):
        def predict(self, pixels):
            regions = super().predict(pixels)
            regions[0]["text"] = ""
            return regions

    service = pipeline(settings)
    service.backend_factory = UnreadableBackend
    try:
        rows, _ = build_inventories([detection_receipt(tmp_path)], InlineWorker(service, settings),
                                   load_inventory_settings(), tmp_path)
        inventory = rows[0]
        assert inventory["component_count"] == 4 and inventory["ocr_coverage"]["unreadable"] == 2
        component = inventory["components"][0]
        assert component["ocr_status"] == component["marking_interpretations"]["state"] == "unreadable"
        assert component["selected_ocr_candidate"] is None and component["recognition_confidence"] is None
        assert component["candidate_electrical_specifications"] == []
        assert phase6_handoff(inventory)["components"][0]["ocr_status"] == "unreadable"
    finally:
        service.close()


def test_cross_process_message_round_trip_and_reuse(settings):
    mock = f"""
import json,sys
for line in sys.stdin:
    request=json.loads(line)
    print(json.dumps(dict(schema_version=1, request_id=request['request_id'], status='ok',
         results=[], error=None, execution={{}}, cache={dict.fromkeys(CACHE_METRICS["required"], 0)!r},
         metrics=dict(initialization_count=0,new_initializations=0,initialization_seconds=0,
                      processing_seconds=0,ocr_calls=0,peak_paddle_gpu_bytes=None))), flush=True)
"""
    with OCRWorker(settings, command=[sys.executable, "-u", "-c", mock]) as worker:
        first, second = worker.run([]), worker.run([])
        assert first["status"] == second["status"] == "ok"
        assert first["request_id"] != second["request_id"]
        assert worker.starts == 1
    assert worker.process is None


@pytest.mark.parametrize(("mock", "code"), [
    ("import sys,time; sys.stdin.readline(); time.sleep(8)", "worker_timeout"),
    ("import sys; sys.stdin.readline(); print('bad', flush=True)", "worker_protocol_error"),
])
def test_worker_timeout_and_invalid_output_fail_closed(settings, mock, code):
    settings["timeout_seconds"] = 1
    with OCRWorker(settings, command=[sys.executable, "-u", "-c", mock]) as worker:
        assert worker.run([])["error"]["code"] == code
        assert worker.process is None


def test_invalid_worker_request_schema_rejects_wrong_version():
    with pytest.raises(ValueError):
        validate({"schema_version": True, "request_id": "bad", "jobs": []}, REQUEST)


@pytest.mark.parametrize("enabled", [False, True])
def test_cpu_fallback_requires_explicit_opt_in(settings, monkeypatch, enabled):
    settings["device"] = "gpu:0"
    settings["cpu_fallback"] = enabled
    attempts, closed = [], []
    worker = OCRWorker(settings)

    def provide_reply(req):
        attempts.append(worker.settings["device"])
        if worker.settings["device"] == "gpu:0":
            return worker_failure(req["request_id"], error("initialization_error", "CUDA unavailable"))
        return {"error": None, "execution": {"device": "cpu"}}

    monkeypatch.setattr(worker, "_request", provide_reply)
    monkeypatch.setattr(worker, "close", lambda **kwargs: closed.append(kwargs))
    result = worker.run([])
    if enabled:
        assert attempts == ["gpu:0", "cpu"] and closed == [{"force": True}]
        assert result["execution"]["fallback_from"] == "gpu:0"
        assert worker.run([])["execution"]["fallback_from"] == "gpu:0"
    else:
        assert attempts == ["gpu:0"] and not closed
        assert result["error"]["code"] == "initialization_error"

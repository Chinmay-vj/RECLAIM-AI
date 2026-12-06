"""Join Phase 4 detections to isolated OCR evidence and unverified marking candidates."""

from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter

import yaml

from .component_markings import RULES_VERSION, interpret_observation
from .ocr_contract import (
    ROOT, VERSION, BOOL, BOX, COUNT, ERROR, HASH, NUMBER, OBJECT, POLYGON, PROBABILITY, SIZE, STATUS, STRING,
    CANDIDATE, OBSERVATION, array, canonical, nullable, obj, read_json, schema, validate,
)

CONFIG = ROOT / "configs/component_inventory.yaml"
DETECTION_SCHEMA = ROOT / "reports/phase_4_6/inference_output_schema.json"
CLASSES = yaml.safe_load((ROOT / "configs/taxonomies.yaml").read_text(encoding="utf-8"))["detection_classes"]
COUNTS = obj(**dict.fromkeys(CLASSES.values(), COUNT))
COVERAGE = obj(total=COUNT, ok=COUNT, no_text=COUNT, unreadable=COUNT, skipped=COUNT, error=COUNT,
               ambiguous=COUNT, cache_hits=COUNT)
PART = obj(value=STRING, evidence_candidate_ids=array(STRING),
           verification_status={"const": "unverified_candidate"})
SPEC_FIELDS = {"quantity": STRING, "value": NUMBER,
               "unit": {"enum": ["ohm", "pF", "nF", "uF", "mF", "F", "V", "Hz", "kHz", "MHz", "GHz"]},
               "marking": STRING, "rule": STRING, "verification_status": {"const": "unverified_candidate"}}
SPEC = obj(**SPEC_FIELDS, evidence_candidate_ids=array(STRING))
INTERPRETATION_STATES = {"enum": ["no_text", "raw_text_only", "parsed_candidate", "unsupported",
                                 "ambiguous", "unreadable", "skipped", "error"]}
READING = obj(candidate_id=STRING, rotation_ccw={"enum": [0, 90, 180, 270]}, raw_text=STRING,
              normalized_text=STRING, normalization={"const": "whitespace_only"}, tokens=array(STRING),
              state=INTERPRETATION_STATES, syntax_valid=BOOL, candidate_part_numbers=array(STRING),
              specifications=array(obj(**SPEC_FIELDS)), unresolved_tokens=array(obj(token=STRING, kind=STRING)))
MARKINGS = obj(state=INTERPRETATION_STATES, readings=array(READING), candidate_part_numbers=array(PART),
               candidate_electrical_specifications=array(SPEC), ambiguous=BOOL,
               identity_verification_status={"const": "unverified"})
PHASE6_COMPONENT_V1 = obj(
    component_id=STRING, detected_component_class=STRING,
    raw_marking_observations=array(obj(candidate_id=STRING, text=STRING, rotation_ccw={"enum": [0, 90, 180, 270]})),
    candidate_part_numbers=array(PART), alternative_interpretations=array(READING),
    candidate_electrical_specifications=array(SPEC), evidence_provenance=array(OBJECT),
    ambiguous=BOOL, identity_verification_status={"const": "unverified"},
    suggested_retrieval_queries=array(STRING),
)
PHASE6_SCHEMA_V1 = schema("RECLAIM-AI Phase 6 retrieval handoff v1", obj(
    schema_version={"const": VERSION}, inventory_id=STRING, components=array(PHASE6_COMPONENT_V1),
    retrieval_status={"const": "pending_authoritative_verification"}))
SOURCE_IMAGE = obj(image_id=STRING, width=SIZE, height=SIZE)
PHASE6_VERSION = 2
PHASE6_COMPONENT = obj(**PHASE6_COMPONENT_V1["properties"], ocr_status=STATUS,
                       interpretation_state=INTERPRETATION_STATES, missing_information=array(STRING))
PHASE6_SCHEMA = schema("RECLAIM-AI Phase 6 retrieval handoff v2", obj(
    schema_version={"type": "integer", "const": PHASE6_VERSION}, inventory_id=STRING,
    source_image=SOURCE_IMAGE, source_image_fingerprint=nullable(HASH), detector_observation_count=COUNT,
    detector_counts_by_class=COUNTS, processing_status={"enum": ["complete", "partial"]},
    evidence_layers=obj(direct_observations={"const": "detector_and_ocr"},
                        interpretations={"const": "deterministic_candidates"},
                        component_identity={"const": "unverified"},
                        externally_verified_evidence={"const": None}),
    components=array(PHASE6_COMPONENT), retrieval_status={"const": "pending_authoritative_verification"}))
COMPONENT = obj(
    component_id=STRING, detection_id=STRING, detection_class_id={"type": "integer", "minimum": 0, "maximum": 12},
    detection_class_name={"enum": list(CLASSES.values())}, detection_confidence=PROBABILITY,
    source_bounding_box=BOX, crop_reference=nullable(OBJECT), crop_dimensions=nullable(array(SIZE, 2)),
    ocr_status=STATUS, skipped_reason=nullable(STRING), raw_ocr_observations=nullable(OBSERVATION),
    selected_ocr_candidate=nullable(CANDIDATE), alternative_ocr_candidates=array(CANDIDATE),
    recognition_confidence=nullable(PROBABILITY), orientation=nullable(OBJECT),
    text_polygons=array(obj(preprocessed=POLYGON, crop=POLYGON, source=nullable(POLYGON))),
    marking_interpretations=MARKINGS, candidate_part_numbers=array(PART),
    candidate_electrical_specifications=array(SPEC), ambiguity_status={"enum": ["ambiguous", "unambiguous", "not_assessed"]},
    identity_verification_status={"const": "unverified"}, evidence_references=array(OBJECT),
    processing_errors=array(ERROR), cache_hit=BOOL, ocr_calls=COUNT, ocr_processing_seconds=NUMBER,
)
INVENTORY_SCHEMA = schema("RECLAIM-AI component inventory v1", obj(
    schema_version={"const": VERSION}, inventory_id=STRING,
    source_image=SOURCE_IMAGE, source_image_fingerprint=nullable(HASH),
    detection_model_version=STRING, ocr_model_versions=nullable(OBJECT), processing_configuration=OBJECT,
    processing_status={"enum": ["complete", "partial"]}, component_count=COUNT, classwise_counts=COUNTS,
    ocr_coverage=COVERAGE, components=array(COMPONENT), warnings=array(STRING), provenance=OBJECT,
))


def load_inventory_settings(path=CONFIG):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg["schema_version"] != VERSION or type(cfg["default_eligible"]) is not bool:
        raise ValueError("Invalid inventory configuration")
    if not set(cfg["eligible_class_ids"]).issubset(CLASSES):
        raise ValueError("Unknown eligible component class")
    overrides = cfg["overrides"]
    allowed = ("classes", "detections", "components")
    if set(overrides) - set(allowed):
        raise ValueError("Unknown eligibility override scope")
    if any(type(value) is not bool for scope in overrides.values() for value in scope.values()):
        raise ValueError("Eligibility overrides must be Boolean")
    if any(str(key) not in {str(class_id) for class_id in CLASSES} for key in overrides.get("classes", {})):
        raise ValueError("Unknown class override")
    for identity in cfg["ceramic_code_component_ids"]:
        if not isinstance(identity, str) or not identity.startswith("component-"):
            raise ValueError("Ceramic marking overrides must identify individual stable components")
    for key, lower, upper in (("max_detection_json_bytes", 4096, 67108864),
                              ("detector_timeout_seconds", 1, 3600), ("crop_padding", 0, 128)):
        if type(cfg[key]) is not int or not lower <= cfg[key] <= upper:
            raise ValueError(f"Invalid inventory setting {key}")
    return cfg


def eligibility(detection, component_id, settings):
    overrides = settings["overrides"]
    class_id, detection_id = detection["class_id"], detection["detection_id"]
    for scope, keys in (("components", (component_id,)), ("detections", (detection_id,)),
                        ("classes", (class_id, str(class_id)))):
        values = overrides.get(scope, {})
        for key in keys:
            if key in values:
                return values[key], f"{scope}_override"
    return settings["default_eligible"] or class_id in settings["eligible_class_ids"], "provisional_class_policy"


def read_receipts(path, byte_limit):
    with Path(path).open("rb") as stream:
        data = stream.read(byte_limit + 1)
    if len(data) > byte_limit:
        raise ValueError("Detection receipt exceeds byte limit")
    import json
    receipt = json.loads(data.decode("utf-8-sig"))
    return receipt if isinstance(receipt, list) else [receipt]


def local_path(path, receipt_directory):
    path = Path(path)
    return path if path.is_absolute() else (receipt_directory / path).resolve()


def source_fingerprint(source, receipt_directory):
    path = local_path(source["image_id"], receipt_directory)
    if path.is_file():
        try:
            with path.open("rb") as stream:
                return file_digest(stream, "sha256").hexdigest()
        except OSError:
            pass
    return None


def stable_id(prefix, values):
    return prefix + sha256(canonical(values)).hexdigest()[:24]


def validate_receipt(receipt, contract, selected_model):
    validate(receipt, contract)
    if receipt["checkpoint_sha256"] != selected_model["checkpoint_sha256"]:
        raise ValueError("Detection receipt does not reference the selected checkpoint")
    detections = receipt["detections"]
    counts = Counter(row["class_name"] for row in detections)
    if (receipt["predicted_count"] != len(detections)
            or len({row["detection_id"] for row in detections}) != len(detections)
            or receipt["counts_by_class"] != {name: counts[name] for name in CLASSES.values()}):
        raise ValueError("Detection counts or identifiers do not match the receipt")
    for row in detections:
        if CLASSES.get(row["class_id"]) != row["class_name"]:
            raise ValueError("Detection receipt class ID and name differ from the taxonomy")
        x0, y0, x1, y1 = row["bbox_xyxy_pixels"]
        if not (0 <= x0 < x1 <= receipt["width"] and 0 <= y0 < y1 <= receipt["height"]):
            raise ValueError("Detection box is out of bounds")


def crop_job(row, receipt, job_id, receipt_directory):
    crop = row["crop"]
    if (crop["image_id"] != receipt["image_id"] or crop["detection_id"] != row["detection_id"]
            or crop["class_id"] != row["class_id"] or crop["class_name"] != row["class_name"]
            or crop["model_version"] != receipt["model_version"]
            or crop["original_bbox_xyxy_pixels"] != row["bbox_xyxy_pixels"]
            or crop["confidence"] != row["confidence"]):
        raise ValueError("Crop metadata does not match its source detection")
    return {"id": job_id, "path": str(local_path(crop["path"], receipt_directory)),
            "crop_box": crop["crop_xyxy_pixels"], "crop_size": [crop["width"], crop["height"]],
            "source_size": [receipt["width"], receipt["height"]]}


def component_record(detection, identity, result, skipped, fingerprint, marking, setup_error=None):
    observation = result["observation"] if result else None
    selected = observation["selected"] if observation else None
    status = result["status"] if result else "error" if setup_error else "skipped"
    if status in {"error", "unreadable", "skipped"}:
        marking["state"] = status
    crop = detection["crop"]
    error_detail = result["error"] if result else setup_error
    evidence = [{"kind": "detector", "detection_id": detection["detection_id"], "source_sha256": fingerprint}]
    if observation is not None:
        evidence.append({"kind": "paddleocr", "crop_sha256": result["crop_sha256"],
                         "candidate_ids": [row["candidate_id"] for row in observation["candidates"]]})
    return {
        "component_id": identity, "detection_id": detection["detection_id"],
        "detection_class_id": detection["class_id"], "detection_class_name": detection["class_name"],
        "detection_confidence": detection["confidence"], "source_bounding_box": detection["bbox_xyxy_pixels"],
        "crop_reference": crop, "crop_dimensions": [crop["width"], crop["height"]] if crop else None,
        "ocr_status": status, "skipped_reason": skipped, "raw_ocr_observations": observation,
        "selected_ocr_candidate": selected, "alternative_ocr_candidates": [
            row for row in (observation or {}).get("candidates", [])
            if row["candidate_id"] in observation["alternatives"]],
        "recognition_confidence": selected["mean_confidence"] if selected else None,
        "orientation": {"candidate_rotation_ccw": selected["rotation_ccw"],
                        "board_orientation_verified": False} if selected else None,
        "text_polygons": [{"preprocessed": row["polygon_xy_pixels"], "crop": row["polygon_crop_xy_pixels"],
                           "source": row.get("polygon_source_xy_pixels")} for row in (selected or {}).get("regions", [])],
        "marking_interpretations": marking,
        "candidate_part_numbers": marking["candidate_part_numbers"],
        "candidate_electrical_specifications": marking["candidate_electrical_specifications"],
        "ambiguity_status": "ambiguous" if marking["ambiguous"] else "unambiguous" if selected else "not_assessed",
        "identity_verification_status": "unverified", "evidence_references": evidence,
        "processing_errors": [error_detail] if error_detail else [],
        "cache_hit": result["cache_hit"] if result else False,
        "ocr_calls": result["ocr_calls"] if result else 0,
        "ocr_processing_seconds": result["seconds"] if result else 0.0,
    }


def validate_inventory(inventory):
    validate(inventory, INVENTORY_SCHEMA)
    components = inventory["components"]
    counts = Counter(row["detection_class_name"] for row in components)
    status = Counter(row["ocr_status"] for row in components)
    if (len(components) != inventory["component_count"]
            or len({row["component_id"] for row in components}) != len(components)
            or inventory["classwise_counts"] != {name: counts[name] for name in CLASSES.values()}
            or any(inventory["ocr_coverage"][name] != status[name] for name in STATUS["enum"])
            or inventory["ocr_coverage"]["ambiguous"] != sum(row["ambiguity_status"] == "ambiguous" for row in components)
            or inventory["ocr_coverage"]["cache_hits"] != sum(row["cache_hit"] for row in components)
            or inventory["ocr_coverage"]["total"] != len(components)):
        raise ValueError("Inventory counts do not match the component evidence")


def phase6_handoff(inventory):
    output = []
    for component in inventory["components"]:
        readings = component["marking_interpretations"]["readings"]
        class_name = component["detection_class_name"]
        parts = component["candidate_part_numbers"]
        specs = component["candidate_electrical_specifications"]
        tokens = list(dict.fromkeys(
            token for row in readings for token in row["tokens"]
            if 2 <= len(token) <= 24 and any(char.isalnum() for char in token)))
        queries = [f"{class_name} {entry['value']} manufacturer datasheet" for entry in parts]
        queries.extend(f"{class_name} marking {token} manufacturer marking guide" for token in tokens[:8])
        missing = ["verified_component_identity", "externally_verified_evidence", "material_composition_evidence"]
        if not readings:
            missing.append("raw_marking_observations")
        if not parts:
            missing.append("candidate_part_numbers")
        if not specs:
            missing.append("candidate_electrical_specifications")
        output.append({
            "component_id": component["component_id"], "detected_component_class": class_name,
            "raw_marking_observations": [{"candidate_id": row["candidate_id"], "rotation_ccw": row["rotation_ccw"],
                                          "text": row["raw_text"]} for row in readings],
            "candidate_part_numbers": parts, "alternative_interpretations": readings,
            "candidate_electrical_specifications": specs, "evidence_provenance": component["evidence_references"],
            "ambiguous": component["ambiguity_status"] == "ambiguous",
            "identity_verification_status": "unverified",
            "suggested_retrieval_queries": list(dict.fromkeys(queries))[:8],
            "ocr_status": component["ocr_status"],
            "interpretation_state": component["marking_interpretations"]["state"],
            "missing_information": missing,
        })
    result = {"schema_version": PHASE6_VERSION, "inventory_id": inventory["inventory_id"], "components": output,
              "source_image": inventory["source_image"], "source_image_fingerprint": inventory["source_image_fingerprint"],
              "detector_observation_count": inventory["component_count"],
              "detector_counts_by_class": inventory["classwise_counts"], "processing_status": inventory["processing_status"],
              "evidence_layers": {"direct_observations": "detector_and_ocr",
                                  "interpretations": "deterministic_candidates", "component_identity": "unverified",
                                  "externally_verified_evidence": None},
              "retrieval_status": "pending_authoritative_verification"}
    validate(result, PHASE6_SCHEMA)
    return result


def build_inventories(receipts, worker, inventory_settings, receipt_directory):
    from .ocr_contract import error

    started = perf_counter()
    selected_model = yaml.safe_load((ROOT / "configs/yolo11s_final.yaml").read_text(encoding="utf-8"))
    contract = read_json(DETECTION_SCHEMA)
    ready, jobs = [], []
    for image_index, receipt in enumerate(receipts):
        validate_receipt(receipt, contract, selected_model)
        fingerprint = source_fingerprint(receipt, receipt_directory)
        source_identity = (["sha256", fingerprint] if fingerprint
                           else ["image_id", receipt["image_id"], receipt["width"], receipt["height"]])
        rows = []
        for detection in receipt["detections"]:
            identity = stable_id("component-", [source_identity, receipt["checkpoint_sha256"],
                                                 detection["detection_id"], detection["class_id"],
                                                 detection["bbox_xyxy_pixels"]])
            allowed, reason = eligibility(detection, identity, inventory_settings)
            job_id = None
            setup_error = None
            skipped = None
            if not allowed:
                skipped = reason
            elif detection["crop"] is None:
                skipped = "crop_unavailable"
            elif len(jobs) >= worker.settings["max_crops"]:
                skipped = "request_crop_budget"
            else:
                try:
                    job = crop_job(detection, receipt, f"{image_index}:{identity}", receipt_directory)
                    jobs.append(job)
                    job_id = job["id"]
                except ValueError as exc:
                    setup_error = error("crop_contract_error", exc)
            rows.append((detection, identity, job_id, skipped, setup_error))
        ready.append((receipt, fingerprint, source_identity, rows))

    start_worker = perf_counter()
    response = worker.run(jobs) if jobs else None
    worker_seconds = perf_counter() - start_worker if jobs else 0.0
    results = {row["id"]: row for row in response["results"]} if response else {}
    execution = response["execution"] if response else None
    models = ({"bundle": execution["model_version"], **execution["models"]} if execution else None)
    inventories = []
    interpretation_seconds = 0.0
    for receipt, fingerprint, source_identity, rows in ready:
        components = []
        for detection, identity, job_id, skipped, setup_error in rows:
            if job_id and job_id not in results:
                setup_error = ((response or {}).get("error") or error("missing_ocr_result", "Worker omitted the crop"))
            result = results.get(job_id)
            start_component = perf_counter()
            marking = interpret_observation((result or {}).get("observation"), detection["class_name"],
                                            ceramic_numeric=identity in inventory_settings["ceramic_code_component_ids"])
            interpretation_seconds += perf_counter() - start_component
            components.append(component_record(detection, identity, result, skipped, fingerprint, marking, setup_error))
        status = Counter(row["ocr_status"] for row in components)
        incomplete = status["error"] or any(
            row["skipped_reason"] in {"crop_unavailable", "request_crop_budget"} for row in components)
        warnings = list(dict.fromkeys([*receipt["warnings"],
            "Counts are tile-level detector observations. Physical-board deduplication remains pending.",
            "Markings and specifications are unverified candidates for internal noncommercial academic use."]))
        if fingerprint is None:
            warnings.append("Source bytes are unavailable. Stable IDs use the receipt image identifier.")
        inventories.append({
            "schema_version": VERSION, "inventory_id": stable_id("inventory-", [source_identity, receipt["checkpoint_sha256"],
                                             [c["component_id"] for c in components]]),
            "source_image": {key: receipt[key] for key in ("image_id", "width", "height")},
            "source_image_fingerprint": fingerprint,
            "detection_model_version": receipt["model_version"], "ocr_model_versions": models,
            "processing_configuration": {"detection": receipt["inference_configuration"],
                                         "ocr": {key: worker.settings[key] for key in (
                                             "device", "mode", "max_candidates", "max_crops", "max_dimension",
                                             "max_pixels", "timeout_seconds")},
                                         "eligibility": inventory_settings, "marking_rules_version": RULES_VERSION},
            "processing_status": "partial" if incomplete else "complete",
            "component_count": len(components), "classwise_counts": receipt["counts_by_class"],
            "ocr_coverage": {"total": len(components), **{name: status[name] for name in STATUS["enum"]},
                             "ambiguous": sum(row["ambiguity_status"] == "ambiguous" for row in components),
                             "cache_hits": sum(row["cache_hit"] for row in components)},
            "components": components, "warnings": warnings,
            "provenance": {"detector_checkpoint_sha256": receipt["checkpoint_sha256"],
                           "receipt_sha256": sha256(canonical(receipt)).hexdigest(),
                           "ocr_execution": execution, "ocr_request_id": response["request_id"] if response else None},
        })
        validate_inventory(inventories[-1])
    elapsed = perf_counter() - started
    return inventories, {
        "ocr_worker_seconds": worker_seconds, "interpretation_seconds": interpretation_seconds,
        "inventory_generation_seconds": max(0., elapsed - worker_seconds - interpretation_seconds),
        "inventory_end_to_end_seconds": elapsed, "worker_response": response,
    }

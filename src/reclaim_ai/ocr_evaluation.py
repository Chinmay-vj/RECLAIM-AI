"""Score verified human OCR references without changing the deployed policy."""

from collections import Counter
from hashlib import file_digest
import math
from pathlib import Path
import unicodedata

from .ocr_contract import read_json

LEGIBILITY = {"readable", "partial", "no_visible_text", "unreadable", "uncertain"}
SCORABLE = {"readable", "no_visible_text", "unreadable"}
THRESHOLDS = (0., .50, .60, .70, .80, .90, .95, .98)
MIN_CAL_READABLE, MIN_CAL_GROUPS, MIN_ERROR_EXAMPLES, MIN_NEGATIVE_STATUS = 24, 8, 3, 3


def file_sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_release_files(root, final_configuration):
    for name, expected in final_configuration["locked_file_sha256"].items():
        if file_sha(root / name) != expected:
            raise ValueError(f"Release input changed: {name}")


def normalize(text):
    """Canonical Unicode composition and whitespace, preserving case and symbols."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def edit_distance(reference, proposed):
    previous = list(range(len(proposed) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(proposed, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (left != right)))
        previous = current
    return previous[-1]


def load_references(path, manifest_path):
    manual = read_json(path)
    manifest = read_json(manifest_path)
    if (manual.get("schema_version") != 1 or manual.get("dataset_id") != manifest["dataset_id"]
            or manual.get("manifest_sha256") != file_sha(manifest_path) or not isinstance(manual.get("annotations"), list)):
        raise ValueError("Annotation export does not match the frozen crop packet")
    samples = {row["crop_id"]: row for row in manifest["samples"]}
    seen, verified, excluded = set(), [], Counter()
    for annotation in manual["annotations"]:
        identity = annotation.get("crop_id")
        if identity not in samples or identity in seen:
            raise ValueError("Unknown or duplicate crop reference")
        seen.add(identity)
        sample = samples[identity]
        if any(annotation.get(key) != sample[key] for key in ("source_id", "class_name")):
            raise ValueError("Annotation source or class is inconsistent with the reviewed crop")
        if annotation.get("review_status") not in {"draft", "verified"}:
            raise ValueError("Unknown human review status")
        if annotation["review_status"] == "draft":
            excluded["draft"] += 1
            continue
        for key in ("annotator", "reviewer"):
            if not isinstance(annotation.get(key), str) or not annotation[key].strip():
                raise ValueError("Verified annotations require human annotator and reviewer IDs")
        legible = annotation.get("legibility")
        orientation = annotation.get("orientation_ccw")
        if legible not in LEGIBILITY or (orientation is not None and
                                        (type(orientation) is not int or orientation not in (0, 90, 180, 270))):
            raise ValueError("Invalid legibility or orientation")
        regions = annotation.get("text_regions")
        if not isinstance(regions, list) or any(
            not isinstance(region, dict) or region.get("order") != i
            or not isinstance(region.get("text"), str) or not region["text"].strip()
            for i, region in enumerate(regions)
        ):
            raise ValueError("Text regions must contain ordered, nonblank human transcriptions")
        text = " ".join(region["text"] for region in regions)
        if (annotation.get("transcription") != text or legible in {"readable", "partial"} and not text
                or legible in {"no_visible_text", "unreadable"} and text):
            raise ValueError("Transcription does not match the legibility or ordered regions")
        verified.append({**sample, "reference": text, "legibility": legible, "orientation_ccw": orientation,
                         "independent_second_reviewer": annotation["reviewer"] != annotation["annotator"]})
    excluded["not_submitted"] = len(samples) - len(seen)
    return verified, dict(excluded)


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def observation(item, mode):
    value = item.get("observation") or {}
    original = next((row for row in value.get("candidates", []) if row["candidate_id"] == "original:0"), None)
    selected = original if mode == "original_orientation" else value.get("selected")
    candidates = ([original] if original else []) if mode == "original_orientation" else value.get("candidates", [])
    text = (selected or {}).get("text", "")
    return {"text": text, "confidence": (selected or {}).get("mean_confidence"),
            "alternatives": [row["text"] for row in candidates if row is not selected],
            "ambiguous": bool(value.get("ambiguous")) and mode != "original_orientation",
            "worker_error": item.get("status") == "error"}


def accepts(prediction, threshold=0.):
    confidence = prediction["confidence"]
    return (not prediction["ambiguous"] and not prediction["worker_error"]
            and any(char.isalnum() for char in prediction["text"])
            and confidence is not None and math.isfinite(confidence) and confidence >= threshold)


def summarize(rows):
    eligible = [(ref, pred) for ref, pred in rows if ref["legibility"] in SCORABLE]
    readable = [(ref, pred) for ref, pred in eligible if ref["legibility"] == "readable"]
    blank = [pred for ref, pred in eligible if ref["legibility"] == "no_visible_text"]
    unreadable = [pred for ref, pred in eligible if ref["legibility"] == "unreadable"]
    accepted = [(ref, pred) for ref, pred in readable if accepts(pred)]
    raw, normalized = {}, {}
    for transform, target in ((lambda value: value, raw), (normalize, normalized)):
        target["exact_match"] = ratio(sum(transform(ref["reference"]) == transform(pred["text"])
                                          for ref, pred in readable), len(readable))
        target["character_error_rate"] = ratio(sum(edit_distance(transform(ref["reference"]), transform(pred["text"]))
                                             for ref, pred in readable),
                                             sum(len(transform(ref["reference"])) for ref, _ in readable))
        target["accuracy_among_accepted_readable"] = ratio(
            sum(transform(ref["reference"]) == transform(pred["text"]) for ref, pred in accepted), len(accepted))
        target["any_candidate_coverage"] = ratio(sum(
            transform(ref["reference"]) in {transform(text) for text in [pred["text"], *pred["alternatives"]]}
            for ref, pred in readable), len(readable))
        target["alternative_only_recovery"] = ratio(sum(
            transform(ref["reference"]) != transform(pred["text"])
            and transform(ref["reference"]) in {transform(text) for text in pred["alternatives"]}
            for ref, pred in readable), len(readable))
    return {
        "verified_rows": len(rows), "groups": len({ref["group_id"] for ref, _ in rows}),
        "legibility": dict(Counter(ref["legibility"] for ref, _ in rows)),
        "reference_exclusions": dict(Counter(ref["legibility"] for ref, _ in rows if ref["legibility"] not in SCORABLE)),
        "raw": raw, "normalized": normalized,
        "readable_text_coverage": ratio(sum(bool(pred["text"].strip()) for _, pred in readable), len(readable)),
        "readable_acceptance_coverage": ratio(len(accepted), len(readable)),
        "blank_false_recognition": ratio(sum(bool(pred["text"].strip()) for pred in blank), len(blank)),
        "unreadable_false_acceptance": ratio(sum(accepts(pred) for pred in unreadable), len(unreadable)),
        "ambiguous_frequency": ratio(sum(pred["ambiguous"] for _, pred in eligible), len(eligible)),
        "abstention": ratio(sum(not accepts(pred) for _, pred in eligible), len(eligible)),
        "worker_errors": sum(pred["worker_error"] for _, pred in eligible),
    }


def confidence_diagnostics(rows):
    development = [(ref, pred) for ref, pred in rows if ref["partition"] == "calibration"]
    readable = [(ref, pred) for ref, pred in development if ref["legibility"] == "readable"]
    exact = lambda ref, pred: normalize(ref["reference"]) == normalize(pred["text"])
    correct = sum(exact(ref, pred) and pred["confidence"] is not None for ref, pred in readable)
    wrong = sum(not exact(ref, pred) and pred["confidence"] is not None for ref, pred in readable)
    groups = len({ref["group_id"] for ref, _ in readable})
    negatives = Counter(ref["legibility"] for ref, _ in development)
    sufficient = (len(readable) >= MIN_CAL_READABLE and groups >= MIN_CAL_GROUPS
                  and min(correct, wrong) >= MIN_ERROR_EXAMPLES
                  and min(negatives["no_visible_text"], negatives["unreadable"]) >= MIN_NEGATIVE_STATUS)
    output = {"status": "calibration_diagnostics_available" if sufficient else "insufficient_verified_development_support",
              "development_only": True, "readable": len(readable), "groups": groups,
              "correct_scored_readings": correct, "incorrect_scored_readings": wrong,
              "negative_support": {key: negatives[key] for key in ("no_visible_text", "unreadable")},
              "selected_threshold": None, "production_configuration_changed": False, "threshold_sweep": []}
    if sufficient:
        for threshold in THRESHOLDS:
            selected = [(ref, pred) for ref, pred in readable if accepts(pred, threshold)]
            correct_selected = sum(exact(ref, pred) for ref, pred in selected)
            output["threshold_sweep"].append({
                "recognition_confidence_floor": threshold,
                "accuracy_among_accepted_readable": ratio(correct_selected, len(selected)),
                "coverage": ratio(len(selected), len(readable)), "incorrect_accepted": len(selected)-correct_selected,
                "correct_rejected": correct-correct_selected,
                "ambiguous_readable": sum(pred["ambiguous"] for _, pred in readable),
                "blank_accepted": ratio(sum(accepts(pred, threshold) for ref, pred in development
                                             if ref["legibility"] == "no_visible_text"), negatives["no_visible_text"]),
                "unreadable_accepted": ratio(sum(accepts(pred, threshold) for ref, pred in development
                                                  if ref["legibility"] == "unreadable"), negatives["unreadable"]),
            })
    return output


def score(verified, items):
    metrics, by_mode = {}, {}
    for mode in ("original_orientation", "rotation_only"):
        paired = [(ref, observation(items.get(ref["crop_id"], {"status": "error"}), mode)) for ref in verified]
        by_mode[mode] = paired
        metrics[mode] = {}
        for partition in ("calibration", "held_out_assessment"):
            rows = [(ref, pred) for ref, pred in paired if ref["partition"] == partition]
            metrics[mode][partition] = {
                "overall": summarize(rows),
                "by_class": {name: summarize([(ref, pred) for ref, pred in rows if ref["class_name"] == name])
                             for name in sorted({ref["class_name"] for ref, _ in rows})},
                "by_orientation_ccw": {str(angle): summarize([(ref, pred) for ref, pred in rows
                                                              if ref["orientation_ccw"] == angle])
                                       for angle in (0, 90, 180, 270, None)},
            }
    return metrics, confidence_diagnostics(by_mode["rotation_only"])

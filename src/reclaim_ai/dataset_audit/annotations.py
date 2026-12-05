"""YOLO and custom PCB DSLR annotation inspection without format conversion."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from .models import Discovery
from .discovery import yolo_path_key

_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def load_yolo_classes(discovery: Discovery) -> tuple[dict[int, str], list[dict[str, Any]]]:
    """Read class names from discovered YAML metadata without fabricating labels."""
    for metadata in discovery.metadata_files:
        try:
            with metadata.path.open("r", encoding="utf-8-sig") as file:
                data = yaml.safe_load(file)
        except (OSError, yaml.YAMLError) as exc:
            return {}, [
                _issue(
                    discovery,
                    metadata.relative_path,
                    "invalid_class_metadata",
                    f"{type(exc).__name__}: {exc}",
                )
            ]
        if not isinstance(data, dict):
            continue
        layout_issues = []
        if discovery.spec.dataset_id == "pcb_component_hr":
            root = discovery.discovered_root or discovery.spec.root
            base = data.get("path")
            for split, expected in (("train", "train"), ("val", "valid"), ("test", "test")):
                value = data.get(split)
                if isinstance(base, str) and isinstance(value, str):
                    directory = (metadata.path.parent / base / value).resolve()
                    if directory.is_relative_to(root) and directory.is_dir() and any(
                        record["split"] == expected and record["path"].is_relative_to(directory)
                        for record in discovery.images
                    ):
                        continue
                layout_issues.append(_issue(
                    discovery, metadata.relative_path, "invalid_split_metadata",
                    f"Declared {split!r} does not resolve to its discovered image directory.",
                ))
        names = data.get("names")
        if isinstance(names, list):
            parsed_names = {index: str(name) for index, name in enumerate(names)}
            return parsed_names, layout_issues + _check_declared_class_count(
                discovery, metadata.relative_path, data.get("nc"), len(parsed_names)
            )
        if isinstance(names, dict):
            parsed: dict[int, str] = {}
            try:
                parsed = {int(index): str(name) for index, name in names.items()}
            except (TypeError, ValueError):
                return {}, [
                    _issue(
                        discovery,
                        metadata.relative_path,
                        "invalid_class_metadata",
                        "names mapping keys must be integer class IDs.",
                    )
                ]
            if set(parsed) != set(range(len(names))) or any(
                not isinstance(name, str) or not name.strip() for name in names.values()
            ):
                layout_issues.append(_issue(
                    discovery, metadata.relative_path, "invalid_class_metadata",
                    "Class IDs must be consecutive from zero and names must be nonempty strings.",
                ))
            return parsed, layout_issues + _check_declared_class_count(
                discovery, metadata.relative_path, data.get("nc"), len(parsed)
            )
        return {}, [
            _issue(
                discovery,
                metadata.relative_path,
                "missing_class_names",
                "Metadata has no usable names list or mapping.",
            )
        ]
    return {}, [
        _issue(discovery, "", "missing_class_metadata", "No dataset YAML class metadata found.")
    ]


def audit_yolo_annotations(
    discovery: Discovery,
    images: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, int], dict[str, Any], list[str]]:
    """Pair images and labels, validate rows, and count only valid boxes."""
    class_names, issues = load_yolo_classes(discovery)
    root = discovery.discovered_root or discovery.spec.root
    labels = [
        entry
        for entry in discovery.annotation_files
        if entry.path.suffix.casefold() == ".txt"
        and any(part.casefold() == "labels" for part in entry.path.parts)
        and entry.path.is_relative_to(root)
    ]
    labels_by_key = defaultdict(list)
    for entry in labels:
        labels_by_key[yolo_path_key(entry.path, root, "labels")[:2]].append(entry)
    image_keys = [yolo_path_key(Path(record["path"]), root, "images")[:2] for record in images]
    image_key_counts = Counter(image_keys)
    paired_labels = set()
    bbox_counts: dict[int, int] = {}
    boxes_by_split = defaultdict(Counter)
    images_by_split = defaultdict(Counter)
    pixel_widths: list[float] = []
    pixel_heights: list[float] = []
    widths: list[float] = []
    heights: list[float] = []
    areas: list[float] = []
    positive_labels = 0
    negative_labels = 0
    missing_labels = 0
    invalid_rows = 0

    for image_record, key in zip(images, image_keys, strict=True):
        candidates = labels_by_key[key]
        label_entry = candidates[0] if len(candidates) == image_key_counts[key] == 1 else None
        image_record["annotation_path"] = (
            label_entry.relative_path if label_entry is not None else None
        )
        if label_entry is None:
            image_record["annotation_status"] = "missing_label"
            missing_labels += 1
            issues.append(
                _issue(
                    discovery,
                    image_record["relative_source_path"],
                    "ambiguous_pairing" if candidates else "missing_label",
                    f"Relative stem and normalized split {key!r}; {len(candidates)} label candidates.",
                )
            )
            continue
        paired_labels.add(label_entry.path)
        try:
            lines = label_entry.path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError) as exc:
            image_record["annotation_status"] = "unreadable_label"
            issues.append(
                _issue(
                    discovery,
                    label_entry.relative_path,
                    "unreadable_label",
                    f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        nonblank = [(line_number, line.strip()) for line_number, line in enumerate(lines, 1) if line.strip()]
        if not nonblank:
            image_record["annotation_status"] = "negative_sample_empty_label"
            negative_labels += 1
            continue

        valid_rows = 0
        seen_boxes = set()
        classes_in_image = set()
        split = image_record.get("split") or "unspecified"
        for line_number, line in nonblank:
            tokens = line.split()
            issue_type: str | None = None
            detail = ""
            if len(tokens) != 5:
                issue_type = "malformed_yolo_row"
                detail = f"Expected 5 fields, found {len(tokens)}."
            elif not re.fullmatch(r"[0-9]+", tokens[0]):
                issue_type = "invalid_class_id"
                detail = f"Class ID is not a non-negative integer: {tokens[0]!r}."
            else:
                class_id = int(tokens[0])
                try:
                    box = [float(token) for token in tokens[1:]]
                except ValueError:
                    box = []
                    issue_type = "malformed_yolo_row"
                    detail = "Box fields must be numeric."
                if issue_type is None and (
                    not box or any(not math.isfinite(value) for value in box)
                ):
                    issue_type = "malformed_yolo_row"
                    detail = "Box fields must be finite numeric values."
                if issue_type is None and class_names and class_id not in class_names:
                    issue_type = "class_id_out_of_range"
                    detail = (
                        f"Class ID {class_id} is absent from {len(class_names)} "
                        "class metadata entries."
                    )
                if issue_type is None:
                    center_x, center_y, box_width, box_height = box
                    if (
                        box_width <= 0
                        or box_height <= 0
                        or center_x < 0
                        or center_x > 1
                        or center_y < 0
                        or center_y > 1
                        or box_width > 1
                        or box_height > 1
                        or center_x - box_width / 2 < 0
                        or center_y - box_height / 2 < 0
                        or center_x + box_width / 2 > 1
                        or center_y + box_height / 2 > 1
                    ):
                        issue_type = "bbox_out_of_range"
                        detail = "Normalized box must have positive area and stay within [0, 1]."
                if issue_type is None:
                    box_key = (class_id, *box)
                    if box_key in seen_boxes:
                        issues.append(_issue(
                            discovery, label_entry.relative_path, "duplicate_bbox",
                            "Repeated class and box coordinates within this image.",
                            line_number=line_number, raw_text=line,
                        ))
                    seen_boxes.add(box_key)
                    valid_rows += 1
                    bbox_counts[class_id] = bbox_counts.get(class_id, 0) + 1
                    boxes_by_split[split][class_id] += 1
                    classes_in_image.add(class_id)
                    widths.append(box[2])
                    heights.append(box[3])
                    areas.append(box[2] * box[3])
                    if image_record.get("width") and image_record.get("height"):
                        pixel_widths.append(box[2] * image_record["width"])
                        pixel_heights.append(box[3] * image_record["height"])
            if issue_type is not None:
                invalid_rows += 1
                issues.append(
                    _issue(
                        discovery,
                        label_entry.relative_path,
                        issue_type,
                        detail,
                        line_number=line_number,
                        raw_text=line,
                    )
                )
        images_by_split[split].update(classes_in_image)
        if valid_rows:
            positive_labels += 1
            image_record["annotation_status"] = (
                "labelled_with_issues" if valid_rows < len(nonblank) else "labelled"
            )
        else:
            image_record["annotation_status"] = "label_malformed"

    for entry in labels:
        if entry.path not in paired_labels:
            issues.append(
                _issue(
                    discovery,
                    entry.relative_path,
                    "orphan_annotation",
                    "No image with a matching relative path and stem was found.",
                )
            )

    stats = {
        "images": len(images),
        "annotation_files": len(labels),
        "paired_annotation_files": len(paired_labels),
        "split_image_counts": dict(Counter(image.get("split") or "unspecified" for image in images)),
        "bounding_boxes_by_split": {split: dict(counts) for split, counts in boxes_by_split.items()},
        "class_images_by_split": {split: dict(counts) for split, counts in images_by_split.items()},
        "issue_counts": dict(Counter(issue["issue_type"] for issue in issues)),
        "object_size_pixels": {"width": _numeric_stats(pixel_widths), "height": _numeric_stats(pixel_heights)},
        "positive_images_with_valid_boxes": positive_labels,
        "empty_label_negative_samples": negative_labels,
        "missing_labels": missing_labels,
        "malformed_rows": sum(issue["issue_type"] == "malformed_yolo_row" for issue in issues),
        "invalid_rows": invalid_rows,
        "annotation_rows": sum(bbox_counts.values()) + invalid_rows,
        "orphan_labels": sum(issue["issue_type"] == "orphan_annotation" for issue in issues),
        "class_names": {str(index): name for index, name in sorted(class_names.items())},
        "object_size_normalized": {
            "width": _numeric_stats(widths),
            "height": _numeric_stats(heights),
            "area": _numeric_stats(areas),
        },
    }
    return issues, bbox_counts, stats, list(class_names.values())


def audit_pcb_dslr_annotations(
    discovery: Discovery,
    images: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Characterize DSLR rows without assuming a coordinate convention."""
    annotations = {
        entry.path.resolve(): entry
        for entry in discovery.annotation_files
        if entry.path.name.casefold().endswith(("-annot.txt", "_annot.txt"))
    }
    masks = {
        entry.path.resolve(): entry
        for entry in discovery.mask_files
    }
    photos = [image for image in images if image["image_type"] == "photograph"]
    issues: list[dict[str, Any]] = []
    seen_annotations: set[Path] = set()
    seen_masks: set[Path] = set()
    total_rows = 0
    numeric_prefix_rows = 0
    malformed_rows = 0
    trailing_text_rows = 0
    coordinate_bounds_consistent = 0

    for image in photos:
        path = Path(image["path"])
        stem = path.stem.casefold()
        annotation_path = path.with_name(f"{stem}-annot.txt").resolve()
        mask_path = path.with_name(f"{stem}-mask.png").resolve()
        annotation = annotations.get(annotation_path)
        mask = masks.get(mask_path)
        image["annotation_path"] = (
            annotation.relative_path if annotation is not None else None
        )
        image["mask_path"] = mask.relative_path if mask is not None else None
        image["annotation_status"] = (
            "custom_annotation_and_mask"
            if annotation is not None and mask is not None
            else "custom_annotation_only"
            if annotation is not None
            else "mask_only"
            if mask is not None
            else "missing_annotation_and_mask"
        )
        if annotation is None:
            issues.append(
                _issue(
                    discovery,
                    image["relative_source_path"],
                    "missing_custom_annotation",
                    f"Expected {annotation_path.name}.",
                )
            )
        else:
            seen_annotations.add(annotation_path)
            try:
                lines = annotation.path.read_text(encoding="utf-8-sig").splitlines()
            except (OSError, UnicodeError) as exc:
                issues.append(
                    _issue(
                        discovery,
                        annotation.relative_path,
                        "unreadable_custom_annotation",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
                lines = []
            for line_number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                total_rows += 1
                tokens = line.split()
                if len(tokens) < 5 or not all(_NUMBER.fullmatch(token) for token in tokens[:5]):
                    malformed_rows += 1
                    issues.append(
                        _issue(
                            discovery,
                            annotation.relative_path,
                            "malformed_custom_annotation_row",
                            "Expected at least five leading numeric fields; format is not converted.",
                            line_number=line_number,
                            raw_text=line,
                        )
                    )
                    continue
                values = [float(token) for token in tokens[:5]]
                if not all(math.isfinite(value) for value in values):
                    malformed_rows += 1
                    issues.append(
                        _issue(
                            discovery,
                            annotation.relative_path,
                            "nonfinite_custom_annotation_value",
                            "Numeric fields must be finite; format is not converted.",
                            line_number=line_number,
                            raw_text=line,
                        )
                    )
                    continue
                numeric_prefix_rows += 1
                if len(tokens) > 5:
                    trailing_text_rows += 1
                width, height = image.get("width"), image.get("height")
                if (
                    width
                    and height
                    and 0 <= values[0] <= width
                    and 0 <= values[1] <= height
                    and 0 <= values[2] <= width
                    and 0 <= values[3] <= height
                ):
                    coordinate_bounds_consistent += 1
        if mask is not None:
            seen_masks.add(mask_path)
    for path, entry in annotations.items():
        if path not in seen_annotations:
            issues.append(
                _issue(
                    discovery,
                    entry.relative_path,
                    "orphan_custom_annotation",
                    "No matching photograph was found.",
                )
            )
    for path, entry in masks.items():
        if path not in seen_masks:
            issues.append(
                _issue(
                    discovery,
                    entry.relative_path,
                    "orphan_mask",
                    "No matching photograph was found.",
                )
            )
    return issues, {
        "photo_count": len(photos),
        "annotation_file_count": len(annotations),
        "mask_file_count": len(masks),
        "photos_with_annotation": len(seen_annotations),
        "photos_with_mask": len(seen_masks),
        "rows_total": total_rows,
        "rows_with_five_finite_numeric_prefix_fields": numeric_prefix_rows,
        "rows_with_trailing_text_fields": trailing_text_rows,
        "malformed_rows": malformed_rows,
        "rows_whose_first_four_values_are_within_image_bounds": coordinate_bounds_consistent,
        "coordinate_convention": "See curated provenance for specification and local verification status.",
        "mask_assessment": (
            "Files are named *-mask.png. Representative local files sampled during "
            "implementation decode as grayscale with values 0 and 255, consistent with "
            "binary segmentation masks; this audit records names, dimensions, and formats "
            "without making a semantic mask-content claim."
        ),
    }


def _numeric_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "count": len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
        "median": median,
    }


def _check_declared_class_count(
    discovery: Discovery,
    source_path: str,
    declared_count: object,
    names_count: int,
) -> list[dict[str, Any]]:
    if declared_count is None:
        return []
    try:
        declared = int(declared_count)
    except (TypeError, ValueError):
        return [
            _issue(
                discovery,
                source_path,
                "invalid_declared_class_count",
                f"nc is not an integer: {declared_count!r}.",
            )
        ]
    if declared != names_count:
        return [
            _issue(
                discovery,
                source_path,
                "class_metadata_count_mismatch",
                f"nc={declared}, but names contains {names_count} entries.",
            )
        ]
    return []


def _issue(
    discovery: Discovery,
    source_path: str,
    issue_type: str,
    detail: str,
    *,
    line_number: int | None = None,
    raw_text: str | None = None,
) -> dict[str, Any]:
    return {
        "dataset_id": discovery.spec.dataset_id,
        "source_path": source_path,
        "issue_type": issue_type,
        "detail": detail,
        "line_number": line_number,
        "raw_text": raw_text,
    }

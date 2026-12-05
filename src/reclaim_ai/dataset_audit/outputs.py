"""Machine-readable audit outputs, provenance, and visual contact sheets."""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import re
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml
from PIL import Image, ImageDraw, ImageFont

from . import SCHEMA_VERSION
from .models import Discovery

_COMPLETE_DEVICE_CLASSES = {
    "blood pressure monitor",
    "digital oscilloscope",
    "flashdrive",
    "headphone",
    "keyboard",
    "laptop",
    "mobile",
    "mouse",
    "photovoltaic panel",
    "remote",
    "smoke detector",
}
_PCB_CLASS_TERMS = ("pcb", "motherboard", "mainboard", "circuit board")
_MANIFEST_FIELDS = (
    "dataset_id",
    "relative_source_path",
    "original_class",
    "original_split",
    "normalized_split",
    "source_photo_key",
    "tile_x",
    "tile_y",
    "image_width",
    "image_height",
    "channels",
    "image_format",
    "image_type",
    "physical_board_id",
    "annotation_status",
    "annotation_path",
    "mask_path",
    "file_size_bytes",
    "sha256",
    "perceptual_hash",
    "is_readable",
    "eligible_for_classification_training",
    "audit_flags",
)


def write_outputs(
    project_root: Path,
    discoveries: list[Discovery],
    images: list[dict[str, Any]],
    annotation_issues: list[dict[str, Any]],
    detection_stats: dict[str, dict[str, Any]],
    detection_counts: dict[str, dict[int, int]],
    pcb_stats: dict[str, dict[str, Any]],
    exact_duplicates: list[dict[str, Any]],
    near_duplicates: list[dict[str, Any]],
    split_leakage: list[dict[str, Any]],
    duplicate_summary: dict[str, Any],
    cache_stats: dict[str, dict[str, Any]],
    stage_timings: dict[str, float],
    source_records: list[dict[str, Any]],
    *,
    seed: int,
    logger: logging.Logger,
    audit_started: float,
) -> dict[str, Path]:
    """Write all requested reports atomically; source trees are never destinations."""
    output_started = time.perf_counter()
    metadata_dir = project_root / "datasets" / "metadata"
    report_dir = project_root / "reports" / "dataset_audit"
    contact_dir = report_dir / "contact_sheets"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    contact_dir.mkdir(parents=True, exist_ok=True)

    class_rows = _classification_class_counts(images)
    detection_rows = _detection_class_counts(detection_stats, detection_counts)
    manifest_rows = [_manifest_row(image) for image in images]
    invalid_rows = _invalid_image_rows(images)
    board_rows = _board_inventory(discoveries, images)
    image_statistics = _image_statistics(discoveries, images)
    inventory = _dataset_inventory(
        discoveries,
        images,
        class_rows,
        detection_stats,
        pcb_stats,
        cache_stats,
    )
    contact_started = time.perf_counter()
    contacts = create_contact_sheets(
        contact_dir,
        discoveries,
        images,
        seed=seed,
        logger=logger,
    )
    stage_timings["contact_sheets"] = time.perf_counter() - contact_started
    source_payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets": source_records,
        "note": "See curated_sources.yaml for manually verified public and local evidence.",
    }
    curated_path = metadata_dir / "curated_sources.yaml"
    if curated_path.is_file():
        curated = yaml.safe_load(curated_path.read_text(encoding="utf-8"))
        for record in source_records:
            if record["dataset_id"] in curated:
                record["curated_evidence"] = curated[record["dataset_id"]]

    paths = {
        "inventory": metadata_dir / "dataset_inventory.json",
        "classification_counts": metadata_dir / "classification_class_counts.csv",
        "detection_counts": metadata_dir / "detection_class_counts.csv",
        "manifest": metadata_dir / "dataset_manifest.csv",
        "sources": metadata_dir / "dataset_sources.json",
        "summary": report_dir / "audit_summary.md",
        "image_statistics": report_dir / "image_statistics.json",
        "invalid_images": report_dir / "invalid_images.csv",
        "annotation_issues": report_dir / "annotation_issues.csv",
        "exact_duplicates": report_dir / "exact_duplicates.csv",
        "near_duplicates": report_dir / "near_duplicate_candidates.csv",
        "split_leakage": report_dir / "existing_split_leakage.csv",
        "board_inventory": report_dir / "pcb_board_inventory.csv",
    }
    _write_json(paths["inventory"], inventory)
    _write_csv(
        paths["classification_counts"],
        class_rows,
        (
            "dataset_id",
            "original_class",
            "raw_candidate_images",
            "raw_readable",
            "raw_invalid",
            "augmented_images",
            "augmented_readable",
            "augmented_invalid",
            "class_role",
            "class_role_basis",
            "mapping_finalized",
        ),
    )
    _write_csv(
        paths["detection_counts"],
        detection_rows,
        ("dataset_id", "class_id", "class_name", "valid_bounding_boxes", "images_with_class",
         "train_boxes", "train_images", "valid_boxes", "valid_images",
         "test_boxes", "test_images", "unspecified_boxes", "unspecified_images"),
    )
    _write_csv(paths["manifest"], manifest_rows, _MANIFEST_FIELDS)
    _write_json(paths["sources"], source_payload)
    _write_json(paths["image_statistics"], image_statistics)
    _write_csv(
        paths["invalid_images"],
        invalid_rows,
        ("dataset_id", "source_path", "file_size_bytes", "issue", "error"),
    )
    _write_csv(
        paths["annotation_issues"],
        annotation_issues,
        (
            "dataset_id",
            "source_path",
            "issue_type",
            "detail",
            "line_number",
            "raw_text",
        ),
    )
    _write_csv(
        paths["exact_duplicates"],
        exact_duplicates,
        (
            "dataset_a",
            "source_path_a",
            "split_a",
            "dataset_b",
            "source_path_b",
            "split_b",
            "method",
            "hamming_distance",
            "sha256",
            "relation",
            "confirmed_duplicate",
        ),
    )
    _write_csv(
        paths["near_duplicates"],
        near_duplicates,
        (
            "dataset_a",
            "source_path_a",
            "split_a",
            "dataset_b",
            "source_path_b",
            "split_b",
            "method",
            "hamming_distance",
            "sha256",
            "relation",
            "confirmed_duplicate",
        ),
    )
    _write_csv(
        paths["split_leakage"],
        split_leakage,
        (
            "dataset_a",
            "source_path_a",
            "split_a",
            "dataset_b",
            "source_path_b",
            "split_b",
            "method",
            "hamming_distance",
            "sha256",
            "relation",
            "confirmed_duplicate",
        ),
    )
    _write_csv(
        paths["board_inventory"],
        board_rows,
        (
            "dataset_id",
            "archive_directory",
            "physical_board_id",
            "photographs",
            "masks",
            "annotations",
            "photos_with_annotation",
            "photos_with_mask",
            "annotation_coverage",
        ),
    )
    stage_timings["report_output_writing"] = time.perf_counter() - output_started
    stage_timings["total_elapsed_seconds"] = time.perf_counter() - audit_started
    paths["summary"].write_text(
        _summary_markdown(
            inventory,
            duplicate_summary,
            stage_timings,
            len(annotation_issues),
            len(invalid_rows),
            contacts,
        ),
        encoding="utf-8",
    )
    return paths


def build_source_records(discoveries: list[Discovery]) -> list[dict[str, Any]]:
    """Collect URL/license evidence without assigning licenses from unrelated sources."""
    records: list[dict[str, Any]] = []
    for discovery in discoveries:
        docs: list[dict[str, Any]] = []
        direct_licenses: list[dict[str, Any]] = []
        source_references: list[dict[str, Any]] = []
        metadata_urls: list[str] = []
        for entry in discovery.documentation_files:
            suffix = entry.path.suffix.casefold()
            doc_record: dict[str, Any] = {
                "path": entry.relative_path,
                "parsed": False,
                "urls": [],
                "license_statements": [],
            }
            if suffix not in {".txt", ".md", ".yaml", ".yml", ".json", ".csv", ".html"}:
                docs.append(doc_record)
                continue
            try:
                if entry.size_bytes > 4_000_000:
                    doc_record["parse_note"] = "Skipped text extraction above 4 MB."
                    docs.append(doc_record)
                    continue
                text = entry.path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError as exc:
                doc_record["parse_note"] = f"{type(exc).__name__}: {exc}"
                docs.append(doc_record)
                continue
            doc_record["parsed"] = True
            for line_number, line in enumerate(text.splitlines(), 1):
                urls = _urls_in_text(line)
                for url in urls:
                    doc_record["urls"].append({"url": url, "line_number": line_number})
                    metadata_urls.append(url)
                if re.search(r"\blicen[cs]e\b", line, re.IGNORECASE):
                    statement = {
                        "text": line.strip(),
                        "line_number": line_number,
                        "applies_to": "listed_source_or_local_metadata; scope not inferred",
                    }
                    doc_record["license_statements"].append(statement)
                    source_references.append(
                        {
                            "document": entry.relative_path,
                            **statement,
                        }
                    )
            if entry.path.name.casefold() in {"data.yaml", "dataset.yaml"}:
                try:
                    parsed = yaml.safe_load(text)
                except yaml.YAMLError:
                    parsed = None
                if isinstance(parsed, dict) and isinstance(parsed.get("roboflow"), dict):
                    roboflow = parsed["roboflow"]
                    license_value = roboflow.get("license")
                    url_value = roboflow.get("url")
                    if isinstance(license_value, str):
                        direct_licenses.append(
                            {
                                "license": license_value,
                                "evidence_document": entry.relative_path,
                                "evidence_field": "roboflow.license",
                                "url": url_value if isinstance(url_value, str) else None,
                            }
                        )
            docs.append(doc_record)

        if direct_licenses:
            license_status = "explicit_local_dataset_metadata"
            dataset_license: str | None = direct_licenses[0]["license"]
        elif source_references:
            license_status = "source_license_statements_found_scope_not_assigned"
            dataset_license = None
        elif any(not doc["parsed"] for doc in docs):
            license_status = "some_local_documents_not_text_extracted"
            dataset_license = None
        else:
            license_status = "no_local_license_evidence_found"
            dataset_license = None

        records.append(
            {
                "dataset_id": discovery.spec.dataset_id,
                "status": discovery.status,
                "inactive_reason": discovery.spec.inactive_reason,
                "configured_root": str(discovery.configured_root),
                "discovered_root": (
                    str(discovery.discovered_root) if discovery.discovered_root else None
                ),
                "source_urls": sorted(set(metadata_urls) | ({discovery.spec.source_url} if discovery.spec.source_url else set())),
                "dataset_license": dataset_license,
                "license_evidence_status": license_status,
                "explicit_dataset_license_evidence": direct_licenses,
                "source_license_statements": source_references,
                "documentation": docs,
            }
        )
    return records


def create_contact_sheets(
    output_dir: Path,
    discoveries: list[Discovery],
    images: list[dict[str, Any]],
    *,
    seed: int,
    logger: Any,
    max_samples_per_class: int = 16,
) -> list[dict[str, Any]]:
    """Create deterministic grids for PCB-related classes and valid YOLO examples."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    output: list[dict[str, Any]] = []
    by_class: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    discovery_by_id = {item.spec.dataset_id: item for item in discoveries}
    for image in images:
        class_name = image.get("class_name")
        if (
            image.get("readable")
            and image.get("image_type") in {"photograph", "augmented"}
            and class_name
            and _class_role(str(class_name)) == "potential_pcb_relevant"
        ):
            by_class[(str(image["dataset_id"]), str(class_name))].append(image)

    for (dataset_id, class_name), candidates in sorted(
        by_class.items(), key=lambda item: (item[0][0], item[0][1].casefold())
    ):
        selected = _deterministic_sample(candidates, max_samples_per_class, rng)
        name = f"classification_{dataset_id}_{_slug(class_name)}.jpg"
        path = output_dir / name
        _draw_contact_sheet(path, selected, lambda record: str(record["class_name"]))
        output.append(
            {
                "kind": "classification",
                "path": path.name,
                "dataset_id": dataset_id,
                "class": class_name,
                "sample_count": len(selected),
                "seed": seed,
            }
        )

    detection_groups = defaultdict(list)
    for image in images:
        if (image.get("readable") and image.get("kind") == "detection"
                and image.get("annotation_status") in {"labelled", "labelled_with_issues"}
                and image.get("annotation_path")):
            detection_groups[image["dataset_id"], image.get("split") or "unspecified"].append(image)
    for (dataset_id, split), detection_examples in sorted(detection_groups.items()):
        selected = _deterministic_sample(detection_examples, max_samples_per_class, rng)
        discovery = discovery_by_id[dataset_id]
        for record in selected:
            record["_resolved_annotation"] = (
                discovery.spec.root / str(record["annotation_path"])
            )
        path = output_dir / f"detection_{dataset_id}_{split}_annotations.jpg"
        _draw_contact_sheet(
            path,
            selected,
            lambda record: f"{record.get('split') or 'split?'}: {record.get('relative_source_path')}",
            draw_yolo=True,
        )
        for record in selected:
            record.pop("_resolved_annotation", None)
        output.append(
            {
                "kind": "detection_annotations",
                "path": path.name,
                "dataset_id": dataset_id,
                "sample_count": len(selected),
                "seed": seed,
            }
        )
    logger.info(
        "contact_sheet_stage_complete",
        extra={"event": "contact_sheet_stage_complete", "count": len(output)},
    )
    return output


def _classification_class_counts(images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for image in images:
        if image.get("kind") == "classification" and image.get("class_name"):
            grouped[(str(image["dataset_id"]), str(image["class_name"]))].append(image)
    rows = []
    for (dataset_id, class_name), group in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1].casefold())
    ):
        raw = [image for image in group if image["image_type"] == "photograph"]
        augmented = [image for image in group if image["image_type"] == "augmented"]
        rows.append(
            {
                "dataset_id": dataset_id,
                "original_class": class_name,
                "raw_candidate_images": len(raw),
                "raw_readable": sum(bool(image.get("readable")) for image in raw),
                "raw_invalid": sum(not bool(image.get("readable")) for image in raw),
                "augmented_images": len(augmented),
                "augmented_readable": sum(
                    bool(image.get("readable")) for image in augmented
                ),
                "augmented_invalid": sum(
                    not bool(image.get("readable")) for image in augmented
                ),
                "class_role": _class_role(class_name),
                "class_role_basis": "transparent name-based review flag; not a class mapping",
                "mapping_finalized": False,
            }
        )
    return rows


def _detection_class_counts(
    stats: dict[str, dict[str, Any]],
    counts: dict[str, dict[int, int]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset_id, item in sorted(stats.items()):
        names = {
            int(class_id): name
            for class_id, name in item.get("class_names", {}).items()
        }
        ids = sorted(set(names) | set(counts.get(dataset_id, {})))
        for class_id in ids:
            split_fields = {}
            for split in ("train", "valid", "test", "unspecified"):
                split_fields[f"{split}_boxes"] = item["bounding_boxes_by_split"].get(split, {}).get(class_id, 0)
                split_fields[f"{split}_images"] = item["class_images_by_split"].get(split, {}).get(class_id, 0)
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "class_id": class_id,
                    "class_name": names.get(class_id),
                    "valid_bounding_boxes": counts.get(dataset_id, {}).get(class_id, 0),
                    "images_with_class": sum(
                        count.get(class_id, 0) for count in item["class_images_by_split"].values()
                    ),
                    **split_fields,
                }
            )
    return rows


def _manifest_row(image: dict[str, Any]) -> dict[str, Any]:
    flags = list(image.get("issues", []))
    if not image.get("readable"):
        flags.append("unreadable_image")
    return {
        "dataset_id": image["dataset_id"],
        "relative_source_path": image["relative_source_path"],
        "original_class": image.get("class_name"),
        "original_split": image.get("original_split"),
        "normalized_split": image.get("split"),
        "source_photo_key": image.get("source_photo_key"),
        "tile_x": image.get("tile_x"),
        "tile_y": image.get("tile_y"),
        "image_width": image.get("width"),
        "image_height": image.get("height"),
        "channels": image.get("channels"),
        "image_format": image.get("format"),
        "image_type": image.get("image_type"),
        "physical_board_id": image.get("physical_board_id"),
        "annotation_status": image.get("annotation_status", "not_applicable"),
        "annotation_path": image.get("annotation_path"),
        "mask_path": image.get("mask_path"),
        "file_size_bytes": image.get("file_size_bytes"),
        "sha256": image.get("sha256"),
        "perceptual_hash": image.get("perceptual_hash"),
        "is_readable": bool(image.get("readable")),
        "eligible_for_classification_training": bool(
            image.get("eligible_for_classification_training")
        ),
        "audit_flags": ";".join(sorted(set(flags))),
    }


def _invalid_image_rows(images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for image in images:
        issues = list(image.get("issues", []))
        if not image.get("readable") and "unreadable_image" not in issues:
            issues.append("unreadable_image")
        for issue in sorted(set(issues)):
            rows.append(
                {
                    "dataset_id": image["dataset_id"],
                    "source_path": image["relative_source_path"],
                    "file_size_bytes": image.get("file_size_bytes"),
                    "issue": issue,
                    "error": image.get("error"),
                }
            )
    return rows


def _image_statistics(
    discoveries: list[Discovery], images: list[dict[str, Any]]
) -> dict[str, Any]:
    result: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "datasets": {}}
    for discovery in discoveries:
        dataset_images = [
            image for image in images if image["dataset_id"] == discovery.spec.dataset_id
        ]
        result["datasets"][discovery.spec.dataset_id] = {
            "image_file_count": len(dataset_images),
            "by_image_type": _group_statistics(dataset_images, "image_type"),
            "by_class": _group_statistics(
                [image for image in dataset_images if image.get("class_name")],
                "class_name",
            ),
        }
    return result


def _group_statistics(images: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image in images:
        groups[str(image.get(field) or "unclassified")].append(image)
    result = {}
    for key, group in sorted(groups.items(), key=lambda item: item[0].casefold()):
        valid = [item for item in group if item.get("readable")]
        result[key] = {
            "files": len(group),
            "readable": len(valid),
            "unreadable": len(group) - len(valid),
            "formats": dict(Counter(item.get("format") for item in valid)),
            "channels": dict(Counter(item.get("channels") for item in valid)),
            "width": _numeric_stats([item["width"] for item in valid]),
            "height": _numeric_stats([item["height"] for item in valid]),
            "file_size_bytes": _numeric_stats(
                [item["file_size_bytes"] for item in group]
            ),
        }
    return result


def _dataset_inventory(
    discoveries: list[Discovery],
    images: list[dict[str, Any]],
    class_rows: list[dict[str, Any]],
    detection_stats: dict[str, dict[str, Any]],
    pcb_stats: dict[str, dict[str, Any]],
    cache_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    inventory: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "datasets": [],
    }
    for discovery in discoveries:
        current = [
            image for image in images if image["dataset_id"] == discovery.spec.dataset_id
        ]
        dataset_id = discovery.spec.dataset_id
        current_classes = [
            row for row in class_rows if row["dataset_id"] == dataset_id
        ]
        inventory["datasets"].append(
            {
                "dataset_id": dataset_id,
                "kind": discovery.spec.kind,
                "status": discovery.status,
                "inactive_reason": discovery.spec.inactive_reason,
                "configured_root": str(discovery.configured_root),
                "discovered_root": (
                    str(discovery.discovered_root) if discovery.discovered_root else None
                ),
                "source_fingerprint": discovery.source_fingerprint or None,
                "image_files": len(current),
                "readable_images": sum(bool(image.get("readable")) for image in current),
                "unreadable_images": sum(not bool(image.get("readable")) for image in current),
                "extension_format_mismatches": sum(
                    "extension_format_mismatch" in image.get("issues", [])
                    for image in current
                ),
                "raw_candidate_images": sum(
                    image.get("eligible_for_classification_training") for image in current
                ),
                "augmented_images": sum(
                    image.get("image_type") == "augmented" for image in current
                ),
                "mask_images": sum(image.get("image_type") == "mask" for image in current),
                "photographs_or_detection_images": sum(
                    image.get("image_type") in {"photograph", "detection_image"}
                    for image in current
                ),
                "class_count": len(detection_stats[dataset_id]["class_names"]) if dataset_id in detection_stats else len(current_classes),
                "classes": [
                    {"original_class": row["original_class"], "files": row["raw_candidate_images"]}
                    for row in current_classes
                ],
                "split_counts": dict(
                    Counter(image.get("split") for image in current if image.get("split"))
                ),
                "documentation_files": [
                    item.relative_path for item in discovery.documentation_files
                ],
                "metadata_files": [
                    item.relative_path for item in discovery.metadata_files
                ],
                "scan_errors": discovery.scan_errors,
                "detection_annotation_audit": detection_stats.get(dataset_id),
                "pcb_annotation_audit": pcb_stats.get(dataset_id),
                "physical_board_count": len(discovery.board_directories),
                "cache": cache_stats.get(dataset_id, {}),
            }
        )
    return inventory


def _board_inventory(
    discoveries: list[Discovery],
    images: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    discovery = next((item for item in discoveries if item.spec.layout == "pcb_dslr"), None)
    if discovery is None:
        return []
    rows = []
    for board_path in discovery.board_directories:
        board_images = [
            image
            for image in images
            if image["dataset_id"] == discovery.spec.dataset_id
            and Path(image["path"]).is_relative_to(board_path)
        ]
        photos = [image for image in board_images if image["image_type"] == "photograph"]
        masks = [image for image in board_images if image["image_type"] == "mask"]
        annotated = sum(bool(image.get("annotation_path")) for image in photos)
        with_masks = sum(bool(image.get("mask_path")) for image in photos)
        physical_id = next(
            (image.get("physical_board_id") for image in board_images if image.get("physical_board_id") is not None),
            None,
        )
        rows.append(
            {
                "dataset_id": discovery.spec.dataset_id,
                "archive_directory": board_path.parent.name,
                "physical_board_id": physical_id,
                "photographs": len(photos),
                "masks": len(masks),
                "annotations": annotated,
                "photos_with_annotation": annotated,
                "photos_with_mask": with_masks,
                "annotation_coverage": annotated / len(photos) if photos else None,
            }
        )
    rows.sort(
        key=lambda row: (
            int(row["physical_board_id"] or 0),
            str(row["archive_directory"]).casefold(),
        )
    )
    return rows


def _summary_markdown(
    inventory: dict[str, Any],
    duplicate_summary: dict[str, Any],
    stage_timings: dict[str, float],
    annotation_issue_count: int,
    invalid_image_count: int,
    contacts: list[dict[str, Any]],
) -> str:
    lines = [
        "# Dataset audit summary",
        "",
        f"Generated: {inventory['generated_at_utc']}",
        "",
        "This report inventories local files only. It does not create training splits,",
        "modify raw data, or validate scientific/model performance.",
        "",
        "## Dataset inventory",
        "",
        "| Dataset | Status | Image files | Readable | Unreadable | Photos or detection tiles | Augmented | Masks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in inventory["datasets"]:
        lines.append(
            "| {dataset_id} | {status} | {image_files} | {readable_images} | "
            "{unreadable_images} | {photographs_or_detection_images} | {augmented_images} | "
            "{mask_images} |".format(**dataset)
        )
    for dataset in inventory["datasets"]:
        if dataset["inactive_reason"]:
            lines.append(f"\n**{dataset['dataset_id']} inactive.** {dataset['inactive_reason']}")
    lines.extend(
        [
            "",
            "## Audit counts",
            "",
            f"- Invalid image issue rows (unreadable or extension/content mismatch): {invalid_image_count}",
            f"- Annotation issue rows: {annotation_issue_count}",
            f"- Exact duplicate pairs (SHA-256): {duplicate_summary['exact_duplicate_pairs']}",
            f"- Near-duplicate candidates (not confirmed): {duplicate_summary['near_duplicate_candidate_pairs']}",
            f"- Existing split leakage pairs: {duplicate_summary['existing_split_leakage_pairs']}",
            f"- Split leakage by evidence: {duplicate_summary['split_leakage_by_evidence']}",
            f"- Source photograph groups spanning splits after matching filename aliases: "
            f"{duplicate_summary['source_photo_keys_crossing_splits']} of {duplicate_summary['source_photo_keys']}. "
            "Physical-board independence remains unresolved.",
            f"- Source photograph alias evidence: {duplicate_summary['verified_source_photo_aliases']}",
            f"- Tile pair geometry: {duplicate_summary['source_tile_pair_geometry']}",
            f"- ETID V1/V2 exact overlap pairs: {duplicate_summary['etid_v1_v2_exact_pairs']}",
            f"- ETID V1/V2 near-overlap candidates: {duplicate_summary['etid_v1_v2_near_candidate_pairs']}",
            "",
            "## Detection annotation audit",
            "",
        ]
    )
    detection_datasets = [
        dataset
        for dataset in inventory["datasets"]
        if dataset.get("detection_annotation_audit") is not None
    ]
    if detection_datasets:
        for dataset in detection_datasets:
            stats = dataset["detection_annotation_audit"]
            lines.append(
                f"- {dataset['dataset_id']}: status `{dataset['status']}`, "
                f"{stats['images']} images, {len(stats['class_names'])} metadata classes, "
                f"{stats.get('valid_bounding_boxes', 0)} valid boxes, "
                f"{stats['missing_labels']} missing labels, "
                f"{stats['orphan_labels']} orphan labels, "
                f"{stats['malformed_rows']} malformed rows, and "
                f"{stats['invalid_rows']} total invalid rows, with "
                f"{stats['empty_label_negative_samples']} verified empty-label negatives."
            )
            lines.append(f"- Split image counts: {stats['split_image_counts']}. Annotation issues: {stats['issue_counts']}.")
    else:
        lines.append("- No detection dataset was selected.")
    lines.extend(["", "## PCB DSLR annotation caveat", ""])
    pcb = next(
        (
            dataset.get("pcb_annotation_audit")
            for dataset in inventory["datasets"]
            if dataset["dataset_id"] == "pcb_dslr"
        ),
        None,
    )
    if pcb:
        lines.append(
            f"Found {pcb['photo_count']} photographs, {pcb['mask_file_count']} mask files, "
            f"and {pcb['annotation_file_count']} custom annotation files. The locally "
            f"observed rows with five finite numeric prefix fields: "
            f"{pcb['rows_with_five_finite_numeric_prefix_fields']}/{pcb['rows_total']}. "
            f"Coordinate convention: {pcb['coordinate_convention']}."
        )
    else:
        lines.append("PCB DSLR was not selected or is unavailable.")
    lines.extend(
        [
            "",
            "## Provenance and license evidence",
            "",
            "See `../../datasets/metadata/dataset_sources.json` for local URL and license evidence. "
            "Missing evidence is recorded as unknown; licenses are not inferred.",
            "See `../../datasets/metadata/curated_sources.yaml` for restrictions and upstream evidence.",
            "",
            "## Dataset readiness",
            "",
            "- EfficientNet-B0 board classification: classification sources mix boards, components, and complete devices. "
            "Review original classes, exclude augmented siblings from independent evaluation, and resolve ETID overlap. "
            "The classification sources have no declared training splits. Per-class counts are in classification_class_counts.csv.",
            "- YOLO11s component detection: the active detection dataset supplies normalized axis-aligned component boxes. "
            "Review annotation issues, rare classes, existing source photograph leakage, physical-board identity, "
            "and upstream image rights before evaluation use. See detection_class_counts.csv for per-split coverage. "
            "PCB DSLR remains a candidate for real-world IC evaluation subject to format verification and source independence.",
            "",
            "## Contact sheets",
            "",
        ]
    )
    lines.extend(
        f"- `{item['path']}` ({item['sample_count']} deterministic samples)"
        for item in contacts
    )
    if not contacts:
        lines.append("- No relevant contact-sheet examples were available.")
    lines.extend(["", "## Stage timings (seconds)", ""])
    lines.extend(f"- {name}: {seconds:.3f}" for name, seconds in sorted(stage_timings.items()))
    lines.append("")
    return "\n".join(lines)


def _draw_contact_sheet(
    destination: Path,
    records: list[dict[str, Any]],
    label_for: Any,
    *,
    draw_yolo: bool = False,
) -> None:
    columns = 4
    cell_width = 256
    cell_height = 220
    rows = (len(records) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(records):
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        with Image.open(record["path"]) as source:
            image = source.convert("RGB")
            image.thumbnail((cell_width - 12, 168), Image.Resampling.LANCZOS)
            sheet.paste(image, (x + (cell_width - image.width) // 2, y + 4))
        if draw_yolo:
            _draw_yolo_boxes(
                draw,
                record,
                x=x + (cell_width - image.width) // 2,
                y=y + 4,
                image_width=image.width,
                image_height=image.height,
            )
        label = str(label_for(record))
        draw.text((x + 5, y + 176), label[:72], fill="black", font=ImageFont.load_default())
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, format="JPEG", quality=88, optimize=True)
    sheet.close()


def _draw_yolo_boxes(
    draw: ImageDraw.ImageDraw,
    record: dict[str, Any],
    *,
    x: int,
    y: int,
    image_width: int,
    image_height: int,
) -> None:
    annotation_path = record.get("_resolved_annotation")
    if not annotation_path or not Path(annotation_path).is_file():
        return
    with Path(annotation_path).open("r", encoding="utf-8-sig") as file:
        for line in file:
            tokens = line.split()
            if len(tokens) != 5:
                continue
            try:
                class_id = int(tokens[0])
                cx, cy, width, height = (float(value) for value in tokens[1:])
            except ValueError:
                continue
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
                continue
            left = x + int((cx - width / 2) * image_width)
            top = y + int((cy - height / 2) * image_height)
            right = x + int((cx + width / 2) * image_width)
            bottom = y + int((cy + height / 2) * image_height)
            draw.rectangle((left, top, right, bottom), outline="red", width=2)
            draw.text((left, top), str(class_id), fill="red")


def _deterministic_sample(
    records: list[dict[str, Any]],
    limit: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    ordered = sorted(records, key=lambda record: str(record["relative_source_path"]).casefold())
    if len(ordered) <= limit:
        return ordered
    return sorted(
        rng.sample(ordered, limit),
        key=lambda record: str(record["relative_source_path"]).casefold(),
    )


def _class_role(class_name: str) -> str:
    normalized = re.sub(r"[^a-z0-9 ]+", " ", class_name.casefold()).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    if any(term in normalized for term in _PCB_CLASS_TERMS):
        return "potential_pcb_relevant"
    if normalized in _COMPLETE_DEVICE_CLASSES:
        return "complete_device_category"
    return "not_automatically_classified"


def _numeric_stats(values: Iterable[float | int]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}
    middle = len(ordered) // 2
    median = (
        float(ordered[middle])
        if len(ordered) % 2
        else (float(ordered[middle - 1]) + float(ordered[middle])) / 2
    )
    return {
        "count": len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
        "median": median,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: Iterable[str]) -> None:
    fieldnames = list(fields)
    _atomic_write(
        path,
        lambda file: _write_csv_stream(file, rows, fieldnames),
        mode="w",
    )


def _write_csv_stream(file: Any, rows: list[dict[str, Any]], fields: list[str]) -> None:
    writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)


def _write_json(path: Path, data: Any) -> None:
    _atomic_write(
        path,
        lambda file: json.dump(data, file, indent=2, sort_keys=True, ensure_ascii=False),
        mode="w",
    )


def _atomic_write(path: Path, callback: Any, *, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, mode, encoding="utf-8", newline="") as file:
            callback(file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
        raise


def _urls_in_text(text: str) -> list[str]:
    return [
        match.rstrip(".,;:)]}")
        for match in re.findall(r"https?://[^\s\"'<>]+", text, flags=re.IGNORECASE)
    ]


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return slug[:48] or "class"

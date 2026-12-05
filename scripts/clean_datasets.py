"""Clean candidates from audited manifests while keeping source files read-only."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import sys
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclaim_ai.config import load_config
from reclaim_ai.dataset_audit.cleaning import (
    apply_exact_groups, correct_box, distribution, near_disposition, sample_key, source_groups,
)
from reclaim_ai.dataset_audit.discovery import load_dataset_specs
from reclaim_ai.dataset_audit.outputs import _atomic_write, _write_csv, _write_json
from reclaim_ai.dataset_audit.pipeline import AuditProgress
from reclaim_ai.logging_utils import configure_logging
from reclaim_ai.taxonomy import read_csv


DETECTION = "pcb_component_hr"
AUDIT_PAIR_FIELDS = ("dataset_a", "source_path_a", "dataset_b", "source_path_b", "hamming_distance")
SAMPLE_FIELDS = (
    "dataset_id", "relative_source_path", "original_class", "target_class_id", "target_class_name",
    "status", "reason", "sha256", "image_type", "original_split", "annotation_path",
    "processed_annotation", "exact_group_id", "source_photo_key", "source_group_id", "tile_x", "tile_y",
    "source_role", "review_requirement",
)


def within(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes {root}: {relative}")
    return path


def progress(logger, dataset, stage, total):
    item = AuditProgress(logger, dataset, stage, total)
    item.update(0, force=True)
    return item


def classification_rows(manifest, mappings):
    rows = []
    for item in manifest:
        key = item["dataset_id"], item["original_class"]
        if key not in mappings:
            continue
        mapping = mappings[key]
        if item["image_type"] != "photograph" or item["eligible_for_classification_training"] != "True":
            status, reason = "excluded", "supplied_augmentation" if item["image_type"] == "augmented" else "ineligible_source"
        elif item["is_readable"] != "True":
            status, reason = "excluded", "unreadable_image"
        elif mapping["mapping_status"] == "review_required":
            status, reason = "held", "phase_2_4_source_class_review_required"
        else:
            status, reason = "accepted", "mapped_readable_original"
        rows.append({
            **item, "status": status, "reason": reason,
            "target_class_id": mapping["target_class_id"],
            "target_class_name": mapping["target_class_name"],
            "source_role": mapping["source_role"],
            "review_requirement": mapping["review_requirement"],
        })
    return rows


def detection_rows(manifest, root, names, tolerance, logger):
    rows = []
    corrections = []
    invalid = []
    empties = []
    count = Counter()
    candidates = [row for row in manifest if row["dataset_id"] == DETECTION]
    stage = progress(logger, DETECTION, "validate_annotations", len(candidates))
    for index, item in enumerate(candidates, 1):
        row = {**item, "status": "accepted", "reason": "validated_annotations"}
        rows.append(row)
        row["_signature"] = None
        if row["is_readable"] != "True" or not row["annotation_path"]:
            row.update(status="held", reason="unreadable_image_or_missing_annotation")
            count["held_invalid_files"] += 1
            continue
        try:
            lines = within(root, row["annotation_path"]).read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError):
            row.update(status="held", reason="unreadable_annotation")
            count["held_invalid_files"] += 1
            continue
        encoded = []
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            count["input_rows"] += 1
            try:
                output, original, movement = correct_box(line, names, tolerance)
            except ValueError as exc:
                invalid.append({**{field: row[field] for field in ("dataset_id", "relative_source_path", "annotation_path")},
                                "line": number, "original": line, "reason": str(exc)})
                row.update(status="held", reason="unexpected_invalid_annotation")
                continue
            encoded.append(output)
            if movement:
                corrections.append({
                    **{field: row[field] for field in ("dataset_id", "relative_source_path", "annotation_path")},
                    "line": number, "class_id": output.split()[0], "original": original,
                    "corrected": output, "edge_movement": str(movement),
                })
        if row["status"] == "accepted":
            row["_signature"] = tuple(sorted(encoded))
            row["_encoded"] = encoded
            if not encoded:
                row.update(status="held", reason="empty_label_requires_visual_review")
                empties.append(row)
        else:
            count["held_invalid_files"] += 1
        stage.update(index, annotation_issues=len(invalid), decisions={
            "provisional_accepted": index - len(empties) - count["held_invalid_files"],
            "held_empty_labels": len(empties), "corrected_rows": len(corrections),
        })
    stage.update(len(candidates), annotation_issues=len(invalid), force=True, decisions={
        "provisional_accepted": sum(row["status"] == "accepted" for row in rows),
        "held_images": sum(row["status"] == "held" for row in rows),
        "corrected_rows": len(corrections),
    })
    return rows, corrections, invalid, empties, count


def review_sheet(path, cells, roots, columns):
    if not cells:
        return
    with Image.new("RGB", (columns * 224, ((len(cells) + columns - 1) // columns) * 150), "white") as sheet:
        draw = ImageDraw.Draw(sheet)
        for index, (dataset, relative, caption) in enumerate(cells):
            x, y = index % columns * 224, index // columns * 150
            try:
                with Image.open(within(roots[dataset], relative)) as original:
                    thumb = ImageOps.contain(original.convert("RGB"), (220, 126))
                    sheet.paste(thumb, (x, y))
            except (OSError, ValueError):
                draw.text((x, y), "Image unavailable", fill="black")
            draw.text((x + 2, y + 128), caption, fill="black")
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path, quality=88)


def pixel_signature(connection, key, row, roots, refresh, cache_counts):
    path = within(roots[key[0]], key[1])
    try:
        stat = path.stat()
        fingerprint = json.dumps([str(path), row["sha256"], stat.st_size, stat.st_mtime_ns, "rgb-v2"])
        cached = connection.execute(
            "SELECT digest, thumbnail FROM signatures WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        if cached and not refresh:
            cache_counts["hits"] += 1
            return cached
        cache_counts["misses"] += 1
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            digest = sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            thumbnail = rgb.resize((160, 160)).tobytes()
        connection.execute("INSERT OR REPLACE INTO signatures VALUES (?, ?, ?)", (fingerprint, digest, thumbnail))
        return digest, thumbnail
    except OSError:
        return None


def dslr_key(row):
    if row["dataset_id"] == DETECTION:
        match = re.fullmatch(r".+__pcb(\d+)rec(\d+)_jpg", row["source_photo_key"])
    else:
        path = Path(row["relative_source_path"])
        match = re.fullmatch(r"pcb(\d+)/rec(\d+)\.jpg", f"{path.parent.name}/{path.name}")
    return tuple(map(int, match.groups())) if match else None


def empty_review_outcomes(rows, settings):
    review = settings.get("empty_label_thumbnail_review", {})
    fingerprint = sha256("".join(
        f"{row['relative_source_path']}\0{row['sha256']}\n" for row in rows
    ).encode()).hexdigest()
    if fingerprint != review.get("snapshot_sha256"):
        return ["ambiguous_pending_thumbnail_review"] * len(rows)
    possible = set(review["potentially_unlabelled_component"])
    ambiguous = set(review["ambiguous_board_edge_or_object"])
    return [
        "potentially_unlabelled_component" if index in possible
        else "ambiguous_board_edge_or_object" if index in ambiguous
        else "background_candidate_thumbnail_only"
        for index in range(1, len(rows) + 1)
    ]


def near_reports(audit, out, by_key, classification, detection, roots, settings, cache, refresh, logger):
    """Stream candidate evidence. Compare full decoded pixels only for a bounded subset."""
    counts = Counter()
    verification = Counter()
    cache_counts = Counter()
    cross_rows = []
    review = []
    limit = settings["classification_secondary_pair_limit"]
    tested = 0
    report_path = audit / "near_duplicate_candidates.csv"
    with report_path.open(encoding="utf-8", newline="") as stream:
        total = sum(1 for _ in stream) - 1
    stage = progress(logger, "selected", "near_duplicate_evidence", total)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(cache) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS signatures (fingerprint TEXT PRIMARY KEY, digest TEXT, thumbnail BLOB)"
        )
        in_run = {}

        def pixel(key):
            if key not in in_run:
                in_run[key] = pixel_signature(connection, key, by_key[key], roots, refresh, cache_counts)
            return in_run[key]

        def write(output):
            nonlocal tested
            fields = (*AUDIT_PAIR_FIELDS, "status", "secondary_evidence", "aligned_mean_rgb_error", "grouping_requirement")
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            with report_path.open(encoding="utf-8", newline="") as stream:
                for index, pair in enumerate(csv.DictReader(stream), 1):
                    counts["audit_pair_rows"] += 1
                    if pair["dataset_a"] == "etid_v1" and pair["dataset_b"] == "etid_v2":
                        counts["audit_etid_near_pairs"] += 1
                    a = pair["dataset_a"], pair["source_path_a"]
                    b = pair["dataset_b"], pair["source_path_b"]
                    cross = detection and DETECTION in {a[0], b[0]} and a[0] != b[0]
                    class_pair = a in classification and b in classification
                    detection_pair = detection and a[0] == b[0] == DETECTION
                    if not (cross or class_pair or detection_pair):
                        continue
                    evidence = "perceptual_hash_only"
                    error = None
                    if cross or (class_pair and tested < limit and int(pair["hamming_distance"]) <= 2):
                        left, right = pixel(a), pixel(b)
                        if class_pair:
                            tested += 1
                        if left and right and left[0] == right[0]:
                            evidence = "identical_decoded_rgb_same_dimensions"
                        elif left and right:
                            evidence = "decoded_pixels_differ_crop_or_view_relationship_unresolved"
                            if cross and b[0] == "pcb_dslr":
                                error = float(np.abs(np.frombuffer(left[1], dtype=np.uint8).astype(np.int16)
                                                      - np.frombuffer(right[1], dtype=np.uint8)).mean())
                                if (dslr_key(by_key[a]) and dslr_key(by_key[a]) == dslr_key(by_key[b])
                                        and by_key[a]["tile_x"] == by_key[a]["tile_y"] == "0"
                                        and error < settings["dslr_resize_mean_rgb_error_max"]):
                                    evidence = "matching_board_recording_and_aligned_resized_pixels"
                        else:
                            evidence = "secondary_decode_unavailable"
                        verification[evidence] += 1
                    status = near_disposition(classification=class_pair, cross=cross,
                                              detection=detection_pair, pixel_evidence=evidence)
                    if evidence == "matching_board_recording_and_aligned_resized_pixels":
                        status = "confirmed_resized_pcb_dslr_recording"
                    counts[status] += 1
                    result = {**pair, "status": status, "secondary_evidence": evidence,
                              "aligned_mean_rgb_error": "" if error is None else f"{error:.6f}",
                              "grouping_requirement": "retain_edge_for_review_no_transitive_merge"}
                    writer.writerow(result)
                    if cross:
                        cross_rows.append(result)
                    elif class_pair and evidence != "perceptual_hash_only" and len(review) < 16:
                        review.append(result)
                    stage.update(index, duplicate_candidates=sum(counts.values()) - counts["audit_pair_rows"] - counts["audit_etid_near_pairs"],
                                 cache_hits=cache_counts["hits"], cache_misses=cache_counts["misses"])
        _atomic_write(out / "near_duplicate_verification.csv", write, mode="w")
    stage.update(total, force=True, cache_hits=cache_counts["hits"], cache_misses=cache_counts["misses"],
                 duplicate_candidates=sum(counts.values()) - counts["audit_pair_rows"] - counts["audit_etid_near_pairs"])
    for name, pairs in (("near_review", review), ("cross_dataset_review", cross_rows)):
        cells = [(row[f"dataset_{side}"], row[f"source_path_{side}"], f"{index:03} {side.upper()}")
                 for index, row in enumerate(pairs, 1) for side in ("a", "b")]
        review_sheet(out / f"{name}.jpg", cells, roots, settings["review_sheet_columns"])
    return counts, cache_counts, verification, cross_rows, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", help="Select a classification source or pcb_component_hr.")
    parser.add_argument("--workers", type=int, default=2, help="CPU worker budget. Verification uses one worker for sequential HDD reads.")
    parser.add_argument("--dry-run", action="store_true", help="Read and reconcile candidate inputs without writing outputs.")
    parser.add_argument("--force-refresh", action="store_true", help="Refresh bounded secondary pixel verification only.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    started = perf_counter()
    config = load_config()
    root = config.project_root
    meta = root / "datasets/metadata"
    audit = root / "reports/dataset_audit"
    mapping_dir = root / "reports/phase_2_4"
    settings = yaml.safe_load((root / "configs/dataset_cleaning.yaml").read_text(encoding="utf-8"))
    taxonomy = yaml.safe_load((root / "configs/taxonomies.yaml").read_text(encoding="utf-8"))
    specs = load_dataset_specs(root, root / "configs/dataset_audit.yaml")
    roots = {spec.dataset_id: spec.root for spec in specs if not spec.inactive_reason}
    scope = {spec.dataset_id for spec in specs if spec.kind == "classification" and not spec.inactive_reason} | {DETECTION}
    selected = set(args.dataset or scope)
    if selected - scope:
        parser.error(f"Unsupported dataset selection: {sorted(selected - scope)}")
    suffix = "" if selected == scope else "_".join(sorted(selected))
    out = root / "reports/phase_2_5"
    if suffix:
        out /= suffix
    logger = configure_logging(config) if not args.dry_run else None
    manifest = read_csv(meta / "dataset_manifest.csv")
    by_key = {sample_key(row): row for row in manifest}
    mappings = {(row["dataset_id"], row["original_class"]): row
                for row in read_csv(mapping_dir / "source_class_mappings.csv") if row["dataset_id"] in scope}
    class_rows = classification_rows(manifest, mappings)
    accepted_input = {sample_key(row): row["target_class_id"] for row in class_rows if row["status"] == "accepted"}
    mapped_input = {sample_key(row): row["target_class_id"] for row in read_csv(mapping_dir / "classification_candidates.csv")}
    if accepted_input != mapped_input:
        raise ValueError("Phase 2.4 candidate inventory and audit manifest disagree.")
    names = taxonomy["detection_classes"]
    if set(names) != set(range(13)) or set(taxonomy["classification_classes"]) != set(range(4)):
        raise ValueError("Unexpected taxonomy IDs.")
    detection = DETECTION in selected
    if detection:
        actual = yaml.safe_load((roots[DETECTION] / "data.yaml").read_text(encoding="utf-8-sig"))
        if actual["nc"] != len(names) or actual["names"] != names:
            raise ValueError("Detection YAML differs from taxonomy.")
    print(f"Reused {len(by_key):,} audit manifest fingerprints. Selected sources {', '.join(sorted(selected))}.", flush=True)
    if args.dry_run:
        candidate_count = sum(key[0] in selected for key in accepted_input)
        detection_count = sum(row["dataset_id"] == DETECTION for row in manifest) if detection else 0
        print(f"Dry run verified {candidate_count:,} mapped originals and {detection_count:,} detection entries.", flush=True)
        return 0
    timings = {"input_reconciliation": perf_counter() - started}
    stage_started = perf_counter()
    priority = {name: index for index, name in enumerate(settings["preferred_classification_sources"])}
    class_scope = [row for row in class_rows if row["dataset_id"] in selected]
    audit_class_scope = [row for row in class_rows if row["image_type"] == "photograph" and row["is_readable"] == "True"]
    exact_class = apply_exact_groups(audit_class_scope, priority)
    print(f"Classification decisions {distribution(class_scope)}", flush=True)
    timings["classification_exact"] = perf_counter() - stage_started
    stage_started = perf_counter()
    annotations, corrections, invalid, empties, annotation_counts = [], [], [], [], Counter()
    aliases, exact_detection = [], []
    if detection:
        annotations, corrections, invalid, empties, annotation_counts = detection_rows(
            manifest, roots[DETECTION], names, Decimal(settings["boundary_tolerance"]), logger)
        aliases = source_groups(annotations)
        exact_detection = apply_exact_groups(annotations, {}, detection=True)
        print(f"Detection decisions {distribution(annotations)}, corrections {len(corrections):,}", flush=True)
    timings["detection_annotations"] = perf_counter() - stage_started
    stage_started = perf_counter()
    near, cache, verification, cross_rows, review = near_reports(
        audit, out, by_key, set(accepted_input) & {sample_key(row) for row in class_scope},
        detection, roots, settings, root / ".cache/dataset_cleaning/pixel_verification.sqlite3",
        args.force_refresh, logger,
    )
    timings["near_review"] = perf_counter() - stage_started
    stage_started = perf_counter()
    dslr_recordings = {
        dslr_key(row): row["relative_source_path"] for row in manifest
        if row["dataset_id"] == "pcb_dslr" and row["image_type"] == "photograph"
    } if detection else {}
    held_classes = {(row["dataset_id"], row["original_class"]): row["review_requirement"]
                    for row in class_scope if row["reason"] == "phase_2_4_source_class_review_required"}
    label_review = [
        {**row, "review_requirement": held_classes[row["dataset_id"], row["original_class"]]}
        for row in read_csv(mapping_dir / "review_samples.csv")
        if (row["dataset_id"], row["original_class"]) in held_classes
    ]
    _write_csv(out / "classification_label_review.csv", label_review,
               ("dataset_id", "original_class", "path", "sheet", "row", "review_requirement"))
    write_outputs(root, meta, audit, out, class_scope, annotations, corrections, invalid, empties,
                  exact_class, exact_detection, aliases, near, cache, verification, cross_rows, review,
                  annotation_counts, accepted_input, selected, settings, roots, timings, started, dslr_recordings)
    return 0


def write_outputs(root, meta, audit, out, classification, detection, corrections, invalid, empties,
                  exact_class, exact_detection, aliases, near, cache, verification, cross, review,
                  annotation_counts, accepted_input, selected, settings, roots, timings, started, dslr_recordings):
    distribution_boxes = Counter()
    distribution_images = Counter()
    if detection:
        for row in detection:
            if row["status"] != "accepted":
                continue
            document = "\n".join(row["_encoded"]) + "\n"
            relative = Path("datasets/processed/detection") / DETECTION / row["annotation_path"]
            destination = within(root, relative)
            if not destination.is_file() or destination.read_text(encoding="utf-8") != document:
                _atomic_write(destination, lambda stream: stream.write(document), mode="w")
            if destination.read_text(encoding="utf-8") != document:
                raise RuntimeError(f"Processed annotation verification failed: {relative}")
            row["processed_annotation"] = relative.as_posix()
            box_ids = [int(line.split()[0]) for line in row["_encoded"]]
            distribution_boxes.update(box_ids)
            distribution_images.update(set(box_ids))
    empty_rows = []
    ordered_empties = sorted(empties, key=sample_key)
    outcomes = empty_review_outcomes(ordered_empties, settings)
    for index, (row, outcome) in enumerate(zip(ordered_empties, outcomes, strict=True), 1):
        empty_rows.append({
            **row, "review_id": index, "review_outcome": outcome,
            "sheet": f"empty_labels_{(index - 1) // 24 + 1:02}.jpg",
        })
    for offset in range(0, len(empty_rows), 24):
        batch = empty_rows[offset:offset + 24]
        review_sheet(out / batch[0]["sheet"], [
            (row["dataset_id"], row["relative_source_path"], f'{row["review_id"]:03} {row["original_split"]}')
            for row in batch
        ], roots, settings["review_sheet_columns"])
    for status in ("accepted", "excluded", "held"):
        rows = sorted((row for row in classification + detection if row["status"] == status), key=sample_key)
        destination = meta if out.name == "phase_2_5" else out
        _write_csv(destination / f"clean_{status}.csv", rows, SAMPLE_FIELDS)
    group_fields = ("group_id", "dataset_id", "relative_source_path", "target_class_id",
                    "representative_dataset", "representative_path", "status", "selection_rationale", "decision_reason")
    _write_csv(out / "classification_exact_groups.csv", exact_class, group_fields)
    _write_csv(out / "detection_exact_groups.csv", exact_detection, group_fields)
    _write_csv(out / "annotation_corrections.csv", corrections,
               ("dataset_id", "relative_source_path", "annotation_path", "line", "class_id", "original", "corrected", "edge_movement"))
    _write_csv(out / "invalid_annotations.csv", invalid,
               ("dataset_id", "relative_source_path", "annotation_path", "line", "original", "reason"))
    _write_csv(out / "empty_label_review.csv", empty_rows, (*SAMPLE_FIELDS, "review_id", "review_outcome", "sheet"))
    _write_csv(out / "source_photograph_groups.csv", detection, SAMPLE_FIELDS)
    _write_csv(out / "source_aliases.csv", aliases, ("alias_a", "alias_b", "matching_origins"))
    evidence_fields = (*AUDIT_PAIR_FIELDS, "status", "secondary_evidence", "aligned_mean_rgb_error", "grouping_requirement")
    _write_csv(out / "cross_dataset_overlap.csv", cross, evidence_fields)
    confirmed = {
        row["source_path_a"] for row in cross if row["status"] == "confirmed_resized_pcb_dslr_recording"
    }
    confirmed_groups = {row["source_group_id"] for row in detection if row["relative_source_path"] in confirmed}
    filename_links = [
        {"tile_path": row["relative_source_path"], "source_group_id": row["source_group_id"],
         "pcb_dslr_path": dslr_recordings[key],
         "evidence": "source_group_supported_by_aligned_resize" if row["source_group_id"] in confirmed_groups
                     else "matching_recording_name_unverified"}
        for row in detection if (key := dslr_key(row)) and key in dslr_recordings
    ]
    _write_csv(out / "pcb_dslr_recording_links.csv", filename_links,
               ("tile_path", "source_group_id", "pcb_dslr_path", "evidence"))
    near_review_config = settings["near_thumbnail_review"]
    thumbnail_fingerprint = sha256("".join(
        "\0".join(row[key] for key in AUDIT_PAIR_FIELDS[:4]) + "\n" for row in review
    ).encode()).hexdigest()
    for index, row in enumerate(review, 1):
        if thumbnail_fingerprint != near_review_config["snapshot_sha256"]:
            row["thumbnail_observation"] = "pending_review"
        elif index in near_review_config["possible_different_views_of_same_object"]:
            row["thumbnail_observation"] = "possible_different_views_of_same_object"
        else:
            row["thumbnail_observation"] = "different_visible_subjects_or_arrangements_with_similar_background"
    _write_csv(out / "near_review_index.csv", review, (*evidence_fields, "thumbnail_observation"))
    leakage = [row for row in read_csv(audit / "existing_split_leakage.csv") if detection and row["dataset_a"] == DETECTION]
    if leakage:
        _write_csv(out / "original_split_leakage.csv", leakage, list(leakage[0]))
    accepted = [row for row in classification if row["status"] == "accepted"]
    classes = Counter(row["target_class_name"] for row in accepted)
    sources = Counter((row["dataset_id"], row["target_class_name"]) for row in accepted)
    class_distribution = [{"dataset_id": dataset, "class_name": name, "accepted_exact_unique": count}
                          for (dataset, name), count in sorted(sources.items())]
    _write_csv(out / "classification_distribution.csv", class_distribution,
               ("dataset_id", "class_name", "accepted_exact_unique"))
    names = yaml.safe_load((root / "configs/taxonomies.yaml").read_text(encoding="utf-8"))["detection_classes"]
    detection_distribution = [{"class_id": class_id, "class_name": name, "boxes": distribution_boxes[class_id],
                               "images": distribution_images[class_id]} for class_id, name in sorted(names.items())] if detection else []
    _write_csv(out / "detection_distribution.csv", detection_distribution, ("class_id", "class_name", "boxes", "images"))
    audit_exact = read_csv(audit / "exact_duplicates.csv")
    provenance = yaml.safe_load((meta / "curated_sources.yaml").read_text(encoding="utf-8"))
    original_classes = Counter(label for (dataset, _), label in accepted_input.items() if dataset in selected)
    summary = {
        "selected": sorted(selected), "classification_original_candidates_by_id": original_classes,
        "classification": distribution(classification), "classification_exact_unique_by_class": classes,
        "classification_exact_group_count": len({row["group_id"] for row in exact_class}),
        "classification_excluded_exact": sum(row["reason"] == "byte_identical_to_representative" for row in classification),
        "classification_reasons": Counter(row["reason"] for row in classification),
        "detection": distribution(detection), "detection_reasons": Counter(row["reason"] for row in detection),
        "detection_exact_group_count": len({row["group_id"] for row in exact_detection}),
        "input_annotation_rows": annotation_counts["input_rows"], "corrected_rows": len(corrections),
        "remaining_invalid_rows": len(invalid), "accepted_annotation_rows": sum(distribution_boxes.values()),
        "empty_labels_held": len(empties), "empty_label_thumbnail_review": Counter(outcomes),
        "source_photograph_groups": len({row["source_group_id"] for row in detection} - {""}),
        "accepted_source_photograph_groups": len({row["source_group_id"] for row in detection if row["status"] == "accepted"} - {""}),
        "original_split_leakage_pairs": len(leakage), "near_evidence": near,
        "secondary_pair_verification": verification,
        "near_thumbnail_review": Counter(row["thumbnail_observation"] for row in review),
        "secondary_cache": {"hits": cache["hits"], "misses": cache["misses"]},
        "cross_dataset_candidates": Counter(" / ".join(sorted({row["dataset_a"], row["dataset_b"]})) for row in cross),
        "pcb_dslr_filename_linked_groups": len({row["source_group_id"] for row in filename_links}),
        "pcb_dslr_filename_linked_tiles": len(filename_links),
        "audit_exact_pairs": len(audit_exact),
        "audit_etid_exact_pairs": sum(row["relation"] == "etid_v1_vs_etid_v2" for row in audit_exact),
        "detection_distribution": detection_distribution,
    }
    timings["writing_outputs"] = perf_counter() - (started + sum(timings.values()))
    timings["total"] = perf_counter() - started
    summary["timings_seconds"] = timings
    _write_json(out / "summary.json", summary)
    lines = ["# Phase 2.5 dataset cleaning", "", "Counts distinguish duplicate pairs, groups, and excluded samples.",
             "Accepted classification counts are SHA-256 unique. Near candidates remain review edges.",
             "Source photograph groups describe crop families. Physical-board identity remains unresolved.",
             "Original split values are retained as provenance. No new splits are assigned.",
             "", "## Classification and detection summaries", ""]
    lines.extend(f"- {name.replace('_', ' ')} — {value}" for name, value in summary.items() if name != "detection_distribution")
    lines.extend(["", "See classification_distribution.csv and detection_distribution.csv for class counts.",
                  "The three candidate manifests are under datasets/metadata for a complete run.",
                  "", "## Remaining readiness blockers", "",
                  "- Empty-label thumbnails were triaged into background candidates, possible unlabelled components, "
                  "and ambiguous content when reviewed snapshot fingerprints matched. All remain held pending "
                  "full-resolution negative or annotation decisions.",
                  "- Review conflicting exact annotation sets and ambiguous classification labels.",
                  "- classification_label_review.csv indexes representative held-class samples. Its sheet names refer to "
                  "reports/phase_2_4/contact_sheets/.",
                  "- Review remaining near-candidate edges conservatively and keep verified source groups together.",
                  "- Confirmed resized PCB DSLR recordings are cross-dataset overlap. Review unresolved crop-to-full-image "
                  "relationships and establish physical-board independence before evaluation.",
                  f"- {provenance[DETECTION]['unresolved_provenance']} {provenance[DETECTION]['commercial_use_and_redistribution']}",
                  "- PCB DSLR is separate. Author-rendered overlay comparison remains pending for local rows. "
                  "Retain the coordinate convention in curated_sources.yaml and preserve non-commercial research terms.",
                  "- Resolve upstream rights and source licensing before unsupported use or redistribution.", ""])
    _atomic_write(out / "report.md", lambda stream: stream.write("\n".join(lines)), mode="w")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())

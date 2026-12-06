"""Read-only checks of published split manifests and their underlying files."""

from collections import Counter, defaultdict
from contextlib import closing, nullcontext
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from reclaim_ai.config import _read_yaml
from reclaim_ai.logging_utils import flush_logger
from reclaim_ai.taxonomy import read_csv
from .cleaning import correct_box, sample_key
from .discovery import discover_dataset, load_dataset_specs, yolo_path_key
from .image_inspection import inspect_image
from .models import FileEntry
from .pipeline import _image_config_fingerprint
from .splitting import SPLITS, recording_board, require_accepted, stable_id, validate_assignments

DETECTION = "pcb_component_hr"
EXTERNAL = "pcb_dslr"
TASKS = ("classification", "detection")


def source_file(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path escapes its declared source")
    return path


def check_image(cache, spec, relative, path, fingerprint, stats, refresh_limit):
    stat = path.stat()
    payload = None
    if cache:
        hit = cache.execute("""SELECT payload_json FROM image_cache
            WHERE dataset_id=? AND relative_path=? AND size_bytes=? AND mtime_ns=? AND config_fingerprint=?""",
                            (spec.dataset_id, relative, stat.st_size, stat.st_mtime_ns, fingerprint)).fetchone()
        if hit:
            payload = json.loads(hit[0])
    if payload is None:
        stats["misses"] += 1
        if stats["rechecked"] >= refresh_limit:
            raise ValueError("Image cache miss exceeded bounded recheck limit; refresh the audit intentionally")
        stats["rechecked"] += 1
        payload = inspect_image(FileEntry(path, relative, stat.st_size, stat.st_mtime_ns))
        current = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
            raise ValueError("Image changed during verification")
    else:
        stats["hits"] += 1
    if not payload["readable"]:
        raise ValueError("Image failed readability verification")
    return payload["sha256"]


def check_annotations(raw, derived, class_names, tolerance, correction_records):
    content = derived.read_bytes()
    encoded, corrections = [], {}
    for index, line in enumerate(raw.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.strip():
            output, original, movement = correct_box(line, class_names, tolerance)
            encoded.append(output)
            if movement:
                corrections[index] = (original, output, movement)
    if corrections != correction_records:
        raise ValueError("Raw annotations disagree with the Phase 2.5 corrections ledger")
    derived_lines = content.decode("utf-8-sig").splitlines()
    if not derived_lines or derived_lines != encoded or len(set(derived_lines)) != len(derived_lines):
        raise ValueError("Derived YOLO labels are missing, duplicated, or inconsistent with the raw labels")
    counts = Counter(int(correct_box(line, class_names, Decimal(0))[0].split()[0]) for line in derived_lines)
    return counts, hashlib.sha256(content).hexdigest(), len(corrections)


def check_relationships(edges, assignments):
    crossings, issues = Counter(), []
    confirmed = credible = mismatched = 0
    for edge in edges:
        ids = [edge[f"accepted_sample_id_{side}"] for side in ("a", "b")]
        splits = [assignments.get(ident, "") for ident in ids]
        if any(ident and ident not in assignments for ident in ids):
            mismatched += 1
        crossing = all(split in SPLITS for split in splits) and splits[0] != splits[1]
        strength = edge["strength"]
        if crossing:
            crossings[strength] += 1
            confirmed += strength.startswith("confirmed")
            credible += strength.startswith("credible")
        if splits != [edge["assigned_split_a"], edge["assigned_split_b"]] or str(crossing) != edge["crosses_assigned_splits"]:
            mismatched += 1
    if mismatched:
        issues.append(f"{mismatched} relationship bindings or archived flags disagree with the split manifests")
    if confirmed or credible:
        issues.append(f"{confirmed} confirmed and {credible} credible relationships cross splits")
    return {"edges": len(edges), "confirmed_crossings": confirmed, "credible_crossings": credible,
            "crossings_by_strength": dict(crossings), "weak_edges": sum(
                row["strength"].startswith("weak") for row in edges), "issues": issues}


def label_inventory(spec, root, accepted):
    discovery = discover_dataset(spec)
    images = {yolo_path_key(item["path"], spec.root, "images")[:2] for item in discovery.images}
    labels = {yolo_path_key(entry.path, spec.root, "labels")[:2] for entry in discovery.annotation_files}
    expected = {source_file(root, row["processed_annotation"]) for row in accepted.values()
                if row["dataset_id"] == DETECTION and row["processed_annotation"]}
    folder = root / "datasets/processed/detection" / DETECTION
    actual = set(folder.rglob("*.txt"))
    return {"raw_unpaired_images": len(images-labels), "raw_orphan_labels": len(labels-images),
            "missing_derived_labels": len(expected-actual), "orphan_derived_labels": len(actual-expected),
            "raw_scan_errors": len(discovery.scan_errors)}


def verify_cv(project, split_dir, report_dir, logger, refresh_limit):
    root = project.project_root
    metadata = root / "datasets/metadata"
    cleaning = root / "reports/phase_2_5"
    taxa = _read_yaml(root / "configs/taxonomies.yaml")
    split_cfg = _read_yaml(root / "configs/dataset_splitting.yaml")
    cleaning_cfg = _read_yaml(root / "configs/dataset_cleaning.yaml")
    tolerance = Decimal(cleaning_cfg["boundary_tolerance"])
    specs = {spec.dataset_id: spec for spec in load_dataset_specs(root, root / "configs/dataset_audit.yaml")}
    fingerprints = {name: _image_config_fingerprint(spec) for name, spec in specs.items()}
    audit = {sample_key(row): row for row in read_csv(metadata / "dataset_manifest.csv")}
    accepted = {sample_key(row): row for row in read_csv(metadata / "clean_accepted.csv")}
    disallowed = {sample_key(row) for file in (metadata/"clean_excluded.csv", metadata/"clean_held.csv",
                                               split_dir/"held.csv", split_dir/"quarantined.csv")
                  for row in read_csv(file)}
    corrections = defaultdict(dict)
    for row in read_csv(cleaning / "annotation_corrections.csv"):
        corrections[sample_key(row)][int(row["line"])] = (
            row["original"], row["corrected"], Decimal(row["edge_movement"]))
    previous = json.loads((report_dir/"summary.json").read_text(encoding="utf-8"))
    expected_counts = {(row["task"], row["split"]): row["images"] for row in previous["balance"]}
    signature = stable_id(str(split_cfg["schema_version"]), str(split_cfg["seed"]),
                          *(str(split_cfg["ratios"][name]) for name in SPLITS))[:10]
    expected_version = f"phase_2_6_v{split_cfg['schema_version']}_{signature}"
    scope = previous.get("scope")
    supported_scope = scope in (None, [], {}) or scope == {"classification_source": "etid_v2"}
    version_consistent = previous["version"] == split_dir.name == expected_version and supported_scope
    if not version_consistent:
        logger.warning("Split version disagrees with the full configured split")
    cache_path = ((project.workspace_root / "preprocessing_cache" if project.workspace_root
                   else root / ".cache") / "dataset_audit/audit_cache.sqlite3")
    # A checkpointed audit cache can be read without creating WAL sidecars on the SSD.
    wal = cache_path.with_name(cache_path.name + "-wal")
    immutable = not wal.is_file() or wal.stat().st_size == 0
    cache_uri = cache_path.as_uri() + ("?mode=ro&immutable=1" if immutable else "?mode=ro")
    cache_context = (closing(sqlite3.connect(cache_uri, uri=True)) if cache_path.is_file()
                     else nullcontext(None))
    stats = Counter()
    counts, errors, active = {}, defaultdict(list), []
    seen_keys = set()
    capture_blocks = {}
    with cache_context as cache:
        for task in TASKS:
            started = time.monotonic()
            counts[task] = {}
            logger.info("Verify %s manifests", task)
            for split in SPLITS:
                rows = read_csv(split_dir/f"{task}_{split}.csv")
                classes, boxes, sources = Counter(), Counter(), Counter()
                for index, row in enumerate(rows, 1):
                    key = sample_key(row)
                    try:
                        clean, audited, spec = accepted[key], audit[key], specs[key[0]]
                        require_accepted(clean, audited, disallowed)
                        if (key in seen_keys or row["sample_id"] != stable_id(*key) or row["split"] != split
                                or row["task"] != task or row["review_status"] != "provisional_accepted"
                                or clean["sha256"] != row["image_sha256"] or key[0] == EXTERNAL
                                or (task == "classification" and scope == {"classification_source": "etid_v2"}
                                    and key[0] != "etid_v2")
                                or (task == "detection") != (key[0] == DETECTION)
                                or row["exact_group_id"] != clean["exact_group_id"]):
                            raise ValueError("Manifest identity, split, or acceptance disagrees with Phase 2.5")
                        image = source_file(spec.root, key[1])
                        if Path(row["image_path"]).resolve() != image:
                            raise ValueError("Manifest image path disagrees with source path")
                        digest = check_image(cache, spec, key[1], image, fingerprints[key[0]], stats, refresh_limit)
                        if digest != row["image_sha256"]:
                            raise ValueError("Image checksum changed since the split")
                        if task == "classification":
                            idx = int(row["canonical_class_id"])
                            if (taxa["classification_classes"].get(idx) != row["canonical_class_name"]
                                    or str(idx) != clean["target_class_id"]):
                                raise ValueError("Canonical classification mapping mismatch")
                            if key[0] in split_cfg["classification_source_class_blocks"]:
                                block = (key[0], clean["original_class"])
                                if capture_blocks.setdefault(block, split) != split:
                                    raise ValueError("Conservative source-class capture block crosses splits")
                            classes[idx] += 1
                        else:
                            if (not row["source_group_id"] or row["source_group_id"] != clean["source_group_id"]
                                    or row["original_annotation_path"] != clean["annotation_path"]
                                    or row["derived_annotation_path"] != clean["processed_annotation"]):
                                raise ValueError("Annotation paths or source-photo group mismatch")
                            raw = source_file(spec.root, row["original_annotation_path"])
                            derived = source_file(root, row["derived_annotation_path"])
                            if (not derived.is_relative_to(root/"datasets/processed/detection"/DETECTION)
                                    or yolo_path_key(image, spec.root, "images")[:2] !=
                                    yolo_path_key(raw, spec.root, "labels")[:2]):
                                raise ValueError("Image-label pairing mismatch")
                            label_counts, checksum, corrected = check_annotations(
                                raw, derived, taxa["detection_classes"], tolerance, corrections[key])
                            if (checksum != row["annotation_sha256"] or
                                    ";".join(map(str, sorted(label_counts))) != row["detection_class_ids"]):
                                raise ValueError("Derived label hash or canonical class IDs changed")
                            stats["corrected_rows_verified"] += corrected
                            classes.update(label_counts.keys())
                            boxes.update(label_counts)
                        seen_keys.add(key)
                        sources[key[0]] += 1
                    except (ValueError, OSError, KeyError) as exc:
                        errors[task].append(f"{key}: {exc}")
                    finally:
                        active.append(row)
                    if index % 1000 == 0 or index == len(rows):
                        logger.info("%s %s %d/%d files, cache hits %d misses %d, issues %d",
                                    task, split, index, len(rows), stats["hits"], stats["misses"], len(errors[task]))
                        flush_logger(logger)
                missing = set(taxa[f"{task}_classes"]) - classes.keys()
                if missing or len(rows) != expected_counts.get((task, split)):
                    errors[task].append(f"{split} split size or class coverage differs; missing={sorted(missing)}")
                counts[task][split] = {"images": len(rows), "class_images": dict(sorted(classes.items())),
                                      "boxes": dict(sorted(boxes.items())), "sources": dict(sources)}
            logger.info("%s verification completed in %.3fs", task, time.monotonic()-started)
            flush_logger(logger)
        external = read_csv(split_dir/"external_ic_candidates.csv")
        boards = set()
        external_ids = set()
        quarantine_boards = {row["physical_board_group_id"] for row in read_csv(split_dir/"quarantined.csv")
                             if row["dataset_id"] == EXTERNAL}
        training_boards = {row["physical_board_group_id"] for row in active if row["physical_board_group_id"]}
        active_hashes = {row["image_sha256"] for row in active}
        for row in external:
            key = sample_key(row)
            try:
                spec = specs[EXTERNAL]
                image = source_file(spec.root, key[1])
                if key[0] != EXTERNAL or key in disallowed or row["split"] != "external_ic_candidate":
                    raise ValueError("Invalid external dataset membership")
                board = recording_board(audit, key)
                if (board != row["physical_board_group_id"] or board in quarantine_boards or board in training_boards
                        or row["sample_id"] != stable_id(*key) or row["sample_id"] in external_ids):
                    raise ValueError("External board overlaps a recorded training/quarantine identity or has invalid IDs")
                if audit[key]["annotation_path"] != row["original_annotation_path"] or row["derived_annotation_path"]:
                    raise ValueError("External data no longer uses original IC-only annotations")
                digest = check_image(cache, spec, key[1], image, fingerprints[EXTERNAL], stats, refresh_limit)
                label = source_file(spec.root, row["original_annotation_path"])
                with label.open("rb") as stream:
                    source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != row["image_sha256"] or digest in active_hashes or source_hash != row["annotation_sha256"]:
                    raise ValueError("External image or label changed or exactly overlaps training")
                boards.add(board)
                external_ids.add(row["sample_id"])
            except (ValueError, OSError, KeyError) as exc:
                errors["external_ic"].append(f"{key}: {exc}")
    result = {"counts": counts, "task_issues": dict(errors), "split_version_consistent": version_consistent,
              "cache_path": str(cache_path), "cache": {k: stats[k] for k in ("hits", "misses", "rechecked")},
              "corrected_rows_verified": stats["corrected_rows_verified"], "external_candidates": len(external),
              "external_boards": len(boards), "external_quarantined_boards": previous["external_quarantined_boards"],
              "external_confirmed_overlap_boards": previous["external_confirmed_overlap_boards"],
              "rare_detection_classes": {
                  split: {idx: counts["detection"][split]["class_images"].get(idx, 0)
                          for idx in split_cfg["rare_detection_ids"]} for split in SPLITS},
              "label_inventory": label_inventory(specs[DETECTION], root, accepted)}
    try:
        result["identity_groups"] = validate_assignments(active, disallowed)
    except ValueError as exc:
        result["identity_groups"] = {"error": str(exc)}
    assignments = {row["sample_id"]: row["split"] for row in active}
    for filename, state in (("held.csv", "held"), ("quarantined.csv", "quarantine")):
        for row in read_csv(split_dir/filename):
            if row["split"] != state or row["sample_id"] in assignments:
                result["identity_groups"] = {"error": "Held or quarantined identity disagrees with split assignments"}
            else:
                assignments[row["sample_id"]] = state
    result["relationships"] = check_relationships(read_csv(report_dir/"relationship_review.csv"), assignments)
    return result


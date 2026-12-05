"""Build provisional group-aware splits from Phase 2.5 manifests and evidence."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
import logging
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image, ImageDraw
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclaim_ai.config import load_config
from reclaim_ai.dataset_audit.cleaning import correct_box, sample_key
from reclaim_ai.dataset_audit.discovery import load_dataset_specs
from reclaim_ai.dataset_audit.outputs import _atomic_write, _write_csv, _write_json
from reclaim_ai.dataset_audit.pipeline import AuditProgress
from reclaim_ai.dataset_audit.splitting import (
    Groups, SPLITS, assign, group_features, join_features, recording_board,
    require_accepted, stable_id, validate_assignments,
)
from reclaim_ai.logging_utils import configure_logging
from reclaim_ai.taxonomy import read_csv


DETECTION = "pcb_component_hr"
EXTERNAL = "pcb_dslr"
FIELDS = (
    "sample_id", "task", "dataset_id", "relative_source_path", "image_path",
    "original_annotation_path", "derived_annotation_path", "canonical_class_id",
    "canonical_class_name", "detection_class_ids", "source_group_id",
    "physical_board_group_id", "board_link_evidence", "group_id", "exact_group_id",
    "split", "assignment_rationale", "image_sha256", "annotation_sha256",
    "review_status", "licence_readiness", "original_split",
)


def stage(logger, name, total):
    result = AuditProgress(logger, "phase_2_6", name, total)
    result.update(0, force=True)
    return result


def resolve_under(root, relative):
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Path escapes its source root: {relative}")
    return result


def annotation_features(path, class_names):
    """Fingerprint derived text and enforce strict geometry on its serialized rows."""
    content = path.read_bytes()
    lines = [line for line in content.decode("utf-8-sig").splitlines() if line.strip()]
    valid = [correct_box(line, class_names, Decimal(0))[0] for line in lines]
    if not valid or len(set(valid)) != len(valid):
        raise ValueError(f"Empty or repeated derived annotations require review: {path}")
    return Counter(int(line.split()[0]) for line in valid), sha256(content).hexdigest()


def board_evidence(audit, cleaning):
    links = defaultdict(set)
    quarantine = defaultdict(set)
    known = set()
    for row in read_csv(cleaning / "pcb_dslr_recording_links.csv"):
        board = recording_board(audit, (EXTERNAL, row["pcb_dslr_path"]))
        links[row["source_group_id"]].add(board)
        quarantine[board].add("credible_matching_recording_name")
    cross = read_csv(cleaning / "cross_dataset_overlap.csv")
    for row in cross:
        for side in ("a", "b"):
            key = row[f"dataset_{side}"], row[f"source_path_{side}"]
            if key[0] != EXTERNAL:
                continue
            board = recording_board(audit, key)
            if row["status"] == "confirmed_resized_pcb_dslr_recording":
                known.add(board)
                quarantine[board].add("confirmed_resized_recording")
            else:
                quarantine[board].add("unresolved_crop_to_full_image_candidate")
    return links, quarantine, known, cross


def row_base(row, roots, task):
    key = sample_key(row)
    licence = {
        DETECTION: "research_use_terms_upstream_image_rights_unverified",
        EXTERNAL: "non_commercial_research_terms",
        "laptop_components_v4": "published_release_cc_by_4_0_local_snapshot_matching_pending",
    }.get(key[0], "upstream_licence_verification_pending")
    return {
        **row, "task": task, "sample_id": stable_id(*key),
        "image_path": resolve_under(roots[key[0]], key[1]).as_posix(),
        "image_sha256": row["sha256"], "licence_readiness": licence,
        "original_annotation_path": row.get("annotation_path", ""),
        "derived_annotation_path": row.get("processed_annotation", ""),
        "canonical_class_id": row.get("target_class_id", ""),
        "canonical_class_name": row.get("target_class_name", ""),
    }


def sample_records(root, metadata, audit, roots, taxonomy, settings, links, known, logger):
    excluded = read_csv(metadata / "clean_excluded.csv")
    held = read_csv(metadata / "clean_held.csv")
    disallowed = {sample_key(row) for row in excluded + held}
    accepted = read_csv(metadata / "clean_accepted.csv")
    progress = stage(logger, "validate_cleaned_inputs", len(accepted))
    samples = {}
    by_hash = {}
    ambiguous_groups = set()
    for index, row in enumerate(accepted, 1):
        key = sample_key(row)
        require_accepted(row, audit[key], disallowed)
        if key in samples or (row["sha256"] in by_hash and by_hash[row["sha256"]][0] == key[0]):
            raise ValueError(f"Phase 2.5 accepted exact-identity invariant failed: {key}")
        task = "detection" if key[0] == DETECTION else "classification"
        data = row_base(row, roots, task)
        if task == "detection":
            if not row["source_group_id"] or not row["processed_annotation"]:
                raise ValueError(f"Missing derived label or source group: {key}")
            expected_label = Path("datasets/processed/detection") / DETECTION / row["annotation_path"]
            if Path(row["processed_annotation"]) != expected_label:
                raise ValueError(f"Derived label path does not match its source label: {key}")
            path = resolve_under(root / "datasets/processed/detection", expected_label.relative_to("datasets/processed/detection"))
            data["_boxes"], data["annotation_sha256"] = annotation_features(path, taxonomy["detection_classes"])
            data["detection_class_ids"] = ";".join(map(str, sorted(data["_boxes"])))
            boards = links.get(row["source_group_id"], set())
            if len(boards) == 1:
                board = next(iter(boards))
                data["physical_board_group_id"] = board
                data["board_link_evidence"] = (
                    "confirmed_board_recording_or_compatible_filename_link" if board in known
                    else "credible_recording_name_only"
                )
            elif len(boards) > 1:
                ambiguous_groups.add(row["source_group_id"])
        else:
            if taxonomy["classification_classes"].get(int(row["target_class_id"])) != row["target_class_name"]:
                raise ValueError(f"Canonical class disagreement: {key}")
            if key[0] in settings["classification_source_class_blocks"]:
                data["_capture_block"] = f'{key[0]}:{row["original_class"]}'
        by_hash.setdefault(row["sha256"], key)
        samples[key] = data
        progress.update(index)
    progress.update(len(accepted), force=True)
    return samples, by_hash, disallowed, held, ambiguous_groups


def pair_keys(row):
    return tuple((row[f"dataset_{side}"], row[f"source_path_{side}"]) for side in ("a", "b"))


def detection_alias_candidate(keys, audit, distance, settings):
    """A narrow filename and crop-origin corroboration rule for tile aliases."""
    if any(key[0] != DETECTION for key in keys) or distance > settings["maximum_phash_distance"]:
        return None
    first, second = (audit[key] for key in keys)
    a, b = first["source_photo_key"], second["source_photo_key"]
    suffix = a.partition("__")[2]
    if not suffix or a == b or suffix != b.partition("__")[2]:
        return None
    left = tuple(int(first[col]) for col in ("tile_x", "tile_y"))
    right = tuple(int(second[col]) for col in ("tile_x", "tile_y"))
    if max(abs(x-y) for x, y in zip(left, right, strict=True)) > settings["maximum_origin_difference_px"]:
        return None
    return ((a, b), (left, right)) if a < b else ((b, a), (right, left))


def evidence_groups(samples, by_hash, audit, cleaning, cross, settings, ambiguous_groups):
    groups = Groups(samples)
    join_features(groups, samples, ("image_sha256", "exact_group_id", "source_group_id", "source_photo_key",
                                    "physical_board_group_id", "_capture_block"))
    soft = Groups(samples)
    observed = {
        tuple(sorted(pair_keys(row))): row["thumbnail_observation"]
        for row in read_csv(cleaning / "near_review_index.csv")
    }
    events = []
    alias_candidates = defaultdict(list)
    quarantine = defaultdict(set)
    soft_members = set()
    for key, row in samples.items():
        if row["source_group_id"] in ambiguous_groups:
            quarantine[key].add("conflicting_dslr_recording_name_links")
    for row in cross:
        keys = pair_keys(row)
        if {key[0] for key in keys} & {EXTERNAL} or row["status"] != "unresolved_cross_dataset":
            continue
        for key in keys:
            if representative := by_hash.get(audit[key]["sha256"]):
                quarantine[representative].add("unresolved_cross_task_image_relationship")
    with (cleaning / "near_duplicate_verification.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            keys = pair_keys(row)
            left, right = (by_hash.get(audit[key]["sha256"]) for key in keys)
            observation = observed.get(tuple(sorted(keys)), "")
            strength = "weak_phash_only_or_pixel_difference"
            if row["status"] in {"confirmed_identical_decoded_pixels_review_only", "confirmed_resized_pcb_dslr_recording"}:
                strength = "confirmed_image_relationship"
                if left and right:
                    groups.join(left, right)
            elif observation == "possible_different_views_of_same_object":
                strength = "credible_reviewed_same_object_candidate"
                if left and right:
                    soft.join(left, right)
                    soft_members.update((left, right))
                elif left or right:
                    quarantine[left or right].add("credible_same_object_has_unresolved_endpoint")
            elif observation.startswith("different_visible"):
                strength = "weak_reviewed_similar_background"
            elif row["status"] == "unresolved_cross_dataset":
                strength = "unresolved_cross_dataset"
            index = len(events)
            events.append((row, left, right, strength))
            alias = detection_alias_candidate(keys, audit, int(row["hamming_distance"]), settings["detection_alias_evidence"])
            if alias:
                pair, origins = alias
                alias_candidates[pair].append((index, origins))
    by_stem = defaultdict(set)
    for key, data in samples.items():
        if key[0] == DETECTION:
            by_stem[data["source_photo_key"]].add(groups.find(key))
    alias_rows = []
    minimum = settings["detection_alias_evidence"]["minimum_distinct_matching_origins"]
    for (a, b), matches in sorted(alias_candidates.items()):
        distinct = min(len({origins[side] for _, origins in matches}) for side in (0, 1))
        members = sorted(by_stem[a] | by_stem[b])
        if distinct >= minimum:
            decision = "credible_repeated_matching_crop_alias"
            for member in members[1:]:
                groups.join(members[0], member)
        elif by_stem[a] and by_stem[b] and len({groups.find(key) for key in members}) == 1:
            decision = "credible_crop_alias_already_grouped"
        else:
            decision = "credible_single_crop_alias_quarantined"
            for key in members:
                quarantine[key].add("same_named_photo_single_crop_match_needs_review")
        for index, _ in matches:
            row, left, right, _ = events[index]
            events[index] = row, left, right, decision
        alias_rows.append({"source_photo_a": a, "source_photo_b": b, "matching_origins": distinct,
                           "decision": decision})
    candidates = defaultdict(list)
    for key in sorted(soft_members):
        candidates[soft.find(key)].append(key)
    for component in candidates.values():
        labels = {(samples[key]["task"], samples[key]["canonical_class_id"]) for key in component}
        if len(component) > settings["max_review_component_samples"] or len(labels) != 1:
            for key in component:
                quarantine[key].add("credible_component_not_safe_to_merge")
        else:
            for key in component[1:]:
                groups.join(component[0], key)
    components = defaultdict(list)
    for key in sorted(samples):
        components[groups.find(key)].append(key)
    active = {}
    for members in components.values():
        group = stable_id(*(samples[key]["sample_id"] for key in members))
        reasons = sorted({reason for key in members for reason in quarantine.get(key, ())})
        for key in members:
            samples[key]["group_id"] = group
            if reasons:
                samples[key].update(split="quarantine", review_status="quarantined_pending_review",
                                    assignment_rationale=";".join(reasons))
        if not reasons:
            active[group] = members
    return active, events, alias_rows


def external_rows(audit, roots, quarantine, accepted_hashes):
    rows = []
    for key, row in sorted(audit.items()):
        if key[0] != EXTERNAL or row["image_type"] != "photograph":
            continue
        board = recording_board(audit, key)
        if row["sha256"] in accepted_hashes:
            quarantine[board].add("confirmed_exact_hash_overlap")
        data = row_base(row, roots, "external_ic")
        label = resolve_under(roots[EXTERNAL], row["annotation_path"]) if row["annotation_path"] else None
        digest = sha256(label.read_bytes()).hexdigest() if label and label.is_file() else ""
        if row["is_readable"] != "True" or not digest:
            quarantine[board].add("unreadable_or_unannotated_recording")
        data.update(physical_board_group_id=board, detection_class_ids="3", group_id=stable_id(board),
                    source_group_id=stable_id(*key), annotation_sha256=digest)
        rows.append(data)
    for row in rows:
        reasons = quarantine.get(row["physical_board_group_id"])
        row.update(
            split="quarantine" if reasons else "external_ic_candidate",
            review_status="external_overlap_quarantine" if reasons else "external_eligibility_pending",
            assignment_rationale=";".join(sorted(reasons)) if reasons else "pending_source_independence_and_overlay_verification",
        )
    return rows


def relationship_reports(events, samples):
    rows = []
    for evidence, left, right, strength in events:
        a = samples[left]["split"] if left else ""
        b = samples[right]["split"] if right else ""
        crossing = a in SPLITS and b in SPLITS and a != b
        if crossing and (strength == "confirmed_image_relationship" or strength.startswith("credible_")):
            raise ValueError("Confirmed or credible identity crosses splits.")
        rows.append({
            **evidence, "strength": strength, "assigned_split_a": a, "assigned_split_b": b,
            "accepted_sample_id_a": samples[left]["sample_id"] if left else "",
            "accepted_sample_id_b": samples[right]["sample_id"] if right else "",
            "crosses_assigned_splits": crossing,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", help="Export an objective or source from the global assignments.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and assign in memory without writing outputs.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ratios", nargs=3, type=float, metavar=("TRAIN", "VAL", "TEST"))
    args = parser.parse_args()
    started = perf_counter()
    config = load_config()
    root = config.project_root
    metadata = root / "datasets/metadata"
    cleaning = root / "reports/phase_2_5"
    settings = yaml.safe_load((root / "configs/dataset_splitting.yaml").read_text(encoding="utf-8"))
    taxonomy = yaml.safe_load((root / "configs/taxonomies.yaml").read_text(encoding="utf-8"))
    provenance = yaml.safe_load((metadata / "curated_sources.yaml").read_text(encoding="utf-8"))
    if (list(sorted(taxonomy["classification_classes"])) != list(range(4))
            or list(sorted(taxonomy["detection_classes"])) != list(range(13))
            or set(settings["rare_detection_ids"]) != set(taxonomy["rare_detection_ids"])):
        raise ValueError("Taxonomy and splitting configuration disagree.")
    specs = load_dataset_specs(root, root / "configs/dataset_audit.yaml")
    roots = {spec.dataset_id: spec.root for spec in specs if not spec.inactive_reason}
    selections = set(args.dataset or ())
    if selections - (set(roots) | {"classification", "detection", "external_ic"}):
        parser.error(f"Unsupported dataset selection: {sorted(selections - set(roots))}")
    seed = args.seed if args.seed is not None else settings["seed"]
    ratios = dict(zip(SPLITS, args.ratios, strict=True)) if args.ratios else settings["ratios"]
    logger = configure_logging(config) if not args.dry_run else logging.getLogger("split_dry_run")
    audit = {sample_key(row): row for row in read_csv(metadata / "dataset_manifest.csv")}
    timings = {}
    links, board_quarantine, known, cross = board_evidence(audit, cleaning)
    samples, by_hash, disallowed, held, ambiguous = sample_records(
        root, metadata, audit, roots, taxonomy, settings, links, known, logger,
    )
    timings["input_validation"] = perf_counter() - started
    checkpoint = perf_counter()
    active, events, aliases = evidence_groups(
        samples, by_hash, audit, cleaning, cross, settings, ambiguous,
    )
    external = external_rows(audit, roots, board_quarantine, by_hash)
    features = {group: group_features(members, samples) for group, members in active.items()}
    timings["evidence_and_grouping"] = perf_counter() - checkpoint
    print(f"Constructed {len(active):,} assignable groups from {len(samples):,} accepted input samples.", flush=True)
    checkpoint = perf_counter()
    ticker = stage(logger, "group_assignment", len(active))
    assignment, gaps = assign(features, ratios, seed, set(settings["rare_detection_ids"]), ticker.update)
    ticker.update(len(active), force=True)
    for group, members in active.items():
        for key in members:
            samples[key].update(split=assignment[group], review_status="provisional_accepted",
                                assignment_rationale="balanced_group_assignment")
    timings["assignment"] = perf_counter() - checkpoint
    checkpoint = perf_counter()
    assigned = [row for row in samples.values() if row["split"] in SPLITS]
    validation = validate_assignments(assigned, disallowed)
    validation["cross_split_confirmed_or_credible_relationships"] = 0
    validation["invalid_accepted_detection_boxes"] = 0
    validation["held_or_excluded_assigned"] = 0
    relationships = relationship_reports(events, samples)
    if len(assigned) + sum(row["split"] == "quarantine" for row in samples.values()) != len(samples):
        raise ValueError("Accepted input count does not reconcile with assignments and quarantine.")
    timings["leakage_validation"] = perf_counter() - checkpoint
    print(f"Validated {len(assigned):,} assignments. Confirmed identity crossings: 0.", flush=True)
    if args.dry_run:
        print("Dry-run totals " + json.dumps(Counter(row["split"] for row in samples.values()), sort_keys=True), flush=True)
        return 0

    def selected(row):
        return not selections or row["task"] in selections or row["dataset_id"] in selections

    signature = stable_id(str(settings["schema_version"]), str(seed), *(str(ratios[name]) for name in SPLITS))[:10]
    version = f'phase_2_6_v{settings["schema_version"]}_{signature}'
    if selections:
        version += "_" + "_".join(sorted(selections))
    out = root / "reports/phase_2_6" / version
    dest = metadata / version
    _write_csv(out / "additional_detection_alias_evidence.csv", aliases,
               ("source_photo_a", "source_photo_b", "matching_origins", "decision"))
    selected_assigned = [row for row in assigned if selected(row)]
    selected_external = [row for row in external if selected(row)]
    quarantine = [row for row in [*samples.values(), *external] if row["split"] == "quarantine" and selected(row)]
    held_rows = [
        dict(row_base(row, roots, "detection" if row["dataset_id"] == DETECTION else "classification"),
             split="held", review_status="phase_2_5_held", assignment_rationale=row["reason"])
        for row in held
    ]
    write_reports(out, dest, selected_assigned, selected_external, quarantine,
                  [row for row in held_rows if selected(row)], relationships, validation, gaps,
                  taxonomy, settings, seed, ratios, provenance, timings, started, selections)
    print(f"Provisional manifests written to {dest}", flush=True)
    return 0


def write_reports(out, dest, assigned, external, quarantine, held, relationships,
                  validation, gaps, taxonomy, settings, seed, ratios, provenance, timings, started, selections):
    checkpoint = perf_counter()

    def write_manifest(name, rows):
        _write_csv(dest / f"{name}.csv", sorted(rows, key=sample_key), FIELDS)

    def table(name, rows, fields):
        _write_csv(out / f"{name}.csv", rows, fields)

    split_rows = defaultdict(list)
    for row in assigned:
        split_rows[row["task"], row["split"]].append(row)
    external_candidates = [row for row in external if row["split"] == "external_ic_candidate"]
    write_manifest("external_ic_candidates", external_candidates)
    write_manifest("quarantined", quarantine)
    write_manifest("held", held)
    balance, distributions, classes, group_sizes = [], [], [], []
    for task in ("classification", "detection"):
        total = sum(len(split_rows[task, name]) for name in SPLITS)
        for name in SPLITS:
            rows = split_rows[task, name]
            write_manifest(f"{task}_{name}", rows)
            if not total:
                continue
            sizes = Counter(row["group_id"] for row in rows)
            group_sizes.extend({"task": task, "split": name, "samples": size, "groups": count}
                               for size, count in sorted(Counter(sizes.values()).items()))
            photos = {row["source_group_id"] for row in rows} - {""}
            boards = {row.get("physical_board_group_id") for row in rows} - {None, ""}
            fraction = len(rows) / total
            balance.append({
                "task": task, "split": name, "images": len(rows), "fraction": fraction,
                "target": ratios[name], "deviation_percentage_points": (fraction - ratios[name]) * 100,
                "assignment_groups": len(sizes), "source_photograph_groups": len(photos),
                "physical_board_link_groups": len(boards), "largest_group": max(sizes.values(), default=0),
            })
            source_counts = Counter(row["dataset_id"] for row in rows)
            distributions.extend({"task": task, "split": name, "dataset_id": dataset, "images": count}
                                 for dataset, count in sorted(source_counts.items()))
            for index, label in sorted(taxonomy[f"{task}_classes"].items()):
                if task == "classification":
                    present = [row for row in rows if str(index) == row["canonical_class_id"]]
                    boxes = 0
                else:
                    present = [row for row in rows if index in row["_boxes"]]
                    boxes = sum(row["_boxes"][index] for row in present)
                classes.append({
                    "task": task, "split": name, "class_id": index, "class_name": label,
                    "images": len(present), "boxes": boxes,
                    "assignment_groups": len({row["group_id"] for row in present}),
                    "source_photograph_groups": len({row["source_group_id"] for row in present} - {""}),
                })
    class_fields = ("task", "split", "class_id", "class_name", "images", "boxes", "assignment_groups", "source_photograph_groups")
    table("split_balance", balance, ("task", "split", "images", "fraction", "target",
          "deviation_percentage_points", "assignment_groups", "source_photograph_groups",
          "physical_board_link_groups", "largest_group"))
    table("class_distribution", classes, class_fields)
    table("rare_class_coverage", [row for row in classes if row["task"] == "detection"
          and row["class_id"] in settings["rare_detection_ids"]], class_fields)
    table("source_distribution", distributions, ("task", "split", "dataset_id", "images"))
    table("group_size_distribution", group_sizes, ("task", "split", "samples", "groups"))
    table("relationship_review", relationships, ("dataset_a", "source_path_a", "dataset_b", "source_path_b",
          "hamming_distance", "secondary_evidence", "strength", "assigned_split_a", "assigned_split_b",
          "accepted_sample_id_a", "accepted_sample_id_b", "crosses_assigned_splits"))
    external_by_board = defaultdict(list)
    for row in external:
        external_by_board[row["physical_board_group_id"]].append(row)
    external_boards = [
        {"board": board, "recordings": len(rows), "status": rows[0]["review_status"],
         "evidence": rows[0]["assignment_rationale"]}
        for board, rows in sorted(external_by_board.items())
    ]
    table("external_board_review", external_boards, ("board", "recordings", "status", "evidence"))
    summary = {
        "version": dest.name, "seed": seed, "target_ratios": ratios, "scope": sorted(selections),
        "training_readiness": "provisional_not_training_ready",
        "balance": balance, "class_coverage_gaps_global": gaps,
        "absent_class_rows_in_export": [
            {"task": row["task"], "split": row["split"], "class_id": row["class_id"]}
            for row in classes if not row["images"]
        ],
        "validation_global": validation,
        "relationship_evidence_global": Counter(row["strength"] for row in relationships),
        "weak_relationship_crossings_global": Counter(row["strength"] for row in relationships if row["crosses_assigned_splits"]),
        "held_samples_by_task": Counter(row["task"] for row in held),
        "quarantined_samples_by_task": Counter(row["task"] for row in quarantine),
        "external_candidate_boards": len({row["physical_board_group_id"] for row in external_candidates}),
        "external_candidate_photographs": len(external_candidates),
        "external_quarantined_boards": sum(row["status"] == "external_overlap_quarantine" for row in external_boards),
        "external_confirmed_overlap_boards": [
            row["board"] for row in external_boards if "confirmed_" in row["evidence"]
        ],
        "external_evaluation_status": "pending_source_independence_and_overlay_verification",
    }
    _write_json(out / "summary.json", summary)
    balance_chart(out / "split_balance.png", balance)
    lines = [
        "# Phase 2.6 provisional dataset splits", "",
        f"Manifest version {dest.name}. Seed {seed}. Training readiness remains pending.",
        "", "| Objective | Split | Images | Share | Deviation (pp) | Assignment groups | Source photo groups | Largest group |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row['task']} | {row['split']} | {row['images']} | {row['fraction']:.2%} | "
        f"{row['deviation_percentage_points']:+.2f} | {row['assignment_groups']} | "
        f"{row['source_photograph_groups']} | {row['largest_group']} |" for row in balance
    )
    lines.extend([
        "", "The [class distribution](class_distribution.csv) includes image, box and group counts. "
        "The [rare-class report](rare_class_coverage.csv) distinguishes source photographs from assignment groups.",
        "", "## Leakage evidence and readiness", "",
        "- Sample IDs, exact image fingerprints, source photographs and board links were checked across assignments. "
        "Confirmed and credible relationship crossings are zero across active assignments.",
        "- Laptop Components V4 original source classes serve as conservative capture blocks. "
        "They are grouping constraints rather than physical-object identities.",
        "- Reviewed possible same-object views are grouped when active endpoints agree in class and the component "
        "stays within the configured limit. Repeated matches at corresponding crop origins support additional "
        "same-named detection source aliases. Single-crop leads and ambiguous cross-task groups are quarantined.",
        "- Weak perceptual candidates remain review records. Their crossings describe unresolved independence risk.",
        "- PCB DSLR recording links quarantine entire external boards. Filename matches indicate suspected overlap. "
        "Resized-image matches establish overlap for the specific recordings.",
        f"- PCB DSLR external eligibility is pending. {provenance[EXTERNAL]['remaining_verification']}",
        f"- PCB Component HR. {provenance[DETECTION]['unresolved_provenance']} "
        f"{provenance[DETECTION]['commercial_use_and_redistribution']}",
        "- Laptop Components V4 has a published CC BY 4.0 release. Local snapshot correspondence and attribution "
        "remain to be verified. https://data.mendeley.com/datasets/pwctygncrj/4",
        "- Confirm remaining object and board independence, adjudicate held and quarantined samples, "
        "and resolve upstream image rights before using these manifests as training-ready.",
        "", "See [summary.json](summary.json) for validation counters, coverage gaps and external eligibility.", "",
    ])
    _atomic_write(out / "report.md", lambda stream: stream.write("\n".join(lines)), mode="w")
    timings["writing_outputs"] = perf_counter() - checkpoint
    timings["total"] = perf_counter() - started
    _write_json(out / "run_metrics.json", {
        "timings_seconds": timings,
        "assigned_audit_image_fingerprints_reused": validation["assigned_sample_ids"],
        "phase_2_5_relationships_reused": len(relationships), "image_decodes": 0, "image_rehashes": 0,
    })
    print(json.dumps({"balance": balance, "timings_seconds": timings,
                      "external_candidate_boards": summary["external_candidate_boards"]}, indent=2), flush=True)


def balance_chart(path, rows):
    with Image.new("RGB", (680, 72 + 46 * len(rows)), "#f5f7fa") as image:
        draw = ImageDraw.Draw(image)
        draw.text((20, 15), "Provisional split balance | share of assigned images", fill="#172431")
        for index, row in enumerate(rows):
            y = 48 + index * 46
            draw.text((20, y), f"{row['task']} {row['split']}", fill="#172431")
            draw.rectangle((168, y, 568, y + 15), fill="#d7dfe8")
            draw.rectangle((168, y, 168 + round(400 * row["fraction"]), y + 15), fill="#176b86")
            target = 168 + round(400 * row["target"])
            draw.line((target, y - 3, target, y + 18), fill="#172431", width=2)
            draw.text((585, y), f"{row['fraction']:.1%}", fill="#172431")
        image.save(path)


if __name__ == "__main__":
    raise SystemExit(main())

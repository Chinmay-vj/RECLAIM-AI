"""Verify Phase 2 inputs without training or changing the existing dataset."""

import argparse
import ast
import csv
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.dataset_audit.readiness import verify_cv
from reclaim_ai.dataset_audit.scientific_integrity import verify_science
from reclaim_ai.logging_utils import configure_logging, flush_logger
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.scientific_discovery.inventory import atomic_write
from reclaim_ai.scientific_discovery.schemas import identifier
from reclaim_ai.taxonomy import read_csv


def command_output(command):
    try:
        return subprocess.run(command, capture_output=True, check=True, text=True, timeout=12).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def runtime(project):
    import torch

    cuda = torch.cuda.is_available()
    dependencies = {}
    for name in ("torch", "torchvision", "ultralytics"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    device = torch.cuda.get_device_properties(0) if cuda else None
    devices = command_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                              "--format=csv,noheader,nounits"])
    ollama = command_output(["ollama", "ps"])
    workspace = project.workspace_root or project.project_root
    free = {name: shutil.disk_usage(path).free for name, path in
            (("repository", project.project_root), ("workspace", workspace))}
    return {"python": sys.executable, "python_version": sys.version.split()[0],
            "dependencies": dependencies, "cuda_available": cuda,
            "torch_cuda_version": torch.version.cuda, "gpu": device.name if device else None,
            "gpu_vram_bytes": device.total_memory if device else None, "nvidia_smi": devices,
            "ollama_ps": ollama, "ollama_loaded_models": (ollama.splitlines()[1:] if ollama is not None else None),
            "free_bytes": free, "workspace": str(workspace), "training_cache_location": str(workspace/"preprocessing_cache"),
            "checkpoint_directory": str(project.checkpoints_dir),
            "existing_checkpoint_manifests": sorted(p.relative_to(project.checkpoints_dir).as_posix()
                                                    for p in project.checkpoints_dir.rglob("checkpoints.json")),
            "model_specific_training_configs": sorted(p.name for p in (project.project_root/"configs").glob("*")
                                                      if any(word in p.stem.casefold() for word in
                                                             ("train", "efficientnet", "yolo11")))}


def efficientnet_technical_evidence(root):
    blockers = []

    def parse_module(relative):
        path = root / relative
        if not path.is_file():
            blockers.append(f"Missing technical evidence file: {relative}")
            return None
        try:
            return ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError) as exc:
            blockers.append(f"Cannot inspect {relative}: {exc}")
            return None

    def read_json(relative):
        path = root / relative
        if not path.is_file():
            blockers.append(f"Missing technical evidence file: {relative}")
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            blockers.append(f"Cannot read {relative}: {exc}")
            return None

    production = None
    try:
        config = _read_yaml(root / "configs/efficientnet_b0.yaml")
        production = config["production"]
        from reclaim_ai.efficientnet_training import validate_production_settings

        validate_production_settings(production)
        if (config["architecture"] != "efficientnet_b0"
                or production["max_epochs"] != 50
                or production["backbone_learning_rate"] >= production["classifier_learning_rate"]
                or not production.get("snapshot_id")
                or production.get("expected_samples") != {"train": 9562, "val": 2087, "test": 2087}):
            raise ValueError("Expected EfficientNet-B0, the ETID V2 counts, 50 epochs, and separate learning rates")
    except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
        blockers.append(f"Production configuration validation failed: {exc}")

    training_tree = parse_module("src/reclaim_ai/efficientnet_training.py")
    data_tree = parse_module("src/reclaim_ai/classification_data.py")
    cli_tree = parse_module("scripts/train_efficientnet_b0.py")
    tests_tree = parse_module("tests/test_efficientnet_training.py")
    if training_tree is not None:
        functions = {node.name for node in training_tree.body if isinstance(node, ast.FunctionDef)}
        missing = {"validate_production_settings", "run_real"} - functions
        if missing:
            blockers.append(f"Production training module is missing functions: {sorted(missing)}")
    if data_tree is not None:
        functions = {node.name for node in data_tree.body if isinstance(node, ast.FunctionDef)}
        missing = {"frozen_manifests", "prepare_cache"} - functions
        if missing:
            blockers.append(f"Manifest/cache module is missing functions: {sorted(missing)}")
    if cli_tree is not None:
        functions = {node.name for node in cli_tree.body if isinstance(node, ast.FunctionDef)}
        literals = {node.value for node in ast.walk(cli_tree)
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        if "main" not in functions or "--train-real" not in literals:
            blockers.append("Production CLI entry point does not expose --train-real")

    required_tests = {
        "test_train_real_cli_routes_through_frozen_manifest_gate",
        "test_readiness_gate_blocks_before_manifest_access",
        "test_real_preflight_uses_training_only_for_balanced_weights",
        "test_real_training_pipeline_uses_frozen_settings_and_resumes_with_validation_f1",
        "test_resume_restores_optional_scaler_and_scheduler_state",
        "test_ssd_cache_reuse_budget_and_tamper",
    }
    if tests_tree is not None:
        test_methods = {child.name for node in tests_tree.body if isinstance(node, ast.ClassDef)
                        for child in node.body if isinstance(child, ast.FunctionDef)}
        missing = required_tests - test_methods
        if missing:
            blockers.append(f"Focused production tests are missing: {sorted(missing)}")

    benchmark = read_json("models/checkpoints/efficientnet_b0/performance_v1/benchmark.json")
    benchmark_evidence = None
    if benchmark is not None:
        try:
            recommendation = benchmark["recommended"]
            measurements = benchmark["recommendation_measurements"]
            results = benchmark["results"]
            batch_sizes = {row["batch"] for row in results if row["trial"] == "batch_sweep"}
            worker_counts = {row["workers"] for row in results if row["trial"] == "worker_sweep"}
            confirmations = [
                row for row in results if row["trial"].startswith("confirmation")
                and row["batch"] == 64 and row["workers"] == 2
            ]
            expected_batch = production["batch_size"] if production else None
            expected_workers = production["num_workers"] if production else None
            if (benchmark["image_size"] != 224 or batch_sizes != {8, 16, 32, 64}
                    or worker_counts != {2, 4, 8} or recommendation["batch"] != expected_batch
                    or recommendation["workers"] != expected_workers or len(confirmations) < 2
                    or measurements["confirmation_runs"] < 2 or measurements["amp_skips"] != 0
                    or measurements["optimizer_updates"] <= 0
                    or measurements["device_peak_used_mib_max"] >= benchmark["total_device_mib"] * 0.8
                    or any(row["status"] != "ok" or row["amp_skips"] != 0
                           or row["optimizer_updates"] <= 0 for row in results)):
                blockers.append("224x224 staged benchmark does not validate the configured stable recommendation")
            benchmark_evidence = {
                "path": "models/checkpoints/efficientnet_b0/performance_v1/benchmark.json",
                "gpu": benchmark.get("gpu"),
                "image_size": benchmark.get("image_size"),
                "recommended_batch_size": recommendation.get("batch"),
                "recommended_workers": recommendation.get("workers"),
                "confirmation_runs": measurements.get("confirmation_runs"),
                "training_images_per_second": measurements.get("confirmed_training_images_per_second"),
                "validation_images_per_second": measurements.get("confirmed_validation_images_per_second"),
                "peak_device_mib": measurements.get("device_peak_used_mib_max"),
                "total_device_mib": benchmark.get("total_device_mib"),
                "amp_skips": measurements.get("amp_skips"),
            }
        except (KeyError, TypeError, ValueError) as exc:
            blockers.append(f"Benchmark evidence is incomplete: {exc}")

    smoke = read_json("models/checkpoints/efficientnet_b0/phase_3_batch_1_amp/benchmark.json")
    smoke_evidence = None
    if smoke is not None:
        epochs = smoke.get("epochs", [])
        if (smoke.get("mode") != "synthetic" or smoke.get("architecture") != "efficientnet_b0"
                or smoke.get("device", "").split(":")[0] != "cuda" or not smoke.get("amp")
                or smoke.get("resumed_from_epoch") != 1 or len(epochs) != 2
                or smoke.get("cache", {}).get("hits", 0) <= 0
                or any(row.get("optimizer_updates", 0) <= 0 or row.get("overflow_skips", 0) != 0
                       for row in epochs)):
            blockers.append("Persisted synthetic CUDA AMP smoke/resume evidence is incomplete")
        smoke_evidence = {
            "path": "models/checkpoints/efficientnet_b0/phase_3_batch_1_amp/benchmark.json",
            "mode": smoke.get("mode"),
            "device": smoke.get("device"),
            "amp": smoke.get("amp"),
            "resumed_from_epoch": smoke.get("resumed_from_epoch"),
            "completed_epochs": len(epochs),
            "cache_hits": smoke.get("cache", {}).get("hits"),
        }

    return {
        "status": "BLOCKED" if blockers else "READY",
        "blockers": blockers,
        "production_configuration": production,
        "benchmark": benchmark_evidence,
        "synthetic_gpu_smoke": smoke_evidence,
        "evidence_files": [
            "configs/efficientnet_b0.yaml",
            "scripts/verify_training_readiness.py",
            "scripts/train_efficientnet_b0.py",
            "scripts/benchmark_efficientnet_b0.py",
            "src/reclaim_ai/classification_data.py",
            "src/reclaim_ai/efficientnet_training.py",
            "tests/test_efficientnet_training.py",
            "tests/test_training_readiness.py",
            "models/checkpoints/efficientnet_b0/performance_v1/benchmark.json",
            "models/checkpoints/efficientnet_b0/phase_3_batch_1_amp/benchmark.json",
        ],
    }


def decisions(cv, science, machine, sources, technical):
    def item(status, *blockers):
        return {"status": status, "blockers": list(blockers)}

    shared = []
    if not cv["split_version_consistent"] or "error" in cv["identity_groups"] or cv["relationships"]["issues"]:
        shared.append("Resolve split version or relationship integrity failures and rerun verification.")
    if not machine["cuda_available"]:
        shared.append("Restore CUDA availability in the configured virtual environment.")
    training_config = "Create and validate the model-specific training configuration and manifest loader before launch."
    result = {}
    for model, task in (("efficientnet_b0_training", "classification"), ("yolo11s_training", "detection")):
        task_blockers = list(shared)
        if cv["task_issues"].get(task):
            task_blockers.append(f"Resolve {len(cv['task_issues'][task])} {task} manifest integrity issues.")
        if task == "detection" and any(cv["label_inventory"][name] for name in
                                        ("missing_derived_labels", "orphan_derived_labels", "raw_scan_errors")):
            task_blockers.append("Resolve missing/orphaned derived labels or unreadable source directories.")
        if model == "efficientnet_b0_training":
            evidence = technical.get(model, {})
            if evidence.get("status") != "READY":
                task_blockers.extend(evidence.get("blockers") or
                                     ["EfficientNet-B0 technical verification did not pass."])
        else:
            task_blockers.append(training_config)
        used = {source for split in cv["counts"][task].values() for source in split["sources"]}
        permissions = [f"{key}: {sources[key]['blocker']}" for key in sorted(used)
                       if sources[key]["training_rights"] != "READY"]
        status = "BLOCKED" if task_blockers else "CONDITIONAL" if permissions else "READY"
        result[model] = item(status, *task_blockers, *permissions)
    external = [
        "Validate rotated IC box overlays against the author's API and establish independent physical-board identity for the candidate set.",
        "Maintain board-level quarantine and use the IC-only candidate set separately from multiclass training.",
    ]
    if cv["task_issues"].get("external_ic"):
        external.append(f"Resolve {len(cv['task_issues']['external_ic'])} external file or annotation receipt issues.")
    result["pcb_dslr_external_evaluation"] = item("BLOCKED", *external)
    scientific_check = ["Resolve scientific integrity or offline replay discrepancies."] if (
        science["issues"] or not all(science["sqlite_integrity"].values())) else []
    result["scientific_material_estimation"] = item(
        "BLOCKED", *scientific_check, "Obtain independently reviewed, named-component and per-component mass evidence; "
        "the present composition baseline is from one study and covers whole boards, bare substrates and pooled components.")
    result["recovery_simulation"] = item(
        "BLOCKED", *scientific_check, "Obtain feedstock-matched final recovered-product yields and establish compatible scale and stage boundaries.")
    result["multi_objective_optimization"] = item(
        "BLOCKED", *scientific_check, "Obtain compatible complete-route recovery, processing costs and environmental evidence for at least two routes.")
    result["research_publication"] = item(
        "CONDITIONAL", "Confirm permission and attribution for the materials actually published and document scope, "
        "provisional splits, unresolved weak edges and the limits of the scientific evaluation.")
    result["dataset_redistribution"] = item(
        "BLOCKED", "Obtain applicable upstream redistribution permission and per-image attribution or exclude unverified material.")
    result["commercial_deployment"] = item(
        "BLOCKED", "Obtain commercial rights for the retained data and models and complete deployment validation.")
    return result


def input_files(root, split, prior, sources):
    paths = [
        *split.glob("*.csv"), prior/"summary.json", prior/"relationship_review.csv",
        *([split/"snapshot_provenance.json"] if (split/"snapshot_provenance.json").is_file() else []),
        root/"reports/phase_2_5/annotation_corrections.csv",
        root/"reports/phase_2_5/pcb_dslr_recording_links.csv", root/"reports/phase_2_5/cross_dataset_overlap.csv",
        *(root/"datasets/metadata"/name for name in ("dataset_manifest.csv", "dataset_sources.json", "curated_sources.yaml",
                                                   "clean_accepted.csv", "clean_held.csv", "clean_excluded.csv")),
        *(root/"configs"/name for name in ("taxonomies.yaml", "dataset_audit.yaml", "dataset_cleaning.yaml",
                                        "dataset_splitting.yaml", "dataset_readiness_sources.yaml",
                                        "scientific_discovery.yaml", "scientific_evidence.yaml", "recovery_data.yaml",
                                        "recovery_observations.yaml")),
        *(root/entry for entry in (
            "configs/efficientnet_b0.yaml", "scripts/verify_training_readiness.py",
            "scripts/train_efficientnet_b0.py",
            "scripts/benchmark_efficientnet_b0.py",
            "src/reclaim_ai/classification_data.py", "src/reclaim_ai/efficientnet_training.py",
            "tests/test_efficientnet_training.py", "tests/test_training_readiness.py",
            "models/checkpoints/efficientnet_b0/performance_v1/benchmark.json",
            "models/checkpoints/efficientnet_b0/phase_3_batch_1_amp/benchmark.json",
        ) if (root/entry).is_file()),
        *(root/"knowledge_base/metadata"/name for name in ("document_inventory.jsonl", "scientific_publications.jsonl",
                                                         "scientific_evidence.sqlite3", "recovery_reference_documents.json")),
        root/"knowledge_base/recovery_data/recovery.sqlite3",
        *(root/entry["evidence_file"] for entry in sources.values() if entry.get("evidence_file")),
    ]
    return {path.relative_to(root).as_posix(): file_hash(path) for path in sorted(paths)}


def write_json(path, payload):
    atomic_write(path, lambda stream: json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=False))


def write_csv(path, rows, fieldnames=None):
    fields = fieldnames or (list(rows[0]) if rows else None)
    if not fields:
        raise ValueError(f"Cannot write CSV without a header: {path}")

    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, write)


def create_etid_v2_snapshot(root, split_version, snapshot_id, sources):
    """Derive an immutable classification-only ETID V2 view of the frozen split."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", snapshot_id):
        raise ValueError("Invalid ETID V2 snapshot identifier")
    if sources.get("etid_v2", {}).get("training_rights") != "READY":
        raise ValueError("ETID V2 academic training authorization is not READY")

    parent_root = root / "reports/phase_2_9"
    parent_freeze = json.loads((parent_root / "dataset_freeze.json").read_text(encoding="utf-8"))
    parent_readiness = json.loads((parent_root / "training_readiness.json").read_text(encoding="utf-8"))
    if (parent_freeze.get("dataset_version") != split_version
            or parent_freeze.get("snapshot_version") != parent_readiness.get("snapshot_version")
            or parent_readiness.get("efficientnet_technical", {}).get("status") != "READY"
            or parent_freeze.get("source_provenance", {}).get("etid_v2", {}).get("training_rights") != "READY"):
        raise ValueError("Combined parent snapshot is inconsistent or lacks technical readiness")

    original_split = root / "datasets/metadata" / split_version
    original_prior = root / "reports/phase_2_6" / split_version
    parent_hashes = parent_freeze.get("manifest_and_input_sha256", {})
    source_files = [*original_split.glob("*.csv"), original_prior / "summary.json",
                    original_prior / "relationship_review.csv"]
    if not source_files or any(not path.is_file() for path in source_files):
        raise ValueError("Combined frozen manifests or prior split report are incomplete")
    for path in source_files:
        relative = path.relative_to(root).as_posix()
        if parent_hashes.get(relative) != file_hash(path):
            raise ValueError(f"Combined parent manifest checksum changed: {relative}")

    class_names = _read_yaml(root / "configs/taxonomies.yaml")["classification_classes"]
    if set(class_names) != {0, 1, 2, 3}:
        raise ValueError("ETID V2 snapshot requires all four canonical classes")
    expected_counts = {"train": 9562, "val": 2087, "test": 2087}
    selected = {}
    class_counts = {}
    assignments = {}
    group_splits = {}
    for split in ("train", "val", "test"):
        rows = [row for row in read_csv(original_split / f"classification_{split}.csv")
                if row.get("dataset_id") == "etid_v2"]
        if len(rows) != expected_counts[split]:
            raise ValueError(f"ETID V2 {split} count is {len(rows)}, expected {expected_counts[split]}")
        counts = {class_id: 0 for class_id in class_names}
        for row in rows:
            sample_id = row["sample_id"]
            if (row["task"] != "classification" or row["split"] != split
                    or int(row["canonical_class_id"]) not in class_names
                    or row["canonical_class_name"] != class_names[int(row["canonical_class_id"])]
                    or sample_id in assignments):
                raise ValueError("ETID V2 row has an invalid class, split, or duplicate sample identity")
            assignments[sample_id] = split
            counts[int(row["canonical_class_id"])] += 1
            for field in ("image_sha256", "group_id", "exact_group_id", "source_group_id"):
                value = row.get(field)
                if value:
                    group_splits.setdefault((field, value), set()).add(split)
        if any(value == 0 for value in counts.values()):
            raise ValueError(f"ETID V2 {split} does not cover all four classes")
        class_counts[split] = {str(key): value for key, value in counts.items()}
        selected[split] = rows

    leaking_groups = [key for key, value in group_splits.items() if len(value) > 1]
    if leaking_groups:
        raise ValueError(f"ETID V2 subset has cross-split duplicate/group leakage: {len(leaking_groups)}")

    detection_rows = {
        split: read_csv(original_split / f"detection_{split}.csv")
        for split in ("train", "val", "test")
    }
    active_ids = set(assignments)
    for rows in detection_rows.values():
        active_ids.update(row["sample_id"] for row in rows)
    relationship_rows = read_csv(original_prior / "relationship_review.csv")
    filtered_relationships = [
        row for row in relationship_rows
        if row.get("accepted_sample_id_a") in active_ids and row.get("accepted_sample_id_b") in active_ids
    ]

    base_summary = json.loads((original_prior / "summary.json").read_text(encoding="utf-8"))
    scoped_balance = []
    classification_total = sum(expected_counts.values())
    for row in base_summary["balance"]:
        updated = dict(row)
        if updated["task"] == "classification":
            split = updated["split"]
            split_rows = selected[split]
            groups = Counter(item["group_id"] for item in split_rows if item.get("group_id"))
            updated["images"] = len(split_rows)
            updated["fraction"] = len(split_rows) / classification_total
            updated["deviation_percentage_points"] = (
                updated["fraction"] - updated["target"]
            ) * 100
            updated["assignment_groups"] = len(groups)
            updated["largest_group"] = max(groups.values(), default=0)
            updated["physical_board_link_groups"] = len({
                item["physical_board_group_id"] for item in split_rows
                if item.get("physical_board_group_id")
            })
            updated["source_photograph_groups"] = len({
                item["source_group_id"] for item in split_rows if item.get("source_group_id")
            })
        scoped_balance.append(updated)
    scoped_summary = {
        **base_summary,
        "version": split_version,
        "scope": {"classification_source": "etid_v2"},
        "balance": scoped_balance,
    }

    parent_manifest_hashes = {
        path.relative_to(root).as_posix(): file_hash(path)
        for path in source_files if path.parent == original_split
        and path.name.startswith("classification_")
    }
    provenance = {
        "schema_version": 1,
        "snapshot_id": snapshot_id,
        "scope": {"classification_source": "etid_v2"},
        "selection_rule": "dataset_id == etid_v2; preserve parent split assignments",
        "base_split_version": split_version,
        "academic_training_rights": "READY",
        "parent_snapshot_version": parent_freeze["snapshot_version"],
        "parent_freeze_sha256": file_hash(parent_root / "dataset_freeze.json"),
        "parent_readiness_sha256": file_hash(parent_root / "training_readiness.json"),
        "parent_manifest_sha256": parent_manifest_hashes,
        "counts": expected_counts,
        "class_counts": class_counts,
        "relationship_rows_retained": len(filtered_relationships),
        "relationship_rows_excluded_out_of_scope": len(relationship_rows) - len(filtered_relationships),
        "limitations": [
            "The classifier uses ETID V2 only, reducing source and acquisition diversity relative to the combined dataset.",
            "The release README lists 38 source datasets (37 CC BY 4.0 and one CC0) and 305 author-collected kiosk images, but does not map every retained file to its original source.",
            "This snapshot records academic training permission only; redistribution and commercial deployment rights are not granted.",
        ],
    }

    manifest_parent = root / "datasets/metadata/authorized_snapshots" / snapshot_id
    prior_parent = root / "reports/phase_2_6_authorized" / snapshot_id
    manifest_dir = manifest_parent / split_version
    prior_dir = prior_parent / split_version
    if manifest_dir.exists() or prior_dir.exists():
        if not (manifest_dir.is_dir() and prior_dir.is_dir()):
            raise ValueError("ETID V2 snapshot is only partially present; refusing to overwrite it")
        saved_provenance = json.loads((manifest_dir / "snapshot_provenance.json").read_text(encoding="utf-8"))
        if saved_provenance != provenance:
            raise ValueError("Existing ETID V2 snapshot provenance differs; refusing to overwrite it")
        for split in ("train", "val", "test"):
            saved_rows = read_csv(manifest_dir / f"classification_{split}.csv")
            if saved_rows != selected[split]:
                raise ValueError(f"Existing ETID V2 {split} manifest differs from the frozen source")
        for path in original_split.glob("*.csv"):
            if not path.name.startswith("classification_") and file_hash(manifest_dir / path.name) != file_hash(path):
                raise ValueError(f"Existing non-classification manifest changed in ETID V2 snapshot: {path.name}")
        saved_summary = json.loads((prior_dir / "summary.json").read_text(encoding="utf-8"))
        legacy_balance = []
        for row in base_summary["balance"]:
            updated = dict(row)
            if updated["task"] == "classification":
                split = updated["split"]
                updated["images"] = len(selected[split])
                updated["assignment_groups"] = len({
                    item["group_id"] for item in selected[split] if item.get("group_id")
                })
            legacy_balance.append(updated)
        legacy_summary = {
            **base_summary,
            "version": split_version,
            "scope": {"classification_source": "etid_v2"},
            "balance": legacy_balance,
        }
        minimal_legacy_summary = {
            "version": split_version,
            "scope": {"classification_source": "etid_v2"},
            "balance": legacy_balance,
        }
        if saved_summary != scoped_summary:
            if saved_summary not in (legacy_summary, minimal_legacy_summary):
                raise ValueError("Existing ETID V2 split summary differs from the derived subset")
            write_json(prior_dir / "summary.json", scoped_summary)
        if read_csv(prior_dir / "relationship_review.csv") != filtered_relationships:
            raise ValueError("Existing ETID V2 relationship review differs from the derived subset")
        return manifest_dir, prior_dir, provenance

    manifest_parent.mkdir(parents=True, exist_ok=True)
    prior_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{snapshot_id}-", dir=manifest_parent) as temporary:
        stage_root = Path(temporary)
        staged_manifests = stage_root / "manifests"
        staged_prior = stage_root / "prior"
        staged_manifests.mkdir()
        staged_prior.mkdir()
        for path in original_split.glob("*.csv"):
            shutil.copy2(path, staged_manifests / path.name)
        for split in ("train", "val", "test"):
            fields = list(selected[split][0])
            write_csv(staged_manifests / f"classification_{split}.csv", selected[split], fields)
        atomic_write(staged_manifests / "snapshot_provenance.json",
                     lambda stream: json.dump(provenance, stream, indent=2, sort_keys=True, ensure_ascii=False))
        atomic_write(staged_prior / "summary.json",
                     lambda stream: json.dump(scoped_summary, stream, indent=2, sort_keys=True, ensure_ascii=False))
        write_csv(staged_prior / "relationship_review.csv", filtered_relationships,
                  list(relationship_rows[0]))
        os.replace(staged_manifests, manifest_dir)
        os.replace(staged_prior, prior_dir)
    return manifest_dir, prior_dir, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-version", default="phase_2_6_v1_661e85b011")
    parser.add_argument("--max-image-rechecks", type=int, default=32)
    parser.add_argument("--scope", choices=("combined", "etid_v2_only"), default="combined")
    args = parser.parse_args()
    if Path(args.split_version).name != args.split_version or args.max_image_rechecks < 0:
        parser.error("Use a split directory name and nonnegative recheck limit")
    start = time.monotonic()
    project = load_config()
    root = project.project_root
    logger = configure_logging(project)
    try:
        sources = _read_yaml(root/"configs/dataset_readiness_sources.yaml")
        dataset_version = args.split_version
        parent_snapshot_version = None
        scope = {}
        if args.scope == "etid_v2_only":
            production = _read_yaml(root/"configs/efficientnet_b0.yaml")["production"]
            snapshot_id = production["snapshot_id"]
            split, prior, provenance = create_etid_v2_snapshot(
                root, args.split_version, snapshot_id, sources)
            output = root/"reports/phase_2_9_snapshots"/snapshot_id
            dataset_version = snapshot_id
            parent_snapshot_version = provenance["parent_snapshot_version"]
            scope = provenance["scope"]
        else:
            split = root/"datasets/metadata"/args.split_version
            prior = root/"reports/phase_2_6"/args.split_version
            output = root/"reports/phase_2_9"
        fingerprints = input_files(root, split, prior, sources)
        results = {}
        for name, verify in (
            ("computer_vision", lambda: verify_cv(project, split, prior, logger, args.max_image_rechecks)),
            ("scientific_inventory", lambda: verify_science(project, logger)),
            ("runtime", lambda: runtime(project)),
            ("efficientnet_technical", lambda: efficientnet_technical_evidence(root)),
        ):
            stage = time.monotonic()
            logger.info("Stage started %s", name)
            flush_logger(logger)
            results[name] = verify()
            logger.info("Stage completed %s in %.3fs; total %.3fs", name, time.monotonic()-stage, time.monotonic()-start)
            flush_logger(logger)
        if input_files(root, split, prior, sources) != fingerprints:
            raise ValueError("Frozen inputs changed during verification")
        cv, science, machine = (results[name] for name in ("computer_vision", "scientific_inventory", "runtime"))
        technical = results["efficientnet_technical"]
        verdicts = decisions(cv, science, machine, sources, {"efficientnet_b0_training": technical})
        output.mkdir(parents=True, exist_ok=True)
        class_counts = {
            str(class_id): count
            for class_id, count in cv["counts"]["classification"]["train"]["class_images"].items()
        }
        training_samples = cv["counts"]["classification"]["train"]["images"]
        class_ids = sorted(map(int, class_counts))
        class_weights = {}
        if class_ids and all(int(class_counts[str(class_id)]) > 0 for class_id in class_ids):
            class_weights = {
                str(class_id): round(training_samples / (len(class_ids) * int(class_counts[str(class_id)])), 12)
                for class_id in class_ids
            }
        freeze = {
            "snapshot_version": "phase_2_9_v1_" + identifier(json.dumps(fingerprints, sort_keys=True))[:12],
            "snapshot_id": dataset_version, "dataset_version": dataset_version,
            "taxonomy_version": _read_yaml(root/"configs/taxonomies.yaml")["schema_version"],
            "split_version": args.split_version, "annotation_version": "phase_2_5_corrected_labels",
            "manifest_dir": split.relative_to(root/"datasets/metadata").as_posix(),
            "scope": scope, "parent_snapshot_version": parent_snapshot_version,
            "scientific_inventory_version": {"composition": "phase_2_7_final", "recovery": "phase_2_8"},
            "source_provenance": sources, "manifest_and_input_sha256": fingerprints,
            "efficientnet_technical_validation": technical,
            "known_limitations": (
                ["ETID V2-only classification reduces source and acquisition diversity relative to the combined dataset.",
                 "ETID V2 source documentation does not map every retained file to its originating dataset; per-image attribution remains unresolved.",
                 "This readiness applies to academic training only and does not grant redistribution or commercial deployment rights."]
                if scope else
                ["Weak similarity edges remain review candidates.",
                 "Source-photograph grouping does not establish complete physical-board independence.",
                 "PCB DSLR overlays and independent board identity are pending.",
                 "Image cache validity is scoped to size, mtime and audit configuration.",
                 "Laptop Components V4 file-level release identity remains unverified; source-specific attribution and scientific coverage limits are tracked separately."]),
            "training_class_balance": {
                "derived_from": "classification/train",
                "class_images": class_counts,
                "balanced_class_weights": class_weights,
            },
            "readiness_decisions": verdicts,
        }
        write_json(output/"dataset_freeze.json", freeze)
        summary = {**results, "snapshot_version": freeze["snapshot_version"],
                   "dataset_scope": scope, "source_provenance": sources, "readiness": verdicts,
                   "training_class_balance": freeze["training_class_balance"],
                   "elapsed_seconds": round(time.monotonic()-start, 3)}
        write_json(output/"training_readiness.json", summary)
        logger.info("Phase 2.9 verification completed in %.3fs, snapshot %s", summary["elapsed_seconds"],
                    freeze["snapshot_version"])
        flush_logger(logger)
        if (any(cv["task_issues"].values()) or cv["relationships"]["issues"] or "error" in cv["identity_groups"]
                or not cv["split_version_consistent"] or any(cv["label_inventory"].values())
                or science["issues"] or not all(science["sqlite_integrity"].values())):
            return 2
        return 0
    except (OSError, ValueError, KeyError, StopIteration, sqlite3.Error) as exc:
        logger.error("Readiness verification failed: %s", exc)
        flush_logger(logger)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())


"""Verify Phase 2 inputs without training or changing the existing dataset."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.dataset_audit.readiness import verify_cv
from reclaim_ai.dataset_audit.scientific_integrity import verify_science
from reclaim_ai.logging_utils import configure_logging, flush_logger
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.scientific_discovery.inventory import atomic_write
from reclaim_ai.scientific_discovery.schemas import identifier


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


def decisions(cv, science, machine, sources):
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
        used = {source for split in cv["counts"][task].values() for source in split["sources"]}
        permissions = [f"{key}: {sources[key]['blocker']}" for key in sorted(used)
                       if sources[key]["training_rights"] != "READY"]
        result[model] = item("BLOCKED" if task_blockers else "CONDITIONAL", *task_blockers,
                             *permissions, training_config)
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
        root/"reports/phase_2_5/annotation_corrections.csv",
        root/"reports/phase_2_5/pcb_dslr_recording_links.csv", root/"reports/phase_2_5/cross_dataset_overlap.csv",
        *(root/"datasets/metadata"/name for name in ("dataset_manifest.csv", "dataset_sources.json", "curated_sources.yaml",
                                                   "clean_accepted.csv", "clean_held.csv", "clean_excluded.csv")),
        *(root/"configs"/name for name in ("taxonomies.yaml", "dataset_audit.yaml", "dataset_cleaning.yaml",
                                        "dataset_splitting.yaml", "dataset_readiness_sources.yaml",
                                        "scientific_discovery.yaml", "scientific_evidence.yaml", "recovery_data.yaml",
                                        "recovery_observations.yaml")),
        *(root/"knowledge_base/metadata"/name for name in ("document_inventory.jsonl", "scientific_publications.jsonl",
                                                         "scientific_evidence.sqlite3", "recovery_reference_documents.json")),
        root/"knowledge_base/recovery_data/recovery.sqlite3",
        *(root/entry["evidence_file"] for entry in sources.values() if entry.get("evidence_file")),
    ]
    return {path.relative_to(root).as_posix(): file_hash(path) for path in sorted(paths)}


def write_json(path, payload):
    atomic_write(path, lambda stream: json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-version", default="phase_2_6_v1_661e85b011")
    parser.add_argument("--max-image-rechecks", type=int, default=32)
    args = parser.parse_args()
    if Path(args.split_version).name != args.split_version or args.max_image_rechecks < 0:
        parser.error("Use a split directory name and nonnegative recheck limit")
    start = time.monotonic()
    project = load_config()
    root = project.project_root
    logger = configure_logging(project)
    try:
        split = root/"datasets/metadata"/args.split_version
        prior = root/"reports/phase_2_6"/args.split_version
        sources = _read_yaml(root/"configs/dataset_readiness_sources.yaml")
        fingerprints = input_files(root, split, prior, sources)
        results = {}
        for name, verify in (
            ("computer_vision", lambda: verify_cv(project, split, prior, logger, args.max_image_rechecks)),
            ("scientific_inventory", lambda: verify_science(project, logger)),
            ("runtime", lambda: runtime(project)),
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
        verdicts = decisions(cv, science, machine, sources)
        output = root/"reports/phase_2_9"
        output.mkdir(parents=True, exist_ok=True)
        freeze = {
            "snapshot_version": "phase_2_9_v1_" + identifier(json.dumps(fingerprints, sort_keys=True))[:12],
            "dataset_version": args.split_version, "taxonomy_version": _read_yaml(root/"configs/taxonomies.yaml")["schema_version"],
            "split_version": args.split_version, "annotation_version": "phase_2_5_corrected_labels",
            "scientific_inventory_version": {"composition": "phase_2_7_final", "recovery": "phase_2_8"},
            "source_provenance": sources, "manifest_and_input_sha256": fingerprints,
            "known_limitations": ["Weak similarity edges remain review candidates.",
                                  "Source-photograph grouping does not establish complete physical-board independence.",
                                  "PCB DSLR overlays and independent board identity are pending.",
                                  "Image cache validity is scoped to size, mtime and audit configuration.",
                                  "Missing rights, model configurations and scientific coverage are tracked in readiness decisions."],
            "readiness_decisions": verdicts,
        }
        write_json(output/"dataset_freeze.json", freeze)
        summary = {**results, "snapshot_version": freeze["snapshot_version"],
                   "source_provenance": sources, "readiness": verdicts,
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


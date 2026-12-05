"""Orchestration for read-only, cached dataset audits."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import ProjectConfig
from ..logging_utils import flush_logger
from . import SCHEMA_VERSION
from .annotations import audit_pcb_dslr_annotations, audit_yolo_annotations
from .cache import AuditCache
from .discovery import IMAGE_EXTENSIONS, discover_dataset, load_dataset_specs
from .duplicates import duplicate_reports
from .image_inspection import PHASH_VERSION, inspect_image
from .models import DatasetSpec, Discovery, FileEntry
from .outputs import build_source_records, write_outputs

DEFAULT_WORKERS = 2
MAX_WORKERS = 32
NEAR_DUPLICATE_THRESHOLD = 6


class AuditProgress:
    """Rate-limited structured progress updates for long audit stages."""

    def __init__(
        self,
        logger: logging.Logger,
        dataset_id: str,
        stage: str,
        total: int | None,
    ) -> None:
        self.logger = logger
        self.dataset_id = dataset_id
        self.stage = stage
        self.total = total
        self.started = time.perf_counter()
        self.last_report = self.started
        self.last_processed = 0
        self.interval = max(1, (total or 20) // 20)

    def update(
        self,
        processed: int,
        *,
        invalid_count: int = 0,
        duplicate_candidates: int = 0,
        cache_hits: int | None = None,
        cache_misses: int | None = None,
        annotation_issues: int | None = None,
        decisions: dict[str, int] | None = None,
        force: bool = False,
    ) -> None:
        now = time.perf_counter()
        if (
            not force
            and processed - self.last_processed < self.interval
            and now - self.last_report < 2.0
        ):
            return
        elapsed = max(now - self.started, 1e-9)
        throughput = processed / elapsed
        eta = (
            max(self.total - processed, 0) / throughput
            if self.total is not None and throughput > 0
            else None
        )
        self.logger.info(
            "dataset_audit_progress",
            extra={
                "event": "dataset_audit_progress",
                "dataset_id": self.dataset_id,
                "stage": self.stage,
                "processed_files": processed,
                "total_files": self.total,
                "percent": (
                    round(100 * processed / self.total, 2)
                    if self.total
                    else None
                ),
                "elapsed_seconds": round(elapsed, 2),
                "files_per_second": round(throughput, 2),
                "eta_seconds": round(eta, 2) if eta is not None else None,
                "invalid_files": invalid_count,
                "duplicate_candidates": duplicate_candidates,
                "cache_hits": cache_hits,
                "cache_misses": cache_misses,
                "annotation_issues": annotation_issues,
                **(decisions or {}),
            },
        )
        flush_logger(self.logger)
        self.last_report = now
        self.last_processed = processed


def audit_datasets(
    config: ProjectConfig,
    logger: logging.Logger,
    *,
    dataset_ids: set[str] | None = None,
    workers: int = DEFAULT_WORKERS,
    force_refresh: bool = False,
    dry_run: bool = False,
    audit_config_path: Path | None = None,
) -> dict[str, Any]:
    """Discover, inspect, compare, report, and cache selected local datasets."""
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}.")
    config_path = audit_config_path or config.project_root / "configs" / "dataset_audit.yaml"
    specs = load_dataset_specs(config.project_root, config_path)
    if dataset_ids is not None:
        unknown = dataset_ids - {spec.dataset_id for spec in specs}
        if unknown:
            raise ValueError(f"Unknown dataset IDs: {', '.join(sorted(unknown))}")
        specs = [spec for spec in specs if spec.dataset_id in dataset_ids]

    run_started = time.perf_counter()
    stage_timings: dict[str, float] = {}
    discoveries: list[Discovery] = []
    for spec in specs:
        progress = AuditProgress(logger, spec.dataset_id, "discovery", None)
        logger.info(
            "dataset_audit_stage_start",
            extra={
                "event": "dataset_audit_stage_start",
                "dataset_id": spec.dataset_id,
                "stage": "discovery",
                "configured_root": str(spec.root),
            },
        )
        started = time.perf_counter()
        discovery = discover_dataset(
            spec,
            progress=lambda processed, p=progress: p.update(processed, force=True),
        )
        stage_timings[f"{spec.dataset_id}.discovery"] = time.perf_counter() - started
        discoveries.append(discovery)
        logger.info(
            "dataset_audit_discovery_complete",
            extra={
                "event": "dataset_audit_discovery_complete",
                "dataset_id": spec.dataset_id,
                "status": discovery.status,
                "discovered_root": (
                    str(discovery.discovered_root) if discovery.discovered_root else None
                ),
                "image_files": len(discovery.images),
                "annotation_files": len(discovery.annotation_files),
                "mask_files": len(discovery.mask_files),
                "documentation_files": len(discovery.documentation_files),
                "source_fingerprint": discovery.source_fingerprint or None,
            },
        )
        flush_logger(logger)

    if dry_run:
        return {
            "dry_run": True,
            "datasets": [
                {
                    "dataset_id": item.spec.dataset_id,
                    "status": item.status,
                    "configured_root": str(item.configured_root),
                    "discovered_root": (
                        str(item.discovered_root) if item.discovered_root else None
                    ),
                    "candidate_image_files": len(item.images),
                }
                for item in discoveries
            ],
            "reports_written": False,
            "cache_written": False,
            "elapsed_seconds": time.perf_counter() - run_started,
        }

    cache_root = (
        config.workspace_root / "preprocessing_cache" / "dataset_audit"
        if config.workspace_root
        else config.project_root / ".cache" / "dataset_audit"
    )
    cache_path = cache_root / "audit_cache.sqlite3"
    all_images: list[dict[str, Any]] = []
    cache_stats: dict[str, dict[str, Any]] = {}
    annotation_issues: list[dict[str, Any]] = []
    detection_stats: dict[str, dict[str, Any]] = {}
    detection_counts: dict[str, dict[int, int]] = {}
    pcb_stats: dict[str, dict[str, Any]] = {}

    with AuditCache(cache_path) as cache:
        for discovery in discoveries:
            if discovery.spec.inactive_reason:
                discovery.status = "inactive"
                continue
            if discovery.status != "ready":
                all_images.extend(discovery.images)
                if discovery.spec.kind == "detection" and discovery.discovered_root:
                    issues, counts, stats, _ = audit_yolo_annotations(
                        discovery, discovery.images
                    )
                    stats["dataset_status"] = discovery.status
                    stats["valid_bounding_boxes"] = sum(counts.values())
                    annotation_issues.extend(issues)
                    detection_counts[discovery.spec.dataset_id] = counts
                    detection_stats[discovery.spec.dataset_id] = stats
                    if not discovery.images:
                        annotation_issues.append(
                            {
                                "dataset_id": discovery.spec.dataset_id,
                                "source_path": str(discovery.discovered_root),
                                "issue_type": "empty_detection_dataset",
                                "detail": (
                                    "Dataset metadata was found, but no supported image "
                                    "files were found; no image-label pairing or box "
                                    "coverage can be established."
                                ),
                                "line_number": None,
                                "raw_text": None,
                            }
                        )
                annotation_issues.extend(
                    {
                        "dataset_id": discovery.spec.dataset_id,
                        "source_path": issue["path"],
                        "issue_type": "filesystem_scan_error",
                        "detail": issue["error"],
                        "line_number": None,
                        "raw_text": None,
                    }
                    for issue in discovery.scan_errors
                )
                continue
            started = time.perf_counter()
            config_fingerprint = _image_config_fingerprint(discovery.spec)
            prior_signature = cache.dataset_signature(discovery.spec.dataset_id)
            if force_refresh:
                invalidation_reason = "force_refresh"
            elif prior_signature is None:
                invalidation_reason = "new_cache_entry"
            elif prior_signature[0] != discovery.source_fingerprint:
                invalidation_reason = "source_fingerprint_changed"
            elif prior_signature[1] != config_fingerprint:
                invalidation_reason = "audit_configuration_changed"
            else:
                invalidation_reason = "unchanged_source"
            run_id = uuid.uuid4().hex
            cache_info = _inspect_discovered_images(
                discovery,
                cache,
                config_fingerprint,
                run_id,
                workers=workers,
                force_refresh=force_refresh,
                logger=logger,
            )
            cache.finalize_dataset(
                discovery.spec.dataset_id,
                discovery.source_fingerprint,
                config_fingerprint,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                run_id,
            )
            cache_info["invalidation_reason"] = invalidation_reason
            cache_info["source_fingerprint"] = discovery.source_fingerprint
            cache_stats[discovery.spec.dataset_id] = cache_info

            for record in discovery.images:
                record.setdefault("annotation_status", "not_applicable")
                if record.get("image_type") == "mask":
                    record["annotation_status"] = "segmentation_mask"
            if discovery.spec.kind == "detection":
                annotation_progress = AuditProgress(
                    logger, discovery.spec.dataset_id, "annotation_audit", len(discovery.images)
                )
                annotation_progress.update(0, force=True)
                issues, counts, stats, _ = audit_yolo_annotations(
                    discovery, discovery.images
                )
                annotation_progress.update(
                    len(discovery.images), annotation_issues=len(issues), force=True
                )
                stats["valid_bounding_boxes"] = sum(counts.values())
                annotation_issues.extend(issues)
                detection_counts[discovery.spec.dataset_id] = counts
                detection_stats[discovery.spec.dataset_id] = stats
            elif discovery.spec.layout == "pcb_dslr":
                issues, stats = audit_pcb_dslr_annotations(
                    discovery, discovery.images
                )
                annotation_issues.extend(issues)
                pcb_stats[discovery.spec.dataset_id] = stats
            annotation_issues.extend(
                {
                    "dataset_id": discovery.spec.dataset_id,
                    "source_path": issue["path"],
                    "issue_type": "filesystem_scan_error",
                    "detail": issue["error"],
                    "line_number": None,
                    "raw_text": None,
                }
                for issue in discovery.scan_errors
            )
            all_images.extend(discovery.images)
            stage_timings[f"{discovery.spec.dataset_id}.image_and_annotation_audit"] = (
                time.perf_counter() - started
            )

    duplicate_progress = AuditProgress(logger, "all_datasets", "duplicate_analysis", None)
    stage_started = time.perf_counter()
    duplicate_progress.update(0, force=True)
    duplicate_invalid_count = sum(
        not bool(image.get("readable")) for image in all_images
    )

    def report_duplicate_progress(processed: int, total: int, candidates: int) -> None:
        duplicate_progress.total = total
        duplicate_progress.update(
            processed,
            invalid_count=duplicate_invalid_count,
            duplicate_candidates=candidates,
            force=True,
        )

    exact_rows, near_rows, leakage_rows, duplicate_summary = duplicate_reports(
        all_images,
        near_threshold=NEAR_DUPLICATE_THRESHOLD,
        progress=report_duplicate_progress,
    )
    stage_timings["duplicate_analysis"] = time.perf_counter() - stage_started
    duplicate_summary["stage_elapsed_seconds"] = stage_timings["duplicate_analysis"]
    duplicate_progress.total = duplicate_summary["readable_photographs_hashed"]
    duplicate_progress.update(
        duplicate_progress.total,
        duplicate_candidates=len(near_rows),
        force=True,
    )
    logger.info(
        "dataset_audit_duplicate_analysis_complete",
        extra={
            "event": "dataset_audit_duplicate_analysis_complete",
            **duplicate_summary,
        },
    )

    stage_started = time.perf_counter()
    sources = build_source_records(discoveries)
    stage_timings["provenance_extraction"] = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    paths = write_outputs(
        config.project_root,
        discoveries,
        all_images,
        annotation_issues,
        detection_stats,
        detection_counts,
        pcb_stats,
        exact_rows,
        near_rows,
        leakage_rows,
        duplicate_summary,
        cache_stats,
        stage_timings,
        sources,
        seed=config.seed,
        logger=logger,
        audit_started=run_started,
    )
    stage_timings["report_writing_and_contact_sheets"] = time.perf_counter() - stage_started
    stage_timings["total_elapsed"] = time.perf_counter() - run_started
    result = {
        "dry_run": False,
        "datasets": [
            {
                "dataset_id": item.spec.dataset_id,
                "status": item.status,
                "image_files": len(item.images),
                "readable_images": sum(bool(image.get("readable")) for image in item.images),
                "unreadable_images": sum(
                    not bool(image.get("readable")) for image in item.images
                ),
                "raw_candidate_images": item.raw_image_count,
                "augmented_images": item.augmented_image_count,
                "mask_images": item.mask_count,
                "physical_boards": len(item.board_directories),
            }
            for item in discoveries
        ],
        "duplicate_summary": duplicate_summary,
        "annotation_issue_rows": len(annotation_issues),
        "invalid_image_issue_rows": sum(
            bool(image.get("issues")) or not image.get("readable")
            for image in all_images
        ),
        "stage_timings_seconds": stage_timings,
        "cache_path": str(cache_path),
        "reports": {name: str(path) for name, path in paths.items()},
    }
    logger.info(
        "dataset_audit_complete",
        extra={"event": "dataset_audit_complete", **result},
    )
    flush_logger(logger)
    result["exit_code"] = (
        0
        if all(item.status in {"ready", "inactive"} for item in discoveries)
        else 2
    )
    return result


def _inspect_discovered_images(
    discovery: Discovery,
    cache: AuditCache,
    config_fingerprint: str,
    run_id: str,
    *,
    workers: int,
    force_refresh: bool,
    logger: logging.Logger,
) -> dict[str, Any]:
    total = len(discovery.images)
    progress = AuditProgress(logger, discovery.spec.dataset_id, "image_inspection", total)
    file_entries = {entry.path: entry for entry in discovery.files}
    pending_records: list[tuple[dict[str, Any], FileEntry]] = []
    cache_hits = 0
    invalid_count = 0
    for processed, record in enumerate(discovery.images, 1):
        entry = file_entries[Path(record["path"])]
        payload = None
        if not force_refresh:
            payload = cache.get_image(
                discovery.spec.dataset_id,
                entry.relative_path,
                entry.size_bytes,
                entry.mtime_ns,
                config_fingerprint,
                run_id,
            )
        if payload is not None:
            record.update(payload)
            cache_hits += 1
            invalid_count += int(not bool(record.get("readable")))
            invalid_count += int(bool(record.get("issues")))
            progress.update(
                cache_hits,
                invalid_count=invalid_count,
                cache_hits=cache_hits,
                cache_misses=len(pending_records),
            )
        else:
            pending_records.append((record, entry))
    cache.commit()
    initial_hits = cache_hits

    progress = AuditProgress(logger, discovery.spec.dataset_id, "image_inspection", total)
    processed = initial_hits
    if processed:
        progress.update(processed, invalid_count=invalid_count, force=True)

    def attach(record: dict[str, Any], entry: FileEntry, payload: dict[str, Any]) -> None:
        nonlocal processed, invalid_count
        record.update(payload)
        cache.put_image(
            discovery.spec.dataset_id,
            entry.relative_path,
            entry.size_bytes,
            entry.mtime_ns,
            config_fingerprint,
            payload,
            run_id,
        )
        invalid_count += int(not bool(payload.get("readable")))
        invalid_count += int(bool(payload.get("issues")))
        processed += 1
        progress.update(
            processed, invalid_count=invalid_count,
            cache_hits=cache_hits, cache_misses=len(pending_records),
        )

    started = time.perf_counter()
    max_pending = max(workers * 2, workers)
    tasks = iter(pending_records)
    pending: dict[Future[dict[str, Any]], tuple[dict[str, Any], FileEntry]] = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dataset-audit") as pool:
        while len(pending) < max_pending:
            try:
                record, entry = next(tasks)
            except StopIteration:
                break
            pending[pool.submit(inspect_image, entry)] = (record, entry)
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                record, entry = pending.pop(future)
                attach(record, entry, future.result())
                try:
                    next_record, next_entry = next(tasks)
                except StopIteration:
                    continue
                pending[pool.submit(inspect_image, next_entry)] = (
                    next_record,
                    next_entry,
                )
            if processed % 100 == 0:
                cache.commit()
    cache.commit()
    progress.update(
        total,
        invalid_count=invalid_count,
        cache_hits=cache_hits,
        cache_misses=len(pending_records),
        force=True,
    )
    return {
        "image_count": total,
        "cache_hits": cache_hits,
        "cache_misses": len(pending_records),
        "reinspected_images": len(pending_records),
        "elapsed_seconds": time.perf_counter() - started,
        "workers": workers,
        "force_refresh": force_refresh,
    }


def _image_config_fingerprint(spec: DatasetSpec) -> str:
    config = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": spec.dataset_id,
        "kind": spec.kind,
        "layout": spec.layout,
        "root": str(spec.root),
        "image_extensions": sorted(IMAGE_EXTENSIONS),
        "perceptual_hash": PHASH_VERSION,
        "decoder": "Pillow-load-v1",
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
    }
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

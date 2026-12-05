"""Verify the frozen scientific inputs and reproduce logical records offline."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from reclaim_ai.config import _read_yaml
from reclaim_ai.scientific_discovery.cache import Cache
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.scientific_evidence import knowledge, primary_tables
from reclaim_ai.scientific_evidence.pipeline import read_inventory, source_path
from reclaim_ai.recovery_data.inventory import query
from reclaim_ai.recovery_data.pipeline import assemble
from reclaim_ai.scientific_evidence.knowledge import evidence_outputs, review_legacy


def database_integrity(path):
    if not path.is_file():
        raise ValueError(f"Missing SQLite inventory: {path.name}")
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as conn:
        return [row[0] for row in conn.execute("PRAGMA integrity_check")] == ["ok"]


def verify_science(project, logger):
    root = project.project_root / "knowledge_base"
    meta = root / "metadata"
    composition_db = meta / "scientific_evidence.sqlite3"
    recovery_db = root / "recovery_data/recovery.sqlite3"
    integrity = {db.name: database_integrity(db) for db in (composition_db, recovery_db)}
    issues = []
    documents = [row for row in read_inventory(meta/"document_inventory.jsonl")
                 if row.get("integrity") == "validated"]
    reference = json.loads((meta/"recovery_reference_documents.json").read_text(encoding="utf-8"))
    files = {}
    for item in [*documents, *reference.values()]:
        path = source_path(root, item["path"], "research_papers")
        digest = files.get(item["path"])
        if digest is None:
            digest = files[item["path"]] = file_hash(path)
        if digest != item["sha256"]:
            issues.append(f"Scientific document checksum changed: {item['path']}")

    workspace = project.workspace_root or project.project_root / ".cache"
    discovery = _read_yaml(project.project_root/"configs/scientific_discovery.yaml")
    with Cache((workspace/discovery["paths"]["cache"]).resolve(), discovery["schema_version"],
               discovery["cache_ttl_hours"]*3600, offline=True) as download_cache:
        verified_receipts = 0
        for item in [*documents, *reference.values()]:
            cached = download_cache.get("download", item["url"], durable=True)
            if cached and cached["sha256"] == item["sha256"] and cached["path"] == item["path"]:
                verified_receipts += 1
            elif cached:
                issues.append(f"Cached receipt conflicts with document inventory: {item['path']}")
        receipts = dict(download_cache.stats)

    composition = knowledge.query(composition_db, {})
    recovery = query(recovery_db, {})
    assumptions = query(recovery_db, {}, assumptions=True)
    allowed = {"candidate", "validation_passed", "manual_review_required", "rejected", "independently_verified"}
    for name, rows, id_key in (("composition", composition, "evidence_id"), ("recovery", recovery, "id")):
        ids = set()
        for row in rows:
            ident = row[id_key]
            checksum = row.get("sha256") if name == "composition" else row.get("source_sha256")
            if (len(ident) != 64 or any(char not in "0123456789abcdef" for char in ident) or ident in ids
                    or row["validation_status"] not in allowed or not row.get("source_url")
                    or checksum not in files.values()):
                issues.append(f"{name}: identity, state or document reference invalid for {ident}")
            if row["validation_status"] == "validation_passed" and (
                    row.get("normalized_value") is None or not row.get("normalized_unit")
                    or not row.get("excerpt") or not row.get("measurement_basis")
                    and row.get("domain") != "environmental"):
                issues.append(f"{name}: validated record lacks a value, basis or citation: {ident}")
            ids.add(ident)
    if (not assumptions or any(row.get("classification") != "user_assumption" or "validation_status" in row
                               for row in assumptions) or any(row["id"] in {a["id"] for a in assumptions} for row in recovery)):
        issues.append("Phase 2.8 evidence and assumptions are not separated")

    logger.info("Reproduce Phase 2.7 primary tables and review rows offline")
    table = next(row for row in documents if row.get("sha256") == primary_tables.HASH)
    source = {"source_id": table["publication_id"], "doi": table["doi"], "sha256": table["sha256"],
              "source_url": table.get("final_url") or table["url"], "path": table["path"], "license": table.get("license")}
    with Cache((workspace/"preprocessing_cache/scientific_discovery/evidence.sqlite3").resolve(),
               1, 720*3600, offline=True) as cache:
        key = [source, primary_tables.pymupdf.VersionBind, 1]
        cached_primary = cache.get("primary_table_evidence", key)
        # The table recipe re-reads one verified PDF page so the replay also checks the source.
        primary = primary_tables.extract(source_path(root, table["path"], "research_papers"), source, logger)
        primary_cache_matches = cached_primary == primary if cached_primary is not None else None
    reproduced = list(review_legacy(evidence_outputs(root), root)) + primary
    composition_matches = sorted(reproduced, key=lambda row: row["evidence_id"]) == composition
    if not composition_matches or primary_cache_matches is False:
        issues.append("Phase 2.7 source replay or cached table differs from the persisted inventory")

    logger.info("Reproduce Phase 2.8 inventory and exports in temporary storage")
    settings = _read_yaml(project.project_root/"configs/recovery_data.yaml")
    specs = _read_yaml(project.project_root/"configs/recovery_observations.yaml")
    with TemporaryDirectory() as folder:
        scratch = Path(folder).resolve()
        summary = assemble(root, scratch/"report", (workspace/settings["cache"]).resolve(),
                           settings, specs, logger, cache_read_only=True, output_dir=scratch/"recovery")
        replay_db = scratch/"recovery/recovery.sqlite3"
        recovery_matches = recovery == query(replay_db, {}) and assumptions == query(replay_db, {}, assumptions=True)
        replay_exports = sorted(p.name for p in (scratch/"recovery").iterdir() if p.suffix in {".csv", ".json"})
        export_matches = all(file_hash(scratch/"recovery"/name) == file_hash(root/"recovery_data"/name)
                             for name in replay_exports)
    if not recovery_matches or not export_matches:
        issues.append("Phase 2.8 offline logical records or exported data changed")
    counts = dict(Counter(row["validation_status"] for row in composition))
    by_domain = dict(Counter(row["domain"] for row in recovery if row["validation_status"] == "validation_passed"))
    if counts != {"validation_passed": 51, "manual_review_required": 2, "rejected": 1}:
        issues.append("Phase 2.7 counts differ from the Phase 2.7 final report")
    if by_domain != {"recovery": 13, "economic": 6, "environmental": 6} or sum(
            row["validation_status"] == "manual_review_required" for row in recovery) != 2:
        issues.append("Phase 2.8 counts differ from the Phase 2.8 report")
    return {"sqlite_integrity": integrity, "physical_documents_verified": len(files),
            "download_receipts_verified": verified_receipts, "download_cache": receipts,
            "composition_states": counts, "recovery_states": dict(Counter(row["validation_status"] for row in recovery)),
            "validated_recovery_by_domain": by_domain, "assumptions": len(assumptions),
            "independently_verified": sum(row["validation_status"] == "independently_verified"
                                          for row in composition + recovery),
            "composition_replay_matches": composition_matches, "primary_cache_matches": primary_cache_matches,
            "recovery_replay_matches": recovery_matches, "recovery_export_replay_matches": export_matches,
            "recovery_page_cache": summary["cache"], "deepseek_calls": 0, "issues": issues}


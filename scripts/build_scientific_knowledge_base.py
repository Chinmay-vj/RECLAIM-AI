"""Import historical evidence and parse locally available scientific documents."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.rag.common import REPORT, config, file_sha, write_json
from reclaim_ai.rag.evidence_store import DDL, SCHEMA_VERSION, EvidenceStore
from reclaim_ai.rag.knowledge_base import coverage, ingest, inventory


def main():
    options = config("rag_knowledge_base")
    database = config("evidence_database")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=Path(options["state_dir"]))
    parser.add_argument("--backend", choices=("sqlite", "postgresql"), default=database["default_backend"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    def log(message):
        print(message, flush=True)
    legacy = ROOT / options["legacy_root"]
    protected = [legacy / "metadata/scientific_evidence.sqlite3", legacy / "recovery_data/recovery.sqlite3"]
    fingerprints = {str(path): file_sha(path) for path in protected}
    log("Inventorying read-only Phase 2 evidence and bounded source acquisitions")
    sources, rows, info = inventory(legacy)
    log(f"{len(rows)} mapped evidence rows and {len(sources)} sources")
    if args.dry_run:
        write_json(REPORT / "evidence_migration_dry_run.json", {**info, "mapped_rows": len(rows),
                   "unique_rows": len({r["evidence_id"] for r in rows}), "writes_to_evidence_database": False})
        return
    with EvidenceStore(args.state_dir / database["sqlite_file"], postgres=args.backend == "postgresql") as store:
        migration, documents = ingest(store, sources, rows, progress=log)
        stored = store.scan_evidence()
        conflicts = store.execute("SELECT COUNT(*) FROM evidence_conflicts").fetchone()[0]
    assert all(file_sha(path) == fingerprint for path, fingerprint in fingerprints.items())
    evidence_counts = dict(Counter(row["evidence_category"] for row in stored))
    levels = dict(Counter(row["verification_status"] for row in stored))
    write_json(REPORT / "existing_evidence_inventory.json", {**info, "by_category": evidence_counts,
               "legacy_rows_preserved": sum(info["legacy_source_counts"].values()), "combined_evidence_records": len(stored),
               "legacy_sha256": fingerprints})
    write_json(REPORT / "scientific_source_registry.json", {"sources": sources, "discovery_budget": options["discovery"],
               "historical_metadata_reused": True})
    write_json(REPORT / "evidence_verification.json", {"counts": levels, "records": [
        {k: row[k] for k in ("evidence_id", "source_id", "source_fingerprint", "source_locator", "verification_status",
                            "verification_detail", "normalization_issue")} for row in stored],
        "source_checks": "Original cells for named composition papers. Other statuses remain separately recorded.",
        "independent_scientific_verification": "pending", "record_conflicts": conflicts})
    write_json(REPORT / "evidence_coverage.json", {"categories": coverage(stored), "record_conflicts": conflicts,
        "operations": {"document_and_quantitative_evidence_lookup": "supported",
                       "comparison_with_study_specific_basis": "conditional",
                       "per_board_or_component_material_mass_estimation": "unsupported_missing_mass_basis",
                       "comparable_end_to_end_recovery": "unsupported_missing_comparable_final_yields",
                       "economic_environmental_optimization": "unsupported_missing_comparable_process_data"}})
    write_json(REPORT / "document_processing_metrics.json", documents)
    write_json(REPORT / "evidence_database_schema.json", {"schema_version": SCHEMA_VERSION, "ddl": DDL,
               "selected_backend": args.backend, "postgresql_runtime_tested": args.backend == "postgresql",
               "credential_environment_variable": database["postgres_dsn_environment"]})
    write_json(REPORT / "evidence_migration_results.json", {**info, "actions": migration,
               "total_stored_records": len(stored), "legacy_read_only_fingerprints": fingerprints,
               "database_path": str(args.state_dir / database["sqlite_file"]) if args.backend == "sqlite" else None,
               "structured_backend": args.backend, "elapsed_seconds": perf_counter()-start})
    log(f"Knowledge base preparation complete in {perf_counter()-start:.1f}s")


if __name__ == "__main__":
    main()

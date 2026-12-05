"""Build, query and evaluate the local scientific evidence inventory."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.config import load_config, _read_yaml
from reclaim_ai.logging_utils import configure_logging, flush_logger
from reclaim_ai.scientific_discovery.cache import Cache
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.scientific_discovery.inventory import atomic_write
from reclaim_ai.scientific_evidence import evaluation, knowledge, local_declarations, primary_tables
from reclaim_ai.scientific_evidence.pipeline import read_inventory, source_path
from reclaim_ai.scientific_evidence.knowledge import evidence_outputs, review_legacy



def build(project, root, inventory, logger):
    start = time.monotonic()
    settings = _read_yaml(project.project_root / "configs/scientific_evidence.yaml")
    path = ((project.workspace_root or project.project_root / ".cache") / settings["cache"]).resolve()
    rows = list(review_legacy(evidence_outputs(root), root))
    documents = read_inventory(root / "metadata/document_inventory.jsonl")
    selected = next((row for row in documents if row.get("doi") == primary_tables.DOI
                     and row.get("sha256") == primary_tables.HASH and row.get("integrity") == "validated"), None)
    table_records = []
    logger.info("Stage started: reconcile evidence and extract primary tables")
    flush_logger(logger)
    with Cache(path, settings["schema_version"], settings["cache_ttl_hours"]*3600) as cache:
        if selected:
            source = {"source_id": selected["publication_id"], "doi": selected["doi"], "sha256": selected["sha256"],
                      "source_url": selected.get("final_url") or selected["url"], "path": selected["path"],
                      "license": selected.get("license")}
            pdf_path = source_path(root, selected["path"], "research_papers")
            if file_hash(pdf_path) != source["sha256"]:
                raise ValueError("Primary table source checksum mismatch")
            key = [source, primary_tables.pymupdf.VersionBind, 1]
            table_records = cache.get("primary_table_evidence", key)
            logger.info("Primary PDF 1/1 %s; table cache %s", source["doi"],
                        "hit" if table_records is not None else "miss")
            if table_records is None:
                table_records = primary_tables.extract(pdf_path, source, logger)
                cache.put("primary_table_evidence", key, table_records)
        stats = dict(cache.stats)
    knowledge.sync(inventory, [*rows, *table_records])
    persisted = knowledge.query(inventory, {})
    reference = project.project_root / "reports/phase_2_7_final/reference_cells.csv"
    summary = {**knowledge.coverage(persisted), "evaluation": evaluation.evaluate(reference, persisted),
               "batch_records": len(rows) + len(table_records), "primary_table_records": len(table_records)}
    report = root / "metadata/scientific_knowledge_evaluation.json"
    atomic_write(report, lambda stream: json.dump(summary, stream, sort_keys=True, indent=2))
    logger.info("Stage completed: %d records, %s, cache %s, %.3fs",
                len(persisted), summary["statuses"], stats, time.monotonic()-start)
    flush_logger(logger)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build")
    query = commands.add_parser("query")
    for name in knowledge.FIELDS:
        query.add_argument("--" + name.replace("_", "-"))
    declaration = commands.add_parser("import-declaration")
    declaration.add_argument("path", type=Path)
    declaration.add_argument("--part", required=True)
    declaration.add_argument("--url", required=True)
    declaration.add_argument("--provenance", required=True)
    declaration.add_argument("--component")
    args = parser.parse_args()
    try:
        project = load_config()
        settings = _read_yaml(project.project_root / "configs/scientific_evidence.yaml")
        root = (project.project_root / settings["knowledge_base"]).resolve()
        path = root / "metadata/scientific_evidence.sqlite3"
        if args.command == "build":
            result = build(project, root, path, configure_logging(project))
        elif args.command == "query":
            result = knowledge.query(path, {key: getattr(args, key) for key in knowledge.FIELDS})
        else:
            result = local_declarations.import_nexperia(root, args.path, args.part, args.url,
                                                        args.provenance, args.component)
            knowledge.sync(path, result)
        print(json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        print(f"Scientific inventory failed: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


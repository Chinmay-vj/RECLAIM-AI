"""Retrieve structured scientific evidence or query one vector lane."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.rag.common import config
from reclaim_ai.rag.evidence_store import EvidenceStore
from reclaim_ai.rag.retrieval import KnowledgeLookup


def main():
    kb, database = config("rag_knowledge_base"), config("evidence_database")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("document", "chunk", "evidence", "provenance", "conflicts", "coverage",
                                              "index_metadata", "embedding_metadata", "dense", "sparse"))
    parser.add_argument("--state-dir", type=Path, default=Path(kb["state_dir"]))
    parser.add_argument("--backend", choices=("sqlite", "postgresql"), default=os.environ.get("RECLAIM_EVIDENCE_BACKEND", database["default_backend"]))
    parser.add_argument("--id")
    parser.add_argument("--query")
    parser.add_argument("--filters", default="{}")
    parser.add_argument("--filter", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    filters = json.loads(args.filters)
    if not isinstance(filters, dict):
        parser.error("--filters must be a JSON object")
    for pair in args.filter:
        name, separator, value = pair.partition("=")
        if not separator or not name or not value:
            parser.error("--filter must use KEY=VALUE")
        filters[name] = int(value) if name in {"publication_year", "source_page"} else value
    if args.backend not in {"sqlite", "postgresql"}:
        parser.error("RECLAIM_EVIDENCE_BACKEND must be sqlite or postgresql")
    with EvidenceStore(args.state_dir / database["sqlite_file"], postgres=args.backend == "postgresql",
                       initialize=False) as store:
        lookup = KnowledgeLookup(store, args.state_dir)
        operation = args.operation
        if operation in {"dense", "sparse"}:
            result = lookup.search(operation, args.query, filters, args.limit)
        elif operation == "evidence":
            if args.id:
                filters["evidence_id"] = args.id
            result = lookup.evidence(filters, args.limit)
        elif operation in {"document", "chunk", "provenance"}:
            if not args.id:
                parser.error("--id required for this lookup")
            result = getattr(lookup, operation)(args.id)
        elif operation == "conflicts":
            result = lookup.conflicts(args.id)
        else:
            result = getattr(lookup, operation)()
    print(json.dumps({"schema_version": 1, "operation": operation, "result": result},
                     ensure_ascii=True, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

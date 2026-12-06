"""Native Phase 6.3 protocol freeze and resumable evaluation."""
import argparse
from contextlib import closing
import os
import sqlite3

from run_agentic_rag import ROOT, progress
from reclaim_ai.rag.common import config
from reclaim_ai.rag.evidence_store import EvidenceStore
from reclaim_ai.rag.retrieval import KnowledgeLookup
from reclaim_ai.rag.vector_store import VectorStore, query_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("catalog", "freeze", "evaluate", "review"))
    args = parser.parse_args()
    from pathlib import Path
    os.environ.setdefault("RECLAIM_QDRANT_URL", "http://127.0.0.1:6333")
    state = Path(config("rag_knowledge_base")["state_dir"])
    settings = {**query_settings(config("qdrant")), "deployment": "server"}
    cache = ROOT / ".phase_6_2_cache"
    cache.mkdir(exist_ok=True)
    with EvidenceStore(postgres=True, initialize=False,
                       expected_postgres_identity=("reclaim_ai", "reclaim_rag", "public")) as store:
        if args.stage == "catalog":
            from collections import Counter
            fields = ("material", "evidence_category", "measurement_basis", "original_unit",
                      "verification_status", "metric", "waste_category", "source_id")
            for fields_value, count in Counter(tuple(row[field] for field in fields)
                                              for row in store.scan_evidence()).items():
                print(count, *fields_value)
            return
        if args.stage == "review":
            from reclaim_ai.rag.common import read_jsonl
            from reclaim_ai.rag.evaluation import REPORT, jsonl
            from collections import defaultdict

            by_page = defaultdict(list)
            for (data,) in store.execute("SELECT data FROM document_chunks ORDER BY document_id,chunk_id"):
                import json
                chunk = json.loads(data)
                if chunk["kind"] != "structured_evidence":
                    by_page[chunk["document_id"], chunk["source_page"]].append(chunk)
            references = list(read_jsonl(REPORT / "reference_judgments.jsonl"))
            anchors = {}
            for review in references:
                for row in review["positive_records"]:
                    cite = row["citation"]
                    page = (cite["document_id"], cite["source_page"])
                    if page in anchors:
                        continue
                    source_chunks = by_page.get(page, [])
                    excerpts = [{"chunk_id": chunk["chunk_id"], "section": chunk["section_path"],
                                 "excerpt": chunk["chunk_text"][:500]}
                                for chunk in sorted(source_chunks, key=lambda c:
                                                    (c["kind"] != "table_row", c["chunk_id"]))[:3]]
                    anchors[page] = {"document_id": page[0], "source_page": page[1],
                                     "selection_basis": "same indexed page, table rows prioritized",
                                     "excerpts": excerpts}
            jsonl(REPORT / "human_review_packet/source_page_excerpts.jsonl", anchors.values())
            progress(f"Blinded review packet contains indexed excerpts for {len(anchors)} candidate source pages.")
            return
        lookup = KnowledgeLookup(store, state, vector_settings=settings)
        with closing(sqlite3.connect(cache / "model_lock.sqlite3", timeout=30)) as lock:
            lock.execute("BEGIN EXCLUSIVE")
            with VectorStore(state / settings["directory"], settings, lookup.index_metadata()["dense_dimension"],
                             create=False) as vectors:
                from reclaim_ai.rag.evaluation import evaluate
                evaluate(args.stage, lookup, vectors, cache, progress)


if __name__ == "__main__":
    main()

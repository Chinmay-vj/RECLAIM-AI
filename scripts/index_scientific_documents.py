"""Tokenize, embed, and incrementally index the prepared scientific corpus."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.rag.common import REPORT, config, file_sha, key, read_json, write_json
from reclaim_ai.rag.embeddings import BGE, EmbeddingCache
from reclaim_ai.rag.evidence_store import EvidenceStore
from reclaim_ai.rag.indexing import indexing, make_payload, prepare_chunks, ready_points, states, vector_consistency
from reclaim_ai.rag.vector_store import VectorStore, point_id

REQUESTS = {
    "pcb_copper": ("copper concentration copper content PCB waste", {"material": "Cu", "evidence_category": "material_composition"}),
    "pcb_gold": ("gold concentration in printed circuit boards", {"material": "Au", "evidence_category": "material_composition"}),
    "pcb_silver": ("silver mass concentration in waste PCB", {"material": "Ag", "evidence_category": "material_composition"}),
    "ic_material": ("integrated circuit metal composition measured concentration per component", {"component_category": "IC"}),
    "connector_material": ("connector copper gold composition and mass per discrete component", {"component_category": "Connector"}),
    "recovery": ("copper leaching efficiency recovery from PCB feedstock", {"evidence_category": "recovery"}),
    "economic": ("copper benchmark commodity price per pound USD", {"evidence_category": "economic"}),
    "environmental": ("waste PCB energy inventory kWh per kg functional unit", {"evidence_category": "environmental"}),
}


def complete_check(store, vector, signature):
    chunks = [json.loads(data) for (data,) in store.execute("SELECT data FROM document_chunks")]
    ev = {row["evidence_id"]: row for row in store.scan_evidence()}
    sources = {s["source_id"]: s for (data,) in store.execute("SELECT data FROM sources") for s in (json.loads(data),)}
    desired = {point_id(row["chunk_id"]): make_payload(row, sources, ev, signature) for row in chunks}
    return vector_consistency(desired, ready_points(vector), states(store, vector.name), set(ev),
                              {doc for (doc,) in store.execute("SELECT document_id FROM documents")})


def signature_inputs(store, kb, embed):
    declarations = list(store.execute("SELECT document_id,parser_version,content_fingerprint FROM documents ORDER BY document_id"))
    evidence = list(store.execute("SELECT evidence_id,data FROM scientific_evidence ORDER BY evidence_id"))
    sources = list(store.execute("SELECT source_id,data FROM sources ORDER BY source_id"))
    return key([declarations, evidence, sources, kb["chunking"], embed,
                file_sha(ROOT / embed["path"] / "model_receipt.json")])


def verify_source_bytes(store):
    for (data,) in store.execute("SELECT data FROM documents"):
        row = json.loads(data)
        path = Path(row["raw"]["path"])
        if not path.is_file() or file_sha(path) != row["content_fingerprint"]:
            raise ValueError(f"Raw document is stale or missing: {row['document_id']}")


def main():
    kb, embed, qdrant, database = (config(name) for name in (
        "rag_knowledge_base", "bge_m3", "qdrant", "evidence_database"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=Path(kb["state_dir"]))
    parser.add_argument("--backend", choices=("sqlite", "postgresql"), default=database["default_backend"])
    parser.add_argument("--prune-managed", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    coord = args.state_dir.resolve()
    past_path = REPORT / "indexing_metrics.json"
    previous = read_json(past_path) if past_path.exists() else {}

    def log(message):
        print(message, flush=True)

    with EvidenceStore(coord / database["sqlite_file"], postgres=args.backend == "postgresql") as store:
        if not store.execute("SELECT COUNT(*) FROM documents").fetchone()[0]:
            raise SystemExit("Build the scientific knowledge base first")
        desired = signature_inputs(store, kb, embed)
        declared = store.execute("SELECT signature FROM index_versions WHERE collection=?", (qdrant["collection"],)).fetchone()
        if (declared and previous.get("status") == "complete" and previous.get("input_fingerprint") == desired
                and previous.get("state_dir") == str(coord) and previous.get("evidence_backend") == args.backend):
            verify_source_bytes(store)
            with VectorStore(coord / qdrant["directory"], qdrant, embed["dense_dimension"]) as vector:
                audit = complete_check(store, vector, declared[0])
            if all(not v for k, v in audit.items() if k != "matching_vectors"):
                write_json(REPORT / "incremental_reuse.json", {"upserted_vectors": 0, "model_initializations": 0,
                           "status": "unchanged", "consistent_vectors": audit["matching_vectors"],
                           "elapsed_seconds": perf_counter()-start})
                log("Incremental check passed without model initialization or vector upserts")
                return 0
        log("Loading one verified BGE-M3 session from the local checkpoint")
        backend = BGE(embed)
        log(f"Loaded {backend.metadata['dense_dimension']}-dimensional BGE-M3 in "
            f"{backend.metadata['initialization_seconds']:.1f}s")
        records, sources, evidence, summary = prepare_chunks(store, backend, kb["chunking"], log)
        with VectorStore(coord / qdrant["directory"], qdrant, embed["dense_dimension"]) as vector,              EmbeddingCache(coord / "embedding_cache.sqlite3", kb["embedding_cache"], embed["dense_dimension"]) as cache:
            stats, consistency, metadata = indexing(store, vector, cache, backend, records, sources, evidence,
                                                     progress=log, prune=args.prune_managed, previous=previous)
            requests = []
            if stats["status"] == "complete":
                encoded = backend.encode([query for query, _ in REQUESTS.values()], stats["selected_batch_size"])
                pairs = list(zip(REQUESTS.items(), encoded, strict=True))
                cache.put_batch([(key(query), query_vector) for (_, (query, _)), query_vector in pairs], backend.signature)
                for (name, (query, filters)), query_vector in pairs:
                    requests.append({"request": name, "text": query, "filters": filters, "vector": query_vector,
                                     "dense": vector.search("dense", query_vector, filters, limit=3),
                                     "sparse": vector.search("sparse", query_vector, filters, limit=3)})
                once = cache.get(key(REQUESTS["pcb_copper"][0]), backend.signature)
                invalidated = cache.get(key(REQUESTS["pcb_copper"][0]), backend.signature + "-changed")
                assert once is not None and invalidated is None
                write_json(REPORT / "embedding_cache_validation.json", {
                    "actual_query_cache_hit": True, "changed_signature_miss": True,
                    "after_query_probes": cache.statistics(), "indexing_cache": stats["cache"],
                    "limits": kb["embedding_cache"]})
                write_json(REPORT / "retrieval_smoke.json", {"embedding_signature": backend.signature, "requests": requests})
        stats.update(input_fingerprint=desired, state_dir=str(coord), evidence_backend=args.backend,
                     total_elapsed_seconds=perf_counter()-start)
    write_json(REPORT / "chunking_configuration.json", {"config": kb["chunking"],
               "tokenizer_model_max_length": backend.backbone_token_limit, "tokenizer_counts_include_special_tokens": True,
               "structure": "page/section prose, table caption plus headers and row, separate provenance evidence chunks",
               "summary": summary})
    write_json(REPORT / "embedding_model_metadata.json", {**backend.metadata, "embedding_signature": backend.signature,
               "actual_dense_dimension": backend.metadata["dense_dimension"],
               "normalization_finite_checks_passed": stats["status"] == "complete"})
    write_json(REPORT / "embedding_performance.json", {"benchmark": stats["benchmark"],
               "benchmark_inputs": stats["benchmark_inputs"], "selected_batch_size": stats["selected_batch_size"],
               "actual_corpus_indexing_seconds": stats["elapsed_seconds"], "gpu_tensor_memory": stats["gpu_memory"],
               "cold_model_initialization_seconds": backend.metadata["initialization_seconds"]})
    write_json(REPORT / "qdrant_configuration.json", {**qdrant, **metadata,
               "deployment": "persistent development local mode, no network listener",
               "payload_filtering": "Qdrant match filters; dedicated payload indexes omitted in local mode"})
    write_json(REPORT / "database_consistency.json", consistency)
    write_json(REPORT / "indexing_metrics.json", stats)
    log(f"Indexing {stats['status']}: {stats['upserted_vectors']} upserts, "
        f"{stats['cache']['storage_bytes']:,} cache bytes in {stats['total_elapsed_seconds']:.1f}s")
    return 0 if stats["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())

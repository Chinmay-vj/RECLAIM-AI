"""Local Phase 6.2 boundary for evidence lookup and separate dense/sparse retrieval."""

import json

from .common import REPORT, config, key, read_json
from .embeddings import BGE, EmbeddingCache
from .vector_store import FILTER_FIELDS, VectorStore, query_settings


class KnowledgeLookup:
    """Structured lookups stay independent of the embedding model."""

    def __init__(self, store, state_dir, *, vector_settings=None):
        self.store, self.state_dir = store, state_dir
        self.vector_settings = vector_settings if vector_settings is not None else query_settings(config("qdrant"))

        from .evidence_store import candidate_pair, CANDIDATES
        schema = getattr(store, "postgres_schema", None)
        collection = self.vector_settings.get("collection")
        if schema is not None or collection in CANDIDATES:
            candidate_pair(schema, collection)

    def evidence(self, filters=None, limit=50):
        filters = filters or {}
        audit_lookup = bool(filters.keys() & {"evidence_id", "verification_status"})
        return self.store.scan_evidence(filters, limit, usable_only=not audit_lookup)

    def document(self, document_id):
        document = self.store.payload("documents", "document_id", document_id)
        if document is None:
            return None
        return {"document_id": document_id, "source_id": document["source_id"],
                "content_fingerprint": document["content_fingerprint"], "raw": document["raw"],
                "page_count": document["parsed"]["page_count"], "quality_flags": document["parsed"]["quality_flags"]}

    def chunk(self, chunk_id):
        return self.store.payload("document_chunks", "chunk_id", chunk_id)

    def provenance(self, evidence_id):
        evidence = self.store.payload("scientific_evidence", "evidence_id", evidence_id)
        if not evidence:
            return None
        source = self.store.payload("sources", "source_id", evidence["source_id"])
        return {"source": source, "evidence": evidence,
                "verification_events": [json.loads(data) for (data,) in self.store.execute(
                    "SELECT data FROM evidence_verifications WHERE evidence_id=? ORDER BY verification_id", (evidence_id,))],
                "legacy_lineage": [legacy_id for (legacy_id,) in self.store.execute(
                    "SELECT legacy_id FROM evidence_lineage WHERE evidence_id=? ORDER BY legacy_id", (evidence_id,))]}

    def conflicts(self, evidence_id=None):
        query = "SELECT conflict_id,left_id,right_id,reason FROM evidence_conflicts"
        params = ()
        if evidence_id is not None:
            query += " WHERE left_id=? OR right_id=?"
            params = (evidence_id, evidence_id)
        return [dict(zip(("conflict_id", "left_id", "right_id", "reason"), row, strict=True))
                for row in self.store.execute(query + " ORDER BY conflict_id", params)]

    def index_metadata(self):
        name = self.vector_settings["collection"]
        return self.store.payload("index_versions", "collection", name)

    def embedding_metadata(self):
        metadata = self.index_metadata()
        if not metadata:
            return None
        report = REPORT / "embedding_model_metadata.json"
        if report.is_file():
            detail = read_json(report)
            if detail["embedding_signature"] == metadata["embedding_signature"]:
                return detail
        return metadata

    def coverage(self):
        from .knowledge_base import coverage
        return coverage(self.store.scan_evidence())

    def search(self, lane, query, filters=None, limit=5):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Provide a nonempty scientific retrieval query")
        if (lane not in {"dense", "sparse"} or type(limit) is not int or not 1 <= limit <= 100
                or (filters or {}).keys() - FILTER_FIELDS):
            raise ValueError("Invalid retrieval lane, metadata filters or limit")
        meta = self.index_metadata()
        if not meta:
            raise ValueError("Scientific vector index is not initialized")
        kb = config("rag_knowledge_base")
        signature = meta["embedding_signature"]
        with EmbeddingCache(self.state_dir / "embedding_cache.sqlite3", kb["embedding_cache"],
                            meta["dense_dimension"]) as cache:
            encoded = cache.get(key(query), signature)
            if encoded is None:
                backend = BGE(config("bge_m3"))
                if backend.signature != signature:
                    raise ValueError("Query embedding configuration differs from active index")
                encoded = backend.encode([query], 1)[0]
                cache.put_batch([(key(query), encoded)], signature)
        return self.search_encoded(lane, encoded, filters, limit)

    def search_encoded(self, lane, encoded, filters=None, limit=5):
        meta = self.index_metadata()
        if not meta:
            raise ValueError("Scientific vector index is not initialized")
        qdrant = self.vector_settings
        with VectorStore(self.state_dir / qdrant["directory"], qdrant,
                         meta["dense_dimension"], create=False) as vectors:
            return vectors.search(lane, encoded, filters, limit)

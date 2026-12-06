"""Hybrid search against the active scientific index and authoritative evidence store."""

from contextlib import contextmanager
import gc
import json
import sqlite3
from time import perf_counter

from .common import canonical, config, key
from .embeddings import BGE, EmbeddingCache
from .evidence_store import FIELDS
from .vector_store import FILTER_FIELDS, VectorStore, point_id

EXTRA_FIELDS = {"component_identity", "measurement_basis", "applicability_constraints", "metric"}
FILTERS = FILTER_FIELDS | FIELDS.keys() | EXTRA_FIELDS


class StageCache:
    def __init__(self, path, limit, progress):
        self.path, self.limit, self.progress = path, limit, progress
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, data TEXT NOT NULL, used REAL)")

    @contextmanager
    def connect(self):
        from contextlib import closing
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            yield db

    def get(self, stage, identity):
        cache_id = key([stage, identity])
        with self.connect() as db:
            row = db.execute("SELECT data FROM results WHERE id=?", (cache_id,)).fetchone()
            if row:
                db.execute("UPDATE results SET used=julianday('now') WHERE id=?", (cache_id,))
        self.progress(f"{stage} cache {'hit' if row else 'miss'}")
        return json.loads(row[0]) if row else None

    def put(self, stage, identity, value):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO results VALUES (?,?,julianday('now'))",
                       (key([stage, identity]), canonical(value)))
            db.execute("DELETE FROM results WHERE id IN (SELECT id FROM results "
                       "ORDER BY used DESC,id LIMIT -1 OFFSET ?)", (self.limit,))


def release_cuda(torch):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evidence_version(lookup):
    # Include provenance and conflict edits, even when a measurement fingerprint stays unchanged.
    store = lookup.store
    tables = ("scientific_evidence", "sources", "documents", "document_sources", "document_chunks",
              "chunk_evidence", "evidence_verifications", "evidence_conflicts", "indexed_chunks")
    snapshot = {table: list(store.execute(f"SELECT * FROM {table} ORDER BY 1,2")) for table in tables}
    return key([lookup.index_metadata(), snapshot])


def structured_records(lookup, filters):
    sql_filters = {name: value for name, value in filters.items() if name in FIELDS}
    rows = lookup.store.scan_evidence(sql_filters)
    def matches(row):
        if row["verification_status"] == "rejected":
            return False
        if any(row.get(name) != filters[name] for name in EXTRA_FIELDS & filters.keys()
               if name != "applicability_constraints"):
            return False
        if "applicability_constraints" in filters and filters["applicability_constraints"] not in row["applicability_constraints"]:
            return False
        if "evidence_ids" in filters and row["evidence_id"] != filters["evidence_ids"]:
            return False
        if "source_page" in filters and row["source_page"] != filters["source_page"]:
            return False
        if "document_id" in filters:
            return lookup.store.execute(
                "SELECT 1 FROM chunk_evidence JOIN document_chunks USING(chunk_id) "
                "WHERE evidence_id=? AND document_id=?", (row["evidence_id"], filters["document_id"])
            ).fetchone() is not None
        return True
    result = [row for row in rows if matches(row)]
    source_filters = filters.keys() & {"publication_year", "source_access_status"}
    if source_filters:
        result = [row for row in result if all(
            (lookup.store.payload("sources", "source_id", row["source_id"]) or {}).get(
                "access_status" if name == "source_access_status" else name) == filters[name]
            for name in source_filters)]
    return result


def fuse(lanes, constant):
    hits = {}
    for lane, rows in lanes.items():
        for rank, row in enumerate(sorted(rows, key=lambda item: (-item["score"], item["point_id"])), 1):
            hit = hits.setdefault(row["point_id"], {**row, "lanes": {}, "rrf_score": 0.0})
            hit["lanes"][lane] = {"rank": rank, "score": row["score"]}
            hit["rrf_score"] += 1 / (constant + rank)
    return sorted(hits.values(), key=lambda hit: (-hit["rrf_score"], hit["point_id"]))


class HybridRetrieval:
    def __init__(self, lookup, vectors, settings, cache, progress):
        self.lookup, self.vectors, self.settings = lookup, vectors, settings
        self.cache, self.progress = cache, progress
        self.meta = lookup.index_metadata()

    def encode(self, query, version):
        import torch

        settings = config("bge_m3")
        signature = self.meta["embedding_signature"]
        device = settings["device"] if torch.cuda.is_available() else "cpu"
        identity = key([query, version, settings, device])
        with EmbeddingCache(self.cache.path.parent / "embedding_cache.sqlite3",
                            config("rag_knowledge_base")["embedding_cache"], self.meta["dense_dimension"]) as cache:
            cached = cache.get(identity, signature)
            self.progress(f"embedding cache {'hit' if cached else 'miss'}")
            if cached:
                return cached
            try:
                encoded = self.embed(query, settings, device)
            except torch.cuda.OutOfMemoryError:
                self.progress("BGE-M3 GPU allocation failed. Retrying on CPU.")
                encoded = None
            if encoded is None:
                release_cuda(torch)
                identity = key([query, version, settings, "cpu"])
                encoded = cache.get(identity, signature)
                if encoded is None:
                    encoded = self.embed(query, settings, "cpu")
            cache.put_batch([(identity, encoded)], signature)
            return encoded

    def embed(self, query, settings, device):
        import torch

        runtime = {**settings, "device": device, "precision": "fp32" if device == "cpu" else settings["precision"]}
        self.progress(f"Initializing BGE-M3 on {device}")
        if device.startswith("cuda"):
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(device)
        backend = None
        try:
            backend = BGE(runtime)
            metadata = self.lookup.embedding_metadata()
            if not all(backend.metadata.get(field) == metadata.get(field) for field in
                       ("revision", "files", "max_length", "dense_dimension")):
                raise ValueError("BGE-M3 checkpoint or configuration differs from active index")
            return backend.encode([query], 1)[0]
        finally:
            if backend is not None:
                self.progress(f"BGE-M3 memory {backend.memory()}")
            del backend
            release_cuda(torch)
            if device.startswith("cuda") and torch.cuda.is_initialized():
                self.progress(f"BGE-M3 post-release allocated bytes {torch.cuda.memory_allocated(device)}, "
                              f"reserved bytes {torch.cuda.memory_reserved(device)}")

    def search(self, query, filters, records, version, *, lanes=("dense", "sparse")):
        allowed = {row["evidence_id"] for row in records}
        metadata = {name: value for name, value in filters.items() if name in FILTER_FIELDS}
        # Filter absent payload fields through eligible PostgreSQL evidence IDs.
        ids_only = bool(filters.keys() & (EXTRA_FIELDS | {"independent_study_group", "evidence_id", "dimension"}))
        ids_only |= filters.get("verification_status") == "rejected"
        identity = [query, filters, version, self.vectors.name, self.vectors.settings,
                    config("bge_m3"), self.settings]
        if lanes != ("dense", "sparse"):
            identity.append(lanes)
        cached = self.cache.get("retrieval", identity)
        if cached is not None:
            return cached
        embedding_started = perf_counter()
        encoded = self.encode(query, version)
        self.progress(f"timing embedding {perf_counter() - embedding_started:.6f}")
        started = perf_counter()
        by_lane = {}
        for lane in lanes:
            lane_identity = [query, filters, version, self.vectors.name, self.vectors.settings,
                             config("bge_m3"), lane, self.settings[f"{lane}_top_k"]]
            rows = self.cache.get("vector_lane", lane_identity)
            if rows is None:
                lane_started = perf_counter()
                rows = self.vectors.search(lane, encoded, metadata, self.settings[f"{lane}_top_k"],
                                           evidence_any=sorted(allowed) if ids_only else None)
                self.progress(f"timing {lane} {perf_counter() - lane_started:.6f}")
                self.cache.put("vector_lane", lane_identity, rows)
            by_lane[lane] = rows
        candidates, seen = [], set()
        fusion_started = perf_counter()
        if len(by_lane) == 1:
            lane, rows = next(iter(by_lane.items()))
            ordered = [{**row, "lanes": {lane: {"rank": rank, "score": row["score"]}}}
                       for rank, row in enumerate(sorted(rows, key=lambda row: (-row["score"], row["point_id"])), 1)]
        else:
            ordered = fuse(by_lane, self.settings["rrf_constant"])
            self.progress(f"timing fusion {perf_counter() - fusion_started:.6f}")
        for hit in ordered:
            payload = hit["payload"]
            if payload["embedding_signature"] != self.meta["embedding_signature"]:
                continue
            chunk = self.lookup.chunk(payload["chunk_id"])
            if (not chunk or hit["point_id"] != point_id(chunk["chunk_id"])
                    or any(chunk[field] != payload[field] for field in
                           ("content_fingerprint", "document_id", "source_id", "source_page"))):
                continue
            linked = set(chunk["related_evidence_ids"])
            # Omit mixed-status chunks when some of their linked evidence fails the authoritative filter.
            if linked and not linked <= allowed:
                continue
            equivalence = [chunk["source_id"], chunk["document_id"], chunk["source_page"],
                           " ".join(chunk["chunk_text"].split()), sorted(linked)]
            digest = key(equivalence)
            if digest not in seen:
                seen.add(digest)
                candidates.append({**hit, "text": chunk["chunk_text"]})
            if len(candidates) == self.settings["fused_candidates"]:
                break
        result = {"lane_counts": {lane: len(rows) for lane, rows in by_lane.items()}, "candidates": candidates}
        self.progress(f"Retrieval {result['lane_counts']}, fused {len(candidates)}, {perf_counter()-started:.2f}s")
        self.cache.put("retrieval", identity, result)
        return result



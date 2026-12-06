"""Incremental chunk reconciliation and resumable, version-aware vector indexing."""

from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from .common import canonical, file_sha, key
from .documents import chunks
from .embeddings import benchmark
from .vector_store import point_id

MANAGED = "reclaim-scientific-6.1"


def prepare_chunks(store, backend, settings, progress):
    docs = [json.loads(row[0]) for row in store.execute("SELECT data FROM documents ORDER BY document_id")]
    evidence = store.scan_evidence()
    source_rows = {row["source_id"]: row for (data,) in store.execute("SELECT data FROM sources")
                   for row in (json.loads(data),)}
    by_fingerprint = {}
    for row in evidence:
        if row["verification_status"] not in {"rejected", "unresolved"} and row["normalized_value"] is not None:
            by_fingerprint.setdefault(row["source_fingerprint"], []).append(row)
    summary = {"documents": len(docs), "regenerated_documents": 0, "reused_documents": 0,
               "new_chunks": 0, "removed_chunks": 0, "oversize_exclusions": []}
    for position, doc in enumerate(docs, 1):
        if not Path(doc["raw"]["path"]).is_file() or file_sha(doc["raw"]["path"]) != doc["content_fingerprint"]:
            raise ValueError(f"Source file is missing or stale: {doc['document_id']}")
        source = source_rows[doc["source_id"]]
        related = by_fingerprint.get(doc["content_fingerprint"], [])
        cfg = {**settings, "tokenizer_signature": backend.signature}
        signature = key([doc["content_fingerprint"], doc["parsed"]["parser_version"], cfg,
                         source["access_status"], related])
        generated = store.execute("SELECT signature,data FROM chunk_generations WHERE document_id=?",
                                  (doc["document_id"],)).fetchone()
        if generated and generated[0] == signature:
            summary["reused_documents"] += 1
            summary["oversize_exclusions"].extend(json.loads(generated[1])["oversize_exclusions"])
            continue
        rows, exclusions = chunks(doc, source, backend.token_count, cfg, related)
        exclusions = [{**item, "document_id": doc["document_id"]} for item in exclusions]
        with store.transaction():
            added, removed = store.reconcile_chunks(doc["document_id"], rows, signature,
                                                    {"oversize_exclusions": exclusions})
        summary["regenerated_documents"] += 1
        summary["new_chunks"] += added
        summary["removed_chunks"] += removed
        summary["oversize_exclusions"].extend(exclusions)
        progress(f"Chunking document {position}/{len(docs)}: {len(rows)} chunks")
    records = [json.loads(row[0]) for row in store.execute("SELECT data FROM document_chunks ORDER BY chunk_id")]
    summary["total_chunks"] = len(records)
    summary["unique_text_fingerprints"] = len({row["content_fingerprint"] for row in records})
    summary["kinds"] = dict(Counter(row["kind"] for row in records))
    summary["actual_max_tokens"] = max((row["token_count"] for row in records), default=0)
    return records, source_rows, {row["evidence_id"]: row for row in evidence}, summary


def make_payload(chunk, sources, evidence, signature):
    source = sources[chunk["source_id"]]
    references = [evidence[identity] for identity in chunk["related_evidence_ids"]]
    result = {"managed_by": MANAGED, "embedding_signature": signature,
              **{k: chunk[k] for k in ("chunk_id", "document_id", "source_id", "source_page", "source_access_status",
                                      "content_fingerprint", "kind")},
              "evidence_ids": chunk["related_evidence_ids"], "source_section": chunk["section_path"],
              "publication_year": source.get("publication_year"),
              "source_fingerprint": chunk["document_id"].removeprefix("doc-")
              if chunk["document_id"].startswith("doc-") else source["source_fingerprint"],
              "source_type": source["source_type"]}
    for field in ("material", "waste_category", "component_category", "evidence_category", "verification_status"):
        values = sorted({row[field] for row in references if row[field] is not None})
        result[field] = values[0] if len(values) == 1 else values if values else None
    if not references:
        result["verification_status"] = "unassessed_document"
    result["payload_fingerprint"] = key(result)
    return result


def ready_points(vector_store):
    return {str(point.id): point.payload or {} for point in vector_store.points()}


def vector_consistency(expected, actual, registered, evidence_ids=None, document_ids=None):
    missing, stale, orphan, incompatible, invalid_references, uncommitted = [], [], [], [], [], []
    for identity, payload in expected.items():
        present = actual.get(identity)
        if present is None:
            missing.append(identity)
        elif present != payload:
            stale.append(identity)
        if registered.get(payload["chunk_id"]) != (payload["payload_fingerprint"], "ready"):
            uncommitted.append(identity)
    for identity, payload in actual.items():
        if identity not in expected:
            orphan.append(identity)
        if identity in expected and payload.get("embedding_signature") != expected[identity]["embedding_signature"]:
            incompatible.append(identity)
        if ((document_ids is not None and payload.get("document_id") not in document_ids)
            or (evidence_ids is not None and set(payload.get("evidence_ids") or []) - evidence_ids)):
            invalid_references.append(identity)
    return {"missing_vectors": missing, "stale_vectors": stale, "orphan_vectors": orphan,
            "incompatible_embedding_signatures": incompatible, "invalid_references": invalid_references,
            "uncommitted_index_states": uncommitted,
            "matching_vectors": len(expected) - len(missing) - len(stale)}


def states(store, collection):
    return {chunk: (fingerprint, status) for chunk, fingerprint, status in store.execute(
        "SELECT chunk_id,fingerprint,status FROM indexed_chunks WHERE collection=?", (collection,))}


def indexing(store, vectors, cache, backend, records, sources, evidence, *, progress, prune=False, previous=None):
    started = perf_counter()
    previous = previous or {}
    name = vectors.name
    signature = backend.signature
    index_metadata = {"backend": "qdrant_local", "collection": name, "model": backend.metadata["model_id"],
                      "model_revision": backend.metadata["revision"], "embedding_signature": signature,
                      "dense_dimension": backend.metadata["dense_dimension"], "dense_distance": "cosine",
                      "sparse": "BGE-M3 lexical weights", "payload_schema_version": 1}
    stored = store.execute("SELECT signature FROM index_versions WHERE collection=?", (name,)).fetchone()
    if stored and stored[0] != signature:
        raise ValueError("Collection is pinned to a different embedding identity. Select a new collection version.")
    with store.transaction():
        store.insert("index_versions", {"collection": name, "signature": signature, "data": canonical(index_metadata)},
                     ("collection",))
    expected = {point_id(chunk["chunk_id"]): make_payload(chunk, sources, evidence, signature) for chunk in records}
    present = ready_points(vectors)
    registered = states(store, name)
    pending = [chunk for chunk in records if present.get(point_id(chunk["chunk_id"])) != expected[point_id(chunk["chunk_id"])]
               or registered.get(chunk["chunk_id"]) != (expected[point_id(chunk["chunk_id"])]["payload_fingerprint"], "ready")]
    stats = {"collection": name, "total_desired_vectors": len(records), "unchanged_vectors": len(records)-len(pending),
             "upserted_vectors": 0, "deleted_managed_orphans": 0, "live_embedding_inputs": 0, "failed_batches": [],
             "benchmark": [], "benchmark_inputs": 0}
    batch = int(previous.get("selected_batch_size") or backend.settings["batch_size"])
    if batch not in {8, 16, 32}:
        raise ValueError("Embedding batch size outside verified limits")
    if pending and not stored and len(pending) >= 16:
        sample = pending[:16]
        # Benchmark the same actual chunks at both batch sizes, then cache the winning vectors.
        batch, encoded, timings = benchmark(backend, [row["chunk_text"] for row in sample])
        cache.put_batch([(row["content_fingerprint"], vector) for row, vector in zip(sample, encoded, strict=True)], signature)
        stats["benchmark"] = timings
        stats["benchmark_inputs"] = sum(row.get("chunks", 0) for row in timings)
    stats["selected_batch_size"] = batch
    for position in range(0, len(pending), batch):
        tick = perf_counter()
        current = pending[position:position+batch]
        items = [expected[point_id(row["chunk_id"])] for row in current]
        with store.transaction():
            for item in items:
                store.insert("indexed_chunks", {"collection": name, "chunk_id": item["chunk_id"],
                             "fingerprint": item["payload_fingerprint"], "status": "pending"}, ("collection", "chunk_id"))
        try:
            encoded, to_encode = {}, {}
            for row in current:
                fingerprint = row["content_fingerprint"]
                if fingerprint in encoded or fingerprint in to_encode:
                    continue
                value = cache.get(fingerprint, signature)
                if value is None:
                    to_encode[fingerprint] = row["chunk_text"]
                else:
                    encoded[fingerprint] = value
            if to_encode:
                try:
                    values = backend.encode(list(to_encode.values()), batch)
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower() or batch <= 1:
                        raise
                    backend.torch.cuda.empty_cache()
                    values = backend.encode(list(to_encode.values()), max(1, batch//2))
                    stats["retry_smaller_batch"] = stats.get("retry_smaller_batch", 0) + 1
                new = dict(zip(to_encode, values, strict=True))
                cache.put_batch(list(new.items()), signature)
                stats["live_embedding_inputs"] += len(new)
                encoded.update(new)
            vectors.put([(item, encoded[row["content_fingerprint"]]) for row, item in zip(current, items, strict=True)])
            with store.transaction():
                for item in items:
                    store.execute("UPDATE indexed_chunks SET status=? WHERE collection=? AND chunk_id=?",
                                  ("ready", name, item["chunk_id"]))
            stats["upserted_vectors"] += len(items)
        except (ValueError, RuntimeError, OSError) as exc:
            stats["failed_batches"].append({"chunk_ids": [item["chunk_id"] for item in items], "error": str(exc)})
            break
        count = min(position + batch, len(pending))
        elapsed = perf_counter() - started
        eta = elapsed * (len(pending)-count) / count
        progress(f"Indexed {count}/{len(pending)} | batch {perf_counter()-tick:.2f}s | "
                 f"elapsed {elapsed:.1f}s | ETA {eta:.1f}s | cache hits {cache.hits}")
        if position == 0 or position // batch % 8 == 0:
            peak = backend.memory().get("peak_allocated_bytes")
            if peak is not None:
                progress(f"GPU tensor peak {peak / 1048576:.0f} MiB | cache {cache.path.stat().st_size:,} bytes")
    # Only remove obsolete points from this pipeline, and only after successful upserts.
    if prune and not stats["failed_batches"]:
        orphan = [identity for identity, data in present.items()
                  if identity not in expected and data.get("managed_by") == MANAGED]
        vectors.delete(orphan)
        stats["deleted_managed_orphans"] = len(orphan)
    actual = ready_points(vectors)
    final = vector_consistency(expected, actual, states(store, name), set(evidence), {row["document_id"] for row in records})
    stats["elapsed_seconds"] = perf_counter() - started
    stats["gpu_memory"] = backend.memory()
    stats["cache"] = cache.statistics()
    stats["status"] = "complete" if not stats["failed_batches"] and all(not value for key, value in final.items()
                                                                      if key != "matching_vectors") else "partial"
    return stats, final, index_metadata

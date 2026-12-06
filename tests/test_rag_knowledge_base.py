"""Focused scientific schema, provenance, incremental store and vector smoke tests."""

import sqlite3

import pytest

from reclaim_ai.rag.common import key
from reclaim_ai.rag.documents import chunks, load_document
from reclaim_ai.rag.embeddings import EmbeddingCache, validate_embedding
from reclaim_ai.rag.evidence_schema import record, validate
from reclaim_ai.rag.evidence_store import EvidenceStore
from reclaim_ai.rag.indexing import vector_consistency
from reclaim_ai.rag.unit_normalization import normalize, uncertainty
from reclaim_ai.rag.vector_store import VectorStore, point_id


@pytest.mark.parametrize(("value", "unit", "expected"),
                         [(1, "wt%", "10000"), (1, "g/kg", "1000"), (1, "mg/kg", "1"),
                          (1, "kg/tonne", "1000"), (.01, "mass fraction", "10000"),
                          (1, "ppm by mass", "1"), (1, "mg/g", "1000")])
def test_mass_concentrations(value, unit, expected):
    assert normalize(value, unit, "concentration", "kg of solid")[:2] == (expected, "mg/kg")


def test_units_observe_dimensional_and_uncertainty_boundaries():
    assert normalize(2, "g/component", "absolute_material_mass", "component")[:2] == ("2000", "mg/component")
    assert normalize("3,300", "USD/troy_oz", "currency", "per troy_oz")[:2] == ("3300", "USD/troy_oz")
    assert normalize("1", "kg/metric tonne", "concentration", "metric tonne")[:2] == ("1000", "mg/kg")
    assert normalize("3.6", "MJ/kg", "energy", "kg")[:2] == ("1", "kWh/kg")
    assert normalize("24", "t/day", "process_throughput", "day")[:2] == ("1000", "kg/h")
    assert normalize(95, "%", "leaching_efficiency", "metal in stage feed")[:2] == ("0.95", "fraction")
    for unit, dimension, denominator in (("ppm", "concentration", "unknown basis"),
                                         ("mg/kg", "absolute_material_mass", "component"), ("%", "product_purity", ""),
                                         ("kWh", "currency", "per board")):
        with pytest.raises(ValueError):
            normalize(1, unit, dimension, denominator)
    measured, _, factor = normalize(None, "mg/kg", "concentration", "kg")
    assert measured is None
    result = uncertainty("observed_range", lower=2, upper=9, factor=factor)
    assert result["uncertainty_type"] == "observed_range"
    assert result["normalized_lower_bound"] == "2" and result["normalized_uncertainty_value"] is None


def source():
    return {"source_id": "primary", "source_key": "10.1000/fixture", "source_type": "primary_research",
            "study_group": "study:fixture", "source_fingerprint": "a"*64, "access_status": "local"}


def claim(s, value):
    return record(s, {"id": f"legacy-{value}"}, category="material_composition", dimension="concentration",
                  metric="metal_content", material="Cu", waste="pcb_assembly", basis="whole_board",
                  denominator="kg of board", measured=value, unit="wt%", locator={"page": 2, "row": "A"},
                  status="source_checked", detail="checked fixture", page=2)


def test_schema_rejects_false_review_and_corroboration():
    row = claim(source(), 10)
    with pytest.raises(ValueError, match="review receipt"):
        validate({**row, "verification_status": "human_reviewed"})
    with pytest.raises(ValueError, match="distinct"):
        validate({**row, "verification_status": "independently_corroborated", "corroborating_study_groups": ["study:fixture"]})
    assert row["component_identity"] is None and row["sample_size"] is None


def test_sqlite_idempotence_conflict_and_foreign_keys(tmp_path):
    db = tmp_path / "store.sqlite"
    s = source()
    a, b = claim(s, 10), claim(s, 11)
    with EvidenceStore(db) as store:
        with store.transaction():
            store.put_source(s)
            assert store.put_evidence(a) == "imported"
            assert store.put_evidence(a) == "unchanged"
            assert store.put_evidence(b) == "imported"
        assert len(store.scan_evidence({"material": "Cu"})) == 2
        assert store.execute("SELECT COUNT(*) FROM evidence_conflicts").fetchone()[0] == 1
        assert store.execute("SELECT COUNT(*) FROM independent_study_groups").fetchone()[0] == 1
        with pytest.raises(sqlite3.IntegrityError):
            with store.transaction():
                store.put_evidence({**a, "source_id": "absent"})
    with EvidenceStore(db) as reopened:
        assert len(reopened.scan_evidence()) == 2


def test_document_and_chunk_stability_retain_table_headers(tmp_path):
    path = tmp_path / "evidence.csv"
    path.write_text("Sample,Cu mg/kg\nA,50\nB,51\n")
    parsed = load_document(path)
    doc = {"document_id": "doc-fixture", "parsed": parsed, "content_fingerprint": "a"*64}
    args = dict(target_tokens=50, max_tokens=60, overlap_tokens=7, version="fixture")
    tokenizer = lambda text: len(text.split())
    first, omissions = chunks(doc, source(), tokenizer, args)
    second, _ = chunks(doc, source(), tokenizer, args)
    assert not omissions and first == second and len(first) == 2
    assert all("Sample | Cu mg/kg" in chunk["chunk_text"] for chunk in first)
    assert first[0]["chunk_id"] != first[1]["chunk_id"]
    assert first[0]["source_page"] is None


def test_pdf_page_provenance_and_atomic_quantities(tmp_path):
    import pymupdf
    path = tmp_path / "fixture.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), "Results\nSample A contains 400 mg/kg copper.")
        pdf.new_page().insert_text((40, 40), "Discussion\nSecond page independently located.")
        pdf.save(path)
    parsed = load_document(path)
    doc = {"document_id": "doc-fixture", "parsed": parsed, "content_fingerprint": "b"*64}
    rows, _ = chunks(doc, source(), lambda t: len(t.split()), dict(target_tokens=5, max_tokens=12, overlap_tokens=1, version="test"))
    assert set(row["source_page"] for row in rows) == {1, 2}
    assert any("400 mg/kg" in row["chunk_text"] for row in rows)
    assert not any("Second page" in row["chunk_text"] and "copper" in row["chunk_text"] for row in rows)


def test_chunk_reconciliation_and_embedding_cache(tmp_path):
    vector = validate_embedding([1., 0.], {"indices": [4], "values": [.75]}, 2)
    with pytest.raises(ValueError):
        validate_embedding([float("nan"), 0], vector["sparse"], 2)
    with pytest.raises(ValueError):
        validate_embedding([1, 0], {"indices": [1, 1], "values": [1., 2.]}, 2)
    with EmbeddingCache(tmp_path / "cache.sqlite", {"max_bytes": 4096, "max_entries": 1}, 2) as cache:
        cache.put_batch([("a", vector)], "m1")
        assert cache.get("a", "m1") == vector and cache.get("a", "m2") is None
        cache.put_batch([("b", vector)], "m1")
        assert cache.get("a", "m1") is None and cache.statistics()["evictions"] == 1
    with EvidenceStore(tmp_path / "db.sqlite") as store:
        with store.transaction():
            store.put_source(source())
            doc = {"source_id": "primary", "document_id": "doc1", "content_fingerprint": "a"*64,
                   "parsed": {"parser_version": "fixture"}}
            store.put_document(doc)
            chunk = {"document_id": "doc1", "source_id": "primary", "chunk_id": "x",
                     "content_fingerprint": key("chunk"), "related_evidence_ids": []}
            assert store.reconcile_chunks("doc1", [chunk], "v1", {}) == (1, 0)
            assert store.reconcile_chunks("doc1", [chunk], "v1", {}) == (0, 0)
            assert store.reconcile_chunks("doc1", [], "v2", {}) == (0, 1)


def test_qdrant_local_dense_sparse_update_and_delete(tmp_path):
    settings = {"collection": "fixture", "dense_name": "dense", "sparse_name": "sparse"}
    payload = {"chunk_id": "a", "source_id": "primary", "material": "Cu"}
    vector = {"dense": [1., 0.], "sparse": {"indices": [4], "values": [.75]}}
    with VectorStore(tmp_path / "qdrant", settings, 2) as store:
        store.put([(payload, vector)])
        store.put([(payload, vector)])
        assert len(list(store.points())) == 1
    with VectorStore(tmp_path / "qdrant", settings, 2) as store:
        assert store.search("dense", vector, {"material": "Cu"})[0]["payload"] == payload
        assert store.search("sparse", vector, {"material": "Au"}) == []
        store.put([({**payload, "material": "Ag"}, vector)])
        assert store.search("sparse", vector, {"material": "Ag"})[0]["point_id"] == point_id("a")
        store.delete([point_id("a")])
        assert not list(store.points())


def test_cross_store_partial_state_and_invalid_references():
    right = {"chunk_id": "chunk", "payload_fingerprint": "p", "embedding_signature": "known",
             "document_id": "d", "evidence_ids": ["ev"]}
    result = vector_consistency({"point": right}, {"point": {**right, "embedding_signature": "bad",
                                                            "evidence_ids": ["unknown"]}, "other": {}},
                                {"chunk": ("p", "pending")}, {"ev"}, {"d"})
    assert result["stale_vectors"] == ["point"]
    assert result["orphan_vectors"] == ["other"]
    assert result["incompatible_embedding_signatures"] == ["point"]
    assert result["uncommitted_index_states"] == ["point"]
    assert result["invalid_references"] == ["point", "other"]
def test_index_retries_pending_vector_from_cached_embedding(tmp_path):
    from reclaim_ai.rag.indexing import indexing

    s = source()
    settings = {"collection": "fixture", "dense_name": "dense", "sparse_name": "sparse"}
    with EvidenceStore(tmp_path / "store.sqlite") as store, \
         EmbeddingCache(tmp_path / "cache.sqlite", {"max_bytes": 4096, "max_entries": 10}, 2) as cache, \
         VectorStore(tmp_path / "qdrant", settings, 2) as vectors:
        chunk = {"document_id": "doc1", "source_id": "primary", "chunk_id": "x", "chunk_text": "fixture",
                 "content_fingerprint": key("fixture"), "source_page": 1, "source_access_status": "local",
                 "kind": "prose", "section_path": "Results", "related_evidence_ids": []}
        with store.transaction():
            store.put_source(s)
            store.put_document({"source_id": "primary", "document_id": "doc1", "content_fingerprint": "a"*64,
                                "parsed": {"parser_version": "fixture"}})
            store.reconcile_chunks("doc1", [chunk], "v1", {})
        class Backend:
            signature = "fixture"
            metadata = {"model_id": "fixture", "revision": "v1", "dense_dimension": 2}
            settings = {"batch_size": 8}
            calls = 0
            def encode(self, texts, batch):
                self.calls += len(texts)
                return [{"dense": [1, 0], "sparse": {"indices": [3], "values": [1]}} for _ in texts]
            def memory(self):
                return {}

        original = vectors.put
        def fail(rows):
            raise RuntimeError("fixture interrupted batch")
        vectors.put = fail
        backend = Backend()
        pending, audit, _ = indexing(store, vectors, cache, backend, [chunk], {"primary": s}, {}, progress=lambda _: None)
        assert pending["status"] == "partial" and audit["missing_vectors"]
        vectors.put = original
        complete, audit, _ = indexing(store, vectors, cache, backend, [chunk], {"primary": s}, {}, progress=lambda _: None)
        assert complete["status"] == "complete" and audit["matching_vectors"] == 1
        assert backend.calls == 1 and complete["cache"]["hits"] == 1

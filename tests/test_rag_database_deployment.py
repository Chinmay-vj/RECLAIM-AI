from contextlib import closing
import sqlite3

import pytest

from reclaim_ai.rag.database_migration import compare_evidence, compare_vectors, evidence_manifest, sqlite_backup
from reclaim_ai.rag.evidence_store import EvidenceStore
from reclaim_ai.rag.vector_store import VectorStore, query_settings


def test_sqlite_backup_copies_committed_wal(tmp_path):
    source, snapshot = tmp_path / "original.sqlite3", tmp_path / "backup.sqlite3"
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE check_wal(value INTEGER)")
        writer.execute("INSERT INTO check_wal VALUES (42)")
        writer.commit()
        assert source.with_suffix(".sqlite3-wal").stat().st_size > 0
        sqlite_backup(source, snapshot)
        with closing(sqlite3.connect(snapshot)) as copy:
            assert copy.execute("SELECT value FROM check_wal").fetchone() == (42,)


def test_evidence_migration_rolls_back_and_is_idempotent(tmp_path):
    with EvidenceStore(tmp_path / "original.db") as source, EvidenceStore(tmp_path / "target.db") as target:
        source.insert("sources", {"source_id": "source", "source_key": "uri", "data": "{}"})
        source.insert("independent_study_groups", {"group_id": "study", "data": "{}"})
        assert evidence_manifest(source)["sources"]["count"] == 1
        target.insert("independent_study_groups", {"group_id": "study", "data": '{"changed":true}'})
        with pytest.raises(ValueError, match="conflicting"):
            with target.transaction():
                compare_evidence(source, target, "scientific", "scientific", write=True)
        assert target.execute("SELECT count(*) FROM sources").fetchone() == (0,)
        target.execute("DELETE FROM independent_study_groups")
        with target.transaction():
            first = compare_evidence(source, target, "scientific", "scientific", write=True)
        with target.transaction():
            retry = compare_evidence(source, target, "scientific", "scientific", write=True)
        assert first["sources"]["inserted"] == 1
        assert retry["sources"]["inserted"] == 0
        assert retry["sources"]["sha256"] == first["sources"]["sha256"]


def test_vector_migration_preserves_lanes_and_filters(tmp_path):
    settings = {"deployment": "local", "collection": "test", "dense_name": "dense", "sparse_name": "sparse"}
    with VectorStore(tmp_path / "original", settings, 3) as source:
        with VectorStore(tmp_path / "copy", settings, 3) as target:
            payload = {"chunk_id": "chunk-fixture", "material": "Cu", "verification_status": "source_checked"}
            vector = {"dense": [0.6, 0.8, 0.0], "sparse": {"indices": [7, 2], "values": [0.5, 0.8]}}
            source.put([(payload, vector)])
            assert compare_vectors(source, target, 3, write=True)["inserted"] == 1
            assert compare_vectors(source, target, 3, write=True)["inserted"] == 0
            for lane in ("dense", "sparse"):
                assert source.search(lane, vector, {"material": "Cu"}) == target.search(lane, vector, {"material": "Cu"})
                assert target.search(lane, vector, {"material": "Ag"}) == []
            target.put([({**payload, "verification_status": "rejected"}, vector)])
            with pytest.raises(ValueError, match="payload"):
                compare_vectors(source, target, 3, write=True)


def test_server_configuration_does_not_fall_back(tmp_path, monkeypatch):
    settings = {"deployment": "local", "collection": "test", "dense_name": "dense", "sparse_name": "sparse"}
    monkeypatch.setenv("RECLAIM_QDRANT_BACKEND", "server")
    monkeypatch.setenv("RECLAIM_QDRANT_COLLECTION", "explicit")
    monkeypatch.delenv("RECLAIM_QDRANT_URL", raising=False)
    with pytest.raises(ValueError, match="RECLAIM_QDRANT_URL"):
        VectorStore(tmp_path / "unused", query_settings(settings), 3)
    assert not (tmp_path / "unused").exists()

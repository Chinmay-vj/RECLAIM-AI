"""Transactional v1 evidence store with SQLite and PostgreSQL adapters."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3

from .common import canonical, key
from .evidence_schema import validate

ARCHIVE = "reclaim_scientific_evidence_v2"
CORRECTED = "reclaim_scientific_evidence_v2_641"
CANDIDATES = (ARCHIVE, CORRECTED)


def candidate_pair(schema, collection, *, corrected_write=False):
    if schema not in CANDIDATES or collection != schema or (corrected_write and schema != CORRECTED):
        raise ValueError("Invalid candidate schema and collection pair")
    return schema


SCHEMA_VERSION = 1
DDL = (
    "CREATE TABLE IF NOT EXISTS schema_versions (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS sources (source_id TEXT PRIMARY KEY, source_key TEXT NOT NULL UNIQUE, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS independent_study_groups (group_id TEXT PRIMARY KEY, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS documents (document_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(source_id), content_fingerprint TEXT NOT NULL UNIQUE, parser_version TEXT NOT NULL, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS document_sources (document_id TEXT REFERENCES documents(document_id) ON DELETE CASCADE, source_id TEXT REFERENCES sources(source_id), PRIMARY KEY(document_id,source_id))",
    "CREATE TABLE IF NOT EXISTS scientific_evidence (evidence_id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(source_id), study_group TEXT REFERENCES independent_study_groups(group_id), material TEXT, waste_category TEXT, component_category TEXT, category TEXT NOT NULL, dimension TEXT NOT NULL, status TEXT NOT NULL, fingerprint TEXT NOT NULL UNIQUE, slot TEXT NOT NULL, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS evidence_lineage (legacy_id TEXT PRIMARY KEY, evidence_id TEXT NOT NULL REFERENCES scientific_evidence(evidence_id), original_payload TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS evidence_verifications (verification_id TEXT PRIMARY KEY, evidence_id TEXT NOT NULL REFERENCES scientific_evidence(evidence_id) ON DELETE CASCADE, status TEXT NOT NULL, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS evidence_conflicts (conflict_id TEXT PRIMARY KEY, left_id TEXT NOT NULL REFERENCES scientific_evidence(evidence_id), right_id TEXT NOT NULL REFERENCES scientific_evidence(evidence_id), reason TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS document_chunks (chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE, source_id TEXT NOT NULL REFERENCES sources(source_id), content_fingerprint TEXT NOT NULL, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS chunk_evidence (chunk_id TEXT REFERENCES document_chunks(chunk_id) ON DELETE CASCADE, evidence_id TEXT REFERENCES scientific_evidence(evidence_id), PRIMARY KEY(chunk_id,evidence_id))",
    "CREATE TABLE IF NOT EXISTS chunk_generations (document_id TEXT PRIMARY KEY REFERENCES documents(document_id) ON DELETE CASCADE, signature TEXT NOT NULL, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ingestion_runs (run_id TEXT PRIMARY KEY, status TEXT NOT NULL, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS index_versions (collection TEXT PRIMARY KEY, signature TEXT NOT NULL, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS indexed_chunks (collection TEXT REFERENCES index_versions(collection), chunk_id TEXT REFERENCES document_chunks(chunk_id) ON DELETE CASCADE, fingerprint TEXT NOT NULL, status TEXT NOT NULL, PRIMARY KEY(collection,chunk_id))",
    "CREATE INDEX IF NOT EXISTS evidence_search ON scientific_evidence(category,material,waste_category,component_category,status)",
    "CREATE INDEX IF NOT EXISTS evidence_source ON scientific_evidence(source_id)",
    "CREATE INDEX IF NOT EXISTS evidence_slot ON scientific_evidence(slot)",
    "CREATE INDEX IF NOT EXISTS chunks_document ON document_chunks(document_id)",
)
FIELDS = {"evidence_id": "evidence_id", "material": "material", "source_id": "source_id",
          "waste_category": "waste_category", "component_category": "component_category",
          "evidence_category": "category", "dimension": "dimension", "verification_status": "status",
          "independent_study_group": "study_group"}


class EvidenceStore:
    def __init__(self, path=None, *, postgres=False, initialize=True, expected_postgres_identity=None,
                 postgres_schema=None):
        self.backend = "postgresql" if postgres else "sqlite"
        self.path = Path(path) if path is not None else None
        if postgres:
            import psycopg
            dsn = os.environ.get("RECLAIM_EVIDENCE_POSTGRES_DSN")
            if not dsn:
                raise ValueError("Set RECLAIM_EVIDENCE_POSTGRES_DSN in the process environment")
            self.connection = psycopg.connect(dsn, connect_timeout=5, autocommit=True)
        else:
            if initialize:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            location = self.path if initialize else self.path.resolve().as_uri() + "?mode=ro"
            self.connection = sqlite3.connect(location, uri=not initialize, timeout=10, isolation_level=None)
            self.connection.execute("PRAGMA foreign_keys=ON")
        try:
            if postgres_schema is not None:
                if not postgres or postgres_schema not in CANDIDATES:
                    raise ValueError("Unsupported evidence namespace")
                from psycopg import sql
                self.connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(postgres_schema)))
                if self.execute("SELECT current_schema()").fetchone() != (postgres_schema,):
                    raise ValueError("Candidate schema is absent or inaccessible")
            self.postgres_schema = postgres_schema
            if postgres and expected_postgres_identity is not None:
                identity = self.execute("SELECT current_database(),current_user,current_schema()").fetchone()
                if identity != expected_postgres_identity:
                    raise ValueError("PostgreSQL connection must target reclaim_ai as reclaim_rag in public")
            with self.transaction():
                if initialize:
                    for sql in DDL:
                        self.execute(sql)
                current = self.execute("SELECT MAX(version) FROM schema_versions").fetchone()[0]
                if current is None and initialize:
                    self.insert("schema_versions", {"version": SCHEMA_VERSION, "applied_at": datetime.now(timezone.utc).isoformat()})
                elif current != SCHEMA_VERSION:
                    raise RuntimeError(f"Unsupported evidence schema version: {current}")
        except Exception:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.connection.close()

    @contextmanager
    def transaction(self):
        self.execute("BEGIN")
        try:
            yield self
        except BaseException:
            self.execute("ROLLBACK")
            raise
        else:
            try:
                self.execute("COMMIT")
            except BaseException:
                self.execute("ROLLBACK")
                raise

    def execute(self, sql, params=()):
        if self.backend == "postgresql":
            sql = sql.replace("?", "%s")
        return self.connection.execute(sql, params)

    def insert(self, table, row, conflict=(), *, update=True):
        columns = ",".join(row)
        placeholders = ",".join("?" for _ in row)
        sql = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        if conflict:
            expressions = ",".join(f"{name}=excluded.{name}" for name in row if name not in conflict)
            action = "DO UPDATE SET " + expressions if update and expressions else "DO NOTHING"
            sql += f" ON CONFLICT ({','.join(conflict)}) {action}"
        return self.execute(sql, tuple(row.values()))

    def payload(self, table, column, identity):
        row = self.execute(f"SELECT data FROM {table} WHERE {column}=?", (identity,)).fetchone()
        return json.loads(row[0]) if row else None

    def scan_evidence(self, filters=None, limit=None, *, usable_only=False):
        filters = filters or {}
        if filters.keys() - FIELDS.keys():
            raise ValueError("Unsupported structured evidence filter")
        conditions = [f"{FIELDS[name]}=?" for name in filters]
        if usable_only:
            conditions.append("status NOT IN ('rejected','unresolved')")
        terms = " AND ".join(conditions)
        params = tuple(filters.values())
        query = "SELECT data FROM scientific_evidence" + (f" WHERE {terms}" if terms else "") + " ORDER BY evidence_id"
        if limit is not None:
            if type(limit) is not int or not 1 <= limit <= 1000:
                raise ValueError("Evidence lookup limit out of range")
            query += " LIMIT ?"
            params += (limit,)
        return [json.loads(row[0]) for row in self.execute(query, params)]

    def put_source(self, source):
        self.insert("sources", {"source_id": source["source_id"], "source_key": source["source_key"],
                                "data": canonical(source)}, ("source_id",))
        if group := source["study_group"]:
            self.insert("independent_study_groups", {"group_id": group, "data": canonical({
                "source_id": source["source_id"], "basis": source.get("study_group_basis")})}, ("group_id",))

    def put_evidence(self, row):
        validate(row)
        current = self.payload("scientific_evidence", "evidence_id", row["evidence_id"])
        verification = {"status": row["verification_status"], "detail": row["verification_detail"],
                        "source_fingerprint": row["source_fingerprint"], "locator": row["source_locator"]}
        self.insert("scientific_evidence", {
            "evidence_id": row["evidence_id"], "source_id": row["source_id"],
            "study_group": row["independent_study_group"], "material": row["material"],
            "waste_category": row["waste_category"], "component_category": row["component_category"],
            "category": row["evidence_category"], "dimension": row["dimension"], "status": row["verification_status"],
            "fingerprint": row["evidence_fingerprint"], "slot": row["measurement_slot"], "data": canonical(row),
        }, ("evidence_id",))
        legacy = row["original_record"]
        identity = legacy.get("evidence_id") or legacy.get("id")
        lineage_id = identity or key([row["source_id"], row["source_locator"], legacy])
        prior = self.execute("SELECT evidence_id,original_payload FROM evidence_lineage WHERE legacy_id=?",
                             (lineage_id,)).fetchone()
        self.insert("evidence_lineage", {"legacy_id": lineage_id,
                                        "evidence_id": row["evidence_id"], "original_payload": canonical(legacy)},
                    ("legacy_id",))
        if prior and prior[0] != row["evidence_id"] and prior[1] == canonical(legacy):
            # A successful normalization retry supersedes an unresolved representation
            # of the identical historical payload. Real conflicting values are retained.
            self.execute("DELETE FROM scientific_evidence WHERE evidence_id=? AND status='unresolved' "
                         "AND NOT EXISTS (SELECT 1 FROM evidence_lineage WHERE evidence_id=?) "
                         "AND NOT EXISTS (SELECT 1 FROM chunk_evidence WHERE evidence_id=?) "
                         "AND NOT EXISTS (SELECT 1 FROM evidence_conflicts WHERE left_id=? OR right_id=?)",
                         (prior[0], prior[0], prior[0], prior[0], prior[0]))
        self.insert("evidence_verifications", {"verification_id": key([row["evidence_id"], verification]),
                    "evidence_id": row["evidence_id"], "status": row["verification_status"],
                    "data": canonical(verification)}, ("verification_id",), update=False)
        for (other,) in self.execute(
                "SELECT evidence_id FROM scientific_evidence WHERE slot=? AND evidence_id<>? "
                "AND status NOT IN ('rejected','unresolved')", (row["measurement_slot"], row["evidence_id"])):
            if row["verification_status"] in {"rejected", "unresolved"}:
                continue
            left, right = sorted((other, row["evidence_id"]))
            self.insert("evidence_conflicts", {"conflict_id": key([left, right]), "left_id": left, "right_id": right,
                                              "reason": "Distinct measurements at the same source/sample/metric locator"},
                        ("conflict_id",))
        return "imported" if current is None else "unchanged" if current == row else "updated"

    def put_document(self, document):
        self.insert("documents", {"document_id": document["document_id"], "source_id": document["source_id"],
                                 "content_fingerprint": document["content_fingerprint"],
                                 "parser_version": document["parsed"]["parser_version"], "data": canonical(document)},
                    ("document_id",))
        self.link_document(document["document_id"], document["source_id"])

    def link_document(self, document_id, source_id):
        self.insert("document_sources", {"document_id": document_id, "source_id": source_id},
                    ("document_id", "source_id"), update=False)

    def reconcile_chunks(self, document_id, chunks, signature, notes):
        old = {r[0] for r in self.execute("SELECT chunk_id FROM document_chunks WHERE document_id=?", (document_id,))}
        new = {chunk["chunk_id"] for chunk in chunks}
        if len(new) != len(chunks):
            raise ValueError("Duplicate chunk identifier")
        for chunk in chunks:
            self.insert("document_chunks", {k: chunk[k] for k in ("chunk_id", "document_id", "source_id", "content_fingerprint")}
                        | {"data": canonical(chunk)}, ("chunk_id",))
            self.execute("DELETE FROM chunk_evidence WHERE chunk_id=?", (chunk["chunk_id"],))
            for evidence_id in chunk["related_evidence_ids"]:
                self.insert("chunk_evidence", {"chunk_id": chunk["chunk_id"], "evidence_id": evidence_id})
        for stale in old - new:
            self.execute("DELETE FROM document_chunks WHERE chunk_id=?", (stale,))
        self.insert("chunk_generations", {"document_id": document_id, "signature": signature,
                                        "data": canonical(notes)}, ("document_id",))
        return len(new - old), len(old - new)

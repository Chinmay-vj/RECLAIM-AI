"""Deploy existing scientific data to configured database servers and verify parity."""

import argparse
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter, sleep
from urllib.parse import urlsplit
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.component_inventory import PHASE6_SCHEMA
from reclaim_ai.ocr_contract import validate
from reclaim_ai.rag.common import REPORT, ROOT, config, file_sha, key, read_json, write_json
from reclaim_ai.rag.database_migration import (
    TABLES, compare_evidence, compare_vectors, evidence_manifest, qdrant_backup, qdrant_files,
    qdrant_source_fingerprint, sqlite_backup,
)
from reclaim_ai.rag.evidence_store import DDL, SCHEMA_VERSION, EvidenceStore
from reclaim_ai.rag.retrieval import KnowledgeLookup
from reclaim_ai.rag.vector_store import VectorStore
from index_scientific_documents import complete_check

DEST = ROOT / "reports/phase_6_1_1"


def record(name, value):
    write_json(DEST / f"{name}.json", value)


def record_migration(name, receipt, inserted):
    path = DEST / f"{name}.json"
    prior = read_json(path) if path.is_file() else {}
    if prior.get("status") == "migrated" and inserted == 0:
        prior["idempotent_repeat_inserted"] = 0
        prior["repeat_verified"] = True
        record(name, prior)
    else:
        record(name, receipt)


def verify_postgres(store):
    connection = store.execute(
        "SELECT current_database(),current_user,current_schema(),current_setting('server_version'),"
        "(has_schema_privilege(current_user,current_schema(),'USAGE') AND "
        "has_schema_privilege(current_user,current_schema(),'CREATE')), rolsuper,rolcreatedb,rolcreaterole "
        "FROM pg_roles WHERE rolname=current_user").fetchone()
    database, role, schema, release, privileges, *elevated = connection
    if (database, role, schema) != ("reclaim_ai", "reclaim_rag", "public") or not privileges or any(elevated):
        raise ValueError("Expected the dedicated reclaim_rag role and reclaim_ai.public schema")
    indexes = {name for (name,) in store.execute("SELECT indexname FROM pg_indexes WHERE schemaname=current_schema()")}
    required_indexes = {sql.split()[5] for sql in DDL if sql.startswith("CREATE INDEX")}
    if required_indexes - indexes:
        raise ValueError("Required PostgreSQL indexes are missing")
    constraints = dict((table, Counter()) for table in TABLES)
    for table, kind, valid in store.execute(
            "SELECT relname,contype,convalidated FROM pg_constraint JOIN pg_class ON conrelid=pg_class.oid "
            "JOIN pg_namespace ON relnamespace=pg_namespace.oid WHERE nspname=current_schema()"):
        if table in constraints and valid:
            constraints[table][kind] += 1
    for sql in DDL:
        if sql.startswith("CREATE TABLE"):
            expected = {kind: sql.count(marker) for kind, marker in
                        (("p", "PRIMARY KEY"), ("f", "REFERENCES"), ("u", " UNIQUE"))}
            if any(constraints[sql.split()[5]][kind] != count for kind, count in expected.items()):
                raise ValueError(f"PostgreSQL constraint mismatch at {sql.split()[5]}")
    return {"status": "verified", "database": database, "role": role, "server_version": release,
            "schema_version": SCHEMA_VERSION, "indexes": sorted(required_indexes), "constraints": constraints}


def parity(local, remote, local_vectors, remote_vectors, signature):
    fixture = read_json(REPORT / "phase_5_handoff_fixture.json")
    validate(fixture, PHASE6_SCHEMA)
    if fixture["schema_version"] != 2 or any(c["identity_verification_status"] != "unverified"
                                              for c in fixture["components"]):
        raise ValueError("Unexpected Phase 5 handoff fixture")
    saved = read_json(REPORT / "retrieval_smoke.json")
    if saved["embedding_signature"] != signature:
        raise ValueError("Stored query vectors do not match indexed embeddings")
    output = []
    for req in saved["requests"]:
        variants = [(req["request"], req["filters"])]
        if req["request"] == "pcb_copper":
            variants.append(("copper_source_checked", {**req["filters"], "verification_status": "source_checked"}))
        for name, filters in variants:
            lanes = {}
            for lane in ("dense", "sparse"):
                # Reuse both live connections and the same saved encoded input.
                left = local_vectors.search(lane, req["vector"], filters, 100)
                right = remote_vectors.search(lane, req["vector"], filters, 100)
                compare_hits(left, right, name, lane)
                if name == "copper_source_checked":
                    compare_hits(left, remote.search_encoded(lane, req["vector"], filters, 100), name, lane)
                for hit in right[:3]:
                    payload = hit["payload"]
                    chunk = payload["chunk_id"]
                    document = payload["document_id"]
                    if local.chunk(chunk) != remote.chunk(chunk) or local.document(document) != remote.document(document):
                        raise ValueError(f"Lookup mismatch for {name}/{lane}")
                    for identity in payload["evidence_ids"]:
                        if local.provenance(identity) != remote.provenance(identity):
                            raise ValueError(f"Provenance mismatch for {name}/{lane}")
                if name in {"ic_material", "connector_material"} and (left or right):
                    raise ValueError(f"Unsupported fixture produced hits: {name}")
                lanes[lane] = len(right[:3])
            output.append({"request": name, "top_three_hits": lanes})
    audit = remote.evidence({"verification_status": "rejected"}, 100)
    if any(item["verification_status"] in {"rejected", "unresolved"} for item in remote.evidence(limit=100)):
        raise ValueError("Audit-only evidence leaked into default structured lookup")
    for item in audit:
        if remote.provenance(item["evidence_id"])["evidence"] != item:
            raise ValueError("Rejected evidence is missing its audit record")
    for filters in ({}, {"material": "Cu", "verification_status": "source_checked"},
                    {"verification_status": "rejected"}, {"component_category": "IC"}):
        if local.evidence(filters, 100) != remote.evidence(filters, 100):
            raise ValueError(f"Structured evidence parity failed: {filters}")
    if (local.coverage() != remote.coverage() or local.conflicts() != remote.conflicts()
            or local.embedding_metadata() != remote.embedding_metadata()):
        raise ValueError("Coverage, conflict, or embedding metadata mismatch")
    return {"status": "passed", "fixtures": output, "phase_5_schema": fixture["schema_version"],
            "score_tolerance": 1e-5, "structured_lookups": "passed"}


def compare_hits(left, right, name, lane):
    """Accept order changes within score ties, including ties crossing the top-three cutoff."""
    from math import isclose

    if len(left) < 3 or len(right) < 3:
        if len(left) != len(right):
            raise ValueError(f"Retrieval result count difference for {name}/{lane}")
    cutoff = left[min(3, len(left)) - 1]["score"] if left else 0
    for baseline, server in ((left, right), (right, left)):
        # Compare each top-three hit to the opposite ranking, allowing tied replacements.
        opposite = {row["point_id"]: row for row in server}
        for result in baseline[:3]:
            other = opposite.get(result["point_id"])
            if (other is None or result["payload"] != other["payload"]
                    or not isclose(result["score"], other["score"], abs_tol=1e-5, rel_tol=1e-5)):
                raise ValueError(f"Retrieval score or payload difference for {name}/{lane}")
            if other not in server[:3] and not isclose(result["score"], cutoff, abs_tol=1e-5, rel_tol=1e-5):
                raise ValueError(f"Retrieval rank difference for {name}/{lane}")


def server_state(args, source, source_vectors, local_settings, remote_settings, dimension, *, write):
    with EvidenceStore(postgres=True, initialize=write,
                       expected_postgres_identity=("reclaim_ai", "reclaim_rag", "public")) as target:
        pg = verify_postgres(target)
        with target.transaction():
            target.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            if write:
                target.execute("LOCK TABLE " + ",".join(TABLES) + " IN SHARE ROW EXCLUSIVE MODE")
            tables = compare_evidence(source, target, local_settings["collection"],
                                      remote_settings["collection"], write=write)
        pg["transactional_comparison"] = True
        record("postgresql_initialization", pg)
        if write:
            record_migration("evidence_migration", {"status": "migrated", "tables": tables,
                             "source": args.source_receipt, "destination_schema_version": SCHEMA_VERSION},
                             sum(entry["inserted"] for entry in tables.values()))
        with VectorStore(None, remote_settings, dimension, create=write) as server:
            url = os.environ["RECLAIM_QDRANT_URL"].rstrip("/")
            with urlopen(f"{url}/healthz", timeout=5) as response:
                if response.status != 200:
                    raise ValueError("Qdrant HTTP health check failed")
            qdrant = compare_vectors(source_vectors, server, dimension, write=write)
            qdrant.update(status="migrated" if write else "verified", server_version=server.client.info().version,
                          collection=server.name, dense_name=server.dense, sparse_name=server.sparse,
                          dense_dimension=dimension, distance="cosine")
            if write:
                info = server.client.get_collection(server.name)
                for field in remote_settings["payload_indexes"]:
                    if field not in info.payload_schema:
                        schema = (server.models.PayloadSchemaType.INTEGER if field == "publication_year"
                                  else server.models.PayloadSchemaType.KEYWORD)
                        server.client.create_payload_index(server.name, field, schema, wait=True)
                record_migration("qdrant_migration", qdrant, qdrant["inserted"])
            qdrant_schema = server.client.get_collection(server.name).payload_schema
            if set(remote_settings["payload_indexes"]) - set(qdrant_schema):
                raise ValueError("Required Qdrant payload indexes are missing")
            local_lookup = KnowledgeLookup(source, args.state_dir, vector_settings=local_settings)
            server_lookup = KnowledgeLookup(target, args.state_dir, vector_settings=remote_settings)
            signature = local_lookup.index_metadata()["embedding_signature"]
            local_check = complete_check(source, source_vectors, signature)
            cross_check = complete_check(target, server, signature)
            for check in (local_check, cross_check):
                if check["matching_vectors"] != qdrant["points"] or any(
                        value for name, value in check.items() if name != "matching_vectors"):
                    raise ValueError(f"Vector references or indexed state differ: {check}")
            retrieval = parity(local_lookup, server_lookup, source_vectors, server, signature)
    integrity = {"status": "passed", "discrepancies": 0, "vectors": cross_check,
                 "table_hashes": {name: item["sha256"] for name, item in tables.items()}}
    record("migration_integrity", integrity)
    record("retrieval_parity", retrieval)
    return {"integrity": integrity, "retrieval": retrieval,
            "postgresql_version": pg["server_version"], "qdrant_version": qdrant["server_version"]}


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("dry-run", "migrate", "verify", "restart-verify"))
    parser.add_argument("--state-dir", type=Path, default=Path(config("rag_knowledge_base")["state_dir"]))
    parser.add_argument("--snapshot-dir", type=Path, help="Reuse a snapshot from a successful source dry run")
    parser.add_argument("--service-manager", choices=("compose", "native"), default="compose")
    opts = parser.parse_args()
    local = config("qdrant")
    remote = {**local, "deployment": "server",
              "collection": os.environ.get("RECLAIM_QDRANT_COLLECTION", local["collection"])}
    if not remote["collection"]:
        parser.error("RECLAIM_QDRANT_COLLECTION must be nonempty")
    sqlite_path = opts.state_dir / config("evidence_database")["sqlite_file"]
    dimension = config("bge_m3")["dense_dimension"]
    snapshot_parent = ROOT / ".rag-database-backups"
    snapshot_parent.mkdir(exist_ok=True)
    snapshot = opts.snapshot_dir or Path(mkdtemp(prefix="phase-6-1-1-", dir=snapshot_parent))
    sqlite_copy = snapshot / sqlite_path.name
    original_hash = file_sha(sqlite_path)
    if opts.snapshot_dir:
        receipt = read_json(DEST / "source_dry_run.json")["source"]
        if (Path(receipt["sqlite_snapshot"]).resolve() != sqlite_copy.resolve()
                or receipt["sqlite_file_sha256"] != original_hash
                or receipt["sqlite_snapshot_sha256"] != file_sha(sqlite_copy)):
            raise ValueError("Existing snapshot differs from the documented source dry run")
        vector_hash = receipt["qdrant_source_sha256"]
    else:
        sqlite_backup(sqlite_path, sqlite_copy)
        vector_hash = qdrant_backup(opts.state_dir / local["directory"], snapshot / local["directory"])
    if original_hash != file_sha(sqlite_path):
        raise ValueError("Original SQLite changed during snapshot. Retry with local writers paused.")
    with ExitStack() as stack:
        source = stack.enter_context(EvidenceStore(sqlite_copy, initialize=False))
        vectors = stack.enter_context(VectorStore(snapshot / local["directory"], local, dimension, create=False))
        manifest = evidence_manifest(source)
        opts.source_receipt = {"sqlite_path": str(sqlite_path), "sqlite_file_sha256": original_hash,
                               "sqlite_snapshot": str(sqlite_copy), "sqlite_snapshot_sha256": file_sha(sqlite_copy),
                               "source_schema_version": SCHEMA_VERSION, "qdrant_source_sha256": vector_hash,
                               "source_collection": local["collection"], "destination_collection": remote["collection"],
                               "tables": manifest, "evidence_categories": dict(source.execute(
                                   "SELECT category,COUNT(*) FROM scientific_evidence GROUP BY category")),
                               "verification_states": dict(source.execute(
                                   "SELECT status,COUNT(*) FROM scientific_evidence GROUP BY status"))}
        if opts.operation == "dry-run":
            result = compare_vectors(vectors, None, dimension)
            signature = KnowledgeLookup(source, opts.state_dir, vector_settings=local).index_metadata()["embedding_signature"]
            cross_check = complete_check(source, vectors, signature)
            if cross_check["matching_vectors"] != result["points"] or any(
                    value for name, value in cross_check.items() if name != "matching_vectors"):
                raise ValueError(f"Local source index is inconsistent: {cross_check}")
            record("source_dry_run", {"status": "passed", "source": opts.source_receipt, "vectors": result,
                                      "local_consistency": cross_check, "elapsed_seconds": perf_counter() - started})
            print(f"Validated {manifest['scientific_evidence']['count']} evidence rows and {result['points']} vectors",
                  flush=True)
            return

        if opts.snapshot_dir:
            expected_vectors = read_json(DEST / "source_dry_run.json")["vectors"]
            if compare_vectors(vectors, None, dimension)["source_point_sha256"] != expected_vectors["source_point_sha256"]:
                raise ValueError("Existing Qdrant snapshot differs from the documented source dry run")
        before = server_state(opts, source, vectors, local, remote, dimension, write=opts.operation == "migrate")
        if opts.operation == "restart-verify":
            subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / ("scripts/deploy_rag_databases.ps1" if opts.service_manager == "compose"
                                          else "scripts/deploy_rag_databases_native.ps1")),
                            "-Action", "restart"], check=True)
            from urllib.error import URLError
            import psycopg
            for attempt in range(12):
                try:
                    after = server_state(opts, source, vectors, local, remote, dimension, write=False)
                    break
                except (psycopg.OperationalError, URLError):
                    if attempt == 11:
                        raise
                    sleep(2)
            if before != after:
                raise ValueError("Server results changed after restart")
            record("persistence_validation", {"status": "passed", "services": ["evidence-db", "vector-db"],
                                              "elapsed_seconds": perf_counter() - started})
    if original_hash != file_sha(sqlite_path) or vector_hash != qdrant_source_fingerprint(
            qdrant_files(opts.state_dir / local["directory"])):
        raise ValueError("Original fallback stores changed since the verified snapshot")
    interface = read_json(REPORT / "phase_6_2_interface.json")
    server_url = urlsplit(os.environ["RECLAIM_QDRANT_URL"])
    interface.update(active_backends={"evidence": "postgresql", "vectors": "server"},
                     fallback_backends={"evidence": "sqlite", "vectors": "local"},
                     connections={"postgresql_dsn_environment": "RECLAIM_EVIDENCE_POSTGRES_DSN",
                                  "qdrant_http": f"{server_url.scheme}://{server_url.netloc}"},
                     deployment_method=opts.service_manager,
                     collection_metadata={"name": remote["collection"], "dense_name": remote["dense_name"],
                                          "dense_dimension": dimension, "distance": remote["distance"],
                                          "sparse_name": remote["sparse_name"]},
                     source_databases_preserved=True,
                     verified_server_backends={"evidence": "postgresql", "vectors": "server"},
                     environment_variables=["RECLAIM_EVIDENCE_BACKEND", "RECLAIM_EVIDENCE_POSTGRES_DSN",
                                            "RECLAIM_QDRANT_BACKEND", "RECLAIM_QDRANT_URL", "RECLAIM_QDRANT_COLLECTION"],
                     evidence_schema_version=SCHEMA_VERSION, server_collection=remote["collection"],
                     migration_status="verified", retrieval_parity="passed")
    record("phase_6_2_interface", interface)
    print(f"Server verification finished in {perf_counter() - started:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()


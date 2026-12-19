"""Read-only native inventory. No schema initialization or vector mutations."""
import json
from time import perf_counter
from expand_scientific_knowledge_base import (
    ROOT, STATE, SCHEMA, IDENTITY, EvidenceStore, VectorStore, config, query_settings,
    key, write_json, make_payload, point_id, vector_consistency, ready_points, states, log)

OUT = ROOT / "reports/phase_6_4_1"


def audit():
    start = perf_counter()
    settings = {**query_settings(config("qdrant")), "deployment": "server"}
    result = {}
    for schema in ("public", SCHEMA):
        name = settings["collection"] if schema == "public" else schema
        log(f"Reading {schema} and {name} without initialization")
        with EvidenceStore(postgres=True, initialize=False, postgres_schema=None if schema == "public" else schema,
                           expected_postgres_identity=(*IDENTITY, schema)) as db:
            db.execute("SET default_transaction_read_only = on")
            meta = db.payload("index_versions", "collection", name)
            rows = {r["evidence_id"]: r for r in db.scan_evidence()}
            sources = {s["source_id"]: s for (data,) in db.execute("SELECT data FROM sources") for s in [json.loads(data)]}
            chunks = [json.loads(data) for (data,) in db.execute("SELECT data FROM document_chunks")]
            expected = {point_id(c["chunk_id"]): make_payload(c, sources, rows, meta["embedding_signature"]) for c in chunks}
            with VectorStore(STATE / settings["directory"], dict(settings, collection=name),
                             meta["dense_dimension"], create=False) as vectors:
                actual = ready_points(vectors)
                checks = vector_consistency(expected, actual, states(db, name), set(rows), {c["document_id"] for c in chunks})
                target = SCHEMA + "_641"
                result[schema] = dict(collection=name, records=len(rows), evidence_hash=key(rows),
                    payload_hash=key(actual), points=len(actual), checks=checks,
                    target_exists=db.execute("SELECT to_regnamespace(?) IS NOT NULL", (target,)).fetchone()[0],
                    target_collection_exists=vectors.client.collection_exists(target),
                    can_create_schema=db.execute("SELECT has_database_privilege(current_database(),'CREATE')").fetchone()[0])
                log(f"{perf_counter()-start:.2f}s {len(rows)} records, {checks['matching_vectors']}/{len(actual)} points matched")
                if any(v for k,v in checks.items() if k != "matching_vectors"):
                    raise ValueError("Prior index inconsistent")
                if schema == SCHEMA:
                    write_json(OUT / "native_inventory.json", dict(ids=sorted(rows),
                        hashes={i:key(r) for i,r in rows.items()},
                        links={i:p["evidence_ids"] for i,p in actual.items() if p["evidence_ids"]}))
    write_json(OUT / "native_status.json", result)


if __name__ == "__main__":
    audit()

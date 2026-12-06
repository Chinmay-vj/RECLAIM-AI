"""Copy and compare the existing v1 evidence and vectors without regenerating data."""

from contextlib import closing
from itertools import islice
import json
from math import hypot, isclose, isfinite
from pathlib import Path
import re
import shutil
import sqlite3

from .common import file_sha, key
from .evidence_schema import validate
from .evidence_store import DDL, SCHEMA_VERSION
from .vector_store import point_id

TABLES = tuple(sql.split()[5] for sql in DDL if sql.startswith("CREATE TABLE"))
BATCH = 64


def sqlite_backup(source, destination):
    """SQLite's online backup includes committed WAL pages."""
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as original:
        with closing(sqlite3.connect(destination)) as snapshot:
            original.backup(snapshot, pages=128)
            if snapshot.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError("SQLite snapshot failed quick_check")


def qdrant_files(source):
    files = {path.relative_to(source): file_sha(path) for path in source.rglob("*")
             if path.is_file() and path.name != ".lock"}
    if not files or any(path.name.endswith(("-wal", "-shm", "-journal")) for path in files):
        raise ValueError("Close local Qdrant clients and checkpoint the store before copying")
    return files


def qdrant_source_fingerprint(files):
    return key({path.as_posix(): digest for path, digest in files.items()})


def qdrant_backup(source, copy):
    """Copy a quiescent local store, verifying source bytes around each copy."""
    before = qdrant_files(source)
    copy.mkdir(parents=True)
    for path, digest in before.items():
        target = copy / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / path, target)
        if file_sha(target) != digest:
            raise ValueError("Local Qdrant changed while being copied")
    if before != qdrant_files(source):
        raise ValueError("Local Qdrant changed while being copied")
    return qdrant_source_fingerprint(before)


def table_layout(source, table):
    info = list(source.execute(f"PRAGMA table_info({table})"))
    names = [row[1] for row in info]
    primary = tuple(row[1] for row in sorted(info, key=lambda row: row[5]) if row[5])
    if not primary or any(not re.fullmatch(r"[a-z_]+", name) for name in names):
        raise ValueError(f"Unexpected SQLite column layout for {table}")
    return names, primary


def rows(store, table, names, primary):
    return store.execute(f"SELECT {','.join(names)} FROM {table} ORDER BY {','.join(primary)}")


def evidence_manifest(source):
    if list(source.execute("PRAGMA foreign_key_check")):
        raise ValueError("SQLite source has foreign key violations")
    actual = {table for (table,) in source.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    if actual != set(TABLES):
        raise ValueError(f"Unexpected SQLite table set: {actual.symmetric_difference(TABLES)}")
    if list(source.execute("SELECT version FROM schema_versions")) != [(SCHEMA_VERSION,)]:
        raise ValueError("Unexpected SQLite schema version")
    for category, status, data in source.execute("SELECT category,status,data FROM scientific_evidence"):
        record = json.loads(data)
        validate(record)
        if (category, status) != (record["evidence_category"], record["verification_status"]):
            raise ValueError("Evidence category or status differs from the stored record")
    manifest = {}
    for table in TABLES:
        entries = list(rows(source, table, *table_layout(source, table)))
        manifest[table] = {"count": len(entries), "sha256": key(entries)}
    return manifest


def expected_row(table, names, values, collection, target_collection):
    row = dict(zip(names, values, strict=True))
    if "collection" in row:
        if row["collection"] != collection:
            raise ValueError(f"Unexpected collection in {table}")
        row["collection"] = target_collection
        if table == "index_versions" and collection != target_collection:
            data = json.loads(row["data"])
            if "collection" in data:
                data["collection"] = target_collection
            from .common import canonical
            row["data"] = canonical(data)
    return row


def compare_evidence(source, target, collection, target_collection, *, write=False):
    """Reject conflicts and extra rows. The caller encloses writes in one transaction."""
    results = {}
    for table in TABLES:
        names, primary = table_layout(source, table)
        primary_indexes = [names.index(name) for name in primary]
        existing = {tuple(entry[index] for index in primary_indexes): tuple(entry)
                    for entry in rows(target, table, names, primary)}
        expected = []
        inserted = 0
        for values in rows(source, table, names, primary):
            row = expected_row(table, names, values, collection, target_collection)
            identity = tuple(row[name] for name in primary)
            item = tuple(row.values())
            expected.append(item)
            current = existing.pop(identity, None)
            if table == "schema_versions":
                if current is None:
                    raise ValueError("Destination schema version is missing")
                # Both engines keep their own schema installation timestamp.
                expected[-1] = current
            elif current is None and write:
                target.insert(table, row)
                inserted += 1
            elif current != item:
                raise ValueError(f"Missing or conflicting row in {table}: {identity}")
        if existing:
            raise ValueError(f"Unexpected destination rows in {table}: {len(existing)}")
        actual = list(rows(target, table, names, primary))
        if key(expected) != key(actual):
            # Database collations may order text keys differently.
            if key(sorted(expected, key=repr)) != key(sorted(actual, key=repr)):
                raise ValueError(f"Table fingerprint mismatch: {table}")
        results[table] = {"count": len(actual), "inserted": inserted,
                          "sha256": key(sorted(actual, key=repr))}
        if write:
            print(f"{table}: {len(actual)} verified, {inserted} staged", flush=True)
    return results


def point_content(store, point, dimension):
    vectors = point.vector
    payload = point.payload
    if not isinstance(payload, dict) or str(point.id) != point_id(payload["chunk_id"]):
        raise ValueError(f"Invalid point identity {point.id}")
    if not isinstance(vectors, dict) or set(vectors) != {store.dense, store.sparse}:
        raise ValueError(f"Missing vector lane at {point.id}")
    dense, sparse = vectors[store.dense], vectors[store.sparse]
    if len(dense) != dimension or not all(isfinite(value) for value in dense):
        raise ValueError(f"Invalid dense vector at {point.id}")
    terms = sorted(zip(sparse.indices, sparse.values, strict=True))
    if len({index for index, _ in terms}) != len(terms) or any(
            index < 0 or not isfinite(value) for index, value in terms):
        raise ValueError(f"Invalid sparse vector at {point.id}")
    return payload, dense, terms


def assert_same_point(source, target, point, found, dimension):
    payload, dense, sparse = point_content(source, point, dimension)
    new_payload, new_dense, new_sparse = point_content(target, found, dimension)
    if key(payload) != key(new_payload) or [index for index, _ in sparse] != [index for index, _ in new_sparse]:
        raise ValueError(f"Point payload or sparse indices differ: {point.id}")
    raw_pairs = list(zip(dense, new_dense, strict=True))
    dense_pairs = raw_pairs
    if not all(isclose(left, right, abs_tol=2e-7, rel_tol=2e-6) for left, right in raw_pairs):
        # Qdrant's cosine server normalizes on ingestion. Validate the exact direction
        # and the resulting unit length. Sparse weights retain their original scale.
        norm = hypot(*dense)
        if not norm or not isclose(hypot(*new_dense), 1.0, abs_tol=2e-6):
            raise ValueError(f"Unexpected dense normalization: {point.id}")
        dense_pairs = [(left / norm, right) for left, right in raw_pairs]
    sparse_pairs = [(left, right) for (_, left), (_, right) in zip(sparse, new_sparse, strict=True)]
    if not all(isclose(left, right, abs_tol=2e-7, rel_tol=2e-6)
               for left, right in dense_pairs + sparse_pairs):
        raise ValueError(f"Point weights differ beyond float32 tolerance: {point.id}")
    return {"dense_raw": max(abs(left - right) for left, right in raw_pairs),
            "dense_compared": max(abs(left - right) for left, right in dense_pairs),
            "sparse": max((abs(left - right) for left, right in sparse_pairs), default=0)}


def compare_vectors(source, target, dimension, *, write=False):
    seen = set()
    fingerprints = {}
    transferred = 0
    largest_difference = dict.fromkeys(('dense_raw', 'dense_compared', 'sparse'), 0)
    initial_ids = {str(point.id) for point in target.points()} if target else set()
    stream = iter(source.points(with_vectors=True, limit=BATCH))
    while batch := list(islice(stream, BATCH)):
        identities = [str(point.id) for point in batch]
        if len(set(identities)) != len(identities) or seen.intersection(identities):
            raise ValueError("Duplicate source point ID")
        seen.update(identities)
        for point in batch:
            fingerprints[str(point.id)] = key(point_content(source, point, dimension))
        if target is None:
            continue
        existing = {str(point.id): point for point in target.client.retrieve(
            target.name, identities, with_vectors=True, with_payload=True)}
        for point in batch:
            found = existing.get(str(point.id))
            if found is not None:
                for lane, delta in assert_same_point(source, target, point, found, dimension).items():
                    largest_difference[lane] = max(largest_difference[lane], delta)
        missing = [point for point in batch if str(point.id) not in existing]
        if missing and not write:
            raise ValueError("Missing destination vectors")
        if missing:
            target.client.upsert(target.name, [target.models.PointStruct(
                id=point.id, vector=point.vector, payload=point.payload) for point in missing], wait=True)
            transferred += len(missing)
            stored = {str(point.id): point for point in target.client.retrieve(
                target.name, [point.id for point in missing], with_vectors=True, with_payload=True)}
            for point in missing:
                for lane, delta in assert_same_point(source, target, point, stored[str(point.id)], dimension).items():
                    largest_difference[lane] = max(largest_difference[lane], delta)
        if write:
            print(f"Qdrant: {len(seen)} verified, {transferred} transferred", flush=True)
    if target and (initial_ids - seen or target.client.count(target.name, exact=True).count != len(seen)):
        raise ValueError("Unexpected destination vectors")
    if source.client.count(source.name, exact=True).count != len(seen):
        raise ValueError("Source point count differs from scroll")
    return {"points": len(seen), "dense": len(seen), "sparse": len(seen), "inserted": transferred,
            "present_before_run": len(initial_ids),
            "largest_absolute_weight_difference": largest_difference, "source_point_sha256": key(fingerprints)}


"""Build and validate the isolated Phase 6.4 candidate using verified local inputs."""

import argparse
from collections import Counter
from contextlib import closing
from itertools import islice
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phase_6_4_sources import SOURCES, evidence_from_cell, extract_cells
from phase_6_4_reporting import baseline_reports, reports, scope_report
from reclaim_ai.rag.common import canonical, config, file_sha, key, read_json, write_json
from reclaim_ai.rag.database_migration import TABLES, assert_same_point, compare_vectors, expected_row
from reclaim_ai.rag.documents import chunks, load_document
from reclaim_ai.rag.embeddings import BGE, EmbeddingCache
from reclaim_ai.rag.evaluation import FIXTURE
from reclaim_ai.rag.evidence_package import attach_citations
from reclaim_ai.rag.evidence_store import EvidenceStore
from reclaim_ai.rag.hybrid_retrieval import evidence_version, release_cuda
from reclaim_ai.rag.indexing import indexing, make_payload, ready_points, states, vector_consistency
from reclaim_ai.rag.ollama_backend import Ollama, OllamaError
from reclaim_ai.rag.retrieval import KnowledgeLookup
from reclaim_ai.rag.structured_evidence import evaluate_structured
from reclaim_ai.rag.vector_store import VectorStore, point_id, query_settings

REPORT = ROOT / "reports/phase_6_4"
ASSETS = ROOT / ".phase_6_4_sources"
SCHEMA = "reclaim_scientific_evidence_v2"
IDENTITY = ("reclaim_ai", "reclaim_rag")
STATE = Path(config("rag_knowledge_base")["state_dir"])
CACHE = ROOT / ".phase_6_2_cache"
DATE = "2026-12-07"
MAX_BYTES = 16_777_216


def log(text):
    print(text, flush=True)


def download(url, limit, timeout):
    request = Request(url, headers={"User-Agent": "RECLAIM-AI/phase-6.4 public scientific evidence retrieval"})
    with urlopen(request, timeout=timeout) as response:
        payload = response.read(limit + 1)
    if not payload or len(payload) > limit:
        raise ValueError("Empty or oversized acquisition")
    return payload


def acquire():
    """Cache Crossref metadata and authorized PDFs; record failures without substituting other data."""
    scope_report(REPORT)
    ASSETS.mkdir(exist_ok=True)
    for number, (doi, focus, landing, asset) in enumerate(SOURCES, 1):
        identifier = key(doi or landing)
        meta_path = ASSETS / f"{identifier}.json"
        if not meta_path.exists() and doi:
            try:
                meta = json.loads(download(f"https://api.crossref.org/works/{quote(doi, safe='/')}", 2_000_000, 8))
                if meta["message"]["DOI"].casefold() != doi.casefold():
                    raise ValueError("Crossref DOI mismatch")
                write_json(meta_path, meta["message"])
            except (ValueError, KeyError, OSError, URLError) as exc:
                log(f"Metadata access unavailable for {doi}: {type(exc).__name__}")
        if asset:
            name, url = asset
            path = ASSETS / name
            if not path.exists() or path.stat().st_size == 0:
                try:
                    payload = download(url, MAX_BYTES, 12)
                    if not payload.startswith(b"%PDF-"):
                        raise ValueError("Publisher endpoint did not return PDF bytes")
                    temporary = path.with_suffix(".partial")
                    temporary.write_bytes(payload)
                    temporary.replace(path)
                except (ValueError, OSError, URLError) as exc:
                    log(f"PDF access unavailable for {name}: {type(exc).__name__}")
        log(f"Acquisition {number}/{len(SOURCES)} | {focus}")


def declarations(baseline):
    by_doi = {(row.get("doi") or "").casefold(): row for row in baseline if row.get("doi")}
    seen = {row["source_fingerprint"] for row in baseline if row.get("source_fingerprint")}
    registry, documents, admitted = [], [], []
    for i, (doi, focus, landing, asset) in enumerate(SOURCES, 1):
        digest = key(doi or landing)
        meta_path = ASSETS / f"{digest}.json"
        meta = read_json(meta_path) if meta_path.exists() else {}
        authors = [" ".join(filter(None, (person.get("given"), person.get("family"))))
                   or person.get("name") for person in meta.get("author", [])]
        publication = meta.get("published", {}).get("date-parts", [[None]])[0]
        known = by_doi.get((doi or "").casefold())
        entry = {"doi": doi, "title": (meta.get("title") or [None])[0],
                 "authors": list(filter(None, authors)), "publication_year": publication[0],
                 "publisher": meta.get("publisher"), "url": landing, "priority": focus,
                 "license": [item["URL"] for item in meta.get("license", []) if "URL" in item],
                 "crossref_update_relations": {name: meta.get(name) for name in ("update-to", "updated-by", "relation")},
                 "corrections_retractions": "inspect_registered_relations" if meta else "not_established",
                 "metadata_status": "crossref" if meta else "metadata_gap"}
        if known and known.get("source_fingerprint") and known.get("document"):
            entry["disposition"] = "existing_doi_reused"
            entry["existing_source_id"] = known["source_id"]
            entry["existing_sha256"] = known.get("source_fingerprint")
            documents.append({**entry, "sha256": known.get("source_fingerprint"),
                              "local_storage": (known.get("document") or {}).get("path"), "reused": True})
        elif asset and (path := ASSETS / asset[0]).is_file() and path.stat().st_size:
            fingerprint = file_sha(path)
            entry["disposition"] = "duplicate_sha256" if fingerprint in seen else "full_text_acquired"
            if fingerprint not in seen:
                seen.add(fingerprint)
                if known:
                    entry["existing_source_id"] = known["source_id"]
                    entry["existing_study_group"] = known.get("study_group")
                if path.name == "sampling.pdf":
                    entry["license"] = ["https://creativecommons.org/licenses/by-nc-nd/4.0/"]
                documents.append({**entry, "download_url": asset[1], "retrieval_date": DATE,
                                  "document_version": "accepted manuscript from HAL" if path.name == "sampling.pdf" else "publisher PDF", "sha256": fingerprint,
                                  "local_storage": str(path.relative_to(ROOT)), "reused": False})
                admitted.append((entry, path, fingerprint))
        else:
            entry["disposition"] = "registered_metadata_only" if known else "lead_only_no_authorized_full_text_acquired"
        registry.append(entry)
        log(f"Source {i}/{len(SOURCES)} | {entry['disposition']} | {doi or focus}")
    return registry, documents, admitted


def copy_baseline(original, candidate, old_name):
    checks = {}
    with candidate.transaction():
        candidate.execute("SELECT pg_advisory_xact_lock(64001)")
        for table in TABLES:
            cursor = original.execute(f"SELECT * FROM {table}")
            columns = [col.name for col in cursor.description]
            original_rows = list(cursor)
            expected = [tuple(expected_row(table, columns, row, old_name, SCHEMA).values()) for row in original_rows]
            present = set(candidate.execute(f"SELECT * FROM {table}"))
            if table == "schema_versions":
                if {r[0] for r in expected} != {r[0] for r in present}:
                    raise ValueError("Candidate PostgreSQL schema revision mismatch")
            else:
                for row in expected:
                    if row not in present:
                        candidate.insert(table, dict(zip(columns, row, strict=True)))
                result = set(candidate.execute(f"SELECT * FROM {table}"))
                if set(expected) - result:
                    raise ValueError(f"PostgreSQL copy integrity failure in {table}")
            checks[table] = {"baseline_count": len(expected), "sha256": key(sorted(expected, key=repr))}
    return checks


PROPOSAL = {"type": "object", "additionalProperties": False, "required": ["cells"],
            "properties": {"cells": {"type": "array", "maxItems": 5, "items": {"type": "object",
                           "additionalProperties": False, "required": ["row", "column", "text"],
                           "properties": {name: {"type": "string", "maxLength": 100}
                                          for name in ("row", "column", "text")}}}}}


def assisted_preview(ollama, entries, fingerprint):
    if not entries:
        return {"state": "no_supported_extraction_recipe"}
    task = ("Identify up to five priority quantitative cells from the document excerpt. Copy the row, column "
            "and text exactly from a cell. Exclude placeholders. Return only the schema object.")
    sample = [{name: entry[name] for name in ("table", "row", "column", "text", "unit")} for entry in entries[:15]]
    cache_id = key([fingerprint, key(sample), ollama.digest, ollama.template_sha256, "phase-6.4-cell-preview-v1", PROPOSAL])
    path = ASSETS / f"extraction-{cache_id}.json"
    hit = path.exists()
    if hit:
        proposal = read_json(path)
    else:
        try:
            proposal = ollama.generate(task, {"observed_table_rows": sample}, PROPOSAL, bounded=True)
        except OllamaError as exc:
            return {"state": "model_proposal_failed", "reason": str(exc)}
        write_json(path, proposal)
    observations = {(r["row"], r["column"], r["text"]) for r in sample}
    checked = [{**r, "verified_against_recipe": (r["row"], r["column"], r["text"]) in observations}
               for r in proposal["cells"]]
    return {"state": "validated_model_proposals", "cache_hit": hit, "proposal_checks": checked,
            "authority": "Only deterministic PDF cell extraction creates evidence."}


def stage_documents(store, declarations_to_add, ollama):
    sources, documents, rows, diagnostics = [], [], [], []
    started = perf_counter()
    receipt = REPORT / "evidence_verification.json"
    prior = {entry["document_id"]: entry for entry in read_json(receipt).get("documents", [])} if receipt.exists() else {}
    for i, (entry, path, fingerprint) in enumerate(declarations_to_add, 1):
        doi = (entry["doi"] or "").casefold()
        doc_id = "doc-" + fingerprint
        source_key = f"{doi}@{fingerprint[:16]}" if entry.get("existing_source_id") else doi or entry["url"]
        source = {"source_id": "src-" + key(source_key), "source_key": source_key,
                  "doi": doi or None, "title": entry["title"], "authors": entry["authors"], "url": entry["url"],
                  "publication_year": entry["publication_year"], "publisher": entry["publisher"],
                  "source_type": "modeled_inventory" if path.name == "lca.pdf" else "primary_research",
                  "study_group": entry.get("existing_study_group") or "phase64-study-" + key(doi or fingerprint),
                  "study_group_basis": "distinct original publication; shared sample lineage remains provisional",
                  "source_fingerprint": fingerprint, "access_status": "public_full_text_downloaded",
                  "document": {"sha256": fingerprint, "path": str(path), "format": "pdf"}}
        raw = {**source["document"], "license": entry["license"]}
        extraction_key = key([fingerprint, file_sha(ROOT / "scripts/phase_6_4_sources.py")])
        recipe_cache = ASSETS / f"verified-cells-{extraction_key}.json"
        parsed_cache = ASSETS / f"parsed-{fingerprint}.json"
        try:
            parsed = read_json(parsed_cache) if parsed_cache.exists() else load_document(path)
            if not parsed_cache.exists():
                write_json(parsed_cache, parsed)
            cached = recipe_cache.exists()
            found = [row for row in store.scan_evidence({"source_id": source["source_id"]})
                     if row["source_fingerprint"] == fingerprint]
            cells = read_json(recipe_cache) if cached else list(extract_cells(doi, path)) if not found else []
            if not cached:
                write_json(recipe_cache, cells)
            # Do not duplicate a corpus document when ingestion resumes after a partial run.
            document = {"document_id": doc_id, "source_id": source["source_id"], "content_fingerprint": fingerprint,
                        "raw": raw, "parsed": parsed}
            proposals = (assisted_preview(ollama, cells, fingerprint) if cells else
                         prior.get(doc_id, {}).get("model_preview", {"state": "stored_evidence_reused"}))
            accepted = found or [evidence_from_cell(source, document, item) for item in cells]
            if len({r["evidence_id"] for r in accepted}) != len(accepted):
                raise ValueError("Duplicate row/column extraction")
            if any(r["source_page"] > parsed["page_count"] for r in accepted):
                raise ValueError("Extracted page exceeds PDF length")
            rows.extend(accepted)
            sources.append(source)
            documents.append(document)
            diagnostics.append({"doi": doi, "document_id": doc_id, "cells": len(accepted), "accepted": len(accepted),
                                "recipe_cache_hit": cached, "stored_evidence_reused": len(found), "model_preview": proposals})
        except (OSError, ValueError, IndexError, TypeError) as exc:
            diagnostics.append({"doi": doi, "document_id": doc_id, "accepted": 0, "rejected_document": str(exc)})
        elapsed = perf_counter()-started
        log(f"Extracted document {i}/{len(declarations_to_add)} | records {len(rows)} | elapsed {elapsed:.1f}s "
            f"| ETA {elapsed/i*(len(declarations_to_add)-i):.1f}s")
        write_json(REPORT / "evidence_verification.json", {"state": "running", "documents": diagnostics})
    with store.transaction():
        for source in sources:
            if store.payload("independent_study_groups", "group_id", source["study_group"]):
                store.insert("sources", {"source_id": source["source_id"], "source_key": source["source_key"],
                                         "data": canonical(source)}, ("source_id",), update=False)
            else:
                store.put_source(source)
        for document in documents:
            store.put_document(document)
        for row in rows:
            store.put_evidence(row)
    return sources, documents, rows, diagnostics


def index_candidate(candidate, original, old_vectors, new_vectors, docs, ollama, previous_copy):
    kb = config("rag_knowledge_base")
    signature = original.payload("index_versions", "collection", old_vectors.name)["embedding_signature"]
    dim = original.payload("index_versions", "collection", old_vectors.name)["dense_dimension"]
    if previous_copy is None:
        previous_copy = compare_vectors(old_vectors, new_vectors, dim, write=True)
        write_json(REPORT / "baseline_vector_copy.json", previous_copy)
    else:
        stream = iter(old_vectors.points(with_vectors=True))
        while batch := list(islice(stream, 64)):
            found = {str(point.id): point for point in new_vectors.client.retrieve(
                new_vectors.name, [point.id for point in batch], with_vectors=True, with_payload=True)}
            for point in batch:
                if str(point.id) not in found:
                    raise ValueError("A baseline vector is missing from the resumed candidate")
                assert_same_point(old_vectors, new_vectors, point, found[str(point.id)], dim)
    existing_fields = new_vectors.client.get_collection(new_vectors.name).payload_schema or {}
    for field in new_vectors.settings.get("payload_indexes", []):
        if field not in existing_fields:
            payload_type = (new_vectors.models.PayloadSchemaType.INTEGER if field == "publication_year"
                            else new_vectors.models.PayloadSchemaType.KEYWORD)
            new_vectors.client.create_payload_index(new_vectors.name, field, payload_type, wait=True)
    ollama.unload()
    backend = BGE(config("bge_m3"))
    if backend.signature != signature:
        raise ValueError("The local BGE-M3 identity differs from the production vectors")
    evidence = {row["evidence_id"]: row for row in candidate.scan_evidence()}
    sources = {row["source_id"]: row for (data,) in candidate.execute("SELECT data FROM sources")
               for row in (json.loads(data),)}
    for doc in docs:
        source = sources[doc["source_id"]]
        related = [r for r in evidence.values() if r["source_fingerprint"] == doc["content_fingerprint"]
                   and r["normalized_value"] is not None and r["verification_status"] == "source_checked"]
        settings = {**kb["chunking"], "tokenizer_signature": backend.signature}
        chunk_signature = key([doc["content_fingerprint"], doc["parsed"]["parser_version"], settings, source["access_status"], related])
        stored = candidate.execute("SELECT signature FROM chunk_generations WHERE document_id=?", (doc["document_id"],)).fetchone()
        if stored == (chunk_signature,):
            log(f"Chunk cache hit {doc['document_id']}")
            continue
        entries, excluded = chunks(doc, source, backend.token_count, settings, related)
        with candidate.transaction():
            candidate.reconcile_chunks(doc["document_id"], entries, chunk_signature, {"oversize_exclusions": excluded})
        log(f"Chunked {source['source_key']} | {len(entries)} new or reconciled chunks")
    all_chunks = [json.loads(data) for (data,) in candidate.execute("SELECT data FROM document_chunks ORDER BY chunk_id")]
    with EmbeddingCache(STATE / "embedding_cache.sqlite3", kb["embedding_cache"], dim) as cache:
        stats, _, _ = indexing(candidate, new_vectors, cache, backend, all_chunks, sources, evidence, progress=log)
        base_meta = original.execute("SELECT * FROM index_versions WHERE collection=?", (old_vectors.name,))
        names = [column.name for column in base_meta.description]
        candidate.insert("index_versions", expected_row("index_versions", names, base_meta.fetchone(),
                                                        old_vectors.name, new_vectors.name), ("collection",))
        expected = {point_id(row["chunk_id"]): make_payload(row, sources, evidence, signature) for row in all_chunks}
        validation = vector_consistency(expected, ready_points(new_vectors), states(candidate, new_vectors.name),
                                        set(evidence), {r["document_id"] for r in all_chunks})
        probes = {}
        for name, words, filters in (
                ("named_ic", "ICP composition of IC integrated circuit chips after PCB dismantling", {"component_category": "IC"}),
                ("experiment", "gravity separation heavy fraction copper concentrate grade", {"evidence_category": "recovery"}),
                ("environmental", "mechanical separation energy cumulative energy demand per ton of waste printed circuit boards", {"evidence_category": "environmental"}),
                ("economic", "copper commodity metal quote EUR per kilogram 2023", {"evidence_category": "economic"})):
            query = cache.get(key(words), signature)
            if query is None:
                query = backend.encode([words], 1)[0]
                cache.put_batch([(key(words), query)], signature)
            probes[name] = {lane: [result["payload"] for result in new_vectors.search(lane, query, filters, limit=5)]
                            for lane in ("dense", "sparse")}
    del backend
    import torch
    release_cuda(torch)
    return {**stats, "baseline_copy": previous_copy, "candidate_consistency": validation,
            "candidate_points": new_vectors.client.count(new_vectors.name, exact=True).count,
            "baseline_points": old_vectors.client.count(old_vectors.name, exact=True).count, "smoke": probes,
            "model_revision": original.payload("index_versions", "collection", old_vectors.name)["model_revision"],
            "embedding_signature": signature, "dense_dimension": dim,
            "payload_indexes": sorted((new_vectors.client.get_collection(new_vectors.name).payload_schema or {}).keys())}


def structured_smoke(store, vector_settings, new_rows):
    lookup = KnowledgeLookup(store, STATE, vector_settings=vector_settings)
    inventory = read_json(FIXTURE)
    base = {"schema_version": "scientific-request-v1", "inventory_sample_id": inventory["inventory_id"],
            "target": "pcb", "aggregation": "complete_pcb", "material": "Cu", "quantity_type": "concentration",
            "requested_estimation_scope": "study_evidence", "measurement_basis": "whole_board"}
    study = next((row for row in new_rows if row["material"] == "Cu" and row["measurement_basis"] == "whole_board"), None)
    if study:
        base["applicable_evidence_ids"] = [study["evidence_id"]]
    valid = evaluate_structured(base, inventory, lookup)
    sample = evaluate_structured({**base, "quantity_type": "absolute_material_mass",
                                  "requested_estimation_scope": "sample_estimation"}, inventory, lookup)
    from jsonschema import Draft202012Validator
    validator = Draft202012Validator(read_json(ROOT / "reports/phase_6_3_3/phase_7_interface.json"))
    return {"schema_valid": all(validator.is_valid(value) for value in (valid, sample)),
            "novel_study_claims": [claim["evidence_id"] for claim in valid["package"]["response"]["claims"]
                                  if study and claim["evidence_id"] == study["evidence_id"]],
            "sample_outcome": sample["outcome"], "sample_estimation_eligible": sample["package"]["estimation_eligibility"]["eligible"],
            "sample_missing_information": sample["package"]["missing_information"]}


def build():
    start = perf_counter()
    scope_report(REPORT)
    qdrant = {**query_settings(config("qdrant")), "deployment": "server"}
    v2_settings = {**qdrant, "collection": SCHEMA}
    release = read_json(ROOT / "reports/phase_6_3/final_configuration.json")
    prior_stats_path = REPORT / "indexing_validation.json"
    prior_stats = read_json(prior_stats_path) if prior_stats_path.exists() else {}
    with (
        EvidenceStore(postgres=True, initialize=False, expected_postgres_identity=(*IDENTITY, "public")) as original,
        EvidenceStore(postgres=True, postgres_schema=SCHEMA, expected_postgres_identity=(*IDENTITY, SCHEMA)) as candidate,
    ):
        before = evidence_version(KnowledgeLookup(original, STATE, vector_settings=qdrant))
        baseline = original.scan_evidence()
        baseline_reports(REPORT, baseline, ROOT)
        existing_sources = [json.loads(data) for (data,) in original.execute("SELECT data FROM sources")]
        registry, acquired, pending = declarations(existing_sources)
        write_json(REPORT / "source_registry.json", registry)
        write_json(REPORT / "document_acquisition_manifest.json", acquired)
        (REPORT / "literature_search_log.jsonl").write_text("".join(canonical(item) + "\n" for item in registry), encoding="utf-8")
        pg_checks = copy_baseline(original, candidate, qdrant["collection"])
        dimension = original.payload("index_versions", "collection", qdrant["collection"])["dense_dimension"]
        copy_path = REPORT / "baseline_vector_copy.json"
        previous_copy = read_json(copy_path) if copy_path.exists() else None
        with closing(sqlite3.connect(CACHE / "model_lock.sqlite3", timeout=30)) as lock:
            lock.execute("BEGIN EXCLUSIVE")
            ollama = Ollama(release["settings"]["ollama"], log)
            _, docs, outcome, diagnostics = stage_documents(candidate, pending, ollama)
            with (
                VectorStore(STATE / qdrant["directory"], qdrant, dimension, create=False) as previous,
                VectorStore(STATE / qdrant["directory"], v2_settings, dimension) as expanded,
            ):
                stats = index_candidate(candidate, original, previous, expanded, docs, ollama, previous_copy)
        stats["postgresql_baseline_copy"] = pg_checks
        stats["structured_smoke"] = structured_smoke(candidate, v2_settings, outcome)
        stats["production_fingerprint_unchanged"] = before == evidence_version(KnowledgeLookup(original, STATE, vector_settings=qdrant))
        stats["candidate_fingerprint"] = evidence_version(KnowledgeLookup(candidate, STATE, vector_settings=v2_settings))
        stats["elapsed_seconds"] = perf_counter()-start
        stats["new_embedding_inputs_this_run"] = stats["live_embedding_inputs"]
        stats["live_embedding_inputs"] += prior_stats.get("live_embedding_inputs", 0)
        stats["elapsed_seconds_cumulative_successful_builds"] = stats["elapsed_seconds"] + prior_stats.get(
            "elapsed_seconds_cumulative_successful_builds", prior_stats.get("elapsed_seconds", 0))
        lookup = KnowledgeLookup(candidate, STATE, vector_settings=v2_settings)
        review_rows = attach_citations(lookup, candidate.scan_evidence(), {})
        reports(REPORT, baseline, candidate.scan_evidence(), review_rows, outcome, registry, acquired, diagnostics, stats)
    log(f"Phase 6.4 candidate complete: {len(outcome)} source-located cells, {stats['candidate_points']} points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("acquire", "build"))
    args = parser.parse_args()
    (acquire if args.stage == "acquire" else build)()

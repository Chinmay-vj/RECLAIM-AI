"""Verify the active scientific stores and saved Phase 5 handoff without models."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.component_inventory import PHASE6_SCHEMA
from reclaim_ai.ocr_contract import validate
from reclaim_ai.rag.common import REPORT, config, file_sha, read_json, write_json
from reclaim_ai.rag.evidence_store import EvidenceStore
from reclaim_ai.rag.retrieval import KnowledgeLookup
from reclaim_ai.rag.vector_store import VectorStore
from index_scientific_documents import complete_check


def main():
    kb, embed, qdrant, database = (config(name) for name in
                                  ("rag_knowledge_base", "bge_m3", "qdrant", "evidence_database"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=Path(kb["state_dir"]))
    parser.add_argument("--backend", choices=("sqlite", "postgresql"), default=database["default_backend"])
    args = parser.parse_args()
    started = perf_counter()
    fixture = read_json(ROOT / "reports/phase_5_4/phase_6_synthetic_example.json")
    validate(fixture, PHASE6_SCHEMA)
    assert fixture["schema_version"] == 2 and fixture["evidence_layers"]["externally_verified_evidence"] is None
    assert fixture["detector_observation_count"] == len(fixture["components"])
    for component in fixture["components"]:
        assert component["identity_verification_status"] == "unverified"
        assert all(spec["verification_status"] == "unverified_candidate"
                   for spec in component["candidate_electrical_specifications"])
    print("Verified Phase 5 handoff fixture without detector or OCR execution", flush=True)
    saved = read_json(REPORT / "retrieval_smoke.json")
    with EvidenceStore(args.state_dir / database["sqlite_file"], postgres=args.backend == "postgresql") as store:
        lookup = KnowledgeLookup(store, args.state_dir)
        index = lookup.index_metadata()
        assert saved["embedding_signature"] == index["embedding_signature"]
        counts = Counter(row["evidence_category"] for row in store.scan_evidence())
        assert counts == read_json(REPORT / "existing_evidence_inventory.json")["by_category"]
        invalid_files = []
        documents = [json.loads(data) for (data,) in store.execute("SELECT data FROM documents")]
        for document in documents:
            path = Path(document["raw"]["path"])
            if not path.is_file() or file_sha(path) != document["content_fingerprint"]:
                invalid_files.append(document["document_id"])
        with VectorStore(args.state_dir / qdrant["directory"], qdrant, embed["dense_dimension"]) as vectors:
            consistency = complete_check(store, vectors, index["embedding_signature"])
            requests = []
            for req in saved["requests"]:
                new = {lane: vectors.search(lane, req["vector"], req["filters"], 3)
                       for lane in ("dense", "sparse")}
                for lane, results in new.items():
                    assert [r["point_id"] for r in results] == [r["point_id"] for r in req[lane]]
                    for result in results:
                        assert lookup.chunk(result["payload"]["chunk_id"])
                        for evidence_id in result["payload"]["evidence_ids"]:
                            assert lookup.provenance(evidence_id)
                requests.append({"request": req["request"], "dense_hits": len(new["dense"]), "sparse_hits": len(new["sparse"])})
        foreign_key_failures = list(store.execute("PRAGMA foreign_key_check")) if store.backend == "sqlite" else []
    checks = {"new_process_reopen": True, "same_results_after_restart": True, "queries": requests,
              "stage": "verification_without_model_initialization", "document_fingerprints_checked": len(documents),
              "unverified_or_missing_document_fingerprints": invalid_files, "foreign_key_failures": foreign_key_failures}
    integrity = not invalid_files and not foreign_key_failures and all(not v for k, v in consistency.items()
                                                                        if k != "matching_vectors")
    write_json(REPORT / "database_consistency.json", {**consistency, **checks, "passed": integrity})
    write_json(REPORT / "integration_validation.json", {"phase_5_handoff_schema_version": 2,
        "sample_components": len(fixture["components"]), "raw_observations": sum(
        bool(c["raw_marking_observations"]) for c in fixture["components"]),
        "ambiguous_components": sum(c["ambiguous"] for c in fixture["components"]),
        "missing_information_states": sum(bool(c["missing_information"]) for c in fixture["components"]),
        "interpretation_boundaries": ["OCR and part-number candidates remain unverified",
                                      "Electrical specifications are not material measurements",
                                      "Detector observations are not physical board counts"],
        "scientific_evidence_counts": dict(counts), "database_and_vector_round_trip": checks,
        "elapsed_seconds": perf_counter()-started})
    print(f"Verified {consistency['matching_vectors']} persisted points in {perf_counter()-started:.1f}s",
          flush=True)
    return 0 if integrity else 2


if __name__ == "__main__":
    raise SystemExit(main())

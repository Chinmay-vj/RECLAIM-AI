"""Freeze, validate and finalize the Phase 6.3.2 release candidate."""

import argparse
from collections import Counter
from contextlib import closing
import os
from pathlib import Path
import sqlite3
from statistics import median
from time import perf_counter

from validate_applicability import (
    ApplicableRAG, Draft202012Validator, EvidenceStore, FIXTURE, HybridRetrieval, KnowledgeLookup,
    Ollama, PARENT, ROOT, StageCache, VectorStore, attach_citations, check_claim, config, decisions,
    enforce, evidence_version, file_sha, jsonl, key, prewarm, progress, query_settings, rate, read_json,
    read_jsonl, schema, scope, synthetic_verification, write_json,
)
from phase_6_3_2_cases import CASES
from reclaim_ai.rag.agentic_rag import AgenticRAG
from reclaim_ai.rag.applicability import POLICY_VERSION

REPORT = ROOT / "reports/phase_6_3_2"
PREVIOUS = ROOT / "reports/phase_6_3_1"
CANDIDATE = "reclaim-dense-rag-v1.2"
CACHE = ROOT / ".phase_6_2_cache"
TESTS = ["tests/test_rag_applicability.py", "tests/test_agentic_rag.py",
         "tests/test_rag_evaluation.py", "tests/test_scientific_evidence.py"]
CRITERIA = (
    "no_replay_scope_errors", "all_115_claims_retained", "previous_fresh_replay_passed",
    "targeted_cases_passed", "11_faults_rejected", "control_retained",
    "no_sample_estimation", "no_incorrect_fresh_abstention", "all_unsupported_fresh_abstained",
    "no_fresh_scope_errors", "no_invalid_citations", "schemas_valid",
    "no_fresh_operational_failures", "focused_tests_passed", "phase_7_handoff_valid",
)


def freeze(records, version, release, ollama):
    if (REPORT / "fresh_assessment_protocol.json").exists():
        raise ValueError("The Phase 6.3.2 assessment is already frozen")
    REPORT.mkdir(parents=True, exist_ok=True)
    queries = []
    for index, (family, query, filters, reference) in enumerate(CASES, 1):
        ids = []
        if reference:
            material, basis, unit = reference
            ids = sorted(row["evidence_id"] for row in records.values()
                         if row["verification_status"] == "source_checked"
                         and row["measured_value"] is not None and row["material"] == material
                         and row["dimension"] == "concentration" and row["measurement_basis"] == basis
                         and row["waste_category"] == "pcb_assembly"
                         and (unit is None or row["original_unit"] == unit))
            if not ids:
                raise ValueError(f"No catalog reference matched authored case {family}")
        queries.append({"query_id": f"N{index:02}", "family": family, "expected": "supported" if reference
                        else "unsupported", "query": query, "filters": filters,
                        "reference_predicate": reference, "reference_ids": ids})
    jsonl(REPORT / "fresh_assessment_queries.jsonl", queries)
    write_json(REPORT / "phase_7_interface.json", schema())
    files = ["scripts/validate_applicability_release.py", "scripts/finalize_applicability_release.py", "scripts/validate_applicability.py",
             "scripts/phase_6_3_2_cases.py", "scripts/run_agentic_rag.py", "scripts/deploy_rag_databases_native.ps1",
             *TESTS, *(f"src/reclaim_ai/rag/{name}.py" for name in
                        ("applicability", "applicable_rag", "agentic_rag", "query_planner"))]
    write_json(REPORT / "fresh_assessment_protocol.json", {
        "frozen_before_execution": True, "mode": "E1", "sequential": True,
        "policy_version": POLICY_VERSION, "configuration": key(release), "model_digest": ollama.digest,
        "evidence_fingerprint": version, "acceptance": {name: True for name in CRITERIA},
        "queries_sha256": file_sha(REPORT / "fresh_assessment_queries.jsonl"),
        "schema_sha256": file_sha(REPORT / "phase_7_interface.json"),
        "code": {name: file_sha(ROOT / name) for name in files},
        "historical_artifacts": {path.relative_to(ROOT).as_posix(): file_sha(path)
                                 for directory in (PARENT, PREVIOUS) for path in sorted(directory.rglob("*"))
                                 if path.is_file()},
        "reference_limitations": "New intents use the same scientific corpus and provisional catalog judgments. "
                                 "The judgments have no human review or independent corroboration.",
        "shared_documents": sorted({records[identity]["citation"]["document_id"]
                                    for q in queries for identity in q["reference_ids"]}),
    })
    progress(f"Frozen {len(queries)} prospective E1 work orders and acceptance criteria.")


def check_frozen():
    protocol = read_json(REPORT / "fresh_assessment_protocol.json")
    if (any(file_sha(ROOT / name) != digest for name, digest in protocol["code"].items())
            or file_sha(REPORT / "fresh_assessment_queries.jsonl") != protocol["queries_sha256"]
            or file_sha(REPORT / "phase_7_interface.json") != protocol["schema_sha256"]):
        raise ValueError("A frozen assessment input changed")
    return protocol


def summarize(rows, field):
    claims = [c for row in rows for c in row[field]]
    unsupported = [row for row in rows if row["expected"] == "unsupported"]
    supported = [row for row in rows if row["expected"] != "unsupported"]
    return {
        "out_of_scope": rate(sum(not claim["reference_supported"] for claim in claims), len(claims)),
        "correct_abstention": rate(sum(not row[field] and not row.get("operational_failures")
                                      for row in unsupported), len(unsupported)),
        "incorrect_abstention": rate(sum(not row[field] for row in supported), len(supported)),
        "citation_validity": rate(sum(not claim["citation_or_record_error"] for claim in claims), len(claims)),
    }


def replay(inventory, records, conflicts):
    start = perf_counter()
    parent_queries = {q["query_id"]: q for q in read_jsonl(PARENT / "benchmark_queries.jsonl")}
    previous_queries = {q["query_id"]: q for q in read_jsonl(PREVIOUS / "fresh_assessment_queries.jsonl")}
    previous_results = read_json(PREVIOUS / "fresh_assessment_results.json")["per_query"]
    prior_natural = {(row["query_id"], row["mode"]): row["after"]["claims"] for row in
                     read_json(PREVIOUS / "regression_evaluation.json")["per_query"]}
    natural = [row for row in read_jsonl(PARENT / "end_to_end_predictions_RESEARCH_ONLY.jsonl")
               if row["partition"] == "assessment"]
    response_schema = read_json(PARENT / "phase_7_interface.json")["properties"]["response"]
    validator = Draft202012Validator(response_schema)
    timing, output = [], {"natural": [], "previous_fresh": []}

    def item(q, mode, original, previous, reference_ids, expected, previous_schema, eligible):
        begin = perf_counter()
        request = scope(q, inventory)
        ids = set(reference_ids) | {c["evidence_id"] for c in original["claims"]}
        entries = decisions(request, [records[identity] for identity in sorted(ids)], conflicts)
        corrected = enforce(original, entries, conflicts=conflicts_for(ids, conflicts))
        timing.append(perf_counter() - begin)

        def annotate(claims):
            return [{"claim": c, "reference_supported": c["evidence_id"] in reference_ids,
                     "citation_or_record_error": check_claim(c, records),
                     **entries[c["evidence_id"]]} for c in claims]

        return {"query_id": q["query_id"], "mode": mode, "expected": expected, "requested_conclusion": request,
                "original": annotate(original["claims"]), "before": annotate(previous),
                "after": annotate(corrected["claims"]), "after_status": corrected["status"],
                "schema_valid_before": previous_schema,
                "response_schema_valid_after": validator.is_valid(corrected),
                "eligible_before": eligible, "eligible_after": False, "evidence_decisions": entries,
                "applicable_frozen_references": sorted(identity for identity in reference_ids
                                                       if entries[identity]["status"] == "applicable")}

    total = len(natural) + len(previous_results)
    for index, row in enumerate(natural + previous_results, 1):
        qid = row["query_id"]
        if index <= len(natural):
            q = parent_queries[qid]
            output["natural"].append(item(q, row["mode"], row["response"], prior_natural[qid, row["mode"]],
                                          q["candidate_evidence_ids"], q["expected_answerability"],
                                          validator.is_valid(row["response"]), False))
        else:
            q = previous_queries[qid]
            response = {"status": row["answer_status"], "claims": row["claims"], "invalid_claim_reasons": [],
                        "llm_missing_evidence": not row["claims"]}
            output["previous_fresh"].append(item(q, "E1", response, row["claims"], q["reference_ids"],
                                                q["expected"], row["schema_valid"], row["eligible"]))
        if index % 25 == 0 or index == total:
            elapsed = perf_counter() - start
            progress(f"Replay {index}/{total} saved cases, elapsed {elapsed:.2f}s, ETA {elapsed/index*(total-index):.2f}s")
    natural_rows = output["natural"]
    original = summarize(natural_rows, "original")
    retained = sum(claim["reference_supported"] for row in natural_rows for claim in row["after"])
    previous_retained = sum(claim["reference_supported"] for row in natural_rows for claim in row["before"])
    total_supported = original["out_of_scope"]["denominator"] - original["out_of_scope"]["numerator"]
    report = {"type": "Previously observed deterministic replay; no LLM generation",
              "original": original, "before": summarize(natural_rows, "before"),
              "after": summarize(natural_rows, "after"), "retention_before": rate(previous_retained, total_supported),
              "retention_after": rate(retained, total_supported),
              "previous_fresh_before": summarize(output["previous_fresh"], "before"),
              "previous_fresh_after": summarize(output["previous_fresh"], "after"),
              "previous_fresh_unobserved_generation": "F06 was blocked before generation. Its frozen reference "
                  "records are replayed through the corrected guard without claiming a regenerated answer.",
              "synthetic": synthetic_verification(records), "per_query": output}
    write_json(REPORT / "regression_evaluation.json", report)
    return report, timing


def conflicts_for(ids, conflicts):
    return [c for c in conflicts if c["left_id"] in ids and c["right_id"] in ids]


def assess(lookup, vectors, inventory, version, release, ollama, h49):
    events = []

    def log(message):
        events.append(message)
        progress(message)

    settings = release["settings"]
    cache = StageCache(CACHE / "stages.sqlite3", settings["cache_entries"], log)
    hybrid = HybridRetrieval(lookup, vectors, settings, cache, log)
    queries = list(read_jsonl(REPORT / "fresh_assessment_queries.jsonl"))
    ollama.unload()
    embeddings = prewarm(hybrid, [q["query"] for q in queries], version, log)
    engine = ApplicableRAG(hybrid, ollama, settings, cache, log)
    validator = Draft202012Validator(read_json(REPORT / "phase_7_interface.json"))
    rows, guard_times = [], []
    cache_events = Counter()
    start = perf_counter()
    for index, q in enumerate(queries, 1):
        events.clear()
        begin = perf_counter()
        result = engine.run(q["query"], inventory, q["filters"], mode="E1", frozen_version=version)
        stored = {record["evidence_id"]: record for record in result["retrieved_evidence"]}
        claims = [{"claim": claim, "reference_supported": claim["evidence_id"] in q["reference_ids"],
                   "citation_or_record_error": check_claim(claim, stored)}
                  for claim in result["response"]["claims"]]
        guard_times.extend(float(event.split()[-1]) for event in events if event.startswith("timing applicability "))
        hits = Counter(event for event in events if event.endswith(("cache hit", "cache miss")))
        cache_events.update(hits)
        rows.append({"query_id": q["query_id"], "expected": q["expected"], "family": q["family"],
                     "schema_errors": [error.message for error in validator.iter_errors(result)],
                     "eligible": result["estimation_eligibility"]["eligible"],
                     "operational_failures": result["operational_failures"], "claims": claims,
                     "answer_status": result["response"]["status"], "applicability": result["applicability"],
                     "conflicts": result["conflicting_evidence"], "verifier_errors": result["response"]["invalid_claim_reasons"],
                     "cache_events": dict(hits), "elapsed_seconds": perf_counter()-begin})
        elapsed = perf_counter()-start
        progress(f"Fresh E1 {index}/{len(queries)}, elapsed {elapsed:.2f}s, "
                 f"ETA {elapsed/index*(len(queries)-index):.2f}s")
        write_json(REPORT / "fresh_assessment_results.json", {"status": "running", "per_query": rows})
    write_json(REPORT / "fresh_assessment_results.json", {"status": "complete", "per_query": rows,
                                                        **summarize(rows, "claims")})
    for label, engine_type in (("candidate", ApplicableRAG), ("parent", AgenticRAG)):
        package = engine_type(hybrid, None, settings, cache, log).run(
            h49["query"], inventory, h49["filters"], mode="E1", frozen_version=version, retrieval_only=True)
        write_json(REPORT / f"phase_7_{label}_package.json", package)
    return guard_times, embeddings, cache_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "finalize"))
    args = parser.parse_args()
    if args.stage == "finalize":
        from finalize_applicability_release import finalize
        return finalize()
    start = perf_counter()
    release = read_json(PARENT / "final_configuration.json")
    inventory = read_json(FIXTURE)
    settings = {**query_settings(config("qdrant")), "deployment": "server"}
    os.environ.setdefault("RECLAIM_QDRANT_URL", "http://127.0.0.1:6333")
    state = Path(config("rag_knowledge_base")["state_dir"])
    with EvidenceStore(postgres=True, initialize=False,
                       expected_postgres_identity=("reclaim_ai", "reclaim_rag", "public")) as store:
        lookup = KnowledgeLookup(store, state, vector_settings=settings)
        version = evidence_version(lookup)
        if version != read_json(PARENT / "evaluation_protocol.json")["corpus"]["postgres_evidence_fingerprint"]:
            raise ValueError("Parent regression evidence fingerprint changed")
        records = {row["evidence_id"]: row for row in attach_citations(lookup, store.scan_evidence(), {})}
        ollama = Ollama(release["settings"]["ollama"], progress)
        if args.stage == "freeze":
            return freeze(records, version, release, ollama)
        protocol = check_frozen()
        if (protocol["configuration"], protocol["model_digest"], protocol["evidence_fingerprint"]) != (
                key(release), ollama.digest, version):
            raise ValueError("Frozen assessment configuration, model or evidence changed")
        receipt = REPORT / "fresh_assessment_results.json"
        if receipt.exists():
            raise ValueError("The frozen assessment was already attempted. Preserve its observed results.")
        from reclaim_ai.rag.evidence_package import find_conflicts
        _, timing = replay(inventory, records, find_conflicts(lookup, list(records.values())))
        h49 = next(q for q in read_jsonl(PARENT / "benchmark_queries.jsonl") if q["query_id"] == "H49")
        with closing(sqlite3.connect(CACHE / "model_lock.sqlite3", timeout=30)) as lock:
            lock.execute("BEGIN EXCLUSIVE")
            with VectorStore(state / settings["directory"], settings, lookup.index_metadata()["dense_dimension"],
                             create=False) as vectors:
                guards, embeddings, events = assess(lookup, vectors, inventory, version, release, ollama, h49)
        if version != evidence_version(lookup):
            raise RuntimeError("Scientific evidence changed during validation")
    write_json(REPORT / "performance_metrics.json", {
        "replay_guard_median_ms": 1000*median(timing), "fresh_guard_median_ms": 1000*median(guards),
        "fresh_guard_max_ms": 1000*max(guards), "query_embeddings": embeddings, "cache_events": dict(events),
        "elapsed_seconds": perf_counter()-start,
    })


if __name__ == "__main__":
    main()

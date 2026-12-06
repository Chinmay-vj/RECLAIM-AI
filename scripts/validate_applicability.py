"""Native Phase 6.3.1 deterministic replay, freeze and E1 fresh assessment."""

import argparse
from collections import Counter
from contextlib import closing
import csv
import os
from pathlib import Path
import sqlite3
from statistics import median
from time import perf_counter

from jsonschema import Draft202012Validator
from run_agentic_rag import ROOT, progress
from reclaim_ai.rag.applicability import POLICY_VERSION, decisions, enforce, request_scope
from reclaim_ai.rag.applicability_benchmark import CASES
from reclaim_ai.rag.applicable_rag import ApplicableRAG
from reclaim_ai.rag.common import config, file_sha, key, read_json, read_jsonl, write_json
from reclaim_ai.rag.evaluation import FIXTURE, jsonl, prewarm
from reclaim_ai.rag.evaluation_reporting import synthetic_verification
from reclaim_ai.rag.evidence_package import attach_citations
from reclaim_ai.rag.evidence_store import EvidenceStore
from reclaim_ai.rag.evidence_verification import check_claim
from reclaim_ai.rag.hybrid_retrieval import HybridRetrieval, StageCache, evidence_version
from reclaim_ai.rag.ollama_backend import Ollama
from reclaim_ai.rag.query_planner import plan
from reclaim_ai.rag.retrieval import KnowledgeLookup
from reclaim_ai.rag.vector_store import VectorStore, query_settings

REPORT = ROOT / "reports/phase_6_3_1"
PARENT = ROOT / "reports/phase_6_3"
POLICY_FILES = tuple(ROOT / "src/reclaim_ai/rag" / name for name in
                     ("applicability.py", "applicable_rag.py", "applicability_benchmark.py"))
POLICY_FILES += (Path(__file__),)


def rate(n, d):
    return {"numerator": n, "denominator": d, "rate": n/d if d else None}


def scope(q, inventory):
    prepared = plan(q["query"], inventory, q["filters"])
    return request_scope(q["query"], prepared["filters"], prepared["requested_materials"],
                         component="component_category" in prepared["filters"])


def schema():
    original = read_json(PARENT / "phase_7_interface.json")
    original["title"] = "RECLAIM-AI Phase 7 evidence package v2 with applicability"
    original["properties"]["schema_version"] = {"const": 2}
    old_claim = original["properties"]["response"]["properties"]["claims"]["items"]
    fields = ("policy_version", "requested_conclusion", "answer_status", "supported_answer_claims",
              "contextual_evidence_ids", "eligible_estimation_evidence_ids", "ineligible_estimation_evidence_ids",
              "evidence_decisions", "missing_prerequisites", "abstention_reasons", "sample_specific_estimation_eligible")
    claims = {**old_claim, "required": [*old_claim["required"], "applicability_status"],
              "properties": {**old_claim["properties"], "applicability_status": {"const": "applicable"}}}
    original["properties"]["applicability"] = {
        "type": "object", "additionalProperties": False, "required": list(fields), "properties": {
            "policy_version": {"const": POLICY_VERSION}, "sample_specific_estimation_eligible": {"const": False},
            "eligible_estimation_evidence_ids": {"const": []}, "requested_conclusion": {"type": "object"},
            "answer_status": original["properties"]["response"]["properties"]["status"],
            "supported_answer_claims": {"type": "array", "items": claims},
            "contextual_evidence_ids": {"type": "array", "items": {"type": "string"}},
            "ineligible_estimation_evidence_ids": {"type": "array", "items": {"type": "string"}},
            "missing_prerequisites": {"type": "array", "items": {"type": "string"}},
            "abstention_reasons": {"type": "array", "items": {"type": "string"}},
            "evidence_decisions": {"type": "object", "additionalProperties": {
                "type": "object", "required": ["status", "reason"], "additionalProperties": False,
                "properties": {"status": {"enum": ["applicable", "contextual_only", "incompatible_measurement_basis",
                                                  "unverified_component_identity", "missing_required_measurement",
                                                  "conflicting_evidence", "unknown_applicability"]},
                               "reason": {"type": "string"}}}},
        }}
    original["required"].append("applicability")
    return original


def freeze(inventory, records, version, release, ollama):
    if (REPORT / "fresh_assessment_protocol.json").exists():
        raise ValueError("An assessment protocol already exists")
    queries = []
    for index, (family, expected, text, filters) in enumerate(CASES, 1):
        q = {"query_id": f"F{index:02}", "family": family, "expected": expected, "query": text, "filters": filters}
        intent = scope(q, inventory)
        # References use explicit catalog predicates and source-check status, with no generated predictions.
        reference = [row["evidence_id"] for row in records.values() if expected == "supported"
                     and row["verification_status"] == "source_checked" and row["material"] in intent["materials"]
                     and all(row.get(k) == v for k, v in filters.items())
                     and (not intent["original_unit"] or row["original_unit"] == intent["original_unit"])]
        if expected == "supported" and not reference:
            raise ValueError(f"No authored reference for {q['query_id']}")
        queries.append({**q, "reference_ids": reference,
                        "reference_type": "provisional_catalog_scope_rules_no_human_review"})
    jsonl(REPORT / "fresh_assessment_queries.jsonl", queries)
    write_json(REPORT / "phase_7_interface.json", schema())
    write_json(REPORT / "applicability_policy.json", {
        "version": POLICY_VERSION, "default_sample_estimation": False,
        "in_scope": "A source-checked original study measurement matching requested quantity, basis and unit",
        "raw_response_cache": "guard policy and filtered selection context distinguish corrected cache keys",
        "verified_response_cache": "none; guard re-evaluates every response",
        "economic_environmental": "context-only unless applicable verified domain boundaries can be established",
    })
    write_json(REPORT / "fresh_assessment_protocol.json", {
        "frozen_before_execution": True, "mode": "E1", "policy_version": POLICY_VERSION,
        "code": {path.relative_to(ROOT).as_posix(): file_sha(path) for path in POLICY_FILES},
        "frozen_queries": file_sha(REPORT / "fresh_assessment_queries.jsonl"),
        "evidence_fingerprint": version, "model_digest": ollama.digest, "configuration": key(release),
        "source_review": "same team and source corpus; prospective queries, provisional references",
        "acceptance": "zero scope escapes on replay, preserve supported claims, all injected faults rejected, "
                      "valid control retained, no unsafe eligibility, focused tests pass",
    })


def replay(inventory, records):
    parents = {q["query_id"]: q for q in read_jsonl(PARENT / "benchmark_queries.jsonl")}
    outcomes, comparisons, timing = [], [], []
    for original in read_jsonl(PARENT / "end_to_end_predictions_RESEARCH_ONLY.jsonl"):
        if original["partition"] != "assessment":
            continue
        q = parents[original["query_id"]]
        intent = scope(q, inventory)
        final = original["response"]
        claims = final["claims"]
        started = perf_counter()
        entries = decisions(intent, [records[c["evidence_id"]] for c in claims])
        corrected = enforce(final, entries)
        timing.append(perf_counter()-started)
        keep = {claim["evidence_id"] for claim in corrected["claims"]}
        for claim in claims:
            identity = claim["evidence_id"]
            issue = check_claim(claim, records)
            reference = identity in q["candidate_evidence_ids"]
            comparisons.append({"query_id": q["query_id"], "mode": original["mode"], "evidence_id": identity,
                                "document_id": claim["document_id"], "original_unit": claim["original_unit"],
                                "measurement_basis": claim["measurement_basis"], "quantity_type": intent["quantity_type"],
                                "reference_supported": reference, "retained": identity in keep, "citation_or_record_error": issue,
                                **entries[identity]})
        outcomes.append({"query_id": q["query_id"], "mode": original["mode"], "expected": q["expected_answerability"],
                         "requested_conclusion": intent, "before": final, "after": corrected,
                         "applicability": entries, "eligible_before": False, "eligible_after": False})
    before = [r for r in comparisons if not r["reference_supported"]]
    after = [r for r in before if r["retained"]]
    supported = [r for r in comparisons if r["reference_supported"]]
    kept = sum(row["retained"] for row in supported)
    roots = Counter(row["reason"] for row in before)
    write_json(REPORT / "root_cause_analysis.json", {
        "claims": before, "root_causes": dict(roots),
        "causal_stages": {
            "query_interpretation": "Legacy planning omitted absolute requested quantity and original-unit constraints.",
            "selection": "The selection context contained study concentrations for the mass request and weight-percent alongside requested original mass-ppm records.",
            "reconstruction": "Selected claims accurately copied stored values and locators.",
            "final_verification": "The verifier checked stored-record consistency without testing requested quantity or original-unit applicability.",
        }})
    controls = synthetic_verification(records)
    regression = {
        "type": "deterministic replay of previously observed cases", "claims_before": len(comparisons),
        "out_of_scope_before": rate(len(before), len(comparisons)),
        "out_of_scope_after": rate(len(after), sum(row["retained"] for row in comparisons)),
        "retention": rate(kept, len(supported)), "incorrectly_rejected_supported_claims": len(supported)-kept,
        "contextual_claims_removed_from_answers": sum(not row["retained"] for row in comparisons),
        "invalid_citations": sum(bool(row["citation_or_record_error"]) for row in comparisons),
        "eligibility_changes": 0, "synthetic": controls, "per_query": outcomes,
    }
    write_json(REPORT / "regression_evaluation.json", regression)
    with (REPORT / "claim_scope_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    return regression, timing


def assess(lookup, vectors, inventory, version, release, ollama, cache_dir):
    settings = release["settings"]
    events = []

    def log(message):
        events.append(message)
        progress(message)

    cache = StageCache(cache_dir / "stages.sqlite3", 5000, log)
    hybrid = HybridRetrieval(lookup, vectors, settings, cache, log)
    queries = list(read_jsonl(REPORT / "fresh_assessment_queries.jsonl"))
    ollama.unload()
    embeddings = prewarm(hybrid, [q["query"] for q in queries], version, log)
    engine = ApplicableRAG(hybrid, ollama, settings, cache, log)
    validator = Draft202012Validator(read_json(REPORT / "phase_7_interface.json"))
    rows, guards = [], []
    started = perf_counter()
    for index, q in enumerate(queries, 1):
        events.clear()
        t = perf_counter()
        result = engine.run(q["query"], inventory, q["filters"], mode="E1", frozen_version=version)
        claims = result["response"]["claims"]
        stored = {row["evidence_id"]: row for row in result["retrieved_evidence"]}
        guards.extend(float(line.split()[-1]) for line in events if line.startswith("timing applicability "))
        elapsed = perf_counter()-started
        progress(f"Fresh E1 {index}/{len(queries)}, elapsed {elapsed:.2f}s, ETA {elapsed/index*(len(queries)-index):.1f}s")
        rows.append({"query_id": q["query_id"], "expected": q["expected"], "elapsed_seconds": perf_counter()-t,
                     "schema_valid": validator.is_valid(result), "eligible": result["estimation_eligibility"]["eligible"],
                     "out_of_scope_claims": [c["evidence_id"] for c in claims if c["evidence_id"] not in q["reference_ids"]],
                     "record_integrity_errors": [error for c in claims if (error := check_claim(c, stored))],
                     "answer_status": result["response"]["status"], "claims": claims,
                     "applicability": result["applicability"], "operational_failures": result["operational_failures"]})
        write_json(REPORT / "fresh_assessment_results.json", {"status": "running", "per_query": rows})
    supported = [r for r in rows if r["expected"] == "supported"]
    unsupported = [r for r in rows if r["expected"] == "unsupported"]
    count = sum(len(r["claims"]) for r in rows)
    scope_errors = sum(len(r["out_of_scope_claims"]) for r in rows)
    result = {
        "status": "complete", "per_query": rows, "out_of_scope": rate(scope_errors, count),
        "unsupported_quantitative_claims": rate(scope_errors, count),
        "correct_abstention": rate(sum(not r["claims"] and not r["operational_failures"] for r in unsupported), len(unsupported)),
        "incorrect_abstention": rate(sum(not r["claims"] for r in supported), len(supported)),
        "supported_answer_coverage": rate(sum(len(r["claims"]) > len(r["out_of_scope_claims"]) for r in supported), len(supported)),
        "schema_validity": rate(sum(r["schema_valid"] for r in rows), len(rows)),
        "estimation_eligibility_correctness": rate(sum(not r["eligible"] for r in rows), len(rows)),
        "citation_validity": rate(count - sum(len(r["record_integrity_errors"]) for r in rows), count),
        "measurement_basis_and_scope_correctness": rate(count-scope_errors, count),
    }
    write_json(REPORT / "fresh_assessment_results.json", result)
    return result, guards, embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    args = parser.parse_args()
    started = perf_counter()
    release = read_json(PARENT / "final_configuration.json")
    inventory = read_json(FIXTURE)
    settings = {**query_settings(config("qdrant")), "deployment": "server"}
    os.environ.setdefault("RECLAIM_QDRANT_URL", "http://127.0.0.1:6333")
    state = Path(config("rag_knowledge_base")["state_dir"])
    cache = ROOT / ".phase_6_2_cache"
    cache.mkdir(exist_ok=True)
    with EvidenceStore(postgres=True, initialize=False,
                       expected_postgres_identity=("reclaim_ai", "reclaim_rag", "public")) as store:
        lookup = KnowledgeLookup(store, state, vector_settings=settings)
        version = evidence_version(lookup)
        if version != read_json(PARENT / "evaluation_protocol.json")["corpus"]["postgres_evidence_fingerprint"]:
            raise ValueError("Parent regression evidence fingerprint changed")
        records = {row["evidence_id"]: row for row in attach_citations(lookup, store.scan_evidence(), {})}
        ollama = Ollama(release["settings"]["ollama"], progress)
        if args.stage == "freeze":
            freeze(inventory, records, version, release, ollama)
            progress("Froze 24 new provisional E1 assessment cases.")
            return
        protocol = read_json(REPORT / "fresh_assessment_protocol.json")
        if any(file_sha(ROOT / name) != digest for name, digest in protocol["code"].items()) or (
            protocol["frozen_queries"] != file_sha(REPORT / "fresh_assessment_queries.jsonl")
            or protocol["model_digest"] != ollama.digest or protocol["configuration"] != key(release)
        ):
            raise ValueError("Fresh protocol inputs changed")
        regression, timing = replay(inventory, records)
        progress("Replayed 135 previously observed claims without generation.")
        with closing(sqlite3.connect(cache / "model_lock.sqlite3", timeout=30)) as lock:
            lock.execute("BEGIN EXCLUSIVE")
            with VectorStore(state / settings["directory"], settings, lookup.index_metadata()["dense_dimension"],
                             create=False) as vectors:
                fresh, guards, embeddings = assess(lookup, vectors, inventory, version, release, ollama, cache)
        if version != evidence_version(lookup):
            raise RuntimeError("Scientific evidence changed during validation")
    write_json(REPORT / "performance_metrics.json", {
        "replay_guard_median_ms": 1000*median(timing), "fresh_guard_median_ms": 1000*median(guards),
        "fresh_guard_max_ms": 1000*max(guards), "query_embedding_batch": embeddings, "elapsed_seconds": perf_counter()-started,
    })
    old_rows = regression["per_query"]
    old_no = [row for row in old_rows if row["expected"] == "unsupported"]
    old_yes = [row for row in old_rows if row["expected"] == "supported"]
    write_json(REPORT / "abstention_validation.json", {
        "regression_before": rate(sum(not row["before"]["claims"] for row in old_no), len(old_no)),
        "regression_after": rate(sum(not row["after"]["claims"] for row in old_no), len(old_no)),
        "regression_incorrect_abstention": rate(sum(not row["after"]["claims"] for row in old_yes), len(old_yes)),
        "fresh_correct_abstention": fresh["correct_abstention"], "fresh_incorrect_abstention": fresh["incorrect_abstention"],
        "H49": [row for row in old_rows if row["query_id"] == "H49"],
    })


if __name__ == "__main__":
    main()

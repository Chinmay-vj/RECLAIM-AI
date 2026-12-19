"""Freeze, replay, assess or finalize Phase 6.3.3 against existing native services."""

import argparse
from collections import Counter
from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
from statistics import median
from time import perf_counter

from phase_6_3_3_cases import CASES
from validate_applicability import (
    Draft202012Validator, EvidenceStore, FIXTURE, HybridRetrieval, KnowledgeLookup, Ollama, PARENT,
    ROOT, StageCache, VectorStore, attach_citations, check_claim, config, enforce, evidence_version,
    file_sha, jsonl, key, prewarm, progress, query_settings, rate, read_json, read_jsonl,
    synthetic_verification, write_json,
)
from reclaim_ai.rag.evidence_package import find_conflicts
from reclaim_ai.rag.applicable_rag import ApplicableRAG
from reclaim_ai.rag.common import canonical
from reclaim_ai.rag.scientific_rag import ScientificRAG, prepare_requests
from reclaim_ai.rag.scientific_request import GUARD, POLICY, REQUEST_SCHEMA, scientific_decisions
from reclaim_ai.rag.structured_evidence import INPUT_SCHEMA, evaluate_structured

REPORT = ROOT / "reports/phase_6_3_3"
PREVIOUS = [ROOT / f"reports/phase_6_3_{index}" for index in (1, 2)]
CACHE = ROOT / ".phase_6_2_cache"
CANDIDATE = "reclaim-dense-rag-v1.3"
TESTS = ["tests/test_scientific_request.py", "tests/test_rag_applicability.py", "tests/test_agentic_rag.py",
         "tests/test_rag_evaluation.py", "tests/test_scientific_evidence.py"]
CRITERIA = ("regression_scope", "retention", "faults_and_control", "targeted_cases", "citations", "eligibility",
            "fresh_scope", "fresh_abstention", "schemas", "operational", "focused_tests")
STRUCTURED_CRITERIA = ("validated_requests", "schema_valid", "valid_control", "unit_basis_entity",
                       "sample_prerequisites", "no_eligibility", "synthetic_contract_tests_passed")


def contracts():
    evidence = read_json(PREVIOUS[1] / "phase_7_interface.json")
    properties = evidence["properties"]["applicability"]["properties"]
    properties["policy_version"] = {"const": GUARD}
    properties["requested_conclusion"] = REQUEST_SCHEMA
    natural = {"type": "object", "additionalProperties": False,
               "required": ["schema_version", "conclusions", "operational_failures"],
               "properties": {"schema_version": {"const": POLICY},
                              "conclusions": {"type": "array", "minItems": 1, "maxItems": 3, "items": evidence},
                              "operational_failures": {"type": "array", "items": {"type": "string"}}}}
    structured = {"type": "object", "additionalProperties": False, "required": ["schema_version", "outcome", "package"],
                  "properties": {"schema_version": {"const": POLICY}, "package": evidence,
                                 "outcome": {"enum": ["evidence_available", "contextual_evidence_only",
                                                       "missing_required_measurement", "incompatible_evidence",
                                                       "ambiguous_request", "insufficient_scientific_evidence",
                                                       "eligible_estimation_input"]}}}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": "urn:reclaim:phase7:scientific-v1",
            "$defs": {"evidence_package": evidence, "natural_response": natural, "structured_response": structured},
            "oneOf": [{"$ref": "#/$defs/natural_response"}, {"$ref": "#/$defs/structured_response"}]}


def write_policy_receipts():
    from reclaim_ai.rag.scientific_request import AGGREGATIONS, BASIS_AGGREGATION
    write_json(REPORT / "structured_request_schema.json", {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": {"scientific_request": REQUEST_SCHEMA, "structured_input": INPUT_SCHEMA},
        "$ref": "#/$defs/structured_input",
    })
    write_json(REPORT / "phase_7_interface.json", contracts())
    write_json(REPORT / "entity_applicability_rules.json", {
        "policy": GUARD, "entities": AGGREGATIONS, "catalog_basis_to_aggregation": BASIS_AGGREGATION,
        "unknown_record_aggregation": "ineligible for a quantitative composition conclusion",
        "sample_population": "A catalog study population cannot establish applicability to the current sample.",
        "individual_pool_transfer": False, "board_component_transfer": False,
    })
    write_json(REPORT / "interpretation_policy.json", {
        "version": POLICY, "guard": GUARD, "llm_limit_per_query": 1, "schema_repair_limit": 1,
        "workflow": ["extract explicit clause facts", "propose scope only for unresolved requests",
                     "validate verbatim study anchor and reject ungrounded inference", "clarify or abstain"],
        "cache_identity": "Includes request and applicability policy, model digest, template digest, schema, input and evidence version.",
        "partial_answers": "Independent conclusions retain their own claims, applicability status and prerequisites.",
    })


def freeze(records, version, release, ollama):
    if (REPORT / "fresh_assessment_protocol.json").exists():
        raise ValueError("The assessment is already frozen")
    REPORT.mkdir(parents=True, exist_ok=True)
    write_policy_receipts()
    queries = []
    for index, (family, query, filters, predicates) in enumerate(CASES, 1):
        conclusions = []
        for predicate in predicates:
            ids = []
            if predicate:
                material, basis, unit = predicate
                ids = sorted(row["evidence_id"] for row in records.values()
                             if row["verification_status"] == "source_checked" and row["measured_value"] is not None
                             and row["material"] == material and row["dimension"] == "concentration"
                             and row["waste_category"] == "pcb_assembly" and (basis is None or row["measurement_basis"] == basis)
                             and (unit is None or row["original_unit"] == unit))
                if not ids:
                    raise ValueError(f"No catalog reference matched authored case {index}")
            conclusions.append({"predicate": predicate, "reference_ids": ids, "expected": bool(predicate)})
        queries.append({"query_id": f"P{index:02}", "family": family, "query": query, "filters": filters,
                        "conclusions": conclusions})
    jsonl(REPORT / "fresh_assessment_queries.jsonl", queries)
    reference_ids = {eid for query in queries for conclusion in query["conclusions"] for eid in conclusion["reference_ids"]}
    shared = {row["citation"]["document_id"]: {"doi": row["citation"]["doi"], "url": row["citation"]["url"]}
              for identity, row in records.items() if identity in reference_ids}
    files = ["scripts/validate_scientific_release.py", "scripts/finalize_scientific_release.py",
             "scripts/phase_6_3_3_cases.py", "scripts/run_agentic_rag.py", "scripts/deploy_rag_databases_native.ps1",
             *TESTS, *(f"src/reclaim_ai/rag/{name}.py" for name in
                        ("scientific_rag", "scientific_request", "structured_evidence", "applicability",
                         "agentic_rag", "ollama_backend", "query_planner", "evidence_package", "evidence_verification"))]
    write_json(REPORT / "fresh_assessment_protocol.json", {
        "mode": "E1", "sequential_gpu": True, "frozen_before_generation": True,
        "model_digest": ollama.digest, "template_sha256": ollama.template_sha256,
        "configuration": key(release), "evidence_fingerprint": version,
        "shared_documents": shared,
        "reference_limitations": "Same authoring session and scientific corpus, with provisional catalog predicates. "
                                 "Neither the labels nor the evidence received independent or human review.",
        "natural_acceptance": {name: True for name in CRITERIA},
        "structured_acceptance": {name: True for name in STRUCTURED_CRITERIA},
        "inputs": {name: file_sha(ROOT / name) for name in files},
        "query_sha256": file_sha(REPORT / "fresh_assessment_queries.jsonl"),
        "interface_sha256": file_sha(REPORT / "phase_7_interface.json"),
        "request_schema_sha256": file_sha(REPORT / "structured_request_schema.json"),
        "historical": {path.relative_to(ROOT).as_posix(): file_sha(path) for parent in (PARENT, *PREVIOUS)
                       for path in sorted(parent.rglob("*")) if path.is_file()},
    })
    progress(f"Frozen {len(queries)} E1 queries and independent interface acceptance criteria.")


def check_frozen():
    protocol = read_json(REPORT / "fresh_assessment_protocol.json")
    if (any(file_sha(ROOT / name) != digest for name, digest in protocol["inputs"].items())
            or any(file_sha(REPORT / name) != protocol[digest] for name, digest in (
                ("fresh_assessment_queries.jsonl", "query_sha256"), ("phase_7_interface.json", "interface_sha256"),
                ("structured_request_schema.json", "request_schema_sha256")))):
        raise ValueError("A frozen validation input changed")
    return protocol


def scope_analysis(row, historical, retrieval, references, current, records):
    presented = set(historical["presented"])
    compatible = {identity for identity in references
                  if current["decisions"].get(identity, {}).get("status") == "applicable"}
    raw_ids = {claim.get("evidence_id") for claim in historical["raw_research_only"]["claims"]}
    ranked = retrieval.get("ranked", {})
    discovered = set(ranked.get("evidence", []))
    structured = set(ranked.get("structured", []))
    if historical["failure"]:
        reason = "context_budget" if "context" in historical["failure"].lower() else "operational_generation"
    elif not references:
        reason = "reference_judgment_has_no_quantitative_record_ids"
    elif not compatible:
        bits = {current["decisions"].get(identity, {}).get("reason", "") for identity in references}
        if any("unit" in reason for reason in bits):
            reason = "unit_matching"
        elif any("aggregation" in reason or "component" in reason for reason in bits):
            reason = "entity_matching"
        elif any("request_scope" in reason or "ambigu" in reason for reason in bits):
            reason = "intent_or_sample_applicability"
        elif any("domain" in reason or "recovery_record" in reason for reason in bits):
            reason = "source_checked_domain_or_boundary_unavailable"
        elif all(records[identity]["verification_status"] not in {"source_checked", "human_reviewed",
                                                                   "independently_corroborated"} for identity in references):
            reason = "actual_knowledge_base_insufficiency"
        else:
            reason = "scientific_policy_restriction"
    elif raw_ids & compatible and not row["after"]:
        reason = "verification_or_guard_rejection"
    elif presented & compatible:
        reason = "llm_evidence_selection"
    elif (discovered | structured) & compatible:
        reason = "presented_context_filtering_or_budget"
    else:
        reason = "retrieval_or_metadata_filtering"
    return {"query_id": row["query_id"], "mode": row["mode"], "primary_observed_cause": reason,
            "archive_presented_refs": sorted(presented & references), "archive_retrieved_refs": sorted(discovered & references),
            "archive_structured_refs": sorted(structured & references),
            "compatible_references": sorted(compatible), "raw_selected_refs": sorted(raw_ids & references),
            "reference_status_counts": dict(Counter(records[identity]["verification_status"] for identity in references)),
            "scientific_rejection_reasons": sorted({current["decisions"][identity]["reason"] for identity in references})}


def replay(inventory, records, conflicts):
    start = perf_counter()
    parents = {q["query_id"]: q for q in read_jsonl(PARENT / "benchmark_queries.jsonl")}
    natural = [row for row in read_jsonl(PARENT / "end_to_end_predictions_RESEARCH_ONLY.jsonl")
               if row["partition"] == "assessment"]
    retrieval = {(row["query_id"], row["mode"]): row for row in read_jsonl(PARENT / "retrieval_predictions.jsonl")}
    earlier = {(row["query_id"], row["mode"]): row for row in
               read_json(PREVIOUS[1] / "regression_evaluation.json")["per_query"]["natural"]}
    history = []
    for index, parent in enumerate(PREVIOUS, 1):
        queries = {q["query_id"]: q for q in read_jsonl(parent / "fresh_assessment_queries.jsonl")}
        for row in read_json(parent / "fresh_assessment_results.json")["per_query"]:
            claims = row["claims"] if index == 1 else [claim["claim"] for claim in row["claims"]]
            history.append((f"6.3.{index}", queries[row["query_id"]], row["answer_status"], claims))
    output, diagnosis, timing = [], [], []
    jobs = [("6.3", parents[row["query_id"]], row["response"]["status"], row["response"]["claims"])
            for row in natural] + history
    for index, (phase, query, status, claims) in enumerate(jobs):
        begin = perf_counter()
        scopes = [scope for _, _, scope in prepare_requests(query["query"], inventory, query["filters"])]
        references = set(query.get("candidate_evidence_ids", query.get("reference_ids", []))) & records.keys()
        identities = references | {claim["evidence_id"] for claim in claims}
        subset = [records[identity] for identity in sorted(identities)]
        decisions = [scientific_decisions(scope, subset, conflicts) for scope in scopes]
        combined = {identity: next((mapping[identity] for mapping in decisions
                                    if mapping[identity]["status"] == "applicable"), decisions[0][identity])
                    for identity in identities}
        kept = enforce({"status": status, "claims": claims}, combined)["claims"]
        timing.append(perf_counter()-begin)
        before = [{"claim": claim, "reference_supported": claim["evidence_id"] in references,
                   "integrity_error": check_claim(claim, records), **combined[claim["evidence_id"]]} for claim in claims]
        expected = query.get("expected_answerability", query.get("expected"))
        mode = natural[index]["mode"] if phase == "6.3" else "E1"
        prior = earlier.get((query["query_id"], mode)) if phase == "6.3" else None
        row = {"phase": phase, "query_id": query["query_id"], "mode": mode, "expected": expected,
               "before": before, "after": [claim for claim in before if claim["claim"] in kept],
               "scopes": scopes, "decisions": combined, "estimation_eligible": False,
               "applicable_reference_ids": sorted(identity for identity in references
                                                   if combined[identity]["status"] == "applicable")}
        output.append(row)
        if prior and expected != "unsupported" and not prior["after"]:
            diagnosis.append(scope_analysis(row, natural[index], retrieval.get((row["query_id"], mode), {}),
                                            references, row, records))
        if (index+1) % 25 == 0 or index+1 == len(jobs):
            elapsed = perf_counter()-start
            progress(f"Replay {index+1}/{len(jobs)}, elapsed {elapsed:.2f}s, ETA {elapsed/(index+1)*(len(jobs)-index-1):.2f}s")
    original = [row for row in output if row["phase"] == "6.3"]
    supported = [row for row in original if row["expected"] != "unsupported"]
    unsupported = [row for row in original if row["expected"] == "unsupported"]
    before_claims = [claim for row in original for claim in row["before"]]
    after_claims = [claim for row in original for claim in row["after"]]
    report = {
        "type": "saved-output deterministic replay", "per_query": output, "synthetic": synthetic_verification(records),
        "original_scope_errors": rate(sum(not c["reference_supported"] for c in before_claims), len(before_claims)),
        "scope_errors": rate(sum(not c["reference_supported"] for c in after_claims), len(after_claims)),
        "retention": rate(sum(c["reference_supported"] for c in after_claims),
                          sum(c["reference_supported"] for c in before_claims)),
        "correct_abstention": rate(sum(not row["after"] for row in unsupported), len(unsupported)),
        "incorrect_abstention": rate(sum(not row["after"] for row in supported), len(supported)),
        "partial_reference_cases_answered": rate(sum(bool(row["after"]) for row in supported if row["expected"] == "partial"),
                                                sum(row["expected"] == "partial" for row in supported)),
        "previous_groups": {phase: {"queries": sum(row["phase"] == phase for row in output),
                                    "retained_claims": sum(len(row["after"]) for row in output if row["phase"] == phase),
                                    "scope_errors": sum(not claim["reference_supported"] for row in output
                                                        if row["phase"] == phase for claim in row["after"])}
                            for phase in ("6.3.1", "6.3.2")},
    }
    write_json(REPORT / "regression_evaluation.json", report)
    write_json(REPORT / "incorrect_abstention_analysis.json", {
        "baseline": rate(len(diagnosis), len(supported)), "after": report["incorrect_abstention"],
        "improved": report["incorrect_abstention"]["numerator"] < len(diagnosis),
        "cause_counts": dict(Counter(row["primary_observed_cause"] for row in diagnosis)), "per_query": diagnosis,
        "limits": "Attribution is based on archived candidate, presented, raw and verified outputs. "
                  "Missing retrieval and metadata filter causes cannot always be separated from these saved artifacts.",
    })
    return report, timing


def assess(engine, inventory, version, q, validator, events):
    start = perf_counter()
    events.clear()
    try:
        result = engine.run(q["query"], inventory, q["filters"], mode="E1", frozen_version=version)
    except ValueError as exc:
        return {"query_id": q["query_id"], "family": q["family"], "schema_errors": ["No package generated"],
                "operational_failures": [str(exc)], "conclusions": [], "events": list(events),
                "elapsed_seconds": perf_counter()-start}
    outcomes = []
    for index, package in enumerate(result["conclusions"]):
        reference = q["conclusions"][index]["reference_ids"] if index < len(q["conclusions"]) else []
        records = {row["evidence_id"]: row for row in package["retrieved_evidence"]}
        claims = [{"claim": claim, "reference_supported": claim["evidence_id"] in reference,
                   "citation_or_record_error": check_claim(claim, records)} for claim in package["response"]["claims"]]
        outcomes.append({"status": package["response"]["status"], "claims": claims, "eligible":
                         package["estimation_eligibility"]["eligible"], "applicability": package["applicability"],
                         "verifier_errors": package["response"]["invalid_claim_reasons"]})
    schema_errors = [error.message for error in validator.iter_errors(result)]
    return {"query_id": q["query_id"], "family": q["family"], "schema_errors": schema_errors,
            "operational_failures": result["operational_failures"], "conclusions": outcomes,
            "events": list(events), "elapsed_seconds": perf_counter()-start}


def metrics(rows, queries):
    supported, unsupported, claims = [], [], []
    for row, q in zip(rows, queries, strict=True):
        for index, expected in enumerate(q["conclusions"]):
            observed = row["conclusions"][index] if index < len(row["conclusions"]) else {"claims": []}
            (supported if expected["expected"] else unsupported).append((row, observed))
        claims.extend(claim for conclusion in row["conclusions"] for claim in conclusion["claims"])
    return {
        "out_of_scope": rate(sum(not c["reference_supported"] for c in claims), len(claims)),
        "citation_validity": rate(sum(not c["citation_or_record_error"] for c in claims), len(claims)),
        "correct_abstention": rate(sum(not c["claims"] and not r["operational_failures"] for r, c in unsupported), len(unsupported)),
        "incorrect_abstention": rate(sum(not c["claims"] for _, c in supported), len(supported)),
        "supported_answer_coverage": rate(sum(any(x["reference_supported"] for x in c["claims"]) for _, c in supported),
                                          len(supported)),
        "schema_validity": rate(sum(not row["schema_errors"] for row in rows), len(rows)),
        "partial_queries": sum(len(r["conclusions"]) > 1 and any(c["claims"] for c in r["conclusions"])
                               and not all(c["claims"] for c in r["conclusions"]) for r in rows),
        "context_failures": sum("context overflow" in row["events"] for row in rows),
    }


def structured_checks(lookup, inventory, records):
    base = {"schema_version": POLICY, "inventory_sample_id": inventory["inventory_id"], "target": "pcb",
            "aggregation": "complete_pcb", "material": "Cu", "quantity_type": "concentration",
            "measurement_basis": "whole_board", "requested_estimation_scope": "study_evidence"}
    valid_record = next(row for row in records.values() if row["material"] == "Cu"
                        and row["measurement_basis"] == "whole_board" and row["verification_status"] == "source_checked")
    samples = {
        "study_control": {**base, "original_unit": valid_record["original_unit"],
                          "applicable_evidence_ids": [valid_record["evidence_id"]]},
        "wrong_unit": {**base, "original_unit": "mg/kg"},
        "wrong_basis": {**base, "measurement_basis": "component_composition"},
        "wrong_aggregation": {**base, "aggregation": "pooled_pcbs"},
        "unverified_sample": {**base, "quantity_type": "absolute_material_mass", "requested_estimation_scope": "sample_estimation",
                              "applicable_evidence_ids": [valid_record["evidence_id"]]},
        "reported_mass": {**base, "quantity_type": "absolute_material_mass", "requested_estimation_scope": "sample_estimation",
                          "measured_sample_mass": 50, "sample_mass_unit": "g"},
        "unknown_aggregation": {**base, "aggregation": "unknown", "target": "unknown"},
    }
    invalid = {"wrong_inventory": {**base, "inventory_sample_id": "synthetic-other"},
               "negative_mass": {**base, "measured_sample_mass": -1, "sample_mass_unit": "g"},
               "invalid_entity_pair": {**base, "target": "component"},
               "mass_without_unit": {**base, "measured_sample_mass": 5}}
    validator = Draft202012Validator(read_json(REPORT / "phase_7_interface.json"))
    legacy_validator = Draft202012Validator(read_json(PARENT / "phase_7_interface.json"))
    results = {name: evaluate_structured(data, inventory, lookup) for name, data in samples.items()}
    from jsonschema import ValidationError
    errors = {}
    for name, data in invalid.items():
        try:
            evaluate_structured(data, inventory, lookup)
        except (ValueError, ValidationError) as exc:
            errors[name] = exc.message if isinstance(exc, ValidationError) else str(exc)
    checks = {
        "validated_requests": len(errors) == len(invalid) and results["unknown_aggregation"]["outcome"] == "ambiguous_request",
        "schema_valid": all(validator.is_valid(result) and legacy_validator.is_valid(
            {**{name: value for name, value in result["package"].items() if name != "applicability"},
             "schema_version": 1}) for result in results.values()),
        "valid_control": (results["study_control"]["outcome"] == "evidence_available"
                          and [c["evidence_id"] for c in results["study_control"]["package"]["response"]["claims"]]
                          == [valid_record["evidence_id"]]),
        "unit_basis_entity": all(results[name]["outcome"] == "incompatible_evidence"
                                 for name in ("wrong_unit", "wrong_basis", "wrong_aggregation")),
        "sample_prerequisites": all(results[name]["outcome"] == "missing_required_measurement" and expected in
                                    results[name]["package"]["missing_information"]
                                    for name, expected in (("unverified_sample", "measured_sample_mass"),
                                                           ("reported_mass", "verified_sample_mass"))),
        "no_eligibility": all(not result["package"]["estimation_eligibility"]["eligible"]
                              for result in results.values()),
    }
    write_json(REPORT / "structured_interface_validation.json", {
        "synthetic_input_fixtures": samples, "invalid_fixtures": invalid, "validation_errors": errors,
        "real_catalog_records_used_as_read_only_evidence": True, "per_fixture": results, "checks": checks,
    })


def run_assessment(lookup, vectors, inventory, version, release, ollama):
    events = []

    def log(event):
        events.append(event)
        progress(event)

    settings = release["settings"]
    cache = StageCache(CACHE / "stages.sqlite3", settings["cache_entries"], log)
    hybrid = HybridRetrieval(lookup, vectors, settings, cache, log)
    engine = ScientificRAG(hybrid, ollama, settings, cache, log)
    validator = Draft202012Validator(read_json(REPORT / "phase_7_interface.json"))
    queries = list(read_jsonl(REPORT / "fresh_assessment_queries.jsonl"))
    old_queries = list(read_jsonl(PREVIOUS[1] / "fresh_assessment_queries.jsonl"))
    old = next(q for q in old_queries if q["query_id"] == "N02")
    target = {**old, "conclusions": [{"expected": True, "reference_ids": old["reference_ids"]}]}
    receipt = REPORT / "fresh_assessment_results.json"
    if receipt.exists() and (REPORT / "performance_metrics.json").exists() and read_json(receipt)["status"] == "complete":
        raise ValueError("The frozen assessment is complete; preserve its observed metrics")
    rows = read_json(receipt)["per_query"] if receipt.exists() else []
    if [row["query_id"] for row in rows] != [q["query_id"] for q in queries[:len(rows)]]:
        raise ValueError("Resume receipt does not match the frozen query prefix")
    ollama.unload()
    pending = queries[len(rows):]
    # Include independent clauses in the query-embedding batch so DeepSeek and BGE remain sequential.
    from reclaim_ai.rag.scientific_request import clauses
    embeddings = prewarm(hybrid, [clause for q in pending for clause in clauses(q["query"])], version, log)
    context_path = REPORT / "context_budget_validation.json"
    if not context_path.exists():
        legacy = []
        ApplicableRAG(hybrid, None, settings, cache, log).run(
            old["query"], inventory, old["filters"], mode="E1", frozen_version=version,
            retrieval_only=True, audit=legacy.append)
        legacy_context = legacy[0]["context"]
        before_policy = {name: value for name, value in legacy_context.items() if name != "applicability_policy"}
        regenerated = assess(engine, inventory, version, target, validator, events)
        write_json(context_path, {"old_failure": "Ollama input exceeds the configured context budget",
                                  "root_cause": "Legacy context assembly filled the byte budget before adding applicability metadata.",
                                  "legacy_reproduced_input_bytes": len(canonical(legacy_context).encode("ascii")),
                                  "legacy_input_bytes_without_policy": len(canonical(before_policy).encode("ascii")),
                                  "model_context_limit": ollama.model_context_limit,
                                  "template_sha256": ollama.template_sha256, "template_bytes": ollama.template_bytes,
                                  "settings": {name: settings["ollama"][name] for name in
                                               ("context_tokens", "context_bytes", "generation_tokens")},
                                  "exact_accounting": "Local endpoint reports prompt_eval_count after generation. "
                                                      "Preflight uses conservative UTF-8 byte fallback and reserves.",
                                  "targeted_regenerated_regression": regenerated})
    start = perf_counter()
    all_events = Counter(e for row in rows for e in row["events"])
    for index, q in enumerate(pending, len(rows)+1):
        row = assess(engine, inventory, version, q, validator, events)
        rows.append(row)
        all_events.update(row["events"])
        elapsed = perf_counter()-start
        processed = index-len(queries)+len(pending)
        hits = sum(count for event, count in all_events.items() if event.endswith(" cache hit"))
        misses = sum(count for event, count in all_events.items() if event.endswith(" cache miss"))
        progress(f"Fresh E1 {index}/{len(queries)}, deterministic {all_events['deterministic interpretation']}, "
                 f"assisted {all_events['LLM-assisted interpretation']}, overflows {all_events['context overflow']}, "
                 f"cache hits {hits}, misses {misses}, elapsed {elapsed:.2f}s, ETA {elapsed/processed*(len(queries)-index):.2f}s")
        write_json(receipt, {"status": "running", "per_query": rows})
    write_json(receipt, {"status": "complete", "per_query": rows, **metrics(rows, queries)})
    return rows, embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "replay", "run", "finalize"))
    args = parser.parse_args()
    if args.stage == "finalize":
        from finalize_scientific_release import finalize
        return finalize()
    started = perf_counter()
    REPORT.mkdir(parents=True, exist_ok=True)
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
            raise ValueError("The archived evidence snapshot changed")
        records = {row["evidence_id"]: row for row in attach_citations(lookup, store.scan_evidence(), {})}
        if args.stage == "replay":
            return replay(inventory, records, find_conflicts(lookup, list(records.values())))
        ollama = Ollama(release["settings"]["ollama"], progress)
        if args.stage == "freeze":
            return freeze(records, version, release, ollama)
        protocol = check_frozen()
        if (version, key(release), ollama.digest, ollama.template_sha256) != (
                protocol["evidence_fingerprint"], protocol["configuration"], protocol["model_digest"], protocol["template_sha256"]):
            raise ValueError("Frozen corpus, configuration, model or template changed")
        _, replay_times = replay(inventory, records, find_conflicts(lookup, list(records.values())))
        structured_checks(lookup, inventory, records)
        with closing(sqlite3.connect(CACHE / "model_lock.sqlite3", timeout=30)) as lock:
            lock.execute("BEGIN EXCLUSIVE")
            with VectorStore(state / settings["directory"], settings, lookup.index_metadata()["dense_dimension"],
                             create=False) as vectors:
                rows, embeddings = run_assessment(lookup, vectors, inventory, version, release, ollama)
        if version != evidence_version(lookup):
            raise ValueError("Evidence changed during assessment")
    all_events = [event for row in rows for event in row["events"]]
    timings = {}
    for name in ("deterministic_interpretation", "LLM_interpretation", "context_preparation",
                 "applicability", "applicability_post", "verification", "generation", "retrieval", "dense", "embedding"):
        values = [float(event.split()[-1]) for event in all_events if event.startswith(f"timing {name} ")]
        timings[name] = {"count": len(values), "median_ms": median(values)*1000 if values else None,
                         "max_ms": max(values)*1000 if values else None}
    write_json(REPORT / "performance_metrics.json", {
        "elapsed_seconds": perf_counter()-started, "fresh_query_total_seconds": sum(r["elapsed_seconds"] for r in rows),
        "replay_median_ms": median(replay_times)*1000, "timings": timings, "query_embeddings": embeddings,
        "cache_events": dict(Counter(e for e in all_events if e.endswith((" cache hit", " cache miss")))),
        "schema_repair_attempts": all_events.count("schema repair attempt"), "context_overflows": all_events.count("context overflow"),
        "interpretation_assisted_queries": sum("LLM-assisted interpretation" in r["events"] for r in rows),
        "deterministic_conclusions": all_events.count("deterministic interpretation"),
        "ollama_gpu_resident_bytes": sorted({int(m[1]) for event in all_events
                                             if (m := re.search(r"VRAM bytes (\d+)", event))}),
    })


if __name__ == "__main__":
    main()

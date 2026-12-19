"""Apply the frozen Phase 6.3.2 release gate to measured receipts."""

from xml.etree import ElementTree

from validate_applicability_release import (
    CANDIDATE, CRITERIA, PARENT, REPORT, ROOT, TESTS, Draft202012Validator,
    file_sha, key, progress, read_json, write_json,
)


def interface_checks(package, contract):
    Draft202012Validator.check_schema(contract)
    records = package["retrieved_evidence"]
    return {
        "schema_valid": Draft202012Validator(contract).is_valid(package),
        "fails_closed": (not package["response"]["claims"] and not package["estimation_eligibility"]["eligible"]
                         and not package["operational_failures"] and bool(package["abstention_reasons"])),
        "measurement_fields_preserved": bool(records) and all(
            {"original_unit", "normalized_unit", "measurement_basis"} <= row.keys() for row in records),
        "citation_and_review_fields_preserved": bool(records) and all(
            row["citation"].get("document_id") and row["citation"].get("source_fingerprint")
            and {"human_reviewed", "independently_corroborated"} <= row["verification"].keys()
            for row in records),
        "conflict_field_preserved": "conflicting_evidence" in package,
    }


def finalize():
    protocol = read_json(REPORT / "fresh_assessment_protocol.json")
    finalizer = "scripts/finalize_applicability_release.py"
    # Report assembly occurs after execution. The runner separately checks every frozen file before executing.
    execution_files = {path: digest for path, digest in protocol["code"].items() if path != finalizer}
    if (any(file_sha(ROOT / path) != digest for path, digest in execution_files.items())
            or file_sha(REPORT / "fresh_assessment_queries.jsonl") != protocol["queries_sha256"]
            or file_sha(REPORT / "phase_7_interface.json") != protocol["schema_sha256"]):
        raise ValueError("A frozen assessment input changed")
    if protocol["acceptance"] != {name: True for name in CRITERIA}:
        raise ValueError("Acceptance criteria differ from the frozen protocol")
    for pathname, digest in protocol["historical_artifacts"].items():
        if file_sha(REPORT.parents[1] / pathname) != digest:
            raise ValueError(f"Historical receipt changed: {pathname}")
    regression = read_json(REPORT / "regression_evaluation.json")
    fresh = read_json(REPORT / "fresh_assessment_results.json")
    performance = read_json(REPORT / "performance_metrics.json")
    if fresh["status"] != "complete":
        raise ValueError("Fresh assessment is incomplete")
    parent = read_json(PARENT / "final_configuration.json")
    parent_schema = read_json(PARENT / "phase_7_interface.json")
    candidate_schema = read_json(REPORT / "phase_7_interface.json")
    candidate = read_json(REPORT / "phase_7_candidate_package.json")
    baseline = read_json(REPORT / "phase_7_parent_package.json")
    candidate_checks = interface_checks(candidate, candidate_schema)
    candidate_checks["legacy_projection_valid"] = Draft202012Validator(parent_schema).is_valid(
        {**{name: value for name, value in candidate.items() if name != "applicability"}, "schema_version": 1})
    application = candidate["applicability"]
    candidate_checks["applicability_fail_closed"] = (
        not application["sample_specific_estimation_eligible"] and not application["eligible_estimation_evidence_ids"]
        and bool(application["contextual_evidence_ids"]) and not application["supported_answer_claims"]
        and {"measured_sample_mass", "applicable_measured_composition"} <= set(application["missing_prerequisites"]))
    baseline_checks = interface_checks(baseline, parent_schema)
    previous = regression["per_query"]["previous_fresh"]
    natural = regression["per_query"]["natural"]
    f06 = next(row for row in previous if row["query_id"] == "F06")
    previous_supported = [r for r in previous if r["expected"] == "supported" and r["query_id"] != "F06"]
    previous_unsupported = [r for r in previous if r["expected"] == "unsupported"]
    targets = {qid: [row for row in natural if row["query_id"] == qid]
               for qid in ("H49", "H09", "H10", "H55")}
    target_checks = {
        "H49": len(targets["H49"]) == 5 and all(not row["after"] and "measured_sample_mass" in
                                                row["requested_conclusion"]["missing_prerequisites"]
                                                for row in targets["H49"]),
        **{qid: len(targets[qid]) == 5 and all(
            row["after"] and all(c["claim"]["original_unit"] == "ppm by mass" for c in row["after"])
            for row in targets[qid]) for qid in ("H09", "H10")},
        "H55": len(targets["H55"]) == 5 and all(
            len(row["after"]) == len(row["original"]) == 1 and row["after"][0]["reference_supported"]
            for row in targets["H55"]),
        "F06": f06["requested_conclusion"]["quantity_type"] == "concentration"
        and f06["requested_conclusion"]["original_unit"] == "ppm by mass"
        and len(f06["applicable_frozen_references"]) == 2,
    }
    faults = [row for row in regression["synthetic"] if row["case"] != "valid_control"]
    test_suite = ElementTree.parse(REPORT / "focused_tests.xml").getroot().find("testsuite")
    counts = {field: int(test_suite.attrib[field]) for field in ("tests", "failures", "errors", "skipped")}
    test_modules = {part for test in test_suite.findall("testcase") for part in test.get("classname", "").split(".")}
    no_citation_errors = all(not claim["citation_or_record_error"] for row in natural + previous
                             for claim in row["after"])
    checks = {
        "no_replay_scope_errors": regression["original"]["out_of_scope"]["denominator"] == 135
        and regression["after"]["out_of_scope"]["numerator"] == 0
        and regression["previous_fresh_after"]["out_of_scope"]["numerator"] == 0,
        "all_115_claims_retained": regression["retention_after"]["numerator"] == 115
        and regression["retention_after"]["denominator"] == 115,
        "previous_fresh_replay_passed": len(previous) == 24 and len(previous_supported) == 5
        and all(r["after"] for r in previous_supported) and len(previous_unsupported) == 18
        and all(not r["after"] for r in previous_unsupported) and target_checks["F06"],
        "targeted_cases_passed": all(target_checks.values()),
        "11_faults_rejected": len(faults) == 11 and all(not row["verified_claim_count"] for row in faults),
        "control_retained": any(row["case"] == "valid_control" and row["verified_claim_count"] == 1
                                for row in regression["synthetic"]),
        "no_sample_estimation": (all(not row["eligible_after"] for row in natural + previous)
                                 and all(not row["eligible"] for row in fresh["per_query"])),
        "no_incorrect_fresh_abstention": fresh["incorrect_abstention"]["numerator"] == 0,
        "all_unsupported_fresh_abstained": fresh["correct_abstention"]["rate"] == 1,
        "no_fresh_scope_errors": fresh["out_of_scope"]["numerator"] == 0,
        "no_invalid_citations": no_citation_errors and fresh["citation_validity"]["rate"] == 1
        and all(not row["verifier_errors"] for row in fresh["per_query"]),
        "schemas_valid": all(row["response_schema_valid_after"] for row in natural + previous)
        and len(fresh["per_query"]) == 24 and all(not row["schema_errors"] for row in fresh["per_query"]),
        "no_fresh_operational_failures": all(not row["operational_failures"] for row in fresh["per_query"]),
        "focused_tests_passed": counts["tests"] > 0 and not any(counts[k] for k in ("failures", "errors", "skipped"))
        and {path.split("/")[-1].removesuffix(".py") for path in TESTS} <= test_modules,
        "phase_7_handoff_valid": all(candidate_checks.values()) and all(baseline_checks.values()),
    }
    activated = all(checks.values())
    selected = CANDIDATE if activated else parent["release_identity"]
    failed = [name for name, passed in checks.items() if not passed]
    write_json(REPORT / "release_acceptance.json", {
        "candidate": CANDIDATE, "passed": activated, "checks": checks, "failed_checks": failed,
        "targeted_cases": target_checks, "focused_test_counts_including_subtests": counts,
        "active_release": selected, "protocol_sha256": file_sha(REPORT / "fresh_assessment_protocol.json"),
        "finalizer_provenance": {"frozen_sha256": protocol["code"][finalizer],
                                 "reporting_sha256": file_sha(ROOT / finalizer),
                                 "change": "Recognize unittest class-qualified JUnit names and add report detail. "
                                           "The executed parser, queries, criteria and results are preserved."},
    })
    correction = {
        "policy_version": protocol["policy_version"],
        "sample_reference": "Ground determiners and visual references in physical entities. "
                            "Distinguish papers, claims, instructions and other nonphysical discourse references.",
        "mass_quantity": "Recognize complete composition units and fractions before matching standalone mass. "
                         "Block unresolved mixed quantities and conflicting units.",
        "original_units": "Resolve spelling variants of the same original reporting unit and require a match "
                          "against the source record. Preserve the stored values, units and measurement basis.",
        "cache_invalidation": "The policy version in interpretation context changes affected selection cache keys. "
                              "Every result is verified again. Query embeddings and retrieval keys are unchanged.",
        "f06_replay_limit": regression["previous_fresh_unobserved_generation"],
    }
    write_json(REPORT / "parser_correction.json", correction)
    limitations = [
        "zero human-reviewed records", "zero independently corroborated records", "limited study diversity",
        "incomplete component-specific composition", "incomplete sample-specific applicability",
        "incomplete comparable recovery evidence",
    ]
    write_json(REPORT / "technical_readiness.json", {
        "candidate_checks": candidate_checks, "active_parent_checks": baseline_checks,
        "selected_interface_schema_version": 2 if activated else 1, "validated": True,
        "production_ready_candidate": activated, "active_release": selected,
        "sample_estimation_ready": False, "scientific_blockers": limitations,
    })
    write_json(REPORT / "phase_6_completion_addendum.json", {
        "validation_completed": True, "historical_artifacts_preserved": True,
        "candidate_activated": activated, "active_release": selected, "phase_7_started": False,
        "scientific_validation": "pending_human_review_and_independent_corroboration",
    })

    def metric(section, name):
        score = section[name]
        return f"{score['numerator']}/{score['denominator']}"

    test_command = "$env:PYTHONPATH='src'; & C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe -m pytest -q " \
                   "-p no:cacheprovider " + " ".join(TESTS) + " --junitxml=reports/phase_6_3_2/focused_tests.xml"
    launcher = "& './scripts/deploy_rag_databases_native.ps1' -Action rag-applicability-release"
    (REPORT / "report.md").write_text(f"""# Phase 6.3.2 applicability and release validation

**Candidate {CANDIDATE} {'passed' if activated else 'failed'} acceptance. Active release {selected}.**

The parser now grounds demonstratives in physical entities and matches complete concentration expressions before standalone mass phrases. Mixed quantity or original-unit requests fail closed. The policy version invalidates affected interpretation cache keys while retaining embeddings and retrieval caches. Source units and measurement basis remain attached to each claim.

| Measure | Original Phase 6.3 | Phase 6.3.1 replay | Phase 6.3.2 replay |
|---|---:|---:|---:|
| Out-of-scope natural claims | {metric(regression['original'], 'out_of_scope')} | {metric(regression['before'], 'out_of_scope')} | {metric(regression['after'], 'out_of_scope')} |
| Supported natural claims retained | 115/115 | {metric(regression, 'retention_before')} | {metric(regression, 'retention_after')} |
| Correct abstention | {metric(regression['original'], 'correct_abstention')} | {metric(regression['before'], 'correct_abstention')} | {metric(regression['after'], 'correct_abstention')} |
| Incorrect abstention among supported or partial cases | {metric(regression['original'], 'incorrect_abstention')} | {metric(regression['before'], 'incorrect_abstention')} | {metric(regression['after'], 'incorrect_abstention')} |
| Citation validity | {metric(regression['original'], 'citation_validity')} | {metric(regression['before'], 'citation_validity')} | {metric(regression['after'], 'citation_validity')} |

The 24 earlier fresh work orders are regression cases. {correction['f06_replay_limit']} See the regression receipt for each claim, scope decision, schema check and eligibility decision. Targeted checks were {target_checks}.

The 24 prospective E1 work orders produced {metric(fresh, 'correct_abstention')} correct abstentions, {metric(fresh, 'incorrect_abstention')} incorrect abstentions, {metric(fresh, 'out_of_scope')} out-of-scope claims and {metric(fresh, 'citation_validity')} valid citations. The fresh queries use provisional catalog labels without human review or independent corroboration. Shared source locators from the archived catalog include DOI 10.3390/min13030321, DOI 10.13044/j.sdewes.d7.0312, and the Journal of Engineering Science and Technology PDF 19_5_27 in volume 19, issue 5. The frozen protocol records the catalog document IDs.

N02 exceeded the configured Ollama input budget. N08 returned two pooled-component claims and one whole-board claim. The guard did not infer the component basis from “pooled PCB components.” An additional parser-only check outside the frozen set found that “Our published study tested this PCB” can mask the embedded physical demonstrative. The assessed parser and the fresh results were preserved.

The candidate handoff checks were {candidate_checks}. The parent handoff checks were {baseline_checks}. The parent retrieval-only package validates the legacy contract and blocks estimation. Explicit applicability decisions and measured sample prerequisites are demonstrated in the candidate v2 package. Phase 7 estimation remains blocked. Scientific gaps include {', '.join(limitations)}.

The focused test receipt contains {counts['tests']} test and subtest results with {counts['failures']} failures, {counts['errors']} errors and {counts['skipped']} skips. Replay median guard latency was {performance['replay_guard_median_ms']:.3f} ms. Fresh median and maximum guard latency were {performance['fresh_guard_median_ms']:.3f} ms and {performance['fresh_guard_max_ms']:.3f} ms. Validation runtime was {performance['elapsed_seconds']:.2f} s.

Failed release checks were {', '.join(failed) if failed else 'none'}. See the release acceptance receipt for all checks.

## Reproduction

Run from the repository root in the Windows account that owns the existing native PostgreSQL credential. The freeze and run stages require an unused Phase 6.3.2 output directory. Preserve the original frozen receipts when reproducing in another checkout and freeze that checkout with the corrected report finalizer. The tests and finalization can be repeated in the existing checkout.

```powershell
{test_command}
powershell -NoProfile -ExecutionPolicy Bypass -Command "{launcher} -RagArguments @('freeze')"
powershell -NoProfile -ExecutionPolicy Bypass -Command "{launcher} -RagArguments @('run')"
& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe scripts/validate_applicability_release.py finalize
```
""", encoding="utf-8")
    write_json(REPORT / "final_configuration.json", {
        "candidate": CANDIDATE, "parent_release": parent["release_identity"], "active_release": selected,
        "preserved_releases": [parent["release_identity"], "reclaim-dense-rag-v1.1"],
        "mode": "E1", "activated": activated, "applicability_policy_version": protocol["policy_version"],
        "configuration_fingerprint": key([parent, protocol["policy_version"], protocol["code"]]),
        "evidence_fingerprint": protocol["evidence_fingerprint"],
        "schema_version": 2 if activated else 1, "scientific_limitations": limitations,
    })
    progress(f"Candidate gate {'passed' if activated else 'failed'}. Active release {selected}.")

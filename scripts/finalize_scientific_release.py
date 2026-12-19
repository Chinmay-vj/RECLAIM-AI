"""Resolve independent natural-language and structured-interface acceptance gates."""

from xml.etree import ElementTree

from validate_scientific_release import (
    CANDIDATE, CRITERIA, GUARD, PARENT, POLICY, REPORT, ROOT, STRUCTURED_CRITERIA, TESTS,
    check_frozen, file_sha, key, progress, read_json, write_json,
)


def finalize():
    protocol = check_frozen()
    for name, digest in protocol["historical"].items():
        if file_sha(ROOT / name) != digest:
            raise ValueError(f"Historical artifact changed: {name}")
    if (protocol["natural_acceptance"] != {name: True for name in CRITERIA}
            or protocol["structured_acceptance"] != {name: True for name in STRUCTURED_CRITERIA}):
        raise ValueError("Acceptance criteria differ from the frozen protocol")
    regression = read_json(REPORT / "regression_evaluation.json")
    context = read_json(REPORT / "context_budget_validation.json")
    fresh = read_json(REPORT / "fresh_assessment_results.json")
    interface = read_json(REPORT / "structured_interface_validation.json")
    analysis = read_json(REPORT / "incorrect_abstention_analysis.json")
    performance = read_json(REPORT / "performance_metrics.json")
    if fresh["status"] != "complete":
        raise ValueError("Fresh assessment is incomplete")
    suite = ElementTree.parse(REPORT / "focused_tests.xml").getroot().find("testsuite")
    test_counts = {field: int(suite.attrib[field]) for field in ("tests", "failures", "errors", "skipped")}
    modules = {part for test in suite.findall("testcase") for part in test.get("classname", "").split(".")}
    focused = (test_counts["tests"] > 0 and not any(test_counts[k] for k in ("failures", "errors", "skipped"))
               and {name.split("/")[-1].removesuffix(".py") for name in TESTS} <= modules)
    structured_tests = [test for test in suite.findall("testcase")
                        if test.get("name", "").startswith("test_structured_interface_synthetic_control")]
    structured_focused = bool(structured_tests) and all(
        test.find(tag) is None for test in structured_tests for tag in ("failure", "error", "skipped"))
    structured_checks = {**interface["checks"], "synthetic_contract_tests_passed": structured_focused}
    structured_passed = all(structured_checks[name] for name in STRUCTURED_CRITERIA)
    all_rows = regression["per_query"]
    n08 = next(row for row in all_rows if row["query_id"] == "N08")
    f06 = next(row for row in all_rows if row["query_id"] == "F06")
    n02 = context["targeted_regenerated_regression"]
    n02_claims = [claim for conclusion in n02["conclusions"] for claim in conclusion["claims"]]
    targeted = {
        "H49": all(not row["after"] and any("measured_sample_mass" in r["missing_prerequisites"] for r in row["scopes"])
                   for row in all_rows if row["query_id"] == "H49"),
        "H09_H10": all(row["after"] and all(c["claim"]["original_unit"] == "ppm by mass" for c in row["after"])
                       for row in all_rows if row["query_id"] in {"H09", "H10"}),
        "H55": sum(len(row["after"]) for row in all_rows if row["query_id"] == "H55") == 5,
        "F06_frozen_reference_only": len(f06["applicable_reference_ids"]) == 2,
        "N02_targeted_regeneration": bool(n02_claims) and all(c["reference_supported"] for c in n02_claims)
        and not n02["operational_failures"] and not n02["schema_errors"],
        "N08_saved_replay": len(n08["before"]) == 3 and len(n08["after"]) == 2
        and all(c["claim"]["measurement_basis"] == "component_composition" for c in n08["after"]),
        "multi_entity": all(r["conclusions"] and all(not c["claims"] for c in r["conclusions"])
                           and any(e["kind"] == "physical" for c in r["conclusions"] for e in
                                   c["applicability"]["requested_conclusion"]["referenced_entities"])
                           for r in fresh["per_query"] if r["family"] == "embedded_sample")
        and fresh["partial_queries"] == 2,
    }
    faults = [row for row in regression["synthetic"] if row["case"] != "valid_control"]
    outcomes = [conclusion for row in fresh["per_query"] for conclusion in row["conclusions"]]
    checks = {
        "regression_scope": regression["scope_errors"]["numerator"] == 0
        and regression["original_scope_errors"]["denominator"] == 135
        and all(c["reference_supported"] for row in all_rows for c in row["after"]),
        "retention": regression["retention"]["denominator"] == regression["retention"]["numerator"] == 115,
        "faults_and_control": len(faults) == 11 and all(not row["verified_claim_count"] for row in faults)
        and any(row["case"] == "valid_control" and row["verified_claim_count"] == 1 for row in regression["synthetic"]),
        "targeted_cases": all(targeted.values()),
        "citations": fresh["citation_validity"]["rate"] == 1
        and all(not c["integrity_error"] for row in all_rows for c in row["after"])
        and not any(c["verifier_errors"] for c in outcomes) and not any(c["citation_or_record_error"] for c in n02_claims),
        "eligibility": not any(c["eligible"] for c in outcomes + n02["conclusions"])
        and not any(row["estimation_eligible"] for row in all_rows),
        "fresh_scope": fresh["out_of_scope"]["numerator"] == 0,
        "fresh_abstention": fresh["incorrect_abstention"]["numerator"] == 0
        and fresh["correct_abstention"]["rate"] == 1,
        "schemas": fresh["schema_validity"]["rate"] == 1 and len(fresh["per_query"]) == 32,
        "operational": not any(row["operational_failures"] for row in fresh["per_query"]),
        "focused_tests": focused,
    }
    natural_passed = all(checks[name] for name in CRITERIA)
    parent = read_json(PARENT / "final_configuration.json")
    active = CANDIDATE if natural_passed else parent["release_identity"]
    readiness = {
        "natural_release_accepted": natural_passed, "structured_interface_accepted": structured_passed,
        "phase_7_engineering": "structured_requests_only" if structured_passed else "blocked",
        "phase_7_started": False, "sample_estimation_ready": False, "independent_validation": False,
        "active_release": active, "structured_contract": POLICY if structured_passed else None,
        "scientific_blockers": ["zero human-reviewed or independently corroborated records", "limited study diversity",
                                "incomplete component and sample-specific composition", "limited comparable recovery evidence",
                                "incomplete economic and environmental evidence"],
    }
    write_json(REPORT / "release_acceptance.json", {
        "candidate": CANDIDATE, "active_release": active, "natural_passed": natural_passed, "natural_checks": checks,
        "targeted_checks": targeted, "structured_passed": structured_passed, "structured_checks": structured_checks,
        "focused_counts_including_subtests": test_counts, "protocol_sha256": file_sha(REPORT / "fresh_assessment_protocol.json"),
    })
    write_json(REPORT / "technical_readiness.json", readiness)
    write_json(REPORT / "phase_6_completion_addendum.json", {
        **readiness, "historical_artifacts_preserved": True, "dedicated_rag_validation_finished": True,
    })

    def show(section, key_name):
        value = section[key_name]
        return f"{value['numerator']}/{value['denominator']}"

    command = "$env:PYTHONPATH='src'; & C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe -m pytest -q -p no:cacheprovider "
    command += " ".join(TESTS) + " --junitxml=reports/phase_6_3_3/focused_tests.xml"
    launcher = "& './scripts/deploy_rag_databases_native.ps1' -Action rag-scientific-release"
    timings = performance["timings"]
    failed = [name for name, passed in checks.items() if not passed]
    fresh_exceptions = [row["query_id"] for row in fresh["per_query"] if row["operational_failures"]
                        or any(not claim["reference_supported"] for c in row["conclusions"] for claim in c["claims"])]
    (REPORT / "report.md").write_text(f"""# Phase 6.3.3 scientific request and evidence release validation

The natural-language candidate {CANDIDATE} {'passed' if natural_passed else 'failed'}. Active release is {active}. The structured interface {'passed' if structured_passed else 'failed'} its independent gate. Phase 7 engineering readiness is {readiness['phase_7_engineering']}. Sample estimation remains blocked.

The versioned request contract records spans, entity roles, aggregation, units, basis, ambiguity and missing measurements. Compound requests receive independent packages. Deterministic facts take priority. An unresolved scope may receive one schema-constrained study proposal and at most one schema repair. A verbatim study anchor is required to accept the proposal. No model supplies sample measurements or eligibility.

N02 previously exceeded the byte cap when applicability metadata was added to an already assembled prompt. The candidate budgets the final context and schema with template overhead and output reservation. It uses conservative preflight estimates because the local API reports token counts after generation. Whole evidence records with units, basis, citation and uncertainty are retained. Redundant free-text excerpts are excluded. Targeted N02 regeneration check was {targeted['N02_targeted_regeneration']}.

N08 previously admitted a whole-board result because pooled PCB components did not establish a required basis. The candidate requires compatible aggregation and basis. Saved N08 replay check was {targeted['N08_saved_replay']}. Overlapping entity anchors preserve physical targets nested in study references. Compound and embedded-reference checks were {targeted['multi_entity']}.

| Measure | Saved-output replay | New E1 |
|---|---:|---:|
| Out-of-scope claims | {show(regression, 'scope_errors')} | {show(fresh, 'out_of_scope')} |
| Retained originally supported claims | {show(regression, 'retention')} | |
| Correct abstention | {show(regression, 'correct_abstention')} | {show(fresh, 'correct_abstention')} |
| Incorrect abstention | {show(regression, 'incorrect_abstention')} | {show(fresh, 'incorrect_abstention')} |
| Supported answer coverage | | {show(fresh, 'supported_answer_coverage')} |
| Citation validity | See claim decisions | {show(fresh, 'citation_validity')} |
| Package schema validity | See targeted checks | {show(fresh, 'schema_validity')} |

The historical incorrect-abstention baseline was {show(analysis, 'baseline')}. Replay improved that baseline: {analysis['improved']}. Archived failure groups were {analysis['cause_counts']}. These attributions use available retrieval, presentation, model and verifier receipts. They do not establish causes that the archive cannot distinguish. The new assessment includes {fresh['partial_queries']} queries with partial answers across conclusions. Fresh operational or scope exceptions were {fresh_exceptions}. The frozen references use a shared scientific corpus and provisional catalog judgments without human review or independent corroboration.

Natural-language checks that failed were {failed}. Structured checks were {structured_checks}. Structured control inputs are explicitly synthetic and use read-only catalog evidence. User-supplied evidence IDs or a reported sample mass do not establish eligibility.

The validation took {performance['elapsed_seconds']:.2f} seconds. The fresh query loop measured {performance['fresh_query_total_seconds']:.2f} seconds of query work. The focused suite produced {test_counts['tests']} test and subtest receipts with {test_counts['failures']} failures and {test_counts['errors']} errors. Timing in milliseconds for interpretation, budget preparation, retrieval, generation and verification is in the performance receipt. Ollama GPU residency was {performance['ollama_gpu_resident_bytes']} bytes. The only embedding work was new query embeddings, with cached queries and archived retrieval reused as available.

Remaining scientific blockers include {', '.join(readiness['scientific_blockers'])}. No scientific material estimation or independent accuracy validation was performed.

## Reproduction

Use the repository root and the Windows account that owns the native credential. Freeze in a clean Phase 6.3.3 output directory. Keep the historical reports available. The run stage resumes from a saved prefix and reuses completed work orders.

```powershell
{command}
powershell -NoProfile -ExecutionPolicy Bypass -Command "{launcher} -RagArguments @('freeze')"
powershell -NoProfile -ExecutionPolicy Bypass -Command "{launcher} -RagArguments @('run')"
& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe scripts/validate_scientific_release.py finalize
```
""", encoding="utf-8")
    write_json(REPORT / "final_configuration.json", {
        "candidate": CANDIDATE, "active_release": active, "activated": natural_passed, "mode": "E1",
        "preserved_releases": [parent["release_identity"], "reclaim-dense-rag-v1.1", "reclaim-dense-rag-v1.2"],
        "interpretation_policy": POLICY, "guard_policy": GUARD, "structured_contract_accepted": structured_passed,
        "configuration_fingerprint": key([parent, protocol["configuration"], protocol["inputs"]]),
        "evidence_fingerprint": protocol["evidence_fingerprint"], "model_digest": protocol["model_digest"],
    })
    progress(f"Natural language {'accepted' if natural_passed else 'rejected'}; structured "
             f"{'accepted' if structured_passed else 'rejected'}; active release {active}.")

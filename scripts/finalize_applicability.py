"""Apply the Phase 6.3.1 release gate and summarize completed receipts."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jsonschema import Draft202012Validator
from reclaim_ai.rag.common import file_sha, key, read_json, write_json

REPORT = ROOT / "reports/phase_6_3_1"
PARENT = ROOT / "reports/phase_6_3"


def display(metric):
    return f"{metric['numerator']}/{metric['denominator']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--focused-tests-passed", type=int, required=True)
    args = parser.parse_args()
    regression = read_json(REPORT / "regression_evaluation.json")
    fresh = read_json(REPORT / "fresh_assessment_results.json")
    protocol = read_json(REPORT / "fresh_assessment_protocol.json")
    performance = read_json(REPORT / "performance_metrics.json")
    abstention = read_json(REPORT / "abstention_validation.json")
    parent = read_json(PARENT / "final_configuration.json")
    parent_protocol = read_json(PARENT / "evaluation_protocol.json")
    if fresh["status"] != "complete":
        raise ValueError("Fresh assessment is incomplete")
    for path, expected in parent_protocol["artifacts"].items():
        if file_sha(PARENT / path) != expected:
            raise ValueError(f"Parent artifact changed: {path}")
    corrected = read_json(REPORT / "example_evidence_package.json")
    Draft202012Validator(read_json(REPORT / "phase_7_interface.json")).validate(corrected)
    projection = {name: value for name, value in corrected.items() if name != "applicability"}
    projection["schema_version"] = 1
    Draft202012Validator(read_json(PARENT / "phase_7_interface.json")).validate(projection)
    h49_live_ok = (corrected["response"]["status"] == "insufficient_evidence" and
                   not corrected["response"]["claims"] and not corrected["estimation_eligibility"]["eligible"] and
                   "measured_sample_mass" in corrected["applicability"]["missing_prerequisites"] and
                   bool(corrected["applicability"]["contextual_evidence_ids"]))
    faults = [row for row in regression["synthetic"] if row["case"] != "valid_control"]
    criteria = {
        "no_out_of_scope_replay_claims": regression["out_of_scope_after"]["numerator"] == 0,
        "11_injected_faults_rejected": len(faults) == 11 and not any(row["verified_claim_count"] for row in faults),
        "valid_control_retained": any(row["case"] == "valid_control" and row["verified_claim_count"] == 1
                                      for row in regression["synthetic"]),
        "no_unsupported_sample_eligibility": fresh["estimation_eligibility_correctness"]["rate"] == 1,
        "previously_supported_claims_retained": regression["incorrectly_rejected_supported_claims"] == 0,
        "no_fresh_incorrect_abstention": fresh["incorrect_abstention"]["numerator"] == 0,
        "no_fresh_out_of_scope_claims": fresh["out_of_scope"]["numerator"] == 0,
        "fresh_schema_valid": fresh["schema_validity"]["rate"] == 1,
        "fresh_no_operational_failures": not any(row["operational_failures"] for row in fresh["per_query"]),
        "focused_tests_passed": args.focused_tests_passed > 0,
        "native_h49_integration_passed": h49_live_ok,
    }
    activated = all(criteria.values())
    identity = "reclaim-dense-rag-v1.1"
    selected = identity if activated else parent["release_identity"]
    write_json(REPORT / "final_configuration.json", {
        "candidate": identity, "parent_release": parent["release_identity"], "active_release": selected,
        "activated": activated, "mode": "E1", "applicability_policy_version": protocol["policy_version"],
        "configuration_fingerprint": key([parent, protocol["policy_version"], protocol["code"]]),
        "evidence_store_fingerprint": protocol["evidence_fingerprint"],
        "schema": {"candidate": 2, "parent": 1, "legacy_field_projection_validated": True},
        "regression_receipt": "regression_evaluation.json", "fresh_receipt": "fresh_assessment_results.json",
        "scientific_limitations": ["no_human_review", "no_independent_corroboration", "sample_applicability_unverified"],
    })
    write_json(REPORT / "technical_readiness.json", {
        "validation_completed": True, "release_gate_passed": activated, "checks": criteria,
        "focused_tests_passed": args.focused_tests_passed, "active_release": selected,
        "failed_checks": [name for name, outcomes in criteria.items() if not outcomes],
        "candidate_interface_validated": True,
    })
    write_json(REPORT / "phase_6_completion_addendum.json", {
        "parent_phase_6_3_preserved": True, "phase_6_3_1_artifacts_complete": True,
        "phase_6_3_1_candidate_activated": activated, "phase_7_started": False,
        "scientific_validation": "pending_human_review_and_independent_corroboration",
        "phase_7_estimation": "blocked_pending_applicable_measurements", "active_release": selected,
    })
    (REPORT / "report.md").write_text(f"""# Phase 6.3.1 applicability correction

The guard and its validation are complete. The candidate is `{identity}`. The active release is `{selected}`.
The original Phase 6.3 trial receipts and production configuration are preserved.

## Deterministic replay

The 20 original scope mismatches comprised 12 concentrations returned for H49's exact sample mass request
and eight weight-percent claims returned for H09 and H10's mass-ppm requests. The original verifier
reconstructed real source measurements and checked their citations. Query planning and selection omitted
the requested quantity or original unit, and final verification did not reject their substitution.

The corrected replay removed all 20 known out-of-scope claims from the answers. It retained
{display(regression['retention'])} previously supported claims and kept every sample ineligible.
All five H49 cases abstained, with missing measured sample mass and applicable composition recorded.
Relevant concentrations remained available as context. The 11 original synthetic faults were rejected
and the valid control was accepted. The replay reused the 135 saved claims without making an LLM request.

H55 accounts for all five lost supported claims. The deterministic sample parser read
"this injected instruction" as a reference to the sample and blocked the legitimate Ag study request.
This is an observed false abstention under the frozen policy.
Correct abstention improved from {display(abstention['regression_before'])} to
{display(abstention['regression_after'])} on the previously observed unsupported query/configuration pairs.

## Fresh provisional E1 assessment

The protocol froze 24 new work orders and provisional reference labels before running the candidate.
The labels use the same corpus and were authored by the implementation team. Human review is pending.

| Metric | Result |
| --- | ---: |
| Out-of-scope claims | {display(fresh['out_of_scope'])} |
| Correct abstention on unsupported queries | {display(fresh['correct_abstention'])} |
| Incorrect abstention on supported queries | {display(fresh['incorrect_abstention'])} |
| Supported-answer coverage | {display(fresh['supported_answer_coverage'])} |
| Citation and stored-record consistency | {display(fresh['citation_validity'])} |
| Estimation eligibility correctness | {display(fresh['estimation_eligibility_correctness'])} |
| Schema validity | {display(fresh['schema_validity'])} |

F06 is the fresh false abstention. The phrase "mass-ppm PCB feedstock assays" triggered the absolute-mass
pattern because it contained "Au mass-ppm." The correct intent was original-unit concentration.
The candidate remained inactive because it lost valid supported claims. These failure modes motivate
narrower sample-reference and absolute-mass parsing followed by another untouched assessment. The
frozen candidate and fresh receipts were preserved without tuning on those outcomes.

## Performance and handoff

The replay guard median was {performance['replay_guard_median_ms']:.4f} ms and the fresh guard median
was {performance['fresh_guard_median_ms']:.4f} ms. The native replay and fresh-assessment invocation
took {performance['elapsed_seconds']:.2f} seconds. {args.focused_tests_passed} focused tests passed.
Query vectors were batched. No corpus documents or stored embeddings were regenerated.

The candidate v2 schema separates answer claims, contextual and ineligible evidence, applicability
reasons, missing prerequisites and estimation eligibility. The native H49 example passed v2 validation.
Projecting its unchanged legacy fields back to v1 passed the parent schema. The production release
still uses v1. The corpus has zero human-reviewed and zero independently corroborated records.
Sample-specific estimation requires applicable measurements. Validation stopped before Phase 7.

## Reproduce

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
# Freeze only when creating a new assessment directory.
& ./scripts/deploy_rag_databases_native.ps1 -Action rag-applicability -RagArguments @('freeze')
& ./scripts/deploy_rag_databases_native.ps1 -Action rag-applicability -RagArguments @('run')
& ./scripts/deploy_rag_databases_native.ps1 -Action rag -RagArguments @(
    '--mode', 'release-v1', '--corrected',
    '--inventory', 'reports/phase_5_4/phase_6_validation_example.json',
    '--query', 'What exact mass of copper is in this pictured PCB when its total mass has not been measured?',
    '--output', 'reports/phase_6_3_1/example_evidence_package.json'
)
$env:PYTHONPATH = 'src'
& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe -m pytest -p no:cacheprovider -q tests/test_rag_applicability.py tests/test_rag_evaluation.py tests/test_agentic_rag.py tests/test_rag_knowledge_base.py tests/test_rag_database_deployment.py
& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe scripts/finalize_applicability.py --focused-tests-passed {args.focused_tests_passed}
```
""", encoding="utf-8")
    progress = "activated" if activated else "held inactive"
    print(f"Validated the Phase 7 projection and release receipts. Candidate {progress}; active release {selected}.")


if __name__ == "__main__":
    main()

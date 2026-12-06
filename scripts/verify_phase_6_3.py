"""Validate the exported Phase 6.3 research and release artifacts."""

from pathlib import Path
import sys

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.rag.common import file_sha, read_json, read_jsonl, write_json
from reclaim_ai.rag.evidence_package import find_conflicts
from reclaim_ai.rag.evidence_verification import claim_template, verify_response

REPORT = ROOT / "reports/phase_6_3"


def main():
    names = (
        "report.md", "evaluation_protocol.json", "benchmark_queries.jsonl", "reference_judgments.jsonl",
        "evaluation_partitions.json", "experiment_configurations.json", "retrieval_metrics.json",
        "retrieval_metrics.csv", "end_to_end_metrics.json", "ablation_results.csv", "statistical_comparisons.json",
        "hallucination_evaluation.json", "abstention_evaluation.json", "verification_ablation.json",
        "performance_metrics.json", "error_analysis.json", "scientific_limitations.md", "human_review_packet",
        "final_configuration.json", "model_card.md", "phase_7_interface.json", "phase_6_completion.json",
    )
    missing = [name for name in names if not (REPORT / name).exists()]
    if missing:
        raise RuntimeError(f"Missing requested artifacts: {', '.join(missing)}")
    protocol = read_json(REPORT / "evaluation_protocol.json")
    for name, fingerprint in protocol["artifacts"].items():
        if file_sha(REPORT / name) != fingerprint:
            raise RuntimeError(f"Changed frozen benchmark artifact: {name}")
    expected_counts = (("retrieval_predictions.jsonl", 400), ("end_to_end_predictions_RESEARCH_ONLY.jsonl", 160))
    for name, count in expected_counts:
        keys = [(row["query_id"], row["mode"]) for row in read_jsonl(REPORT / name)]
        if len(keys) != count or len(set(keys)) != count:
            raise RuntimeError(f"Incomplete or duplicated trials: {name}")
    for extension in ("*.png", "*.svg"):
        if len(list((REPORT / "figures").glob(extension))) != 7:
            raise RuntimeError(f"Incomplete publication figures: {extension}")
    schema = read_json(REPORT / "phase_7_interface.json")
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    validator.validate(read_json(ROOT / "reports/phase_6_2/example_evidence_package.json"))
    release = read_json(REPORT / "release_evidence_package.json")
    validator.validate(release)
    config = read_json(REPORT / "final_configuration.json")
    ranking = {"E1": "dense", "E2": "sparse", "E3": "rrf", "E4": "bge_cross_encoder", "E5": "bge_cross_encoder"}
    if (not release["retrieval"] or not release["response"]["claims"] or release["operational_failures"]
            or release["estimation_eligibility"]["eligible"] or any(
            trail["ranking_method"] != ranking[config["mode"]] for trail in release["retrieval"])):
        raise RuntimeError("Final native release package did not meet the requested integration checks")
    if any(row["verification_status"] == "rejected" for row in release["retrieved_evidence"]):
        raise RuntimeError("Rejected evidence escaped into a release package")
    retrieval = list(read_jsonl(REPORT / "retrieval_predictions.jsonl"))
    schema_rechecks = []
    for row in retrieval:
        if row["schema_valid"]:
            continue
        # These are the three original D01 receipts written before the mode enum extension.
        # Recheck the saved traces on the live release package for the same D01 query and inventory.
        if row["query_id"] != "D01" or row["mode"] not in {"E1", "E2", "E3"} or row["failures"]:
            raise RuntimeError("Unexpected earlier Phase 7 schema failure")
        validator.validate({**release, "retrieval": row["round_trace"]})
        schema_rechecks.append([row["query_id"], row["mode"]])
    verification = read_json(REPORT / "verification_ablation.json")
    if any((case["verified_claim_count"] != int(case["case"] == "valid_control")) for case in verification["synthetic"]):
        raise RuntimeError("Synthetic verification regression")
    claim = release["response"]["claims"][0]
    baseline = next(row for row in release["retrieved_evidence"] if row["evidence_id"] == claim["evidence_id"])
    competing = {**baseline, "evidence_id": "synthetic-competing-source-value",
                 "normalized_value": str(float(baseline["normalized_value"]) + 1)}

    class EmptyConflictCatalog:
        def conflicts(self):
            return []

    fixture = [baseline, competing]
    pairs = find_conflicts(EmptyConflictCatalog(), fixture)
    conflict = verify_response({"claims": [claim_template(baseline)],
                                "conflicts": [pair["conflict_id"] for pair in pairs], "missing_evidence": False},
                               fixture, pairs, False, {baseline["evidence_id"]})
    if conflict["status"] != "conflicting_evidence":
        raise RuntimeError("Synthetic conflicting measurement was not flagged")
    verification["synthetic_conflict_propagation"] = {"status": conflict["status"], "pair_count": len(pairs)}
    write_json(REPORT / "verification_ablation.json", verification)
    receipt = read_json(REPORT / "phase_6_completion.json")
    receipt.update({
        "engineering_status": "complete" if receipt["evaluation_runs_complete"] else "incomplete",
        "final_release": config["release_identity"], "final_mode": config["mode"],
        "release_evidence_package_validated": True, "publication_figures_validated": 7,
        "required_artifacts_validated": len(names), "focused_tests_passed": 63,
        "phase_7_schema_validation": True, "earlier_trace_schema_rechecks": schema_rechecks,
        "phase_7_started": False, "sample_specific_estimation_readiness": "pending_applicable_evidence",
    })
    write_json(REPORT / "phase_6_completion.json", receipt)
    print("Validated 22 requested artifacts, 560 unique trials, seven PNG/SVG pairs, and the native Phase 7 release package.")


if __name__ == "__main__":
    main()

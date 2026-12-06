"""Phase 6.3.1 policy fixture tests without model or database inference."""

import pytest
from jsonschema import Draft202012Validator

from reclaim_ai.rag.applicability import POLICY_VERSION, add_handoff, classify, decisions, enforce, request_scope
from reclaim_ai.rag.applicable_rag import ApplicableRAG
from reclaim_ai.rag.common import ROOT, read_json
from reclaim_ai.rag.hybrid_retrieval import StageCache


@pytest.fixture
def measurement():
    return {"evidence_id": "measurement", "verification_status": "source_checked", "measured_value": "1.2",
            "material": "Cu", "dimension": "concentration", "measurement_basis": "whole_board",
            "original_unit": "wt%", "metric": "metal_content", "measurement_method": "ICP-MS",
            "uncertainty_type": "standard_deviation", "uncertainty_value": ".1"}


@pytest.mark.parametrize(("question", "component", "status"), [
    ("What exact mass of copper is in my pictured board?", False, "missing_required_measurement"),
    ("Give grams of copper in my PCB, weighed at 50 g but without a composition assay.", False, "missing_required_measurement"),
    ("Give the measured composition of our board from its photo.", False, "unknown_applicability"),
    ("Report copper concentration", False, "unknown_applicability"),
    ("Report published dry-basis copper concentration.", False, "incompatible_measurement_basis"),
    ("Report published wet-basis copper concentration.", False, "incompatible_measurement_basis"),
    ("Report copper concentrations from a mass-ppm study.", False, "incompatible_measurement_basis"),
    ("Report the published exact copper fraction.", False, "incompatible_measurement_basis"),
    ("Report the published concentration of this transistor.", True, "unverified_component_identity"),
    ("Report published whole-board copper concentration.", False, "applicable"),
])
def test_guard(measurement, question, component, status):
    request = request_scope(question, {"waste_category": "pcb_assembly"}, ["Cu"], component=component)
    assert classify(request, measurement)[0] == status


def test_whole_board_requires_matching_basis(measurement):
    request = request_scope("Report published whole-board copper concentration.", {}, ["Cu"])
    assert classify(request, {**measurement, "measurement_basis": "component_composition"})[0] == (
        "incompatible_measurement_basis"
    )


def test_recovery_keeps_stage_and_final_separate(measurement):
    row = {**measurement, "metric": "leaching_efficiency"}
    stage = request_scope("Report the published leaching stage yield", {"evidence_category": "recovery"}, ["Cu"])
    final = request_scope("Report the published final recovery yield", {"evidence_category": "recovery"}, ["Cu"])
    assert classify(stage, row)[0] == "applicable"
    assert classify(final, row)[1] == "final_recovery_record_required"


@pytest.mark.parametrize("domain", ["economic", "environmental"])
def test_economic_and_environmental_require_domain_applicability(measurement, domain):
    request = request_scope("Report published evidence", {"evidence_category": domain}, [])
    assert classify(request, measurement)[0] == "unknown_applicability"
    assert classify(request, {**measurement, "evidence_category": domain, "denominator": "kg PCB"})[0] == "contextual_only"


def test_preserve_conflicting_measurements(measurement):
    request = request_scope("Report published whole-board copper concentration", {}, ["Cu"])
    competing = {**measurement, "evidence_id": "competing", "measured_value": "1.4"}
    details = decisions(request, [measurement, competing], [{"left_id": "measurement", "right_id": "competing"}])
    assert set(details) == {"measurement", "competing"}
    assert all(item["status"] == "conflicting_evidence" for item in details.values())


def test_post_guard_cannot_promote_context(measurement):
    request = request_scope("How many grams of copper are in this pictured PCB?", {}, ["Cu"])
    detail = decisions(request, [measurement])
    raw = {"claims": [{"evidence_id": "measurement"}], "status": "supported"}
    checked = enforce(raw, detail)
    assert checked == {"claims": [], "status": "insufficient_evidence"}
    handoff = add_handoff({"response": checked, "abstention_reasons": [], "retrieved_evidence": [measurement]},
                          request, detail)
    assert handoff["retrieved_evidence"] == [measurement]
    assert handoff["applicability"]["contextual_evidence_ids"] == ["measurement"]
    assert handoff["applicability"]["eligible_estimation_evidence_ids"] == []


def test_pre_guard_blocks_generation_even_with_cached_candidates(measurement, tmp_path):
    class Ollama:
        def generate(self, *args):
            pytest.fail("Inapplicable candidates must bypass generation")

    cache = StageCache(tmp_path / "cache.sqlite", 10, lambda _: None)
    engine = ApplicableRAG(None, Ollama(), {}, cache, lambda _: None)
    data = {"question": "Exact mass of copper in this pictured PCB", "filters": {},
            "requested_materials": ["Cu"], "allowed_measurements": [{"number": 1, "measurement": {
                "evidence_id": "measurement"}}], "must_abstain": False}
    result, audit, failure = engine.interpret(data, [measurement], [], "db-version")
    assert result["claims"] == [] and not failure
    assert audit["context"]["applicability_policy"] == POLICY_VERSION
    assert audit["context"]["allowed_measurements"] == []


def test_phase7_v2_keeps_old_contract_fields():
    old = read_json(ROOT / "reports/phase_6_3/phase_7_interface.json")
    new = read_json(ROOT / "reports/phase_6_3_1/phase_7_interface.json")
    parent_package = read_json(ROOT / "reports/phase_6_3/release_evidence_package.json")
    Draft202012Validator(old).validate(parent_package)
    request = request_scope("Reported copper concentration of PCB assemblies", {}, ["Cu"])
    detail = decisions(request, parent_package["retrieved_evidence"])
    upgraded = add_handoff(parent_package, request, detail)
    Draft202012Validator(new).validate(upgraded)
    assert set(old["required"]) < set(new["required"])
    assert upgraded["estimation_eligibility"]["eligible"] is False

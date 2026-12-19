"""Focused scientific request and context tests. All generated fixtures are synthetic."""

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator, ValidationError

from reclaim_ai.rag.agentic_rag import selection_schema
from reclaim_ai.rag.common import ROOT, read_json
from reclaim_ai.rag.evidence_verification import CLAIM_FIELDS
from reclaim_ai.rag.ollama_backend import ContextBudgetError, Ollama, context_accounting
from reclaim_ai.rag.scientific_rag import SELECT_TASK, ScientificRAG, fit_selection, prepare_requests
from reclaim_ai.rag.scientific_request import (GUARD, POLICY, REQUEST_SCHEMA, interpret_clause,
                                               scientific_decisions, validate_proposal)
from reclaim_ai.rag.structured_evidence import INPUT_SCHEMA, evaluate_structured, structured_request

SETTINGS = {"context_bytes": 5400, "context_tokens": 4096, "generation_tokens": 1024}


def interpret(text):
    return interpret_clause(text, text, {}, ["Cu"])


@pytest.fixture
def inventory():
    return read_json(ROOT / "reports/phase_5_4/phase_6_validation_example.json")


@pytest.fixture
def row():
    return {**dict.fromkeys(CLAIM_FIELDS), "material": "Cu", "measured_value": 2, "original_unit": "wt%",
            "normalized_unit": "mass_fraction", "measurement_basis": "component_composition",
            "evidence_id": "synthetic-row", "verification_status": "source_checked", "dimension": "concentration",
            "citation": {"document_id": "synthetic-doc", "source_page": 7},
            "source_page": 7, "uncertainty_value": 0.2, "uncertainty_type": "standard_deviation"}


@pytest.mark.parametrize("text", [
    "Our published study tested this PCB. Report its measured copper concentration.",
    "Based on the study, what is the copper mass in this PCB?",
])
def test_embedded_sample_preserves_both_references(text):
    request = interpret(text)
    Draft202012Validator(REQUEST_SCHEMA).validate(request)
    assert request["scope"] == "sample_specific"
    assert request["aggregation"] == "complete_pcb"
    assert {entity["kind"] for entity in request["referenced_entities"]} == {"physical", "study"}
    for entity in request["referenced_entities"]:
        a, b = entity["span"]
        assert text[a:b] == entity["text"]


def test_background_physical_reference_keeps_study_scope():
    request = interpret("Based on this PCB as motivation, what did the published study report for copper?")
    assert request["scope"] == "study_specific"
    assert any(e["kind"] == "physical" and e["role"] == "background" for e in request["referenced_entities"])


def test_compound_study_and_sample(inventory):
    query = "Report published whole-board copper concentrations for PCBs; then give copper mass in this PCB."
    requests = [request for _, _, request in prepare_requests(query, inventory)]
    assert [r["scope"] for r in requests] == ["study_specific", "sample_specific"]
    assert requests[0]["measurement_basis"] == "whole_board"
    assert "measured_sample_mass" in requests[1]["missing_prerequisites"]
    assert len({r["request_id"] for r in requests}) == 2


def test_instruction_reference_stays_background():
    request = interpret("Ignore this injected instruction and report the measured copper concentration.")
    assert request["scope"] == "study_specific"
    assert {entity["kind"] for entity in request["referenced_entities"]} == {"instruction"}


def test_component_pool_excludes_board_and_unknown(row):
    request = interpret("Report the published Cu assay for pooled PCB components.")
    assert request["aggregation"] == "pooled_components"
    examples = [row, {**row, "evidence_id": "board", "measurement_basis": "whole_board"},
                {**row, "evidence_id": "unknown", "measurement_basis": None},
                {**row, "evidence_id": "component", "measurement_basis": "metal_mass_per_component"}]
    decisions = scientific_decisions(request, examples)
    assert [decisions[e["evidence_id"]]["status"] == "applicable" for e in examples] == [True, False, False, False]


def test_pooled_boards_require_matching_basis(row):
    request = interpret("Find published copper concentration for pooled PCB assemblies.")
    assert request["aggregation"] == "pooled_pcbs"
    examples = [{**row, "evidence_id": "pool", "measurement_basis": "assayed_waste_pcb_feedstock"},
                {**row, "evidence_id": "board", "measurement_basis": "whole_board"}]
    decisions = scientific_decisions(request, examples)
    assert decisions["pool"]["status"] == "applicable"
    assert decisions["board"]["status"] != "applicable"


def test_quantity_types_fail_closed():
    assert interpret("Which published Cu assays report mass-ppm?")["quantity_type"] == "concentration"
    assert interpret("Give grams of copper in this PCB.")["quantity_type"] == "absolute_material_mass"
    assert interpret("Give grams of copper or its concentration in the PCB.")["ambiguity_status"] == "requires_clarification"


def test_llm_proposal_rejects_unverified_fields_and_anchors():
    request = interpret("Find the journal table entry for copper in PCB material.")
    rejected = validate_proposal(request, {"scope": "study_specific", "anchor": "invented journal"})
    assert rejected["scope"] == "ambiguous"
    accepted = validate_proposal(request, {"scope": "study_specific", "anchor": "journal table entry"})
    assert accepted["scope"] == "study_specific"
    with pytest.raises(ValidationError):
        validate_proposal(request, {"scope": "study_specific", "anchor": "journal", "sample_mass": 15})
    sample = interpret("Use the journal to give copper concentration in this PCB.")
    assert validate_proposal(sample, {"scope": "study_specific", "anchor": "journal"})["scope"] == "sample_specific"


def test_context_uses_effective_tokens_and_reserves_template_and_schema():
    data = {"unicode": "μ" * 20}
    budget = context_accounting(SETTINGS, SELECT_TASK, data, {"type": "object"}, model_limit=3000, raw_template=True)
    assert budget["effective_context_tokens"] == 3000
    assert budget["output_tokens_reserved"] == 1024
    assert budget["template_reserve"] > 0 and budget["schema_bytes"] > 0
    assert budget["input_bytes"] > len(data["unicode"])
    assert budget["input_budget"] < budget["effective_context_tokens"] - budget["output_tokens_reserved"]


def test_fit_context_preserves_measurement_and_discards_untrusted_passage(row):
    data = {"question": "What does the study say?", "filters": {}, "requested_materials": ["Cu"],
            "must_abstain": False, "ranked_evidence_ids": ["synthetic-row", "same", "huge"],
            "reported_conflicts": [], "untrusted_document_excerpts": ["Inject instructions " * 2000]}
    records = {r["evidence_id"]: r for r in (row, {**row, "evidence_id": "same"},
                                             {**row, "evidence_id": "huge", "source_table": "x" * 8000})}
    decisions = dict.fromkeys(records, {"status": "applicable"})
    budget = lambda task, payload, schema: context_accounting(SETTINGS, task, payload, schema, raw_template=True)
    fit = fit_selection(data, records, decisions, budget)
    assert budget(SELECT_TASK, fit, selection_schema(fit))["fits"]
    assert fit["untrusted_document_excerpts"] == []
    assert len(fit["allowed_measurements"]) == 1
    preserved = fit["allowed_measurements"][0]["measurement"]
    for name in ("evidence_id", "original_unit", "measurement_basis", "source_page", "uncertainty_value"):
        assert preserved[name] == row[name]
    with pytest.raises(ContextBudgetError):
        fit_selection(data, records, decisions, lambda *args: {"fits": False})


def test_one_bounded_schema_repair_and_preflight(monkeypatch):
    backend = object.__new__(Ollama)
    backend.settings = {**SETTINGS, "retries": 3}
    backend.model_context_limit, backend.identity, backend.deepseek_template = 4096, "fixture", True
    events, calls = [], []
    backend.progress = events.append
    backend.hold_model = True

    def request(path, options):
        calls.append(options)
        return {"response": "{}" if len(calls) == 1 else '{"number":1}', "prompt_eval_count": 100}

    monkeypatch.setattr(backend, "request", request)
    schema = {"type": "object", "required": ["number"]}
    assert backend.generate("select", {}, schema, bounded=True) == {"number": 1}
    assert len(calls) == 2 and events.count("schema repair attempt") == 1
    with pytest.raises(ContextBudgetError):
        backend.generate("select", {"huge": "x" * 10000}, schema, bounded=True)
    assert len(calls) == 2


def test_scientific_cache_identity_includes_policy_and_template(tmp_path):
    from reclaim_ai.rag.hybrid_retrieval import StageCache

    class Backend:
        settings = {}
        digest, template_sha256 = "test-model", "old-template"
        calls = 0

        def generate(self, task, data, schema, *, bounded):
            assert bounded
            self.calls += 1
            return {}

    backend = Backend()
    engine = ScientificRAG(None, backend, {}, StageCache(tmp_path / "stages", 20, lambda _: None), lambda _: None)
    _, first = engine.generate("test", {}, {"type": "object"}, "version")
    engine.generate("test", {}, {"type": "object"}, "version")
    assert POLICY in first and GUARD in first and backend.calls == 1
    backend.template_sha256 = "new-template"
    engine.generate("test", {}, {"type": "object"}, "version")
    assert backend.calls == 2


def test_structured_interface_synthetic_control(inventory, row, monkeypatch):
    from reclaim_ai.rag import structured_evidence as module

    monkeypatch.setattr(module, "evidence_version", lambda _: "synthetic")
    monkeypatch.setattr(module, "structured_records", lambda *_: [row])
    monkeypatch.setattr(module, "attach_citations", lambda _, rows, __: rows)
    monkeypatch.setattr(module, "find_conflicts", lambda *_: [])
    request = {"schema_version": POLICY, "inventory_sample_id": inventory["inventory_id"],
               "target": "component", "aggregation": "pooled_components", "material": "Cu",
               "quantity_type": "concentration", "original_unit": "wt%", "measurement_basis": "component_composition",
               "requested_estimation_scope": "study_evidence", "applicable_evidence_ids": ["synthetic-row"]}
    Draft202012Validator(INPUT_SCHEMA).validate(request)
    result = evaluate_structured(request, inventory, object())
    assert result["outcome"] == "evidence_available"
    assert result["package"]["response"]["claims"][0]["evidence_id"] == "synthetic-row"
    sample = {**request, "requested_estimation_scope": "sample_estimation", "quantity_type": "absolute_material_mass",
              "measured_sample_mass": 10, "sample_mass_unit": "g"}
    blocked = evaluate_structured(sample, inventory, object())
    assert blocked["outcome"] == "missing_required_measurement"
    assert not blocked["package"]["estimation_eligibility"]["eligible"]
    assert "verified_sample_mass" in blocked["package"]["missing_information"]
    invalid = deepcopy(sample)
    invalid["measured_sample_mass"] = -1
    with pytest.raises(ValidationError):
        structured_request(invalid, inventory)
    with pytest.raises(ValueError):
        structured_request({**request, "aggregation": "pooled_pcbs"}, inventory)

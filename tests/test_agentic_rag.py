"""Focused Phase 6.2 scientific and operational boundaries."""

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator

from reclaim_ai.rag.agentic_rag import EMPTY_RESPONSE, RESPONSE_SCHEMA, expand_selection, selection_schema
from reclaim_ai.rag.common import ROOT, read_json
from reclaim_ai.rag.evidence_package import find_conflicts, package
from reclaim_ai.rag.evidence_verification import check_claim, claim_template, verify_response
from reclaim_ai.rag.hybrid_retrieval import StageCache, evidence_version, fuse, structured_records
from reclaim_ai.rag.query_planner import plan


@pytest.fixture
def inventory():
    return read_json(ROOT / "reports/phase_5_4/phase_6_validation_example.json")


@pytest.fixture
def row():
    return dict(evidence_id="ev-a", source_id="src-a", citation={"document_id": "doc-a"},
                source_page=3, measured_value="20", original_unit="wt%", measurement_basis="pcb feedstock",
                material="Cu", component_category=None, component_identity=None, metric="metal_content",
                independent_study_group="study-a", uncertainty_type="standard_deviation",
                uncertainty_value=0.5, lower_bound=None, upper_bound=None, verification_status="source_checked",
                waste_category="pcb_assembly", evidence_category="material_composition",
                normalized_value="200000", normalized_unit="mg/kg", measurement_slot="slot-a",
                applicability_constraints=["study feedstock only"])


def test_rrf_preserves_both_scores_and_breaks_ties():
    dense = [{"point_id": "z", "score": 0.9}, {"point_id": "a", "score": 0.9}]
    sparse = [{"point_id": "z", "score": 100.0}]
    result = fuse({"dense": dense, "sparse": sparse}, 60)
    assert [hit["point_id"] for hit in result] == ["z", "a"]
    assert result[0]["lanes"] == {"dense": {"rank": 2, "score": 0.9},
                                   "sparse": {"rank": 1, "score": 100.0}}


@pytest.mark.parametrize(("query", "category", "material", "component"), [
    ("PCB copper composition", "material_composition", "Cu", None),
    ("PCB gold composition", "material_composition", "Au", None),
    ("PCB silver composition", "material_composition", "Ag", None),
    ("IC copper composition", "material_composition", "Cu", "IC"),
    ("connector gold composition", "material_composition", "Au", "Connector"),
    ("Copper leaching recovery", "recovery", "Cu", None),
    ("Copper benchmark commodity price", "economic", "Cu", None),
    ("Copper energy inventory", "environmental", "Cu", None),
])
def test_scoped_queries(query, category, material, component, inventory):
    scope = plan(query, inventory)
    assert scope["requested_materials"] == [material]
    assert scope["filters"]["evidence_category"] == category
    assert scope["filters"].get("component_category") == component
    if component:
        assert scope["filters"]["waste_category"] == "discrete_electronic_component"
        assert "verified_component_identity" in scope["missing_information"]


def test_final_recovery_cannot_use_leaching_metric(inventory):
    assert plan("Final copper recovery", inventory)["filters"]["metric"] == "final_recovery_yield"


def test_explicit_measurement_basis_preserved(inventory):
    scope = plan("Copper in a PCB on a whole-board basis", inventory)
    assert scope["filters"]["measurement_basis"] == "whole_board"
    explicit = plan("Copper in a PCB", inventory, {"measurement_basis": "study_specific"})
    assert explicit["filters"]["measurement_basis"] == "study_specific"


def test_model_selections_are_bounded_to_available_measurements(row):
    data = {"allowed_measurements": [{"number": 1, "measurement": claim_template(row)}],
            "reported_conflicts": []}
    validator = Draft202012Validator(selection_schema(data))
    choice = {"measurements": [1], "conflicts": [], "missing_evidence": False}
    assert validator.is_valid(choice)
    assert not validator.is_valid({**choice, "measurements": [2]})
    assert not validator.is_valid({**choice, "conflicts": [1]})
    assert expand_selection(choice, data)["claims"] == [claim_template(row)]


def test_candidate_stays_unverified(inventory):
    marked = next(component for component in inventory["components"] if component["raw_marking_observations"])
    marked["candidate_part_numbers"] = [{"value": "SYNTHETIC-PART",
                                         "verification_status": "unverified_candidate",
                                         "evidence_candidate_ids": [marked["raw_marking_observations"][0]["candidate_id"]]}]
    scope = plan("copper composition", inventory, component_id=marked["component_id"])
    assert "verified_component_identity" in scope["missing_information"]
    assert scope["filters"]["component_identity"] == "SYNTHETIC-PART"
    assert scope["components"][0]["identity_verification_status"] == "unverified"


@pytest.mark.parametrize(("field", "wrong"), [
    ("measured_value", "99"), ("source_page", 4), ("source_id", "src-fake"),
    ("evidence_id", "ev-fake"), ("document_id", "doc-fake"), ("original_unit", "mg/kg"),
    ("measurement_basis", "mass per component"), ("material", "Au"), ("component_identity", "OCR"),
    ("independent_study_group", "study-b"), ("uncertainty_value", None), ("metric", "final_recovery_yield"),
])
def test_hallucinations_rejected(row, field, wrong):
    claim = claim_template(row)
    claim[field] = wrong
    result = verify_response({**EMPTY_RESPONSE, "claims": [claim]}, [row], [], False, {row["evidence_id"]})
    assert result["status"] == "invalid_claim"
    assert result["claims"] == []


def test_exact_claim_and_component_abstention(row):
    response = {**EMPTY_RESPONSE, "claims": [claim_template(row)]}
    Draft202012Validator(RESPONSE_SCHEMA).validate(response)
    assert check_claim(response["claims"][0], {row["evidence_id"]: row}) is None
    assert verify_response(response, [row], [], False, {row["evidence_id"]})["status"] == "supported"
    assert verify_response(response, [row], [], True, {row["evidence_id"]})["status"] == "insufficient_evidence"
    assert verify_response(response, [row], [], False, set())["status"] == "invalid_claim"


def test_rejected_excluded_unresolved_preserved(row):
    class Store:
        def scan_evidence(self, filters):
            assert filters == {"material": "Cu"}
            return [row, {**row, "verification_status": "rejected"},
                    {**row, "verification_status": "unresolved"},
                    {**row, "measurement_basis": "other"}]

    class Lookup:
        store = Store()

    retained = structured_records(Lookup(), {"material": "Cu", "measurement_basis": "pcb feedstock"})
    assert [item["verification_status"] for item in retained] == ["source_checked", "unresolved"]
    assert check_claim(claim_template(row), {"ev-a": retained[-1]}) == "measurement_not_source_checked"


def test_conflicting_measurements(row):
    class Lookup:
        def conflicts(self):
            return []

    other = {**row, "evidence_id": "ev-b", "normalized_value": "300000"}
    conflicts = find_conflicts(Lookup(), [row, other])
    result = verify_response({**EMPTY_RESPONSE, "claims": [claim_template(row)]},
                             [row, other], conflicts, False, {row["evidence_id"]})
    assert result["status"] == "conflicting_evidence"
    assert find_conflicts(Lookup(), [row, {**other, "measurement_slot": "unrelated"}]) == []


def test_provenance_change_invalidates_cache(tmp_path):
    class Store:
        def execute(self, query):
            return [(1, state["verification"] if "evidence_verifications" in query else "static")]

    class Lookup:
        store = Store()

        def index_metadata(self):
            return {"embedding_signature": "pinned-model"}

    state = {"verification": "pending"}
    cache = StageCache(tmp_path / "cache.sqlite", 1, lambda _: None)
    old = evidence_version(Lookup())
    cache.put("retrieval", ["query", old], ["candidate"])
    assert cache.get("retrieval", ["query", old]) == ["candidate"]
    state["verification"] = "checked"
    assert cache.get("retrieval", ["query", evidence_version(Lookup())]) is None


def test_phase_7_package_schema(inventory):
    scope = plan("IC gold composition", inventory)
    result = verify_response(deepcopy(EMPTY_RESPONSE), [], [], True, set())
    payload = package(inventory, scope, result, [], [], [], scope["missing_information"], "a" * 64, [])
    Draft202012Validator(read_json(ROOT / "reports/phase_6_2/phase_7_interface.json")).validate(payload)
    assert payload["estimation_eligibility"]["eligible"] is False

def test_ollama_retries_invalid_json_and_discards_reasoning():
    from reclaim_ai.rag.ollama_backend import Ollama
    from reclaim_ai.rag.query_planner import PLAN_SCHEMA

    llm = object.__new__(Ollama)
    llm.settings = {"context_bytes": 1024, "retries": 1, "context_tokens": 2048, "generation_tokens": 512}
    llm.identity = "deepseek-r1:8b"
    llm.deepseek_template = False
    llm.progress = lambda _: None
    replies = iter([
        {"message": {"content": '{"unexpected": 4}', "thinking": "private"}},
        {"message": {"content": '{"query": "copper PCB"}', "thinking": "private"}},
    ])
    actions = []

    def request(path, payload):
        assert payload["format"] == PLAN_SCHEMA and payload["think"] is False
        actions.append(path)
        return next(replies)

    llm.request = request
    llm.unload = lambda: actions.append("unload")
    assert llm.generate("Planner", {"question": "PCB copper"}, PLAN_SCHEMA) == {"query": "copper PCB"}
    assert actions == ["/api/chat", "/api/chat", "unload"]


def test_qdrant_evidence_any_joins_scope_without_reindex(tmp_path):
    from reclaim_ai.rag.vector_store import VectorStore

    settings = {"deployment": "local", "dense_name": "dense", "sparse_name": "sparse", "collection": "smoke"}
    a = {"dense": [1.0, 0.0], "sparse": {"indices": [1], "values": [0.4]}}
    b = {"dense": [0.0, 1.0], "sparse": {"indices": [2], "values": [0.5]}}
    with VectorStore(tmp_path / "vectors", settings, 2) as store:
        store.put([({"chunk_id": "chunk-a", "evidence_ids": ["ev-a"], "material": "Cu"}, a),
                   ({"chunk_id": "chunk-b", "evidence_ids": ["ev-b"], "material": "Au"}, b)])
        for lane in ("dense", "sparse"):
            hits = store.search(lane, a, {"material": "Cu"}, 5, evidence_any=["ev-a"])
            assert [hit["payload"]["chunk_id"] for hit in hits] == ["chunk-a"]
            assert store.search(lane, a, {"material": "Cu"}, 5, evidence_any=["ev-b"]) == []
            assert store.search(lane, a, evidence_any=[]) == []


def test_reranker_oom_releases_and_falls_back(monkeypatch, tmp_path):
    import types
    import sys
    from reclaim_ai.rag import scientific_reranker

    class AllocationError(RuntimeError):
        pass

    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
        is_available=lambda: True, OutOfMemoryError=AllocationError))
    monkeypatch.setitem(sys.modules, "torch", torch)
    actions = []

    def score(settings, query, passages, device, progress):
        actions.append(device)
        if device == "cuda:0":
            raise AllocationError
        return [0.0, 0.0], {"device": "cpu"}

    monkeypatch.setattr(scientific_reranker, "score_pairs", score)
    monkeypatch.setattr(scientific_reranker, "release_cuda", lambda _: actions.append("release"))
    monkeypatch.setattr(scientific_reranker, "installed_version", lambda _: "fixture")
    cache = StageCache(tmp_path / "cache.sqlite", 10, lambda _: None)
    hits = [{"point_id": "b", "text": "first", "rrf_score": 0.4},
            {"point_id": "a", "text": "second", "rrf_score": 0.4}]
    ranked, metrics = scientific_reranker.rerank("query", hits, {"device": "cuda:0"}, 1, "v1", cache, lambda _: None)
    assert [hit["point_id"] for hit in ranked] == ["a"]
    assert metrics == {"device": "cpu"}
    assert actions == ["cuda:0", "release", "cpu"]

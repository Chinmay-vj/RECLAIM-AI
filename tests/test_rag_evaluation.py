"""Focused tests for provisional Phase 6.3 metrics and execution isolation."""

from copy import deepcopy

import pytest

from reclaim_ai.rag import agentic_rag
from reclaim_ai.rag.common import ROOT, config, read_json, read_jsonl
from reclaim_ai.rag.evaluation import MODES, validate_benchmark
from reclaim_ai.rag.evaluation_metrics import paired, ranking_metrics, timing_summary
from reclaim_ai.rag.hybrid_retrieval import StageCache


def test_known_positive_ranks_and_no_positive_edge():
    scores = ranking_metrics(["unjudged", "hit-a", "hit-a", "hit-b"], {"hit-a", "hit-b"})
    assert scores["precision@1_known_lower_bound"] == 0
    assert scores["recall@5_known"] == 1
    assert scores["mrr"] == .5
    assert scores["returned_unjudged@5"] == 1
    assert 0 < scores["ndcg@5_known"] < 1
    assert ranking_metrics(["unjudged"], []) == {}


def test_pairing_bootstraps_families_and_skips_unpaired():
    baseline = {str(i): 0.2 for i in range(6)}
    improved = {str(i): 0.5 for i in range(5)}
    groups = {str(i): str(i) for i in range(6)}
    result = paired(baseline, improved, groups)
    assert result["n"] == result["families"] == 5
    assert result["difference"] == pytest.approx(.3)
    assert result["interval_95"] == pytest.approx([.3, .3])
    assert not result["includes_zero"]
    assert paired(baseline, improved, dict.fromkeys(groups, "one"))["interval_95"] is None


def test_frozen_partitions_and_references():
    folder = ROOT / "reports/phase_6_3"
    queries = list(read_jsonl(folder / "benchmark_queries.jsonl"))
    judgments = list(read_jsonl(folder / "reference_judgments.jsonl"))
    validate_benchmark(queries, judgments)
    changed = deepcopy(queries)
    changed[-1]["family"] = changed[0]["family"]
    with pytest.raises(ValueError, match="families"):
        validate_benchmark(changed, judgments)
    assert all(not row["human_reviewed"] and not row["independently_corroborated"] for row in judgments)


@pytest.mark.parametrize("mode", MODES)
def test_experiment_switches_do_not_call_extra_components(monkeypatch, tmp_path, mode):
    seen = []

    class Hybrid:
        lookup = object()

        def search(self, query, filters, records, version, *, lanes):
            seen.append(("lanes", lanes))
            return {"lane_counts": dict.fromkeys(lanes, 0), "candidates": []}

    class Ollama:
        settings = {"context_bytes": 8192}
        digest = "fixture-digest"

        def unload(self):
            pass

        def generate(self, task, data, schema):
            seen.append(("planner", task))
            return {"query": "initial Cu circuit board" if data.get("previous_query") is None else "revised Cu board"}

    def rerank(*args):
        seen.append(("rerank", None))
        return [], None

    monkeypatch.setattr(agentic_rag, "structured_records", lambda *_: [])
    monkeypatch.setattr(agentic_rag, "find_conflicts", lambda *_: [])
    monkeypatch.setattr(agentic_rag, "rerank", rerank)
    cache = StageCache(tmp_path / "cache.db", 100, lambda _: None)
    engine = agentic_rag.AgenticRAG(Hybrid(), Ollama(), config("phase_6_2"), cache, lambda _: None)
    inventory = read_json(ROOT / "reports/phase_5_4/phase_6_validation_example.json")
    result = engine.run("measured copper composition for a PCB", inventory, mode=mode, retrieval_only=True,
                        frozen_version="fixture-version", ranking_depth=10)
    assert all(list(lanes) == MODES[mode]["lanes"] for stage, lanes in seen if stage == "lanes")
    assert any(stage == "rerank" for stage, _ in seen) == MODES[mode]["reranker"]
    assert any(stage == "planner" for stage, _ in seen) == MODES[mode]["agent"]
    assert max(row["round"] for row in result["retrieval"]) <= MODES[mode]["max_rounds"]
    assert result["response"]["status"] == "insufficient_evidence"


def test_generation_cache_distinguishes_context_and_evidence(tmp_path):
    class Ollama:
        settings = {"seed": 42}
        digest = "model-digest"

        def __init__(self):
            self.calls = 0

        def generate(self, task, data, schema):
            self.calls += 1
            return {"query": data["query"]}

    cache = StageCache(tmp_path / "cache.db", 100, lambda _: None)
    llm = Ollama()
    engine = agentic_rag.AgenticRAG(None, llm, {}, cache, lambda _: None)
    schema = {"type": "object", "required": ["query"]}
    engine.generate("plan", {"query": "a"}, schema, "original")
    engine.generate("plan", {"query": "a"}, schema, "original")
    assert llm.calls == 1
    engine.generate("plan", {"query": "b"}, schema, "original")
    engine.generate("plan", {"query": "b"}, schema, "revised")
    assert llm.calls == 3


def test_timing_percentile_linear_interpolation():
    assert timing_summary([])["median_seconds"] is None
    assert timing_summary([1, 2, 3])["p95_seconds"] == pytest.approx(2.9)

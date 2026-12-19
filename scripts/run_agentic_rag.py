"""Run Phase 6.2 scientific retrieval against native PostgreSQL and Qdrant."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.rag.agentic_rag import AgenticRAG
from reclaim_ai.rag.common import config, read_json, write_json
from reclaim_ai.rag.evidence_store import EvidenceStore
from reclaim_ai.rag.hybrid_retrieval import HybridRetrieval, StageCache
from reclaim_ai.rag.ollama_backend import Ollama, OllamaError, OllamaLifecycleError
from reclaim_ai.rag.retrieval import KnowledgeLookup
from reclaim_ai.rag.scientific_reranker import score_pairs, snapshot
from reclaim_ai.rag.vector_store import VectorStore, query_settings


def progress(message):
    print(message, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--query")
    parser.add_argument("--filter", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--component-id")
    parser.add_argument("--mode", choices=("release", "release-v1", "E1", "E2", "E3", "E4", "E5"), default="E5",
                        help="Use the frozen Phase 6.3 release or an explicit experimental configuration")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--corrected", action="store_true", help="Use the versioned applicability policy")
    parser.add_argument("--scientific-candidate", action="store_true", help="Use the Phase 6.3.3 candidate explicitly")
    parser.add_argument("--structured-request", type=Path, help="Evaluate validated structured Phase 7 evidence fields")
    parser.add_argument("--state-dir", type=Path, default=Path(config("rag_knowledge_base")["state_dir"]))
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".phase_6_2_cache")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--local", action="store_true", help="Use existing SQLite and local Qdrant fallbacks")
    parser.add_argument("--fetch-reranker", action="store_true")
    parser.add_argument("--benchmark-reranker", action="store_true")
    args = parser.parse_args()
    settings = config("phase_6_2")
    mode = args.mode
    corrected = args.corrected
    scientific = args.scientific_candidate
    if mode in {"release", "release-v1"}:
        select_active_release = mode == "release"
        release = read_json(ROOT / "reports/phase_6_3/final_configuration.json")
        if not release["guardrails_met"]:
            parser.error("The Phase 6.3 release decision did not meet its development guardrails")
        mode = release["mode"]
        settings = release["settings"]
        corrected_release = ROOT / "reports/phase_6_3_2/final_configuration.json"
        if select_active_release and corrected_release.is_file():
            receipt = read_json(corrected_release)
            corrected = corrected or (receipt.get("activated") is True
                                      and receipt.get("active_release") == "reclaim-dense-rag-v1.2")
        scientific_release = ROOT / "reports/phase_6_3_3/final_configuration.json"
        if select_active_release and scientific_release.is_file():
            receipt = read_json(scientific_release)
            scientific = scientific or (receipt.get("activated") is True
                                        and receipt.get("active_release") == "reclaim-dense-rag-v1.3")
    if scientific:
        mode = "E1"
    if args.config:
        import yaml
        overrides = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        for field, value in overrides.items():
            settings[field] = {**settings[field], **value} if isinstance(settings.get(field), dict) else value
    for field, maximum in (("max_rounds", 3), ("dense_top_k", 100), ("sparse_top_k", 100),
                           ("rrf_constant", 10000), ("fused_candidates", 100), ("final_results", 100),
                           ("cache_entries", 10000)):
        if type(settings[field]) is not int or not 1 <= settings[field] <= maximum:
            parser.error(f"Invalid {field}")
    if settings["final_results"] > settings["fused_candidates"]:
        parser.error("final_results exceeds fused_candidates")
    rerank_settings, llm_settings = settings["reranker"], settings["ollama"]
    for values, limits in ((rerank_settings, {"batch_size": (1, 32), "max_length": (16, 1024)}),
                           (llm_settings, {"timeout_seconds": (1, 300), "retries": (0, 2),
                                           "context_tokens": (2048, 16384), "context_bytes": (1024, 12000),
                                           "generation_tokens": (128, 2048)})):
        if any(type(values[field]) is not int or not low <= values[field] <= high
               for field, (low, high) in limits.items()):
            parser.error("Model settings exceed supported bounds")
    if args.fetch_reranker:
        print(snapshot(rerank_settings, fetch=True))
        return 0
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = ROOT / ".phase_6_2_cache"
    lock_dir.mkdir(exist_ok=True)
    # Coordinate all CLI processes for this checkout, even with separate result caches.
    with closing(sqlite3.connect(lock_dir / "model_lock.sqlite3", timeout=30)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        if args.benchmark_reranker:
            import torch
            metrics = {}
            try:
                Ollama(llm_settings, progress).unload()
            except OllamaError:
                if torch.cuda.is_available():
                    raise
            for device in ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []):
                scores, measurements = score_pairs(
                    rerank_settings, "Copper concentration in waste printed circuit boards",
                    ["Copper concentration was measured in shredded PCB feedstock.",
                     "The article describes unrelated office furniture."], device, progress)
                metrics[device] = {**measurements, "scores": scores, "relevant_ranked_first": scores[0] > scores[1]}
            if args.output:
                write_json(args.output, metrics)
            else:
                print(json.dumps(metrics, indent=2))
            return int(not all(item["relevant_ranked_first"] for item in metrics.values()))
        if args.inventory is None or (args.query is None) == (args.structured_request is None):
            parser.error("--inventory and exactly one of --query or --structured-request are required")
        if args.structured_request and (args.filter or args.component_id):
            parser.error("Structured requests carry their own explicit scope")
        filters = {}
        for item in args.filter:
            name, separator, value = item.partition("=")
            if not separator:
                parser.error("--filter requires KEY=VALUE")
            filters[name] = int(value) if name in {"source_page", "publication_year"} else value
        qdrant = query_settings(config("qdrant"))
        qdrant["deployment"] = "local" if args.local else "server"
        os.environ.setdefault("RECLAIM_QDRANT_URL", "http://127.0.0.1:6333")
        cache = StageCache(args.cache_dir / "stages.sqlite3", settings["cache_entries"], progress)
        ollama = None
        if args.structured_request is None:
            try:
                ollama = Ollama(llm_settings, progress)
            except OllamaError as exc:
                progress(str(exc))
        with EvidenceStore(args.state_dir / config("evidence_database")["sqlite_file"], postgres=not args.local,
                           initialize=False, expected_postgres_identity=("reclaim_ai", "reclaim_rag", "public")) as store:
            lookup = KnowledgeLookup(store, args.state_dir, vector_settings=qdrant)
            if args.structured_request:
                from reclaim_ai.rag.structured_evidence import evaluate_structured
                result = evaluate_structured(read_json(args.structured_request), read_json(args.inventory), lookup)
                if args.output:
                    write_json(args.output, result)
                else:
                    print(json.dumps(result, indent=2, allow_nan=False))
                return 0
            metadata = lookup.index_metadata()
            if metadata is None:
                raise ValueError("Scientific vector index metadata is unavailable")
            with VectorStore(args.state_dir / qdrant["directory"], qdrant, metadata["dense_dimension"],
                             create=False) as vectors:
                engine_type = AgenticRAG
                if scientific:
                    from reclaim_ai.rag.scientific_rag import ScientificRAG
                    engine_type = ScientificRAG
                elif corrected:
                    from reclaim_ai.rag.applicable_rag import ApplicableRAG
                    engine_type = ApplicableRAG
                engine = engine_type(HybridRetrieval(lookup, vectors, settings, cache, progress),
                                    ollama, settings, cache, progress)
                result = engine.run(args.query, read_json(args.inventory), filters, args.component_id, mode=mode)
        if args.output:
            write_json(args.output, result)
        else:
            print(json.dumps(result, indent=2, allow_nan=False))
        return 2 if result["operational_failures"] else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        # Avoid printing DSNs, request bodies, and model reasoning in errors.
        safe_types = (ValueError, OllamaError, OllamaLifecycleError)
        progress(str(exc) if type(exc) in safe_types else f"Phase 6.2 failed ({type(exc).__name__})")
        sys.exit(1)

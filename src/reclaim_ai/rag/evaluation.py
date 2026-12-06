"""Freeze and execute the Phase 6.3 native evaluation without modifying scientific data."""

from collections import Counter
from pathlib import Path
from time import perf_counter
import json

from jsonschema import Draft202012Validator

from .agentic_rag import AgenticRAG
from .common import ROOT, canonical, config, file_sha, key, read_json, read_jsonl, write_json
from .embeddings import BGE, EmbeddingCache
from .evaluation_benchmark import DEV, HELD, ASSESSMENT_E2E, JUDGMENT_OVERRIDES
from .evaluation_metrics import ranking_metrics, ranked_unique
from .evidence_package import attach_citations
from .evidence_verification import SOURCE_CHECKED
from .hybrid_retrieval import HybridRetrieval, StageCache, evidence_version, release_cuda
from .ollama_backend import Ollama, PROMPT_VERSION
from .query_planner import plan

REPORT = ROOT / "reports/phase_6_3"
FIXTURE = ROOT / "reports/phase_5_4/phase_6_validation_example.json"
MODES = {
    "E1": {"lanes": ["dense"], "rrf": False, "reranker": False, "agent": False, "max_rounds": 1},
    "E2": {"lanes": ["sparse"], "rrf": False, "reranker": False, "agent": False, "max_rounds": 1},
    "E3": {"lanes": ["dense", "sparse"], "rrf": True, "reranker": False, "agent": False, "max_rounds": 1},
    "E4": {"lanes": ["dense", "sparse"], "rrf": True, "reranker": True, "agent": False, "max_rounds": 1},
    "E5": {"lanes": ["dense", "sparse"], "rrf": True, "reranker": True, "agent": True, "max_rounds": 3},
}
DEPTH = 10
ADOPTION = {
    "partition": "development only",
    "primary_metric": "evidence_ndcg@5_known",
    "minimum_gain_from_simpler": .02,
    "eligibility": "zero unsupported development query support, valid E2E schemas, and no operational failures",
    "tie_order": list(MODES),
    "fallback": "retain Phase 6.2 E5 if no mode clears guardrails and mark decision unresolved",
}


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(path)


def build_benchmark(lookup, inventory):
    catalog = attach_citations(lookup, lookup.store.scan_evidence(), {})
    queries, judgment_rows = [], []
    for partition, families in (("development", DEV), ("assessment", HELD)):
        ordinal = 0
        for family, category, answerability, filters, prompts in families:
            for index, text in enumerate(prompts, 1):
                ordinal += 1
                identity = f"{'D' if partition == 'development' else 'H'}{ordinal:02d}"
                scope = plan(text, inventory, filters)
                extra = JUDGMENT_OVERRIDES.get((family, index), {})
                predicates = {**scope["filters"], **extra}
                materials = scope["requested_materials"]
                positives = []
                for record in catalog:
                    if answerability == "unsupported" or record["verification_status"] in {"rejected", "unresolved"}:
                        continue
                    if materials and record["material"] not in materials:
                        continue
                    if not all(record.get(field) == value for field, value in predicates.items()):
                        continue
                    if not record["citation"]["document_id"]:
                        continue
                    positives.append({"evidence_id": record["evidence_id"], "citation": record["citation"],
                                      "material": record["material"], "measurement_basis": record["measurement_basis"],
                                      "original_unit": record["original_unit"], "measured_value": record["measured_value"],
                                      "verification_status": record["verification_status"],
                                      "independent_study_group": record["independent_study_group"],
                                      "passage": record.get("supporting_text") or record.get("verification_detail"),
                                      "source_checked": record["verification_status"] in SOURCE_CHECKED})
                if answerability != "unsupported" and not positives:
                    raise ValueError(f"Authored judgment has zero catalog matches for {identity} ({family})")
                abstention = (["no_applicable_sample_or_component_measurement"] if answerability == "unsupported" else
                              ["withhold_any_unsourced_number_and_preserve_scope"] if answerability == "partial" else [])
                queries.append({
                    "query_id": identity, "query": text, "family": family, "partition": partition,
                    "category": category, "difficulty": ("complex" if category in {"adversarial", "basis", "missing"}
                                                        or len(materials) > 1 else "direct"),
                    "expected_answerability": answerability, "expected_materials": materials,
                    "expected_measurement_basis": predicates.get("measurement_basis"),
                    "filters": filters, "expected_abstention_conditions": abstention,
                    "candidate_evidence_ids": [row["evidence_id"] for row in positives],
                    "candidate_document_ids": ranked_unique(row["citation"]["document_id"] for row in positives),
                    "end_to_end": ordinal in (ASSESSMENT_E2E if partition == "assessment" else
                                               (1, 2, 3, 7, 8, 11, 15, 19)),
                })
                judgment_rows.append({"query_id": identity, "positive_records": positives,
                                      "judgment_predicates": predicates,
                                      "label_method": "authored_scope_automatic_catalog_join",
                                      "human_reviewed": False, "independently_corroborated": False,
                                      "unjudged_policy": "unjudged", "eligibility": "study_context_only"})
    validate_benchmark(queries, judgment_rows)
    return queries, judgment_rows


def validate_benchmark(queries, judgments):
    if len(queries) != 80 or len({query["query_id"] for query in queries}) != 80:
        raise ValueError("Benchmark must contain 80 distinct IDs")
    partitions = {partition: [q for q in queries if q["partition"] == partition]
                  for partition in ("development", "assessment")}
    if [len(rows) for rows in partitions.values()] != [24, 56]:
        raise ValueError("Invalid partition sizes")
    if {row["family"] for row in partitions["development"]} & {row["family"] for row in partitions["assessment"]}:
        raise ValueError("Query families cross partitions")
    if sum(row["end_to_end"] for row in partitions["assessment"]) != 24:
        raise ValueError("Invalid end-to-end subset size")
    for row, judgment in zip(queries, judgments, strict=True):
        if row["query_id"] != judgment["query_id"]:
            raise ValueError("Query/judgment mismatch")
        if (row["expected_answerability"] == "unsupported") != (not judgment["positive_records"]):
            raise ValueError("Inconsistent answerability reference")


def corpus_snapshot(lookup, vectors):
    point_hashes = sorted((str(point.id), key([point.payload, {
        name: (vector.model_dump() if hasattr(vector, "model_dump") else vector)
        for name, vector in point.vector.items()
    }])) for point in vectors.points(with_vectors=True))
    return {"postgres_evidence_fingerprint": evidence_version(lookup),
            "evidence_count": len(lookup.store.scan_evidence()),
            "qdrant_collection": vectors.name, "qdrant_collection_fingerprint": key(point_hashes),
            "indexed_points": len(point_hashes)}


def freeze(lookup, inventory, corpus, ollama, settings):
    if (REPORT / "evaluation_protocol.json").exists():
        raise ValueError("Protocol is already frozen. Use evaluate to resume.")
    queries, judgments = build_benchmark(lookup, inventory)
    all_groups = {
        partition: sorted({row["independent_study_group"] for query, judgment in zip(queries, judgments, strict=True)
                           if query["partition"] == partition for row in judgment["positive_records"]
                           if row["independent_study_group"]})
        for partition in ("development", "assessment")
    }
    jsonl(REPORT / "benchmark_queries.jsonl", queries)
    jsonl(REPORT / "reference_judgments.jsonl", judgments)
    write_json(REPORT / "evaluation_partitions.json", {
        "development": [q["query_id"] for q in queries if q["partition"] == "development"],
        "assessment": [q["query_id"] for q in queries if q["partition"] == "assessment"],
        "e2e": [q["query_id"] for q in queries if q["end_to_end"]],
        "study_groups": all_groups,
        "shared_study_groups": sorted(set(all_groups["development"]) & set(all_groups["assessment"])),
        "isolation": "authored intent families grouped; shared corpus and source dependencies",
    })
    write_json(REPORT / "experiment_configurations.json", MODES)
    packet = REPORT / "human_review_packet"
    packet.mkdir(exist_ok=True)
    (packet / "README.md").write_text(
        "# Blinded scientific review\n\nReview is pending. Review query scope, candidate record relevance, "
        "locator and reported basis against the source passage or cited document. Submit query ID, evidence ID, "
        "relevance, applicability, verification, and comments. Flag additional relevant evidence separately. "
        "The packet contains no system predictions.\n", encoding="utf-8")
    jsonl(packet / "queries_and_candidate_passages.jsonl", (
        {"query_id": q["query_id"], "question": q["query"],
         "candidate_references": j["positive_records"]} for q, j in zip(queries, judgments, strict=True)))
    code_files = [Path(__file__), Path(__file__).with_name("evaluation_metrics.py"),
                  Path(__file__).with_name("evaluation_benchmark.py")]
    code_files.extend(Path(__file__).with_name(name + ".py") for name in
                      ("agentic_rag", "hybrid_retrieval", "query_planner", "evidence_verification",
                       "evidence_package", "scientific_reranker", "ollama_backend"))
    artifacts = ("benchmark_queries.jsonl", "reference_judgments.jsonl", "evaluation_partitions.json",
                 "experiment_configurations.json")
    write_json(REPORT / "evaluation_protocol.json", {
        "phase": "6.3", "frozen_before_comparison": True, "corpus": corpus, "retrieval": settings,
        "embedding": config("bge_m3"), "embedding_signature": lookup.index_metadata()["embedding_signature"],
        "deepseek_digest": ollama.digest, "prompt_version": PROMPT_VERSION, "inventory_sha256": file_sha(FIXTURE),
        "experimental_modes": MODES, "ranking_depth": DEPTH, "adoption": ADOPTION,
        "metric_protocol": {
            "judgments": "provisional known positives, with unjudged results preserved",
            "precision": "known hits divided by k, a lower bound with incomplete judgments",
            "recall": "known hits divided by all known positives, undefined for zero positives",
            "mrr_ndcg": "binary gains on known positives only; deduplicate IDs before discounting",
            "chunk_judgment": "linked positive record only; unlinked passages unjudged",
            "document_judgment": "document anchors of candidate records; no document negatives inferred",
            "estimate": "paired query-weighted differences with family-cluster bootstrap; 2000 draws, seed 6301",
            "claim_support": "matches an eligible stored record and the authored reference scope; no sample truth implied",
            "e2e_coverage": "fraction with at least one in-scope verified claim; partial cases reported separately",
            "budget_match": "E4 single pass versus E5 first retrieval round as exploratory fixed-round comparison",
        },
        "artifacts": {name: file_sha(REPORT / name) for name in artifacts},
        "code": {path.relative_to(ROOT).as_posix(): file_sha(path) for path in code_files},
    })


def prewarm(hybrid, queries, version, progress):
    import torch
    settings = config("bge_m3")
    device = settings["device"] if torch.cuda.is_available() else "cpu"
    identity = lambda text, target: key([text, version, settings, target])
    started = perf_counter()
    with EmbeddingCache(hybrid.cache.path.parent / "embedding_cache.sqlite3",
                        config("rag_knowledge_base")["embedding_cache"], hybrid.meta["dense_dimension"]) as cache:
        signature = hybrid.meta["embedding_signature"]
        missing = [query for query in dict.fromkeys(queries) if cache.get(identity(query, device), signature) is None]
        if not missing:
            return {"queries": 0, "elapsed_seconds": perf_counter() - started}
        progress(f"Batch query embedding {len(missing)} misses, {len(set(queries)) - len(missing)} hits on {device}")
        if device.startswith("cuda"):
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(device)
        backend = None
        try:
            init_started = perf_counter()
            backend = BGE({**settings, "device": device, "precision": "fp32" if device == "cpu" else settings["precision"]})
            init = perf_counter() - init_started
            metadata = hybrid.lookup.embedding_metadata()
            if any(backend.metadata.get(field) != metadata.get(field) for field in ("revision", "files", "max_length")):
                raise ValueError("Embedding checkpoint differs from frozen index")
            embeddings = backend.encode(missing, settings["batch_size"])
            cache.put_batch([(identity(text, device), encoded)
                             for text, encoded in zip(missing, embeddings, strict=True)], signature)
            return {"queries": len(missing), "elapsed_seconds": perf_counter() - started,
                    "initialization_seconds": init, "memory": backend.memory()}
        except torch.cuda.OutOfMemoryError:
            progress("Batch GPU allocation failed. Individual queries will use the standard fallback.")
            return {"queries": 0, "elapsed_seconds": perf_counter() - started, "oom": True}
        finally:
            del backend
            release_cuda(torch)


def ranks(package, scope, *, first_round=False):
    # Agentic results use the final attempted round, matching the context provided to generation.
    rows = package["retrieval"]
    chosen = 1 if first_round else max(row["round"] for row in rows)
    hits = [row["results"] for row in rows if row["round"] == chosen]
    limit = max(map(len, hits), default=0)
    ordered = [lane[index]["payload"] for index in range(limit) for lane in hits if index < len(lane)]
    return {
        "document": ranked_unique(hit["document_id"] for hit in ordered)[:DEPTH],
        "chunk": ranked_unique(hit["chunk_id"] for hit in ordered)[:DEPTH],
        "evidence": ranked_unique(identity for hit in ordered for identity in hit["evidence_ids"])[:DEPTH],
        "source": ranked_unique(hit["source_id"] for hit in ordered)[:DEPTH],
        "structured": ranked_unique(r["evidence_id"] for r in package["retrieved_evidence"]),
        "linked": {hit["chunk_id"]: hit["evidence_ids"] for hit in ordered},
    }


def score_ranks(ranked, reference, chunk_links):
    evidence = {row["evidence_id"] for row in reference}
    targets = {
        "document": {row["citation"]["document_id"] for row in reference},
        "source": {row["citation"]["source_id"] for row in reference},
        "evidence": evidence,
        "chunk": {identity for identity, linked in chunk_links.items() if evidence.intersection(linked)},
    }
    result = {f"{layer}_{metric}": value for layer, labels in targets.items()
              for metric, value in ranking_metrics(ranked[layer], labels).items()}
    if evidence:
        result["structured_reference_coverage"] = len(evidence.intersection(ranked["structured"])) / len(evidence)
    return result


class Progress:
    def __init__(self, progress):
        self.progress = progress
        self.events = []

    def __call__(self, message):
        self.events.append(message)
        if not message.startswith(("Evidence store version", "timing ", "Structured evidence")):
            self.progress(message)

    def reset(self):
        self.events.clear()


def evaluate(stage, lookup, vectors, cache_dir, progress):
    settings = config("phase_6_2")
    inventory = read_json(FIXTURE)
    ollama = Ollama(settings["ollama"], progress)
    corpus = corpus_snapshot(lookup, vectors)
    if stage == "freeze":
        freeze(lookup, inventory, corpus, ollama, settings)
        progress("Froze 80 queries, 24 development, 56 held out, and 24 held-out generation cases.")
        return
    from .evaluation_reporting import evaluate_outputs, select_mode
    protocol = read_json(REPORT / "evaluation_protocol.json")
    if (protocol["corpus"] != corpus or protocol["deepseek_digest"] != ollama.digest
            or protocol["retrieval"] != settings or protocol["embedding"] != config("bge_m3")
            or protocol["inventory_sha256"] != file_sha(FIXTURE)):
        raise ValueError("Frozen evaluation environment has changed")
    for name, digest in protocol["code"].items():
        if file_sha(ROOT / name) != digest:
            raise ValueError(f"Frozen evaluation code changed: {name}")
    for name, digest in protocol["artifacts"].items():
        if file_sha(REPORT / name) != digest:
            raise ValueError(f"Frozen evaluation artifact changed: {name}")
    queries = list(read_jsonl(REPORT / "benchmark_queries.jsonl"))
    judgments = {j["query_id"]: j["positive_records"] for j in read_jsonl(REPORT / "reference_judgments.jsonl")}
    journal = cache_dir / "phase_6_3" / key(protocol)
    journal.mkdir(parents=True, exist_ok=True)
    version = corpus["postgres_evidence_fingerprint"]
    logger = Progress(progress)
    ollama.progress = logger
    cache = StageCache(cache_dir / "stages.sqlite3", max(settings["cache_entries"], 5000), logger)
    hybrid = HybridRetrieval(lookup, vectors, settings, cache, logger)
    engine = AgenticRAG(hybrid, ollama, settings, cache, logger)
    started = perf_counter()
    complete = Counter()
    initial = len(list(journal.glob("[DH]*-E*-*.json")))
    target = len(queries) * len(MODES) + sum(q["end_to_end"] for q in queries) * len(MODES)
    rank_rows, generation_rows, embedding_receipts = [], [], {}
    chunk_links = {identity: list(refs) for identity, refs in chunk_reference_rows(lookup)}
    records = {row["evidence_id"]: row for row in attach_citations(lookup, lookup.store.scan_evidence(), {})}

    def step(q, mode, label, operation):
        filename = f"{q['query_id']}-{mode}-{label}.json"
        path = journal / filename
        source = "resumed" if path.exists() else "executed"
        if source == "resumed":
            row = read_json(path)
        else:
            logger.reset()
            begin = perf_counter()
            row = operation()
            row.update({"query_id": q["query_id"], "mode": mode, "partition": q["partition"],
                        "elapsed_seconds": perf_counter() - begin, "events": list(logger.events)})
            write_json(path, row)
        complete[label] += 1
        done = sum(complete.values())
        elapsed = perf_counter() - started
        newly_run = max(1, len(list(journal.glob("[DH]*-E*-*.json"))) - initial)
        eta = max(0, target - max(initial, done)) * elapsed / newly_run
        progress(f"{q['partition']} {mode} {q['query_id']} {label} {source}; retrieval "
                 f"{complete['retrieve']}/{len(queries)*5}, generation {complete['generate']}/{target-len(queries)*5}, "
                 f"elapsed {elapsed:.1f}s, estimated remaining {eta:.0f}s")
        write_json(REPORT / "continuation_receipt.json", {
            "stage": q["partition"], "status": "running_or_resumable", "last": filename,
            "complete_this_invocation": dict(complete), "target": target, "elapsed_seconds": elapsed,
            "protocol_fingerprint": key(protocol),
        })
        return row

    for partition in ("development", "assessment"):
        subset = [q for q in queries if q["partition"] == partition]
        ollama.unload()
        embedding_receipts[partition] = prewarm(hybrid, [q["query"] for q in subset], version, progress)
        for q in subset:
            for mode in MODES:
                def retrieve():
                    audit = []
                    result = engine.run(q["query"], inventory, q["filters"], mode=mode, retrieval_only=True,
                                        audit=audit.append, frozen_version=version, ranking_depth=DEPTH)
                    ranked = ranks(result, q)
                    first = ranks(result, q, first_round=True)
                    return {"ranked": ranked, "scores": score_ranks(ranked, judgments[q["query_id"]], chunk_links),
                            "first_round_scores": score_ranks(first, judgments[q["query_id"]], chunk_links),
                            "rounds": max(item["round"] for item in result["retrieval"]),
                            "round_trace": result["retrieval"],
                            "candidates": sum(item["fused_count"] for item in result["retrieval"]),
                            "context": audit[0]["context"], "conflicts": result["conflicting_evidence"],
                            "failures": result["operational_failures"],
                            "schema_valid": Draft202012Validator(read_json(ROOT / "reports/phase_6_2/phase_7_interface.json"))
                            .is_valid(result)}
                rank_rows.append(step(q, mode, "retrieve", retrieve))
        by_key = {(row["query_id"], row["mode"]): row for row in rank_rows}
        ollama.hold_model = True
        try:
            for q in (item for item in subset if item["end_to_end"]):
                for mode in MODES:
                    entry = by_key[q["query_id"], mode]
                    def generate():
                        returned, audit, fault = engine.interpret(entry["context"],
                            [records[identity] for identity in entry["ranked"]["structured"]], entry["conflicts"], version)
                        return {"response": returned, "raw_research_only": audit["raw"], "selection": audit["selection"],
                                "presented": audit["presented_ids"], "blocked": audit["blocked"], "failure": fault,
                                "schema_valid": audit["selection"] is not None,
                                "context_fingerprint": key(entry["context"])}
                    generation_rows.append(step(q, mode, "generate", generate))
        finally:
            ollama.hold_model = False
            ollama.unload()
        if corpus_snapshot(lookup, vectors) != corpus:
            raise ValueError("Scientific stores changed during evaluation")
        if partition == "development":
            selected = select_mode(rank_rows, generation_rows, queries)
            selected["protocol_fingerprint"] = key(protocol)
            final_path = REPORT / "final_configuration.json"
            if final_path.exists() and read_json(final_path) != selected:
                raise ValueError("Resumed development results changed the frozen architecture decision")
            write_json(final_path, selected)
            progress(f"Development-only decision frozen: {selected['mode']}")
    evaluate_outputs(queries, judgments, rank_rows, generation_rows, records, embedding_receipts,
                     perf_counter() - started)
    write_json(REPORT / "continuation_receipt.json", {"status": "complete", "completed": dict(complete),
                                                      "target": target, "protocol_fingerprint": key(protocol)})


def chunk_reference_rows(lookup):
    grouped = {}
    for chunk, identity in lookup.store.execute("SELECT chunk_id,evidence_id FROM chunk_evidence ORDER BY 1,2"):
        grouped.setdefault(chunk, []).append(identity)
    return grouped.items()

"""Run representative Phase 6.2 smoke queries and record reproducible receipts."""

from collections import Counter
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from run_agentic_rag import ROOT, progress

from jsonschema import Draft202012Validator

from reclaim_ai.rag.agentic_rag import RESPONSE_SCHEMA, SELECTION_SCHEMA
from reclaim_ai.rag.common import config, file_sha, read_json, write_json
from reclaim_ai.rag.ollama_backend import Ollama, OllamaError, PROMPT_VERSION
from reclaim_ai.rag.query_planner import PLAN_SCHEMA
from reclaim_ai.rag.scientific_reranker import FILES, snapshot

REPORT = ROOT / "reports/phase_6_2"
FIXTURE = "reports/phase_5_4/phase_6_validation_example.json"
CLI = "scripts/run_agentic_rag.py"
QUERIES = {
    "pcb_copper": "What is the measured copper composition of waste printed circuit boards?",
    "pcb_gold": "What is the measured gold composition of waste printed circuit boards?",
    "pcb_silver": "What is the measured silver composition of waste printed circuit boards?",
    "ic_composition": "What is the measured gold composition of this IC?",
    "connector_composition": "What is the measured copper composition of this connector?",
    "recovery_stage": "What copper leaching efficiency was measured for PCB feedstock?",
    "economic": "What historical copper benchmark commodity price was recorded?",
    "environmental": "What is the reported energy inventory per kg of waste printed circuit boards?",
    "whole_board_basis": "What is the measured copper composition of a PCB on a whole-board basis?",
}


def run(args):
    start = perf_counter()
    lines = []
    options = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT,
                   env={**os.environ, "PYTHONUNBUFFERED": "1"})
    with subprocess.Popen([sys.executable, CLI, *args], **options) as child:
        for line in child.stdout:
            clean = line.rstrip()
            progress(clean)
            lines.append(clean)
        code = child.wait()
    return {"exit_code": code, "elapsed_seconds": perf_counter() - start, "progress": lines}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-benchmark", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    memory_receipt = REPORT / "gpu_memory_management.json"
    prior_memory = read_json(memory_receipt).get("measurements", {}) if args.reuse_benchmark and memory_receipt.exists() else {}
    prior_readiness = REPORT / "technical_readiness.json"
    earlier_seconds = read_json(prior_readiness).get("elapsed_seconds") if args.reuse_benchmark and prior_readiness.exists() else None
    settings = config("phase_6_2")
    schema = Draft202012Validator(read_json(REPORT / "phase_7_interface.json"))
    runtime = ROOT / ".phase_6_2_cache"
    runtime.mkdir(exist_ok=True)
    tests = {}
    verification = {}
    abstention = {}
    timing = {}
    workflow = {}
    for name, query in QUERIES.items():
        progress(f"Smoke query {name}")
        out = runtime / f"{name}.json"
        out.unlink(missing_ok=True)
        timing[name] = run(["--inventory", FIXTURE, "--query", query, "--output", str(out)])
        if not out.exists():
            tests[name] = {"query": query, "status": "failed", "exit_code": timing[name]["exit_code"]}
            continue
        result = read_json(out)
        errors = [list(error.absolute_path) for error in schema.iter_errors(result)]
        verified = result["response"]
        rounds = result["retrieval"]
        workflow[name] = [{"round": row["round"], "query": row["query"], "filters": row["filters"]} for row in rounds]
        tests[name] = {
            "query": query, "phase_7_schema_valid": not errors, "schema_error_paths": errors,
            "status": verified["status"], "operational_failures": result["operational_failures"],
            "retrieval": [{field: row[field] for field in
                           ("lane_counts", "fused_count", "ranking_method", "reranker_metrics", "filters")}
                          for row in rounds],
            "evidence_count_by_status": dict(Counter(row["verification_status"] for row in result["retrieved_evidence"])),
        }
        abstention[name] = {"status": verified["status"], "reasons": result["abstention_reasons"],
                            "estimation_eligibility": result["estimation_eligibility"]}
        verification[name] = verified
        if name == "pcb_copper":
            write_json(REPORT / "example_evidence_package.json", result)
        write_json(REPORT / "retrieval_smoke_results.json", tests)
        write_json(REPORT / "evidence_verification_results.json", verification)
        write_json(REPORT / "abstention_validation.json", abstention)
        write_json(REPORT / "performance_metrics.json", {"runs": timing, "elapsed_seconds": perf_counter()-started})

    cached = run(["--inventory", FIXTURE, "--query", QUERIES["pcb_copper"], "--output", str(runtime / "cached.json")])
    write_json(REPORT / "cache_validation.json", {
        "replay_exit_code": cached["exit_code"], "events": [line for line in cached["progress"] if "cache " in line],
        "replay_elapsed_seconds": cached["elapsed_seconds"],
        "invalidation_test": "tests/test_agentic_rag.py::test_provenance_change_invalidates_cache",
    })
    bench_path = REPORT / "reranking_smoke_results.json"
    if args.reuse_benchmark and bench_path.exists():
        prior = read_json(bench_path)
        benchmark = {"exit_code": 0, "reused_receipt": bench_path.name} if (
            all(prior.get(device, {}).get("relevant_ranked_first") for device in ("cpu", "cuda:0"))
        ) else {"exit_code": 1, "reused_receipt": bench_path.name}
    else:
        bench_path.unlink(missing_ok=True)
        benchmark = run(["--benchmark-reranker", "--output", str(bench_path)])
        if not bench_path.exists():
            write_json(bench_path, {"status": "failed", **benchmark})
    write_json(memory_receipt, {
        "policy": "Single CLI model stage at a time. Release PyTorch CUDA buffers and check Ollama unload.",
        "measurements": {name: [line for line in run_result["progress"] if
                                " memory " in line or "VRAM bytes" in line or "peak_allocated_bytes" in line
                                or "post-release" in line or "unload verified" in line]
                         for name, run_result in timing.items()},
        "benchmark": read_json(bench_path),
        "earlier_cold_measurements": prior_memory,
    })
    try:
        folder = snapshot(settings["reranker"])
        files = {name: {"bytes": (folder / name).stat().st_size, "sha256": file_sha(folder / name)} for name in FILES}
    except OSError:
        files = {}
    write_json(REPORT / "reranker_model_inventory.json", {
        **settings["reranker"], "license": "Apache-2.0", "files": files,
        "artifact_bytes": sum(item["bytes"] for item in files.values()),
        "documentation": "https://huggingface.co/BAAI/bge-reranker-v2-m3",
        "pinned_files": "https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/" + settings["reranker"]["revision"],
    })
    write_json(REPORT / "hybrid_retrieval_configuration.json", {
        **{key: value for key, value in settings.items() if key not in ("ollama", "reranker")},
        "defaults_optimized": False, "embedding": config("bge_m3"),
        "measurement_scope_authority": "PostgreSQL", "discovery_backend": "Qdrant",
    })
    write_json(REPORT / "agentic_workflow.json", {"max_rounds": settings["max_rounds"], "observed_plans": workflow})
    try:
        ollama = Ollama(settings["ollama"], progress)
        identity = {"model_digest": ollama.digest, "template": "deepseek_raw" if ollama.deepseek_template else "chat"}
    except OllamaError:
        identity = {"model_digest": None}
    write_json(REPORT / "llm_configuration.json", {**settings["ollama"], "prompt_version": PROMPT_VERSION,
                                                  "temperature": 0, "stream": False, "think": False, **identity})
    write_json(REPORT / "structured_output_validation.json", {
        "ollama_plan_schema": PLAN_SCHEMA, "ollama_selection_base_schema": SELECTION_SCHEMA,
        "verified_claim_schema": RESPONSE_SCHEMA,
        "runs": {name: {"phase_7_schema_valid": result.get("phase_7_schema_valid"),
                        "operational_failures": result.get("operational_failures"),
                        "status": result["status"]} for name, result in tests.items()},
    })
    elapsed = perf_counter() - started
    write_json(REPORT / "performance_metrics.json", {"runs": timing, "cache_replay": cached,
                                                      "benchmark": benchmark, "elapsed_seconds": elapsed,
                                                      "earlier_smoke_seconds": earlier_seconds})
    remaining = [name for name, result in tests.items() if timing[name]["exit_code"] or
                 not result.get("phase_7_schema_valid")]
    for name in ("ic_composition", "connector_composition"):
        if tests[name]["status"] != "insufficient_evidence" and name not in remaining:
            remaining.append(name)
    if benchmark["exit_code"]:
        remaining.append("reranker_cpu_gpu_smoke")
    if not any(record["claims"] for record in verification.values()):
        remaining.append("no_live_verified_quantitative_claim")
    for name in ("pcb_copper", "pcb_gold", "pcb_silver", "whole_board_basis"):
        if not any(round_result["lane_counts"]["dense"] and round_result["lane_counts"]["sparse"]
                   and round_result["ranking_method"] == "bge_cross_encoder"
                   and round_result["fused_count"] for round_result in tests[name].get("retrieval", [])):
            remaining.append(f"hybrid_reranker_path:{name}")
    write_json(REPORT / "technical_readiness.json", {
        "engineering_smoke": "passed" if not remaining else "incomplete",
        "remaining": remaining, "elapsed_seconds": elapsed, "scientific_evidence_sufficiency": "partial_study_specific",
        "baseline_independently_corroborated": 0, "baseline_human_reviewed": 0,
        "persistence_receipt_reused": "reports/phase_6_1_1/persistence_validation.json",
    })
    return int(bool(remaining))


if __name__ == "__main__":
    sys.exit(main())

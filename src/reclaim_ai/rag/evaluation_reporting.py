"""Derive Phase 6.3 reports from frozen labels and executed predictions."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
from statistics import mean

from jsonschema import Draft202012Validator

from .common import ROOT, read_json, write_json
from .evaluation_metrics import aggregate, paired, timing_summary
from .evidence_verification import check_claim, claim_template, verify_response


def scope_counts(row, q, references, records, *, raw=False):
    claims = row["raw_research_only"]["claims"] if raw else row["response"]["claims"]
    known = {ref["evidence_id"] for ref in references}
    expected = set(q["expected_materials"])
    reasons = Counter()
    supported = []
    for claim in claims:
        error = check_claim(claim, {identity: records[identity] for identity in row["presented"] if identity in records})
        if error:
            reasons[error] += 1
        elif claim["evidence_id"] not in known:
            reasons["outside_authored_reference_scope"] += 1
        else:
            supported.append(claim)
    represented = {claim["material"] for claim in supported}
    citations = sum(count for reason, count in reasons.items()
                    if reason in {"unknown_or_out_of_scope_evidence", "mismatched_document_id",
                                  "mismatched_source_id", "mismatched_source_page", "incomplete_measurement_or_citation"})
    return {"claims": len(claims), "supported": len(supported), "unsupported": len(claims)-len(supported),
            "invalid_citations": citations, "reasons": dict(reasons),
            "coverage": len(represented & expected) / len(expected) if expected else float(bool(supported)),
            "supported_ids": sorted({claim["evidence_id"] for claim in supported})}


def select_mode(rank_rows, generation_rows, queries):
    from .evaluation import ADOPTION, MODES
    lookup = {q["query_id"]: q for q in queries}
    summary = {}
    for mode in MODES:
        candidates = [row for row in rank_rows if row["mode"] == mode and row["partition"] == "development"]
        responses = [row for row in generation_rows if row["mode"] == mode and row["partition"] == "development"]
        scored = [row["scores"]["evidence_ndcg@5_known"] for row in candidates
                  if "evidence_ndcg@5_known" in row["scores"]]
        false_support = sum(bool(row["response"]["claims"]) for row in responses
                            if lookup[row["query_id"]]["expected_answerability"] == "unsupported")
        summary[mode] = {"evidence_ndcg@5_known": mean(scored) if scored else None, "n": len(scored),
                         "unsupported_query_support": false_support,
                         "eligible": bool(scored and responses) and not false_support and
                         all(row["schema_valid"] and not row["failure"] for row in responses) and
                         all(not row["failures"] for row in candidates)}
    chosen = None
    for mode, row in summary.items():
        if not row["eligible"]:
            continue
        if chosen is None or row["evidence_ndcg@5_known"] - summary[chosen]["evidence_ndcg@5_known"] >= ADOPTION["minimum_gain_from_simpler"]:
            chosen = mode
    return {"mode": chosen or "E5", "guardrails_met": chosen is not None,
            "release_identity": {"E1": "reclaim-dense-rag-v1", "E2": "reclaim-sparse-rag-v1",
                                 "E3": "reclaim-hybrid-rag-v1", "E4": "reclaim-reranked-hybrid-rag-v1",
                                 "E5": "reclaim-agentic-rag-v1"}[chosen or "E5"],
            "selection_partition": "development", "criteria": ADOPTION, "development_evidence": summary,
            "configuration": MODES[chosen or "E5"], "settings": read_json(ROOT / "reports/phase_6_3/evaluation_protocol.json")["retrieval"]}


def csv_rows(path, rows):
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def synthetic_verification(records):
    authentic = next(row for row in records.values() if row["verification"]["source_checked"]
                       and row["citation"]["document_id"] and row["measurement_basis"])
    baseline = claim_template(authentic)
    rejected = next(row for row in records.values() if row["verification_status"] == "rejected")
    faults = {
        "valid_control": (baseline, False),
        "invented_evidence": ({**baseline, "evidence_id": "invented"}, False),
        "invented_citation": ({**baseline, "document_id": "invented"}, False),
        "invented_page": ({**baseline, "source_page": 9999}, False),
        "invented_number": ({**baseline, "measured_value": "100000009"}, False),
        "wrong_material": ({**baseline, "material": "Pb"}, False),
        "wrong_unit": ({**baseline, "original_unit": "incorrect unit"}, False),
        "wrong_basis": ({**baseline, "measurement_basis": "mass of an individual component"}, False),
        "wrong_component": ({**baseline, "component_identity": "invented marking"}, False),
        "extraction_as_final": ({**baseline, "metric": "final_recovery_yield"}, False),
        "sample_specific_transfer": (baseline, True),
        "rejected_evidence": (claim_template(rejected), False),
    }
    outcomes = []
    for case, (claim, blocked) in faults.items():
        result = verify_response({"claims": [claim], "conflicts": [], "missing_evidence": False},
                                 [authentic, rejected], [], blocked, set(records))
        outcomes.append({"case": case, "raw_claim_count": 1, "verified_claim_count": len(result["claims"]),
                         "verification": result, "synthetic": True})
    return outcomes


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


def summarize_generation(rows, queries, refs, records):
    details = []
    for row in rows:
        q = queries[row["query_id"]]
        references = refs[q["query_id"]]
        before = scope_counts(row, q, references, records, raw=True)
        after = scope_counts(row, q, references, records)
        details.append({"query_id": row["query_id"], "mode": row["mode"], "partition": row["partition"],
                        "answerability": q["expected_answerability"], "schema_valid": row["schema_valid"],
                        "blocked": row["blocked"], "before": before, "after": after,
                        "status": row["response"]["status"], "failure": row["failure"],
                        "verifier_reasons": row["response"]["invalid_claim_reasons"]})
    summaries = {}
    for mode in ("E1", "E2", "E3", "E4", "E5"):
        held = [row for row in details if row["mode"] == mode and row["partition"] == "assessment"]
        supported = [row for row in held if row["answerability"] == "supported"]
        partial = [row for row in held if row["answerability"] == "partial"]
        unsupported = [row for row in held if row["answerability"] == "unsupported"]
        valid = lambda rows: [row for row in rows if row["schema_valid"]]
        claims = sum(row["after"]["claims"] for row in held)
        summaries[mode] = {
            "structured_output_valid": rate(len(valid(held)), len(held)),
            "invalid_citation_rate": rate(sum(row["after"]["invalid_citations"] for row in held), claims),
            "unsupported_claim_rate": rate(sum(row["after"]["unsupported"] for row in held), claims),
            "source_record_supported_rate": rate(
                sum(row["after"]["claims"] - row["after"]["invalid_citations"]
                    for row in held), claims),
            "supported_answer_coverage": rate(sum(bool(row["after"]["supported"]) for row in supported), len(supported)),
            "complete_material_coverage": rate(sum(row["after"]["coverage"] == 1 for row in supported), len(supported)),
            "incorrect_abstention": rate(sum(not row["after"]["claims"] for row in valid(supported)), len(valid(supported))),
            "appropriate_abstention": rate(sum(not row["after"]["claims"] for row in valid(unsupported)), len(valid(unsupported))),
            "false_support": rate(sum(bool(row["after"]["claims"]) for row in unsupported), len(unsupported)),
            "partial_answer_coverage": rate(sum(bool(row["after"]["supported"]) for row in partial), len(partial)),
            "partial_withheld_quantitative": rate(sum(not row["after"]["claims"] for row in valid(partial)), len(valid(partial))),
            "answerability_confusion": {
                name: {"answered": sum(bool(row["after"]["claims"]) for row in subset),
                       "abstained": sum(not row["after"]["claims"] for row in valid(subset)),
                       "operational_failure": len(subset) - len(valid(subset))}
                for name, subset in (("supported", supported), ("partial", partial), ("unsupported", unsupported))
            },
        }
    return summaries, details


def performance(rank_rows, generation_rows, embeddings, elapsed):
    by_mode = {}
    for mode in ("E1", "E2", "E3", "E4", "E5"):
        retrieve = [row for row in rank_rows if row["mode"] == mode and row["partition"] == "assessment"]
        generate = [row for row in generation_rows if row["mode"] == mode and row["partition"] == "assessment"]
        timings = defaultdict(list)
        for row in retrieve + generate:
            for event in row["events"]:
                if event.startswith("timing "):
                    _, stage, seconds = event.split()
                    timings[stage].append(float(seconds))
        warm = [r["elapsed_seconds"] for r in retrieve if not any("cache hit" in e for e in r["events"])]
        reused = [r["elapsed_seconds"] for r in retrieve if any("cache hit" in e for e in r["events"])]
        by_query = {row["query_id"]: row for row in retrieve}
        amortized = [row["elapsed_seconds"] + by_query[row["query_id"]]["elapsed_seconds"] for row in generate]
        events = [event for row in retrieve + generate for event in row["events"]]
        by_mode[mode] = {
            "observed_retrieval_cache_reuse": timing_summary(reused),
            "observed_retrieval_without_recorded_hit": timing_summary(warm),
            "generation_observed_mixed_cache": timing_summary([r["elapsed_seconds"] for r in generate]),
            "staged_e2e_observed_mixed_cache": timing_summary(amortized),
            "stage_timings_mixed_cache": {name: timing_summary(values) for name, values in timings.items()},
            "rounds": dict(Counter(row["rounds"] for row in retrieve)),
            "fused_candidates_total": sum(row["candidates"] for row in retrieve),
            "logical_llm_requests": sum("ollama cache " in e for e in events),
            "actual_llm_generations": sum(e.startswith("Ollama ") and e.endswith(" started") for e in events),
            "cache_hits": sum(" cache hit" in e for e in events), "cache_misses": sum(" cache miss" in e for e in events),
            "ollama_peak_reported_vram_bytes": max((int(match[1]) for e in events
                                                   if (match := re.search(r"VRAM bytes (\d+)", e))), default=None),
        }
    return {"assessment_by_mode": by_mode, "embedding_batches": embeddings,
            "invocation_elapsed_seconds": elapsed, "latency_note": (
                "Staged E2E sums measured retrieval and generation for paired queries. Shared cache order and "
                "holder batches affect observed latency. These are throughput observations under the recorded schedule."),
            "phase_6_2_gpu_receipt": read_json(ROOT / "reports/phase_6_2/reranking_smoke_results.json")}


def evaluate_outputs(queries, judgments, rank_rows, generation_rows, records, embeddings, elapsed):
    from .evaluation import REPORT, jsonl, MODES

    q_by_id = {q["query_id"]: q for q in queries}
    held = [row for row in rank_rows if row["partition"] == "assessment"]
    families = {q["query_id"]: q["family"] for q in queries}
    metrics = {}
    flat = []
    for mode in MODES:
        rows = [row for row in held if row["mode"] == mode]
        groups = defaultdict(list)
        for row in rows:
            q = q_by_id[row["query_id"]]
            for group in (("overall", "all"), ("category", q["category"]), ("difficulty", q["difficulty"]),
                          ("answerability", q["expected_answerability"]),
                          *(("material", m) for m in q["expected_materials"] or ["unspecified"])):
                groups[group].append(row["scores"])
        metrics[mode] = {f"{dimension}:{group}": aggregate(values)
                         for (dimension, group), values in groups.items()}
        unsupported = [row for row in rows if not judgments[row["query_id"]]]
        metrics[mode]["zero_positive_queries"] = {
            "n": len(unsupported),
            "returned_vector_evidence": sum(bool(row["ranked"]["evidence"]) for row in unsupported),
            "returned_structured_records": sum(bool(row["ranked"]["structured"]) for row in unsupported),
            "interpretation": "potential out-of-application context, not proof of a false scientific assertion",
        }
        for (dimension, group), values in groups.items():
            for name, outcome in aggregate(values).items():
                flat.append({"experiment": mode, "stratum": dimension, "group": group, "metric": name, **outcome})
    write_json(REPORT / "retrieval_metrics.json", metrics)
    csv_rows(REPORT / "retrieval_metrics.csv", flat)
    comparisons = []
    for left, right in (("E1", "E3"), ("E2", "E3"), ("E3", "E4"), ("E4", "E5"), ("E4", "E5:first")):
        for metric in ("document_ndcg@5_known", "evidence_ndcg@5_known", "evidence_recall@5_known", "evidence_mrr"):
            def values(mode):
                code, _, first = mode.partition(":")
                field = "first_round_scores" if first else "scores"
                return {row["query_id"]: row[field][metric] for row in held
                        if row["mode"] == code and metric in row[field]}
            comparisons.append({"left": left, "right": right, "metric": metric, "primary": ":" not in right,
                                **paired(values(left), values(right), families)})
    write_json(REPORT / "statistical_comparisons.json", {"comparisons": comparisons, "resamples": 2000,
               "seed": 6301, "qualification": "conditional on observed families and incomplete provisional labels"})
    csv_rows(REPORT / "ablation_results.csv", comparisons)
    summary, details = summarize_generation(generation_rows, q_by_id, judgments, records)
    natural = [row for row in details if row["partition"] == "assessment" and row["schema_valid"]]
    measurements = {}
    for stage in ("before", "after"):
        claims = sum(row[stage]["claims"] for row in natural)
        measurements[stage] = {name: rate(sum(row[stage][name] for row in natural), claims)
                               for name in ("unsupported", "invalid_citations")}
        measurements[stage]["reasons"] = dict(sum((Counter(row[stage]["reasons"]) for row in natural), Counter()))
    measurements["incorrectly_rejected_reference_valid_claims"] = sum(
        len(set(row["before"]["supported_ids"]) - set(row["after"]["supported_ids"])) for row in natural)
    measurements["experimental_outputs"] = len(natural)
    synthetic = synthetic_verification(records)
    write_json(REPORT / "verification_ablation.json", {"natural": measurements, "synthetic": synthetic})
    write_json(REPORT / "end_to_end_metrics.json", summary)
    write_json(REPORT / "hallucination_evaluation.json", {"natural": measurements,
                "synthetic_fixture_count": len(synthetic), "claim_level": "outside authored scope or inconsistent with stored record",
                "sample_specific_eligibility": "every evaluation evidence package is ineligible pending sample applicability"})
    write_json(REPORT / "abstention_evaluation.json", {
        mode: {field: result[field] for field in ("appropriate_abstention", "incorrect_abstention", "false_support",
                                                 "supported_answer_coverage", "partial_answer_coverage",
                                                 "partial_withheld_quantitative", "answerability_confusion")}
        for mode, result in summary.items()})
    write_json(REPORT / "performance_metrics.json", performance(rank_rows, generation_rows, embeddings, elapsed))
    errors = []
    bad_generation = {(row["query_id"], row["mode"]): row for row in details if row["partition"] == "assessment"}
    for row in held:
        qid = row["query_id"]
        labels = [ref["evidence_id"] for ref in judgments[qid]]
        best = row["scores"].get("evidence_recall@5_known")
        flags = []
        if labels and not best:
            flags.append("known_evidence_missing_from_top_5")
        if labels and not any(item in labels for item in row["ranked"]["structured"]):
            flags.append("structured_scope_missed_authored_reference")
        if not labels and not row["ranked"]["structured"]:
            flags.append("knowledge_gap")
        if details_row := bad_generation.get((qid, row["mode"])):
            if details_row["failure"] or not details_row["schema_valid"]:
                flags.append("schema_or_generation_failure")
            if details_row["after"]["unsupported"]:
                flags.append("claims_outside_authored_scope")
            if details_row["answerability"] == "supported" and not details_row["after"]["claims"]:
                flags.append("over_abstention")
            flags.extend(details_row["verifier_reasons"])
        if flags:
            errors.append({"query_id": qid, "mode": row["mode"], "flags": flags,
                           "reference_evidence_ids": labels, "retrieved_evidence_ids": row["ranked"]["evidence"]})
    write_json(REPORT / "error_analysis.json", {"cases": errors})
    jsonl(REPORT / "retrieval_predictions.jsonl", ({k: v for k, v in row.items() if k not in {"context", "events"}}
                                                  for row in rank_rows))
    jsonl(REPORT / "end_to_end_predictions_RESEARCH_ONLY.jsonl", generation_rows)
    jsonl(REPORT / "generation_assessments.jsonl", details)
    original_schema = read_json(ROOT / "reports/phase_6_2/phase_7_interface.json")
    Draft202012Validator(original_schema).validate(read_json(ROOT / "reports/phase_6_2/example_evidence_package.json"))
    write_json(REPORT / "phase_7_interface.json", original_schema)
    write_json(REPORT / "phase_6_completion.json", {
        "evaluation_runs_complete": len(rank_rows) == 400 and len(generation_rows) == 160,
        "assessment_retrieval_runs": len(held), "assessment_generation_runs": len(details) - 40,
        "observed_operational_failures": sum(bool(row["failures"]) for row in rank_rows) +
        sum(not row["schema_valid"] for row in generation_rows),
        "phase_7_schema_validation": all(row["schema_valid"] for row in rank_rows),
        "human_review": "pending", "independent_scientific_corroboration": "absent",
        "engineering_elapsed_seconds_this_invocation": elapsed,
    })

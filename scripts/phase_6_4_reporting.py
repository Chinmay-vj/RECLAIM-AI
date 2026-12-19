"""Phase 6.4 measurement coverage, readiness and local review export."""

from collections import Counter, defaultdict
import csv
import json

from reclaim_ai.rag.common import canonical, read_json, write_json
from reclaim_ai.rag.knowledge_base import coverage
from reclaim_ai.rag.evidence_verification import SOURCE_CHECKED
from reclaim_ai.rag.scientific_request import BASIS_AGGREGATION
from reclaim_ai.rag.unit_normalization import normalize


def scope_report(report):
    write_json(report / "scientific_scope.json", {
        "materials": ["Cu", "Au", "Ag"],
        "in_scope": ["complete PCB assemblies", "bare substrates", "pooled PCB assemblies", "pooled electronic components",
                     "individual measured components", "explicitly defined component-category specimens"],
        "supported_study_targets": ["whole PCB", "bare substrate", "PCB feedstock", "component pools",
                                    "named experimentally assayed fractions"],
        "detector_categories": ["Resistor", "Capacitor", "Electrolytic Capacitor", "IC", "Inductor", "Diode",
                                "LED", "Transistor", "Oscillator", "Connector", "Switch/Button", "Other", "Marker"],
        "component_limit": "Categories are evidence search targets. Even an actual named category assay applies only "
                           "to its study population. Pins are separate from complete connectors. Marker and Other "
                           "are excluded from composition estimation.",
        "distinct_quantities": ["study population composition", "category composition", "individual composition",
                                "sample-specific composition", "absolute material mass", "recoverable material mass"],
        "sample_estimation": "Blocked pending verified physical measurements and population applicability.",
        "budget": {"publication_leads": 14, "document_limit_bytes": 16777216, "metadata_timeout_seconds": 8,
                   "document_timeout_seconds": 12, "discovery_target_groups": [15, 25], "target_records": [200, 350]},
    })


def aggregation(row):
    return row.get("entity_aggregation") or BASIS_AGGREGATION.get(row["measurement_basis"]) or "unknown"


def matrix(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["material"] or "none", aggregation(row), row["component_category"] or "",
                row["measurement_basis"] or "unspecified")].append(row)
    output = []
    for (material, entity, component, basis), group in sorted(groups.items()):
        usable = [r for r in group if r["verification_status"] in SOURCE_CHECKED and r["measured_value"] is not None]
        output.append({"material": material, "aggregation": entity, "component_category": component, "basis": basis,
                       "records": len(group), "source_checked_quantitative": len(usable),
                       "provisional_study_groups": len({r["independent_study_group"] for r in usable
                                                        if r["independent_study_group"]}),
                       "human_reviewed": sum(r["verification_status"] == "human_reviewed" for r in group),
                       "original_units": sorted({r["original_unit"] for r in group if r["original_unit"]}),
                       "analytical_methods": sorted({r["measurement_method"] for r in group if r["measurement_method"]}),
                       "sample_populations": sorted({r["sample_population"] for r in group if r.get("sample_population")}),
                       "uncertainty_types": sorted({r["uncertainty_type"] for r in group if r["uncertainty_type"]}),
                       "sample_sizes": sorted({str(r["sample_size"]) for r in group if r["sample_size"] is not None}),
                       "applicability_limitations": sorted({item for r in group for item in r["applicability_constraints"]}),
                       "missing": [label for label, condition in (
                           ("source_checked_quantitative", not usable), ("human_review", not any(
                               r["verification_status"] == "human_reviewed" for r in group)),
                           ("sample_size", all(r["sample_size"] is None for r in group)),
                           ("uncertainty", all(r["uncertainty_type"] is None for r in group))) if condition]})
    return output


def baseline_reports(report, baseline, root):
    archive = read_json(root / "reports/phase_6_3_3/incorrect_abstention_analysis.json")
    write_json(report / "baseline_coverage.json", {
        "records": len(baseline), "coverage": coverage(baseline), "matrix": matrix(baseline),
    })
    write_json(report / "scientific_gap_analysis.json", {
        "baseline_abstentions": archive["baseline"], "cases": archive["per_query"],
        "priorities": ["named components with bulk methods and clear populations", "PCB studies with sampling uncertainty",
                       "comparable final recovery denominators", "costs by plant boundary", "comparable LCA functional units"],
        "historical_judgments_modified": False,
        "limitations": "Physical sample mass, identity and composition cannot be measured by this software-only phase.",
    })


def summary(rows):
    return {"total": len(rows), "status": dict(Counter(r["verification_status"] for r in rows)),
            "quantitative_source_checked": sum(r["verification_status"] in SOURCE_CHECKED and r["measured_value"] is not None
                                              for r in rows),
            "groups": len({r["independent_study_group"] for r in rows if r["independent_study_group"]
                           and r["source_type"] == "primary_research"}),
            "censored_or_unquantified": sum(bool(r.get("censoring")) for r in rows)}


def candidate_pairs(rows):
    # Compare only matching documented analytical and sample strata across publications.
    grouped = defaultdict(list)
    for row in rows:
        if (row["verification_status"] in SOURCE_CHECKED and row["normalized_value"] is not None
                and row.get("sample_population") and row["measurement_method"] and row["material"]):
            grouped[(row["material"], aggregation(row), row["measurement_basis"], row["sample_population"],
                     row["measurement_method"], row["normalized_unit"], canonical(row["experimental_conditions"]))].append(row)
    pairs = []
    for values in grouped.values():
        for position, left in enumerate(values):
            for right in values[position+1:]:
                if left["independent_study_group"] != right["independent_study_group"]:
                    pairs.append({"left_id": left["evidence_id"], "right_id": right["evidence_id"],
                                  "normalized_values": [left["normalized_value"], right["normalized_value"]],
                                  "status": "provisional_comparison_needs_review"})
    return pairs


def review_packet(report, rows, pairs):
    fields = ("evidence_id", "doi", "material", "normalized_unit", "measured_value", "original_unit",
              "measurement_basis", "entity_aggregation", "component_category", "measurement_method", "sample_population",
              "source_locator", "citation", "uncertainty_type", "uncertainty_value", "applicability_constraints", "verification_status")
    pair_map = defaultdict(list)
    for pair in pairs:
        pair_map[pair["left_id"]].append(pair["right_id"])
        pair_map[pair["right_id"]].append(pair["left_id"])
    priority = {"material_composition": 0, "recovery": 2, "economic": 3, "environmental": 4}
    data = [{**{name: row.get(name) for name in fields}, "candidate_corroboration_ids": pair_map[row["evidence_id"]]}
            for row in sorted(rows, key=lambda row: (priority.get(row["evidence_category"], 5),
                                                    not bool(row["component_category"]), row["evidence_id"]))]
    packet = report / "human_review_packet"
    packet.mkdir(exist_ok=True)
    write_json(packet / "records.json", data)
    template = (report.parents[1] / "scripts/phase_6_4_review.html").read_text(encoding="utf-8")
    (packet / "index.html").write_text(template.replace("__REVIEW_RECORDS__", canonical(data).replace("<", "\\u003c")),
                                       encoding="utf-8")
    (report / "human_review_instructions.md").write_text(
        "# Scientific review\n\nOpen [the local review packet](human_review_packet/index.html) in a browser and enter your reviewer ID. "
        "Open the original paper from the source link and compare each locator, source value, unit, material, basis and uncertainty. "
        "Select a disposition and record any correction or note. Save each decision to timestamp it. Export the JSON file when finished "
        "and retain it privately for Phase 6.5. Exported decisions do not change the candidate database. Human review remains pending "
        "until the owner supplies actual annotations.\n", encoding="utf-8")


def reports(report, baseline, candidate, review_rows, additions, registry, documents, diagnostics, stats):
    before, after = summary(baseline), summary(candidate)
    additions_summary = summary(additions)
    comparisons = candidate_pairs(candidate)
    copied = stats["baseline_copy"]["points"]
    acquired = sum(not doc["reused"] for doc in documents)
    new_records = len(candidate)-len(baseline)
    with (report / "expanded_coverage_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        rows = matrix(candidate)
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({name: canonical(value) if isinstance(value, list) else value for name, value in row.items()} for row in rows)
    (report / "extracted_evidence.jsonl").write_text("".join(canonical(row) + "\n" for row in additions), encoding="utf-8")
    write_json(report / "evidence_verification.json", {"state": "complete", "documents": diagnostics,
        "candidate_evidence": after, "new_evidence": additions_summary,
        "rejected_source_documents": sum("rejected_document" in row for row in diagnostics),
        "rejected_model_proposals": sum(not proposal["verified_against_recipe"] for row in diagnostics
                                        for proposal in row.get("model_preview", {}).get("proposal_checks", [])),
        "automated_source_checked_is_human_review": False})
    examples = [("%", "1", "10000"), ("wt%", "1", "10000"), ("mass%", "1", "10000"),
                ("mass fraction", "0.01", "10000"), ("mass-ppm", "1", "1"), ("mg/kg", "1", "1"),
                ("g/kg", "1", "1000"), ("g/t", "1", "1"), ("µg/g", "1", "1")]
    checks = [{"unit": unit, "input": value, "expected_mg_kg": expected,
               "normalized_mg_kg": normalize(value, unit, "concentration", "mass", mass_basis=True)[0]}
              for unit, value, expected in examples]
    write_json(report / "unit_normalization_validation.json", {"mass_basis_checks": checks,
        "all_passed": all(c["normalized_mg_kg"] == c["expected_mg_kg"] for c in checks),
        "non_detect_policy": "Null point estimate; preserve the marker and available detection limit; never substitute zero.",
        "prohibited_inference": ["surface to bulk", "volume to mass", "atomic percent to weight percent",
                                 "wet to dry", "metal fraction to whole board", "connector pin to complete connector"]})
    groups = defaultdict(set)
    for row in candidate:
        if row["independent_study_group"]:
            groups[row["independent_study_group"]].add(row["source_id"])
    write_json(report / "primary_study_groups.json", {"groups": {k: sorted(v) for k, v in groups.items()},
        "before_primary": before["groups"], "after_primary": after["groups"],
        "independence_status": "provisional by original source; distinct records in a publication are not independent"})
    write_json(report / "corroboration_analysis.json", {"provisional_pairs": comparisons, "confirmed_count": 0,
        "reported_differences_policy": "Heterogeneous population and methodological differences are preserved, not averaged.",
        "confirmed_conflict_review": "pending", "eligibility_effect": "none"})
    for name in ("recovery", "economic", "environmental", "uncertainty"):
        chosen = [r for r in candidate if (r["uncertainty_type"] if name == "uncertainty" else r["evidence_category"] == name)]
        write_json(report / f"{name}_evidence_inventory.json", {
            "records": chosen, "summary": summary(chosen),
            "interpretation": "Ranges, unspecified spreads and model scenarios are retained with their original meaning.",
        })
    write_json(report / "indexing_validation.json", stats)
    write_json(report / "knowledge_base_version.json", {
        "candidate_postgresql_schema": "reclaim_scientific_evidence_v2", "candidate_qdrant_collection": "reclaim_scientific_evidence_v2",
        "candidate_active": False, "production_qdrant_collection": "reclaim_scientific_evidence_v1",
        "active_rag_release": "reclaim-dense-rag-v1", "candidate_fingerprint": stats["candidate_fingerprint"],
        "embedding_model_revision": stats["model_revision"], "embedding_signature": stats["embedding_signature"],
        "before": before, "after": after, "baseline_points_reused": copied,
        "candidate_points": stats["candidate_points"], "points_added": stats["candidate_points"]-copied,
        "new_document_embedding_inputs": stats["live_embedding_inputs"],
    })
    check = {"isolation_verified": stats["production_fingerprint_unchanged"] and stats["baseline_points"] == copied,
             "candidate_consistent": stats["status"] == "complete",
             "structured_schema_valid": stats["structured_smoke"]["schema_valid"],
             "novel_study_returned": bool(stats["structured_smoke"]["novel_study_claims"]),
             "unsupported_sample_blocked": not stats["structured_smoke"]["sample_estimation_eligible"]}
    review_packet(report, review_rows, comparisons)
    write_json(report / "technical_readiness.json", {"checks": check, "phase_6_5_review_preparation_ready": all(check.values()),
                                                    "candidate_active": False})
    write_json(report / "scientific_readiness.json", {
        "bounded_document_acquisition": "completed", "documents_acquired": acquired,
        "automated_extraction": "completed_for_located_cells", "source_checking": "completed_for_admitted_cells",
        "indexing": stats["status"], "human_review": "pending", "independent_corroboration": "pending",
        "sample_estimation_coverage": "insufficient", "new_reviewed_or_confirmed_measurements": 0,
        "scientific_gaps": ["No verified target sample measurements", "Sparse device/component category diversity",
                            "Comparable final recovery absent", "Economic quotations are not processing costs",
                            "Environmental boundaries remain heterogeneous", "Uncertainty and sample counts often unreported"],
    })
    write_json(report / "phase_6_5_interface.json", {
        "version": "phase-6.4-review-v1", "ready_for_review": all(check.values()),
        "review_file": "human_review_packet/index.html", "review_status_export": "local structured JSON, pending owner review",
        "candidate_schema": "reclaim_scientific_evidence_v2", "candidate_fingerprint": stats["candidate_fingerprint"],
        "evidence_load": "Use extracted_evidence.jsonl and evidence_verification.json",
        "sample_estimation_authorized": False, "candidate_activation_authorized": False, "phase_started": False,
    })
    lines = [
        "# Phase 6.4 scientific knowledge base expansion", "",
        f"The candidate is isolated in PostgreSQL and Qdrant. It contains {after['total']} evidence records and "
        f"{stats['candidate_points']} vectors. The production corpus remained at {before['total']} records and {copied} vectors. "
        "The active natural-language release remains `reclaim-dense-rag-v1`.", "",
        f"Screened {len(registry)} publication leads in the bounded search. Acquired {acquired} publisher PDFs and "
        f"reused {sum(d['reused'] for d in documents)} registered document by DOI. Added {new_records} records. "
        f"Quantitative source-checked records increased from {before['quantitative_source_checked']} to "
        f"{after['quantitative_source_checked']}. Provisional primary-study groups increased from {before['groups']} to "
        f"{after['groups']}. Confirmed corroboration and human review are both pending.", "",
        "| Coverage | Baseline records | Candidate records | Candidate quantitative source-checked |", "|---|---:|---:|---:|",
    ]
    predicates = {"Cu": lambda r: r["material"] == "Cu", "Au": lambda r: r["material"] == "Au",
                  "Ag": lambda r: r["material"] == "Ag", "Whole PCB": lambda r: r["measurement_basis"] == "whole_board",
                  "Named component": lambda r: bool(r["component_category"]), "Uncertainty": lambda r: bool(r["uncertainty_type"]),
                  **{name: lambda r, domain=name: r["evidence_category"] == domain
                     for name in ("recovery", "economic", "environmental")}}
    for name, predicate in predicates.items():
        old, new = summary([r for r in baseline if predicate(r)]), summary([r for r in candidate if predicate(r)])
        lines.append(f"| {name} | {old['total']} | {new['total']} | {new['quantitative_source_checked']} |")
    lines += ["", f"Reused {copied} existing dense and sparse vector points. Created "
              f"{stats['live_embedding_inputs']} new document embedding inputs. Build runtime was {stats['elapsed_seconds']:.2f} seconds.",
              "", "Grades and product mass yields remain separate from final metal recovery. Market quotations are contextual "
              "economic data. Modeled environmental values retain their functional units and boundaries. "
              "There is no verified basis for individual sample estimation.", "",
              "## Reproduction", "",
              "Run from the repository root with the existing Windows account and native services.", "",
              "```powershell",
              "& C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe scripts/expand_scientific_knowledge_base.py acquire",
              """powershell -NoProfile -ExecutionPolicy Bypass -Command "& './scripts/deploy_rag_databases_native.ps1' -Action rag-expand-provision" """.rstrip(),
              """powershell -NoProfile -ExecutionPolicy Bypass -Command "& './scripts/deploy_rag_databases_native.ps1' -Action rag-expand -RagArguments @('build')" """.rstrip(),
              "$env:PYTHONPATH='src'; & C:/RECLAIM-AI-Workspace/.venv-rag/Scripts/python.exe -m pytest -q -p no:cacheprovider tests/test_phase_6_4.py tests/test_rag_knowledge_base.py tests/test_scientific_request.py",
              "```", ""]
    (report / "report.md").write_text("\n".join(lines), encoding="utf-8")

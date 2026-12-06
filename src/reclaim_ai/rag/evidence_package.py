"""Phase 7 evidence handoff and its versioned JSON contract."""

from .evidence_verification import SOURCE_CHECKED, cite_record
from .common import key


def attach_citations(lookup, records, filters):
    result = []
    for row in records:
        citation = cite_record(lookup, row, document_id=filters.get("document_id"))
        if citation is None:
            continue
        result.append({**row, "citation": citation, "verification": {
            "status": row["verification_status"],
            "source_checked": row["verification_status"] in SOURCE_CHECKED,
            "human_reviewed": bool(row.get("human_review_receipt")) and row["verification_status"] == "human_reviewed",
            "independently_corroborated": row["verification_status"] == "independently_corroborated",
            "independent_study_group": row["independent_study_group"],
        }})
    return result


def find_conflicts(lookup, records):
    active = {row["evidence_id"] for row in records if row["verification_status"] in SOURCE_CHECKED}
    conflicts = [pair for pair in lookup.conflicts() if {pair["left_id"], pair["right_id"]} <= active]
    known = {frozenset((pair["left_id"], pair["right_id"])) for pair in conflicts}
    comparable = {}
    for row in records:
        if row["evidence_id"] in active and row["measurement_slot"] and row["normalized_value"] is not None:
            comparable.setdefault((row["measurement_slot"], row["normalized_unit"]), []).append(row)
    from .unit_normalization import number
    for group in comparable.values():
        for index, left in enumerate(group):
            for right in group[index+1:]:
                pair = [left["evidence_id"], right["evidence_id"]]
                if frozenset(pair) not in known and number(left["normalized_value"]) != number(right["normalized_value"]):
                    conflicts.append({"conflict_id": "derived-" + key(pair), "left_id": pair[0],
                                      "right_id": pair[1], "reason": "same_measurement_slot_divergent_values"})
    return conflicts


def package(inventory, plan, result, retrieval, records, conflicts, missing, version, failures):
    excluded = {pair[field] for pair in conflicts for field in ("left_id", "right_id")}
    candidate_ids = [claim["evidence_id"] for claim in result["claims"]
                     if claim["evidence_id"] not in excluded]
    reasons = sorted(set(missing) | set(result["invalid_claim_reasons"]))
    if conflicts:
        reasons.append("conflicting_measurements")
    if not result["claims"]:
        reasons.append("no_verified_quantitative_claim")
    # Inventory v2 describes image observations, without demonstrating sample applicability.
    reasons.append("inventory_sample_applicability_unverified")
    return {
        "schema_version": 1, "evidence_store_version": version,
        "inventory_reference": inventory["inventory_id"], "source_image": inventory["source_image"],
        "source_image_fingerprint": inventory["source_image_fingerprint"],
        "component_observations": [{
            name: item[name] for name in ("component_id", "detected_component_class", "raw_marking_observations",
                                          "ocr_status", "ambiguous", "evidence_provenance")
        } for item in plan["components"]],
        "candidate_identities": [{"component_id": item["component_id"], **candidate}
                                 for item in plan["components"] for candidate in item["candidate_part_numbers"]],
        "requested_materials": plan["requested_materials"],
        "retrieval": retrieval, "retrieved_evidence": records, "conflicting_evidence": conflicts,
        "missing_information": sorted(set(missing)), "response": result, "operational_failures": failures,
        "estimation_eligibility": {"eligible": False, "study_context_evidence_ids": candidate_ids},
        "abstention_reasons": reasons,
    }

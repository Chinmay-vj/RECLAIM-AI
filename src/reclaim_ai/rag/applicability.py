"""Deterministic scientific applicability policy for the corrected release."""

import re

from .evidence_verification import SOURCE_CHECKED

POLICY_VERSION = "scientific-applicability-v1"


def matches(pattern, text):
    return bool(re.search(pattern, text, re.I))


def request_scope(question, filters, materials, *, component=False):
    category = filters.get("evidence_category", "material_composition")
    explicit_study = matches(r"\b(?:stud(?:y|ies|ied)|reported|published|literature|archived|stored|historical|assay(?:s|ed)?|(?:feedstock|source) records?|values refer to)\b", question)
    sample = matches(r"\b(?:pictured|imaged|photograph(?:ed)?|my|our|this|actual sample|individual board)\b", question)
    if matches(r"\b(?:this|the) (?:study|report|paper|publication)\b", question):
        sample = matches(r"\b(?:pictured|imaged|my|our|this (?:board|pcb|sample|batch))\b", question)
    absolute = category == "material_composition" and matches(
        r"\b(?:absolute (?:metal |material )?mass|mass of (?:copper|gold|silver|cu|au|ag)|"
        r"(?:copper|gold|silver|cu|au|ag) mass\b(?!\s+(?:fraction|concentration|percentage|ppm))|"
        r"(?:grams?|milligrams?|kilograms?) of (?:copper|gold|silver|cu|au|ag)|how many (?:grams?|milligrams?|kilograms?))\b",
        question)
    stage = (category == "recovery" and not matches(r"\b(?:final|overall|complete process|after (?:refining|purification))\b", question))
    quantity = ("absolute_material_mass" if absolute else
                ("stage_extraction_yield" if stage else "final_recovery_yield") if category == "recovery" else
                "economic_quantity" if category == "economic" else
                "environmental_quantity" if category == "environmental" else
                "composition_fraction" if matches(r"\b(?:fraction|percentage|percent|wt\s*%)", question)
                else "concentration")
    basis = filters.get("measurement_basis")
    for pattern, label in ((r"\b(?:dry[- ]basis|dry weight|dry mass basis)\b", "dry_basis"),
                           (r"\b(?:wet[- ]basis|wet weight|wet mass basis)\b", "wet_basis"),
                           (r"\bbare (?:pcb )?substrate\b", "bare_substrate"),
                           (r"\bpooled (?:separated )?component(?:s| fraction)?\b", "component_composition"),
                           (r"\bwhole[- ]board(?: basis)?\b", "whole_board")):
        if matches(pattern, question):
            basis = basis or label
            break
    unit = filters.get("original_unit")
    if matches(r"\b(?:mass[- ]ppm|ppm by mass)\b", question):
        unit = unit or "ppm by mass"
    elif matches(r"\b(?:weight[- ]percent|wt\s*%)", question):
        unit = unit or "wt%"
    scope = "sample_specific" if sample or component else "study_specific" if explicit_study else "ambiguous"
    exact = matches(r"\b(?:exact|precise|exactly)\b", question)
    missing = []
    if scope == "sample_specific":
        missing.append("verified_sample_applicability")
    elif scope == "ambiguous":
        missing.append("clarify_study_or_sample_scope")
    if component:
        missing.append("verified_component_identity")
    if matches(r"\bdry[- ]basis\b", question) and matches(r"\bwet[- ]basis\b", question):
        missing.append("clarify_requested_measurement_basis")
    if absolute and scope != "study_specific":
        missing.extend(("measured_sample_mass", "applicable_measured_composition"))
    if category in {"economic", "environmental"} and scope != "study_specific":
        missing.extend(("applicable_process_boundary", "applicable_functional_unit",
                        "applicable_region_and_period", "applicable_recovery_route"))
        if category == "economic":
            missing.append("applicable_currency_and_price_basis")
    return {
        "materials": materials, "quantity_type": quantity, "measurement_basis": basis, "original_unit": unit,
        "target": "component" if component else "whole_board" if filters.get("waste_category") == "pcb_assembly"
        else "inventory_sample" if sample else "studied_material",
        "scope": scope, "precision": "exact" if exact else "as_reported",
        "required_input_measurements": (["measured_sample_mass", "applicable_measured_composition"]
                                        if absolute and scope != "study_specific" else []),
        "missing_prerequisites": missing, "component_identity": "unverified" if component else "unspecified",
    }


def classify(request, row, conflicts=()):
    """Classify a stored row for answering this request, without converting values."""
    if row["verification_status"] not in SOURCE_CHECKED or row.get("measured_value") is None:
        return "contextual_only", "original_measurement_not_source_checked"
    if row["evidence_id"] in conflicts:
        return "conflicting_evidence", "conflicting_measurements_preserved_separately"
    if request["quantity_type"] == "absolute_material_mass" and request["scope"] != "study_specific":
        return "missing_required_measurement", "sample_mass_and_applicable_composition_required"
    if request["component_identity"] == "unverified":
        return "unverified_component_identity", "detector_ocr_identity_unverified"
    if request["scope"] != "study_specific":
        return "unknown_applicability", "sample_applicability_or_request_scope_unverified"
    if "clarify_requested_measurement_basis" in request["missing_prerequisites"]:
        return "incompatible_measurement_basis", "measurement_basis_ambiguous"
    if request["materials"] and row.get("material") not in request["materials"]:
        return "incompatible_measurement_basis", "material_mismatch"
    quantity = request["quantity_type"]
    if quantity in {"concentration", "composition_fraction"} and row.get("dimension") != "concentration":
        return "incompatible_measurement_basis", "composition_quantity_required"
    if quantity == "absolute_material_mass" and row.get("dimension") != "absolute_mass":
        return "incompatible_measurement_basis", "absolute_mass_record_required"
    if quantity == "final_recovery_yield" and row.get("metric") != "final_recovery_yield":
        return "incompatible_measurement_basis", "final_recovery_record_required"
    if quantity == "stage_extraction_yield" and row.get("metric") != "leaching_efficiency":
        return "incompatible_measurement_basis", "extraction_stage_record_required"
    category = {"economic_quantity": "economic", "environmental_quantity": "environmental"}.get(quantity)
    if category:
        if row.get("evidence_category") != category or not row.get("measurement_basis") or not row.get("denominator"):
            return "unknown_applicability", "compatible_domain_basis_and_boundary_required"
        return "contextual_only", "domain_record_requires_explicit_verified_boundary_matching"
    if request["measurement_basis"] and row.get("measurement_basis") != request["measurement_basis"]:
        return "incompatible_measurement_basis", "measurement_basis_mismatch"
    if request["original_unit"] and row.get("original_unit") != request["original_unit"]:
        return "incompatible_measurement_basis", "requested_original_unit_mismatch"
    if request["precision"] == "exact" and (row.get("uncertainty_type") or row.get("uncertainty_value") is not None):
        return "incompatible_measurement_basis", "reported_uncertainty_precludes_exact_claim"
    if request["precision"] == "exact" and (not row.get("measurement_method") or
            matches(r"\b(?:estimated|modeled|modelled|predicted)\b", str(row.get("measurement_method")))):
        return "unknown_applicability", "exact_measurement_not_established"
    return "applicable", "study_measurement_matches_request"


def decisions(request, rows, conflicts=()):
    conflicted = {pair[field] for pair in conflicts for field in ("left_id", "right_id")}
    return {row["evidence_id"]: dict(zip(("status", "reason"), classify(request, row, conflicted), strict=True))
            for row in rows}


def enforce(result, applicable, *, conflicts=()):
    claims = [claim for claim in result["claims"]
              if applicable.get(claim["evidence_id"], {}).get("status") == "applicable"]
    status = result["status"]
    if not claims and result["claims"]:
        status = "conflicting_evidence" if conflicts else "insufficient_evidence"
    elif claims and len(claims) < len(result["claims"]):
        status = "partially_supported"
    return {**result, "status": status, "claims": claims}


def add_handoff(package, request, applicability):
    return {**package, "schema_version": 2, "applicability": {
        "policy_version": POLICY_VERSION, "requested_conclusion": request,
        "answer_status": package["response"]["status"],
        "supported_answer_claims": [{**claim, "applicability_status": "applicable"} for claim in package["response"]["claims"]],
        "contextual_evidence_ids": [identity for identity, value in applicability.items() if value["status"] != "applicable"],
        "eligible_estimation_evidence_ids": [], "ineligible_estimation_evidence_ids": list(applicability),
        "evidence_decisions": applicability, "missing_prerequisites": request["missing_prerequisites"],
        "abstention_reasons": package["abstention_reasons"], "sample_specific_estimation_eligible": False,
    }}

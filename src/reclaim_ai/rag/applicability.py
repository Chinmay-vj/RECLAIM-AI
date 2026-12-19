"""Deterministic scientific applicability policy for the corrected release."""

import re

from .evidence_verification import SOURCE_CHECKED

POLICY_VERSION = "scientific-applicability-v2"

PHYSICAL_ENTITY = (
    r"(?:w?pcbs?|printed circuit boards?|boards?|samples?|specimens?|batches?|fragments?|"
    r"substrates?|components?|parts?|chips?|ics?|integrated circuits?|connectors?|"
    r"resistors?|capacitors?|inductors?|leds?|diodes?|transistors?|oscillators?|switch(?:es)?|buttons?)"
)
SAMPLE_REFERENCE = (
    rf"\b(?:my|our|this|that|these|those|pictured|imaged|photographed|the (?:actual|specific|individual))"
    rf"[\s-]+(?:[\w-]+[\s-]+){{0,4}}?{PHYSICAL_ENTITY}\b"
)
NON_SAMPLE_ENTITY = (
    r"\b(?:study|studies|reports?|papers?|publications?|documents?|articles?|instructions?|"
    r"claims?|assertions?|statements?|citations?|requests?|assays?|records?|tables?|figures?|"
    r"values?|results?|measurements?|photos?|images?)\b"
)
METAL = r"(?:copper|gold|silver|cu|au|ag|metal|material)"
MASS_UNIT = r"(?:[kmunµμ]?g|(?:kilo|milli|micro|nano)?grams?)"
MASS_AMOUNT = (
    rf"\b(?:(?:absolute|total|recovered)[\s-]+(?:\w+[\s-]+){{0,2}}mass|"
    rf"mass of {METAL}|{METAL}[\s-]+mass|(?:how many\s+{MASS_UNIT}|{MASS_UNIT}\s+of\s+{METAL}))\b"
)
COMPOSITION_UNITS = (
    (r"\b(?:mass[\s-]*ppm\b|ppm\s+(?:by\s+mass\b|\(mass\)))", "ppm by mass"),
    (r"\b(?:weight[\s-]+(?:percent(?:age)?|%)|wt\.?\s*%|mass\s*%|percent\s+by\s+mass)", "wt%"),
    (r"\b(?:mg\s*(?:/|per)\s*kg|milligrams?\s+per\s+kilograms?)\b", "mg/kg"),
    (r"\b(?:g\s*(?:/|per)\s*kg|grams?\s+per\s+kilograms?)\b", "g/kg"),
    (r"(?<!\w)(?:[µμu]g\s*(?:/|per)\s*g|micrograms?\s+per\s+grams?)\b", "µg/g"),
    (r"\b(?:g\s*(?:/|per)\s*g|grams?\s+per\s+grams?)\b", "g/g"),
    (r"\bppm\b", "ppm"),
)
FRACTION = r"\b(?:mass[\s-]+fraction|mass[\s-]+percent(?:age)?|weight[\s-]+fraction)\b"


def sample_reference(question):
    for hit in re.finditer(SAMPLE_REFERENCE, question, re.I):
        suffix = re.match(r"[-\s]+([\w-]+)", question[hit.end():])
        if not matches(NON_SAMPLE_ENTITY, hit[0]) and not (suffix and matches(NON_SAMPLE_ENTITY, suffix[1])):
            return True
    return matches(rf"\b{PHYSICAL_ENTITY} (?:in|from) the (?:photo(?:graph)?|image)\b|"
                   r"\b(?:actual sample|individual board)\b", question)


def quantity_constraints(question):
    # Remove complete ratio expressions before looking for standalone mass terms.
    remainder = question
    units = set()
    for pattern, unit in COMPOSITION_UNITS:
        remainder, count = re.subn(pattern, " ", remainder, flags=re.I)
        if count:
            units.add(unit)
    fraction = matches(FRACTION, remainder)
    remainder = re.sub(FRACTION + r"|\bmass[\s-]+concentration\b", " ", remainder, flags=re.I)
    absolute = matches(MASS_AMOUNT, remainder)
    competing_quantity = absolute and (bool(units) or fraction or matches(
        r"\b(?:concentration|composition|fraction|percentage|percent)\b[^.!?;]{0,80}\bor\b|"
        r"\bor\b[^.!?;]{0,80}\b(?:concentration|composition|fraction|percentage|percent)\b", remainder))
    if absolute and not competing_quantity:
        for prefix, symbol in (("kilo", "kg"), ("milli", "mg"), ("micro", "µg"),
                               ("nano", "ng"), ("", "g")):
            unit = rf"(?:{prefix}grams?|{symbol})"
            if matches(rf"(?<!\w){unit}\s+of\s+{METAL}\b|\bin\s+{unit}\b", remainder):
                units.add(symbol)
    return absolute, fraction or "wt%" in units, units, competing_quantity


def matches(pattern, text):
    return bool(re.search(pattern, text, re.I))


def request_scope(question, filters, materials, *, component=False):
    question = re.sub(r"[‐‑‒–—−]", "-", question)
    category = filters.get("evidence_category", "material_composition")
    explicit_study = matches(r"\b(?:stud(?:y|ies|ied)|reported|published|literature|archived|stored|historical|assay(?:s|ed)?|(?:feedstock|source) records?|values refer to)\b", question)
    explicit_study |= matches(r"\b(?:this|that|the) (?:paper|publication|article|report)\b", question)
    sample = sample_reference(question)
    absolute, fraction, units, ambiguous_quantity = (quantity_constraints(question)
        if category == "material_composition" else (False, False, set(), False))
    stage = (category == "recovery" and not matches(r"\b(?:final|overall|complete process|after (?:refining|purification))\b", question))
    quantity = ("absolute_material_mass" if absolute else
                ("stage_extraction_yield" if stage else "final_recovery_yield") if category == "recovery" else
                "economic_quantity" if category == "economic" else
                "environmental_quantity" if category == "environmental" else
                "composition_fraction" if fraction or matches(r"\b(?:fraction|percentage|percent)\b", question)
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
    if len(units) == 1:
        unit = unit or next(iter(units))
    scope = "sample_specific" if sample or component else "study_specific" if explicit_study else "ambiguous"
    exact = matches(r"\b(?:exact|precise|exactly)\b", question)
    missing = []
    if ambiguous_quantity:
        quantity = "ambiguous"
        missing.append("clarify_requested_quantity_type")
    if len(units) > 1 or (units and unit not in units):
        missing.append("clarify_requested_original_unit")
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
    if (row.get("experimental_conditions") or {}).get("mass_inference_allowed") is False:
        return "contextual_only", "unresolved_leached_mass_mapping"
    if row["evidence_id"] in conflicts:
        return "conflicting_evidence", "conflicting_measurements_preserved_separately"
    if request["quantity_type"] == "absolute_material_mass" and request["scope"] != "study_specific":
        return "missing_required_measurement", "sample_mass_and_applicable_composition_required"
    if request["component_identity"] == "unverified":
        return "unverified_component_identity", "detector_ocr_identity_unverified"
    if request["scope"] != "study_specific":
        return "unknown_applicability", "sample_applicability_or_request_scope_unverified"
    if request["quantity_type"] == "ambiguous" or "clarify_requested_original_unit" in request["missing_prerequisites"]:
        return "incompatible_measurement_basis", "quantity_or_unit_ambiguous"
    if "clarify_requested_measurement_basis" in request["missing_prerequisites"]:
        return "incompatible_measurement_basis", "measurement_basis_ambiguous"
    if request["materials"] and row.get("material") not in request["materials"]:
        return "incompatible_measurement_basis", "material_mismatch"
    quantity = request["quantity_type"]
    if quantity in {"concentration", "composition_fraction"} and row.get("dimension") != "concentration":
        return "incompatible_measurement_basis", "composition_quantity_required"
    if quantity == "absolute_material_mass" and row.get("dimension") not in {"absolute_mass", "absolute_material_mass"}:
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

"""Structured Phase 7 evidence entry point. No model or natural-language interpretation."""

from decimal import Decimal, InvalidOperation

from jsonschema import Draft202012Validator

from .applicability import add_handoff
from .common import ROOT, key, read_json
from .evidence_package import attach_citations, find_conflicts, package
from .evidence_verification import check_claim, claim_template, verify_response
from .hybrid_retrieval import evidence_version, structured_records
from .scientific_request import (AGGREGATIONS, GUARD, MATERIAL_WORDS, NULLABLE, POLICY, QUANTITIES, REQUEST_SCHEMA,
                                 STRING, STRINGS, scientific_decisions)

INPUT_PROPERTIES = {
    "schema_version": {"const": POLICY}, "inventory_sample_id": STRING,
    "target": {"enum": sorted({x for values in AGGREGATIONS.values() for x in values})},
    "aggregation": {"enum": list(AGGREGATIONS)}, "material": {"enum": list(MATERIAL_WORDS)},
    "quantity_type": {"enum": list(QUANTITIES[:-1])}, "measurement_basis": NULLABLE,
    "original_unit": NULLABLE, "measured_sample_mass": {"type": ["number", "null"], "exclusiveMinimum": 0},
    "sample_mass_unit": {"enum": [None, "g", "mg", "kg", "µg"]},
    "component_identity_status": {"enum": ["unspecified", "unverified", "user_reported"]},
    "applicable_evidence_ids": {**STRINGS, "maxItems": 100},
    "requested_estimation_scope": {"enum": ["study_evidence", "sample_estimation"]},
    "functional_unit": NULLABLE, "process_boundary": NULLABLE,
}
INPUT_SCHEMA = {
    "type": "object", "additionalProperties": False, "properties": INPUT_PROPERTIES,
    "required": ["schema_version", "inventory_sample_id", "target", "aggregation", "material",
                 "quantity_type", "requested_estimation_scope"],
    "dependentRequired": {"measured_sample_mass": ["sample_mass_unit"], "sample_mass_unit": ["measured_sample_mass"]},
}


def structured_request(data, inventory):
    Draft202012Validator(INPUT_SCHEMA).validate(data)
    if data["inventory_sample_id"] != inventory["inventory_id"]:
        raise ValueError("Inventory sample ID does not match the authoritative inventory")
    if data["target"] not in AGGREGATIONS[data["aggregation"]]:
        raise ValueError("Target and aggregation are incompatible")
    sample = data["requested_estimation_scope"] == "sample_estimation"
    mass = data.get("measured_sample_mass")
    if (mass is None) != (data.get("sample_mass_unit") is None):
        raise ValueError("Reported sample mass and unit must be present together")
    if mass is not None:
        try:
            finite = Decimal(str(mass)).is_finite()
        except InvalidOperation:
            finite = False
        if not finite:
            raise ValueError("Reported sample mass must be finite")
    component = data["aggregation"] == "individual_component"
    needs = ["verified_sample_applicability"] if sample else []
    required = []
    if sample and data["quantity_type"] == "absolute_material_mass":
        required = ["measured_sample_mass", "applicable_measured_composition"]
        needs.extend(required if mass is None else ["verified_sample_mass", "applicable_measured_composition"])
    if component:
        needs.append("verified_component_identity")
    if data["aggregation"] == "unknown" or sample and data["aggregation"] == "study_population":
        needs.append("clarify_aggregation")
    quantity = data["quantity_type"]
    stage = {"stage_extraction_yield": "intermediate_extraction", "final_recovery_yield": "final_recovery"}.get(quantity)
    return {
        "schema_version": POLICY, "request_id": key([POLICY, data]), "original_query": "[structured input]",
        "requested_conclusion": data["requested_estimation_scope"], "materials": [data["material"]],
        "quantity_type": quantity, "original_unit": data.get("original_unit"),
        "original_unit_required": bool(data.get("original_unit")), "measurement_basis": data.get("measurement_basis"),
        "target": data["target"], "aggregation": data["aggregation"], "referenced_entities": [],
        "scope": "sample_specific" if sample else "study_specific", "precision": "estimated" if sample else "as_reported",
        "component_identity": "unverified" if component else "unspecified",
        "sample_mass_status": "reported_unverified" if mass is not None else "missing" if required else "unknown",
        "applicable_composition_status": "unverified", "recovery_stage": stage,
        "functional_unit": data.get("functional_unit"), "process_boundary": data.get("process_boundary"),
        "required_input_measurements": required, "missing_prerequisites": needs,
        "ambiguity_status": "requires_clarification" if "clarify_aggregation" in needs else "clear",
        "plausible_interpretations": [], "interpretation_provenance": "structured_input",
        "unsupported_assumptions": ["user_supplied_record_ids_do_not_establish_applicability",
                                    "user_reported_measurements_are_unverified"],
    }


def handoff(package_data, request, decisions):
    output = add_handoff(package_data, request, decisions)
    output["applicability"]["policy_version"] = GUARD
    return output


def evaluate_structured(data, inventory, lookup):
    """Validate input and resolve all record references through a trusted scientific lookup."""
    Draft202012Validator(read_json(ROOT / "reports/phase_5_4/phase_6_interface.json")).validate(inventory)
    request = structured_request(data, inventory)
    Draft202012Validator(REQUEST_SCHEMA).validate(request)
    version = evidence_version(lookup)
    filters = {"material": data["material"]}
    records = attach_citations(lookup, structured_records(lookup, filters), filters)
    supplied = set(data.get("applicable_evidence_ids", []))
    conflicts = find_conflicts(lookup, records)
    decision = scientific_decisions(request, records, conflicts)
    trusted = {row["evidence_id"]: row for row in records}
    for identity in supplied - trusted.keys():
        request["unsupported_assumptions"].append(f"unknown_or_unresolved_evidence:{identity}")
    candidates = [claim_template(row) for identity, row in trusted.items()
                  if (not supplied or identity in supplied) and decision[identity]["status"] == "applicable"]
    valid = [claim for claim in candidates if check_claim(claim, trusted) is None][:3]
    result = verify_response({"claims": valid, "conflicts": [], "missing_evidence": not valid}, records,
                             conflicts, not valid, {claim["evidence_id"] for claim in valid})
    if not valid and not request["missing_prerequisites"]:
        request["missing_prerequisites"].append("applicable_source_checked_measurement")
    if request["ambiguity_status"] != "clear":
        outcome = "ambiguous_request"
    elif valid:
        outcome = "evidence_available"
    elif request["required_input_measurements"]:
        outcome = "missing_required_measurement"
    elif any(value["status"] == "incompatible_measurement_basis" for value in decision.values()):
        outcome = "incompatible_evidence"
    elif records:
        outcome = "contextual_evidence_only"
    else:
        outcome = "insufficient_scientific_evidence"
    if version != evidence_version(lookup):
        raise RuntimeError("Scientific evidence changed during structured evaluation")
    base = package(inventory, {"components": [], "requested_materials": request["materials"]}, result,
                   [], records, conflicts, request["missing_prerequisites"], version, [])
    return {"schema_version": POLICY, "outcome": outcome, "package": handoff(base, request, decision)}

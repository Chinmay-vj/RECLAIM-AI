"""Versioned scientific evidence records. Verification is explicit and non-inferred."""

import re

from .common import key
from .unit_normalization import normalize, uncertainty

SCHEMA_VERSION = 1
STATUSES = ("automatically_extracted", "structurally_validated", "source_located", "source_checked",
            "independently_corroborated", "human_reviewed", "rejected", "unresolved")
CATEGORIES = {"material_composition", "recovery", "economic", "environmental"}
WASTE_CATEGORIES = {"pcb_assembly", "discrete_electronic_component", "complete_electronic_device",
                    "other_electronic_waste"}
REQUIRED = (
    "schema_version", "evidence_id", "evidence_fingerprint", "source_id", "source_type", "source_fingerprint",
    "evidence_category", "material", "waste_category", "component_category", "component_identity",
    "dimension", "metric", "measured_value", "original_unit", "normalized_value", "normalized_unit",
    "measurement_basis", "denominator", "sample_size", "experimental_conditions", "measurement_method",
    "uncertainty_type", "uncertainty_value", "lower_bound", "upper_bound", "source_page", "source_table",
    "source_figure", "source_section", "supporting_text", "extraction_method", "extraction_version",
    "verification_status", "applicability_constraints", "independent_study_group", "original_record",
)


def validate(record):
    if any(field not in record for field in REQUIRED) or record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Incomplete or incompatible evidence record")
    if record["verification_status"] not in STATUSES or record["evidence_category"] not in CATEGORIES:
        raise ValueError("Unknown evidence status or category")
    if not record["source_id"]:
        raise ValueError("Missing source identity")
    fingerprint = record["source_fingerprint"]
    if fingerprint is not None and not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
        raise ValueError("Invalid source fingerprint")
    category = record["waste_category"]
    if category is not None and category not in WASTE_CATEGORIES:
        raise ValueError("Unknown waste category")
    if record["verification_status"] in {"source_checked", "independently_corroborated", "human_reviewed"}:
        if not record.get("verification_detail") or not fingerprint or not record.get("source_locator"):
            raise ValueError("Verification lacks a document fingerprint and source locator")
    if record["verification_status"] == "human_reviewed" and not record.get("human_review_receipt"):
        raise ValueError("Human review requires an actual review receipt")
    if record["verification_status"] == "independently_corroborated":
        groups = set(record.get("corroborating_study_groups", []))
        if not record.get("independent_study_group") or not groups - {record["independent_study_group"]}:
            raise ValueError("Corroboration requires distinct, known study groups")
    return record


def record(source, raw, *, category, dimension, metric, material=None, waste=None, component=None,
           basis=None, denominator=None, sample=None, conditions=None, method=None,
           page=None, table=None, section=None, locator=None, status="unresolved",
           measured=None, unit=None, uncertainty_kind=None, spread=None, lower=None, upper=None,
           constraints=(), mass_basis=False, detail=None, study_group=None):
    locator = locator or {}
    conditions = conditions or {}
    value = normalized_unit = factor = issue = None
    if status != "rejected" and unit is not None:
        try:
            value, normalized_unit, factor = normalize(measured, unit, dimension, denominator, mass_basis=mass_basis)
        except ValueError as exc:
            issue = str(exc)
            status = "unresolved"
    group = study_group if study_group is not None else source.get("study_group")
    result = {
        "schema_version": SCHEMA_VERSION, "source_id": source["source_id"], "source_type": source["source_type"],
        "source_fingerprint": source.get("source_fingerprint"), "evidence_category": category,
        "material": material, "waste_category": waste, "component_category": component, "component_identity": None,
        "dimension": dimension, "metric": metric, "measured_value": measured, "original_unit": unit,
        "normalized_value": value, "normalized_unit": normalized_unit, "measurement_basis": basis,
        "denominator": denominator, "sample_size": sample, "experimental_conditions": conditions,
        "measurement_method": method, "source_page": page, "source_table": table, "source_figure": None,
        "source_section": section, "source_locator": locator, "supporting_text": raw.get("excerpt"),
        "extraction_method": raw.get("extraction_method", "legacy_structured_import"),
        "extraction_version": "phase-6.1-v1", "verification_status": status,
        "verification_detail": detail, "normalization_issue": issue, "applicability_constraints": list(constraints),
        "independent_study_group": group, "original_record": raw,
        **uncertainty(uncertainty_kind, spread, lower, upper, factor=factor),
    }
    # A publication, sample/row, metric, and basis identify a measurement location.
    # Conflicting numeric values at the same location get separate fingerprints.
    slot = key([source["source_id"], group, locator, category, dimension, metric, material, basis, denominator,
                conditions, method])
    fingerprint = key([slot, value if value is not None else measured,
                       normalized_unit if normalized_unit is not None else unit, result["uncertainty_type"],
                       result["normalized_uncertainty_value"] or result["uncertainty_value"],
                       result["normalized_lower_bound"] or result["lower_bound"],
                       result["normalized_upper_bound"] or result["upper_bound"]])
    result.update(evidence_id="ev-" + fingerprint, evidence_fingerprint=fingerprint, measurement_slot=slot)
    return validate(result)

"""Preserve inventory observations and plan scoped scientific retrieval."""

import re

from jsonschema import Draft202012Validator

from .common import ROOT, read_json
from .hybrid_retrieval import FILTERS
from .evidence_schema import CATEGORIES, STATUSES

MATERIAL_WORDS = {"Cu": "copper", "Au": "gold", "Ag": "silver"}
COMPONENT_PATTERNS = {
    "IC": r"\b(?:ics?|chips?|integrated circuits?)\b",
    "Connector": r"\bconnectors?\b",
    "Resistor": r"\bresistors?\b",
    "Electrolytic Capacitor": r"\belectrolytic capacitors?\b",
    "Capacitor": r"\bcapacitors?\b",
    "Inductor": r"\binductors?\b",
    "LED": r"\bleds?\b",
    "Diode": r"\bdiodes?\b",
    "Transistor": r"\btransistors?\b",
    "Oscillator": r"\boscillators?\b",
    "Switch/Button": r"\b(?:switch|button)(?:es|s)?\b",
}
PLAN_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["query"],
    "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 300}},
}


def plan(query, inventory, filters=None, component_id=None):
    Draft202012Validator(read_json(ROOT / "reports/phase_5_4/phase_6_interface.json")).validate(inventory)
    if not query.strip() or len(query) > 500:
        raise ValueError("Query must contain 1 to 500 characters")
    filters = dict(filters or {})
    if filters.keys() - FILTERS:
        raise ValueError("Unsupported evidence filters")
    for name, value in filters.items():
        expected = int if name in {"source_page", "publication_year"} else str
        if type(value) is not expected or not value:
            raise ValueError(f"Invalid filter value for {name}")
    for name, allowed in (("material", MATERIAL_WORDS), ("evidence_category", CATEGORIES),
                          ("verification_status", STATUSES)):
        if name in filters and filters[name] not in allowed:
            raise ValueError(f"Invalid {name}")
    category = "material_composition"
    for pattern, candidate in (
        (r"\b(?:environment\w*|impact|emissions|lca|kwh|energy)\b", "environmental"),
        (r"\b(?:economic\w*|price|cost|revenue|commodity|profit)\b", "economic"),
        (r"\b(?:recover\w*|leach\w*|extraction|purification|yield)\b", "recovery"),
    ):
        if re.search(pattern, query, re.I):
            category = candidate
            break
    filters.setdefault("evidence_category", category)
    components = inventory["components"]
    if component_id:
        components = [item for item in components if item["component_id"] == component_id]
        if len(components) != 1:
            raise ValueError("Component ID must identify one inventory observation")
        component = components[0]
        if filters.setdefault("component_category", component["detected_component_class"]) != component["detected_component_class"]:
            raise ValueError("Requested category differs from the selected detector observation")
    else:
        for name, pattern in COMPONENT_PATTERNS.items():
            if re.search(pattern, query, re.I):
                if filters.setdefault("component_category", name) != name:
                    raise ValueError("Requested category differs from the question")
                break
        if "component_category" in filters:
            components = [item for item in components if item["detected_component_class"] == filters["component_category"]]
    missing = []
    markers = sorted({part["value"] for item in components for part in item["candidate_part_numbers"]})
    if "component_category" in filters:
        if not markers:
            missing.append("component_marking")
        missing.append("verified_component_identity")
        if len(markers) == 1 and (component_id or len(components) == 1):
            filters.setdefault("component_identity", markers[0])
        mentioned = [mark for mark in markers if re.search(rf"(?<!\w){re.escape(mark)}(?!\w)", query, re.I)]
        if len(mentioned) == 1:
            filters.setdefault("component_identity", mentioned[0])
        if filters["evidence_category"] == "material_composition":
            if filters.setdefault("waste_category", "discrete_electronic_component") != "discrete_electronic_component":
                raise ValueError("Component composition requires discrete component evidence")
    elif filters["evidence_category"] == "material_composition":
        if re.search(r"\b(?:w?pcbs?|printed circuit boards?)\b", query, re.I):
            filters.setdefault("waste_category", "pcb_assembly")
        elif "waste_category" not in filters:
            missing.append("measurement_scope")
    if filters["evidence_category"] == "material_composition":
        for pattern, basis in (
            (r"\bwhole[- ]board basis\b", "whole_board"),
            (r"\bassayed waste pcb feedstock\b", "assayed_waste_pcb_feedstock"),
        ):
            if re.search(pattern, query, re.I):
                filters.setdefault("measurement_basis", basis)
                break
    if filters["evidence_category"] == "recovery" and re.search(r"\b(?:final|overall)\b", query, re.I):
        # Only a stored final-stage metric can support a final recovery claim.
        filters["metric"] = "final_recovery_yield"
    materials = [name for name, word in MATERIAL_WORDS.items() if re.search(rf"\b(?:{name}|{word})\b", query, re.I)]
    if "material" in filters:
        if materials and filters["material"] not in materials:
            raise ValueError("Material filter differs from the question")
        materials = [filters.pop("material")]
    if not materials and filters["evidence_category"] == "material_composition":
        missing.append("requested_material")
    return {"query": query, "filters": filters, "requested_materials": materials,
            "candidate_markings": markers if "component_category" in filters else [],
            "components": components, "missing_information": missing}

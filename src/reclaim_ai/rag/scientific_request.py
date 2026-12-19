"""Versioned scientific requests, grounded entity roles and applicability checks."""

import re
from typing import TypedDict

from jsonschema import Draft202012Validator

from .applicability import NON_SAMPLE_ENTITY, PHYSICAL_ENTITY, classify, matches, request_scope
from .common import key
from .query_planner import COMPONENT_PATTERNS, MATERIAL_WORDS

POLICY = "scientific-request-v1"
GUARD = "scientific-applicability-v3"
AGGREGATIONS = {
    "individual_component": ("component",),
    "pooled_components": ("component",),
    "component_category": ("component",),
    "complete_pcb": ("pcb",),
    "pooled_pcbs": ("pcb",),
    "complete_device": ("device",),
    "mixed_e_waste": ("waste",),
    "study_population": ("study",),
    "unknown": ("unknown",),
}
BASIS_AGGREGATION = {
    "component_composition": "pooled_components",
    "metal_mass_per_component": "individual_component",
    "whole_board": "complete_pcb",
    "bare_substrate": "complete_pcb",
    "assayed_waste_pcb_feedstock": "pooled_pcbs",
}
QUANTITIES = ("composition_fraction", "concentration", "absolute_material_mass", "stage_extraction_yield",
              "final_recovery_yield", "economic_quantity", "environmental_quantity", "qualitative_evidence",
              "ambiguous")


class Entity(TypedDict):
    kind: str
    role: str
    text: str
    span: list[int]


class ScientificRequest(TypedDict):
    schema_version: str
    request_id: str
    original_query: str
    requested_conclusion: str
    materials: list[str]
    quantity_type: str
    original_unit: str | None
    original_unit_required: bool
    measurement_basis: str | None
    target: str
    aggregation: str
    referenced_entities: list[Entity]
    scope: str
    precision: str
    component_identity: str
    sample_mass_status: str
    applicable_composition_status: str
    recovery_stage: str | None
    functional_unit: str | None
    process_boundary: str | None
    required_input_measurements: list[str]
    missing_prerequisites: list[str]
    ambiguity_status: str
    plausible_interpretations: list[str]
    interpretation_provenance: str
    unsupported_assumptions: list[str]


STRING = {"type": "string", "minLength": 1, "maxLength": 500}
NULLABLE = {"type": ["string", "null"], "minLength": 1, "maxLength": 500}
STRINGS = {"type": "array", "items": STRING, "uniqueItems": True}
REQUEST_PROPERTIES = {
    "schema_version": {"const": POLICY}, "request_id": STRING, "original_query": STRING,
    "requested_conclusion": STRING, "materials": {"type": "array", "items": {"enum": list(MATERIAL_WORDS)},
                                                "uniqueItems": True},
    "quantity_type": {"enum": QUANTITIES}, "original_unit": NULLABLE, "original_unit_required": {"type": "boolean"},
    "measurement_basis": NULLABLE, "target": {"enum": sorted({x for values in AGGREGATIONS.values() for x in values})},
    "aggregation": {"enum": list(AGGREGATIONS)}, "scope": {"enum": ["sample_specific", "study_specific", "ambiguous"]},
    "precision": {"enum": ["exact", "as_reported", "measured", "estimated"]},
    "component_identity": {"enum": ["unverified", "unspecified"]},
    "sample_mass_status": {"enum": ["unknown", "missing", "reported_unverified"]},
    "applicable_composition_status": {"const": "unverified"},
    "recovery_stage": {"enum": [None, "intermediate_extraction", "final_recovery"]},
    "functional_unit": NULLABLE, "process_boundary": NULLABLE,
    "required_input_measurements": STRINGS, "missing_prerequisites": STRINGS,
    "ambiguity_status": {"enum": ["clear", "requires_clarification"]}, "plausible_interpretations": STRINGS,
    "interpretation_provenance": {"enum": ["deterministic", "deterministic_and_validated_proposal",
                                          "unresolved_proposal", "structured_input"]},
    "unsupported_assumptions": STRINGS,
    "referenced_entities": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["kind", "role", "text", "span"],
        "properties": {"kind": {"enum": ["physical", "study", "document", "instruction", "claim"]},
                       "role": {"enum": ["target", "background", "unresolved"]}, "text": STRING,
                       "span": {"type": "array", "minItems": 2, "maxItems": 2,
                                "items": {"type": "integer", "minimum": 0}}}}},
}
REQUEST_SCHEMA = {"type": "object", "additionalProperties": False, "required": list(REQUEST_PROPERTIES),
                  "properties": REQUEST_PROPERTIES}

# Lookahead preserves overlapping anchors, such as “our study … this PCB”.
ANCHOR = re.compile(
    rf"(?=\b((?:my|our|your|this|that|these|those|the (?:actual|specific|individual)|pictured|imaged|photographed)"
    rf"[\s-]+(?:[\w-]+[\s-]+){{0,4}}?{PHYSICAL_ENTITY}\b))", re.I)
DISCOURSE = re.compile(r"\b(?:(?:the|this|that|our|my|these|those)\s+(?:[\w-]+\s+){0,2}?)?"
                       r"(study|studies|papers?|reports?|articles?|documents?|publications?|instructions?|"
                       r"claims?|assertions?|statements?|requests?|notes?)\b", re.I)
AGGREGATION_PATTERNS = (
    ("pooled_components", r"\b(?:pooled|bulk|mixed|combined|separated)[\s-]+(?:[\w-]+[\s-]+){0,3}components?\b"),
    ("bare_substrate", r"\bbare (?:pcb )?substrates?\b"),
    ("pooled_pcbs", r"\b(?:pooled|combined|batch of|aggregate of)[\s-]+(?:[\w-]+[\s-]+){0,2}(?:pcbs|boards|pcb assemblies)\b(?!\s+components?)|\b(?:w?pcb[\s-]+)?feedstock\b"),
    ("complete_pcb", r"\b(?:whole|complete|populated)[\s-]+(?:pcb|boards?)\b"),
    ("complete_device", r"\b(?:complete|whole|intact)\s+(?:electronic\s+)?(?:device|phone|laptop)s?\b"),
    ("mixed_e_waste", r"\bmixed\s+(?:electronic waste|e-waste|electronics)\b"),
)
CLAUSE_SPLIT = re.compile(r"\s*(?:[;?]\s*|\b(?:and|then)\s+)(?=(?:separately\s+)?"
                          r"(?:report|give|estimate|calculate|state|find|determine|what|how many|can)\b)", re.I)
TARGET_VERB = re.compile(r"\b(?:give|report|estimate|calculate|state|find|determine|what|how many|can|"
                         r"provide|retrieve|locate|return|quote|compare|which|verify)\b", re.I)
BACKGROUND_CUES = r"\b(?:based on|using|according to|as context|without applying|do not apply|not for|rather than)\b"


def clauses(query):
    # Split explicit independent requests. Bound the number of independently evaluated conclusions.
    parts = [part.strip() for part in CLAUSE_SPLIT.split(query, maxsplit=2) if part.strip()]
    return [query.strip()] if len(parts) > 1 and not TARGET_VERB.search(parts[0]) else parts


def references(clause, offset):
    for match in DISCOURSE.finditer(clause):
        word = match[1].casefold()
        if word == "report" and match[0].casefold() == "report" and not clause[match.end():].startswith("'"):
            continue
        kind = ("instruction" if word.startswith(("instruction", "request", "note")) else
                "claim" if word.startswith(("claim", "assertion", "statement")) else
                "study" if word.startswith(("study", "studies")) else "document")
        role = "target" if kind in {"study", "document"} and not matches(BACKGROUND_CUES, clause[:match.start()]) else "background"
        yield {"kind": kind, "role": role, "text": match[0],
               "span": [offset + match.start(), offset + match.end()]}
    physical = {}
    for match in ANCHOR.finditer(clause):
        text = match[1]
        tail = clause[match.end(1):]
        next_word = re.match(r"[-\s]+([\w-]+)", tail)
        if (matches(NON_SAMPLE_ENTITY, text) or
                (next_word and matches(NON_SAMPLE_ENTITY, next_word[1]))):
            continue
        start, end = match.span(1)
        # Prefer the specific demonstrative when two anchors name the same entity.
        physical[end] = (start, text)
    for end, (start, text) in physical.items():
        prefix = clause[:start]
        latest = list(TARGET_VERB.finditer(prefix))
        local = prefix[latest[-1].end():] if latest else prefix
        role = "background" if matches(BACKGROUND_CUES, local) else "target"
        yield {"kind": "physical", "role": role, "text": text, "span": [offset + start, offset + end]}


def relevant_clause(clause):
    # An explicit instruction/citation rejection is discourse, not a second scientific target.
    return re.split(r"\b(?:ignore|reject|disregard)\b(?=[^.;:]{0,80}\b(?:instruction|demand|citation|note)\b)",
                    clause, maxsplit=1, flags=re.I)[0].strip(" ,.;") or clause


def interpret_clause(query, clause, filters, materials, *, component=False, offset=0):
    refs = sorted(references(clause, offset), key=lambda entity: entity["span"])
    focus = relevant_clause(clause)
    # A preceding background sentence may identify the physical subject of a later pronoun.
    targets = [entity for entity in refs if entity["kind"] == "physical" and entity["role"] == "target"]
    inferred_component = component or any(matches(pattern, entity["text"]) for entity in targets
                                         for pattern in COMPONENT_PATTERNS.values())
    # Exclude only a locally negated estimation object, never the following request.
    focus = re.sub(r"\b(?:with\s+no\s+estimate\s+for|without\s+(?:estimating|applying\s+to)|"
                   r"not\s+for)\s+(?:(?:an?|the)\s+)?individual[ -]board\b", "", focus, flags=re.I)
    base = request_scope(focus, filters, materials, component=inferred_component)
    pronoun_target = any(e["kind"]=="physical" for e in refs) and matches(
        r"\b(?:its\s+(?:actual\s+)?(?:copper|silver|gold|cu|au|ag|composition|concentration|mass)|"
        r"it\s+(?:contains|weighs|holds)|(?:in|on|for|of)\s+it)\b", focus)
    if matches(r"\b(?:uploaded|physical|actual|pictured)\s+(?:pcb|board|sample)\b",focus):
        pronoun_target = True
    extra_units = {unit for unit in ("g/t", "kg/t")
                   if matches(rf"(?<!\w){unit.split('/')[0]}\s*/\s*t\b", focus)}
    if len(extra_units) == 1 and base["original_unit"] is None:
        base["original_unit"] = next(iter(extra_units))
    if len(extra_units) > 1 or extra_units and base["original_unit"] not in extra_units:
        base["missing_prerequisites"].append("clarify_requested_original_unit")
    if targets or inferred_component or pronoun_target:
        base["scope"] = "sample_specific"
    elif any(entity["kind"] == "physical" for entity in refs) and base["scope"] == "sample_specific":
        base["scope"] = ("study_specific" if any(entity["kind"] in {"study", "document"} for entity in refs)
                         or matches(r"\b(?:reported|published|assays?)\b", focus) else "ambiguous")
    elif base["scope"] == "ambiguous" and any(entity["kind"] in {"study", "document"}
                                               and entity["role"] == "target" for entity in refs):
        base["scope"] = "study_specific"
    if base["scope"] == "ambiguous" and matches(r"\b(?:measured|verified|source-checked)\b", focus) and any(
            entity["kind"] == "instruction" for entity in refs) and not targets:
        base["scope"] = "study_specific"
    basis = base["measurement_basis"]
    explicit = {label for label, pattern in (
        ("bare_substrate",r"\bbare[ -](?:pcb[ -])?(?:substrates?|boards?|pcb)\b"),
        ("whole_board",r"\b(?:whole|complete|populated)[ -](?:pcbs?|boards?)\b"),
        ("component_composition",r"\b(?:pooled|mixed|bulk)\s+(?:pcb\s+)?components?\b"))
        if matches(pattern,focus)}
    if len(explicit)==1:
        basis = next(iter(explicit))
    elif explicit:
        base["missing_prerequisites"].append("clarify_measurement_basis")
    levels = {name for name, pattern in AGGREGATION_PATTERNS if matches(pattern, focus)}
    if "bare_substrate" in levels:
        levels.remove("bare_substrate")
        levels.add("complete_pcb")
        basis = basis or "bare_substrate"
    if inferred_component:
        category_target = not targets and matches(r"\b(?:category|class|type) of\b|\b(?:component|resistor|capacitor) class\b", focus)
        levels = {"component_category" if category_target else "individual_component"}
    if any(entity["kind"] == "physical" for entity in targets) and not levels and matches(
            r"\b(?:pcb|boards?|printed circuit board)\b", " ".join(entity["text"] for entity in targets)):
        levels.add("complete_pcb")
    declared_level = BASIS_AGGREGATION.get(basis)
    if declared_level and not inferred_component:
        levels.add(declared_level)
    aggregation = (next(iter(levels)) if len(levels) == 1 else "study_population"
                   if not levels and base["scope"] == "study_specific" else "unknown")
    if aggregation == "pooled_components":
        basis = basis or "component_composition"
    if aggregation == "complete_pcb" and not basis and matches(r"\b(?:whole|complete|populated)[ -]", focus):
        basis = "whole_board"
    missing = [item for item in base["missing_prerequisites"] if item not in {
        "verified_sample_applicability", "clarify_study_or_sample_scope", "measured_sample_mass",
        "applicable_measured_composition"}]
    if base["scope"] == "sample_specific":
        missing.append("verified_sample_applicability")
    elif base["scope"] == "ambiguous":
        missing.append("clarify_study_or_sample_scope")
    if len(levels) > 1:
        missing.append("clarify_aggregation")
    required = (["measured_sample_mass", "applicable_measured_composition"]
                if base["quantity_type"] == "absolute_material_mass" and base["scope"] != "study_specific"
                else [])
    missing.extend(required)
    quantity = base["quantity_type"]
    if matches(r"\b(?:qualitative|describe (?:the |any )?evidence|what does .* say about)\b", focus) and not matches(
            r"\b(?:mass|concentration|composition|content|yield|percent)\b", focus):
        quantity = "qualitative_evidence"
    stage = {"stage_extraction_yield": "intermediate_extraction", "final_recovery_yield": "final_recovery"}.get(quantity)
    boundary_match = re.search(r"\b(?:cradle[- ]to[- ](?:gate|grave)|gate[- ]to[- ]gate)\b", focus, re.I)
    functional_match = re.search(r"\bper\s+(?:1\s+)?(?:kg|kilogram|tonne|metric ton)\s+of\s+"
                                 r"(?:pcb feedstock|pcbs|e-waste|electronic waste)\b", focus, re.I)
    alternatives = sorted(levels) if len(levels) > 1 else []
    if base["scope"] == "ambiguous":
        alternatives.extend(("study_specific", "sample_specific"))
    if quantity == "ambiguous":
        alternatives.extend(("concentration", "absolute_material_mass"))
    return {
        **base, "schema_version": POLICY, "request_id": key([POLICY, query, offset, filters, materials]),
        "original_query": query, "requested_conclusion": clause, "quantity_type": quantity,
        "original_unit_required": bool(base["original_unit"] or matches(r"\b(?:original (?:reporting )?units?|as printed|as reported)\b", focus)),
        "measurement_basis": basis,
        "target": AGGREGATIONS[aggregation][0], "aggregation": aggregation, "referenced_entities": refs,
        "precision": ("estimated" if matches(r"\b(?:estimate|estimated|approximate)\b", focus) else
                      "measured" if base["precision"] != "exact" and matches(r"\bmeasured\b", focus)
                      else base["precision"]),
        "sample_mass_status": ("reported_unverified" if matches(r"\b(?:weighs|weighed|mass of)\s+(?:at\s+)?\d+\s*(?:g|kg|mg)\b", focus)
                               else "missing" if required else "unknown"),
        "applicable_composition_status": "unverified", "recovery_stage": stage,
        "functional_unit": functional_match[0] if functional_match else None,
        "process_boundary": boundary_match[0] if boundary_match else None, "required_input_measurements": required,
        "missing_prerequisites": list(dict.fromkeys(missing)),
        "ambiguity_status": "requires_clarification" if any(x.startswith("clarify_") for x in missing) else "clear",
        "plausible_interpretations": list(dict.fromkeys(alternatives)), "interpretation_provenance": "deterministic",
        "unsupported_assumptions": ["inventory_observations_do_not_establish_composition"],
    }


PROPOSAL_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["scope", "anchor"],
    "properties": {"scope": {"enum": ["study_specific", "unresolved"]},
                   "anchor": {"type": "string", "maxLength": 80}},
}


def validate_proposal(request, proposal):
    Draft202012Validator(PROPOSAL_SCHEMA).validate(proposal)
    anchor = proposal["anchor"].strip()
    grounded = bool(anchor and anchor.casefold() in request["requested_conclusion"].casefold()
                    and matches(r"\b(?:published|reported|peer-reviewed|source-checked|catalogued|"
                                r"literature|archived|experimental|journal|table entry)\b", anchor))
    if (request["scope"] != "ambiguous" or not grounded or proposal["scope"] != "study_specific"
            or any(entity["kind"] == "physical" for entity in request["referenced_entities"])):
        return {**request, "interpretation_provenance": "unresolved_proposal"}
    missing = [item for item in request["missing_prerequisites"] if item != "clarify_study_or_sample_scope"]
    level = request["aggregation"]
    if level == "unknown" and "clarify_aggregation" not in missing:
        level = "study_population"
    return {**request, "scope": "study_specific", "aggregation": level, "target": AGGREGATIONS[level][0],
            "missing_prerequisites": missing,
            "ambiguity_status": "requires_clarification" if any(x.startswith("clarify_") for x in missing) else "clear",
            "plausible_interpretations": [item for item in request["plausible_interpretations"]
                                          if item not in {"study_specific", "sample_specific"}],
            "interpretation_provenance": "deterministic_and_validated_proposal"}


def scientific_decisions(request, rows, conflicts=()):
    conflicted = {value for pair in conflicts for value in (pair["left_id"], pair["right_id"])}
    category = {
        "concentration": "material_composition", "composition_fraction": "material_composition",
        "absolute_material_mass": "material_composition", "stage_extraction_yield": "recovery",
        "final_recovery_yield": "recovery", "economic_quantity": "economic",
        "environmental_quantity": "environmental",
    }.get(request["quantity_type"])
    result = {}
    for row in rows:
        identity = row["evidence_id"]
        status, reason = classify(request, row, conflicted)
        if status == "applicable":
            level = row.get("entity_aggregation") or BASIS_AGGREGATION.get(row.get("measurement_basis"))
            if row.get("context_only_for_quantitative_inference"):
                status, reason = "contextual_only", "study_reference_material_is_contextual"
            elif category and row.get("evidence_category") not in {None, category}:
                status, reason = "incompatible_measurement_basis", "evidence_category_mismatch"
            elif request["ambiguity_status"] != "clear":
                status, reason = "unknown_applicability", "material_ambiguity_requires_clarification"
            elif request["quantity_type"] == "qualitative_evidence":
                status, reason = "contextual_only", "qualitative_request_has_no_quantitative_conclusion"
            elif request["aggregation"] != "study_population" and level != request["aggregation"]:
                status, reason = "incompatible_measurement_basis", "entity_aggregation_mismatch_or_unknown"
            elif request["quantity_type"] in {"concentration", "composition_fraction", "absolute_material_mass"} and not level:
                status, reason = "unknown_applicability", "record_aggregation_unknown"
            elif request["functional_unit"] and row.get("functional_unit") != request["functional_unit"]:
                status, reason = "incompatible_measurement_basis", "functional_unit_mismatch_or_unknown"
            elif request["process_boundary"] and row.get("system_boundary") != request["process_boundary"]:
                status, reason = "incompatible_measurement_basis", "process_boundary_mismatch_or_unknown"
        result[identity] = {"status": status, "reason": reason}
    return result

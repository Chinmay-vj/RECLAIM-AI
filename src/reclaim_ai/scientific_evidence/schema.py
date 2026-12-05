from dataclasses import asdict, dataclass
import json
import math

from reclaim_ai.scientific_discovery.schemas import identifier

SCHEMA_VERSION = 1
METALS = {"Cu": r"copper|Cu", "Au": r"gold|Au", "Ag": r"silver|Ag"}
BASES = {"whole_board", "bare_substrate", "component_composition", "homogeneous_material",
         "metal_mass_per_component", "recovery_yield"}
UNITS = {"wt%", "ppm", "ppm by mass", "mg/kg", "g/kg", "kg/t", "g/t", "mg/component", "g/component", "mg", "g", "%"}
QUALIFIERS = {"reported", "missing", "below_detection_limit", "unavailable"}
MODEL_REQUIRED = ("target_metal", "page_number", "excerpt", "original_value",
                  "original_unit", "measurement_basis", "sample_description")


def extraction_format(page):
    optional_fields = {name: {"type": [kind, "null"]} for name, kind in {
        "detection_limit": "number", "minimum": "number", "maximum": "number",
        "standard_deviation": "number", "sample_count": "integer", "component_mass_mg": "number",
        "component_class": "string", "manufacturer": "string", "exact_part_number": "string",
        "package_type": "string", "equipment_type": "string", "material_description": "string",
        "measurement_method": "string",
    }.items()}
    properties = {
        **optional_fields,
        "target_metal": {"enum": list(METALS)}, "page_number": {"type": "integer", "enum": [page]},
        "excerpt": {"type": "string"}, "original_value": {"type": ["number", "null"]},
        "original_unit": {"enum": [*sorted(UNITS), None]}, "measurement_basis": {"enum": [*sorted(BASES), None]},
        "sample_description": {"type": ["string", "null"]}, "qualifier": {"enum": sorted(QUALIFIERS)},
        "measurement_status": {"enum": ["measured", "estimated", None]},
    }
    return {"type": "object", "required": ["evidence"], "additionalProperties": False,
            "properties": {"evidence": {"type": "array", "maxItems": 1,
                           "items": {"type": "object", "required": list(MODEL_REQUIRED),
                                     "properties": properties, "additionalProperties": False}}}}


@dataclass
class Claim:
    target_metal: str
    page_number: int | None
    excerpt: str
    original_value: float | None = None
    original_unit: str | None = None
    measurement_basis: str | None = None
    qualifier: str = "reported"
    detection_limit: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    standard_deviation: float | None = None
    sample_count: int | None = None
    component_mass_mg: float | None = None
    component_class: str | None = None
    manufacturer: str | None = None
    exact_part_number: str | None = None
    package_type: str | None = None
    equipment_type: str | None = None
    sample_description: str | None = None
    material_description: str | None = None
    measurement_method: str | None = None
    measurement_status: str | None = None

    def __post_init__(self):
        if self.target_metal not in METALS or self.qualifier not in QUALIFIERS:
            raise ValueError("Invalid metal or measurement qualifier")
        if self.measurement_basis is not None and self.measurement_basis not in BASES:
            raise ValueError("Unknown measurement basis")
        if self.original_unit is not None and self.original_unit not in UNITS:
            raise ValueError("Unsupported unit")
        if self.measurement_status not in {None, "measured", "estimated", "declared"}:
            raise ValueError("Invalid measurement status")
        if self.page_number is not None and (type(self.page_number) is not int or self.page_number < 1):
            raise ValueError("Invalid page number")
        if self.sample_count is not None and (type(self.sample_count) is not int or self.sample_count < 1):
            raise ValueError("Invalid sample count")
        numbers = ("original_value", "detection_limit", "minimum", "maximum",
                   "standard_deviation", "component_mass_mg")
        for name in numbers:
            value = getattr(self, name)
            if value is not None and (type(value) not in {int, float} or not math.isfinite(value)):
                raise ValueError(f"Invalid number for {name}")
        for name in ("excerpt", "component_class", "manufacturer", "exact_part_number",
                     "package_type", "equipment_type", "sample_description", "material_description",
                     "measurement_method"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip() or len(value) > 1400):
                raise ValueError(f"Invalid text for {name}")
        if not self.excerpt:
            raise ValueError("A supporting excerpt is required")


def model_claims(content):
    data = json.loads(content)
    if (not isinstance(data, dict) or set(data) != {"evidence"}
            or not isinstance(data["evidence"], list) or len(data["evidence"]) > 1):
        raise ValueError("Expected evidence array with at most one record")
    result = []
    for row in data["evidence"]:
        if not isinstance(row, dict) or not set(MODEL_REQUIRED) <= row.keys():
            raise ValueError("Missing candidate evidence fields")
        result.append(asdict(Claim(**row)))
    return result


def evidence_record(source, claim, passage, method):
    data = asdict(claim)
    key = [source["source_id"], source["sha256"], claim.page_number, claim.target_metal,
           claim.original_value, claim.original_unit, claim.measurement_basis, claim.qualifier,
           claim.detection_limit, claim.minimum, claim.maximum, " ".join(claim.excerpt.split()),
           claim.sample_description, claim.material_description]
    return {**data, "evidence_id": identifier(json.dumps(key)), **source,
            "table_reference": passage.get("table"), "section_reference": passage.get("section"),
            "extraction_method": method, "normalized_value": None, "normalized_unit": None,
            "validation_status": "candidate", "review_reason": None}


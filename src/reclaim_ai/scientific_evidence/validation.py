"""Check source support before normalizing measurements."""

import math
import re

from .schema import METALS

MASS_FACTORS = {"mg": 1, "g": 1000, "mg/component": 1, "g/component": 1000}
FRACTION_FACTORS = {"wt%": 10000, "ppm by mass": 1, "mg/kg": 1, "g/kg": 1000, "kg/t": 1000, "g/t": 1}
FRACTION_BASES = {"whole_board", "bare_substrate", "component_composition", "homogeneous_material"}
BASIS = {
    "whole_board": r"\b(?:whole(?:[- ]board)?|entire|as[- ]received|populated)\b.{0,35}\b(?:PCBs?|boards?)\b",
    "bare_substrate": r"\b(?:bare|depopulated|unpopulated)\b.{0,40}\b(?:PCBs?|boards?|substrate)\b",
    "component_composition": r"\b(?:whole|total|entire)\b.{0,25}\bcomponent\b",
    "homogeneous_material": r"\bhomogeneous material\b",
    "metal_mass_per_component": r"\bper component\b|/\s*component\b",
    "recovery_yield": r"\b(?:recovery yield|metal recovery|recovery efficiency)\b",
}
NUMBER = r"(?<![\w.,−–])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[Ee][+-]?\d+)?"


def compact(text):
    return " ".join(text.split())


def normalized(value, unit, basis):
    if basis in FRACTION_BASES and unit in FRACTION_FACTORS:
        return value * FRACTION_FACTORS[unit], "mg/kg"
    if basis == "metal_mass_per_component" and unit in MASS_FACTORS:
        return value * MASS_FACTORS[unit], "mg/component"
    if basis == "recovery_yield" and unit == "%":
        return value, "%"
    return None, None


def validate(record, passage, *, declaration=False):
    def finish(status, reason=None):
        record.update(validation_status=status, review_reason=reason)
        return record

    rejected, manual = "rejected", "manual_review_required"
    value, unit = record["original_value"], record["original_unit"]
    basis, qualifier = record["measurement_basis"], record["qualifier"]
    quote = compact(record["excerpt"])
    if record["page_number"] != passage["page"] or quote not in compact(passage["text"]):
        return finish(rejected, "Excerpt or page does not match the source passage")
    if not re.search(r"\b(?:" + METALS[record["target_metal"]] + r")\b", quote, re.I):
        return finish(rejected, "Excerpt does not identify the target metal")
    measurements = [record[name] for name in ("original_value", "detection_limit", "minimum", "maximum",
                                              "standard_deviation", "component_mass_mg")]
    if any(number is not None and number < 0 for number in measurements):
        return finish(rejected, "Negative mass or statistic")
    low, high = record["minimum"], record["maximum"]
    if ((low is not None and high is not None and low > high)
            or (value is not None and ((low is not None and value < low) or (high is not None and value > high)))):
        return finish(rejected, "Reported value and range are inconsistent")
    if qualifier in {"missing", "unavailable"}:
        return finish(manual, "Missing or unavailable measurement") if value is None else finish(
            rejected, "Missing or unavailable measurements cannot have a point value")
    if qualifier == "below_detection_limit":
        if value is not None or re.search(r"<|below detection|not detected|\bBDL\b", quote, re.I) is None:
            return finish(rejected, "Censored result is unsupported or has a point value")
        return finish(manual, "Censored measurement requires review of the detection limit")
    if value is None or unit is None:
        return finish(manual, "Value or unit is missing")
    effective_unit = "ppm by mass" if unit == "ppm" and re.search(r"\bppm\s+(?:by mass|w/w)\b", quote, re.I) else unit
    number, normalized_unit = normalized(value, effective_unit, basis)
    bounds = [normalized(item, effective_unit, basis)[0] for item in (value, low, high) if item is not None]
    if number is not None and not all(math.isfinite(bound) for bound in bounds):
        return finish(rejected, "Normalized measurement is non-finite")
    if normalized_unit == "mg/kg" and max(bounds) > 1_000_000:
        return finish(rejected, "Mass fraction exceeds 100 percent")
    if normalized_unit == "%" and max(bounds) > 100:
        return finish(rejected, "Recovery yield exceeds 100 percent")
    mass = record["component_mass_mg"]
    if normalized_unit == "mg/component" and mass is not None and max(bounds) > mass:
        return finish(rejected, "Metal mass exceeds component mass")
    if declaration:
        if number is None:
            return finish(manual, "Declaration unit or measurement basis is unsupported")
        record.update(normalized_value=number, normalized_unit=normalized_unit)
        return finish("validation_passed")

    unit_pattern = {
        "wt%": r"wt\s*\.?\s*%", "ppm by mass": r"ppm\s+(?:by mass|w/w)\b",
        "ppm": r"ppm\b", "%": r"(?<!wt)%",
    }.get(unit, re.escape(unit).replace("/", r"\s*/\s*") + r"\b")
    hits = [match for match in re.finditer(f"({NUMBER})\\s*(?:{unit_pattern})", quote, re.I)
            if float(match.group(1)) == value]
    if re.search(r"\d,\d|\d\s+\d{3}\b", quote):
        return finish(manual, "Ambiguous decimal or grouped numerical notation")
    if not hits:
        if passage.get("ambiguous_layout"):
            return finish(manual, "Table alignment or units require checking against the source page")
        return finish(rejected, "Excerpt does not support the claimed number and unit together")
    if number is None:
        return finish(manual, "Unknown or incompatible measurement basis")
    if passage.get("ambiguous_layout"):
        return finish(manual, "Table alignment requires review")
    if record.get("secondary_source"):
        return finish(manual, "Secondary literature synthesis requires checking the primary source")
    if not re.search(BASIS[basis], quote, re.I):
        return finish(manual, "Excerpt lacks an explicit measurement basis")
    if basis == "metal_mass_per_component" and unit in {"mg", "g"} and not re.search(r"\bper component\b", quote, re.I):
        return finish(manual, "Absolute mass has no explicit per-component denominator")
    if not record["sample_description"] or compact(record["sample_description"]).casefold() not in quote.casefold():
        return finish(manual, "Sample identity lacks a direct source anchor")
    names = [name for name, pattern in METALS.items() if re.search(r"\b(?:" + pattern + r")\b", quote, re.I)]
    if (names != [record["target_metal"]] or len(hits) != 1
            or re.search(r"\b(?:respectively|ranged|between|estimated|predicted|not detected)\b|±|[<>]", quote, re.I)):
        return finish(manual, "Metal-to-value pairing or measurement qualifier is ambiguous")
    # A short direct clause must tie the metal to this specific quantity.
    metal = METALS[record["target_metal"]]
    prefix = quote[max(0, hits[0].start() - 65):hits[0].start()]
    if not re.search(r"\b(?:" + metal + r")\b[^;:!?0-9.]{0,55}$", prefix, re.I):
        return finish(manual, "Metal and quantity lack a direct textual relationship")
    if any(record[field] is not None for field in ("minimum", "maximum", "standard_deviation", "sample_count",
                                                    "component_mass_mg")):
        return finish(manual, "Additional numerical statistics require source review")
    for field in ("manufacturer", "exact_part_number", "package_type", "equipment_type", "component_class",
                  "material_description", "measurement_method"):
        if record[field] and compact(record[field]).casefold() not in quote.casefold():
            return finish(manual, f"{field} lacks a direct source anchor")
    if (record["measurement_status"] is not None and
            (record["measurement_status"] != "measured"
             or not re.search(r"\b(?:measured|determined|quantified)\b", quote, re.I))):
        return finish(manual, "Measurement status requires source review")
    record.update(normalized_value=number, normalized_unit=normalized_unit)
    return finish("validation_passed")


"""Normalize only explicitly compatible scientific quantities."""

from decimal import Decimal, InvalidOperation
import re

CONCENTRATION = {"wt%": "10000", "mass fraction": "1000000", "mg/kg": "1", "g/kg": "1000",
                 "ppm by mass": "1", "mg/g": "1000", "kg/tonne": "1000", "g/tonne": "1"}
REPORTED_ALIASES = {"wt.%": "wt%", "kg/t": "kg/tonne", "g/t": "g/tonne",
                    "kg/metric tonne": "kg/tonne", "g/metric tonne": "g/tonne",
                    "mass%": "wt%", "mass-ppm": "ppm by mass", "µg/g": "mg/kg", "μg/g": "mg/kg",
                    "micrograms per gram": "mg/kg", "%w": "wt%", "mg.kg-1": "mg/kg"}
UNCERTAINTY_TYPES = {"standard_deviation", "standard_error", "confidence_interval", "observed_range",
                     "detection_limit", "unspecified", "unspecified_plus_minus"}


def number(value):
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean is not a measurement")
    try:
        text = str(value).strip()
        if re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", text):
            text = text.replace(",", "")
        result = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("Invalid measurement") from exc
    if not result.is_finite() or result < 0:
        raise ValueError("Measurement must be finite and nonnegative")
    return result


def rendered(value):
    return format(value.normalize(), "f") if value is not None else None


def transform(unit, dimension, denominator):
    if not denominator:
        raise ValueError("Missing measurement denominator or functional unit")
    if dimension == "concentration" and unit in CONCENTRATION:
        return Decimal(CONCENTRATION[unit]), "mg/kg", Decimal(1000000)
    if dimension == "absolute_material_mass":
        pairs = {"mg/component": ("1", "mg/component"), "g/component": ("1000", "mg/component"),
                 "mg/board": ("1", "mg/board"), "g/board": ("1000", "mg/board")}
        if unit in pairs and denominator == unit.split("/")[1]:
            factor, normalized = pairs[unit]
            return Decimal(factor), normalized, None
    if dimension in {"leaching_efficiency", "route_recovery_yield", "product_purity"} and unit in ("%", "fraction"):
        return Decimal(".01" if unit == "%" else "1"), "fraction", Decimal(1)
    if dimension == "energy":
        if unit in {"kWh", "Wh", "MJ"}:
            return {"kWh": Decimal(1), "Wh": Decimal(".001"), "MJ": Decimal(1)/Decimal("3.6")}[unit], "kWh", None
        energy, separator, basis = unit.partition("/")
        if separator and energy in {"kWh", "Wh", "MJ"} and denominator == basis:
            factor, unit_root, limit = transform(energy, dimension, denominator)
            return factor, f"{unit_root}/{basis}", limit
    if dimension == "process_throughput":
        if unit == "kg/h" and denominator == "h":
            return Decimal(1), "kg/h", None
        if unit in {"t/day", "tonne/day"} and denominator == "day":
            return Decimal(1000) / Decimal(24), "kg/h", None
    if dimension == "currency":
        if unit == "US cents/lb":
            return Decimal(".01"), "USD/lb", None
        if "/" in unit and len(unit.split("/", 1)[0]) == 3 and unit.split("/", 1)[0].isupper():
            return Decimal(1), unit, None
    if dimension == "environmental_quantity":
        root, separator, basis = unit.partition("/")
        if root in {"g", "kg", "L", "kg CO2e"} and (not separator or basis == denominator):
            factor, normalized = (".001", "kg") if root == "g" else ("1", root)
            return Decimal(factor), f"{normalized}/{basis}" if separator else normalized, None
    raise ValueError(f"Unit {unit!r} is incompatible with {dimension!r}")


def normalize(value, unit, dimension, denominator, *, mass_basis=False):
    normalized = REPORTED_ALIASES.get(unit, unit)
    if normalized == "ppm" and mass_basis:
        normalized = "ppm by mass"
    if normalized == "%" and dimension == "concentration" and mass_basis:
        normalized = "wt%"
    factor, output_unit, upper = transform(normalized, dimension, denominator)
    raw = number(value)
    result = raw * factor if raw is not None else None
    if result is not None and upper is not None and result > upper:
        raise ValueError("Normalized proportion is outside physical bounds")
    return rendered(result), output_unit, factor


def uncertainty(kind=None, value=None, lower=None, upper=None, *, factor=None):
    if kind is not None and kind not in UNCERTAINTY_TYPES:
        raise ValueError("Unsupported uncertainty type")
    value, lower, upper = map(number, (value, lower, upper))
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("Uncertainty interval is reversed")
    return {"uncertainty_type": kind, "uncertainty_value": rendered(value),
            "lower_bound": rendered(lower), "upper_bound": rendered(upper),
            "normalized_uncertainty_value": rendered(value * factor) if factor is not None and value is not None else None,
            "normalized_lower_bound": rendered(lower * factor) if factor is not None and lower is not None else None,
            "normalized_upper_bound": rendered(upper * factor) if factor is not None and upper is not None else None}

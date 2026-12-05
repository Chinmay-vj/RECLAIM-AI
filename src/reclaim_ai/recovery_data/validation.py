"""Domain validation. The value can be absent without becoming zero."""

from datetime import date
from decimal import Decimal, InvalidOperation
import re

CATEGORIES = {"mechanical", "hydrometallurgy", "pyrometallurgy", "biohydrometallurgy"}
STAGES = {"pretreatment", "concentration", "extraction", "separation", "refining", "complete_route"}
FEEDSTOCKS = {"whole_pcb", "bare_substrate", "pooled_components", "pcb_unspecified", "processed_pcb"}
METALS = {"Cu", "Au", "Ag"}
RECOVERY = {
    "extraction_efficiency": {"extraction"}, "leaching_efficiency": {"extraction"},
    "separation_efficiency": {"separation", "refining"}, "concentration_efficiency": {"concentration"},
    "final_recovery_yield": {"complete_route"}, "product_purity": {"concentration", "separation", "refining"},
    "reported_recovery": {"extraction", "complete_route"},
}
COSTS = {"processing_cost", "energy_cost", "transportation_cost", "consumable_cost", "waste_treatment_cost",
         "labour_cost", "capital_expenditure", "operating_expenditure", "commodity_price", "recyclable_sales_price"}
ENV = {
    "greenhouse_gas": {"kg CO2e"}, "electricity": {"kWh"}, "total_energy": {"MJ", "kWh"},
    "water_input": {"L", "m3"}, "water_consumption": {"L", "m3"},
    "waste_generated": {"kg", "g"}, "wastewater_generated": {"kg", "g", "L", "m3"},
}
IMPACT = {"gross_process", "net", "avoided", "direct", "life_cycle"}
STATES = {"candidate", "validation_passed", "manual_review_required", "rejected", "independently_verified"}


def decimal(value):
    try:
        result = Decimal(str(value).replace(",", ""))
    except InvalidOperation:
        raise ValueError("Invalid numerical value") from None
    if not result.is_finite():
        raise ValueError("Non-finite numerical value")
    return result


def render(value):
    return format(value.normalize(), "f")


def validate_processes(processes):
    for key, process in processes.items():
        if (not key or process["category"] not in CATEGORIES or process["stage"] not in STAGES
                or not process["feedstocks"] or not set(process["feedstocks"]) <= FEEDSTOCKS
                or not set(process["metals"]) <= METALS
                or (process["category"] == "mechanical" and process["stage"] in {"refining", "complete_route"})):
            raise ValueError(f"Invalid taxonomy entry: {key}")


def validate(row, processes):
    record = {**row, "normalized_value": None, "normalized_unit": None, "review_reason": None}

    def finish(status, reason=None):
        return record | {"validation_status": status, "review_reason": reason}

    manual, rejected = "manual_review_required", "rejected"
    metric, domain = row.get("metric"), row.get("domain")
    if not row.get("source_url") or not row.get("excerpt") or not row.get("page"):
        return finish(manual, "Citation, page or supporting excerpt unavailable")
    if not re.fullmatch(r"[0-9a-f]{64}", row.get("source_sha256") or "") or row.get("citation_match") is not True:
        return finish(manual, "Source hash or source-text match unavailable")
    if row.get("original_value") is None:
        return finish(manual, "Numerical value unavailable")
    try:
        value = decimal(row["original_value"])
        low = decimal(row["minimum"]) if row.get("minimum") is not None else None
        high = decimal(row["maximum"]) if row.get("maximum") is not None else None
        deviation = decimal(row["standard_deviation"]) if row.get("standard_deviation") is not None else None
    except ValueError as exc:
        return finish(rejected, str(exc))
    if ((low is not None and low > value) or (high is not None and high < value)
            or (deviation is not None and deviation < 0)):
        return finish(manual, "Inconsistent reported uncertainty bounds")
    if row.get("sample_count") is not None and (type(row["sample_count"]) is not int or row["sample_count"] < 1):
        return finish(manual, "Invalid sample count")

    process = processes.get(row.get("process"))
    if row.get("target_metal") is not None and row["target_metal"] not in METALS:
        return finish(rejected, "Unsupported target metal")
    if process:
        if row.get("stage") != process["stage"] or row.get("feedstock") not in process["feedstocks"]:
            return finish(manual, "Process stage or feedstock compatibility is unconfirmed")
        if row.get("target_metal") and row["target_metal"] not in process["metals"]:
            return finish(manual, "Target metal compatibility is unconfirmed")
    elif metric != "commodity_price":
        return finish(manual, "Process compatibility is unconfirmed")
    if row.get("scale_extrapolated") or row.get("uncertain_layout"):
        return finish(manual, "Scale extrapolation or uncertain table layout")

    unit = row.get("original_unit")
    bounds = [number for number in (value, low, high) if number is not None]
    if domain == "recovery":
        if metric not in RECOVERY or row.get("stage") not in RECOVERY[metric]:
            return finish(manual, "Ambiguous recovery metric or stage")
        if not row.get("measurement_basis") or not row.get("scale") or not row.get("target_metal"):
            return finish(manual, "Recovery denominator, scale or target metal unavailable")
        if metric == "reported_recovery":
            return finish(manual, "Source recovery boundary remains ambiguous")
        if unit not in {"%", "fraction"}:
            return finish(manual, "Unsupported recovery unit")
        divisor = 100 if unit == "%" else 1
        if any(not 0 <= number / divisor <= 1 for number in bounds):
            return finish(manual, "Recovery fraction outside [0, 1]")
        value, unit = value / divisor, "fraction"
    elif domain == "economic":
        if metric not in COSTS or not re.fullmatch(r"[A-Z]{3}", row.get("currency") or ""):
            return finish(manual, "Economic category or currency missing")
        reference_year, price_date = row.get("price_year"), row.get("price_date")
        if price_date:
            try:
                dated_year = date.fromisoformat(price_date).year
            except (TypeError, ValueError):
                return finish(manual, "Invalid price date")
            if reference_year is not None and reference_year != dated_year:
                return finish(manual, "Price date conflicts with price year")
        elif type(reference_year) is not int or not 1900 <= reference_year <= 2100:
            return finish(manual, "Price date or reference year missing")
        if not row.get("region") or (metric != "commodity_price" and not row.get("scale")):
            return finish(manual, "Economic geography or process scale missing")
        denominators = {
            "commodity_price": {"kg", "t", "lb", "troy_oz"},
            "recyclable_sales_price": {"kg_feedstock", "kg_metal"},
            "processing_cost": {"kg_feedstock", "kg_metal"},
            "energy_cost": {"kWh", "kg_feedstock", "kg_metal"},
            "capital_expenditure": set(),
            "operating_expenditure": {"year", "kg_feedstock", "kg_metal"},
        }.get(metric, {"kg_feedstock", "kg_metal", "year"})
        allowed = {row["currency"] + "/" + basis for basis in denominators}
        if metric == "capital_expenditure":
            allowed.add(row["currency"])
        if metric == "commodity_price" and row["currency"] == "USD":
            allowed.add("US cents/lb")
        if unit not in allowed or min(bounds) < 0:
            return finish(manual, "Unsupported economic unit or negative cost")
        if metric == "commodity_price" and not row.get("target_metal"):
            return finish(manual, "Commodity metal missing")
        if unit == "US cents/lb":
            value, unit = value / 100, "USD/lb"
    elif domain == "environmental":
        if metric not in ENV or unit not in ENV[metric]:
            return finish(manual, "Environmental metric or unit is incompatible")
        if not row.get("functional_unit") or not row.get("system_boundary"):
            return finish(manual, "LCA functional unit or system boundary missing")
        if metric == "greenhouse_gas" and row.get("impact_scope") not in IMPACT:
            return finish(manual, "Emissions accounting scope missing")
        if min(bounds) < 0 and not (metric == "greenhouse_gas" and row.get("impact_scope") == "net"):
            return finish(manual, "Negative value outside net-impact accounting")
        # Keep the original functional unit and physical numerator; no cross-boundary conversion.
    else:
        return finish(rejected, "Unsupported evidence domain")
    record.update(normalized_value=render(value), normalized_unit=unit)
    return finish("validation_passed")


def compatible_environment(left, right):
    fields = ("metric", "functional_unit", "system_boundary", "impact_scope", "region",
              "electricity_mix", "allocation", "scale")
    required = {"metric", "functional_unit", "system_boundary", "region", "scale"}
    if left.get("metric") == "greenhouse_gas":
        required |= {"impact_scope", "electricity_mix", "allocation"}
    return (all(left.get(key) is not None for key in required)
            and all(left.get(key) == right.get(key) for key in fields)
            and left.get("normalized_unit") == right.get("normalized_unit"))


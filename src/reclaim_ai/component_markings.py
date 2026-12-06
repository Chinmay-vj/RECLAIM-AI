"""Deterministic, class-scoped interpretations of unverified PCB markings."""

import re

RULES_VERSION = "reclaim-marking-rules-v1"
SOURCES = {
    "resistor_marking": "https://wwwlegacy.vishay.com/docs/49617/_color_code_card_draloric_resistors_vmn_ms6212_1501.pdf#page=3",
    "zero_ohm_marking": "https://www.vishay.com/docs/30432/wfz-jumper.pdf",
    "capacitor_marking": "https://www.marutsu.co.jp/contents/shop/marutsu/datasheet/RDER71H104K0P1H03B.pdf#page=5",
    "unit_prefixes": "https://www.bipm.org/en/measurement-units/si-prefixes",
}
TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*")
PART = re.compile(r"(?=.{4,24}$)(?=.*[A-Za-z])(?=.*[0-9])[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*")
DECIMAL = r"[0-9]{1,8}(?:\.[0-9]{1,8})?|\.[0-9]{1,8}"
UNITS = {
    "Capacitor": {"pF": "capacitance", "nF": "capacitance", "uF": "capacitance",
                  "µF": "capacitance", "μF": "capacitance", "mF": "capacitance", "F": "capacitance", "V": "voltage_rating"},
    "Oscillator": {"Hz": "frequency", "kHz": "frequency", "MHz": "frequency", "GHz": "frequency"},
}
CAPACITORS = {"Capacitor", "Electrolytic Capacitor"}
PART_CLASSES = {"IC", "Transistor", "Diode"}


def quantity(kind, value, unit, marking, rule):
    return {"quantity": kind, "value": value, "unit": unit, "marking": marking,
            "rule": rule, "verification_status": "unverified_candidate"}


def scaled_digits(token):
    return int(token[:-1]) * 10 ** int(token[-1])


def resistance(token):
    if token in {"0", "00", "000", "0000", "00000", "0R0"}:
        return quantity("resistance", 0, "ohm", token, "zero_ohm_marking")
    if re.fullmatch(r"[1-9][0-9]{2,3}", token):
        return quantity("resistance", scaled_digits(token), "ohm", token, "resistor_significand_multiplier")
    if re.fullmatch(r"[0-9]{0,4}R[0-9]{1,4}|[0-9]{1,4}R", token):
        return quantity("resistance", float(token.replace("R", ".")), "ohm", token, "resistor_R_decimal")
    if re.fullmatch(r"[0-9]{0,6}\.[0-9]{1,6}", token):
        return quantity("resistance", float(token), "ohm", token, "resistor_explicit_decimal")
    return None


def interpret_text(raw, class_name, *, ceramic_numeric=False):
    normalized = " ".join(raw.split())
    tokens = normalized.split() if class_name == "Resistor" else TOKEN.findall(normalized)
    specifications, parts, unresolved = [], [], []
    if class_name == "Resistor":
        for token in tokens:
            candidate = resistance(token)
            if candidate is not None:
                specifications.append(candidate)
            else:
                unresolved.append({"token": token, "kind": "unsupported_resistor_code"})
    if class_name in CAPACITORS or class_name == "Oscillator":
        units = UNITS["Capacitor" if class_name in CAPACITORS else class_name]
        pattern = r"(?<![\w.])(" + DECIMAL + r")\s*(" + "|".join(map(re.escape, units)) + r")(?!\w)"
        def explicit_quantity(match):
            number, unit = match.groups()
            canonical_unit = "uF" if unit in {"µF", "μF"} else unit
            specifications.append(quantity(units[unit], float(number), canonical_unit, match[0], "explicit_unit"))
            return " "
        remaining = re.sub(pattern, explicit_quantity, normalized)
        remaining_tokens = TOKEN.findall(remaining)
        for token in remaining_tokens:
            if (ceramic_numeric and class_name == "Capacitor" and len(remaining_tokens) == 1
                    and re.fullmatch(r"[1-9][0-9]{2}", token)
                    and not any(q["quantity"] == "capacitance" for q in specifications)):
                specifications.append(quantity("capacitance", scaled_digits(token), "pF", token,
                                               "explicitly_enabled_ceramic_code"))
            else:
                unresolved.append({"token": token, "kind": "unresolved_numeric_or_marking"})
    if class_name in PART_CLASSES:
        for token in tokens:
            if re.fullmatch(r"(?:SOT|SOIC|TSSOP|QFN|DFN|DIP|BGA)[0-9-]{1,5}", token.upper()):
                unresolved.append({"token": token, "kind": "possible_package_marking_token"})
            elif PART.fullmatch(token):
                parts.append(token)
            elif token.isdecimal():
                unresolved.append({"token": token, "kind": "possible_lot_or_date_token"})
            elif class_name in {"Diode", "Transistor"} and len(token) <= 6:
                unresolved.append({"token": token, "kind": "possible_short_device_marking"})
            else:
                unresolved.append({"token": token, "kind": "unresolved_manufacturer_package_or_lot_token"})
    if class_name not in PART_CLASSES | CAPACITORS | {"Resistor", "Oscillator"}:
        unresolved = [{"token": token, "kind": "uninterpreted_marking"} for token in tokens]

    distinct_values = {}
    for spec in specifications:
        distinct_values.setdefault(spec["quantity"], set()).add((spec["value"], spec["unit"]))
    conflict = any(len(values) > 1 for values in distinct_values.values())
    state = ("no_text" if not normalized else "ambiguous" if conflict else "parsed_candidate" if specifications or parts
             else "unsupported" if class_name == "Resistor" else "raw_text_only")
    return {"raw_text": raw, "normalized_text": normalized, "normalization": "whitespace_only",
            "tokens": tokens, "state": state, "syntax_valid": bool(specifications or parts),
            "candidate_part_numbers": list(dict.fromkeys(parts)), "specifications": specifications,
            "unresolved_tokens": unresolved}


def interpret_observation(observation, class_name, *, ceramic_numeric=False):
    readings = []
    for candidate in (observation or {}).get("candidates", []):
        if candidate["text"].strip():
            readings.append({"candidate_id": candidate["candidate_id"], "rotation_ccw": candidate["rotation_ccw"],
                             **interpret_text(candidate["text"], class_name, ceramic_numeric=ceramic_numeric)})
    evidence = [row for row in readings if row["syntax_valid"]]
    meanings = {(tuple(row["candidate_part_numbers"]), tuple(
        (q["quantity"], q["value"], q["unit"]) for q in row["specifications"])) for row in evidence}
    ambiguous = (bool((observation or {}).get("ambiguous")) or len(meanings) > 1
                 or any(row["state"] == "ambiguous" for row in readings))
    specifications = {}
    part_numbers = {}
    for row in evidence:
        for part in row["candidate_part_numbers"]:
            part_numbers.setdefault(part, []).append(row["candidate_id"])
        for claim in row["specifications"]:
            key = (claim["quantity"], claim["value"], claim["unit"], claim["rule"])
            entry = specifications.setdefault(key, {**claim, "evidence_candidate_ids": []})
            entry["evidence_candidate_ids"].append(row["candidate_id"])
    state = ("ambiguous" if ambiguous else "parsed_candidate" if evidence else "no_text" if not readings
             else readings[0]["state"])
    return {"state": state, "readings": readings,
            "candidate_part_numbers": [{"value": part, "evidence_candidate_ids": ids,
                                        "verification_status": "unverified_candidate"}
                                       for part, ids in part_numbers.items()],
            "candidate_electrical_specifications": list(specifications.values()),
            "ambiguous": ambiguous, "identity_verification_status": "unverified"}

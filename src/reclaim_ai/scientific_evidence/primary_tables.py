"""Extract explicitly identified numeric columns from a known primary study."""

import re

from reclaim_ai.scientific_discovery.downloader import file_hash
from .pdf import pymupdf
from .schema import Claim, evidence_record
from .validation import normalized

DOI = "10.13044/j.sdewes.d7.0312"
HASH = "bd74901cbcf5eb75966579ebd047cc0356780a5a1c12b528ab0e9d422393249c"
PCB_TYPES = {"CPOLD": "older mobile phone", "CPNEW": "newer mobile phone", "COLD": "older computer",
             "CNEW": "newer computer", "CRT": "CRT equipment", "LCDCSP": "LCD computer signal processing",
             "LCDSR": "LCD screen"}
# All geometry is tied to the exact publisher version above. Column centers must
# match the metal headers before any body value is associated with a metal.
TABLES = {
    "Table 2": (157, 168, 241, ("CPOLD", "CPNEW", "COLD", "CNEW", "CRT", "LCDCSP", "LCDSR")),
    "Table 3": (338, 349, 457, tuple(f"{label}({suffix})"
                                   for label in ("COLD", "CNEW", "CRT", "LCDCSP", "LCDSR")
                                   for suffix in ("E", "B"))),
}
NUMERIC = re.compile(r"(?:\d+|\d{1,3}(?:,\d{3})+)\.\d{2}")
UNITS = {"Cu": "kg/t", "Ag": "g/t", "Au": "g/t"}


def read_table(words, table):
    header_y, start, end, expected = TABLES[table]
    title_y = 117 if table == "Table 2" else 274
    caption = " ".join(w[4] for w in sorted(words, key=lambda w: w[0]) if abs(w[1] - title_y) < 3)
    if not caption.startswith(table + "."):
        raise ValueError(f"{table} caption missing")
    headings = {w[4]: (w[0] + w[2]) / 2 for w in words if abs(w[1] - header_y) < 2 and w[4] in UNITS}
    units = {w[4] for w in words if header_y - 24 <= w[1] < header_y}
    if set(headings) != UNITS.keys() or not {"[kg/t]", "[g/t]"} <= units:
        raise ValueError(f"{table} lacks expected metal or unit headers")
    row_labels = sorted((w for w in words if start <= w[1] <= end and w[0] < 105), key=lambda w: w[1])
    if tuple(w[4] for w in row_labels) != expected:
        raise ValueError(f"{table} sample labels do not match the source layout")
    for label in row_labels:
        cells = {}
        for metal, col in headings.items():
            matches = [w[4] for w in words if abs(w[1] - label[1]) < 2 and abs((w[0] + w[2])/2-col) < 9]
            if len(matches) != 1 or NUMERIC.fullmatch(matches[0]) is None:
                raise ValueError(f"Ambiguous {table} cell for {label[4]} / {metal}")
            cells[metal] = matches[0]
        yield label[4], cells


def extract(path, source, logger):
    if file_hash(path) != HASH or source["sha256"] != HASH:
        raise ValueError("The primary table recipe requires the exact publisher PDF")
    with pymupdf.open(path) as document:
        page = document[6]
        words = page.get_text("words")
        output = []
        for table in TABLES:
            logger.info("Primary PDF %s, page 7 (printed 596), %s", DOI, table)
            for sample, cells in read_table(words, table):
                basis = ("whole_board" if table == "Table 2" else
                         "bare_substrate" if sample.endswith("(B)") else "component_composition")
                for metal, token in cells.items():
                    unit = UNITS[metal]
                    value = float(token.replace(",", ""))
                    quote = f"{table} | Sample type: {sample} | {metal} [{unit}] | {token}"
                    claim = Claim(metal, 7, quote, original_value=value, original_unit=unit,
                                  measurement_basis=basis, sample_description=sample,
                                  equipment_type=PCB_TYPES[sample.split("(")[0]], measurement_method="AAS")
                    row = evidence_record(source, claim, {"table": table, "section": "Results and discussion"},
                                          "deterministic_pdf_table")
                    normalized_value, normalized_unit = normalized(value, unit, basis)
                    row.update(original_value_text=token, printed_page="596", normalized_unit=normalized_unit,
                               normalized_value=round(normalized_value, 8), validation_status="validation_passed",
                               citation_locator={"sample_row": sample, "column": metal, "method_page": 5},
                               measurement_status=("measured" if sample in {"CPOLD", "CPNEW"} else None))
                    if table == "Table 2" and sample not in {"CPOLD", "CPNEW"}:
                        row["measurement_context"] = "Whole-board aggregate; the study assayed separated fractions."
                    if not 0 <= normalized_value <= 1_000_000:
                        row.update(validation_status="rejected", review_reason="Mass fraction exceeds bounds",
                                   normalized_value=None, normalized_unit=None)
                    output.append(row)
    return output


"""Preliminary cell-level checks against a separately transcribed reference."""

from collections import Counter
import csv

from .primary_tables import DOI


def evaluate(path, records):
    with path.open(encoding="utf-8", newline="") as stream:
        reference = list(csv.DictReader(stream))
    index = {(row["table_reference"], row["sample_description"], row["citation_locator"]["column"]): row
             for row in records if row.get("doi") == DOI
             and row.get("extraction_method") == "deterministic_pdf_table"}
    totals = Counter()
    for ref in reference:
        row = index.get((ref["table"], ref["sample"], ref["metal"]))
        if row is None:
            continue
        totals["present"] += 1
        totals["value"] += row["original_value"] == float(ref["value"].replace(",", ""))
        totals["unit"] += row["original_unit"] == ref["unit"]
        totals["basis"] += row["measurement_basis"] == ref["basis"]
        totals["metal"] += row["target_metal"] == ref["metal"]
        totals["citation"] += (str(row["page_number"]) == ref["page"]
                               and row.get("printed_page") == ref["printed_page"]
                               and bool(row["source_url"] and row["sha256"] and row["excerpt"]))
    size = len(reference)
    matching = [row for row in records if row.get("doi") == DOI
                and row.get("extraction_method") == "deterministic_pdf_table"]
    return {
        "status": "preliminary", "reference_records": size, "reference_doi": DOI,
        "metrics": {name: {"matched": totals[name], "total": size}
                    for name in ("present", "value", "unit", "basis", "metal", "citation")},
        "missing_reference_records": size - totals["present"],
        "table_key_duplicates": len(matching) - len(index),
        "table_records_checked_for_duplicates": len(matching),
        "rejected_incorrect_basis": sum(row.get("review_code") == "incompatible_mass_basis" for row in records),
        "basis_review_examples": sum(row.get("review_code") in {"incompatible_mass_basis", "denominator_unverified"}
                                     and not row.get("supersedes") for row in records),
    }


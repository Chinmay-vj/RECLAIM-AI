"""Source checks for explicitly located primary composition cells."""

from functools import lru_cache
import re

import pymupdf

from reclaim_ai.scientific_evidence.primary_tables import DOI, HASH, TABLES, UNITS, read_table
from .evidence_schema import record

CHECK = "Original publisher document, metal and unit headers, table row, sample basis and measurement method checked"


@lru_cache(maxsize=8)
def page_text(path, page):
    with pymupdf.open(path) as pdf:
        if page is None or not 1 <= page <= len(pdf):
            return None
        return pdf[page-1].get_text(sort=True)


@lru_cache(maxsize=2)
def checked_cells(path):
    with pymupdf.open(path) as pdf:
        words = pdf[6].get_text("words")
        method = pdf[4].get_text()
        if not re.search(r"atomic absorption|\bAAS\b", method, re.I):
            return {}
        return {(table, sample, metal): float(text.replace(",", ""))
                for table in TABLES for sample, cells in read_table(words, table)
                for metal, text in cells.items()}


def composition(raw, source):
    basis = raw.get("measurement_basis")
    metal = raw.get("target_metal")
    table, page = raw.get("table_reference"), raw.get("page_number")
    sample = raw.get("sample_description")
    historic = raw.get("validation_status")
    dimension = "absolute_material_mass" if basis == "metal_mass_per_component" else "concentration"
    denominators = {"whole_board": "mass_of_studied_board_or_board_aggregate",
                    "bare_substrate": "mass_of_bare_substrate_fraction",
                    "component_composition": "mass_of_separated_component_fraction",
                    "metal_mass_per_component": "component"}
    denominator = denominators.get(basis)
    status = ("rejected" if historic == "rejected" else "structurally_validated" if historic == "validation_passed"
              else "unresolved")
    verification = None
    document = source.get("document")
    if (status == "structurally_validated" and source.get("doi") == DOI and source.get("source_fingerprint") == HASH
            and page == 7 and raw.get("original_unit") == UNITS.get(metal) and raw.get("measurement_method") == "AAS"
            and ((table == "Table 2" and basis == "whole_board") or
                 (table == "Table 3" and ((sample.endswith("(B)") and basis == "bare_substrate") or
                                          (sample.endswith("(E)") and basis == "component_composition"))))):
        observed = checked_cells(document["path"]).get((table, sample, metal))
        if observed == raw.get("original_value"):
            status, verification = "source_checked", CHECK
    constraints = [value for value in (raw.get("measurement_context"), raw.get("review_reason")) if value]
    if basis == "component_composition":
        constraints.append("Concentration in a separated mixed component fraction, with no named-component or per-part mass inference.")
    return record(source, raw, category="material_composition", dimension=dimension, metric="metal_content",
                  material=metal, waste="pcb_assembly" if basis in {"whole_board", "bare_substrate", "component_composition"} else None,
                  component=raw.get("component_class"), basis=basis, denominator=denominator,
                  sample=raw.get("sample_count"),
                  conditions={"sample": sample, "equipment": raw.get("equipment_type"),
                              "measurement_context": raw.get("measurement_context")},
                  method=raw.get("measurement_method"), page=page, table=table, section=raw.get("section_reference"),
                  locator={"page": page, "table": table, "row": sample, "column": metal},
                  status=status, measured=raw.get("original_value"), unit=raw.get("original_unit"),
                  uncertainty_kind="standard_deviation" if raw.get("standard_deviation") is not None else
                  "observed_range" if raw.get("minimum") is not None and raw.get("maximum") is not None else
                  "detection_limit" if raw.get("detection_limit") is not None else None,
                  spread=raw.get("standard_deviation") if raw.get("standard_deviation") is not None else raw.get("detection_limit"),
                  lower=raw.get("minimum"), upper=raw.get("maximum"), constraints=constraints,
                  mass_basis=bool(denominator and dimension == "concentration"), detail=verification)


def recovery_domain(raw, source):
    category, metric = raw["domain"], raw["metric"]
    dimension = ("leaching_efficiency" if metric == "leaching_efficiency" else "currency" if category == "economic"
                 else "energy" if metric == "electricity" else "environmental_quantity")
    unit = raw.get("original_unit")
    denominator = (raw.get("functional_unit") if category == "environmental" else raw.get("measurement_basis"))
    if category == "economic" and unit and "/" in unit:
        denominator = "per " + unit.split("/")[-1]
    conditions = {field: raw[field] for field in ("feedstock", "feedstock_description", "scale", "stage", "run",
                  "price_year", "region", "currency", "system_boundary", "allocation", "electricity_mix", "study_type",
                  "process", "category", "impact_scope") if raw.get(field) is not None}
    page = raw.get("page")
    historic = raw.get("validation_status")
    status = "structurally_validated" if historic == "validation_passed" else "unresolved"
    if status == "structurally_validated" and source.get("document") and page             and page_text(source["document"]["path"], page):
        status = "source_located"
    constraints = [value for value in (raw.get("review_reason"), raw.get("measurement_basis"),
                                       raw.get("system_boundary")) if value]
    if category == "recovery":
        constraints.append("Stage-specific extraction efficiency. No overall recovery or scale transfer implied.")
    if category == "economic":
        constraints.append("Historical benchmark quote. No scrap sale, processing cost or future revenue implied.")
    if category == "environmental":
        constraints.append("Modeled inventory with the recorded functional unit and system boundary.")
    return record(source, raw, category=category, dimension=dimension, metric=metric, material=raw.get("target_metal"),
                  waste="pcb_assembly" if raw.get("feedstock") in {"processed_pcb", "pcb_unspecified"} else None,
                  basis=raw.get("measurement_basis") or raw.get("system_boundary"),
                  denominator=denominator, page=page, table=raw.get("table"),
                  locator={"page": page, "table": raw.get("table"), "stage": raw.get("stage"),
                           "run": raw.get("run"), "price_year": raw.get("price_year")},
                  conditions=conditions, status=status, measured=raw.get("original_value"), unit=unit,
                  constraints=constraints)


def new_measurements(source):
    """Read only specific original columns. Comparison columns are never imported."""
    if not source.get("document"):
        return []
    identifier = source["source_key"]
    if identifier == "10.3390/min13030321":
        page, table = 8, "Table 2"
        text = page_text(source["document"]["path"], page)
        if not all(marker in text for marker in (table, "Concentration (ppm)", "Untreated WPCBs", "Solder-Mask-Free WPCBs")):
            raise ValueError("New composition table headers differ from the verified publisher version")
        method = "ICP-OES"
        units = "ppm by mass"
        descriptions = ("Untreated WPCB feedstock", "Solder-mask-free WPCB feedstock")
        metals = ["Cu", "Au"]
        pattern = r"(?m)^\s*{metal}\s+([0-9,.]+)\s*±\s*([0-9.]+)\s+([0-9,.]+)\s*±\s*([0-9.]+)"
        spread_kind = "standard_deviation"
        limitations = "Study-specific prepared feedstocks. No per-component mass or board population extrapolation."
    elif identifier == "jestec:2024:19:5:2038":
        page, table = 6, "Table 1"
        text = page_text(source["document"]["path"], page)
        if not all(marker in text for marker in (table, "Metal composition (% w/w)", "This study", "Zeng et al.")):
            raise ValueError("Original-study column is not located unambiguously")
        method = "ICP-MS"
        units = "wt%"
        metals = ["Cu", "Au", "Ag"]
        descriptions = ("Mobile phone PCB feedstock, This study column",)
        pattern = r"(?m)^\s*(?:Copper|Gold|Silver),\s*{metal}\s+([0-9.]+)\s*±\s*([0-9.]+)"
        spread_kind = "unspecified_plus_minus"
        limitations = "Local mobile-PCB sample, assay assumes complete dissolution. Plus/minus statistic not confirmed."
    else:
        return []
    rows = []
    for metal in metals:
        match = re.search(pattern.format(metal=metal), text)
        if not match:
            raise ValueError(f"Could not associate checked source cell {identifier} {metal}")
        cells = match.groups()
        for index, sample in enumerate(descriptions):
            value, spread = (token.replace(",", "") for token in cells[index*2:index*2+2])
            rows.append(record(source, {
                "excerpt": f"{table} | {sample} | {metal} | {value} +/- {spread} {units}",
                "extraction_method": "publisher_table_cell_check"},
                category="material_composition", dimension="concentration", metric="metal_content", material=metal,
                waste="pcb_assembly", basis="assayed_waste_pcb_feedstock", denominator="mass_of_studied_pcb_feedstock",
                conditions={"sample": sample}, method=method, page=page, table=table, section="Results",
                locator={"page": page, "table": table, "row": metal, "column": sample}, status="source_checked",
                measured=value, unit=units, uncertainty_kind=spread_kind, spread=spread, constraints=[limitations],
                mass_basis=True, detail=CHECK))
    return rows

# Phase 6.2 verifies generated claims separately from Phase 6.1 source ingestion.
CLAIM_FIELDS = (
    "evidence_id", "source_id", "document_id", "source_page", "measured_value",
    "original_unit", "measurement_basis", "material", "component_category",
    "component_identity", "metric", "independent_study_group", "uncertainty_type",
    "uncertainty_value", "lower_bound", "upper_bound",
)
NUMERICAL_CLAIM_FIELDS = {"measured_value", "uncertainty_value", "lower_bound", "upper_bound"}
SOURCE_CHECKED = {"source_checked", "independently_corroborated", "human_reviewed"}


def cite_record(lookup, row, *, document_id=None):
    source = lookup.store.payload("sources", "source_id", row["source_id"])
    if source is None:
        raise ValueError("Missing registered evidence source")
    # A source can link to multiple documents. Require the actual reported source fingerprint.
    documents = lookup.store.execute(
        "SELECT d.document_id FROM documents d WHERE d.content_fingerprint=? AND "
        "(d.source_id=? OR EXISTS (SELECT 1 FROM document_sources ds "
        "WHERE ds.document_id=d.document_id AND ds.source_id=?)) ORDER BY d.document_id",
        (row["source_fingerprint"], row["source_id"], row["source_id"]),
    )
    matching = [identity for (identity,) in documents]
    identity = matching[0] if matching else None
    if document_id and identity != document_id:
        return None
    if identity and row["source_page"] is not None:
        doc = lookup.document(identity)
        if not 1 <= row["source_page"] <= doc["page_count"]:
            raise ValueError("Evidence locator exceeds document page bounds")
    return {
        "document_id": identity, "source_id": row["source_id"],
        "source_page": row["source_page"], "source_table": row["source_table"],
        "source_section": row["source_section"], "source_figure": row["source_figure"],
        "source_locator": row.get("source_locator"), "url": source.get("url"), "doi": source.get("doi"),
        "source_fingerprint": row["source_fingerprint"],
    }


def claim_template(row):
    return {field: (row["citation"]["document_id"] if field == "document_id" else row[field])
            for field in CLAIM_FIELDS}


def check_claim(claim, records):
    from .unit_normalization import number

    row = records.get(claim.get("evidence_id"))
    if row is None:
        return "unknown_or_out_of_scope_evidence"
    if row["verification_status"] not in SOURCE_CHECKED or row["measured_value"] is None:
        return "measurement_not_source_checked"
    if not row["original_unit"] or not row["measurement_basis"] or not row["citation"]["document_id"]:
        return "incomplete_measurement_or_citation"
    expected = claim_template(row)
    if set(claim) != set(expected):
        return "invalid_claim_fields"
    for field, value in expected.items():
        proposed = claim[field]
        if field in NUMERICAL_CLAIM_FIELDS:
            try:
                equivalent = number(value) == number(proposed)
            except ValueError:
                equivalent = False
        else:
            equivalent = type(proposed) is type(value) and proposed == value
        if not equivalent:
            return f"mismatched_{field}"
    return None


def verify_response(response, records, conflicts, blocked, presented_ids):
    accepted, errors = {}, []
    eligible = {row["evidence_id"]: row for row in records if row["evidence_id"] in presented_ids}
    for claim in response["claims"]:
        error = check_claim(claim, eligible)
        if error:
            errors.append(error)
        elif not blocked:
            accepted[claim["evidence_id"]] = claim_template(eligible[claim["evidence_id"]])
    if set(response["conflicts"]) - {row["conflict_id"] for row in conflicts}:
        errors.append("unknown_conflict")
    if errors:
        status = "partially_supported" if accepted else "invalid_claim"
    elif blocked or not accepted:
        status = "insufficient_evidence"
    else:
        status = "supported"
    if conflicts and not blocked:
        status = "conflicting_evidence"
    return {"status": status, "claims": list(accepted.values()), "invalid_claim_reasons": errors,
            "llm_missing_evidence": response["missing_evidence"]}

"""Bounded Phase 6.4 discovery ledger and primary table extraction recipes."""

import re

import pymupdf

from reclaim_ai.rag.evidence_schema import record

JUNG = "10.2320/matertrans.M2017096"
ARDUINO = "10.3390/pr11071911"
METHODS = "10.3390/met11121935"
ELECTRO = "10.3390/met15080826"
GRAVITY = "10.3390/ma15051874"
LCA = "10.3176/proc.2025.2s.03"
SAMPLING = "10.1016/j.wasman.2019.04.041"

SOURCES = (
    ("10.13044/j.sdewes.d7.0312", "whole PCB, bare substrate and pooled parts", "https://www.sdewes.org/jsdewes/pid7.0312", None),
    ("10.1016/j.psep.2018.09.002", "connector pins and component microanalysis", "https://hero.epa.gov/reference/7283689/", None),
    (JUNG, "memory PCB and sorted dismantled fractions", "https://www.jstage.jst.go.jp/article/matertrans/58/7/58_M2017096/_html/-char/en",
     ("jung.pdf", "https://www.jstage.jst.go.jp/article/matertrans/58/7/58_M2017096/_pdf")),
    ("10.1016/j.wasman.2018.02.014", "device-category board composition", "https://doi.org/10.1016/j.wasman.2018.02.014", None),
    (SAMPLING, "representative sampling", "https://hal.science/hal-02182965",
     ("sampling.pdf", "https://hal.science/hal-02182965/document")),
    ("10.1016/j.susmat.2025.e01812", "processing costs and analytical uncertainty", "https://doi.org/10.1016/j.susmat.2025.e01812", None),
    (METHODS, "method comparison and sampling effects", "https://www.mdpi.com/2075-4701/11/12/1935",
     ("methods.pdf", "https://mdpi-res.com/d_attachment/metals/metals-11-01935/article_deploy/metals-11-01935.pdf")),
    (ARDUINO, "single board and named components, reported market quotations", "https://www.mdpi.com/2227-9717/11/7/1911",
     ("arduino.pdf", "https://mdpi-res.com/d_attachment/processes/processes-11-01911/article_deploy/processes-11-01911.pdf")),
    (ELECTRO, "crushed PCB feedstock and separator product composition", "https://doi.org/10.3390/met15080826",
     ("electrostatic.pdf", "https://mdpi-res.com/d_attachment/metals/metals-15-00826/article_deploy/metals-15-00826.pdf")),
    (GRAVITY, "physical concentrate grades and mass yields", "https://www.mdpi.com/1996-1944/15/5/1874",
     ("gravity.pdf", "https://mdpi-res.com/d_attachment/materials/materials-15-01874/article_deploy/materials-15-01874.pdf")),
    (None, "Toxic footprint and materials profile of electronic components in printed circuit boards", "https://escholarship.org/uc/item/9qq3w197", None),
    ("10.1021/es504750q", "formal recycling-chain LCA and inventory supplement", "https://pubs.acs.org/doi/10.1021/es504750q", None),
    ("10.1038/s41598-024-79732-1", "device-level LCA, separate boundary", "https://doi.org/10.1038/s41598-024-79732-1", None),
    (LCA, "mechanical separation LCA", "https://kirj.ee/wp-content/plugins/kirj/pub/proc-2S-2025-291-301_20250602154747.pdf#page=1",
     ("lca.pdf", "https://kirj.ee/wp-content/plugins/kirj/pub/proc-2S-2025-291-301_20250602154747.pdf")),
)

MASS = "mass_of_reported_study_fraction"
METALS = ("Cu", "Au", "Ag")
NUMBER = r"(?:[0-9][0-9,]*(?:\.[0-9]+)?|nd\*?|-)"


def scope_for(part):
    if part == "PCB":
        return "pcb_assembly", "whole_board", "complete_pcb", None
    if part in {"Bare board", "Board"}:
        return "pcb_assembly", "bare_substrate", "complete_pcb", None
    category = {"IC": "IC", "ICC": "IC", "Resistor": "Resistor", "Capacitor": "Capacitor",
                "Capacitors": "Capacitor", "Q. C. Oscillator": "Oscillator", "Push button": "Switch/Button",
                "M7 Diode": "Diode", "Led": "LED", "Transistor": "Transistor"}.get(part)
    if part in {"External pin", "Internal pin"}:
        return "discrete_electronic_component", "measured_connector_pin_fraction", "component_subpart", None
    if part in {"USB-B port", "DC power jack"}:
        category = "Connector"
    return "discrete_electronic_component", "measured_named_component_fraction", "component_category", category


def cell(page, table, row, column, value, unit, *, part=None, method=None, population=None,
         basis=None, aggregation=None, uncertainty=None, sample_mass=None, category="material_composition",
         dimension="concentration", metric="metal_content", denominator=MASS, conditions=None,
         extra_limits=()):
    waste, default_basis, level, component = scope_for(part or "PCB")
    return dict(page=page, table=table, row=row, column=column, text=value, unit=unit, part=part,
                material=column if column in METALS else row if row in METALS else None,
                method=method, population=population, basis=basis or default_basis,
                aggregation=aggregation or level, component=component, waste=waste, uncertainty=uncertainty,
                sample_mass=sample_mass, category=category, dimension=dimension, metric=metric,
                denominator=denominator, conditions=conditions or {}, extra_limits=list(extra_limits))


def unique(pattern, text):
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError(f"Expected one source match, found {len(matches)} for {pattern}")
    return matches[0]


def section_between(text, caption, end=None):
    start = unique(re.escape(caption), text).end()
    stop = unique(re.escape(end), text[start:]).start() if end else None
    return text[start:][:stop]


def mms_groups(text):
    """Merged headings are vertically centered inside six-row groups."""
    section = text[unique(r"Table 5\. The expected average content of MMS", text).end():]
    unique(r"Average Elemental Content \(%\)", section)
    start = unique(r"Method\s+Cu\s+Al\s+Fe\s+Sn\s+Ni\s+Zn", section).end()
    section = section[start:unique("The metal contents of the MMS as analysed", section).start()]
    labels = ("Smelting AM1", "Smelting AM2", "Ashing AM1", "Ashing AM2", "AM3", "AM4")
    rows = list(re.finditer(r"\b(Smelting AM[12]|Ashing AM[12]|AM[34])\b([^\n]*)", section))
    if [r[1] for r in rows] != list(labels) * 3:
        raise ValueError("Incomplete or ambiguous MMS method hierarchy")
    groups = {}
    for i, parent in enumerate(("Expected", "Detected", "Deviation")):
        group = rows[6*i:6*i+6]
        marker = unique(r"\b"+parent+r"\b", section)
        if not group[1].end() <= marker.start() < group[2].start():
            raise ValueError("MMS parent misplaced")
        subgroup = section[group[2].end():group[3].start()].strip()
        if subgroup != ("MMS" if parent == "Detected" else "from MMS"):
            raise ValueError("MMS subgroup missing or misplaced")
        groups[parent] = {}
        for match in group:
            fields = match[2].split("content")[0].split()
            if len(fields) != 6 or not all(re.fullmatch(r"[\u2212-]?\d+\.\d+", f) for f in fields):
                raise ValueError("MMS columns missing or ambiguous")
            groups[parent][match[1]] = dict(zip(("Cu","Al","Fe","Sn","Ni","Zn"), fields, strict=True))
    return groups


def extract_cells(doi, path):
    with pymupdf.open(path) as doc:
        pages = {}
        def page(n):
            if n not in pages:
                pages[n] = doc[n-1].get_text(sort=True)
            return pages[n]
        first = " ".join(doc[0].get_text().split())
        if doi and doi.casefold() not in first.casefold():
            raise ValueError("PDF identity could not be confirmed on the first page")
        if doi == JUNG.casefold():
            method = "ICP-OES after digestion for separated fractions; ICP analysis for PCB input"
            population = "Waste memory-type PCB material from a Korean recycling company"
            before = unique(r"Contents \(%\)\s+((?:" + NUMBER + r"\s+){6}" + NUMBER + ")", page(2))
            unique(r"Elements\s+Cu\s+Fe\s+Ni\s+Sn\s+Pb\s+Ag\s+Au", page(2))
            row = before[1].split()
            for element, index in {"Cu": 0, "Ag": 5, "Au": 6}.items():
                yield cell(2, "Table 2", "Contents (%)", element, row[index], "%",
                           part="PCB", method=method, population=population, conditions={"stage": "input"})
            section = section_between(page(4), "Metal composition of each component after dismantling test (%)")
            unique(r"Elements\s+PCB\s+Bare board\s+IC\s+Resistor\s+Capacitor", section)
            for material in METALS:
                result = unique(r"(?m)^\s*" + material + r"\s+((?:" + NUMBER + r"\s+){4}" + NUMBER + ")", section)
                for part, value in zip(("PCB", "Bare board", "IC", "Resistor", "Capacitor"), result[1].split(), strict=True):
                    yield cell(4, "Table 3", material, part, value, "%", part=part, method=method,
                               population=population, conditions={"stage": "input comparator" if part == "PCB"
                                                                  else "post-dismantling sorted and ground fraction"},
                               extra_limits=("The input comparator and Table 2 remain separate source cells from one study.",))
        elif doi == ARDUINO:
            section = section_between(page(8), "Table 6. Results of quantitative analysis.", "By considering")
            unique(r"Weight\s+Plastic\s+Base Metals \(wt%\)\s+Precious Metals \(ppm\)\s+\(g\)\s+\(g\)\s+Cu\s+Sn\s+Ni\s+Al\s+Zn\s+Fe\s+Ti\s+Ag\s+Au\s+Pd", section)
            names = ("Board", "External pin", "Internal pin", "USB-B port", "DC power jack", "ICC",
                     "Capacitors", "Q. C. Oscillator", "Push button", "V. Regulator", "M7 Diode", "Fuse",
                     "Led", "CMC", "Transistor")
            for part in names:
                row = unique(r"(?m)^\s*" + re.escape(part) + r"\s+([0-9].*)$", section)
                columns = row[1].split()
                if len(columns) != 12:
                    raise ValueError(f"Unexpected Table 6 column count for {part}")
                for material, index in {"Cu": 2, "Au": 10, "Ag": 9}.items():
                    yield cell(8, "Table 6", part, material, columns[index], "wt%" if material == "Cu" else "ppm",
                               part=part, denominator="mass_subject_to_leaching",
                               conditions={"gross_mass_g": columns[0], "plastic_mass_g": columns[1] if columns[1] not in ("-", "n.a.") else None,
                                           "plastic_cell": columns[1], "analyzed_fraction_mass_g": None,
                                           "mass_mapping": "unresolved", "mass_inference_allowed": False,
                                           "denominator_source": "p. 6 Eq. (1), m_j; p. 8 Table 6 Weight and Plastic"},
                               method="ICP-OES on digestion/leach solution",
                               population="Arduino Mega 2560 Rev3 disassembly fractions",
                               extra_limits=("Leached mass unresolved. Do not multiply by component weight or subtract plastic.",
                                             "Specific article specimen and fraction only; the Board row is after part removal.",
                                             "Pin fractions are not complete connectors.", "A dash has no quantified value."))
            quotation = section_between(page(7), "Table 4. Market quotation of metals (2023).", "Table 5. Results of qualitative analysis.")
            unique(r"Metal\s+q \(EUR/kg\)\s+Metal\s+q \(EUR/kg\)", quotation)
            for material in METALS:
                price = unique(r"(?<!\w)" + material + r"\s+([0-9,]+\.[0-9]+)\s*€", quotation)
                yield cell(7, "Table 4", material, "q (EUR/kg)", price[1], "EUR/kg",
                           category="economic", dimension="currency", metric="metal_market_quotation",
                           denominator="kg of quoted metal", basis="metal_market_quotation", aggregation="study_population",
                           conditions={"currency": "EUR", "price_year": 2023, "region": None, "scale": None},
                           extra_limits=("Quoted commodity price, not PCB processing cost or realized revenue.",))
        elif doi == ELECTRO:
            section = section_between(page(6), "Metallic composition from original MG crushed PCBs")
            row = unique(r"Crushed PCBs\s+([^\n]+)", section)
            if not row or "Au (ppm)" not in section or "Cu (wt.%)" not in section:
                raise ValueError("Table 2 feedstock headers did not match")
            unique(r"Ag\s+Au \(ppm\)\s+Pd \(ppm\)\s+Sample\s+Al \(wt\.%\)\s+Cu \(wt\.%\)\s+Fe", section)
            values = re.findall(r"(\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)", row[1])
            if len(values) != 9:
                raise ValueError("Table 2 feedstock columns did not match")
            for material, index in {"Cu": 3, "Au": 2, "Ag": 1}.items():
                value, spread = values[index]
                yield cell(6, "Table 2", "Crushed PCBs", material, value, "wt.%" if material == "Cu" else "ppm",
                           method="ICP-OES", basis="crushed_pcb_feedstock", aggregation="pooled_pcbs",
                           population="MG crushed PCB feedstock used in electrostatic separation study",
                           uncertainty=("unspecified_plus_minus", spread),
                           extra_limits=("Publisher footnote explicitly establishes mass-based ppm; ± meaning not inferred.",))
        elif doi == METHODS:
            groups = mms_groups(page(20))
            comparison = {parent: values["Smelting AM2"]["Cu"] for parent, values in groups.items()}
            if comparison != {"Expected": "25.921", "Detected": "26.124", "Deviation": "0.759"}:
                raise ValueError("Smelting AM2 controls differ from verified publisher table")
            # Keep the Phase 6.4 cohort fixed. Smelting AM1 was outside its five records.
            for label in ("Ashing AM1", "Ashing AM2", "AM3", "AM4", "Smelting AM2"):
                value = groups["Detected"][label]["Cu"]
                entry = cell(20, "Table 5", f"Detected MMS / {label}", "Cu", value, "%",
                             method=label, basis="method_reference_metallic_mixture", aggregation="study_population",
                             population="Study metallic mixture sample (MMS), analytical method comparison",
                             extra_limits=("Reference mixture comparison; not bulk PCB composition or independent replicate.",))
                entry["hierarchy"] = dict(parent="Detected content for MMS", subgroup="MMS",
                                          analytical_method=label, metric="metal_content",
                                          unit="%", basis=entry["basis"])
                yield entry
        elif doi == SAMPLING:
            section = section_between(page(32), "Table 2:")
            if not re.search(r"Cu\s+Fe\s+Al\s+Zn\s+Sn\s+Pb\s+Ni\s+Co\s+Ag\s+Au", section):
                raise ValueError("Sampling paper Table 2 column labels did not match")
            deviation = re.search(r"(?mi)^\s*RSD\s+(\d+\.\d+)%", section)
            sample_rows = re.findall(r"(?mi)^\s*(Sample N°[123]|Average)\s+(\d[^\n]+)", section)
            if len(sample_rows) != 4 or len({label for label, _ in sample_rows}) != 4:
                raise ValueError("Ambiguous sampling rows")
            for label, values in sample_rows:
                fields = values.split()
                if len(fields) != 13:
                    raise ValueError("Sampling paper Table 2 column count did not match")
                for material, index, unit, method in (("Cu", 0, "%w", "FAAS and ICP-AES compared in the study"),
                                                       ("Ag", 8, "mg.kg-1", "ICP-MS"),
                                                       ("Au", 9, "mg.kg-1", "ICP-MS")):
                    value = fields[index]
                    if value == "N.A.":
                        continue
                    conditions = {"stage": "first digestion of representative crushed subsamples",
                                  "physical_subsample_mass_g": 40, "source_bulk_samples": 2,
                                  "statistic": "reported mean" if label == "Average" else "individual subsample result"}
                    if label == "Average" and material == "Cu" and deviation:
                        conditions["relative_standard_deviation_percent"] = deviation[1]
                    yield cell(32, "Table 2", label, material, value.rstrip("%"), unit, method=method,
                               population="Crushed spent PCB subsamples drawn from two bulk samples",
                               basis="sampled_crushed_pcb_aqua_regia", aggregation="pooled_pcbs",
                               conditions=conditions, extra_limits=("Subsamples share one study population; "
                                                                    "reported variability is not a sample-specific error model.",))
        elif doi == GRAVITY:
            section = section_between(page(9), "Table 5. Metal content", "Yield on the total weight of products")
            unique(r"Yield\s+Concentration \(%\)\s+\(mm\)\s+\(Product\)\s+\*\s+Cu\s+Pb", section)
            for size, route in ((">1.18", "electrostatic conductive"), ("0.6–1.18", "gravity heavy"),
                                ("0.3–0.6", "gravity heavy"), ("<0.3", "electrostatic conductive")):
                row = unique(r"(?m)^[ \t]*" + re.escape(size) + r"[^\n]*?(\d+)%\s+(\d+\.\d+)\s*±\s*(\d+\.\d+)", section)
                yield cell(9, "Table 5", size, "Cu", row[2], "%", method="ICP-OES",
                           population=f"Obsolete PCB {route} concentrate, size class {size} mm",
                           category="recovery", metric="concentrate_grade", basis="separation_concentrate_grade",
                           aggregation="study_population", conditions={"process_stage": route},
                           uncertainty=("unspecified_plus_minus", row[3]),
                           extra_limits=("Product-grade denominator; not extraction yield or final recovery.",))
        elif doi == LCA:
            conclusions = " ".join(doc[8].get_text().split())
            match = unique(r"required (\d+\.\d+) MJ of energy and emitted (\d+\.\d+)", conclusions)
            if "per ton of PCBs processed" not in conclusions:
                raise ValueError("Missing LCA functional unit")
            for index, metric, unit, dimension in (
                    (1, "cumulative_energy_demand", "MJ/ton of PCBs processed", "energy"),
                    (2, "global_warming_potential", "kg CO2e/ton of PCBs processed", "environmental_quantity")):
                yield cell(9, "Conclusions", "Reported mechanical treatment", metric, match[index], unit,
                           category="environmental", dimension=dimension, metric=metric, basis="modeled_mechanical_treatment",
                           denominator="ton of PCBs processed", aggregation="study_population",
                           method="Life-cycle model", conditions={"functional_unit": "ton of PCBs processed",
                                                                "system_boundary": "study mechanical separation process"},
                           extra_limits=("Model-derived impact; preserve the reported functional unit and boundary.",))


def evidence_from_cell(source, document, entry):
    value = entry["text"]
    censored = value.startswith("nd") or value == "-"
    original_unit = entry["unit"]
    # The table captions establish percentage by mass for these composition assays.
    unit = original_unit
    locator = {name: entry[name] for name in ("page", "table", "row", "column")}
    locator.update(entry.get("hierarchy", {}))
    kind, spread = entry["uncertainty"] or (None, None)
    raw = {"cell_text": value, "reported_unit_exact": original_unit, "extraction_method": "located_pdf_table_cell"}
    row = record(source, raw, category=entry["category"], dimension=entry["dimension"], metric=entry["metric"],
                 material=entry["material"], waste=entry["waste"], component=entry["component"], basis=entry["basis"],
                 denominator=entry["denominator"], conditions=entry["conditions"], method=entry["method"],
                 page=entry["page"], table=entry["table"], locator=locator, status="source_checked",
                 measured=None if censored else value.replace(",", ""), unit=unit, mass_basis=True,
                 uncertainty_kind=kind, spread=spread,
                 constraints=["Study material only; sample applicability unverified", *entry["extra_limits"]],
                 detail="Publisher PDF identity, table headings, exact row and column checked by deterministic recipe.")
    return {**row, "original_unit": original_unit, "document_id": document["document_id"], "doi": source["doi"],
            "entity_aggregation": entry["aggregation"], "entity_type": entry["waste"], "device_category": None,
            "context_only_for_quantitative_inference": (entry["basis"] == "method_reference_metallic_mixture"
                                                       or entry["conditions"].get("mass_mapping") == "unresolved"),
            "sample_population": entry["population"], "sample_preparation": entry["conditions"].get("stage"),
            "reported_fraction_mass_g": entry["sample_mass"], "analytical_replicates": None,
            "reported_standard_deviation": None, "reported_standard_error": None, "reported_confidence_interval": None,
            "detection_limit": None, "quantification_limit": None, "human_review_status": "pending",
            "corroboration_status": "pending", "censoring": ("non_detect" if value.startswith("nd")
                                                           else "unquantified_dash" if censored else None)}

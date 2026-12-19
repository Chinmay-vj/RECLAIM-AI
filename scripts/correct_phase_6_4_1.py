"""Phase 6.4.1 bounded source audit and non-serving correction package."""
from decimal import Decimal
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reclaim_ai.rag.common import canonical, file_sha, key, read_json, write_json
from phase_6_4_sources import (JUNG, ARDUINO, METHODS, ELECTRO, GRAVITY, LCA, SOURCES,
                               extract_cells, evidence_from_cell)

OLD = ROOT / "reports/phase_6_4"
OUT = ROOT / "reports/phase_6_4_1"
BAD = "ev-a0548f6c52e269079a1c359bac84e09ceab72d78d63adf8cc9118feedc079121"
# Independent transcription in printed order (Weight, Plastic, Cu, Ag, Au).
TABLE6 = {
    "Board": "20.251 n.a. 15.09 350 2", "External pin": "7.929 5.505 56.95 642 107",
    "Internal pin": "0.800 0.190 58.40 975 63", "USB-B port": "3.406 1.531 63.11 403 5",
    "DC power jack": "1.329 0.685 48.57 811 -", "ICC": "0.629 - 28.75 639 191",
    "Capacitors": "0.541 - 0.41 59 -", "Q. C. Oscillator": "0.503 - 9.26 905 -",
    "Push button": "0.197 - 13.85 403 -", "V. Regulator": "0.129 - 42.80 3754 -",
    "M7 Diode": "0.065 - 33.95 1374 -", "Fuse": "0.028 - 38.41 2801 727",
    "Led": "0.003 - 24.47 2097 1774", "CMC": "0.164 - 9.63 13,335 104",
    "Transistor": "0.093 - 3.46 2032 581"}
MMS = {"Smelting AM2": "26.124", "Ashing AM1": "20.105", "Ashing AM2": "28.344",
       "AM3": "26.856", "AM4": "27.220"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def transcription():
    expected = {}
    def put(doi, page, table, row, column, value, unit, spread=None):
        expected[doi.lower(), page, table, row, column] = (value, unit, spread)
    for name, values in TABLE6.items():
        for metal, value in zip(("Cu","Ag","Au"), values.split()[2:], strict=True):
            put(ARDUINO, 8, "Table 6", name, metal, value, "wt%" if metal == "Cu" else "ppm")
    for metal, price in zip(("Cu","Ag","Au"), ("8.29","712.51","58,251.97"), strict=True):
        put(ARDUINO, 7, "Table 4", metal, "q (EUR/kg)", price, "EUR/kg")
    for label, value in MMS.items():
        put(METHODS, 20, "Table 5", "Detected MMS / "+label, "Cu", value, "%")
    for metal, value, series in (("Cu","17.1","17.5 31.7 2.9 nd* 2.9"),
                                 ("Ag","0.0162","0.016 0.012 0.085 3.118 0.599"),
                                 ("Au","0.0967","0.096 0.048 0.164 nd* nd*")):
        put(JUNG, 2, "Table 2", "Contents (%)", metal, value, "%")
        for part, token in zip(("PCB","Bare board","IC","Resistor","Capacitor"), series.split(), strict=True):
            put(JUNG, 4, "Table 3", metal, part, token, "%")
    for metal, value, spread in (("Ag","858","23"),("Au","467","14"),("Cu","21.4","1.2")):
        put(ELECTRO, 6, "Table 2", "Crushed PCBs", metal, value, "wt.%" if metal=="Cu" else "ppm", spread)
    for size, value, spread in ((">1.18","56.1","4.3"),("0.6–1.18","64.5","0.4"),
                                ("0.3–0.6","75.3","1.25"),("<0.3","80.5","0.42")):
        put(GRAVITY, 9, "Table 5", size, "Cu", value, "%", spread)
    for metric, value, unit in (("global_warming_potential","99.9","kg CO2e"),
                                ("cumulative_energy_demand","1658.7","MJ")):
        put(LCA, 9, "Conclusions", "Reported mechanical treatment", metric, value, unit+"/ton of PCBs processed")
    return expected


def verify(entry, prior, expected):
    loc = tuple(entry[k] for k in ("page","table","row","column"))
    doi = prior["doi"]
    require(loc == tuple(prior["source_locator"][k] for k in ("page","table","row","column")), "Wrong locator")
    token, unit, spread = expected[(doi,*loc)]
    require((entry["text"],entry["unit"],entry["uncertainty"]) ==
            (token, unit, ("unspecified_plus_minus",spread) if spread else None), "Wrong source value/unit/spread")
    for name, field in (("basis","measurement_basis"),("material","material"),("metric","metric"),
                        ("category","evidence_category"),("method","measurement_method"),("dimension","dimension")):
        require(entry[name] == prior[field], "Wrong "+name)
    if doi == METHODS:
        require(entry["hierarchy"] == dict(parent="Detected content for MMS", subgroup="MMS",
                analytical_method=entry["method"], metric="metal_content", unit="%",
                basis="method_reference_metallic_mixture") and entry["row"] == "Detected MMS / "+entry["method"],
                "Wrong MMS hierarchy")
    if doi == ARDUINO and entry["table"] == "Table 6":
        cond = entry["conditions"]
        require([cond["gross_mass_g"],cond["plastic_cell"]] == TABLE6[entry["row"]].split()[:2]
                and cond["analyzed_fraction_mass_g"] is None and cond["mass_inference_allowed"] is False
                and entry["denominator"] == "mass_subject_to_leaching", "Unsafe mass mapping")
    source = {k:prior[k] for k in ("source_id","source_type","source_fingerprint","doi")}
    source["study_group"] = prior["independent_study_group"]
    row = evidence_from_cell(source, prior, entry)
    if token in ("nd*", "-"):
        require(row["measured_value"] is None and row["normalized_value"] is None, "Censored value quantified")
    else:
        val = Decimal(token.replace(",",""))
        factor = 10000 if unit in ("%","wt%","wt.%") else 1
        target = val/Decimal("3.6") if unit.startswith("MJ") else val*factor
        require(Decimal(row["normalized_value"]) == target, "Normalization mismatch")
        if spread:
            require(Decimal(row["normalized_uncertainty_value"]) == Decimal(spread)*factor, "Wrong spread")
    return row


def packet(rows, changes):
    old = read_json(OLD/"human_review_packet/records.json")
    replacements = {c["old_id"]:c["new_id"] for c in changes}
    data = []
    for item in old:
        i = replacements.get(item["evidence_id"],item["evidence_id"])
        if i in rows:
            r = rows[i]
            item.update(r)
            item["citation"]["source_locator"] = r["source_locator"]
        item["candidate_corroboration_ids"] = []
        data.append(item)
    replaced = set(replacements) - set(rows)
    ids = {r["evidence_id"] for r in data}
    require(len(data)==len(ids)==168 and set(rows)<=ids and not ids.intersection(replaced), "Packet mismatch")
    folder = OUT/"human_review_packet"
    folder.mkdir(exist_ok=True)
    write_json(folder/"records.json",data)
    html = (ROOT/"scripts/phase_6_4_review.html").read_text(encoding="utf8")
    html = html.replace("review-v1","review-641-v1").replace('measurement_basis:"Measurement basis",',
        'measurement_basis:"Measurement basis",denominator:"Denominator",experimental_conditions:"Conditions",metric:"Metric",')
    (folder/"index.html").write_text(html.replace("__REVIEW_RECORDS__",canonical(data).replace("<",r"\u003c")),encoding="utf8")


def build():
    start = perf_counter()
    inventory = read_json(OUT/"native_inventory.json")
    native = read_json(OUT/"native_status.json")
    prior = [json.loads(line) for line in (OLD/"extracted_evidence.jsonl").read_text(encoding="utf8").splitlines()]
    expected = transcription()
    by_loc = {(r["doi"],*(r["source_locator"][k] for k in ("page","table","row","column"))):r for r in prior}
    require(len(prior)==len(expected)==80 and by_loc.keys()==expected.keys(), "Original cohort mismatch")
    require(all(inventory["hashes"][r["evidence_id"]]==key(r) for r in prior), "Database/report mismatch")
    paths = {doi.lower():ROOT/".phase_6_4_sources"/info[0] for doi,_,_,info in SOURCES if info}
    rows, changes, seen = {}, [], set()
    for doi in dict.fromkeys(r["doi"] for r in prior):
        path = paths[doi]
        sha = file_sha(path)
        for entry in extract_cells(doi,path):
            loc = (doi,*(entry[k] for k in ("page","table","row","column")))
            require(loc in by_loc and loc not in seen, "Ambiguous or extraneous location")
            seen.add(loc)
            old = by_loc[loc]
            require(old["source_fingerprint"]==sha, "Source hash mismatch")
            row = verify(entry,old,expected)
            i = row["evidence_id"]
            require(i not in rows, "Duplicate fingerprint")
            rows[i] = row
            changes.append(dict(old_id=old["evidence_id"],new_id=i,old_locator=old["source_locator"],
                                new_locator=row["source_locator"],old_value=old["measured_value"],
                                new_value=row["measured_value"],doi=doi,
                                change="corrected" if old["evidence_id"]==BAD else
                                "unchanged" if i==old["evidence_id"] else "hierarchy" if doi==METHODS else "mass_basis"))
        elapsed = perf_counter()-start
        print(f"{elapsed:.2f}s {path.name} {len(rows)}/80 cells, ETA {elapsed*(80-len(rows))/len(rows):.2f}s",flush=True)
    require(seen==set(expected) and BAD not in rows, "Incomplete or stale cohort")
    require([c["old_id"] for c in changes if c["old_value"]!=c["new_value"]]==[BAD], "Unexpected value change")
    invalid = {c["old_id"] for c in changes if c["new_id"]!=c["old_id"]}
    require(len(invalid)==50 and not invalid.intersection(rows), "Unexpected supersession")
    require(all(r["human_review_status"]==r["corroboration_status"]=="pending" for r in rows.values()), "Decision leaked")
    def save(name,data):
        write_json(OUT/(name+".json"),data)
    def project(*fields):
        return [{k:r[k] for k in ("evidence_id","doi","source_locator",*fields)} for r in rows.values()]
    require(len([r for r in rows.values() if r["censoring"]])==9, "Censored count mismatch")
    require(set(inventory["ids"]) == {r["evidence_id"] for r in read_json(OLD/"human_review_packet/records.json")},
            "Packet and prior database IDs disagree")
    packet(rows,changes)
    (OUT/"corrected_evidence.jsonl").write_text("".join(canonical(r)+"\n" for r in rows.values()),encoding="utf8")
    save("evidence_change_log",dict(records=changes,superseded_original=next(r for r in prior if r["evidence_id"]==BAD),
         superseded_by=next(c["new_id"] for c in changes if c["old_id"]==BAD),changed=50,unchanged=30,
         value_corrections=1,hierarchy_only=4,mass_basis_only=45))
    save("source_cell_validation",dict(verified=len(rows),method="SHA-256, DOI, recipe and separate transcription",
         records=project("source_fingerprint","original_record","measurement_method","metric","uncertainty_value")))
    save("hierarchical_table_validation",dict(Smelting_AM2_Cu_percent=dict(expected="25.921",detected="26.124",deviation="0.759"),
         records=project("metric","measurement_basis","measurement_method","denominator","original_unit")))
    save("measurement_basis_review",project("measurement_basis","denominator","experimental_conditions","applicability_constraints"))
    save("normalization_validation",project("measured_value","original_unit","normalized_value","normalized_unit","censoring",
                                            "uncertainty_type","uncertainty_value","normalized_uncertainty_value"))
    save("scientific_applicability_audit",project("metric","context_only_for_quantitative_inference","applicability_constraints",
                                                "human_review_status","corroboration_status","entity_aggregation","independent_study_group"))
    affected = {p:ids for p,ids in inventory["links"].items() if invalid.intersection(ids)}
    changed_text = {c["old_id"] for c in changes if c["change"] in ("mass_basis","corrected")}
    dirty = sorted(p for p,ids in affected.items() if changed_text.intersection(ids))
    count = native["reclaim_scientific_evidence_v2"]["points"]
    save("index_consistency",dict(existing=native,corrected_index_created=False,embeddings_reused=0,regenerated=0,
         invalidated_prior_points=affected,text_invalidated=dirty,unchanged_text_candidates=count-len(dirty),
         payload_only_candidates=sorted(set(affected)-set(dirty)),corrected_file_hash=file_sha(OUT/"corrected_evidence.jsonl"),
         superseded_ids_in_corrected_file=sorted(invalid.intersection(rows))))
    print(f"{perf_counter()-start:.2f}s 80/80 validated, 50 IDs superseded, {len(affected)} prior points affected, "
          f"{len(dirty)} texts invalidated, {count-len(dirty)} possible reuse, no indexing",flush=True)


if __name__ == "__main__":
    build()

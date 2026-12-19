"""Phase 6.4.1 correction, authority and isolation regressions."""
from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from correct_phase_6_4_1 import BAD, OLD, OUT, ROOT, METHODS, transcription, verify
from phase_6_4_sources import extract_cells, mms_groups, unique, section_between
from reclaim_ai.rag.scientific_request import interpret_clause, scientific_decisions


@pytest.fixture(scope="module")
def original():
    path = ROOT/".phase_6_4_sources/methods.pdf"
    if not path.exists():
        pytest.skip("Local publisher PDF required")
    entry = next(e for e in extract_cells(METHODS,path) if e["method"]=="Smelting AM2")
    old = next(json.loads(s) for s in (OLD/"extracted_evidence.jsonl").read_text().splitlines() if BAD in s)
    return entry,old


def test_actual_detected_copper(original):
    row = verify(*original,transcription())
    assert row["normalized_value"]=="261240" and row["normalized_unit"]=="mg/kg"
    assert row["source_locator"]["parent"]=="Detected content for MMS"
    assert row["evidence_id"]!=BAD and row["context_only_for_quantitative_inference"]


@pytest.mark.parametrize("change", [dict(text="0.759"),dict(text="25.921"),dict(text=""),
    dict(column="Al"),dict(metric="deviation"),dict(method="Smelting AM1"),dict(unit="ppm"),
    dict(basis="whole_board"),dict(uncertainty=("unspecified_plus_minus","0.759"))])
def test_wrong_cell_rejected(original,change):
    entry,old=original
    with pytest.raises(ValueError):
        verify({**entry,**change},old,transcription())


def test_wrong_parent_even_if_number_correct(original):
    entry,old=original
    with pytest.raises(ValueError):
        verify(dict(entry,hierarchy=dict(entry["hierarchy"],parent="Deviation from MMS")),old,transcription())


@pytest.mark.parametrize("pattern,text", [("AM2","AM2 AM2"),("AM2","AM1")])
def test_unique_required(pattern,text):
    with pytest.raises(ValueError):
        unique(pattern,text)


def test_ambiguous_caption():
    with pytest.raises(ValueError):
        section_between("Table 6. A Table 6. B","Table 6.")


def test_repeated_methods():
    methods = ("Smelting AM1","Smelting AM2","Ashing AM1","Ashing AM2","AM3","AM4")
    text="Table 5. The expected average content of MMS\nAverage Elemental Content (%)\nMethod Cu Al Fe Sn Ni Zn\n"
    for group, value in zip(("Expected","Detected","Deviation"),("25.921","26.124","0.759"),strict=True):
        for n,method in enumerate(methods):
            if n==2:
                text+=group+"\n"
            if n==3:
                text+=("MMS" if group=="Detected" else "from MMS")+" "
            text+=method+" "+value+" 1.1 2.2 3.3 4.4 5.5\n"
    text+="The metal contents of the MMS as analysed"
    assert mms_groups(text)["Detected"]["Smelting AM2"]["Cu"]=="26.124"
    for modified in (text.replace("AM3","AM4",1),text.replace("Detected","Deviation"),
                     text.replace("26.124","",1),text.replace("Cu Al","Al Cu"),text.replace("from MMS","from PCB",1)):
        with pytest.raises(ValueError):
            mms_groups(modified)


@pytest.fixture(scope="module")
def rows():
    path=OUT/"corrected_evidence.jsonl"
    if not path.exists():
        pytest.skip("Requires local correction package")
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def test_censoring_and_authority(rows):
    assert len(rows)==80 and sum(r["censoring"]=="non_detect" for r in rows)==3
    assert sum(r["censoring"]=="unquantified_dash" for r in rows)==6
    assert all(r["normalized_value"] is r["measured_value"] is None for r in rows if r["censoring"])
    assert all(r["human_review_status"]==r["corroboration_status"]=="pending" for r in rows)


@pytest.mark.parametrize("metric,quantity,count",[
    ("concentrate_grade","final_recovery_yield",4),("concentrate_grade","stage_extraction_yield",4),
    ("metal_market_quotation","economic_quantity",3),("mass_subject_to_leaching","absolute_material_mass",45),
    ("method_reference_metallic_mixture","concentration",5)])
def test_inapplicable(rows,metric,quantity,count):
    selected=[r for r in rows if metric in (r["metric"],r["denominator"],r["measurement_basis"])]
    assert len(selected)==count
    for row in selected:
        q="Give published copper concentration."
        request=interpret_clause(q,q,{},[row["material"]])
        request.update(quantity_type=quantity,scope="study_specific")
        assert scientific_decisions(request,[row])[row["evidence_id"]]["status"]!="applicable"
        if metric=="mass_subject_to_leaching":
            assert row["reported_fraction_mass_g"] is None and row["experimental_conditions"]["mass_inference_allowed"] is False
        if metric=="metal_market_quotation":
            assert row["experimental_conditions"]["price_year"]==2023


def test_isolation(rows):
    ids={r["evidence_id"] for r in rows}
    packet=json.loads((OUT/"human_review_packet/records.json").read_text(encoding="utf8"))
    reviewed={r["evidence_id"] for r in packet}
    assert len(reviewed)==168 and ids < reviewed and BAD not in reviewed
    native=json.loads((OUT/"native_inventory.json").read_text())
    assert BAD in native["ids"] and len(ids.intersection(native["ids"]))==30
    audit=json.loads((OUT/"index_consistency.json").read_text())
    assert not audit["corrected_index_created"] and not audit["superseded_ids_in_corrected_file"]
    assert audit["existing"]["public"]["checks"]["matching_vectors"]==711

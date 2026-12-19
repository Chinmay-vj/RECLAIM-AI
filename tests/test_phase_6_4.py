"""Focused candidate evidence tests with synthetic located cells."""

from pathlib import Path
import sys

import pytest

from reclaim_ai.rag.scientific_request import interpret_clause, scientific_decisions
from reclaim_ai.rag.unit_normalization import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase_6_4_sources import cell, evidence_from_cell
from phase_6_4_reporting import candidate_pairs, matrix


def located(value, unit="%", part="PCB", **kwargs):
    source = {"source_id": "synthetic", "source_type": "primary_research", "source_fingerprint": "a" * 64,
              "study_group": "synthetic_group", "doi": "synthetic fixture"}
    entry = cell(2, "Table 1", "Cu", part, value, unit, part=part, **kwargs)
    return evidence_from_cell(source, {"document_id": "synthetic-document"}, entry)


@pytest.mark.parametrize(("unit", "value", "expected"), [
    ("%", "1", "10000"), ("mass%", "1", "10000"), ("mass-ppm", "1", "1"),
    ("µg/g", "1", "1"), ("g/t", "1", "1"), ("mass fraction", "0.01", "10000"),
])
def test_mass_normalization_only_preserves_source_unit(unit, value, expected):
    result = located(value, unit)
    assert result["original_unit"] == unit
    assert result["measured_value"] == value
    assert result["normalized_value"] == expected


@pytest.mark.parametrize("unit", ["at%", "mg/L", "volume%"])
def test_no_unsupported_conversions(unit):
    with pytest.raises(ValueError):
        normalize("1", unit, "concentration", "known", mass_basis=True)


def test_nondetect_retains_null_and_never_counts_as_quantified():
    result = located("nd*", part="Resistor")
    assert result["measured_value"] is result["normalized_value"] is None
    assert result["censoring"] == "non_detect"
    assert matrix([result])[0]["source_checked_quantitative"] == 0
    assert result["human_review_status"] == "pending"


def test_connector_pin_is_not_a_connector_observation():
    result = located("61", part="External pin")
    assert result["entity_aggregation"] == "component_subpart"
    assert result["component_category"] is None
    query = "How many grams of copper are in this connector?"
    request = interpret_clause(query, query, {}, ["Cu"], component=True)
    assert scientific_decisions(request, [result])[result["evidence_id"]]["status"] != "applicable"


def test_reference_mixture_and_recovery_grade_are_not_whole_pcb_composition():
    request_text = "Give published copper concentration."
    request = interpret_clause(request_text, request_text, {}, ["Cu"])
    mixed = located("20", basis="method_reference_metallic_mixture", aggregation="study_population")
    recovery = located("66", category="recovery", basis="separation_concentrate_grade",
                       aggregation="study_population", metric="concentrate_grade")
    decisions = scientific_decisions(request, [mixed, recovery])
    assert decisions[mixed["evidence_id"]]["status"] == "contextual_only"
    assert decisions[recovery["evidence_id"]]["reason"] == "evidence_category_mismatch"


def test_uncertainty_type_and_scale_are_preserved():
    row = located("22", uncertainty=("unspecified_plus_minus", "1.2"), population="Synthetic",
                  method="Synthetic analytical method")
    assert row["uncertainty_type"] == "unspecified_plus_minus"
    assert row["normalized_uncertainty_value"] == "12000"
    assert row["reported_standard_deviation"] is None
    assert candidate_pairs([row, {**row, "evidence_id": "same-publication"}]) == []


def test_environmental_denominator_is_qualified():
    unit = "kg CO2e/ton of PCBs processed"
    assert normalize("12", unit, "environmental_quantity", "ton of PCBs processed")[1] == unit
    with pytest.raises(ValueError):
        normalize("12", unit, "environmental_quantity", "kg of output")

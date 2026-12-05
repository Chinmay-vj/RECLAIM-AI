import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pymupdf

from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.recovery_data.inventory import coverage, query
from reclaim_ai.recovery_data.pipeline import assemble, extract_page
from reclaim_ai.recovery_data.validation import compatible_environment, validate, validate_processes

PROCESSES = {"leach": {"category": "hydrometallurgy", "stage": "extraction",
                        "feedstocks": ["processed_pcb"], "metals": ["Cu"]}}
SOURCE = {"source_url": "https://example.test/source", "source_sha256": "a"*64,
          "page": 1, "excerpt": "A fixture reports a value.", "citation_match": True}
RECOVERY = {**SOURCE, "domain": "recovery", "metric": "leaching_efficiency", "process": "leach",
            "target_metal": "Cu", "stage": "extraction", "feedstock": "processed_pcb",
            "original_value": "25", "original_unit": "%", "measurement_basis": "in solution / stage feed",
            "scale": "laboratory"}
PRICE = {**SOURCE, "domain": "economic", "metric": "commodity_price", "target_metal": "Cu",
         "original_value": "421.6", "original_unit": "US cents/lb", "currency": "USD",
         "price_year": 2024, "region": "United States"}
ENV = {**SOURCE, "domain": "environmental", "metric": "greenhouse_gas", "process": "leach",
       "stage": "extraction", "feedstock": "processed_pcb", "original_value": "0.5",
       "original_unit": "kg CO2e", "functional_unit": "1 kg PCB feedstock", "system_boundary": "gate-to-gate",
       "impact_scope": "gross_process", "region": "Fixture", "electricity_mix": "Fixture mix",
       "allocation": "Fixture", "scale": "modeled"}


class RecoveryTests(unittest.TestCase):
    def test_taxonomy_and_compatibility(self):
        validate_processes(PROCESSES)
        with self.assertRaises(ValueError):
            validate_processes({"bad": {"category": "mechanical", "stage": "complete_route",
                                        "feedstocks": ["whole_pcb"], "metals": ["Cu"]}})
        for changes in ({"feedstock": "bare_substrate"}, {"target_metal": "Ag"},
                        {"metric": "final_recovery_yield"}, {"scale_extrapolated": True}):
            self.assertEqual(validate(RECOVERY | changes, PROCESSES)["validation_status"],
                             "manual_review_required")

    def test_normalization_missing_bounds_and_provenance(self):
        self.assertEqual(validate(RECOVERY, PROCESSES)["normalized_value"], "0.25")
        self.assertEqual(validate(RECOVERY | {"original_value": 0}, PROCESSES)["normalized_value"], "0")
        for changes in ({"original_value": None}, {"original_value": 110}, {"minimum": 30},
                        {"source_sha256": "invalid"}, {"citation_match": False}):
            record = validate(RECOVERY | changes, PROCESSES)
            self.assertIsNone(record["normalized_value"])
            self.assertEqual(record["validation_status"], "manual_review_required")
        self.assertEqual(extract_page("Cu 1 Cu 2", {"pattern": r"Cu (?P<value>\d+)"}),
                         (None, "Expected one source anchor, found 2"))

    def test_economic_units_currency_and_price_date(self):
        self.assertEqual(validate(PRICE, PROCESSES)["normalized_value"], "4.216")
        for changes in ({"currency": None}, {"price_year": None}, {"price_date": "2025-01-01"},
                        {"price_date": "not-a-date"}, {"original_unit": "USD/kg_feedstock"}):
            self.assertEqual(validate(PRICE | changes, PROCESSES)["validation_status"],
                             "manual_review_required")
        proc = RECOVERY | {"domain": "economic", "metric": "processing_cost", "original_unit": "USD/kWh",
                           "price_year": 2024, "currency": "USD", "region": "Fixture"}
        self.assertEqual(validate(proc, PROCESSES)["validation_status"], "manual_review_required")

    def test_environment_units_boundaries_and_emissions_scope(self):
        gross = validate(ENV, PROCESSES)
        self.assertEqual(gross["validation_status"], "validation_passed")
        self.assertTrue(compatible_environment(gross, gross))
        for changes in ({"functional_unit": "1 kg Cu"}, {"system_boundary": "cradle-to-gate"},
                        {"impact_scope": "avoided"}, {"electricity_mix": None}):
            self.assertFalse(compatible_environment(gross, gross | changes))
        for changes in ({"original_unit": "kWh"}, {"functional_unit": None}, {"original_value": -1}):
            self.assertEqual(validate(ENV | changes, PROCESSES)["validation_status"],
                             "manual_review_required")
        self.assertEqual(validate(ENV | {"original_value": -1, "impact_scope": "net"}, PROCESSES)
                         ["normalized_value"], "-1")
        self.assertEqual(coverage(PROCESSES, [gross])["optimization_readiness"], "pending")

    def test_sqlite_and_deterministic_offline_replay(self):
        logger = logging.getLogger("recovery-test")
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            pdf_path = root / "research_papers/fixture.pdf"
            pdf_path.parent.mkdir()
            metadata = root / "metadata"
            metadata.mkdir()
            with pymupdf.open() as pdf:
                pdf.new_page().insert_text((72, 72), "Cu dissolution was 25%.")
                pdf.save(pdf_path)
            doi = "10.12345/test"
            receipt = {"doi": doi, "kind": "paper", "integrity": "validated",
                       "path": "research_papers/fixture.pdf", "sha256": file_hash(pdf_path),
                       "final_url": SOURCE["source_url"]}
            (metadata / "document_inventory.jsonl").write_text(json.dumps(receipt), encoding="utf-8")
            recipe = {key: value for key, value in RECOVERY.items() if key not in SOURCE}
            recipe.update(page=1, pattern=r"Cu dissolution was (?P<value>\d+)%")
            specs = {doi: {"title": "Fixture", "year": 2024, "recipes": [recipe, recipe]}}
            settings = {"processes": PROCESSES, "cache_ttl_hours": 10, "scenario_inputs": [
                {"id": "fixture-assumption", "value": 0.2, "unit": "fraction"}]}
            db = root / "recovery_data/recovery.sqlite3"
            with patch("socket.getaddrinfo", side_effect=AssertionError("offline operation made a request")):
                result = assemble(root, root/"reports", root/"cache.sqlite3", settings, specs, logger)
                first = (root/"reports/validation_summary.json").read_bytes()
                replay = assemble(root, root/"reports", root/"cache.sqlite3", settings, specs, logger,
                                  cache_read_only=True)
            self.assertEqual(result["duplicates_prevented"], 1)
            self.assertEqual(replay["cache"]["hits"], 1)
            self.assertEqual(first, (root/"reports/validation_summary.json").read_bytes())
            rows = query(db, {"target_metal": "Cu", "stage": "extraction", "source": doi})
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["normalized_value"], "0.25")
            self.assertEqual(query(db, {}, assumptions=True)[0]["classification"], "user_assumption")
            self.assertEqual(query(db, {"target_metal": "' OR 1=1 --"}), [])


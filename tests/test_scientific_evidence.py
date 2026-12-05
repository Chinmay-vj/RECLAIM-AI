import io
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pymupdf

from scripts.extract_scientific_evidence import parser
from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.scientific_discovery.deepseek_client import DeepSeekClient
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.scientific_discovery.providers.base import RequestFailure
from reclaim_ai.scientific_evidence import manufacturer, pdf
from reclaim_ai.scientific_evidence.pipeline import run
from reclaim_ai.scientific_evidence.schema import Claim, evidence_record, model_claims
from reclaim_ai.scientific_evidence.validation import normalized, validate

CONFIG = Path(__file__).resolve().parents[1] / "configs/scientific_evidence.yaml"
QUOTE = "In the whole PCB sample A, copper concentration was measured as 23 wt%."
SOURCE = {"source_id": "fixture", "sha256": "a" * 64, "source_url": "https://example.test/source"}


def make_claim(**changes):
    return Claim(**({"target_metal": "Cu", "page_number": 1, "excerpt": QUOTE,
                     "original_value": 23, "original_unit": "wt%", "measurement_basis": "whole_board",
                     "sample_description": "sample A"} | changes))


def check(claim, text=QUOTE, page=1, **options):
    passage = {"page": page, "text": text, **options}
    return validate(evidence_record(SOURCE, claim, passage, "test"), passage)


def declaration_fixture():
    def table(rows):
        return "<table>" + "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
                                  for row in rows) + "</table>"
    return ("<h1>Chemical content FIXTURE-1</h1>"
            + table([["1", "FIXTURE-1X", "FIXTURE-1", "SOT", "RFS", "1"]])
            + table([manufacturer.HEADER, ["Lead", "Alloy", "Copper (Cu)", "7440-50-8", "2", "40", "20"],
                     ["", "", "FIXTURE-1 Total", "", "10", "", "100"]])
            + "<p>Report created on 2025-01-01</p>")


class ScientificEvidenceTests(unittest.TestCase):
    def test_pdf_page_text_and_passage(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((72, 72), "Introduction")
                document.new_page().insert_text((72, 72), QUOTE)
                document.save(path)
            parsed = pdf.extract(path, Mock())
            self.assertEqual(parsed["page_count"], 2)
            self.assertIn(QUOTE, parsed["pages"][1]["text"])
            selected = pdf.passages(parsed)
            self.assertEqual(selected[0]["page"], 2)
            self.assertIn(QUOTE, selected[0]["text"])

    def test_manufacturer_exact_identity_and_units(self):
        metadata, rows = manufacturer.parse("FIXTURE-1", declaration_fixture())
        self.assertEqual(metadata["component_mass_mg"], 10)
        self.assertEqual(metadata["package_type"], "SOT")
        self.assertEqual(metadata["declaration_version"], "2025-01-01")
        spec = {"part": "FIXTURE-1", "url": "https://www.nexperia.com/chemical-content/FIXTURE-1.html"}
        _, claim, passage = next(manufacturer.claims(spec, SOURCE, metadata, rows))
        self.assertEqual(claim.original_value, 2)
        self.assertEqual(validate(evidence_record(SOURCE, claim, passage, "test"), passage,
                                  declaration=True)["normalized_value"], 2)
        self.assertEqual(len(rows), 1)  # Metals absent from the declaration are unknown.
        with self.assertRaises(ValueError):
            manufacturer.parse("FIXTURE", declaration_fixture())
        with self.assertRaises(ValueError):
            manufacturer.official_url("FIXTURE-1", "https://www.nexperia.com.example.test/chemical-content/FIXTURE-1.html")

    def test_schema_validation_and_invalid_json(self):
        for changes in ({"original_value": float("nan")}, {"target_metal": "Zn"},
                        {"page_number": True}, {"sample_count": 0}, {"original_unit": "lb"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                make_claim(**changes)
        for content in ("not JSON", '{"evidence":[{}]}', '{"evidence":[{"x":3}]}'):
            with self.assertRaises(ValueError):
                model_claims(content)

    def test_units_and_incompatible_bases(self):
        self.assertEqual(normalized(23, "wt%", "whole_board"), (230000, "mg/kg"))
        self.assertEqual(normalized(1, "g/kg", "bare_substrate"), (1000, "mg/kg"))
        self.assertEqual(normalized(1, "ppm by mass", "component_composition"), (1, "mg/kg"))
        self.assertEqual(normalized(1, "g/component", "metal_mass_per_component"), (1000, "mg/component"))
        self.assertEqual(normalized(1, "g", "whole_board"), (None, None))
        self.assertEqual(normalized(1, "ppm", "whole_board"), (None, None))
        result = check(make_claim())
        self.assertEqual(result["validation_status"], "validation_passed")
        self.assertEqual(result["normalized_value"], 230000)
        self.assertEqual(check(make_claim(measurement_basis="recovery_yield"))["validation_status"],
                         "manual_review_required")

    def test_missing_zero_and_below_detection(self):
        quote = QUOTE.replace("23", "0")
        zero = check(make_claim(excerpt=quote, original_value=0), quote)
        self.assertEqual(zero["normalized_value"], 0)
        missing = check(make_claim(original_value=None, qualifier="missing"))
        self.assertIsNone(missing["normalized_value"])
        quote = "Copper was below detection in the whole PCB sample A (<1 mg/kg)."
        censored = check(make_claim(excerpt=quote, original_value=None, qualifier="below_detection_limit",
                                    detection_limit=1, original_unit="mg/kg"), quote)
        self.assertEqual(censored["validation_status"], "manual_review_required")
        self.assertIsNone(censored["normalized_value"])

    def test_impossible_and_unsupported(self):
        for changes, text, page in [
            ({"original_value": 99}, QUOTE, 1),
            ({"original_unit": "mg/kg"}, QUOTE, 1),
            ({"page_number": 2}, QUOTE, 1),
            ({"target_metal": "Ag"}, QUOTE, 1),
            ({"original_value": 120, "excerpt": QUOTE.replace("23", "120")}, QUOTE.replace("23", "120"), 1),
            ({"minimum": 25, "maximum": 20}, QUOTE, 1),
        ]:
            with self.subTest(changes=changes):
                self.assertEqual(check(make_claim(**changes), text, page)["validation_status"], "rejected")
        self.assertEqual(check(make_claim(), ambiguous_layout=True)["validation_status"], "manual_review_required")
        self.assertEqual(check(make_claim(sample_description="another sample"))["validation_status"],
                         "manual_review_required")

    def test_ollama_empty_truncated_and_invalid(self):
        options = _read_yaml(CONFIG)["ollama"]
        for body, error in [
            ({"done": True, "done_reason": "stop", "message": {"content": "", "thinking": "ignore"}}, "empty"),
            ({"done": True, "done_reason": "length", "message": {"content": '{"evidence":['}}, "truncated"),
            ({"done": True, "done_reason": "stop", "message": {"content": "{}"}}, "invalid structured"),
        ]:
            transport = Mock()
            transport.request.side_effect = [{"models": [{"name": options["model"]}]}, body]
            with self.subTest(error=error), self.assertRaisesRegex(RequestFailure, error):
                DeepSeekClient(transport, options).generate("fixture", model_claims)

    def test_offline_cache_reuse_deduplication_and_flush(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paper = root / "knowledge_base/research_papers/fixture.pdf"
            paper.parent.mkdir(parents=True)
            inventory = root / "knowledge_base/metadata"
            inventory.mkdir()
            with pymupdf.open() as document:
                document.new_page().insert_text((72, 72), QUOTE)
                document.save(paper)
            (inventory / "document_inventory.jsonl").write_text(json.dumps({
                "publication_id": "fixture", "url": SOURCE["source_url"], "kind": "paper",
                "access_status": "downloaded", "integrity": "validated", "sha256": file_hash(paper),
                "path": "research_papers/fixture.pdf",
            }), encoding="utf-8")
            env = {"RECLAIM_AI_PROJECT_ROOT": str(root), "RECLAIM_AI_WORKSPACE_ROOT": str(root)}
            project = load_config(environ=env)
            stream = Mock(wraps=io.StringIO())
            logger = logging.Logger("evidence-test", logging.INFO)
            logger.addHandler(logging.StreamHandler(stream))
            settings = _read_yaml(CONFIG)
            claim = {"target_metal": "Cu", "page_number": 1, "excerpt": QUOTE, "original_value": 23,
                     "original_unit": "wt%", "measurement_basis": "whole_board", "sample_description": "sample A"}
            args = ["--skip-manufacturer", "--max-pdfs", "1", "--max-calls", "1"]
            with patch.object(DeepSeekClient, "check_model", return_value="mock-digest"), \
                    patch.object(DeepSeekClient, "generate", return_value=[claim, claim]) as model:
                first = run(project, settings, parser().parse_args(args), logger)
                self.assertEqual(model.call_count, 1)
            with patch.object(DeepSeekClient, "check_model", side_effect=AssertionError("offline network")), \
                    patch.object(DeepSeekClient, "generate", side_effect=AssertionError("offline inference")), \
                    patch.object(pdf, "extract", side_effect=AssertionError("document reparsed")):
                replay = run(project, settings, parser().parse_args([*args, "--offline", "--dry-run"]), logger)
            self.assertEqual(first["duplicates_removed"], 1)
            self.assertEqual(first["validated"], 1)
            self.assertEqual(replay["validated"], 1)
            self.assertEqual(replay["cache"]["hits"], 3)
            self.assertEqual(replay["ollama_http_requests"], 0)
            self.assertGreater(stream.flush.call_count, 6)
            self.assertTrue((root / "knowledge_base/composition_data/validated/validated_evidence.csv").is_file())


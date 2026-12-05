import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from reclaim_ai.scientific_evidence import evaluation, knowledge, local_declarations, primary_tables
from tests.test_scientific_evidence import declaration_fixture


class ScientificKnowledgeTests(unittest.TestCase):
    def test_query_and_idempotent_status_update(self):
        row = {"evidence_id": "123", "source_id": "source", "doi": "10.12345/test", "target_metal": "Cu",
               "component_class": "connector", "equipment_type": "mobile phone", "exact_part_number": "X",
               "measurement_basis": "component_composition", "validation_status": "candidate"}
        with TemporaryDirectory() as folder:
            db = Path(folder).resolve() / "evidence.sqlite3"
            knowledge.sync(db, [row, row])
            self.assertEqual(knowledge.query(db, {"metal": "cu", "component": "connector", "part": "X",
                                                   "pcb_type": "mobile phone", "publication": "source",
                                                   "status": "candidate"}), [row])
            final = row | {"validation_status": "validation_passed"}
            knowledge.sync(db, [final])
            self.assertEqual(knowledge.query(db, {"status": "candidate"}), [])
            self.assertEqual(knowledge.query(db, {"publication": "10.12345/test"}), [final])
            self.assertEqual(knowledge.query(db, {"part": "' OR 1=1 --"}), [])
            with self.assertRaises(ValueError):
                knowledge.sync(db, [row | {"validation_status": "independently_verified"}])

    def test_local_declaration_preserves_source(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = root / "fixture.html"
            path.write_text(declaration_fixture(), encoding="utf-8")
            rows = local_declarations.import_nexperia(
                root, path, "FIXTURE-1", "https://www.nexperia.com/chemical-content/FIXTURE-1.html", "test")
            self.assertEqual(len(rows), 1)
            self.assertEqual((root / rows[0]["path"]).read_bytes(), path.read_bytes())
            self.assertEqual(rows[0]["acquisition_provenance"], "test")
            self.assertEqual(rows[0]["validation_status"], "validation_passed")

    def test_primary_geometry_refuses_ambiguous_or_missing_cells(self):
        def word(x, y, text):
            return (x, y, x + 4, y + 3, text)
        words = [word(100, 117, "Table"), word(130, 117, "2."),
                 word(180, 145, "[kg/t]"), word(350, 145, "[g/t]"),
                 word(160, 157, "Cu"), word(375, 157, "Ag"), word(415, 157, "Au")]
        for i, label in enumerate(primary_tables.TABLES["Table 2"][3]):
            y = 169 + 11*i
            words.extend([word(85, y, label), word(160, y, "23.00"),
                          word(375, y, "0.00"), word(415, y, "1,071.35")])
        self.assertEqual(len(list(primary_tables.read_table(words, "Table 2"))), 7)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            list(primary_tables.read_table(words[:-1], "Table 2"))

    def test_evaluation_detects_numeric_error_metal_swap_and_missing(self):
        fields = ["table", "sample", "basis", "metal", "value", "unit", "page", "printed_page"]
        reference = ["Table 2", "CPOLD", "whole_board", "Cu", "12.00", "kg/t", 7, "596"]
        row = {"doi": primary_tables.DOI, "table_reference": "Table 2", "sample_description": "CPOLD",
               "target_metal": "Au", "original_value": 120, "original_unit": "kg/t", "page_number": 7,
               "printed_page": "596", "source_url": "https://example.test", "sha256": "a", "excerpt": "fixture",
               "measurement_basis": "whole_board", "extraction_method": "deterministic_pdf_table",
               "citation_locator": {"column": "Cu"}}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ref.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerow(reference)
            result = evaluation.evaluate(path, [row, row])
            self.assertEqual(result["metrics"]["value"], {"matched": 0, "total": 1})
            self.assertEqual(result["metrics"]["metal"], {"matched": 0, "total": 1})
            self.assertEqual(result["table_key_duplicates"], 1)
            self.assertEqual(evaluation.evaluate(path, [])["missing_reference_records"], 1)


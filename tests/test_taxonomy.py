import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image
import yaml

from reclaim_ai.taxonomy import (
    build_mappings, candidate_counts, classification_groups, review_sheets, validate_detection,
)


class TaxonomyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = Path(__file__).resolve().parents[1] / "configs" / "taxonomies.yaml"
        cls.config = yaml.safe_load(config.read_text(encoding="utf-8"))

    def test_mapping_coverage_canonical_ids_and_ambiguity(self):
        audited = [
            {"dataset_id": dataset, "original_class": name, "raw_readable": "1", "augmented_images": "8"}
            for dataset, classes in self.config["source_classes"].items() for name in classes
        ]
        groups = {(row["dataset_id"], row["original_class"]): ["sample.jpg"] for row in audited}
        records = build_mappings(audited, groups, self.config)
        self.assertEqual(len(records), 56)
        self.assertEqual({row["target_class_id"] for row in records if row["target_class_id"] is not None}, set(range(4)))
        for row in records:
            if row["original_class"] in {"Photovoltaic Panel", "10. USBPort", "14. HardDiskDrive", "15. WebCam", "19. SSD"}:
                self.assertEqual(row["mapping_status"], "review_required")
                self.assertIsNone(row["target_class_id"])
                self.assertEqual(row["raw_candidate_count"], 0)
        totals, by_source = candidate_counts(records)
        self.assertEqual(sum(totals.values()), sum(sum(source.values()) for source in by_source.values()))
        self.assertEqual(sum(totals.values()), sum(row["mapping_status"] == "candidate" for row in records))
        with self.assertRaisesRegex(ValueError, "coverage"):
            build_mappings(audited[1:], groups, self.config)

    def test_detection_ids_and_unknown_handling(self):
        names = self.config["detection_classes"]
        audited = [{"class_id": str(index), "class_name": name} for index, name in names.items()]
        stats, material = validate_detection(names, audited, self.config)
        self.assertEqual([int(row["class_id"]) for row in stats if row["rare_class_evaluation"]], [6, 8, 10])
        self.assertEqual(material[11]["material_estimation_eligibility"], "requires_identification")
        self.assertEqual(material[12]["material_estimation_eligibility"], "excluded")
        self.assertFalse(material[11]["candidate_material_search_terms"])
        with self.assertRaisesRegex(ValueError, "Detection IDs"):
            validate_detection({**names, 0: "Different"}, audited, self.config)

    def test_review_reads_originals_without_modification(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            original = root / "original.jpg"
            with Image.new("RGB", (20, 20), "blue") as image:
                image.save(original)
            before = original.stat().st_mtime_ns, hashlib.sha256(original.read_bytes()).digest()
            row = {"dataset_id": "example", "original_class": "PCB", "is_readable": "True",
                   "eligible_for_classification_training": "True"}
            specs = {"example": SimpleNamespace(root=root)}
            groups = classification_groups([
                {**row, "relative_source_path": original.name, "image_type": "photograph"},
                {**row, "relative_source_path": "augmented.jpg", "image_type": "augmented"},
                {**row, "relative_source_path": "broken.jpg", "image_type": "photograph", "is_readable": "False"},
            ], specs)
            self.assertEqual(groups["example", "PCB"], [original.name])
            samples = review_sheets(groups, specs, root / "sheets", seed=23)
            self.assertEqual(samples, review_sheets(groups, specs, root / "sheets", seed=23))
            self.assertEqual(before, (original.stat().st_mtime_ns, hashlib.sha256(original.read_bytes()).digest()))

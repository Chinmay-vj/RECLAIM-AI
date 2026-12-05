from decimal import Decimal
import logging
from pathlib import Path
import tempfile
import unittest

from reclaim_ai.dataset_audit.cleaning import apply_exact_groups, correct_box, near_disposition, source_groups
from scripts.clean_datasets import detection_rows


def sample(dataset, path, label, digest="same"):
    return {
        "dataset_id": dataset, "relative_source_path": path, "sha256": digest,
        "image_width": "100", "image_height": "100", "target_class_id": label,
        "status": "accepted", "reason": "mapped",
    }


class CleaningTests(unittest.TestCase):
    def test_exact_representative_and_label_conflict(self):
        v1, v2 = sample("etid_v1", "a", 0), sample("etid_v2", "b", 0)
        unique = sample("etid_v1", "c", 0, "unique")
        records = apply_exact_groups([v1, v2, unique], {"etid_v2": 0})
        self.assertEqual(len({row["group_id"] for row in records}), 1)
        self.assertEqual((v1["status"], v2["status"], unique["status"]), ("excluded", "accepted", "accepted"))
        self.assertEqual(apply_exact_groups([unique, v2, v1], {"etid_v2": 0}), records)
        conflict = [sample("etid_v1", "a", 0), sample("etid_v2", "b", 1)]
        apply_exact_groups(conflict, {"etid_v2": 0})
        self.assertEqual({row["status"] for row in conflict}, {"held"})

    def test_precision_correction_and_rejection(self):
        tolerance = Decimal("0.000001")
        corrected, _, movement = correct_box("3 0.500000 0.992579 0.05 0.014843", {3}, tolerance)
        self.assertEqual(movement, Decimal("0.0000005"))
        self.assertEqual(correct_box(corrected, {3}, tolerance)[2], 0)
        for invalid in ("3 0.99 0.5 0.05 0.05", "13 0.5 0.5 0.1 0.1", "3 0.5 0.5 0 0.1"):
            with self.assertRaises(ValueError):
                correct_box(invalid, set(range(13)), tolerance)

    def test_near_evidence_only_never_excludes(self):
        self.assertEqual(near_disposition(classification=True, cross=False, detection=False),
                         "unresolved_classification")
        self.assertEqual(near_disposition(classification=False, cross=True, detection=False),
                         "unresolved_cross_dataset")

    def test_source_groups_require_matching_crop_origins(self):
        rows = [
            {**sample("pcb_component_hr", f"{key}/{origin}", None, str(origin)),
             "source_photo_key": key, "tile_x": str(origin), "tile_y": "0"}
            for key in ("a__board", "b__board") for origin in (0, 768)
        ]
        self.assertEqual(source_groups(rows)[0]["matching_origins"], 2)
        self.assertEqual({row["source_group_id"] for row in rows}, {"pcb_component_hr:a__board"})

    def test_detection_empty_held_and_inputs_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = []
            for index, label in enumerate(("", "3 0.500000 0.992579 0.05 0.014843\n")):
                path = root / f"{index}.txt"
                path.write_text(label)
                entries.append({**sample("pcb_component_hr", f"{index}.jpg", None),
                                "is_readable": "True", "annotation_path": path.name})
            before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in sorted(root.iterdir())]
            logger = logging.getLogger("test.cleaning")
            first = detection_rows(entries, root, set(range(13)), Decimal("0.000001"), logger)
            self.assertEqual(first, detection_rows(entries, root, set(range(13)), Decimal("0.000001"), logger))
            self.assertEqual(len(first[3]), 1)
            self.assertEqual(first[0][0]["status"], "held")
            self.assertEqual(first[4]["input_rows"], len(first[1]))
            self.assertEqual(before, [(path.read_bytes(), path.stat().st_mtime_ns) for path in sorted(root.iterdir())])

from collections import Counter, defaultdict
from pathlib import Path
import tempfile
import unittest

from reclaim_ai.dataset_audit.splitting import (
    Groups, SPLITS, assign, group_features, join_features, require_accepted,
    stable_id, validate_assignments,
)
from scripts.split_datasets import annotation_features, detection_alias_candidate, external_rows


class SplitTests(unittest.TestCase):
    def test_deterministic_multilabel_assignment_and_rare_coverage(self):
        samples = {}
        for i in range(24):
            samples[str(i)] = {
                "task": "detection", "source_group_id": f"photo-{i}",
                "_boxes": Counter({0: 15, **({6: 1, 8: 1, 10: 1} if i % 4 == 0 else {})}),
            }
        features = {key: group_features([key], samples) for key in samples}
        ratios = dict(zip(SPLITS, (0.7, 0.15, 0.15), strict=True))
        first, gaps = assign(features, ratios, 42, {6, 8, 10})
        self.assertEqual((first, gaps), assign(dict(reversed(list(features.items()))), ratios, 42, {6, 8, 10}))
        self.assertEqual(len(first), len(samples))
        self.assertFalse(gaps)
        self.assertTrue(all(any(index in samples[key]["_boxes"] for key, split in first.items() if split == name)
                            for name in SPLITS for index in (6, 8, 10)))

    def test_same_source_and_known_board_are_atomic(self):
        records = {
            "a": {"source_group_id": "photo1", "physical_board_group_id": "board1"},
            "b": {"source_group_id": "photo1"},
            "c": {"source_group_id": "photo2", "physical_board_group_id": "board1"},
            "d": {"source_group_id": "photo3"},
        }
        groups = Groups(records)
        join_features(groups, records, ("source_group_id", "physical_board_group_id"))
        self.assertEqual(len({groups.find(key) for key in "abc"}), 1)
        self.assertNotEqual(groups.find("a"), groups.find("d"))

    def test_alias_requires_corroborating_name_and_crop_origin(self):
        a, b = ("pcb_component_hr", "a.jpg"), ("pcb_component_hr", "b.jpg")
        rows = {
            a: {"source_photo_key": "a__pcb7_jpg", "tile_x": "100", "tile_y": "20"},
            b: {"source_photo_key": "b__pcb7_jpg", "tile_x": "104", "tile_y": "20"},
        }
        settings = {"maximum_phash_distance": 2, "maximum_origin_difference_px": 4}
        self.assertIsNotNone(detection_alias_candidate((a, b), rows, 2, settings))
        rows[b]["tile_x"] = "105"
        self.assertIsNone(detection_alias_candidate((a, b), rows, 2, settings))
        rows[b].update(source_photo_key="b__pcb8_jpg", tile_x="100")
        self.assertIsNone(detection_alias_candidate((a, b), rows, 0, settings))

    def test_leakage_and_held_rejection(self):
        samples = [
            {"dataset_id": "source", "relative_source_path": name, "sample_id": stable_id("source", name),
             "image_sha256": "same", "split": split}
            for name, split in (("a", "train"), ("b", "test"))
        ]
        with self.assertRaisesRegex(ValueError, "Cross-split image_sha256"):
            validate_assignments(samples, set())
        with self.assertRaisesRegex(ValueError, "forbidden"):
            validate_assignments(samples[:1], {("source", "a")})
        with self.assertRaises(ValueError):
            require_accepted(
                {**samples[0], "status": "held"}, {"is_readable": "True"}, set(),
            )

    def test_strict_annotation_fingerprint_and_raw_immutability(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "labels.txt"
            path.write_text("12 0.5 0.5 1 1\n")
            before = path.read_bytes(), path.stat().st_mtime_ns
            self.assertEqual(annotation_features(path, set(range(13)))[0], Counter({12: 1}))
            self.assertEqual(before, (path.read_bytes(), path.stat().st_mtime_ns))
            path.write_text("12 0.500001 0.5 1 1\n")
            with self.assertRaises(ValueError):
                annotation_features(path, set(range(13)))

    def test_external_quarantine_is_board_wide(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            rows = {}
            for board, recording in [(1, 1), (1, 2), (2, 1)]:
                name = f"archive/pcb{board}/rec{recording}.jpg"
                rows["pcb_dslr", name] = {
                    "dataset_id": "pcb_dslr", "relative_source_path": name, "sha256": str(board * 10 + recording),
                    "image_type": "photograph", "physical_board_id": str(board), "is_readable": "True",
                    "annotation_path": f"archive/pcb{board}/rec{recording}-annot.txt",
                }
                label = root / rows["pcb_dslr", name]["annotation_path"]
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("1 2 3 4 5\n")
            quarantine = defaultdict(set)
            exported = external_rows(rows, {"pcb_dslr": root}, quarantine, {"11"})
            self.assertEqual(Counter(row["split"] for row in exported), {"quarantine": 2, "external_ic_candidate": 1})

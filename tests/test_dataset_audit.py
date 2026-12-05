from __future__ import annotations

import csv
import json
import logging
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from reclaim_ai.config import ProjectConfig
from reclaim_ai.dataset_audit.annotations import audit_yolo_annotations
from reclaim_ai.dataset_audit.cache import AuditCache
from reclaim_ai.dataset_audit.discovery import discover_dataset, tile_identity
from reclaim_ai.dataset_audit.duplicates import duplicate_reports
from reclaim_ai.dataset_audit.image_inspection import inspect_image, perceptual_hash
from reclaim_ai.dataset_audit.models import DatasetSpec, FileEntry
from reclaim_ai.dataset_audit.pipeline import audit_datasets


def _write_image(path: Path, color: tuple[int, int, int] = (120, 120, 120)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (96, 72), color).save(path)


def _file_entry(path: Path, root: Path) -> FileEntry:
    stat = path.stat()
    return FileEntry(
        path=path,
        relative_path=path.relative_to(root).as_posix(),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


class DiscoveryTests(unittest.TestCase):
    def test_yolo_layouts_keep_relative_stem_and_split_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.yaml").write_text("nc: 1\nnames: [IC]\n")
            for name in ("images/val/sub/board.jpg", "train/images/sub/board.jpg",
                         "test/images/sub/board.jpg"):
                _write_image(root / name)
            for name in ("valid/labels/sub/board.txt", "labels/train/sub/board.txt",
                         "labels/train/board.txt"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("0 0.5 0.5 0.25 0.25\n")
            discovery = discover_dataset(DatasetSpec("example", "detection", root, "yolo"))
            issues, boxes, stats, _ = audit_yolo_annotations(discovery, discovery.images)
            self.assertEqual(boxes, {0: 2})
            self.assertEqual(stats["issue_counts"], {"missing_label": 1, "orphan_annotation": 1})
            self.assertEqual({(image["original_split"], image["split"]) for image in discovery.images},
                             {("val", "valid"), ("train", "train"), ("test", "test")})

    def test_tile_identity_preserves_source_photo_name(self) -> None:
        self.assertEqual(tile_identity(Path("front_jpg_x12_y34.jpg")), ("front_jpg", 12, 34))
        self.assertIsNone(tile_identity(Path("board.jpg")))

    def test_exact_crop_aliases_expose_overlap_across_splits(self) -> None:
        images = [
            {
                "dataset_id": "pcb_component_hr", "source_photo_key": key,
                "relative_source_path": f"{split}/{key}_x{x}_y0.jpg",
                "split": split, "tile_x": x, "tile_y": 0, "width": 1024, "height": 1024,
                "sha256": str(x), "perceptual_hash": f"{x:016x}", "readable": True,
            }
            for key, split in (("a__board", "train"), ("b__board", "valid"))
            for x in (0, 768)
        ]
        _, _, _, summary = duplicate_reports(images)
        self.assertEqual(summary["literal_source_photo_keys_crossing_splits"], 0)
        self.assertEqual(summary["source_photo_keys_crossing_splits"], 1)
        self.assertEqual(summary["split_leakage_by_evidence"], {
            "sha256": 2, "overlapping_source_tiles": 2,
        })

    def test_nested_laptop_raw_and_augmented_with_apple_metadata_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "laptop_components_v4"
            raw_class = root / "laptop_components_v4" / "Raw Data" / "Raw Data" / "Motherboard"
            augmented_class = (
                root
                / "laptop_components_v4"
                / "Augmented Data"
                / "Augmented Data"
                / "Motherboard"
            )
            _write_image(raw_class / "raw.jpg")
            _write_image(augmented_class / "augmented.jpg")
            _write_image(root / "laptop_components_v4" / "Raw Data" / "__MACOSX" / "Motherboard" / "ghost.jpg")
            (raw_class / "._hidden.jpg").write_bytes(b"not an image")
            (raw_class / ".DS_Store").write_bytes(b"metadata")

            discovery = discover_dataset(
                DatasetSpec("laptop_components_v4", "classification", root, "laptop_components")
            )

            self.assertEqual(discovery.status, "ready")
            self.assertEqual(discovery.raw_image_count, 1)
            self.assertEqual(discovery.augmented_image_count, 1)
            self.assertEqual(discovery.images[0]["class_name"], "Motherboard")
            self.assertEqual(
                {image["image_type"] for image in discovery.images},
                {"photograph", "augmented"},
            )
            self.assertTrue(
                all("ghost" not in image["relative_source_path"] for image in discovery.images)
            )

    def test_board_identity_is_extracted_from_physical_board_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "pcb_dslr"
            board = root / "cvl_pcb_dslr_8" / "pcb165"
            _write_image(board / "rec1.jpg")
            discovery = discover_dataset(
                DatasetSpec("pcb_dslr", "pcb_photographs", root, "pcb_dslr")
            )
            self.assertEqual(discovery.images[0]["physical_board_id"], 165)
            self.assertEqual(len(discovery.board_directories), 1)


class ImageInspectionTests(unittest.TestCase):
    def test_corrupted_image_is_reported_without_modifying_raw_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corrupt = root / "broken.jpg"
            original = b"not a decodable JPEG"
            corrupt.write_bytes(original)
            before = corrupt.stat()
            result = inspect_image(_file_entry(corrupt, root))
            after = corrupt.stat()
            self.assertFalse(result["readable"])
            self.assertIn("unreadable_image", result["issues"])
            self.assertEqual(corrupt.read_bytes(), original)
            self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)

    def test_sha_and_phash_find_exact_duplicates_and_near_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "a.png"
            exact = root / "b.png"
            near = root / "c.png"
            canvas = Image.new("RGB", (128, 128), (220, 220, 220))
            ImageDraw.Draw(canvas).rectangle((20, 20, 100, 100), fill="navy")
            canvas.save(first)
            first_bytes = first.read_bytes()
            exact.write_bytes(first_bytes)
            changed = canvas.copy()
            ImageDraw.Draw(changed).point((2, 2), fill="red")
            changed.save(near)
            records = []
            for path, dataset_id in (
                (first, "etid_v1"),
                (exact, "etid_v2"),
                (near, "etid_v2"),
            ):
                entry = _file_entry(path, root)
                details = inspect_image(entry)
                records.append(
                    {
                        "dataset_id": dataset_id,
                        "relative_source_path": entry.relative_path,
                        "image_type": "photograph",
                        "split": None,
                        **details,
                    }
                )
            exact_rows, near_rows, _, summary = duplicate_reports(records)
            self.assertEqual(len(exact_rows), 1)
            self.assertEqual(summary["etid_v1_v2_exact_pairs"], 1)
            self.assertTrue(
                any(row["source_path_a"] != row["source_path_b"] for row in near_rows)
            )
            self.assertFalse(any(row["confirmed_duplicate"] for row in near_rows))

    def test_image_extension_content_mismatch_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "misnamed.jpg"
            Image.new("RGB", (10, 10), "white").save(image, format="PNG")
            result = inspect_image(_file_entry(image, root))
            self.assertTrue(result["readable"])
            self.assertIn("extension_format_mismatch", result["issues"])


class AnnotationTests(unittest.TestCase):
    def test_yolo_pairing_negative_missing_orphan_and_invalid_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "ElectroCom-61_v2"
            train_images = root / "train" / "images"
            train_labels = root / "train" / "labels"
            for name in ("positive", "negative", "missing"):
                _write_image(train_images / f"{name}.jpg")
            (root / "data.yaml").write_text(
                "nc: 2\nnames: [capacitor, resistor]\n", encoding="utf-8"
            )
            (train_labels / "positive.txt").parent.mkdir(parents=True, exist_ok=True)
            (train_labels / "positive.txt").write_text(
                "1 0.5 0.5 0.2 0.3\n1 2.0 0.5 0.2 0.3\nbad row\n",
                encoding="utf-8",
            )
            (train_labels / "negative.txt").write_text("\n", encoding="utf-8")
            (train_labels / "orphan.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            discovery = discover_dataset(
                DatasetSpec("electrocom61", "detection", root, "yolo")
            )
            for image in discovery.images:
                details = inspect_image(_file_entry(Path(image["path"]), root))
                image.update(details)
            issues, counts, stats, names = audit_yolo_annotations(
                discovery, discovery.images
            )

            self.assertEqual(names, ["capacitor", "resistor"])
            self.assertEqual(counts, {1: 1})
            self.assertEqual(stats["empty_label_negative_samples"], 1)
            self.assertEqual(stats["missing_labels"], 1)
            self.assertEqual(stats["orphan_labels"], 1)
            issue_types = {issue["issue_type"] for issue in issues}
            self.assertIn("bbox_out_of_range", issue_types)
            self.assertIn("malformed_yolo_row", issue_types)
            self.assertIn("missing_label", issue_types)
            self.assertIn("orphan_annotation", issue_types)


class CacheAndReadOnlyTests(unittest.TestCase):
    def test_cache_invalidates_when_file_metadata_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            db = root / "cache.sqlite3"
            image = root / "sample.png"
            _write_image(image)
            first = _file_entry(image, root)
            with AuditCache(db) as cache:
                cache.put_image(
                    "etid_v1",
                    first.relative_path,
                    first.size_bytes,
                    first.mtime_ns,
                    "config-a",
                    {"readable": True},
                    "run-1",
                )
                cache.commit()
                self.assertIsNotNone(
                    cache.get_image(
                        "etid_v1",
                        first.relative_path,
                        first.size_bytes,
                        first.mtime_ns,
                        "config-a",
                        "run-2",
                    )
                )
                self.assertIsNone(
                    cache.get_image(
                        "etid_v1",
                        first.relative_path,
                        first.size_bytes + 1,
                        first.mtime_ns,
                        "config-a",
                        "run-2",
                    )
                )
                self.assertIsNone(
                    cache.get_image(
                        "etid_v1",
                        first.relative_path,
                        first.size_bytes,
                        first.mtime_ns,
                        "config-b",
                        "run-2",
                    )
                )

    def test_full_synthetic_audit_preserves_raw_file_bytes_and_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_root = root / "datasets" / "raw" / "etid_v1" / "ETID"
            image_path = raw_root / "PCB" / "board.png"
            _write_image(image_path)
            original_bytes = image_path.read_bytes()
            original_mtime = image_path.stat().st_mtime_ns
            config_dir = root / "configs"
            config_dir.mkdir()
            (config_dir / "dataset_audit.yaml").write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "datasets": {
                            "etid_v1": {
                                "kind": "classification",
                                "root": "datasets/raw/etid_v1/ETID",
                                "layout": "class_folders",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = ProjectConfig(
                project_root=root,
                workspace_root=root / "ssd",
                logs_dir=root / "logs",
                experiments_dir=root / "experiments",
                checkpoints_dir=root / "models" / "checkpoints",
                seed=23,
                device="cpu",
                log_level="INFO",
                log_max_bytes=1024 * 1024,
                log_backup_count=1,
            )
            logger = logging.getLogger(f"test.audit.{root.name}")
            logger.handlers = [logging.NullHandler()]
            logger.propagate = False

            result = audit_datasets(
                config,
                logger,
                workers=1,
                audit_config_path=config_dir / "dataset_audit.yaml",
            )

            self.assertEqual(result["exit_code"], 0)
            self.assertEqual(image_path.read_bytes(), original_bytes)
            self.assertEqual(image_path.stat().st_mtime_ns, original_mtime)
            self.assertTrue((root / "datasets" / "metadata" / "dataset_manifest.csv").is_file())
            self.assertTrue((root / "reports" / "dataset_audit" / "audit_summary.md").is_file())
            self.assertTrue(Path(result["cache_path"]).is_file())
            audit_config = config_dir / "dataset_audit.yaml"
            settings = yaml.safe_load(audit_config.read_text())
            settings["datasets"]["inactive"] = {
                "kind": "detection", "root": "absent", "layout": "yolo",
                "inactive_reason": "No image or annotation files.",
            }
            settings["datasets"]["new"] = {
                "kind": "classification", "root": "new", "layout": "class_folders",
            }
            _write_image(root / "new" / "PCB" / "new.png")
            audit_config.write_text(yaml.safe_dump(settings))
            result = audit_datasets(config, logger, workers=1)
            self.assertEqual(result["exit_code"], 0)
            datasets = {
                row["dataset_id"]: row
                for row in json.loads(Path(result["reports"]["inventory"]).read_text())["datasets"]
            }
            self.assertEqual(datasets["inactive"]["status"], "inactive")
            self.assertEqual(datasets["etid_v1"]["cache"]["cache_hits"], 1)
            self.assertEqual(datasets["new"]["cache"]["cache_misses"], 1)

    def test_empty_detection_root_still_reports_metadata_classes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            detection_root = (
                root
                / "datasets"
                / "raw"
                / "detection"
                / "electrocom61"
                / "wrapped"
                / "ElectroCom-61_v2"
            )
            (detection_root / "train" / "images").mkdir(parents=True)
            (detection_root / "train" / "labels").mkdir(parents=True)
            (detection_root / "data.yaml").write_text(
                "nc: 2\nnames: [capacitor, resistor]\n", encoding="utf-8"
            )
            config_dir = root / "configs"
            config_dir.mkdir()
            (config_dir / "dataset_audit.yaml").write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "datasets": {
                            "electrocom61": {
                                "kind": "detection",
                                "root": "datasets/raw/detection/electrocom61",
                                "layout": "yolo",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            config = ProjectConfig(
                project_root=root,
                workspace_root=root / "ssd",
                logs_dir=root / "logs",
                experiments_dir=root / "experiments",
                checkpoints_dir=root / "models" / "checkpoints",
                seed=23,
                device="cpu",
                log_level="INFO",
                log_max_bytes=1024 * 1024,
                log_backup_count=1,
            )
            logger = logging.getLogger(f"test.empty_detection.{root.name}")
            logger.handlers = [logging.NullHandler()]
            logger.propagate = False

            result = audit_datasets(
                config,
                logger,
                workers=1,
                audit_config_path=config_dir / "dataset_audit.yaml",
            )

            self.assertEqual(result["exit_code"], 2)
            self.assertEqual(result["datasets"][0]["status"], "empty")
            with (root / "datasets" / "metadata" / "detection_class_counts.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(
                [(row["class_id"], row["class_name"], row["valid_bounding_boxes"]) for row in rows],
                [("0", "capacitor", "0"), ("1", "resistor", "0")],
            )
            with (root / "reports" / "dataset_audit" / "annotation_issues.csv").open(
                encoding="utf-8", newline=""
            ) as file:
                issue_types = {row["issue_type"] for row in csv.DictReader(file)}
            self.assertIn("empty_detection_dataset", issue_types)


if __name__ == "__main__":
    unittest.main()

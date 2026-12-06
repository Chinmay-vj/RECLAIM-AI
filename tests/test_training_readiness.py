from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reclaim_ai.dataset_audit.models import DatasetSpec
from reclaim_ai.dataset_audit.readiness import check_annotations, check_image, check_relationships
from reclaim_ai.dataset_audit.scientific_integrity import database_integrity
from scripts.verify_training_readiness import decisions


class TrainingReadinessTests(unittest.TestCase):
    def test_efficientnet_readiness_uses_technical_evidence_and_training_rights(self):
        cv = {
            "split_version_consistent": True,
            "identity_groups": {},
            "relationships": {"issues": []},
            "task_issues": {"classification": [], "detection": [], "external_ic": []},
            "label_inventory": {
                "missing_derived_labels": [],
                "orphan_derived_labels": [],
                "raw_scan_errors": [],
            },
            "counts": {
                "classification": {"train": {"sources": {"etid_v2": 1}}},
                "detection": {"train": {"sources": {}}},
            },
        }
        science = {"issues": [], "sqlite_integrity": {"fixture": True}}
        machine = {"cuda_available": True}
        technical = {"efficientnet_b0_training": {"status": "READY", "blockers": []}}
        sources = {"etid_v2": {"training_rights": "READY", "blocker": "not used"}}

        ready = decisions(cv, science, machine, sources, technical)["efficientnet_b0_training"]
        self.assertEqual(ready, {"status": "READY", "blockers": []})

        failed_technical = decisions(
            cv, science, machine, sources,
            {"efficientnet_b0_training": {"status": "BLOCKED", "blockers": ["Benchmark mismatch."]}},
        )["efficientnet_b0_training"]
        self.assertEqual(failed_technical, {"status": "BLOCKED", "blockers": ["Benchmark mismatch."]})

        sources["laptop_components_v4"] = {
            "training_rights": "CONDITIONAL", "blocker": "Verify the V4 originals."
        }
        cv["counts"]["classification"]["train"]["sources"] = {"laptop_components_v4": 1}
        conditional = decisions(cv, science, machine, sources, technical)["efficientnet_b0_training"]
        self.assertEqual(conditional["status"], "CONDITIONAL")
        self.assertEqual(conditional["blockers"], ["laptop_components_v4: Verify the V4 originals."])

    def test_image_cache_reuse_and_stale_budget(self):
        with TemporaryDirectory() as directory, sqlite3.connect(":memory:") as db:
            root = Path(directory)
            image = root / "fixture.jpg"
            image.write_bytes(b"fixture")
            metadata = image.stat()
            spec = DatasetSpec("fixture", "classification", root, "class_folders")
            db.execute("CREATE TABLE image_cache(dataset_id, relative_path, size_bytes, mtime_ns, config_fingerprint, payload_json)")
            db.execute("INSERT INTO image_cache VALUES (?,?,?,?,?,?)",
                       ("fixture", image.name, metadata.st_size, metadata.st_mtime_ns, "config",
                        json.dumps({"readable": True, "sha256": "fixture-digest"})))
            stats = Counter()
            with patch("reclaim_ai.dataset_audit.readiness.inspect_image",
                       side_effect=AssertionError("Expected a cache hit")):
                self.assertEqual(check_image(db, spec, image.name, image, "config", stats, 0), "fixture-digest")
            image.write_bytes(b"changed size")
            with self.assertRaisesRegex(ValueError, "bounded recheck"):
                check_image(db, spec, image.name, image, "config", stats, 0)
            self.assertEqual(stats, {"hits": 1, "misses": 1})

    def test_annotation_reproduction_and_tamper_detection(self):
        with TemporaryDirectory() as directory:
            raw, derived = (Path(directory)/name for name in ("raw.txt", "derived.txt"))
            raw.write_text("0 0.501404 0.992579 0.040198 0.014843\n", encoding="utf-8")
            derived.write_text("0 0.501404 0.99257875 0.040198 0.0148425\n", encoding="utf-8")
            ledger = {1: ("0 0.501404 0.992579 0.040198 0.014843",
                          "0 0.501404 0.99257875 0.040198 0.0148425", Decimal("0.0000005"))}
            classes = {0: "fixture"}
            counts, _, fixed = check_annotations(raw, derived, classes, Decimal("0.000001"), ledger)
            self.assertEqual((counts, fixed), (Counter({0: 1}), 1))
            derived.write_text("0 0.5 0.5 0.1 0.2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                check_annotations(raw, derived, classes, Decimal("0.000001"), ledger)

    def test_relationship_strengths_and_current_split(self):
        base = {"accepted_sample_id_a": "a", "accepted_sample_id_b": "b",
                "assigned_split_a": "train", "assigned_split_b": "test", "crosses_assigned_splits": "True"}
        active = {"a": "train", "b": "test"}
        weak = check_relationships([base | {"strength": "weak_reviewed_similar_background"}], active)
        self.assertEqual(weak["weak_edges"], 1)
        self.assertEqual(weak["issues"], [])
        credible = check_relationships([base | {"strength": "credible_reviewed_same_object_candidate"}], active)
        self.assertEqual(credible["credible_crossings"], 1)
        self.assertTrue(credible["issues"])
        self.assertTrue(check_relationships([base | {"strength": "weak_candidate"}], {"a": "train"})["issues"])
        quarantined = base | {"assigned_split_b": "quarantine", "crosses_assigned_splits": "False",
                              "strength": "credible_single_crop_alias_quarantined"}
        self.assertEqual(check_relationships([quarantined], {"a": "train", "b": "quarantine"})["issues"], [])

    def test_sqlite_integrity_readonly(self):
        with TemporaryDirectory() as directory:
            db = (Path(directory)/"fixture.sqlite3").resolve()
            with sqlite3.connect(db) as connection:
                connection.execute("CREATE TABLE evidence (id TEXT PRIMARY KEY)")
            connection.close()
            before = db.read_bytes()
            self.assertTrue(database_integrity(db))
            self.assertEqual(db.read_bytes(), before)


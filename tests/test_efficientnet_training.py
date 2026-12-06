import hashlib
import io
import json
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import torch
from torch import nn

from reclaim_ai.classification_data import (
    ClassificationDataset, Sample, frozen_manifests, prepare_cache, synthetic_manifests,
)
from reclaim_ai.efficientnet_training import run_real, training_class_weights, validate_production_settings
from reclaim_ai.training import CheckpointManager


class EfficientNetTrainingTests(unittest.TestCase):
    def test_train_real_cli_routes_through_frozen_manifest_gate(self):
        from types import SimpleNamespace

        from scripts import train_efficientnet_b0

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            project = SimpleNamespace(
                project_root=root, workspace_root=root, checkpoints_dir=root / "checkpoints",
                device="cpu",
            )
            settings = {
                "architecture": "efficientnet_b0", "initialization": "random", "image_size": 96,
                "batch_size": 8, "num_workers": 0, "learning_rate": 0.001,
                "weight_decay": 0.0001, "amp": True, "max_cache_mib": 8,
                "cache": "preprocessing_cache/efficientnet_b0/v1",
                "synthetic": {"train": 32, "val": 16, "test": 16},
                "production": {
                    "snapshot_id": "fixture-snapshot",
                    "expected_samples": {"train": 4, "val": 4, "test": 4},
                    "initialization": "imagenet", "weights": "IMAGENET1K_V1",
                    "image_size": 224, "num_classes": 4, "optimizer": "adamw",
                    "batch_size": 8, "num_workers": 0, "backbone_learning_rate": 0.00001,
                    "classifier_learning_rate": 0.0001, "weight_decay": 0.0001,
                    "scheduler": "cosine_annealing", "class_weight_strategy": "balanced",
                    "max_epochs": 50,
                    "early_stopping_patience": 10, "selection_metric": "validation_macro_f1",
                    "amp": True,
                },
            }
            classes = {0: "a", 1: "b", 2: "c", 3: "d"}
            rows = {
                split: [Sample(root / f"{split}-{label}.png", str(label) * 64, label)
                        for label in classes]
                for split in ("train", "val", "test")
            }
            manifest_result = ("fixture-snapshot", classes, rows)
            with (
                patch.object(train_efficientnet_b0, "load_config", return_value=project),
                patch.object(train_efficientnet_b0, "_read_yaml", return_value=settings),
                patch.object(train_efficientnet_b0, "configure_logging", return_value=logging.getLogger(
                    "efficientnet-cli-fixture")),
                patch.object(train_efficientnet_b0, "frozen_manifests", return_value=manifest_result) as gate,
                patch.object(train_efficientnet_b0, "run_real", return_value={"mode": "train-real"}) as train,
                patch.object(sys, "argv", ["train_efficientnet_b0.py", "--train-real", "--run-name",
                                           "fixture", "--device", "cpu", "--resume"]),
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(train_efficientnet_b0.main(), 0)

            gate.assert_called_once_with(root, "fixture-snapshot")
            self.assertEqual(train.call_args.kwargs["epochs"], 50)
            self.assertTrue(train.call_args.kwargs["resume"])
            self.assertEqual(train.call_args.kwargs["snapshot"], "fixture-snapshot")

    def test_real_preflight_uses_training_only_for_balanced_weights(self):
        from types import SimpleNamespace

        from scripts import train_efficientnet_b0

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            classes = {0: "pcb_assembly", 1: "discrete_electronic_component",
                       2: "complete_electronic_device", 3: "other_electronic_waste"}
            rows = {
                "train": [Sample(root / "train.png", "a" * 64, 0), Sample(root / "train2.png", "b" * 64, 0),
                          Sample(root / "train3.png", "c" * 64, 1), Sample(root / "train4.png", "d" * 64, 2),
                          Sample(root / "train5.png", "e" * 64, 3)],
                "val": [Sample(root / "val.png", "f" * 64, label) for label in classes],
                "test": [Sample(root / "test.png", "0" * 64, label) for label in classes],
            }
            production = {
                "snapshot_id": "fixture-snapshot", "expected_samples": {"train": 5, "val": 4, "test": 4},
                "initialization": "imagenet", "weights": "IMAGENET1K_V1", "image_size": 224,
                "num_classes": 4, "optimizer": "adamw", "scheduler": "cosine_annealing",
                "class_weight_strategy": "balanced", "early_stopping_patience": 10,
                "selection_metric": "validation_macro_f1", "amp": True, "batch_size": 64,
                "num_workers": 2, "max_epochs": 50, "backbone_learning_rate": 0.00001,
                "classifier_learning_rate": 0.0001, "weight_decay": 0.0001,
            }
            with (
                patch.object(train_efficientnet_b0, "frozen_manifests",
                             return_value=("fixture-snapshot-version", classes, rows)) as gate,
                patch.object(train_efficientnet_b0, "resolve_device", return_value=torch.device("cuda:0")),
            ):
                result = train_efficientnet_b0.production_preflight(
                    SimpleNamespace(project_root=root), production, "cuda")

            gate.assert_called_once_with(root, "fixture-snapshot")
            self.assertEqual(result["training_weight_source_counts"], {"0": 2, "1": 1, "2": 1, "3": 1})
            self.assertEqual(result["training_derived_class_weights"],
                             {"0": 0.625, "1": 1.25, "2": 1.25, "3": 1.25})
            self.assertFalse(result["test_used_for_selection"])
            self.assertFalse(result["cache_prepared"])
            self.assertFalse(result["training_started"])

    def test_training_class_weights_reject_missing_training_class(self):
        with self.assertRaisesRegex(ValueError, "Every canonical class"):
            training_class_weights([Sample(Path("fixture.png"), "a" * 64, 0)], 4)

    def test_readiness_gate_blocks_before_manifest_access(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "reports/phase_2_9"
            folder.mkdir(parents=True)
            for name, field in (("dataset_freeze.json", "readiness_decisions"),
                                ("training_readiness.json", "readiness")):
                (folder / name).write_text(json.dumps({"snapshot_version": "fixture", field: {
                    "efficientnet_b0_training": {"status": "CONDITIONAL"}}}), encoding="utf-8")
            with patch("reclaim_ai.classification_data.read_csv", side_effect=AssertionError("dataset accessed")):
                with self.assertRaisesRegex(ValueError, "readiness gate is closed"):
                    frozen_manifests(root)

    def test_ssd_cache_reuse_budget_and_tamper(self):
        from PIL import Image

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "fixture.png"
            Image.new("RGB", (12, 12), (150, 80, 50)).save(source)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            sample = {"train": [Sample(source, digest, 1)]}
            logger = logging.getLogger("efficientnet-test")
            cache = root / "cache"
            with self.assertRaisesRegex(ValueError, "budget"):
                prepare_cache(sample, cache, 1, logger)
            rows, cold = prepare_cache(sample, cache, 1024, logger)
            self.assertEqual(cold["misses"], 1)
            self.assertEqual(prepare_cache(sample, cache, 1024, logger)[1]["hits"], 1)
            tensor, label = ClassificationDataset(rows["train"], 64)[0]
            self.assertEqual(tuple(tensor.shape), (3, 64, 64))
            self.assertEqual(label, 1)
            rows["train"][0].path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                prepare_cache(sample, cache, 1024, logger)

    def test_resume_restores_optional_scaler_and_scheduler_state(self):
        class Scaler:
            def __init__(self, scale):
                self.scale = scale

            def state_dict(self):
                return {"scale": self.scale}

            def load_state_dict(self, state):
                self.scale = state["scale"]

        with TemporaryDirectory() as directory:
            model = torch.nn.Linear(2, 4)
            optimizer = torch.optim.AdamW(model.parameters())
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
            optimizer.step()
            scheduler.step()
            manager = CheckpointManager(directory)
            manager.save(model, optimizer, epoch=1, metric_name="accuracy", metric_value=0.5,
                         scheduler=scheduler, scaler=Scaler(32768))
            resumed = CheckpointManager(directory)
            scaler = Scaler(0)
            meta = resumed.resume(model, optimizer, scheduler=scheduler, scaler=scaler)
            self.assertEqual(meta.epoch, 1)
            self.assertEqual(scaler.scale, 32768)
            self.assertEqual(scheduler.last_epoch, 1)
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.0005)

    def test_real_training_pipeline_uses_frozen_settings_and_resumes_with_validation_f1(self):
        from types import SimpleNamespace

        class TinyEfficientNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(nn.Conv2d(3, 4, 1), nn.AdaptiveAvgPool2d(1))
                self.classifier = nn.Sequential(nn.Dropout(), nn.Linear(4, 1000))

            def forward(self, images):
                return self.classifier(self.features(images).flatten(1))

        from reclaim_ai import efficientnet_training
        from torchvision.models import EfficientNet_B0_Weights

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            logger = logging.getLogger("efficientnet-real-fixture")
            classes = {0: "pcb_assembly", 1: "discrete_electronic_component",
                       2: "complete_electronic_device", 3: "other_electronic_waste"}
            rows = synthetic_manifests(root / "fixtures", {"train": 8, "val": 4, "test": 4},
                                       classes, 224, 17)
            settings = {
                "architecture": "efficientnet_b0", "initialization": "random", "image_size": 96,
                "batch_size": 8, "num_workers": 0, "learning_rate": 0.001,
                "weight_decay": 0.0001, "amp": True, "max_cache_mib": 8,
                "cache": "preprocessing_cache/efficientnet_b0/v1",
                "synthetic": {"train": 32, "val": 16, "test": 16},
                "production": {
                    "initialization": "imagenet", "weights": "IMAGENET1K_V1",
                    "image_size": 224, "num_classes": 4, "optimizer": "adamw",
                    "batch_size": 4, "num_workers": 0, "backbone_learning_rate": 0.00001,
                    "classifier_learning_rate": 0.0001, "weight_decay": 0.0001,
                    "scheduler": "cosine_annealing", "class_weight_strategy": "balanced",
                    "max_epochs": 2,
                    "early_stopping_patience": 10, "selection_metric": "validation_macro_f1",
                    "amp": True,
                },
            }
            validate_production_settings(settings["production"])
            project = SimpleNamespace(seed=17, project_root=root, workspace_root=root,
                                      checkpoints_dir=root / "checkpoints")
            model_calls = []

            def model_factory(*, weights):
                model_calls.append(weights)
                return TinyEfficientNet()

            with patch.object(efficientnet_training, "efficientnet_b0", side_effect=model_factory):
                first = run_real(
                    project, settings, logger, run_dir=root / "run", cache_dir=root / "ssd",
                    device_preference="cpu", epochs=1, resume=False, snapshot="fixture",
                    classes=classes, rows=rows,
                )
                resumed = run_real(
                    project, settings, logger, run_dir=root / "run", cache_dir=root / "ssd",
                    device_preference="cpu", epochs=2, resume=True, snapshot="fixture",
                    classes=classes, rows=rows,
                )

            self.assertEqual(model_calls, [EfficientNet_B0_Weights.DEFAULT] * 2)
            self.assertEqual(first["epochs"][-1]["epoch"], 1)
            self.assertEqual(resumed["resumed_from_epoch"], 1)
            self.assertEqual([row["epoch"] for row in resumed["epochs"]], [1, 2])
            self.assertTrue(all(row["validation"].get("macro_f1") is not None
                                for row in resumed["epochs"]))
            self.assertEqual(resumed["best_checkpoint"]["metric_name"], "validation_macro_f1")
            self.assertEqual(resumed["test_best_checkpoint"]["samples"], 4)
            self.assertEqual(resumed["cache"]["misses"], 0)


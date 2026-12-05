from __future__ import annotations

import io
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from reclaim_ai.config import ConfigurationError, ensure_runtime_directories, load_config
from reclaim_ai.devices import resolve_device
from reclaim_ai.logging_utils import configure_logging
from reclaim_ai.reproducibility import seed_everything
from reclaim_ai.smoke import run_synthetic_smoke


class ConfigurationTests(unittest.TestCase):
    def test_default_paths_and_yaml_configuration(self) -> None:
        config = load_config(environ={})
        self.assertEqual(config.project_root, Path(r"E:\RECLAIM-AI"))
        self.assertEqual(config.workspace_root, Path(r"C:\RECLAIM-AI-Workspace"))
        self.assertEqual(config.logs_dir, config.project_root / "logs")
        self.assertEqual(config.seed, 42)

    def test_environment_path_overrides_and_runtime_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            workspace = Path(temporary) / "ssd"
            config = load_config(
                environ={
                    "RECLAIM_AI_PROJECT_ROOT": str(root),
                    "RECLAIM_AI_WORKSPACE_ROOT": str(workspace),
                    "RECLAIM_AI_LOG_DIR": "runtime/logs",
                    "RECLAIM_AI_EXPERIMENTS_DIR": "runs",
                    "RECLAIM_AI_CHECKPOINTS_DIR": "weights",
                    "RECLAIM_AI_SEED": "7",
                    "RECLAIM_AI_DEVICE": "cpu",
                }
            )
            self.assertEqual(config.logs_dir, root / "runtime" / "logs")
            self.assertEqual(config.experiments_dir, root / "runs")
            self.assertEqual(config.checkpoints_dir, root / "weights")
            self.assertEqual(config.workspace_root, workspace)
            self.assertEqual(config.seed, 7)
            self.assertEqual(config.device, "cpu")
            ensure_runtime_directories(config)
            self.assertTrue(config.logs_dir.is_dir())
            self.assertTrue(config.experiments_dir.is_dir())
            self.assertTrue(config.checkpoints_dir.is_dir())

    def test_invalid_environment_value_is_rejected(self) -> None:
        with self.assertRaises(ConfigurationError):
            load_config(environ={"RECLAIM_AI_DEVICE": "tpu"})


class LoggingTests(unittest.TestCase):
    def test_console_and_rotating_log_are_structured_and_immediately_flushed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = load_config(
                environ={
                    "RECLAIM_AI_PROJECT_ROOT": temporary,
                    "RECLAIM_AI_LOG_DIR": "logs",
                    "RECLAIM_AI_EXPERIMENTS_DIR": "experiments",
                    "RECLAIM_AI_CHECKPOINTS_DIR": "checkpoints",
                    "RECLAIM_AI_LOG_LEVEL": "INFO",
                }
            )
            output = io.StringIO()
            logger = configure_logging(config, logger_name="test.logging", stream=output)
            try:
                logger.info("epoch_progress", extra={"event": "epoch_progress", "epoch": 1})
                for handler in logger.handlers:
                    handler.flush()

                console_record = json.loads(output.getvalue())
                file_record = json.loads(
                    (config.logs_dir / "reclaim_ai.log").read_text("utf-8")
                )
                self.assertEqual(console_record["event"], "epoch_progress")
                self.assertEqual(file_record["epoch"], 1)
                self.assertTrue(file_record["timestamp"].endswith("Z"))
            finally:
                for handler in logger.handlers[:]:
                    logger.removeHandler(handler)
                    handler.close()


class ReproducibilityTests(unittest.TestCase):
    def test_python_numpy_and_torch_randomness_repeats(self) -> None:
        seed_everything(1234)
        first = (random.random(), float(np.random.random()), torch.rand(3))
        seed_everything(1234)
        second = (random.random(), float(np.random.random()), torch.rand(3))
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1], second[1])
        self.assertTrue(torch.equal(first[2], second[2]))


class SyntheticSmokeTests(unittest.TestCase):
    def test_two_epoch_training_checkpoint_resume_and_result_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = load_config(
                environ={
                    "RECLAIM_AI_PROJECT_ROOT": str(root),
                    "RECLAIM_AI_LOG_DIR": "logs",
                    "RECLAIM_AI_EXPERIMENTS_DIR": "experiments",
                    "RECLAIM_AI_CHECKPOINTS_DIR": "checkpoints",
                    "RECLAIM_AI_SEED": "11",
                }
            )
            logger = configure_logging(config, logger_name="test.smoke", stream=io.StringIO())
            try:
                result = run_synthetic_smoke(config, logger, "cpu")
                self.assertEqual(result["status"], "passed")
                self.assertEqual(result["epochs_completed"], 2)
                self.assertEqual(result["batches_per_epoch"], 2)
                self.assertTrue(result["updates_verified"])
                self.assertTrue(result["resume_verified"])
                self.assertTrue(Path(result["last_checkpoint"]).is_file())
                self.assertTrue(Path(result["best_checkpoint"]).is_file())
                saved = json.loads(
                    (config.experiments_dir / "synthetic_smoke_results.json").read_text(
                        "utf-8"
                    )
                )
                self.assertEqual(saved, result)
            finally:
                for handler in logger.handlers[:]:
                    logger.removeHandler(handler)
                    handler.close()

    def test_device_selection_rejects_unavailable_cuda(self) -> None:
        if torch.cuda.is_available():
            self.assertEqual(resolve_device("cuda").type, "cuda")
        else:
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")


if __name__ == "__main__":
    unittest.main()

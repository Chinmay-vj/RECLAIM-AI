"""Focused validation for the 960 px controlled run. No model or dataset inference."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from reclaim_ai.config import load_config
from reclaim_ai.detection_data import load_config_file, signature
from reclaim_ai import yolo11s_training as training

ROOT = Path(__file__).resolve().parents[1]


def test_only_resolution_and_batch_change(monkeypatch):
    baseline = training.load_model_config(ROOT / "configs/yolo11s.yaml")
    experiment = training.load_model_config(ROOT / "configs/yolo11s_960.yaml")
    normalized = deepcopy(experiment)
    assert normalized.pop("experiment") == training.RESOLUTION_EXPERIMENT
    normalized["production"]["selected"] = baseline["production"]["selected"]
    assert normalized == baseline
    monkeypatch.setattr(training, "resolve_device", lambda mode: torch.device("cuda:0"))
    opts = training.training_options(experiment, "production")
    assert (opts["imgsz"], opts["batch"], opts["workers"], opts["epochs"], opts["nbs"]) == (960, 8, 2, 100, 64)
    assert opts["amp"] and opts["split"] == "val"
    with pytest.raises(ValueError, match="selected"):
        training.training_options(experiment, "production", batch=16)


def test_preflight_uses_separate_960_confirmation(monkeypatch):
    project = load_config()
    config = training.load_model_config(ROOT / "configs/yolo11s_960.yaml")
    dataset = load_config_file(ROOT / config["dataset_config"], project)
    assert training.benchmark_candidate(dataset)["imgsz"] == 640
    assert training.benchmark_candidate(dataset, config)["imgsz"] == 960
    assert training.real_preflight(dataset, config)["model_technical"] == "READY"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "Test RTX")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (7_500_000_000, 10_737_418_240))
    assert training.production_gpu_preflight(dataset)["status"] == "READY"
    assert training.production_gpu_preflight(dataset, config)["status"] == "BLOCKED"


def test_experiment_isolation_and_resume_receipt(tmp_path):
    config = training.load_model_config(ROOT / "configs/yolo11s_960.yaml")
    with pytest.raises(ValueError, match="requires run name"):
        training.run_training(SimpleNamespace(checkpoints_dir=tmp_path), None, config,
                              run_name="phase-4-4-yolo11s", resume=True)
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"fixture only")
    receipt = {"last": signature(checkpoint), "selection_metric": training.METRIC, "epoch": 1,
               "effective_batch": 8}
    record = {"options": {"imgsz": 960, "epochs": 100, "batch": 8}, "model_config": config,
              "manifests": {"train": "training", "val": "validation"}}
    training.validate_resume(record, record, checkpoint, receipt)
    with pytest.raises(ValueError, match="checkpoint"):
        training.validate_resume(record, record, checkpoint, dict(receipt, effective_batch=16))
    with pytest.raises(ValueError, match="provenance"):
        training.validate_resume(record, dict(record, manifests={"train": "different"}), checkpoint, receipt)


def test_optimizer_telemetry_handles_fused_amp_skip(tmp_path):
    trainer = SimpleNamespace(amp=True, epochs=100, epoch=0, train_loader=SimpleNamespace(batch_size=8))
    hook = []
    callbacks = {}
    scales = iter([1024, 1024, 1024, 512])
    trainer.scaler = SimpleNamespace(get_scale=lambda: next(scales))
    trainer.optimizer = SimpleNamespace(register_step_post_hook=hook.append)
    trainer.add_callback = lambda name, func: callbacks.update({name: func})
    trainer.optimizer_step = lambda: hook[0]()
    progress = training.TrainingProgress(tmp_path, 5, controlled_batch=8)
    progress.track_optimizer(trainer)
    progress.epoch_start(trainer)
    trainer.optimizer_step()
    trainer.optimizer_step()
    assert (progress.optimizer_attempts, progress.optimizer_updates, progress.amp_overflow_skips) == (2, 1, 1)
    trainer.train_loader.batch_size = 4
    with pytest.raises(RuntimeError, match="batch resize"):
        callbacks["on_train_batch_start"](trainer)

"""Focused Phase 4.2 checks. No test invokes a native training loop."""

from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ultralytics.cfg import get_cfg
from ultralytics.utils.callbacks import get_default_callbacks

from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.detection_data import load_config_file, read_json, signature
from reclaim_ai import yolo11s_training as training

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config():
    return training.load_model_config(ROOT / "configs/yolo11s.yaml")


def test_installed_architecture(config):
    classes = _read_yaml(ROOT / config["dataset_config"])["taxonomy"]
    canonical = _read_yaml(ROOT / classes)["detection_classes"]
    recorded = os.getenv("RECLAIM_YOLO11S_ARCHITECTURE_CHECK")
    report = json.loads(recorded) if recorded else training.inspect_architecture(config, canonical)
    assert {int(k): v for k, v in report["class_mapping"].items()} == canonical
    assert [canonical[i] for i in range(13)] == [
        "Resistor", "Capacitor", "Electrolytic Capacitor", "IC", "Inductor", "Diode", "LED",
        "Transistor", "Oscillator", "Connector", "Switch/Button", "Other", "Marker",
    ]
    assert report["parameters"] == 9_432_823
    assert report["strides"] == [8, 16, 32] and report["detection_sources"] == [16, 19, 22]
    assert report["head"] == "Detect" and report["raw_channels_per_location"] == 77
    assert report["module_counts"]["C3k2"] == 8
    assert report["module_counts"]["SPPF"] == report["module_counts"]["C2PSA"] == 1
    assert report["forward"]["finite"] and report["forward"]["output_shape"] == [1, 17, 336]


@pytest.mark.parametrize("section,key,value", [
    ("production", "optimizer", "auto"), ("production", "amp", "true"),
    ("production", "lr0", float("nan")), ("production", "nbs", 0),
    ("production", "batch", 4), ("production", "close_mosaic", 101),
    ("synthetic", "imgsz", 129), ("synthetic", "workers", -1),
    ("synthetic", "close_mosaic", 1),
])
def test_config_rejects_invalid_or_unselected_parameters(config, section, key, value):
    invalid = deepcopy(config)
    invalid[section]["options"][key] = value
    with pytest.raises(ValueError):
        training.validate_model_config(invalid)


def test_options_for_native_api(config, monkeypatch):
    opts = training.training_options(config, "synthetic", device="cpu")
    assert opts["split"] == "val" and not opts["augment"] and not opts["augmentations"]
    assert opts["workers"] == 0 and opts["mosaic"] == 0 and opts["amp"] is False
    get_cfg(overrides={**opts, "save_dir": "local", "resume": "local/last.pt"})
    with pytest.raises(ValueError, match="CPU"):
        training.training_options(config, "synthetic", device="cpu", workers=2)
    with pytest.raises(ValueError, match="selected"):
        training.training_options(config, "production", device="cpu")
    monkeypatch.setattr(training, "resolve_device", lambda device: torch.device("cuda:0"))
    production = training.training_options(config, "production")
    assert (production["imgsz"], production["batch"], production["workers"], production["device"]) == (640, 16, 2, "0")
    assert production["amp"] and production["mosaic"] == .25 and production["close_mosaic"] == 10


def test_real_gate_stops_before_inventory_or_run_creation(config, tmp_path, monkeypatch):
    project = load_config()
    dataset = load_config_file(ROOT / config["dataset_config"], project)
    state = training.real_preflight(dataset)
    assert state["authorization"] == "CONDITIONAL"
    assert state["dataset_technical"] == "READY" and state["production_training"] == "BLOCKED"
    monkeypatch.setattr(training, "load_inventory",
                        lambda *a, **k: pytest.fail("Real data was inspected by the training runner"))
    with pytest.raises(PermissionError, match="authorization"):
        training.run_training(SimpleNamespace(checkpoints_dir=tmp_path), dataset, config,
                              run_name="blocked", scope="production")
    assert not list(tmp_path.iterdir())
    with pytest.raises(PermissionError, match="technical"):
        training.require_real_preflight(dict(state, academic_use_policy={"status": "APPROVED"}))


def test_synthetic_scope_prepares_only_fixtures_before_stubbed_trainer(config, tmp_path, monkeypatch):
    from ultralytics.models.yolo import detect
    project = SimpleNamespace(project_root=ROOT, workspace_root=tmp_path, checkpoints_dir=tmp_path / "runs")
    dataset = load_config_file(ROOT / config["dataset_config"], project)
    monkeypatch.setattr(training, "real_preflight",
                        lambda *a: pytest.fail("Synthetic mode consulted real-data readiness"))
    calls = []

    class StopBeforeTraining:
        def __init__(self, *, overrides):
            calls.append(overrides)
            self.save_dir = Path(overrides["project"]) / overrides["name"]
            self.callbacks = get_default_callbacks()

        def add_callback(self, event, callback):
            self.callbacks[event].append(callback)

        def train(self):
            raise RuntimeError("stop before native training")

    monkeypatch.setattr(detect, "DetectionTrainer", StopBeforeTraining)
    with pytest.raises(RuntimeError, match="stop before native training"):
        training.run_training(project, dataset, config, run_name="smoke", scope="synthetic", device="cpu")
    args, = calls
    assert not args["pretrained"] and Path(args["model"]).name == "yolo11s.yaml" and args["split"] == "val"
    assert Path(args["model"]).with_name("yolo11.yaml").is_file()
    receipt = read_json(project.checkpoints_dir / "yolo11s/smoke/run_config.json")
    assert receipt["scope"] == "synthetic" and receipt["snapshot"] == "synthetic_yolo11s_v1"
    inventory = read_json(Path(args["data"]).with_name("inventory.json"))
    assert {row["dataset_id"] for row in inventory["samples"]} == {"synthetic_yolo11s"}
    assert len(inventory["samples"]) == 9
    with pytest.raises(ValueError, match="already exists"):
        training.run_training(project, dataset, config, run_name="smoke", scope="synthetic")
    with pytest.raises(ValueError, match="cannot load weights"):
        training.run_training(project, dataset, config, run_name="weights", scope="synthetic",
                              device="cpu", weights=tmp_path / "real.pt")


def test_checkpoint_fitness_and_resume(tmp_path):
    assert training.selection_contract()["fitness_weights_p_r_map50_map50_95"] == [0, 0, 0, 1]
    assert training.checkpoint_improved(None, .1)
    assert training.checkpoint_improved(.2, .2)
    assert not training.checkpoint_improved(.2, .19)
    path = tmp_path / "last.pt"
    path.write_bytes(b"test fixture, never deserialized")
    expected = {"options": {"epochs": 4, "batch": 2}, "manifests": {"train": "digest"}}
    receipt = {"last": signature(path), "epoch": 2, "selection_metric": training.METRIC, "effective_batch": 2}
    training.validate_resume(expected, expected, path, receipt)
    with pytest.raises(ValueError, match="manifests"):
        training.validate_resume(dict(expected, manifests={}), expected, path, receipt)
    with pytest.raises(ValueError, match="checkpoint"):
        training.validate_resume(expected, expected, path, dict(receipt, effective_batch=1))
    path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="checkpoint"):
        training.validate_resume(expected, expected, path, receipt)


def test_progress_callbacks_with_synthetic_events(tmp_path):
    class Loader:
        batch_size = 2
        dataset = range(5)

        def __len__(self):
            return 3

    captured, now = [], [0.0]
    callback = training.TrainingProgress(
        tmp_path, 10, elapsed_clock=lambda: now[0],
        printer=lambda message, *, flush: captured.append((message, flush)))
    trainer = SimpleNamespace(start_epoch=0, epochs=2, epoch=0, device=torch.device("cpu"),
                              train_loader=Loader(), batch_size=2, loss_items=(.1, .2, .3), tloss=(.1, .2, .3),
                              optimizer=SimpleNamespace(param_groups=[{"lr": .001}]),
                              lr={"lr/pg0": .001}, last=tmp_path / "last.pt", fitness=.4,
                              metrics=dict(zip(training.VAL_METRICS.values(), (.7, .6, .8, .4))),
                              callbacks=get_default_callbacks())
    trainer.add_callback = lambda event, handler: trainer.callbacks[event].append(handler)
    trainer.last.write_bytes(b"stub")
    callback.attach(trainer)
    for method in (callback.start, callback.epoch_start):
        method(trainer)
    for i in range(3):
        now[0] = i + 1
        callback.batch_end(trainer)
    callback.train_epoch_end(trainer)
    now[0] += 1
    callback.checkpoint(trainer)
    callback.epoch_end(trainer)
    trainer.epoch += 1
    callback.epoch_end(trainer)  # native final-evaluation repeat is suppressed
    trainer.epoch -= 1
    callback.end(trainer)
    records = [json.loads(line) for line in (tmp_path / "progress.jsonl").read_text().splitlines()]
    assert [r["event"] for r in records] == ["training_started", "epoch_completed", "training_completed"]
    assert records[1]["images"] == 5 and records[1]["validation"]["map50_95"] == .4
    assert records[1]["train_loss"]["dfl_loss"] == .3 and records[1]["eta_seconds"] == 4
    assert all(flush for _, flush in captured)
    assert sum(" batch " in message for message, _ in captured) == 2
    trainer.fitness = .5
    with pytest.raises(RuntimeError, match="fitness"):
        callback.checkpoint(trainer)


def test_adaptive_benchmark_configuration(config):
    benchmark = _read_yaml(ROOT / "configs/yolo11s_benchmark.yaml")
    result = training.validate_benchmark(config, benchmark)
    assert result["resolutions"] == [640, 960, 1280] and result["batches"] == [2, 4, 8, 16]
    assert result["workers"] == [0, 2, 4, 8] and result["fixture"]["scope"] == "synthetic_only"
    invalid = deepcopy(benchmark)
    invalid["strategy"]["batch_sweep_workers"] = 7
    with pytest.raises(ValueError, match="sweep"):
        training.validate_benchmark(config, invalid)

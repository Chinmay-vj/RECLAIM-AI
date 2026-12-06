"""Focused tests for Phase 4.3 measurements and production isolation."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.detection_data import load_config_file, read_json, signature
from reclaim_ai.yolo11s_benchmark import estimate_training, recommend, review_amp_trial, safe_result
from reclaim_ai.yolo11s_training import (METRIC, load_model_config, require_real_preflight,
                                        validate_benchmark, validate_resume)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/phase_4_3"


def test_safety_requires_total_device_headroom_and_two_real_updates():
    row = {"status": "completed", "measurement_optimizer_updates": 2, "measurement_amp_overflow_skips": 0,
           "conservative_gpu_headroom_fraction": .16, "amp_initial_scale": 1024, "amp_final_scale": 1024,
           "peak_allocated_bytes": 1}
    assert safe_result(row, .15)
    for change in ({"conservative_gpu_headroom_fraction": .149},
                   {"conservative_gpu_headroom_fraction": None}, {"measurement_optimizer_updates": 1},
                   {"measurement_amp_overflow_skips": 1}, {"amp_final_scale": 512}, {"status": "oom"}):
        assert not safe_result(dict(row, **change), .15)


def test_fused_step_hooks_corrected_on_scaler_backoff():
    raw = {"status": "completed", "optimizer_updates": 2, "optimizer_attempts": 2, "amp_overflow_skips": 0,
           "measurement_optimizer_updates": 2, "measurement_amp_overflow_skips": 0, "nominal_accumulation": 32,
           "amp_initial_scale": 1024, "amp_final_scale": 512, "conservative_gpu_headroom_fraction": .60}
    reviewed = review_amp_trial(raw, .15)
    assert reviewed["unadjusted_post_step_hooks"] == 2
    assert reviewed["optimizer_updates"] == reviewed["measurement_optimizer_updates"] == 1
    assert reviewed["amp_overflow_skips"] == reviewed["measurement_amp_overflow_skips"] == 1
    assert not reviewed["safe"] and review_amp_trial(reviewed, .15) == reviewed


def test_time_estimates_use_validation_and_charge_initialization_once():
    candidate = {"train_images_per_second": 100, "validation_images_per_second": 50, "first_batch_seconds": 10}
    result = estimate_training(candidate, 2, 2283, 496)
    rows = result["durations"]
    assert [r["epochs"] for r in rows] == [1, 25, 50, 100]
    per_epoch = 2283 / 100 + 496 / 50 + 2
    for row in rows:
        assert row["synthetic_baseline_seconds"] == pytest.approx(10 + row["epochs"] * per_epoch)
        assert row["planning_high_seconds"] > row["planning_low_seconds"] > row["synthetic_baseline_seconds"]


def test_smoke_progress_and_resume_incompatibility(tmp_path):
    a = read_json(REPORTS / "smoke_training.json")
    b = read_json(REPORTS / "resume_validation.json")
    assert a["optimizer_updates"] > 0 and b["optimizer_updates"] > 0
    assert a["finite_gradients_on_successful_steps"] and b["finite_model_output"]
    assert a["last_epoch_zero_based"] == 0 and b["start_epoch_zero_based"] == 1
    assert b["optimizer_state_entries_at_start"] > 0
    run = Path(b["last"]).parent.parent
    events = [json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()]
    epochs = [event for event in events if event["event"] == "epoch_completed"]
    assert [event["epoch"] for event in epochs] == [1, 2]
    for event in epochs:
        assert set(event["validation"]) == {"precision", "recall", "map50", "map50_95"}
        assert set(event["train_loss"]) == {"box_loss", "cls_loss", "dfl_loss"}
        assert event["cuda"]["reserved_mib"] >= event["cuda"]["allocated_mib"] > 0
    assert events[-1]["event"] == "training_completed"
    recorded = read_json(run / "run_config.json")
    simulated = tmp_path / "last.pt"
    simulated.write_bytes(b"fake native checkpoint; never loaded")
    receipt = {"selection_metric": METRIC, "last": signature(simulated), "effective_batch": 2, "epoch": 1}
    validate_resume(recorded, recorded, simulated, receipt)
    with pytest.raises(ValueError, match="manifests"):
        validate_resume(recorded, dict(recorded, manifests={"train": "different"}), simulated, receipt)
    with pytest.raises(ValueError, match="checkpoint"):
        validate_resume(recorded, recorded, simulated, dict(receipt, effective_batch=1))


def test_configuration_and_production_authorization_remain_closed():
    project = load_config()
    config = load_model_config(ROOT / "configs/yolo11s.yaml")
    plan = validate_benchmark(config, _read_yaml(ROOT / "configs/yolo11s_benchmark.yaml"))
    assert plan["execution"]["measurement_optimizer_cycles"] >= 2
    dataset = load_config_file(ROOT / config["dataset_config"], project)
    assert dataset.settings["authorization_scope"] == "internal_academic_detection"
    observed = read_json(REPORTS / "benchmark_results.json")["authorization_baseline"]
    with pytest.raises(PermissionError, match="authorization"):
        require_real_preflight(observed)


def test_benchmark_receipt_integrity_and_isolation():
    report = read_json(REPORTS / "benchmark_results.json")
    fixture = report["fixture"]["splits"]
    assert fixture["train"]["images"] == 160 and fixture["val"]["images"] == 24
    assert 30 <= fixture["train"]["mean_boxes"] <= 35.5 and fixture["train"]["empty"] > 0
    assert len(report["fixture"]["dimensions"]) >= 4
    inventory = read_json(Path(report["staged"]["inventory"]))
    assert {row["dataset_id"] for row in inventory["samples"]} == {"synthetic_yolo11s"}
    with (REPORTS / "benchmark_results.csv").open(newline="", encoding="utf-8") as stream:
        csv_trials = list(csv.DictReader(stream))
    trials = report["trials"]
    assert len(trials) == len(csv_trials) < 3 * 4 * 4
    assert all(safe_result(r, .15) == r["safe"] for r in trials)
    assert [r["trial"] for r in trials] == [int(r["trial"]) for r in csv_trials]
    selected = recommend(trials, [640, 960, 1280])
    assert selected["provisional"]["repeat_confirmed"]
    assert selected["provisional"]["validation_images_per_second"] > 0

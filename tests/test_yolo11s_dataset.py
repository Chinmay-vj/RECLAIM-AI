"""Focused tests for frozen-manifest detection preparation."""

from collections import namedtuple
from copy import deepcopy
import csv
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from reclaim_ai.detection_boxes import Box, ResizeMapping, validate_labels
from reclaim_ai.detection_data import (cache_budget, cache_identity, load_config_file,
                                       load_inventory, read_json, stage_dataset)
from reclaim_ai.detection_fixtures import create_synthetic

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolo11s_dataset.yaml"


@pytest.fixture
def base(tmp_path):
    return load_config_file(CONFIG, SimpleNamespace(project_root=ROOT, workspace_root=tmp_path))


@pytest.fixture
def fixture(base, tmp_path):
    return create_synthetic(base, tmp_path / "fixture")


def rewrite(config, split, change):
    path = config.project_root / config.settings["manifests"][split]
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(change(rows))


def test_real_configuration_and_gate(base):
    assert list(base.classes.values()) == [
        "Resistor", "Capacitor", "Electrolytic Capacitor", "IC", "Inductor", "Diode",
        "LED", "Transistor", "Oscillator", "Connector", "Switch/Button", "Other", "Marker",
    ]
    from reclaim_ai.detection_data import Inventory
    with pytest.raises(PermissionError, match="authorization"):
        stage_dataset(base, Inventory((), {}, {}, "CONDITIONAL"))
    assert not base.cache.exists()


@pytest.mark.parametrize("line", [
    "13 .5 .5 .2 .3", "1.0 .5 .5 .2 .3", "0 .5 .5 .2",
    "0 .5 .5 -.1 .1", "0 .5 .5 .1 0", "0 nan .5 .2 .3", "0 .5 .5 inf .1",
    "0 .05 .5 .2 .3", "0 1.2 .5 .2 .3", "0 .5 .5 1e-100 .1",
    "0 .5 .5 .2 .3\n0 .50 .5 .2 .3",
])
def test_invalid_annotation(line, base):
    with pytest.raises(ValueError, match="Line"):
        validate_labels(line.encode(), base.classes)


def test_labels_empty_multiple_and_small(base):
    assert validate_labels(b"", base.classes, allow_empty=True) == []
    with pytest.raises(ValueError, match="Empty"):
        validate_labels(b"", base.classes)
    source = b"0 .5 .5 .000001 .000001\n12 .5 .5 1 1\n"
    assert validate_labels(source, base.classes) == [0, 12]


@pytest.mark.parametrize("letterbox,expected", [
    (False, Box(64, 64, 192, 192)),
    (True, Box(64, 96, 192, 160)),
])
def test_geometry_round_trip(letterbox, expected):
    original = Box(25, 12.5, 75, 37.5)
    size = (100, 50)
    mapping = ResizeMapping.between(size, (256, 256), letterbox=letterbox)
    assert mapping.forward(original) == expected
    assert mapping.reverse(expected) == original
    assert original.normalized(size) == (.5, .5, .5, .5)
    assert Box.from_normalized(original.normalized(size), size) == original
    assert Box(2, 10, 3, 17).flip_horizontal(100) == Box(97, 10, 98, 17)
    tiny = Box(2, 7, 2.001, 7.002)
    out = mapping.reverse(mapping.forward(tiny))
    assert (out.left, out.top, out.right, out.bottom) == pytest.approx((2, 7, 2.001, 7.002))


@pytest.mark.parametrize("name", ["images/train/fixture_train_0.png", "labels/train/fixture_train_0.txt"])
def test_missing_input(fixture, name):
    (fixture.project_root / name).unlink()
    with pytest.raises(ValueError, match="Missing detection input"):
        load_inventory(fixture, fixture=True)


@pytest.mark.parametrize("field", ["source_group_id", "image_sha256", "physical_board_group_id"])
def test_cross_split_contamination(fixture, field):
    initial = load_inventory(fixture, fixture=True).samples[0].row

    def contaminate(rows):
        rows[0][field] = initial[field]
        return rows

    rewrite(fixture, "val", contaminate)
    with pytest.raises(ValueError, match="Cross-split"):
        load_inventory(fixture, fixture=True)


def test_duplicate_and_schema(fixture):
    settings = deepcopy(fixture.settings)
    settings["expected"]["train"]["images"] += 1
    rewrite(fixture, "train", lambda rows: rows + [rows[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        load_inventory(replace(fixture, settings=settings), fixture=True)
    path = fixture.project_root / fixture.settings["manifests"]["train"]
    path.write_text(path.read_text().replace("annotation_sha256", "broken_header"))
    with pytest.raises(ValueError, match="header"):
        load_inventory(fixture, fixture=True)


def test_stage_reuse_restore_and_invalidate(fixture):
    initial = load_inventory(fixture, fixture=True)
    cold = stage_dataset(fixture, initial)
    assert cold["misses"] == 18 and cold["box_counts"] == {"train": 13, "val": 13, "test": 13}
    spec = yaml.safe_load(Path(cold["yaml"]).read_text())
    assert spec["names"] == fixture.classes and spec["nc"] == 13
    receipt = read_json(Path(cold["inventory"]))
    for sample, row in zip(initial.samples, receipt["samples"], strict=True):
        assert row["sample_id"] == sample.row["sample_id"]
        assert (Path(spec["path"]) / row["cached_label"]).read_bytes() == sample.label.read_bytes()
    warm = stage_dataset(fixture, initial)
    assert warm["hits"] == 18 and warm["misses"] == 0

    # Simulate termination after the copies but before publication of their receipt.
    Path(cold["inventory"]).unlink()
    recovered = stage_dataset(fixture, initial)
    assert recovered["recovered"] == 18 and recovered["misses"] == 0
    damaged = Path(spec["path"]) / receipt["samples"][0]["cached_label"]
    damaged.write_bytes(b"broken")
    repaired = stage_dataset(fixture, initial)
    assert repaired["misses"] == 1 and repaired["hits"] == 17

    def update(rows):
        label = fixture.project_root / rows[0]["derived_annotation_path"]
        label.write_bytes(label.read_bytes().replace(b".0125", b".013", 1))
        rows[0]["annotation_sha256"] = sha256(label.read_bytes()).hexdigest()
        return rows

    rewrite(fixture, "train", update)
    changed = load_inventory(fixture, fixture=True)
    fresh = stage_dataset(fixture, changed)
    assert fresh["cache_key"] != cold["cache_key"] and fresh["misses"] == 18
    settings = deepcopy(fixture.settings)
    settings["annotation"]["version"] = "synthetic_yolo_xywh_v2"
    assert cache_identity(replace(fixture, settings=settings), changed) != fresh["cache_key"]


def test_budget_rejects_limit_and_low_free_space(fixture, monkeypatch):
    inventory = load_inventory(fixture, fixture=True)
    settings = deepcopy(fixture.settings)
    settings["cache"]["maximum_bytes"] = 1
    limited = replace(fixture, settings=settings)
    assert not cache_budget(limited, inventory)["within_budget"]
    with pytest.raises(ValueError, match="Insufficient SSD"):
        stage_dataset(limited, inventory)
    usage = namedtuple("DiskUsage", "total used free")
    monkeypatch.setattr("reclaim_ai.detection_data.shutil.disk_usage", lambda path: usage(1000, 999, 1))
    assert not cache_budget(fixture, inventory)["within_available_space"]
    with pytest.raises(ValueError, match="Insufficient SSD"):
        stage_dataset(fixture, inventory)
    assert not list(fixture.cache.rglob("*.png"))


def test_ultralytics_label_pairing_and_small_boxes(fixture, monkeypatch):
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(fixture.workspace / "ultralytics_settings"))
    pytest.importorskip("ultralytics")
    from ultralytics.data.utils import img2label_paths, verify_image_label
    inventory = load_inventory(fixture, fixture=True)
    result = stage_dataset(fixture, inventory)
    directory = Path(result["yaml"]).parent
    receipt = read_json(Path(result["inventory"]))
    observed = 0
    for row in receipt["samples"]:
        image = directory / row["cached_image"]
        label = Path(img2label_paths([str(image)])[0])
        assert label == directory / row["cached_label"]
        _, boxes, _, _, _, missing, found, empty, corrupt, message = verify_image_label(
            (str(image), str(label), "", False, 13, 0, 0, False))
        assert missing == corrupt == 0 and found == 1 and not message
        assert bool(empty) == (not row["detection_class_ids"])
        if len(boxes):
            assert float(boxes[:, 3].min()) == pytest.approx(.0125)
        observed += len(boxes)
    assert observed == 39

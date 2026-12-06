"""Focused calibration checks with synthetic metadata and saved receipts."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from reclaim_ai.yolo11s_calibration import GRID, bootstrap, joined_groups, partition, threshold_counts

ROOT = Path(__file__).resolve().parents[1] / "reports/phase_4_5_1"


def test_threshold_histogram_counts_equal_scores_and_grid_edges():
    labels = np.array([0, 1, 1, 0, 1])
    scores = np.array([.05, .25, .25, .90, .049])
    expected = np.array([np.bincount(labels[scores >= limit], minlength=2) for limit in GRID])
    np.testing.assert_array_equal(threshold_counts(labels, scores, 2), expected)


def test_cluster_links_are_transitive_and_split_is_reproducible():
    rows = [{"source_group_id": "a"}, {"source_group_id": "a", "physical_board_group_id": "b"},
            {"physical_board_group_id": "b"}, {"source_group_id": "c"},
            {"source_group_id": "d"}, {"source_group_id": "e"}]
    groups = joined_groups(rows)
    assert list(groups[:3]) == [0, 0, 0]
    counts = np.ones((len(rows), 2), dtype=int)
    first = partition(groups, counts)
    np.testing.assert_array_equal(first, partition(groups, counts))
    assert not set(groups[first]) & set(groups[~first])


def test_bootstrap_pairs_identical_contributions():
    rows = np.array([[1, 4, 4, 3, 0, 0, 0, 0, 4, 3], [1, 1, 3, 1, 2, 4, 2, 2, 1, 1]])
    results = bootstrap({"a": rows, "b": rows.copy()}, np.array([0, 1]))
    np.testing.assert_array_equal(results["a"]["counting_mae"], results["b"]["counting_mae"])


def test_receipts_cover_the_frozen_validation_sets_and_all_thresholds():
    split = json.loads((ROOT / "calibration_split.json").read_text())
    a, b = (split[k] for k in ("calibration", "assessment"))
    assert a["tiles"] + b["tiles"] == 496
    assert not {row["cluster"] for row in a["samples"]} & {row["cluster"] for row in b["samples"]}
    assert sum(a["boxes_by_class"].values()) + sum(b["boxes_by_class"].values()) == 17445
    assert min(a["boxes_by_class"].values()) > 0 and min(b["boxes_by_class"].values()) > 0
    with (ROOT / "threshold_sweep.csv").open(newline="") as stream:
        sweep = list(csv.DictReader(stream))
    np.testing.assert_allclose([float(row["threshold"]) for row in sweep], GRID)
    assert {row["subset"] for row in sweep} == {"calibration"}
    selection = json.loads((ROOT / "selected_thresholds.json").read_text())
    cap = selection["prediction_capture"]
    assert cap["highest_cap_hit_minimum_score"] < GRID[0]
    for plot in (ROOT / "figures").glob("*.png"):
        with Image.open(plot) as image:
            image.verify()

"""Focused tests for the bounded component OCR candidate pipeline."""

import numpy as np
from PIL import Image
import pytest

from reclaim_ai.ocr_preprocessing import (
    Geometry, load_config, mapped_regions, recognize_crop, resize_crop, rgb_array, source_offset, variant,
)


@pytest.fixture
def config():
    return load_config()


def region(text="LM358", confidence=.98):
    return {"text": text, "confidence": confidence,
            "polygon_xy_pixels": [[0, 0], [4, 0], [4, 2], [0, 2]]}


@pytest.mark.parametrize("bad", [
    np.empty((0, 2, 3), dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8),
    np.zeros((2, 2, 3), dtype=float), Image.new("L", (2, 2)), b"bad",
])
def test_image_validation(bad, config):
    with pytest.raises(ValueError):
        rgb_array(bad, config)


def test_resize_and_image_resource_limits(config):
    image = np.zeros((24, 42, 3), dtype=np.uint8)
    assert resize_crop(image, config).shape == (72, 126, 3)
    limited = dict(config, max_dimension=72, max_pixels=3600)
    scaled = resize_crop(image, limited)
    h, w = scaled.shape[:2]
    assert max(h, w) <= 72 and h * w <= 3600
    assert abs(w / h - 42 / 24) < .06
    with pytest.raises(ValueError, match="resource"):
        rgb_array(Image.new("RGB", (73, 2)), limited)
    with pytest.raises(ValueError, match="resource"):
        rgb_array(Image.new("RGB", (65, 65)), limited)


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_exact_rotations_and_inverse_polygon_mapping(angle):
    # Each RGB pixel encodes its source XY, so every rotated corner can be checked independently.
    yy, xx = np.indices((3, 6))
    image = np.stack((xx, yy, xx + yy), axis=2).astype(np.uint8)
    candidate = variant((6, 3), image, "original", angle)
    h, w = candidate.image.shape[:2]
    polygon = [[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]
    expected = [candidate.image[y, x, :2].tolist() for x, y in polygon]
    assert candidate.geometry.inverse(polygon).tolist() == expected
    expected_first = {0: [0, 0], 90: [5, 0], 180: [5, 2], 270: [0, 2]}
    assert expected[0] == expected_first[angle]


def test_rescaled_polygon_clipping_and_source_offset():
    geometry = Geometry((6, 3), (12, 9), 90)
    detection = region()
    detection["polygon_xy_pixels"] = [[1., 10.5], [1., 2.5], [7., 2.5], [7., 10.5]]
    expected = [[0, 0], [4, 0], [4, 2], [0, 2]]
    assert np.allclose(geometry.inverse(detection["polygon_xy_pixels"]), expected)
    offset = source_offset((6, 3), {"crop_xyxy_pixels": [7, 10, 13, 13]}, (20, 13))
    result = mapped_regions([detection], geometry, offset)[0]
    assert np.allclose(result["polygon_source_xy_pixels"], np.asarray(expected) + [7, 10])
    assert "polygon_source_xy_pixels" not in mapped_regions([detection], geometry)[0]
    with pytest.raises(ValueError, match="outside"):
        source_offset((6, 3), {"crop_xyxy_pixels": [7, 10, 13, 13]}, (12, 13))
    with pytest.raises(ValueError, match="contract"):
        source_offset((6, 3), {"crop_xyxy_pixels": [7, 10, 14, 13]}, None)
    assert Geometry((6, 3), (6, 3), 0).inverse([[-3, 8], [22, -3]]).tolist() == [[0, 2], [5, 0]]


def test_deduplication_and_empty_output(config):
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    result = recognize_crop(image, lambda _: [], config, mode="rotation")
    assert result["candidate_count"] == result["ocr_calls"] == 1
    assert len(result["deduplicated"]) == 3
    assert result["selected"] is None and result["alternatives"] == [] and not result["ambiguous"]


def test_budget_determinism_and_original_immutability(config):
    rng = np.random.default_rng(19)
    image = rng.integers(0, 255, (25, 40, 3), dtype=np.uint8)
    original = image.copy()
    config["max_candidates"] = 4
    first = recognize_crop(image, lambda _: [region()], config)
    second = recognize_crop(image, lambda _: [region()], config)
    expected = [f"original:{angle}" for angle in (0, 90, 180, 270)]
    assert [row["candidate_id"] for row in first["candidates"]] == expected
    assert [row["candidate_id"] for row in second["candidates"]] == expected
    assert np.array_equal(image, original)


def test_ambiguous_candidates_preserve_text_and_selection(config):
    image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    results = iter([[region(" 1N4148 ", .95)], [region("1N4I48", .97)], [], []])
    output = recognize_crop(image, lambda _: next(results), config, mode="rotation")
    assert output["ambiguous"]
    assert output["selected"]["text"] == "1N4I48"
    assert output["alternatives"] == ["original:0"]
    assert output["candidates"][0]["regions"][0]["text"] == " 1N4148 "


def test_optional_early_exit_and_exhaustive_fallback(config):
    image = np.random.default_rng(41).integers(0, 255, (20, 33, 3), dtype=np.uint8)
    config["selection"]["adaptive_early_exit"] = True
    result = recognize_crop(image, lambda _: [region(confidence=.995)], config, mode="adaptive_early_exit")
    assert result["early_exit"] and result["ocr_calls"] < 4
    result = recognize_crop(image, lambda _: [region(confidence=.8)], config, mode="adaptive_early_exit")
    assert not result["early_exit"]
    assert {r["rotation_ccw"] for r in result["candidates"]} == {0, 90, 180, 270}

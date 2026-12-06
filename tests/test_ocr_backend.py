"""Focused checks for the Phase 5.1 OCR crop adapter."""

from hashlib import sha256

import numpy as np
from PIL import Image
import pytest

from reclaim_ai.ocr_backend import MODEL_FILES, image_to_bgr, model_directory, text_regions


def test_rgb_conversion_and_local_image_path(tmp_path):
    image = Image.new("RGB", (2, 1), (23, 41, 108))
    path = tmp_path / "crop.png"
    image.save(path)
    for source in (image, path, np.asarray(image)):
        actual = image_to_bgr(source)
        assert actual.flags.c_contiguous
        assert actual.tolist() == [[[108, 41, 23], [108, 41, 23]]]


def test_invalid_images(tmp_path):
    blank = tmp_path / "broken.png"
    blank.write_bytes(b"wrong")
    for bad in (blank, tmp_path / "image.txt", np.empty((0, 2, 3), dtype=np.uint8), b"bad"):
        with pytest.raises(ValueError):
            image_to_bgr(bad)


def test_recognition_preserves_text_confidence_and_polygon():
    polygon = [[1, 2], [3, 2], [3, 5], [1, 5]]
    result = {"rec_texts": [" 100uF "], "rec_scores": [.8], "rec_polys": [polygon]}
    assert text_regions(result) == [{"text": " 100uF ", "confidence": .8,
                                     "polygon_xy_pixels": polygon}]
    assert text_regions({key: [] for key in result}) == []
    result["rec_scores"][0] = float("nan")
    with pytest.raises(RuntimeError):
        text_regions(result)


def test_local_model_integrity_rejects_modified_bytes(tmp_path):
    name = "ocr-test"
    local = tmp_path / name
    local.mkdir()
    payload = b"verified"
    files = {file: {"bytes": len(payload), "sha256": sha256(payload).hexdigest()} for file in MODEL_FILES}
    for file in files:
        (local / file).write_bytes(payload)
    inventory = {"models": {name: {"identifier": name, "files": files}}}
    assert model_directory(tmp_path, name, inventory) == str(local)
    (local / "inference.pdiparams").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        model_directory(tmp_path, name, inventory)

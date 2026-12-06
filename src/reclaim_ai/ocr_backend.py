"""Load a local PaddleOCR detector and English recognizer for component crops."""

from hashlib import file_digest
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/paddleocr.yaml"
INVENTORY = ROOT / "reports/phase_5_1/model_inventory.json"
MODEL_FILES = {"inference.json", "inference.pdiparams", "inference.yml"}
FORMATS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def image_to_bgr(image):
    """Decode a file, PIL image or uint8 RGB array into PaddleOCR's BGR format."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if path.suffix.lower() not in FORMATS:
            raise ValueError(f"Unsupported image format: {path.suffix}")
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Unable to decode image {path}") from exc
    if isinstance(image, Image.Image):
        image = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Expected an image path, PIL image or uint8 RGB array")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("Expected an RGB image with positive dimensions")
    return np.ascontiguousarray(image[:, :, ::-1])


def model_directory(cache, name, inventory):
    model = inventory["models"][name]
    directory = cache / name
    if model["identifier"] != name or set(model["files"]) != MODEL_FILES:
        raise ValueError(f"Incomplete verified model inventory for {name}")
    for filename, metadata in model["files"].items():
        path = directory / filename
        if not path.is_file() or path.stat().st_size != metadata["bytes"]:
            raise ValueError(f"Missing or incorrect size for local OCR file {path}")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
                raise ValueError(f"Local OCR checksum mismatch for {path}")
    return str(directory)


def text_regions(result):
    """Preserve PaddleOCR text and recognition scores with crop-local XY polygons."""
    regions = []
    for raw_text, raw_score, polygon in zip(
        result["rec_texts"], result["rec_scores"], result["rec_polys"], strict=True
    ):
        confidence = float(raw_score)
        points = np.asarray(polygon, dtype=float)
        if (not 0 <= confidence <= 1 or not math.isfinite(confidence) or points.shape != (4, 2)
                or not np.isfinite(points).all()):
            raise RuntimeError("PaddleOCR returned invalid recognition geometry or confidence")
        regions.append({"text": raw_text, "confidence": confidence, "polygon_xy_pixels": points.tolist()})
    return regions


class ComponentOCR:
    """Keep one verified pipeline in memory for repeated crop recognition."""

    def __init__(self, *, config_path=CONFIG, inventory_path=INVENTORY, device=None):
        self.config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.device = device or self.config["device"]
        if self.device not in ("cpu", "gpu:0") or self.config["precision"] != "fp32":
            raise ValueError("Use cpu or gpu:0 with FP32")
        detection = self.config["detection"]
        recognition = self.config["recognition"]
        cache = Path(self.config["model_cache"])
        inventory = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
        det_path = model_directory(cache, detection["model_name"], inventory)
        rec_path = model_directory(cache, recognition["model_name"], inventory)
        orientation = self.config["orientation"]
        if any(orientation.values()):
            raise ValueError("The Phase 5.1 local bundle has no auxiliary orientation or unwarping models")
        # Paths and fingerprints were checked above. Suppress a host connectivity probe,
        # which PaddleX otherwise performs even when every model is local.
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "1"
        import paddle
        from paddleocr import PaddleOCR

        if self.device == "gpu:0" and (not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1):
            raise RuntimeError("Paddle CUDA device 0 is unavailable")
        self.pipeline = PaddleOCR(
            text_detection_model_name=detection["model_name"], text_detection_model_dir=det_path,
            text_recognition_model_name=recognition["model_name"], text_recognition_model_dir=rec_path,
            text_det_limit_side_len=detection["limit_side_len"], text_det_limit_type=detection["limit_type"],
            text_recognition_batch_size=recognition["batch_size"], device=self.device,
            precision=self.config["precision"], **orientation, **self.config["runtime"],
        )

    def predict(self, image):
        results = self.pipeline.predict(image_to_bgr(image))
        return [region for result in results for region in text_regions(result)]

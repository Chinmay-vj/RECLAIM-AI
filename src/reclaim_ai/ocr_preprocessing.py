"""Bounded OCR crop variants, provisional selection and inverse geometry."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import yaml

CONFIG = Path(__file__).resolve().parents[2] / "configs/ocr_preprocessing.yaml"
ANGLES = (0, 90, 180, 270)
INTERPOLATIONS = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


def load_config(path=CONFIG):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("minimum_width", "minimum_height", "max_dimension", "max_pixels",
                "max_candidates", "clahe_grid_size"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    angles = config["rotations_ccw"]
    if not angles or angles[0] != 0 or len(angles) != len(set(angles)) or any(a not in ANGLES for a in angles):
        raise ValueError("Rotations must be unique right angles beginning with zero")
    if config["max_candidates"] < len(angles):
        raise ValueError("Candidate budget must accommodate all configured rotations")
    if config["interpolation"] not in INTERPOLATIONS:
        raise ValueError("Unsupported interpolation")
    if config["selection"]["policy"] not in {"mean_confidence", "minimum_confidence"}:
        raise ValueError("Unsupported OCR candidate scoring policy")
    for value, lower, upper in (
        (config["max_scale"], 1, 8), (config["clahe_clip_limit"], 1, 8),
        (config["sharpen_strength"], 0, .5),
        (config["selection"]["minimum_plausible_confidence"], 0, 1),
        (config["selection"]["early_exit_confidence"], 0, 1),
    ):
        if not isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"Preprocessing setting outside [{lower}, {upper}]")
    return config


def check_dimensions(width, height, config):
    if min(width, height) < 1:
        raise ValueError("Crop dimensions must be positive")
    if max(width, height) > config["max_dimension"] or width * height > config["max_pixels"]:
        raise ValueError("Crop exceeds configured image resource limits")


def rgb_array(image, config):
    if isinstance(image, Image.Image):
        check_dimensions(*image.size, config)
        if image.mode != "RGB":
            raise ValueError("Expected RGB crop")
        return np.asarray(image)
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a uint8 RGB crop")
    check_dimensions(image.shape[1], image.shape[0], config)
    return image


@dataclass(frozen=True)
class Geometry:
    original_size: tuple[int, int]
    resized_size: tuple[int, int]
    angle_ccw: int

    def inverse(self, polygon):
        """Undo rotation and pixel-center resize mapping, then clip to crop pixels."""
        points = np.asarray(polygon, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Polygon must contain finite XY coordinates")
        u, v = points.T
        width, height = self.resized_size
        if self.angle_ccw == 0:
            x, y = u, v
        elif self.angle_ccw == 90:
            x, y = width - 1 - v, u
        elif self.angle_ccw == 180:
            x, y = width - 1 - u, height - 1 - v
        elif self.angle_ccw == 270:
            x, y = v, height - 1 - u
        else:
            raise ValueError("Rotation must be a right angle")
        return np.clip((np.column_stack([x, y]) + .5) * np.divide(self.original_size, self.resized_size) - .5,
                       [0, 0], np.asarray(self.original_size) - 1)


@dataclass(frozen=True)
class Candidate:
    family: str
    image: np.ndarray
    geometry: Geometry
    transformations: tuple[str, ...]

    @property
    def identifier(self):
        return f"{self.family}:{self.geometry.angle_ccw}"

    def fingerprint(self):
        contiguous = np.ascontiguousarray(self.image)
        return contiguous.shape, sha256(memoryview(contiguous)).digest()


def resize_crop(image, config):
    height, width = image.shape[:2]
    desired = max(1, config["minimum_width"] / width, config["minimum_height"] / height)
    scale = min(desired, config["max_scale"], config["max_dimension"] / max(width, height),
                sqrt(config["max_pixels"] / (height * width)))
    # Flooring keeps width * height within the configured cap.
    size = max(width, int(width * scale)), max(height, int(height * scale))
    if not config["adaptive_upscaling"] or size == (width, height):
        return image
    check_dimensions(*size, config)
    return cv2.resize(image, size, interpolation=INTERPOLATIONS[config["interpolation"]])


def enhance(image, config):
    operations = []
    if config["clahe"]:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        grid = config["clahe_grid_size"]
        clahe = cv2.createCLAHE(config["clahe_clip_limit"], (grid, grid))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        operations.append("clahe_luminance")
    if config["grayscale"]:
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        operations.append("grayscale")
    if config["denoise"] and min(image.shape[:2]) >= 3:
        image = cv2.medianBlur(image, 3)
        operations.append("median_3x3")
    strength = config["sharpen_strength"]
    if strength:
        image = cv2.addWeighted(image, 1 + strength, cv2.GaussianBlur(image, (3, 3), 0), -strength, 0)
        operations.append("mild_sharpen")
    return image, tuple(operations)


def variant(original_size, image, family, angle, operations=()):
    geometry = Geometry(original_size, (image.shape[1], image.shape[0]), angle)
    if angle:
        image = np.rot90(image, angle // 90)
        operations = (*operations, f"rotate_ccw_{angle}")
    return Candidate(family, image, geometry, operations)


def source_offset(size, crop, source_size):
    if crop is None or crop.get("crop_xyxy_pixels") is None:
        return None
    x0, y0, x1, y1 = crop["crop_xyxy_pixels"]
    if any(type(edge) is not int for edge in (x0, y0, x1, y1)) or min(x0, y0) < 0 or (x1-x0, y1-y0) != size:
        raise ValueError("Crop offset or dimensions differ from the Phase 4 crop contract")
    if source_size is not None and (x1 > source_size[0] or y1 > source_size[1]):
        raise ValueError("Crop extends outside source image")
    return x0, y0


def mapped_regions(regions, geometry, offset=None):
    output = []
    for region in regions:
        points = geometry.inverse(region["polygon_xy_pixels"])
        result = {**region, "polygon_crop_xy_pixels": points.tolist()}
        if offset is not None:
            result["polygon_source_xy_pixels"] = (points + offset).tolist()
        output.append(result)
    return output


def select(candidates, settings):
    """Rank provisional text hypotheses without transcription or character correction."""
    recognized = [row for row in candidates if row["text"].strip()]
    policy = settings["policy"]
    best = max(recognized, key=lambda row: row[policy], default=None)
    plausible = [row for row in recognized if row[policy] >= settings["minimum_plausible_confidence"]
                 and any(char.isalnum() for char in row["text"])]
    alternatives = [row for row in recognized if row is not best]
    discrepant = {row["text"] for row in plausible}
    return {
        "selected": best,
        "alternatives": [row["candidate_id"] for row in alternatives],
        "ambiguous": len(discrepant) > 1,
        "selection_rationale": (
            f"Highest {policy.replace('_', ' ')} across nonempty candidates, with generation order breaking ties. "
            "Plausible conflicting raw texts remain available for review."
            if best else "All evaluated candidates returned empty text."
        ),
    }


def recognize_crop(image, predict, config, *, mode="adaptive", crop=None, source_size=None):
    """Evaluate candidates with one caller-supplied OCR instance or prediction function."""
    if mode not in {"baseline", "rotation", "adaptive", "adaptive_early_exit"}:
        raise ValueError("Unknown OCR candidate mode")
    started = perf_counter()
    rgb = rgb_array(image, config)
    size = rgb.shape[1], rgb.shape[0]
    offset = source_offset(size, crop, source_size)
    candidates, duplicates, seen = [], [], {}
    ocr_seconds = 0.0

    def evaluate(candidate):
        nonlocal ocr_seconds
        if len(candidates) >= config["max_candidates"]:
            return None
        fingerprint = candidate.fingerprint()
        if fingerprint in seen:
            duplicates.append({"candidate_id": candidate.identifier, "same_pixels_as": seen[fingerprint],
                               "geometry": vars(candidate.geometry)})
            return None
        seen[fingerprint] = candidate.identifier
        start = perf_counter()
        regions = predict(candidate.image)
        elapsed = perf_counter() - start
        ocr_seconds += elapsed
        text = " ".join(row["text"] for row in regions if row["text"].strip())
        scores = [row["confidence"] for row in regions if row["text"].strip()]
        result = {"candidate_id": candidate.identifier, "rotation_ccw": candidate.geometry.angle_ccw,
                  "transformations": candidate.transformations, "geometry": vars(candidate.geometry),
                  "text": text, "mean_confidence": sum(scores) / len(scores) if scores else None,
                  "minimum_confidence": min(scores) if scores else None,
                  "regions": mapped_regions(regions, candidate.geometry, offset), "prediction_seconds": elapsed}
        candidates.append(result)
        return result

    def enhancements(angle):
        enlarged = resize_crop(rgb, config)
        if enlarged is not rgb:
            evaluate(variant(size, enlarged, "upscale", angle, ("upscale",)))
        if len(candidates) < config["max_candidates"]:
            contrasted, operations = enhance(enlarged, config)
            if operations:
                evaluate(variant(size, contrasted, "enhance", angle,
                                 (("upscale",) if enlarged is not rgb else ()) + operations))

    original = evaluate(variant(size, rgb, "original", 0))
    early = False
    can_probe_early = (mode == "adaptive_early_exit" and config["selection"]["adaptive_early_exit"]
                       and config["max_candidates"] >= len(config["rotations_ccw"]) + 2)
    if can_probe_early:
        enhancements(0)
        confidence = config["selection"]["early_exit_confidence"]
        if (len(candidates) > 1 and original["text"] and all(row["text"] == original["text"]
                and row["mean_confidence"] >= confidence for row in candidates)):
            early = True
    if mode != "baseline" and not early:
        for angle in config["rotations_ccw"][1:]:
            evaluate(variant(size, rgb, "original", angle))
        if mode.startswith("adaptive"):
            provisional = select(candidates, config["selection"])["selected"]
            # The best raw orientation gets at most two image enhancements.
            if not can_probe_early:
                enhancements(provisional["rotation_ccw"] if provisional else 0)
    result = select(candidates, config["selection"])
    return {**result, "mode": mode, "early_exit": early, "candidates": candidates, "deduplicated": duplicates,
            "candidate_count": len(candidates), "ocr_calls": len(candidates),
            "preprocessing_and_selection_seconds": max(0., perf_counter() - started - ocr_seconds),
            "prediction_seconds": ocr_seconds}

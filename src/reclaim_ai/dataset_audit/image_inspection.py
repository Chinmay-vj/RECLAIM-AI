"""Bounded-worker image verification, hashing, and pHash generation."""

from __future__ import annotations

import hashlib
import io
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from .models import FileEntry

PHASH_VERSION = "dct64-v1"
_DCT_SIZE = 32
_HASH_SIZE = 8
_FORMAT_BY_EXTENSION = {
    ".bmp": {"BMP"},
    ".gif": {"GIF"},
    ".jpeg": {"JPEG", "MPO"},
    ".jpg": {"JPEG", "MPO"},
    ".png": {"PNG"},
    ".tif": {"TIFF"},
    ".tiff": {"TIFF"},
    ".webp": {"WEBP"},
}


@lru_cache(maxsize=1)
def _dct_basis() -> np.ndarray:
    indices = np.arange(_DCT_SIZE, dtype=np.float64)
    frequencies = np.arange(_DCT_SIZE, dtype=np.float64)[:, None]
    basis = np.cos(np.pi / _DCT_SIZE * (indices + 0.5) * frequencies)
    basis[0] *= np.sqrt(1.0 / _DCT_SIZE)
    basis[1:] *= np.sqrt(2.0 / _DCT_SIZE)
    return basis


def perceptual_hash(image: Image.Image) -> str:
    """Compute a deterministic 64-bit DCT perceptual hash (no imagehash dep)."""
    grayscale = image.convert("L").resize(
        (_DCT_SIZE, _DCT_SIZE), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(grayscale, dtype=np.float64)
    coefficients = _dct_basis() @ pixels @ _dct_basis().T
    low_frequency = coefficients[:_HASH_SIZE, :_HASH_SIZE].reshape(-1)
    median = float(np.median(low_frequency[1:]))
    value = 0
    for bit in low_frequency > median:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def inspect_image(entry: FileEntry) -> dict[str, Any]:
    """Read one image, computing its SHA-256 and decoding pixels exactly once."""
    sha256: str | None = None
    try:
        image_bytes = entry.path.read_bytes()
        sha256 = hashlib.sha256(image_bytes).hexdigest()
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_bytes)) as image:
                image_format = (image.format or "").upper()
                width, height = image.size
                mode = image.mode
                channels = len(image.getbands())
                image.load()
                phash = perceptual_hash(image)
        expected_formats = _FORMAT_BY_EXTENSION.get(entry.path.suffix.casefold())
        issues: list[str] = []
        if expected_formats is None or image_format not in expected_formats:
            issues.append("extension_format_mismatch")
        return {
            "readable": True,
            "width": int(width),
            "height": int(height),
            "channels": int(channels),
            "mode": mode,
            "format": image_format,
            "file_size_bytes": entry.size_bytes,
            "sha256": sha256,
            "perceptual_hash": phash,
            "issues": issues,
            "error": None,
        }
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        return _invalid(entry, type(exc).__name__, str(exc), sha256)
    except Exception as exc:
        # Pillow can raise decoder-specific exceptions for truncated files.
        return _invalid(entry, type(exc).__name__, str(exc), sha256)


def _invalid(
    entry: FileEntry,
    error_type: str,
    message: str,
    sha256: str | None,
) -> dict[str, Any]:
    return {
        "readable": False,
        "width": None,
        "height": None,
        "channels": None,
        "mode": None,
        "format": None,
        "file_size_bytes": entry.size_bytes,
        "sha256": sha256,
        "perceptual_hash": None,
        "issues": ["unreadable_image"],
        "error": f"{error_type}: {message}",
    }


def hamming_distance(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()

"""Strict YOLO detection labels and reference coordinate transforms."""

from dataclasses import dataclass
from decimal import Decimal
from struct import pack, unpack

from .dataset_audit.cleaning import correct_box


def validate_labels(content, classes, *, allow_empty=False):
    """Read class IDs without altering labels. Zero edge tolerance forbids clipping."""
    ids = []
    seen = set()
    for line_number, line in enumerate(content.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            # Ultralytics reads normalized labels as float32.
            tokens = line.split()
            if len(tokens) != 5:
                raise ValueError("malformed annotation row")
            encoded = pack("5f", *map(float, tokens))
            _, _, _, width, height = unpack("5f", encoded)
            if width <= 0 or height <= 0:
                raise ValueError("box dimensions underflow float32")
            correct_box(line, classes, Decimal(0))
            if encoded in seen:
                raise ValueError("duplicate box at loader precision")
            seen.add(encoded)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Line {line_number}: {exc}") from exc
        ids.append(int(line.split()[0]))
    if not ids and not allow_empty:
        raise ValueError("Empty YOLO annotations are disabled for this snapshot")
    return ids


@dataclass(frozen=True)
class Box:
    """Axis-aligned pixel-space edges, with right/bottom as exclusive edges."""

    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def from_normalized(cls, xywh, size):
        x, y, w, h = xywh
        width, height = size
        return cls((x - w / 2) * width, (y - h / 2) * height,
                   (x + w / 2) * width, (y + h / 2) * height)

    def normalized(self, size):
        width, height = size
        return ((self.left + self.right) / (2 * width), (self.top + self.bottom) / (2 * height),
                (self.right - self.left) / width, (self.bottom - self.top) / height)

    def flip_horizontal(self, width):
        return Box(width - self.right, self.top, width - self.left, self.bottom)


@dataclass(frozen=True)
class ResizeMapping:
    """Reference geometry for evaluation and tests. Staging never applies it."""

    scale_x: float
    scale_y: float
    pad_x: int = 0
    pad_y: int = 0

    @classmethod
    def between(cls, source, target, *, letterbox=False):
        sw, sh = source
        tw, th = target
        if min(sw, sh, tw, th) <= 0:
            raise ValueError("Image sizes must be positive")
        if not letterbox:
            return cls(tw / sw, th / sh)
        ratio = min(tw / sw, th / sh)
        width, height = max(1, round(sw * ratio)), max(1, round(sh * ratio))
        return cls(width / sw, height / sh, (tw - width) // 2, (th - height) // 2)

    def forward(self, box):
        return Box(box.left * self.scale_x + self.pad_x, box.top * self.scale_y + self.pad_y,
                   box.right * self.scale_x + self.pad_x, box.bottom * self.scale_y + self.pad_y)

    def reverse(self, box):
        return Box((box.left - self.pad_x) / self.scale_x, (box.top - self.pad_y) / self.scale_y,
                   (box.right - self.pad_x) / self.scale_x, (box.bottom - self.pad_y) / self.scale_y)

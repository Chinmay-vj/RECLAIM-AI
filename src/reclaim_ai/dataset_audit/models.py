"""Typed structures shared by the dataset-audit pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    kind: str
    root: Path
    layout: str
    inactive_reason: str | None = None
    source_url: str | None = None


@dataclass(frozen=True)
class FileEntry:
    path: Path
    relative_path: str
    size_bytes: int
    mtime_ns: int


@dataclass
class Discovery:
    spec: DatasetSpec
    status: str
    configured_root: Path
    discovered_root: Path | None = None
    files: list[FileEntry] = field(default_factory=list)
    directories: list[Path] = field(default_factory=list)
    images: list[dict[str, Any]] = field(default_factory=list)
    annotation_files: list[FileEntry] = field(default_factory=list)
    mask_files: list[FileEntry] = field(default_factory=list)
    documentation_files: list[FileEntry] = field(default_factory=list)
    metadata_files: list[FileEntry] = field(default_factory=list)
    board_directories: list[Path] = field(default_factory=list)
    scan_errors: list[dict[str, str]] = field(default_factory=list)
    source_fingerprint: str = ""
    raw_image_count: int = 0
    augmented_image_count: int = 0
    mask_count: int = 0
    photo_count: int = 0

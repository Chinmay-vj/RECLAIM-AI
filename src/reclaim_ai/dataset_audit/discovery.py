"""Single-pass, metadata-only dataset discovery."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Callable

import yaml

from .models import DatasetSpec, Discovery, FileEntry

IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
)
_DOCUMENT_EXTENSIONS = frozenset(
    {".txt", ".md", ".pdf", ".yaml", ".yml", ".json", ".xml", ".csv", ".html"}
)
_ANNOTATION_SUFFIXES = ("-annot.txt", "_annot.txt")
_MASK_SUFFIXES = ("-mask.png", "_mask.png")


def load_dataset_specs(project_root: Path, config_path: Path) -> list[DatasetSpec]:
    """Load editable dataset roots and apply per-dataset environment overrides."""
    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, dict) or not isinstance(raw.get("datasets"), dict):
        raise ValueError(f"{config_path} must contain a 'datasets' mapping.")
    specs: list[DatasetSpec] = []
    for dataset_id, settings in raw["datasets"].items():
        if not isinstance(settings, dict):
            raise ValueError(f"Dataset entry {dataset_id!r} must be a mapping.")
        root_value = os.environ.get(
            f"RECLAIM_AI_DATASET_{dataset_id.upper()}",
            settings.get("root"),
        )
        if not isinstance(root_value, str) or not root_value.strip():
            raise ValueError(f"Dataset {dataset_id!r} requires a root path.")
        root = Path(root_value).expanduser()
        if not root.is_absolute():
            root = project_root / root
        kind = settings.get("kind")
        layout = settings.get("layout")
        if kind not in {"classification", "detection", "pcb_photographs"}:
            raise ValueError(f"Dataset {dataset_id!r} has unsupported kind {kind!r}.")
        if not isinstance(layout, str) or not layout:
            raise ValueError(f"Dataset {dataset_id!r} requires a layout.")
        specs.append(DatasetSpec(
            str(dataset_id), kind, root.resolve(), layout,
            settings.get("inactive_reason"), settings.get("source_url"),
        ))
    return specs


def _is_os_metadata(name: str) -> bool:
    return name == ".DS_Store" or name.startswith("._") or name.casefold() == "__macosx"


def _tree(root: Path, progress: Callable[[int], None] | None = None) -> tuple[list[Path], list[FileEntry], list[dict[str, str]]]:
    """Walk once, excluding Apple metadata and retaining only file metadata."""
    directories: list[Path] = [root]
    files: list[FileEntry] = []
    errors: list[dict[str, str]] = []
    stack = [root]
    visited = 0
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as iterator:
                children = sorted(iterator, key=lambda item: item.name.casefold())
        except OSError as exc:
            errors.append({"path": str(current), "error": f"{type(exc).__name__}: {exc}"})
            continue
        subdirectories: list[Path] = []
        for child in children:
            if _is_os_metadata(child.name):
                continue
            child_path = Path(child.path)
            try:
                if child.is_dir(follow_symlinks=False):
                    directories.append(child_path)
                    subdirectories.append(child_path)
                elif child.is_file(follow_symlinks=False):
                    stat = child.stat(follow_symlinks=False)
                    files.append(
                        FileEntry(
                            path=child_path,
                            relative_path=child_path.relative_to(root).as_posix(),
                            size_bytes=stat.st_size,
                            mtime_ns=stat.st_mtime_ns,
                        )
                    )
            except OSError as exc:
                errors.append({"path": str(child_path), "error": f"{type(exc).__name__}: {exc}"})
            visited += 1
            if progress is not None and visited % 1000 == 0:
                progress(visited)
        stack.extend(reversed(subdirectories))
    directories.sort(key=lambda path: path.as_posix().casefold())
    files.sort(key=lambda entry: entry.relative_path.casefold())
    return directories, files, errors


def source_fingerprint(directories: list[Path], files: list[FileEntry], root: Path) -> str:
    """Fingerprint source path names and NTFS metadata without rereading content."""
    digest = hashlib.sha256()
    for directory in directories:
        try:
            stat = directory.stat()
            name = directory.relative_to(root).as_posix()
            digest.update(f"D\0{name}\0{stat.st_mtime_ns}\n".encode("utf-8"))
        except OSError:
            digest.update(f"D\0{directory}\0unavailable\n".encode("utf-8"))
    for entry in files:
        digest.update(
            f"F\0{entry.relative_path}\0{entry.size_bytes}\0{entry.mtime_ns}\n".encode(
                "utf-8"
            )
        )
    return digest.hexdigest()


def _matching_directories(directories: list[Path], name: str) -> list[Path]:
    target = name.casefold()
    return [path for path in directories if path.name.casefold() == target]


def _resolve_layout(discovery: Discovery) -> dict[str, Path | None]:
    spec = discovery.spec
    directories = discovery.directories
    layout = spec.layout
    if layout == "laptop_components":
        def choose_class_root(name: str) -> Path | None:
            matches = _matching_directories(directories, name)
            if not matches:
                return None
            return max(
                matches,
                key=lambda path: (
                    sum(1 for child in directories if child.parent == path),
                    len(path.parts),
                ),
            )

        return {
            "root": spec.root,
            "raw": choose_class_root("Raw Data"),
            "augmented": choose_class_root("Augmented Data"),
        }

    if layout == "yolo" and any(
        path.is_file() for path in (spec.root / "data.yaml", spec.root / "dataset.yaml", spec.root / "classes.yaml")
    ):
        return {"root": spec.root, "raw": spec.root, "augmented": None}
    expected = {
        "class_folders": spec.root.name,
        "yolo": "ElectroCom-61_v2",
    }.get(layout)
    if expected is not None:
        if spec.root.name.casefold() == expected.casefold():
            found = spec.root
        else:
            matches = _matching_directories(directories, expected)
            found = min(matches, key=lambda path: len(path.parts)) if matches else None
        return {"root": found, "raw": found, "augmented": None}
    if layout == "pcb_dslr":
        return {"root": spec.root, "raw": spec.root, "augmented": None}
    raise ValueError(f"Unsupported dataset layout: {layout}")


def discover_dataset(
    spec: DatasetSpec,
    *,
    progress: Callable[[int], None] | None = None,
) -> Discovery:
    """Discover nested layouts, candidate images, annotations, masks, and docs."""
    result = Discovery(
        spec=spec, status="inactive" if spec.inactive_reason else "missing",
        configured_root=spec.root,
    )
    if not spec.root.is_dir():
        return result
    directories, files, errors = _tree(spec.root, progress=progress)
    result.directories = directories
    result.files = files
    result.scan_errors = errors
    result.source_fingerprint = source_fingerprint(directories, files, spec.root)
    if not files and not [path for path in directories if path != spec.root]:
        result.status = "inactive" if spec.inactive_reason else "empty"
        result.discovered_root = spec.root
        return result

    resolved = _resolve_layout(result)
    root = resolved["root"]
    if root is None:
        result.status = "inactive" if spec.inactive_reason else "layout_not_found"
        return result
    result.status = "ready"
    result.discovered_root = root
    raw_root = resolved["raw"]
    augmented_root = resolved["augmented"]

    class_root = root
    if spec.layout == "laptop_components":
        class_root = raw_root or root
    elif spec.layout == "yolo":
        class_root = root

    for entry in files:
        name = entry.path.name
        suffix = entry.path.suffix.casefold()
        if name.casefold() in {"data.yaml", "dataset.yaml", "classes.yaml"}:
            result.metadata_files.append(entry)
        is_annotation_text = name.casefold().endswith(_ANNOTATION_SUFFIXES) or (
            suffix == ".txt"
            and any(part.casefold() == "labels" for part in entry.path.parts)
        )
        if (suffix in _DOCUMENT_EXTENSIONS and not is_annotation_text) or name.casefold() in {
            "license",
            "licence",
            "copying",
        }:
            result.documentation_files.append(entry)
        if name.casefold().endswith(_ANNOTATION_SUFFIXES) or (
            suffix == ".txt" and any(part.casefold() == "labels" for part in entry.path.parts)
        ):
            result.annotation_files.append(entry)
        if name.casefold().endswith(_MASK_SUFFIXES):
            result.mask_files.append(entry)

        if suffix not in IMAGE_EXTENSIONS:
            continue
        path = entry.path
        image_type = "photograph"
        class_name: str | None = None
        split: str | None = None
        original_split = None
        tile = None
        eligible = spec.kind == "classification"
        if spec.layout == "laptop_components":
            if augmented_root is not None and path.is_relative_to(augmented_root):
                image_type = "augmented"
                eligible = False
                class_name = _class_for(path, augmented_root)
            elif raw_root is not None and path.is_relative_to(raw_root):
                image_type = "photograph"
                class_name = _class_for(path, raw_root)
            else:
                image_type = "unclassified"
                eligible = False
        elif spec.layout == "class_folders":
            class_name = _class_for(path, class_root)
        elif spec.layout == "yolo":
            if not path.is_relative_to(root):
                continue
            image_type = "detection_image"
            eligible = False
            _, split, original_split = yolo_path_key(path, root, "images")
            if spec.dataset_id == "pcb_component_hr":
                tile = tile_identity(path)
        elif spec.layout == "pcb_dslr":
            image_type = "mask" if name.casefold().endswith(_MASK_SUFFIXES) else "photograph"
            eligible = False
        result.images.append(
            {
                "dataset_id": spec.dataset_id,
                "kind": spec.kind,
                "path": path,
                "relative_source_path": path.relative_to(spec.root).as_posix(),
                "class_name": class_name,
                "split": split,
                "original_split": original_split,
                "source_photo_key": tile[0] if tile else None,
                "tile_x": tile[1] if tile else None,
                "tile_y": tile[2] if tile else None,
                "image_type": image_type,
                "eligible_for_classification_training": eligible,
                "physical_board_id": _board_id(path) if spec.layout == "pcb_dslr" else None,
                "annotation_path": None,
                "mask_path": None,
            }
        )
    result.images.sort(key=lambda record: record["relative_source_path"].casefold())
    result.annotation_files.sort(key=lambda entry: entry.relative_path.casefold())
    result.mask_files.sort(key=lambda entry: entry.relative_path.casefold())
    result.documentation_files.sort(key=lambda entry: entry.relative_path.casefold())
    result.metadata_files.sort(key=lambda entry: entry.relative_path.casefold())
    if not result.images:
        result.status = "empty"
    if spec.inactive_reason:
        result.status = "inactive"
    result.photo_count = sum(item["image_type"] in {"photograph", "detection_image"} for item in result.images)
    result.raw_image_count = sum(item["eligible_for_classification_training"] for item in result.images)
    result.augmented_image_count = sum(item["image_type"] == "augmented" for item in result.images)
    result.mask_count = sum(item["image_type"] == "mask" for item in result.images)
    result.board_directories = sorted(
        (path for path in directories if _board_id(path) is not None),
        key=lambda path: (_board_id(path) or 0, path.as_posix().casefold()),
    )
    return result


def _class_for(path: Path, class_root: Path) -> str | None:
    try:
        relative = path.relative_to(class_root)
    except ValueError:
        return None
    if len(relative.parts) < 2:
        return None
    label = relative.parts[0]
    return None if _is_os_metadata(label) else label


_SPLITS = {
    "train": "train", "training": "train",
    "val": "valid", "valid": "valid", "validation": "valid", "test": "test",
}


def yolo_path_key(path: Path, root: Path, directory: str) -> tuple[str, str | None, str | None]:
    """Preserve the relative stem while normalizing only the layout's split slot."""
    parts = list(path.relative_to(root).parts)
    split_slot = None
    if parts[0].casefold() == directory:
        parts.pop(0)
        split_slot = 0
    elif len(parts) > 2 and parts[1].casefold() == directory:
        parts.pop(1)
        split_slot = 0
    source_split = None
    if split_slot is not None and len(parts) > 1 and parts[0].casefold() in _SPLITS:
        source_split = parts.pop(0)
    return (
        Path(*parts).with_suffix("").as_posix(),
        _SPLITS[source_split.casefold()] if source_split else None,
        source_split,
    )


def tile_identity(path: Path) -> tuple[str, int, int] | None:
    """Extract the source filename key and crop origin, without inferring board IDs."""
    match = re.fullmatch(r"(.+)_x(\d+)_y(\d+)", path.stem)
    if match:
        return match[1], int(match[2]), int(match[3])
    return None


def _board_id(path: Path) -> int | None:
    for part in reversed(path.parts):
        match = re.fullmatch(r"pcb(\d+)", part, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None

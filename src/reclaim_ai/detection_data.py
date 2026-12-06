"""Load frozen detection manifests and stage a content-verified YOLO directory."""

from collections import Counter
from contextlib import closing, contextmanager
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3

import yaml

from .academic_use import academic_use_decision, require_academic_use
from .config import _read_yaml
from .dataset_audit.readiness import (check_image, load_dataset_specs,
                                      source_file, _image_config_fingerprint)
from .dataset_audit.splitting import validate_assignments
from .detection_boxes import validate_labels
from .scientific_discovery.downloader import file_hash
from .scientific_discovery.inventory import atomic_write
from .training import _atomic_json

SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
HEX64 = re.compile(r"[a-f0-9]{64}")
FIELDS = {
    "task", "dataset_id", "relative_source_path", "image_path", "original_annotation_path",
    "derived_annotation_path", "detection_class_ids", "source_group_id", "physical_board_group_id",
    "group_id", "exact_group_id", "sample_id", "split", "image_sha256", "annotation_sha256",
    "review_status", "licence_readiness", "original_split",
}
CACHE_LAYOUT_VERSION = 2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_digest(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class DatasetConfig:
    settings: dict
    project_root: Path
    dataset_root: Path
    label_root: Path
    workspace: Path
    classes: dict

    def path(self, key):
        return (self.project_root / self.settings[key]).resolve()

    @property
    def cache(self):
        return self.workspace / self.settings["cache"]["directory"]


def load_config_file(path, project, *, workspace=None, dataset_root=None, label_root=None):
    settings = _read_yaml(path)
    root = project.project_root
    if (settings["schema_version"], settings["architecture"], settings["task"]) != (1, "yolo11s", "detect"):
        raise ValueError("Expected schema version 1 for YOLO11s detection")
    if (settings["annotation"]["format"] != "yolo_normalized_xywh"
            or type(settings["annotation"]["allow_empty"]) is not bool
            or not settings["annotation"]["version"]):
        raise ValueError("Invalid YOLO annotation policy")
    for key in ("snapshot_id", "source_id"):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", settings[key]):
            raise ValueError(f"Invalid {key}")
    if set(settings["manifests"]) != set(SPLITS) or set(settings["expected"]) != set(SPLITS):
        raise ValueError("Configuration must declare train, val and test")
    for counts in settings["expected"].values():
        if (set(counts) != {"images", "boxes"} or any(type(v) is not int or v <= 0 for v in counts.values())):
            raise ValueError("Split expectations must be positive image and box counts")
    if settings["authorization_scope"] != "internal_academic_detection":
        raise ValueError("Unexpected dataset authorization scope")
    cache = settings["cache"]
    directory = Path(cache["directory"])
    maximum, reserve = cache["maximum_bytes"], cache["reserve_percent"]
    if (directory.is_absolute() or directory.anchor or ".." in directory.parts or not directory.parts
            or (maximum is not None and (type(maximum) is not int or maximum <= 0))
            or type(reserve) is not int or not 0 <= reserve < 100):
        raise ValueError("Invalid SSD cache directory, maximum bytes, or reserve percent")
    classes = _read_yaml(root / settings["taxonomy"])["detection_classes"]
    if (set(classes) != set(range(13)) or len(set(classes.values())) != 13
            or any(not isinstance(name, str) or not name.strip() for name in classes.values())):
        raise ValueError("Expected 13 distinct canonical detection classes with IDs 0–12")
    workspace = Path(workspace or project.workspace_root or root / ".cache").resolve()
    config = DatasetConfig(settings, root, (root / (dataset_root or settings["dataset_root"])).resolve(),
                           (root / (label_root or settings["derived_label_root"])).resolve(), workspace, classes)
    if not config.cache.resolve().is_relative_to(workspace):
        raise ValueError("Cache directory escapes the configured SSD workspace")
    for source in (config.dataset_root, config.label_root):
        if config.cache.resolve().is_relative_to(source) or source.is_relative_to(config.cache.resolve()):
            raise ValueError("Cache and source directories must be separate")
    return config


@dataclass(frozen=True)
class Sample:
    row: dict
    image: Path
    label: Path
    image_size: int
    label_size: int

    def targets(self):
        split, sample_id = self.row["split"], self.row["sample_id"][:32]
        return (
            (self.image, Path("images", split, sample_id + self.image.suffix.lower()),
             self.row["image_sha256"], self.image_size),
            (self.label, Path("labels", split, sample_id + ".txt"),
             self.row["annotation_sha256"], self.label_size),
        )


@dataclass(frozen=True)
class Inventory:
    samples: tuple[Sample, ...]
    fingerprints: dict
    class_images: dict
    authorization: str
    synthetic: bool = False
    freeze_version: str | None = None


def load_inventory(config, *, fixture=False, progress=print):
    settings = config.settings
    freeze = None if fixture else read_json(config.path("freeze_receipt"))
    if fixture and settings["source_id"] != "synthetic_yolo11s":
        raise ValueError("Synthetic inventory requires generated fixture source")
    if not fixture:
        receipt = read_json(config.path("authorization_evidence"))
        if (freeze["split_version"] != settings["snapshot_id"]
                or freeze.get("snapshot_id", freeze["dataset_version"]) != settings["snapshot_id"]
                or freeze.get("scope")
                or freeze["annotation_version"] != settings["annotation"]["version"]
                or receipt["identity"]["split_version"] != settings["snapshot_id"]):
            raise ValueError("Detection snapshot, annotation version or authorization receipt mismatch")
        taxonomy = settings["taxonomy"]
        if sha256(config.path("taxonomy").read_bytes()).hexdigest() != freeze["manifest_and_input_sha256"][taxonomy]:
            raise ValueError("Canonical taxonomy differs from the frozen receipt")
        decision = academic_use_decision(config.project_root, settings, freeze, receipt)
        require_academic_use(decision)
        authorization = "READY"
    else:
        authorization = "SYNTHETIC_ONLY"

    samples, fingerprints, class_images = [], {}, {}
    for split in SPLITS:
        relative = settings["manifests"][split]
        path = (config.project_root / relative).resolve()
        if not path.is_relative_to(config.project_root):
            raise ValueError("Manifest path escapes project root")
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        if freeze and freeze["manifest_and_input_sha256"].get(relative) != digest:
            raise ValueError(f"{split} manifest does not match frozen fingerprint")
        fingerprints[split] = digest
        reader = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""))
        fields = reader.fieldnames or []
        if not FIELDS.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"{split} manifest has a missing or duplicate header")
        counts = Counter()
        matched = 0
        for row in reader:
            if (None in row or any(row[key] is None for key in FIELDS)
                    or (row["task"], row["split"], row["dataset_id"], row["review_status"])
                    != ("detection", split, settings["source_id"], "provisional_accepted")
                    or not all(HEX64.fullmatch(row[key]) for key in ("sample_id", "image_sha256", "annotation_sha256"))
                    or not row["source_group_id"] or not row["group_id"]):
                raise ValueError(f"{path.name}:{reader.line_num} invalid manifest row")
            img_rel = Path(row["relative_source_path"])
            raw_label = Path(row["original_annotation_path"])
            expected_image_parent = ("images", row["original_split"])
            expected_label_parent = ("labels", row["original_split"])
            if (row["original_split"] not in (*SPLITS, "valid")
                    or img_rel.parent.parts != expected_image_parent or raw_label.parent.parts != expected_label_parent
                    or img_rel.suffix.lower() not in IMAGE_SUFFIXES
                    or raw_label.name != img_rel.with_suffix(".txt").name):
                raise ValueError(f"Image-label pairing mismatch for {img_rel}")
            image = source_file(config.dataset_root, img_rel)
            original_label = source_file(config.dataset_root, raw_label)
            derived_rel = Path(row["derived_annotation_path"])
            if fixture:
                label = source_file(config.label_root, derived_rel)
            else:
                # Frozen manifest stores repo-relative derived paths and an absolute image path.
                base = Path("datasets/processed/detection") / settings["source_id"]
                label = source_file(config.label_root, derived_rel.relative_to(base))
                canonical_image = (config.project_root / settings["dataset_root"] / img_rel).resolve()
                if Path(row["image_path"]).resolve() != canonical_image:
                    raise ValueError(f"Frozen source image path mismatch for {img_rel}")
            if label.name != raw_label.name:
                raise ValueError(f"Derived label basename mismatch for {img_rel}")
            for item in (image, original_label, label):
                if not item.is_file():
                    raise ValueError(f"Missing detection input: {item}")
            ids = row["detection_class_ids"].split(";") if row["detection_class_ids"] else []
            if (any(not token.isascii() or not token.isdecimal() or int(token) not in config.classes for token in ids)
                    or len(ids) != len(set(ids)) or (not ids and not settings["annotation"]["allow_empty"])):
                raise ValueError(f"Invalid manifest class IDs for {img_rel}")
            counts.update(map(int, ids))
            samples.append(Sample(row, image, label, image.stat().st_size, label.stat().st_size))
            matched += 1
        if matched != settings["expected"][split]["images"] or set(counts) != set(config.classes):
            raise ValueError(f"{split} manifest count or canonical class coverage mismatch")
        class_images[split] = dict(sorted(counts.items()))
        progress(f"{split}: {matched} manifest rows, {len(counts)} canonical classes")
    validate_assignments([sample.row for sample in samples], set())
    for attribute in ("image", "label"):
        paths = [getattr(sample, attribute) for sample in samples]
        if len(set(paths)) != len(paths):
            raise ValueError(f"Duplicate resolved {attribute} path")
    targets = [relative for sample in samples for _, relative, _, _ in sample.targets()]
    if len(set(targets)) != len(targets):
        raise ValueError("Two sample IDs produce the same staged filename")
    return Inventory(tuple(samples), fingerprints, class_images, authorization, fixture,
                     freeze["snapshot_version"] if freeze else None)


def verify_cached_audit(config, inventory, progress):
    receipt = read_json(config.path("readiness_receipt"))
    evidence = receipt["computer_vision"]
    if (receipt["snapshot_version"] != inventory.freeze_version
            or evidence["task_issues"]["detection"] or not evidence["split_version_consistent"]):
        raise ValueError("Prior detection verification is inconsistent or has unresolved errors")
    for split in SPLITS:
        counts = evidence["counts"]["detection"][split]
        if ({"images": counts["images"], "boxes": sum(counts["boxes"].values())}
                != config.settings["expected"][split] or
                {int(k): v for k, v in counts["class_images"].items()} != inventory.class_images[split]):
            raise ValueError(f"Cached audit counts differ for {split}")
    spec = next(item for item in load_dataset_specs(config.project_root,
                config.project_root / "configs/dataset_audit.yaml") if item.dataset_id == config.settings["source_id"])
    cache_path = Path(evidence["cache_path"])
    if not cache_path.is_file() or cache_path.with_name(cache_path.name + "-wal").exists():
        raise ValueError("A checkpointed read-only audit cache is required for this preflight")
    stats = Counter()
    fingerprint = _image_config_fingerprint(spec)
    with closing(sqlite3.connect(cache_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as cache:
        for sample in inventory.samples:
            digest = check_image(cache, spec, sample.row["relative_source_path"], sample.image,
                                 fingerprint, stats, refresh_limit=0)
            if digest != sample.row["image_sha256"]:
                raise ValueError(f"Cached image hash differs from manifest: {sample.image}")
    progress(f"Reused {stats['hits']} audit cache hits and the verified derived-label counts")
    return {key: stats[key] for key in ("hits", "misses", "rechecked")}


def cache_identity(config, inventory):
    return canonical_digest({
        "layout_version": CACHE_LAYOUT_VERSION, "snapshot": config.settings["snapshot_id"],
        "freeze_version": inventory.freeze_version,
        "manifests": inventory.fingerprints, "annotations": config.settings["annotation"],
        "scope": config.settings["authorization_scope"], "source_id": config.settings["source_id"],
        "classes": config.classes, "cache": config.settings["cache"],
        "inputs": [(sample.row["image_sha256"], sample.row["annotation_sha256"],
                    sample.image_size, sample.label_size) for sample in inventory.samples],
    })


def allocation_unit(path):
    if os.name == "nt":
        import ctypes
        sectors, size = ctypes.c_ulong(), ctypes.c_ulong()
        free, total = ctypes.c_ulong(), ctypes.c_ulong()
        if ctypes.windll.kernel32.GetDiskFreeSpaceW(str(Path(path).anchor), ctypes.byref(sectors),
                                                   ctypes.byref(size), ctypes.byref(free), ctypes.byref(total)):
            return sectors.value * size.value
    elif hasattr(os, "statvfs"):
        return os.statvfs(path).f_frsize
    return 4096


def cache_budget(config, inventory, resident_bytes=0):
    disk = shutil.disk_usage(config.workspace)
    unit = allocation_unit(config.workspace)
    payload = [size for sample in inventory.samples for size in (sample.image_size, sample.label_size)]
    allocated = sum((size + unit - 1) // unit * unit for size in payload)
    # One allocation unit per file for directory and receipt records, plus fixed tree entries.
    metadata = (len(payload) + 16) * unit
    overhead = allocated - sum(payload) + metadata
    footprint = sum(payload) + overhead
    temporary = ((max(payload) + unit - 1) // unit) * unit
    max_bytes = config.settings["cache"]["maximum_bytes"]
    maximum = footprint + temporary if max_bytes is None else max_bytes
    reserve = (disk.total * config.settings["cache"]["reserve_percent"] + 99) // 100
    additional = max(0, footprint - resident_bytes) + temporary
    return {
        "images_bytes": sum(sample.image_size for sample in inventory.samples),
        "annotations_bytes": sum(sample.label_size for sample in inventory.samples),
        "estimated_overhead_bytes": overhead, "estimated_footprint_bytes": footprint,
        "temporary_copy_allowance_bytes": temporary, "available_bytes": disk.free,
        "allocation_unit_bytes": unit, "maximum_cache_bytes": maximum,
        "maximum_policy": "estimated entry and atomic write allowance" if max_bytes is None else "configured per entry",
        "reserve_percent": config.settings["cache"]["reserve_percent"], "safety_reserve_bytes": reserve,
        "resident_verified_image_label_bytes": resident_bytes, "additional_required_bytes": additional,
        "within_budget": footprint + temporary <= maximum,
        "within_available_space": disk.free >= reserve + additional,
    }


@contextmanager
def cache_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("This cache entry is already being prepared") from exc
        else:
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError("This cache entry is already being prepared") from exc
        yield


def signature(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


def _materialize(source, target, digest, size, label_validator):
    if target.is_symlink():
        raise ValueError(f"Unexpected cache symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / ".stage-pending"
    if temporary.is_symlink():
        raise ValueError(f"Unexpected cache symlink: {temporary}")
    temporary.unlink(missing_ok=True)
    try:
        actual = sha256()
        with temporary.open("xb") as out, source.open("rb") as stream:
            if label_validator is not None:
                data = stream.read()
                ids = label_validator(data)
                actual.update(data)
                out.write(data)
            else:
                ids = None
                while data := stream.read(1024 * 1024):
                    actual.update(data)
                    out.write(data)
            if out.tell() != size or actual.hexdigest() != digest:
                raise ValueError(f"Source content differs from frozen fingerprint: {source}")
            out.flush()
            os.fsync(out.fileno())
        temporary.replace(target)
        return ids
    finally:
        temporary.unlink(missing_ok=True)


def stage_dataset(config, inventory, progress=print):
    if inventory.authorization not in {"READY", "SYNTHETIC_ONLY"}:
        raise PermissionError("Real detection staging is closed by the authorization gate")
    if inventory.synthetic != (config.settings["source_id"] == "synthetic_yolo11s"):
        raise ValueError("Inventory scope does not match configuration")
    if not inventory.synthetic:
        freeze = read_json(config.path("freeze_receipt"))
        approval = read_json(config.path("authorization_evidence"))
        decision = academic_use_decision(config.project_root, config.settings, freeze, approval)
        require_academic_use(decision)
        if (inventory.freeze_version != decision["freeze_version"]
                or any(inventory.fingerprints.get(split) != freeze["manifest_and_input_sha256"][path]
                       for split, path in config.settings["manifests"].items())):
            raise ValueError("Cannot stage an inventory that differs from the approved freeze")
        progress(decision["warnings"][0])
    key = cache_identity(config, inventory)
    destination = config.cache / key[:32]
    if destination.resolve() != destination:
        raise ValueError("SSD cache entry must not resolve outside its canonical path")
    with cache_lock(config.cache / f"{destination.name}.lock"):
        return _stage_locked(config, inventory, destination, key, progress)


def _stage_locked(config, inventory, destination, key, progress):
    index = destination / "inventory.json"
    old = read_json(index) if index.is_file() else {}
    if old and old["cache_key"] != key:
        raise ValueError("Cache receipt identity mismatch")
    cached = old.get("files", {})
    reusable = {}
    for sample in inventory.samples:
        for _, relative, digest, size in sample.targets():
            name, target = relative.as_posix(), destination / relative
            if target.resolve() != target:
                raise ValueError(f"Cache target resolves through a link: {target}")
            entry = cached.get(name)
            if (entry and entry["sha256"] == digest and target.is_file()
                    and signature(target) == entry["signature"] and entry["signature"][0] == size):
                reusable[name] = entry
    unit = allocation_unit(config.workspace)
    resident = sum((entry["signature"][0] + unit - 1) // unit * unit for entry in reusable.values())
    budget = cache_budget(config, inventory, resident)
    progress(f"SSD required {budget['additional_required_bytes']} B additional; "
             f"available {budget['available_bytes']} B, reserve {budget['safety_reserve_bytes']} B")
    if not budget["within_budget"] or not budget["within_available_space"]:
        raise ValueError("Insufficient SSD cache budget or available space after safety reserve")

    # Unpublished verified files can be recovered by digest after interrupted preparation.
    stats = Counter()
    box_counts = Counter()
    files = {}
    inventory_rows = []
    for sample in inventory.samples:
        row = sample.row
        wanted = set(map(int, row["detection_class_ids"].split(";"))) if row["detection_class_ids"] else set()

        def label_validator(data):
            ids = validate_labels(data, config.classes, allow_empty=config.settings["annotation"]["allow_empty"])
            if set(ids) != wanted:
                raise ValueError(f"Label class IDs disagree with manifest: {sample.label}")
            return ids

        names = []
        for source, relative, digest, size in sample.targets():
            target = destination / relative
            name = relative.as_posix()
            names.append(name)
            entry = reusable.get(name)
            validator = label_validator if relative.parts[0] == "labels" else None
            if entry is not None:
                stats["hits"] += 1
            else:
                ids = None
                recovered = False
                if target.is_file() and target.stat().st_size == size:
                    if validator:
                        content = target.read_bytes()
                        if sha256(content).hexdigest() == digest:
                            ids, recovered = validator(content), True
                    else:
                        recovered = file_hash(target) == digest
                if recovered:
                    stats["recovered"] += 1
                else:
                    ids = _materialize(source, target, digest, size, validator)
                    stats["misses"] += 1
                entry = {"sha256": digest, "signature": signature(target), "class_ids": ids}
            if validator:
                box_counts[row["split"]] += len(entry["class_ids"])
            files[name] = entry
        inventory_rows.append({**row, "cached_image": names[0], "cached_label": names[1]})
    for split in SPLITS:
        if box_counts[split] != config.settings["expected"][split]["boxes"]:
            raise ValueError(f"{split} staged box count differs from configuration")
    _atomic_json(index, {"cache_key": key, "snapshot": config.settings["snapshot_id"],
                         "manifests": inventory.fingerprints, "cache": config.settings["cache"],
                         "annotation": config.settings["annotation"], "samples": inventory_rows, "files": files})
    specification = {"path": destination.as_posix(), **{s: f"images/{s}" for s in SPLITS},
                     "names": config.classes, "nc": len(config.classes)}
    yaml_path = destination / "dataset.yaml"
    atomic_write(yaml_path, lambda stream: yaml.safe_dump(specification, stream, sort_keys=False))
    progress(f"Annotation validation complete; cache hits {stats['hits']}, copies {stats['misses']}, "
             f"recovered {stats['recovered']}")
    return {"yaml": str(yaml_path), "inventory": str(index), "cache_key": key,
            "box_counts": dict(box_counts), **{key: stats[key] for key in ("hits", "misses", "recovered")}}

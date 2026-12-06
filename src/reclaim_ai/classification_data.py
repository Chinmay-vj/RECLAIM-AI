"""Manifest-backed classification input and bounded SSD image cache."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import _read_yaml
from .dataset_audit.readiness import source_file
from .logging_utils import flush_logger
from .scientific_discovery.downloader import file_hash
from .taxonomy import read_csv
from .training import _atomic_json


@dataclass(frozen=True)
class Sample:
    path: Path
    digest: str
    label: int


def frozen_manifests(root, snapshot_id=None):
    """Check approval before reading frozen real dataset manifests."""
    if snapshot_id is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", snapshot_id):
            raise ValueError("Invalid production snapshot identifier")
        folder = root / "reports/phase_2_9_snapshots" / snapshot_id
    else:
        folder = root / "reports/phase_2_9"
    freeze = json.loads((folder / "dataset_freeze.json").read_text(encoding="utf-8"))
    readiness = json.loads((folder / "training_readiness.json").read_text(encoding="utf-8"))
    if freeze["snapshot_version"] != readiness["snapshot_version"] or any(
        item.get("efficientnet_b0_training", {}).get("status") != "READY"
        for item in (readiness["readiness"], freeze["readiness_decisions"])
    ):
        raise ValueError("Production readiness gate is closed for EfficientNet-B0")
    if snapshot_id is not None and freeze.get("snapshot_id") != snapshot_id:
        raise ValueError("Production readiness report does not match the configured snapshot")
    scope = {"classification_source": "etid_v2"}
    manifest_dir = Path(freeze.get("manifest_dir", freeze["split_version"]))
    if snapshot_id is not None and (
        freeze.get("scope") != scope
        or manifest_dir.is_absolute()
        or ".." in manifest_dir.parts
        or manifest_dir.parts[:2] != ("authorized_snapshots", snapshot_id)
        or freeze.get("source_provenance", {}).get("etid_v2", {}).get("training_rights") != "READY"
    ):
        raise ValueError("Configured production snapshot is not the authorized ETID V2-only scope")
    base = source_file(root / "datasets/metadata", manifest_dir)
    approved = freeze["manifest_and_input_sha256"]
    for document in [root / "configs/taxonomies.yaml", *(base / f"classification_{split}.csv"
                                                       for split in ("train", "val", "test"))]:
        if file_hash(document) != approved[document.relative_to(root).as_posix()]:
            raise ValueError("Frozen manifest or taxonomy checksum changed")
    classes = _read_yaml(root / "configs/taxonomies.yaml")["classification_classes"]
    if set(classes) != set(range(len(classes))):
        raise ValueError("Expected contiguous canonical class IDs")
    rows = {}
    for split in ("train", "val", "test"):
        samples = []
        for row in read_csv(base / f"classification_{split}.csv"):
            source = source_file(root / "datasets/raw", Path(row["image_path"]))
            label = int(row["canonical_class_id"])
            if (row["split"] != split or row["task"] != "classification" or label not in classes
                    or row["canonical_class_name"] != classes[label]
                    or (freeze.get("scope") == scope
                        and row["dataset_id"] != "etid_v2")):
                raise ValueError("Frozen classification record does not match its split or class")
            samples.append(Sample(source, row["image_sha256"], label))
        rows[split] = samples
    return freeze["snapshot_version"], classes, rows


def synthetic_manifests(folder, sizes, classes, size, seed):
    """Create deterministic, separable images without touching project datasets."""
    from PIL import ImageDraw
    import random

    rows = {}
    for split, count in sizes.items():
        samples = []
        for index in range(count):
            label = index % len(classes)
            path = folder / split / f"{index:04d}.png"
            rng = random.Random(f"{seed}:{split}:{index}")
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                image = Image.new("RGB", (size, size), (20 + 10*label, 25, 35))
                draw = ImageDraw.Draw(image)
                coords = (size//5+rng.randrange(4), size//5, 4*size//5, 4*size//5+rng.randrange(4))
                color = ((235, 55, 40), (45, 235, 80), (70, 75, 230), (220, 225, 50))[label]
                (draw.rectangle if label % 2 == 0 else draw.ellipse)(coords, fill=color)
                draw.point((rng.randrange(size), rng.randrange(size)), fill=(255, 255, 255))
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    staged = Path(stream.name)
                    try:
                        image.save(stream, format="PNG")
                    except BaseException:
                        stream.close()
                        staged.unlink(missing_ok=True)
                        raise
                try:
                    os.replace(staged, path)
                finally:
                    staged.unlink(missing_ok=True)
            samples.append(Sample(path, file_hash(path), label))
        rows[split] = samples
    return rows


def prepare_cache(rows, folder, maximum, logger):
    """Publish verified content-addressed copies, keeping cached source bytes intact."""
    folder.mkdir(parents=True, exist_ok=True)
    if folder.resolve() != folder:
        raise ValueError("Training cache directory escapes its configured location")
    stats = Counter({"hits": 0, "misses": 0, "copied_bytes": 0})
    inventory = folder / "cache_index.json"
    fingerprints = json.loads(inventory.read_text(encoding="utf-8")) if inventory.is_file() else {}
    used = sum(p.stat().st_size for p in folder.iterdir() if p.is_file() and p.name != inventory.name)
    copied = {}
    total = sum(map(len, rows.values()))
    checked = 0
    for split, samples in rows.items():
        cached = []
        for sample in samples:
            if not re.fullmatch(r"[0-9a-f]{64}", sample.digest):
                raise ValueError("Invalid manifest image checksum")
            path = folder / sample.digest
            if path.is_symlink():
                raise ValueError("Training cache image cannot be a symlink")
            if path.is_file():
                info = path.stat()
                signature = [info.st_size, info.st_mtime_ns]
                if fingerprints.get(path.name) != signature and file_hash(path) != sample.digest:
                    raise ValueError("Cached image checksum mismatch")
                fingerprints[path.name] = signature
                stats["hits"] += 1
            else:
                stats["misses"] += 1
                source_size = sample.path.stat().st_size
                if used + source_size > maximum:
                    raise ValueError("SSD image cache budget exceeded")
                temp = None
                try:
                    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream, sample.path.open("rb") as src:
                        temp = Path(stream.name)
                        digest = sha256()
                        size = 0
                        while chunk := src.read(1024*1024):
                            size += len(chunk)
                            if used + size > maximum:
                                raise ValueError("SSD image cache budget exceeded")
                            digest.update(chunk)
                            stream.write(chunk)
                    if digest.hexdigest() != sample.digest:
                        raise ValueError("Source image differs from the manifest")
                    os.replace(temp, path)
                    info = path.stat()
                    fingerprints[path.name] = [info.st_size, info.st_mtime_ns]
                    used += size
                    stats["copied_bytes"] += size
                finally:
                    if temp is not None:
                        temp.unlink(missing_ok=True)
            cached.append(Sample(path, sample.digest, sample.label))
            checked += 1
            if checked % 500 == 0 or checked == total:
                logger.info("SSD cache %d/%d images, hits %d misses %d", checked, total, stats["hits"], stats["misses"])
                flush_logger(logger)
        copied[split] = cached
    _atomic_json(inventory, fingerprints)
    return copied, dict(stats)


EVAL_MEAN = (0.485, 0.456, 0.406)
EVAL_STD = (0.229, 0.224, 0.225)


def classification_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR,
                          antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(EVAL_MEAN, EVAL_STD),
    ])


class ClassificationDataset(Dataset):
    def __init__(self, rows, size):
        self.rows = rows
        self.transform = classification_transform(size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        sample = self.rows[index]
        with Image.open(sample.path) as image:
            return self.transform(image.convert("RGB")), sample.label


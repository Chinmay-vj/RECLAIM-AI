"""Deterministic miniature RGB detection data for preparation tests."""

from copy import deepcopy
import csv
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageDraw

from .detection_data import FIELDS, SPLITS


def synthetic_config(config, root: Path):
    root = root.resolve()
    settings = deepcopy(config.settings)
    settings.update(snapshot_id="synthetic_yolo11s_v1", source_id="synthetic_yolo11s")
    settings["annotation"].update(version="synthetic_yolo_xywh_v1", allow_empty=True)
    settings["cache"]["directory"] += "/synthetic"
    for split in SPLITS:
        settings["manifests"][split] = f"detection_{split}.csv"
        settings["expected"][split] = {"images": 3, "boxes": 13}
    return replace(config, settings=settings, project_root=root, dataset_root=root, label_root=root)


def create_synthetic(config, root: Path):
    config = synthetic_config(config, root)
    root, settings = config.project_root, config.settings
    root.mkdir(parents=True, exist_ok=True)
    for split_number, split in enumerate(SPLITS):
        rows = []
        sizes = [(160, 80), (80, 144), (96, 96)]
        for index, size in enumerate(sizes):
            stem = f"fixture_{split}_{index}"
            relative_image = Path("images", split, stem + ".png")
            relative_label = Path("labels", split, stem + ".txt")
            image_path, label_path = root / relative_image, root / relative_label
            image_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", size, (split_number * 50 + index * 10, 22, 38))
            draw = ImageDraw.Draw(image)
            width, height = size
            lines, ids = [], []
            for class_id in range(*[(0, 7), (7, 13), (0, 0)][index]):
                column = class_id if index == 0 else class_id - 7
                x = (column + 1) / 8
                w, h = (.0125, .025) if column == 0 else (.1, .5)
                draw.rectangle(((x - w / 2) * width, (.5 - h / 2) * height,
                                (x + w / 2) * width, (.5 + h / 2) * height), fill=(255, 212, 53))
                lines.append(f"{class_id} {x} 0.5 {w} {h}\n")
                ids.append(str(class_id))
            image.save(image_path)
            label_path.write_bytes("".join(lines).encode())
            rows.append({
                "task": "detection", "dataset_id": settings["source_id"],
                "relative_source_path": relative_image.as_posix(), "image_path": str(image_path),
                "original_annotation_path": relative_label.as_posix(),
                "derived_annotation_path": relative_label.as_posix(), "detection_class_ids": ";".join(ids),
                "source_group_id": stem, "physical_board_group_id": stem, "group_id": stem,
                "exact_group_id": "", "sample_id": sha256(stem.encode()).hexdigest(), "split": split,
                "image_sha256": sha256(image_path.read_bytes()).hexdigest(),
                "annotation_sha256": sha256(label_path.read_bytes()).hexdigest(),
                "review_status": "provisional_accepted", "licence_readiness": "synthetic_only",
                "original_split": split,
            })
        path = Path(settings["manifests"][split])
        with (root / path).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(FIELDS))
            writer.writeheader()
            writer.writerows(rows)
    return config

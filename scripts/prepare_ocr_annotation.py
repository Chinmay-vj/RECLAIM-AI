"""Build a blinded, local OCR annotation packet from frozen detection validation boxes."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
from math import ceil, floor
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.component_inventory import CLASSES
from reclaim_ai.ocr_contract import canonical, read_json, write_json
from reclaim_ai.yolo11s_calibration import GROUP_FIELDS, joined_groups

OUT = ROOT / "reports/phase_5_4"
SNAPSHOT = "phase_2_6_v1_661e85b011"
MANIFEST = ROOT / "datasets/metadata" / SNAPSHOT / "detection_val.csv"
CACHE = Path("C:/RECLAIM-AI-Workspace/preprocessing_cache/yolo11s/fd0dc8e55b2ddaf4fe934aada30e3142")
QUOTA = (9, 9, 8, 12, 4, 7, 3, 7, 7, 5, 3, 3, 3)
SEED = "reclaim-ocr-v1-review-2026-12-06"
GROUP_CAP = 4
SMALL_EDGE = .035
MIN_EDGE = .006


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rank(value):
    return sha256(canonical([SEED, value])).hexdigest()


def staged_path(cache, relative, folder):
    parent = (cache / folder / "val").resolve()
    path = (cache / relative).resolve()
    if path.parent != parent:
        raise ValueError(f"Staged path falls outside {folder}/val")
    return path


def frozen_inputs(cache):
    manifest_hash = digest(MANIFEST)
    expected = read_json(ROOT / "reports/phase_5_2/technical_readiness.json")["protected_artifact_sha256"]
    if expected[MANIFEST.relative_to(ROOT).as_posix()] != manifest_hash:
        raise ValueError("Frozen validation manifest fingerprint mismatch")
    inventory = read_json(cache / "inventory.json")
    if inventory["snapshot"] != SNAPSHOT or inventory["manifests"]["val"] != manifest_hash:
        raise ValueError("SSD stage does not match the frozen validation manifest")
    with MANIFEST.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    staged = {row["sample_id"]: row for row in inventory["samples"] if row["split"] == "val"}
    if len(rows) != 496 or len(staged) != len(rows):
        raise ValueError("Unexpected frozen validation inventory")
    for row in rows:
        if row["split"] != "val" or any(staged[row["sample_id"]][key] != value for key, value in row.items()):
            raise ValueError("SSD staged metadata differs from frozen validation provenance")
    return rows, staged, manifest_hash


def grouped_rows(rows, staged):
    smoke = read_json(ROOT / "reports/phase_4_6/inference_smoke.json")
    validation = read_json(ROOT / "reports/phase_5_3/source_image_smoke/inventory.json")
    exposed = {Path(item["image_id"]).name for item in smoke}
    exposed.update(Path(item["source_image"]["image_id"]).name for item in validation)
    groups = defaultdict(list)
    for row, group in zip(rows, joined_groups(rows), strict=True):
        groups[int(group)].append(row)
    grouped, excluded = {}, []
    for members in groups.values():
        identifier = "group-" + rank(sorted(row["sample_id"] for row in members))[:16]
        if any(Path(staged[row["sample_id"]]["cached_image"]).name in exposed for row in members):
            excluded.append(identifier)
        else:
            grouped[identifier] = members
    return grouped, excluded


def candidates(cache, grouped, staged):
    by_group = {}
    for group, members in grouped.items():
        entries = []
        for row in members:
            source = staged[row["sample_id"]]
            label = staged_path(cache, source["cached_label"], "labels")
            if digest(label) != row["annotation_sha256"]:
                raise ValueError(f"Changed staged validation annotation: {label.name}")
            for line_index, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                name, *coordinates = line.split()
                class_id = int(name)
                box = [float(v) for v in coordinates]
                if (class_id not in CLASSES or len(box) != 4 or not all(0 <= value <= 1 for value in box)):
                    raise ValueError(f"Unexpected YOLO annotation {label.name}:{line_index}")
                edge = min(box[2:])
                if edge < MIN_EDGE:
                    continue
                crop_id = "ocr-" + rank([row["sample_id"], line_index])[:20]
                entries.append({"crop_id": crop_id, "group_id": group, "row": row, "class_id": class_id,
                                "line": line_index, "box": box, "small_box": edge <= SMALL_EDGE})
        if entries:
            by_group[group] = entries
    return by_group


def split_groups(by_group):
    # Assign connected groups once, before predictions. Balance class availability
    # when selecting a deterministic partition among seeded alternatives.
    groups = sorted(by_group)
    if len(groups) < 2:
        raise ValueError("Insufficient connected components for a held-out OCR partition")
    size = max(1, min(len(groups)-1, round(.4 * len(groups))))
    support = {group: {row["class_id"] for row in by_group[group]} for group in groups}
    all_classes = set.union(*support.values())
    best = None
    for attempt in range(256):
        ranked = sorted(groups, key=lambda group: rank([attempt, group]))
        development, assessment = set(ranked[:size]), set(ranked[size:])
        missing = sum(len(all_classes - set.union(*(support[group] for group in partition)))
                      for partition in (development, assessment))
        if best is None or missing < best[0]:
            best = missing, development, assessment
        if not missing:
            break
    return {"calibration": best[1], "held_out_assessment": best[2]}


def select(by_group, groups, quotas):
    pool = [row for group in groups for row in by_group[group]]
    by_class = {class_id: sorted((row for row in pool if row["class_id"] == class_id),
                                key=lambda row: rank(row["crop_id"])) for class_id in CLASSES}
    chosen, source_counts, pair_counts, ids = [], Counter(), Counter(), set()

    def pick(rows, small=None):
        available = [row for row in rows if row["crop_id"] not in ids and source_counts[row["group_id"]] < GROUP_CAP
                     and pair_counts[row["group_id"], row["class_id"]] < 2
                     and (small is None or row["small_box"] == small)]
        if not available:
            return None
        return min(available, key=lambda row: (source_counts[row["group_id"]], rank(row["crop_id"])))

    def include(row):
        chosen.append(row)
        ids.add(row["crop_id"])
        source_counts[row["group_id"]] += 1
        pair_counts[row["group_id"], row["class_id"]] += 1

    for class_id in sorted(CLASSES, key=lambda key: (len(by_class[key]), key)):
        for i in range(quotas[class_id]):
            rows = by_class[class_id]
            row = pick(rows, small=i % 3 == 0) or pick(rows)
            if row:
                include(row)
    for _ in range(sum(quotas) - len(chosen)):
        row = pick(pool)
        if row:
            include(row)
    return chosen


def render(chosen, staged, cache, output):
    folder = output / "annotation" / "crops"
    folder.mkdir(parents=True, exist_ok=True)
    opened = {}
    samples = []
    try:
        for crop in chosen:
            row = crop["row"]
            image_path = staged_path(cache, staged[row["sample_id"]]["cached_image"], "images")
            if image_path not in opened:
                if digest(image_path) != row["image_sha256"]:
                    raise ValueError(f"Changed validation image: {image_path.name}")
                with Image.open(image_path) as source:
                    opened[image_path] = ImageOps.exif_transpose(source).convert("RGB")
            image = opened[image_path]
            x, y, w, h = crop["box"]
            left = max(0, floor((x-w/2)*image.width)-4)
            top = max(0, floor((y-h/2)*image.height)-4)
            right = min(image.width, ceil((x+w/2)*image.width)+4)
            bottom = min(image.height, ceil((y+h/2)*image.height)+4)
            if left >= right or top >= bottom:
                raise ValueError(f"Degenerate selected crop {crop['crop_id']}")
            target = folder / f"{crop['crop_id']}.png"
            image.crop((left, top, right, bottom)).save(target)
            samples.append({
                "crop_id": crop["crop_id"], "source_id": row["sample_id"], "group_id": crop["group_id"],
                "source_photo_id": row["source_group_id"], "physical_board_id": row["physical_board_group_id"] or None,
                "class_id": crop["class_id"], "class_name": CLASSES[crop["class_id"]], "partition": crop["partition"],
                "small_box_sampling_stratum": crop["small_box"], "source_sha256": row["image_sha256"],
                "source_dimensions": list(image.size), "source_image_basename": image_path.name,
                "annotation_sha256": row["annotation_sha256"], "annotation_line": crop["line"],
                "source_split": "val", "crop_box": [left, top, right, bottom],
                "crop_path": target.relative_to(output).as_posix(), "crop_sha256": digest(target),
                "reference_status": "pending_human_review",
            })
    finally:
        for image in opened.values():
            image.close()
    return sorted(samples, key=lambda row: rank(row["crop_id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    start = perf_counter()
    if (args.output / "evaluation_dataset_manifest.json").exists():
        raise SystemExit("Annotation packet already exists. Use a new output directory for a separate sampling run.")
    rows, staged, fingerprint = frozen_inputs(args.cache)
    grouped, excluded = grouped_rows(rows, staged)
    available = candidates(args.cache, grouped, staged)
    partitions = split_groups(available)
    quotas = [max(1, round(.4 * n)) for n in QUOTA]
    quotas[3] -= sum(quotas) - 32
    selected = []
    for partition, groups in partitions.items():
        targets = quotas if partition == "calibration" else [total - base for total, base in zip(QUOTA, quotas)]
        for row in select(available, groups, targets):
            selected.append({**row, "partition": partition})
    print(f"Selected {len(selected)} blinded crops from {len({r['group_id'] for r in selected})} groups", flush=True)
    samples = render(selected, staged, args.cache, args.output)
    manifest = {
        "schema_version": 1, "dataset_id": "reclaim-ocr-val-review-v1", "snapshot": SNAPSHOT,
        "source_manifest": MANIFEST.relative_to(ROOT).as_posix(), "source_manifest_sha256": fingerprint,
        "authorization": "internal_noncommercial_academic_only", "source_split": "val",
        "reference_origin": "pending_manual_transcription; YOLO labels contain only class and bounding-box geometry",
        "seed": SEED, "class_target_quotas": dict(zip(CLASSES.values(), QUOTA)),
        "grouping_fields": list(GROUP_FIELDS), "excluded_prior_ocr_groups": excluded,
        "group_cap": GROUP_CAP, "group_class_cap": 2, "small_box_normalized_edge": SMALL_EDGE,
        "minimum_normalized_edge": MIN_EDGE, "crop_padding_pixels": 4,
        "physical_board_independence": "not established",
        "counts": {"crops": len(samples), "annotated_and_verified": 0, "groups": len({r["group_id"] for r in samples}),
                   "by_class": dict(Counter(row["class_name"] for row in samples)),
                   "by_partition": dict(Counter(row["partition"] for row in samples)),
                   "small_stratum": sum(row["small_box_sampling_stratum"] for row in samples)},
        "samples": samples,
    }
    write_json(args.output / "evaluation_dataset_manifest.json", manifest)
    template = (ROOT / "scripts/ocr_annotation_review.html").read_text(encoding="utf-8")
    blind_data = [{key: row[key] for key in ("crop_id", "source_id", "group_id", "class_name", "crop_path")} for row in samples]
    embedded = canonical({"dataset_id": manifest["dataset_id"], "manifest_sha256":
                          digest(args.output / "evaluation_dataset_manifest.json"), "samples": blind_data}).decode("ascii")
    (args.output / "annotate.html").write_text(template.replace("__ANNOTATION_PACKET__", embedded.replace("<", "\\u003c")),
                                             encoding="utf-8")
    print(f"Annotation packet ready in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

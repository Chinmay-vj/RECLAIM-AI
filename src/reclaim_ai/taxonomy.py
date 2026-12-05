"""Phase 2.4 reports derived from the existing audit artifacts."""

from collections import Counter, defaultdict
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def classification_groups(manifest, specs):
    """Group readable original photographs using the audit's eligibility flags."""
    groups = defaultdict(list)
    for row in manifest:
        dataset = row["dataset_id"]
        if dataset not in specs or not row["original_class"]:
            continue
        if (row["image_type"] == "photograph" and row["is_readable"] == "True"
                and row["eligible_for_classification_training"] == "True"):
            groups[dataset, row["original_class"]].append(row["relative_source_path"])
    return groups


def review_sheets(groups, specs, destination, seed):
    """Decode three reproducibly selected originals per audited source class."""
    destination.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    samples = []
    for dataset in sorted(specs):
        classes = sorted(
            ((name, files) for (source, name), files in groups.items() if source == dataset),
            key=lambda entry: entry[0].casefold(),
        )
        for page, offset in enumerate(range(0, len(classes), 8), 1):
            batch = classes[offset:offset + 8]
            filename = f"{dataset}_{page:02}.jpg"
            with Image.new("RGB", (720, 144 * len(batch)), "#f0f0f0") as sheet:
                draw = ImageDraw.Draw(sheet)
                for index, (name, files) in enumerate(batch):
                    y = index * 144
                    draw.text((8, y + 4), name, fill="black")
                    for column, relative in enumerate(rng.sample(sorted(files), min(3, len(files)))):
                        root = specs[dataset].root
                        path = (root / relative).resolve()
                        if not path.is_relative_to(root):
                            raise ValueError(f"Manifest path escapes dataset root: {relative}")
                        with Image.open(path) as image:
                            image.thumbnail((224, 118))
                            sheet.paste(image.convert("RGB"), (column * 240 + 8, y + 21))
                        samples.append({
                            "dataset_id": dataset, "original_class": name,
                            "path": relative, "sheet": filename, "row": index + 1,
                        })
                sheet.save(destination / filename, quality=88)
    return samples


def build_mappings(audited, groups, configuration):
    classes = configuration["classification_classes"]
    expected = {0: "pcb_assembly", 1: "discrete_electronic_component",
                2: "complete_electronic_device", 3: "other_electronic_waste"}
    if classes != expected:
        raise ValueError("Canonical classification IDs and names must match the stable taxonomy.")
    configured = {
        (dataset, name): (decision, rationale)
        for dataset, mappings in configuration["source_classes"].items()
        for name, (decision, rationale) in mappings.items()
    }
    keys = {(row["dataset_id"], row["original_class"]) for row in audited}
    if len(keys) != len(audited) or keys != configured.keys() or groups.keys() - keys:
        raise ValueError(f"Source class coverage differs from audit: {keys ^ configured.keys()}")
    records = []
    for row in audited:
        key = row["dataset_id"], row["original_class"]
        decision, rationale = configured[key]
        review = decision == "review_required"
        if not rationale or (not review and (type(decision) is not int or decision not in classes)):
            raise ValueError(f"Invalid mapping for {key}")
        count = len(groups.get(key, ()))
        if count != int(row["raw_readable"]):
            raise ValueError(f"Manifest count disagrees with audit for {key}")
        records.append({
            "dataset_id": key[0], "original_class": key[1],
            "target_class_id": None if review else decision,
            "target_class_name": None if review else classes[decision],
            "mapping_status": "review_required" if review else "candidate",
            "mapping_rationale": rationale, "raw_candidate_count": 0 if review else count,
            "readable_original_count": count, "augmented_count": int(row["augmented_images"]),
            "review_requirement": rationale if review else "",
            "source_role": configuration["source_roles"][key[0]],
        })
    return records


def validate_detection(local_classes, audited, configuration):
    names = configuration["detection_classes"]
    rare = configuration["rare_detection_ids"]
    retrieval = configuration["material_retrieval"]
    if (set(names) != set(range(13)) or names != local_classes
            or len(audited) != len(names)
            or names != {int(row["class_id"]): row["class_name"] for row in audited}
            or set(rare) != {6, 8, 10} or set(retrieval) != set(names)):
        raise ValueError("Detection IDs disagree across taxonomy, data.yaml, and audit.")
    if retrieval[12]["material_estimation_eligibility"] != "excluded":
        raise ValueError("Marker must be excluded from material estimation.")
    if retrieval[11]["material_estimation_eligibility"] != "requires_identification":
        raise ValueError("Other requires additional identification.")
    return [
        {**row, "rare_class_evaluation": int(row["class_id"]) in rare}
        for row in audited
    ], [
        {"detection_class_id": index, "canonical_component_name": name, **retrieval[index]}
        for index, name in sorted(names.items())
    ]


def candidate_counts(records):
    totals = Counter()
    by_source = defaultdict(Counter)
    for row in records:
        if row["mapping_status"] == "candidate":
            name = row["target_class_name"]
            totals[name] += row["raw_candidate_count"]
            by_source[row["dataset_id"]][name] += row["raw_candidate_count"]
    return dict(totals), dict(by_source)

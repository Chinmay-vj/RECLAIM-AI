"""Generate Phase 2.4 class mappings and review artifacts from the audit manifest."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclaim_ai.config import load_config
from reclaim_ai.dataset_audit.discovery import load_dataset_specs
from reclaim_ai.taxonomy import (
    build_mappings, candidate_counts, classification_groups, read_csv,
    review_sheets, validate_detection,
)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    started = perf_counter()
    root = load_config().project_root
    meta = root / "datasets" / "metadata"
    out = root / "reports" / "phase_2_4"
    configuration = yaml.safe_load((root / "configs/taxonomies.yaml").read_text(encoding="utf-8"))
    specs = {
        spec.dataset_id: spec for spec in load_dataset_specs(root, root / "configs/dataset_audit.yaml")
        if not spec.inactive_reason
    }
    classification = {key: spec for key, spec in specs.items() if spec.kind == "classification"}
    print("Validating taxonomy against audit artifacts and local detection YAML", flush=True)
    groups = classification_groups(read_csv(meta / "dataset_manifest.csv"), classification)
    mappings = build_mappings(read_csv(meta / "classification_class_counts.csv"), groups, configuration)
    detection_root = specs["pcb_component_hr"].root
    data = yaml.safe_load((detection_root / "data.yaml").read_text(encoding="utf-8-sig"))
    names = data["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    if data["nc"] != len(names):
        raise ValueError("Detection YAML class count does not match its names.")
    detection, retrieval = validate_detection(
        names, [row for row in read_csv(meta / "detection_class_counts.csv")
                if row["dataset_id"] == "pcb_component_hr"], configuration,
    )
    provenance = yaml.safe_load((meta / "curated_sources.yaml").read_text(encoding="utf-8"))
    validation_time = perf_counter() - started
    print(f"Validated {len(mappings)} source classes in {validation_time:.2f}s", flush=True)
    sample_start = perf_counter()
    print("Generating deterministic contact sheets from audited originals", flush=True)
    samples = review_sheets(groups, classification, out / "contact_sheets", seed=23)
    sampling_time = perf_counter() - sample_start
    print(f"Decoded {len(samples)} samples in {sampling_time:.2f}s", flush=True)
    totals, by_source = candidate_counts(mappings)
    write_csv(out / "source_class_mappings.csv", mappings)
    write_csv(out / "detection_class_statistics.csv", detection)
    write_csv(out / "review_samples.csv", samples)
    inventory = [
        {"dataset_id": row["dataset_id"], "relative_source_path": relative,
         "target_class_id": row["target_class_id"], "target_class_name": row["target_class_name"],
         "source_role": row["source_role"]}
        for row in mappings if row["mapping_status"] == "candidate"
        for relative in sorted(groups[row["dataset_id"], row["original_class"]])
    ]
    write_csv(out / "classification_candidates.csv", inventory)
    (out / "material_retrieval.json").write_text(json.dumps({
        "primary_target_metals": configuration["primary_target_metals"],
        "candidate_terms_are_verified_compositions": False,
        "components": retrieval,
    }, indent=2) + "\n", encoding="utf-8")
    held = [row for row in mappings if row["mapping_status"] == "review_required"]
    ratio = max(totals.values()) / min(totals.values())
    lines = [
        "# Phase 2.4 class selection and annotation mapping", "",
        "EfficientNet-B0 candidates cover e-waste classification and PCB input validation. "
        "PCB subtype is supplied manually.", "",
        "## Classification candidate inventory", "",
        "| Class | ETID V1 supplementary | ETID V2 primary | Laptop V4 | Total |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in configuration["classification_classes"].values():
        counts = [by_source.get(dataset, {}).get(name, 0) for dataset in ("etid_v1", "etid_v2", "laptop_components_v4")]
        lines.append(f"| {name} | {counts[0]} | {counts[1]} | {counts[2]} | {totals.get(name, 0)} |")
    lines.extend([
        "", f"Total candidates {len(inventory):,}. Largest-to-smallest class ratio {ratio:.2f}:1. "
        "Counts are audited readable originals before deduplication. Unique counts are pending. "
        "ETID V1 is supplementary pending deduplication. No final splits were assigned.",
        f"Excluded {sum(row['augmented_count'] for row in mappings):,} supplied augmented images "
        f"and {sum(row['readable_original_count'] for row in held):,} originals pending class review.",
        "Contact sheets sample three originals per source class. Mapping rationales reflect the reviewed "
        "Phase 2.3 snapshot. Per-image label acceptance remains pending.",
        "", "## Classes held for review", "",
    ])
    lines.extend(f"- {row['dataset_id']} / {row['original_class']}. {row['mapping_rationale']}" for row in held)
    lines.extend([
        "", "## Detection and material retrieval", "",
        "All 13 original YOLO IDs are retained. PCB DSLR remains a separate candidate IC evaluation source.",
        "", "| Class | Valid boxes | Images | Rare-class evaluation | Material family |",
        "|---|---:|---:|---|---|",
    ])
    for stat, material in zip(detection, retrieval, strict=True):
        lines.append(f"| {stat['class_name']} | {stat['valid_bounding_boxes']} | {stat['images_with_class']} "
                     f"| {'Yes' if stat['rare_class_evaluation'] else ''} | {material['component_family']} |")
    lines.extend([
        "", "See [split-level detection counts](detection_class_statistics.csv) and the detailed "
        "[material retrieval mappings](material_retrieval.json). Cu, Au and Ag are search targets. "
        "Candidate terms do not establish composition. Other requires identification. Marker is excluded.",
        "", "## Remaining readiness blockers", "",
        "- Resolve ETID V1/V2 and within-source deduplication before counting unique candidates.",
        "- Resolve PCB Component HR cross-split source-photo leakage, verify physical-board group identities, "
        "review crop-to-full-image overlap with PCB DSLR, and review strict box boundary flags.",
        "- Verify PCB DSLR annotation overlays and source independence before using it for IC evaluation.",
        f"- {provenance['pcb_component_hr']['unresolved_provenance']} "
        f"Commercial use and redistribution require author contact. {provenance['pcb_component_hr']['revision']}",
        "- Resolve classification source licence evidence and adjudicate held classes and sample-level labels.",
        "", f"Validation {validation_time:.3f}s. Contact sheets {sampling_time:.3f}s. "
        f"Elapsed before report write {perf_counter() - started:.3f}s.", "",
    ])
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(inventory):,} candidates and the Phase 2.4 report in {perf_counter() - started:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

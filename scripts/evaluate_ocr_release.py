"""Run the locked real-crop evaluation after receiving verified human annotations."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reclaim_ai.ocr_contract import read_json, write_json
from reclaim_ai.ocr_evaluation import SCORABLE, file_sha, load_references, score, verify_release_files
from reclaim_ai.ocr_worker_client import OCRWorker, load_settings

RELEASE = ROOT / "reports/phase_5_4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    final = read_json(RELEASE / "final_configuration.json")
    verify_release_files(ROOT, final)
    manifest = RELEASE / "evaluation_dataset_manifest.json"
    references, exclusions = load_references(args.annotations, manifest)
    eligible = [row for row in references if row["legibility"] in SCORABLE]
    if not eligible:
        raise SystemExit("No verified scorable human reference annotations. No OCR was started.")
    if (args.output_dir / "reference_receipt.json").exists():
        raise SystemExit("Use a new output directory to preserve the prior evaluation receipt.")
    jobs = []
    for row in eligible:
        path = (RELEASE / row["crop_path"]).resolve()
        if not path.is_relative_to((RELEASE / "annotation" / "crops").resolve()) or file_sha(path) != row["crop_sha256"]:
            raise SystemExit(f"Crop path or fingerprint differs from packet: {row['crop_id']}")
        x0, y0, x1, y1 = row["crop_box"]
        jobs.append({"id": row["crop_id"], "path": str(path), "crop_box": row["crop_box"],
                     "crop_size": [x1-x0, y1-y0], "source_size": row["source_dimensions"]})
    receipt = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
               "release": final["release_id"], "final_configuration_sha256": file_sha(RELEASE / "final_configuration.json"),
               "protocol_sha256": file_sha(RELEASE / "evaluation_protocol.json"), "manifest_sha256": file_sha(manifest),
               "human_annotation_sha256": file_sha(args.annotations), "verified_count": len(references),
               "independent_second_review_count": sum(row["independent_second_reviewer"] for row in references),
               "scorable_count": len(eligible), "unverified_reference_exclusions": exclusions}
    write_json(args.output_dir / "reference_receipt.json", receipt)
    settings = load_settings()
    if args.cache_dir is not None:
        settings["cache"]["directory"] = str(args.cache_dir.resolve())
    items, batches = {}, []
    with OCRWorker(settings) as worker:
        for start in range(0, len(jobs), settings["max_crops"]):
            subset = jobs[start:start+settings["max_crops"]]
            print(f"Running reviewed crops {start+1}-{start+len(subset)} of {len(jobs)}", flush=True)
            response = worker.run(subset)
            items.update((row["id"], row) for row in response["results"])
            batches.append({key: response[key] for key in ("request_id", "status", "error", "cache", "metrics")})
            write_json(args.output_dir / "ocr_observations.json", {"items": items, "batches": batches})
    metrics, confidence = score(references, items)
    for mode in metrics.values():
        for partition in mode.values():
            # Small-sample scores are descriptive and may include failed OCR calls.
            partition["descriptive_only"] = partition["overall"]["raw"]["exact_match"]["denominator"] < 24
    write_json(args.output_dir / "ocr_evaluation_metrics.json", {
        "results": metrics, "reference_receipt": receipt,
        "elapsed_seconds": perf_counter() - started, "worker_errors": [batch["error"] for batch in batches if batch["error"]],
        "complete_worker_responses": len(items) == len(jobs),
        "grouped_assessment_scope": "staged detection validation crops; physical-board independence unestablished",
    })
    write_json(args.output_dir / "confidence_analysis.json", confidence)
    print(f"Reviewed evaluation saved in {perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Compare bounded preprocessing policies using one local PaddleOCR instance."""

from contextlib import ExitStack
from hashlib import file_digest
import json
from pathlib import Path
import socket
from statistics import median
import subprocess
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from smoke_test_paddleocr import ComponentOCR, ROOT, deny_network, synthetic_cases, validation_crops
from reclaim_ai.ocr_preprocessing import (
    Geometry, enhance, load_config, recognize_crop, resize_crop, rgb_array, variant,
)

OUT = ROOT / "reports/phase_5_2"
PRIOR = ROOT / "reports/phase_5_1"
MODES = ("baseline", "rotation", "adaptive")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(name, data):
    path = OUT / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprints():
    paths = read(PRIOR / "environment.json")["protected_inputs_sha256"]
    with (ROOT / "configs/paddleocr.yaml").open("rb") as stream:
        current = {"configs/paddleocr.yaml": file_digest(stream, "sha256").hexdigest()}
    for path, expected in paths.items():
        with (ROOT / path).open("rb") as stream:
            current[path] = file_digest(stream, "sha256").hexdigest()
        if current[path] != expected:
            raise ValueError(f"Protected Phase 4 or Phase 3 input changed: {path}")
    for name, receipt in read(PRIOR / "model_inventory.json")["models"].items():
        for filename, metadata in receipt["files"].items():
            path = Path(receipt["path"]) / filename
            with path.open("rb") as stream:
                actual = file_digest(stream, "sha256").hexdigest()
            if actual != metadata["sha256"]:
                raise ValueError(f"OCR model changed: {name}/{filename}")
            current[str(path)] = actual
    return current


def new_cases():
    specifications = (
        ("TL072", 270, 24, 42, (168, 65), (192, 199, 205)),
        ("47n", 270, 16, 104, (92, 43), (159, 165, 169)),
        ("CD4017", 90, 24, 42, (156, 64), (179, 188, 192)),
        ("IRFZ44N", 180, 23, 56, (168, 61), (179, 171, 158)),
        ("BZX55", 0, 18, 120, (112, 40), (171, 178, 182)),
        ("R27", 0, 13, 75, (66, 32), (190, 185, 179)),
        ("", 0, 16, 99, (84, 48), (155, 159, 163)),
    )
    for text, angle, font_size, shade, size, background in specifications:
        image = Image.new("RGB", size, background)
        if text:
            font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", font_size)
            ImageDraw.Draw(image).text((size[0]//2, size[1]//2), text, fill=(shade,)*3, font=font, anchor="mm")
        condition = f"rotated_{angle}" if angle else ("small_low_contrast" if text else "blank")
        yield text, condition, image.rotate(angle, expand=True)


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, char in enumerate(left, 1):
        row = [i]
        for j, other in enumerate(right, 1):
            row.append(min(row[-1]+1, previous[j]+1, previous[j-1]+(char != other)))
        previous = row
    return previous[-1]


def summaries(rows, mode):
    nonblank = [row for row in rows if row["expected"]]
    results = [row["policies"][mode] for row in rows]
    exact = sum(row["policies"][mode]["exact"] for row in nonblank)
    edits = sum(row["policies"][mode]["edit_distance"] for row in nonblank)
    chars = sum(len(row["expected"]) for row in nonblank)
    return {"nonblank": len(nonblank), "exact": exact, "accuracy": exact / len(nonblank) if nonblank else None,
            "character_edits": edits, "reference_characters": chars, "cer": edits / chars if chars else None,
            "blank_cases": len(rows) - len(nonblank),
            "blank_false_recognition": sum(not row["expected"] and bool(row["policies"][mode]["text"]) for row in rows),
            "ambiguous": sum(result["ambiguous"] for result in results)}


def orientation_summary(synthetic):
    by_angle, inverse_selection = {}, {}
    for angle in (0, 90, 180, 270):
        rows = [row for row in synthetic if row["expected"] and row["input_rotation_ccw"] == angle]
        by_angle[angle] = {mode: summaries(rows, mode) for mode in MODES}
        inverse_selection[angle] = {
            mode: {"selected_inverse": sum(
                (row["policies"][mode]["selected"] or {}).get("rotation_ccw") == (-angle % 360)
                for row in rows), "cases": len(rows)}
            for mode in ("rotation", "adaptive")
        }
    return {
        "by_input_rotation_ccw": by_angle,
        "selected_inverse_rotation_by_input_ccw": inverse_selection,
        "rotation_only_has_all_four_hypotheses": all(
            {row["rotation_ccw"] for row in case["policies"]["rotation"]["candidates"]}
            | {row["geometry"]["angle_ccw"] for row in case["policies"]["rotation"]["deduplicated"]}
            == {0, 90, 180, 270} for case in synthetic),
        "ambiguous_adaptive_cases": [row["case_id"] for row in synthetic if row["policies"]["adaptive"]["ambiguous"]],
    }


def coordinate_receipt():
    size = (21, 11)
    resized = (42, 33)
    crop = np.array([[0., 0.], [20., 0.], [20., 10.], [0., 10.], [4.25, 6.75]])
    x, y = ((crop + .5) * np.divide(resized, size) - .5).T
    width, height = resized
    oriented = {0: (x, y), 90: (y, width-1-x), 180: (width-1-x, height-1-y), 270: (height-1-y, x)}
    rows = {}
    for angle, points in oriented.items():
        result = Geometry(size, resized, angle).inverse(np.column_stack(points))
        error = float(np.abs(result - crop).max())
        assert error < 1e-10
        rows[angle] = error
    return {"pixel_center_round_trip_max_error_px": rows, "fixture_original_size": size,
            "fixture_resized_size": resized, "clipping_domain": "original crop pixel centers",
            "source_offset_convention": "Phase 4 crop_xyxy_pixels top-left added after clipping",
            "real_source_polygons_checked": 0}


class Evaluation:
    def __init__(self, backend, config):
        self.backend = backend
        self.config = config
        self.live_times = []
        self.cache_hits = 0
        self.historical_hits = 0

    def run(self, image, cached=None, *, crop=None, source_size=None, modes=MODES):
        memo, estimates = {}, []
        array = rgb_array(image, self.config)
        signature = lambda pixels: variant((pixels.shape[1], pixels.shape[0]), pixels, "memo", 0).fingerprint()
        if cached is not None:
            memo[signature(array)] = (cached["regions"], cached["seconds"], True)

        def predict(pixels):
            key = signature(pixels)
            if key in memo:
                regions, measured, historical = memo[key]
                self.cache_hits += 1
                self.historical_hits += historical
            else:
                start = perf_counter()
                regions = self.backend.predict(pixels)
                measured = perf_counter() - start
                self.live_times.append(measured)
                memo[key] = (regions, measured, False)
            estimates.append(measured)
            return regions

        policies = {}
        for mode in modes:
            estimates.clear()
            result = recognize_crop(array, predict, self.config, mode=mode, crop=crop, source_size=source_size)
            # Exclude evaluator-only cache bookkeeping from the inference time. A standalone
            # policy would pay each unique candidate's measured OCR call once.
            result["end_to_end_estimate_seconds"] = result["preprocessing_and_selection_seconds"] + sum(estimates)
            result["standalone_ocr_seconds"] = sum(estimates)
            for candidate, measured in zip(result["candidates"], estimates, strict=True):
                candidate["standalone_ocr_seconds"] = measured
            result["text"] = result["selected"]["text"] if result["selected"] else ""
            policies[mode] = result
        return policies


def export_example(case_id, image, selected, config):
    folder = OUT / "examples"
    folder.mkdir(exist_ok=True)
    image.save(folder / f"{case_id}_before.png")
    pixels = rgb_array(image, config)
    operations = selected["transformations"] if selected else ()
    size = image.size
    if "upscale" in operations:
        pixels = resize_crop(pixels, config)
    if any(op in operations for op in ("clahe_luminance", "grayscale", "median_3x3", "mild_sharpen")):
        pixels, _ = enhance(pixels, config)
    angle = selected["rotation_ccw"] if selected else 0
    result = variant(size, pixels, "example", angle)
    Image.fromarray(np.ascontiguousarray(result.image)).save(folder / f"{case_id}_selected.png")


def main():
    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    before = fingerprints()
    config = load_config()
    save("preprocessing_configuration.json", config)
    readiness = read(PRIOR / "technical_readiness.json")
    prior = read(PRIOR / "smoke_test_results.json")["devices"]["gpu:0"]["synthetic"]
    original = list(zip(synthetic_cases(), prior, strict=True))
    assert readiness["offline_acceptance_passed"] and readiness["devices"]["gpu:0"]["status"] == "passed"
    assert all(expected == cached["expected"] and condition == cached["condition"]
               for (expected, condition, _), cached in original)
    cases = [(*fixture, cached, "phase_5_1") for fixture, cached in original]
    cases.extend((*fixture, None, "phase_5_2") for fixture in new_cases())
    coordinate = coordinate_receipt()
    print("Starting one offline RTX 3080 PaddleOCR instance", flush=True)
    with ExitStack() as stack:
        for name in ("connect", "connect_ex"):
            stack.enter_context(patch.object(socket.socket, name, deny_network))
        stack.enter_context(patch.object(socket, "getaddrinfo", deny_network))
        start = perf_counter()
        backend = ComponentOCR(device="gpu:0")
        initialization = perf_counter() - start
        print(f"Initialization {initialization:.2f}s. Evaluating {len(cases)} synthetic crops.", flush=True)
        evaluator = Evaluation(backend, config)
        synthetic = []
        for i, (expected, condition, image, cached, family) in enumerate(cases, 1):
            case_id = f"synthetic_{i:02}"
            policies = evaluator.run(image, cached)
            for result in policies.values():
                result["exact"] = result["text"] == expected
                result["edit_distance"] = edit_distance(expected, result["text"])
            angle = int(condition.rsplit("_", 1)[1]) if condition.startswith("rotated_") else 0
            row = {"case_id": case_id, "expected": expected, "condition": condition, "fixture_set": family,
                   "input_rotation_ccw": angle, "baseline_reused": cached is not None, "policies": policies}
            synthetic.append(row)
            if i in {4, 7, 8, 10, 11, 14}:
                export_example(case_id, image, policies["adaptive"]["selected"], config)
            print(f"{i:02}/{len(cases)} {condition}: {expected!r} -> "
                  f"{[policies[m]['text'] for m in MODES]!a} | elapsed {perf_counter()-started:.1f}s", flush=True)
        real = []
        phase4 = read(ROOT / "reports/phase_4_6/inference_smoke.json")
        dimensions = {record["image_id"]: (record["width"], record["height"]) for record in phase4}
        cached_crops = read(PRIOR / "smoke_test_results.json")["devices"]["gpu:0"]["validation_crops"]
        cached_by_path = {row["crop"]["path"]: row for row in cached_crops}
        for path, crop in validation_crops():
            with Image.open(path) as source:
                rgb_array(source, config)
                image = source.copy()
            policies = evaluator.run(image, cached_by_path.get(crop["path"]), crop=crop,
                                     source_size=dimensions[crop["image_id"]], modes=("baseline", "adaptive"))
            for policy in policies.values():
                for candidate in policy["candidates"]:
                    for region in candidate["regions"]:
                        xy = np.asarray(region["polygon_crop_xy_pixels"])
                        mapped = np.asarray(region["polygon_source_xy_pixels"])
                        assert np.allclose(xy + crop["crop_xyxy_pixels"][:2], mapped)
                        assert np.all(xy >= 0) and np.all(xy <= np.asarray(image.size)-1)
                        coordinate["real_source_polygons_checked"] += 1
            real.append({"crop": crop, "policies": policies})
        before_invalid = len(evaluator.live_times)
        try:
            evaluator.run(np.zeros((0, 2, 3), dtype=np.uint8))
        except ValueError as error:
            invalid = str(error)
        else:
            raise AssertionError("Invalid crop was accepted")
        assert len(evaluator.live_times) == before_invalid
        import paddle
        peak = int(paddle.device.cuda.max_memory_allocated(0))
    assert fingerprints() == before
    save("synthetic_evaluation.json", {"cases": synthetic, "invalid_input_rejected": invalid})
    save("baseline_comparison.json", {"synthetic": {mode: summaries(synthetic, mode) for mode in MODES},
                                     "validation_qualitative_only": real})
    save("orientation_analysis.json", orientation_summary(synthetic))
    save("coordinate_validation.json", coordinate)
    total_memory = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total",
                                            "--format=csv,noheader,nounits"], text=True).splitlines()[0]
    metrics = {}
    for mode in MODES:
        values = [row["policies"][mode] for row in synthetic]
        calls = [row["ocr_calls"] for row in values]
        latency = [row["end_to_end_estimate_seconds"] for row in values]
        metrics[mode] = {"ocr_calls": sum(calls), "mean_candidate_count": float(np.mean(calls)),
                         "median_candidate_count": median(calls), "median_end_to_end_ms": median(latency)*1000,
                         "p95_end_to_end_ms": float(np.percentile(latency, 95))*1000,
                         "median_preprocessing_and_selection_ms": median(
                             row["preprocessing_and_selection_seconds"] for row in values)*1000}
    save("performance_metrics.json", {
        "initialization_count": 1, "initialization_seconds": initialization,
        "live_ocr_calls_including_validation": len(evaluator.live_times),
        "cached_prediction_uses": evaluator.cache_hits, "historical_prediction_uses": evaluator.historical_hits,
        "live_median_ocr_ms": median(evaluator.live_times)*1000,
        "live_p95_ocr_ms": float(np.percentile(evaluator.live_times, 95))*1000,
        "estimated_standalone_policies": metrics,
        "peak_paddle_allocated_gpu_bytes": peak, "device_total_memory_mib": int(total_memory),
        "elapsed_seconds": perf_counter()-started,
        "timing_method": "Sequential GPU calls. Standalone end-to-end estimates sum per-image preprocessing and "
                         "the measured durations of the distinct candidates, including Phase 5.1 times for reused rows.",
    })
    print(f"Phase 5.2 evaluation saved in {perf_counter()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()

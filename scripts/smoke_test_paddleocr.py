"""Run a bounded, offline Phase 5.1 OCR smoke test on synthetic and validation crops."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import sys
from time import perf_counter
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reclaim_ai.ocr_backend import ComponentOCR

OUT = ROOT / "reports/phase_5_1"


def save(name, data):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def synthetic_cases():
    rows = (
        ("LM358", "normal", 38, 30, 0), ("NE555", "normal", 38, 30, 0),
        ("ATMEGA328P", "normal", 38, 30, 0), ("103", "small", 15, 30, 0),
        ("472", "low_contrast", 35, 168, 0), ("100uF", "normal", 38, 30, 0),
        ("25V", "rotated_90", 38, 30, 90), ("1N4148", "rotated_180", 38, 30, 180),
        ("", "blank", 38, 30, 0),
    )
    for expected, condition, size, shade, angle in rows:
        image = Image.new("RGB", (260, 88), (206,) * 3)
        if expected:
            font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", size)
            ImageDraw.Draw(image).text((130, 44), expected, font=font, fill=(shade,) * 3, anchor="mm")
        yield expected, condition, image.rotate(angle, expand=True)


def validation_crops():
    phase4 = ROOT / "reports/phase_4_6"
    smoke = phase4 / "inference_smoke.json"
    if not smoke.is_file():
        return
    for image in json.loads(smoke.read_text(encoding="utf-8")):
        source = Path(image["image_id"])
        if source.parent.name != "val":
            raise ValueError("Only existing validation component crops are permitted")
        crops = [d["crop"] for d in image["detections"] if d.get("crop")]
        for crop in sorted(crops, key=lambda c: c["width"] * c["height"], reverse=True)[:2]:
            path = Path(crop["path"]).resolve()
            if not path.is_relative_to((phase4 / "inference_smoke").resolve()) or crop["image_id"] != image["image_id"]:
                raise ValueError("Validation crop does not match the Phase 4 contract")
            if path.is_file():
                yield path, crop


def deny_network(*args, **kwargs):
    raise RuntimeError("Offline OCR smoke attempted network access")


def timed_prediction(ocr, image, **result):
    start = perf_counter()
    regions = ocr.predict(image)
    return {**result, "regions": regions, "seconds": perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", choices=["cpu", "gpu:0"], default=["cpu"])
    args = parser.parse_args()
    outputs, timings = {}, {}
    with ExitStack() as stack:
        for name in ("connect", "connect_ex"):
            stack.enter_context(patch.object(socket.socket, name, deny_network))
        stack.enter_context(patch.object(socket, "getaddrinfo", deny_network))
        for device in args.devices:
            print(f"Initializing {device} from verified local files", flush=True)
            start = perf_counter()
            ocr = ComponentOCR(device=device)
            initialized = perf_counter() - start
            print(f"{device} initialized in {initialized:.2f}s", flush=True)
            cases = [timed_prediction(ocr, image, expected=expected, condition=condition)
                     for expected, condition, image in synthetic_cases()]
            for row in cases:
                row["recognized_text"] = " ".join(region["text"] for region in row["regions"])
                row["exact_match"] = row["recognized_text"] == row["expected"]
                print(f"{device} {row['condition']}: {row['expected']!r} -> {row['recognized_text']!r}", flush=True)
            crops = [timed_prediction(ocr, path, crop=crop) for path, crop in validation_crops()]
            try:
                ocr.predict(b"not an image")
            except ValueError as exc:
                invalid = str(exc)
            else:
                raise AssertionError("Invalid OCR input was accepted")
            warm = [timed_prediction(ocr, image)["seconds"]
                    for _, _, image in list(synthetic_cases())[:3]]
            peak = None
            if device == "gpu:0":
                import paddle
                peak = paddle.device.cuda.max_memory_allocated(0)
            passed = all(row["regions"] for row in cases if row["condition"] == "normal") and not cases[-1]["regions"]
            outputs[device] = {"status": "passed" if passed else "failed", "synthetic": cases,
                               "validation_crops": crops, "invalid_input_error": invalid}
            timings[device] = {"initialization_seconds": initialized, "first_inference_seconds": cases[0]["seconds"],
                               "warm_inference_seconds": warm, "peak_paddle_allocated_gpu_bytes": peak}
            save("smoke_test_results.json", {"network_calls_blocked": True, "devices": outputs})
            save("inference_benchmark.json", {"devices": timings, "warm_samples_per_device": 3})
    if any(result["status"] != "passed" for result in outputs.values()):
        raise SystemExit("One or more OCR smoke acceptance checks failed")


if __name__ == "__main__":
    main()

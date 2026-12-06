"""OCR worker implementation. Imported by the isolated Paddle runtime only."""

from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

from PIL import Image, ImageOps

from .ocr_backend import CONFIG as OCR_CONFIG, INVENTORY, ComponentOCR, model_directory
from .ocr_cache import ObservationCache
from .ocr_contract import OBSERVATION, REQUEST, RESPONSE, VERSION, canonical, error, item_failure, read_json, validate
from .ocr_preprocessing import ANGLES, check_dimensions, load_config, recognize_crop, source_offset

import yaml


class InitializationError(RuntimeError):
    pass


def execution_identity(settings, preprocessing):
    ocr = yaml.safe_load(OCR_CONFIG.read_text(encoding="utf-8"))
    inventory = read_json(INVENTORY)
    models = {}
    for key in ("detection", "recognition"):
        name = ocr[key]["model_name"]
        model_directory(Path(ocr["model_cache"]), name, inventory)
        receipt = inventory["models"][name]
        models[key] = {"identifier": name, "revision": receipt["revision"],
                       "files": {filename: info["sha256"] for filename, info in receipt["files"].items()}}
    code = {}
    for filename in ("ocr_backend.py", "ocr_preprocessing.py", "ocr_pipeline.py"):
        with Path(__file__).with_name(filename).open("rb") as stream:
            code[filename] = file_digest(stream, "sha256").hexdigest()
    packages = {name: version(name) for name in (
        "paddleocr", "paddlex", "paddlepaddle-gpu", "numpy", "Pillow", "opencv-contrib-python",
        "nvidia-cuda-runtime-cu12", "nvidia-cudnn-cu12")}
    acceleration = None
    if settings["device"] == "gpu:0":
        import subprocess
        try:
            acceleration = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                text=True, timeout=5).splitlines()[0].strip()
        except (OSError, subprocess.SubprocessError, IndexError):
            acceleration = "unavailable"
    return {"model_version": ocr["model_version"], "models": models, "ocr_configuration": ocr,
            "preprocessing": preprocessing, "mode": settings["mode"], "device": settings["device"],
            "gpu_driver_and_model": acceleration, "python": sys.version.split()[0], "packages": packages,
            "code_sha256": code, "max_regions_per_candidate": settings["max_regions_per_candidate"]}


def load_crop(job, preprocessing, max_file_bytes):
    path = Path(job["path"])
    if not path.is_file():
        raise ValueError(f"Crop file is unavailable: {path}")
    with path.open("rb") as stream:
        payload = stream.read(max_file_bytes + 1)
    if len(payload) > max_file_bytes:
        raise ValueError("Crop file exceeds the configured encoded-byte limit")
    with Image.open(BytesIO(payload)) as source:
        if source.format not in {"PNG", "JPEG", "BMP", "WEBP", "TIFF"}:
            raise ValueError("Unsupported OCR crop format")
        check_dimensions(*source.size, preprocessing)
        image = ImageOps.exif_transpose(source).convert("RGB")
    if job["crop_size"] is not None and tuple(job["crop_size"]) != image.size:
        raise ValueError("Decoded crop dimensions do not match the receipt")
    offset = source_offset(image.size, {"crop_xyxy_pixels": job["crop_box"]}, job["source_size"])
    return image, sha256(payload).hexdigest(), offset


def apply_source_context(observation, offset):
    for candidate in observation["candidates"]:
        for region in candidate["regions"]:
            if offset is not None:
                region["polygon_source_xy_pixels"] = [[x + offset[0], y + offset[1]]
                                                     for x, y in region["polygon_crop_xy_pixels"]]
    if observation["selected"] is not None:
        selected_id = observation["selected"]["candidate_id"]
        observation["selected"] = next(row for row in observation["candidates"] if row["candidate_id"] == selected_id)
    return observation


class OCRPipeline:
    """Synchronous bounded requests with lazy detector/recognizer initialization."""

    def __init__(self, settings, *, backend_factory=ComponentOCR, identity_factory=execution_identity):
        self.settings = settings
        self.preprocessing = load_config()
        self.preprocessing.update({key: min(self.preprocessing[key], settings[key])
                                   for key in ("max_candidates", "max_dimension", "max_pixels")})
        self.preprocessing["rotations_ccw"] = list(ANGLES)
        self.preprocessing["selection"]["adaptive_early_exit"] = False
        self.execution = identity_factory(settings, self.preprocessing)
        self.signature = sha256(canonical(self.execution)).hexdigest()
        self.execution["cache_signature"] = self.signature
        self.cache = ObservationCache(settings["cache"])
        self.backend_factory = backend_factory
        self.backend = None
        self.initialization_count = 0
        self.initialization_seconds = 0.0

    def close(self):
        self.cache.close()

    def predict(self, image):
        if self.backend is None:
            start = perf_counter()
            try:
                self.backend = self.backend_factory(device=self.settings["device"])
            except Exception as exc:
                raise InitializationError(str(exc)) from exc
            self.initialization_count += 1
            self.initialization_seconds = perf_counter() - start
        regions = self.backend.predict(image)
        if len(regions) > self.settings["max_regions_per_candidate"]:
            raise ValueError("OCR candidate exceeded the region budget")
        return regions

    def process_crop(self, job):
        started = perf_counter()
        image, digest, offset = load_crop(job, self.preprocessing, self.settings["max_crop_file_bytes"])
        observation = self.cache.get(digest, self.signature)
        hit = observation is not None
        if not hit:
            observation = recognize_crop(image, self.predict, self.preprocessing, mode=self.settings["mode"])
            validate(observation, OBSERVATION)
            self.cache.put(digest, self.signature, observation)
        with_regions = any(candidate["regions"] for candidate in observation["candidates"])
        status = "ok" if observation["selected"] is not None else "unreadable" if with_regions else "no_text"
        return {"id": job["id"], "status": status, "error": None,
                "observation": apply_source_context(observation, offset),
                "crop_sha256": digest, "crop_size": image.size, "seconds": perf_counter() - started,
                "cache_hit": hit, "ocr_calls": 0 if hit else observation["ocr_calls"]}

    def process(self, request, *, progress=lambda message: None, peak_memory=None):
        started = perf_counter()
        validate(request, REQUEST)
        jobs = request["jobs"]
        identities = [job["id"] for job in jobs]
        if len(jobs) > self.settings["max_crops"] or len(set(identities)) != len(identities):
            raise ValueError("Request exceeds the crop budget or has duplicate job identifiers")
        previous = self.cache.counts.copy()
        initializations = self.initialization_count
        results = []
        for index, job in enumerate(jobs, 1):
            tick = perf_counter()
            try:
                row = self.process_crop(job)
            except InitializationError:
                raise
            except Exception as exc:
                code = "cache_error" if isinstance(exc, sqlite3.Error) else "component_error"
                row = item_failure(job["id"], error(code, exc), perf_counter() - tick)
            results.append(row)
            progress(f"OCR crop {index}/{len(jobs)}: {row['status']} | elapsed {perf_counter()-started:.2f}s")
        metrics = {"initialization_count": self.initialization_count,
                   "new_initializations": self.initialization_count - initializations,
                   "initialization_seconds": self.initialization_seconds if not initializations else 0.0,
                   "processing_seconds": perf_counter() - started,
                   "ocr_calls": sum(row["ocr_calls"] for row in results),
                   "peak_paddle_gpu_bytes": peak_memory() if peak_memory and self.backend is not None else None}
        response = {"schema_version": VERSION, "request_id": request["request_id"],
                    "status": "partial" if any(row["status"] == "error" for row in results) else "ok",
                    "results": results, "error": None, "execution": self.execution,
                    "cache": self.cache.metrics(previous), "metrics": metrics}
        validate(response, RESPONSE)
        return response

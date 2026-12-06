"""Locked RECLAIM-AI PCB component detector and downstream crop interface."""

import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
import torch
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.patches import _image_open as pillow_open

from .config import _read_yaml
from .devices import resolve_device
from .scientific_discovery.downloader import file_hash

ROOT = Path(__file__).resolve().parents[2]
FINAL_CONFIGURATION = ROOT / "configs/yolo11s_final.yaml"
FINAL_DIRECTORY = ROOT / "models/detection/reclaim-yolo11s-640-v1"
WARNINGS = (
    "Internal noncommercial academic use. Image and annotation rights remain unverified.",
    "Counts are image or tile level. Overlapping tiles require cross-tile deduplication and board-level validation.",
    "Pixel dimensions and visual class labels cannot establish physical size, exact specifications, or materials.",
)


def read_final_config(path=FINAL_CONFIGURATION):
    config = _read_yaml(Path(path))
    classes = _read_yaml(ROOT / "configs/taxonomies.yaml")["detection_classes"]
    expected = {"architecture": "yolo11s", "imgsz": 640, "confidence": .31, "nms_iou": .70,
                "max_det": 4096, "class_thresholds": None, "classes": classes, "best_epoch": 86,
                "checkpoint": "models/checkpoints/yolo11s/phase-4-4-yolo11s/weights/best.pt",
                "coordinates": "original_xyxy_pixels_clipped_and_normalized_by_image_dimensions",
                "postprocessing": "class_aware_multilabel_ultralytics_nms",
                "preprocessing": {"color": "RGB", "normalization": "divide_uint8_by_255",
                                  "resize": "centered_aspect_preserving_letterbox", "padding_value": 114,
                                  "input_layout": "NCHW", "exif": "transpose"}}
    if any(config.get(k) != v for k, v in expected.items()) or not config.get("model_version"):
        raise ValueError("Configuration differs from the locked 640 px detector")
    if not isinstance(config.get("checkpoint_sha256"), str) or len(config["checkpoint_sha256"]) != 64:
        raise ValueError("Invalid checkpoint SHA-256")
    return config


def read_image(item):
    if isinstance(item, Image.Image):
        if min(item.size) < 1:
            raise ValueError("Image dimensions must be positive")
        return ImageOps.exif_transpose(item).convert("RGB"), f"pil-image-{uuid4().hex}"
    if not isinstance(item, (str, Path)):
        raise TypeError("Image must be a file path or PIL Image")
    path = Path(item)
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        raise ValueError(f"Unsupported image format: {path.suffix}")
    try:
        # Use Pillow directly so a corrupt file never triggers Ultralytics' HEIF installation.
        with pillow_open(path) as source:
            return ImageOps.exif_transpose(source).convert("RGB"), str(path)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Unable to decode image {path}") from exc


def letterbox(image, size=640):
    width, height = image.size
    ratio = min(size / height, size / width)
    resized_w, resized_h = max(1, round(width * ratio)), max(1, round(height * ratio))
    left, top = (size - resized_w) // 2, (size - resized_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top+resized_h, left:left+resized_w] = cv2.resize(
        np.asarray(image), (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / 255., (ratio,left,top)


def restore_boxes(boxes, transform, dimensions):
    ratio, left, top = transform
    w, h = dimensions
    restored = (np.asarray(boxes, dtype=float) - [left, top, left, top]) / ratio
    return np.clip(restored, [0,0,0,0], [w,h,w,h])


def crop_box(box, dimensions, padding):
    w, h = dimensions
    x0,y0,x1,y1 = box
    desired = [int(np.floor(x0))-padding, int(np.floor(y0))-padding,
               int(np.ceil(x1))+padding, int(np.ceil(y1))+padding]
    clipped = [max(0,desired[0]), max(0,desired[1]), min(w,desired[2]), min(h,desired[3])]
    return clipped, {"requested_pixels": padding, "actual_ltrb_pixels":[
        int(np.floor(x0))-clipped[0], int(np.floor(y0))-clipped[1],
        clipped[2]-int(np.ceil(x1)), clipped[3]-int(np.ceil(y1))]}


def postprocess(raw, config):
    tensor = torch.from_numpy(raw) if isinstance(raw, np.ndarray) else raw
    if not bool(torch.isfinite(tensor).all()):
        raise RuntimeError("Detector emitted non-finite predictions")
    result = non_max_suppression(tensor.clone(), config["confidence"], config["nms_iou"],
                                 multi_label=True, max_det=config["max_det"])
    return [value.detach().cpu().numpy() for value in result]


class ComponentDetector:
    """Load a single verified model. ONNX batches execute the static graph per image."""

    def __init__(self, *, backend="pytorch", device="auto", config_path=FINAL_CONFIGURATION,
                 directory=FINAL_DIRECTORY):
        if backend not in {"pytorch", "onnx"}:
            raise ValueError("Use either pytorch or onnx")
        self.backend = backend
        self.config = read_final_config(config_path)
        self.device = resolve_device("cpu" if backend == "onnx" and device == "auto" else device)
        if backend == "pytorch":
            path = ROOT / self.config["checkpoint"]
            if not path.is_file() or file_hash(path) != self.config["checkpoint_sha256"]:
                raise ValueError("The selected 640 px checkpoint is missing or its SHA-256 differs")
            self.model, _ = load_checkpoint(path, device=torch.device("cpu"))
            if self.model.names != self.config["classes"]:
                raise ValueError("Checkpoint taxonomy differs from the locked class mapping")
            self.model.fuse(verbose=False).to(self.device).eval()
        else:
            import onnxruntime as ort
            directory = Path(directory)
            metadata = json.loads((directory / "export_metadata.json").read_text(encoding="utf-8"))
            path = directory / "detector.onnx"
            if (metadata["status"] != "verified" or metadata["checkpoint_sha256"] != self.config["checkpoint_sha256"]
                    or not path.is_file() or file_hash(path) != metadata["onnx_sha256"]):
                raise ValueError("ONNX export is missing, unverified, or has a different fingerprint")
            provider = "CUDAExecutionProvider" if self.device.type == "cuda" else "CPUExecutionProvider"
            if provider not in ort.get_available_providers() or provider not in metadata["verified_providers"]:
                raise RuntimeError(f"ONNX inference is unavailable for {provider}")
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
            if self.session.get_providers()[0] != provider:
                raise RuntimeError(f"ONNX Runtime could not activate {provider}")

    @torch.inference_mode()
    def forward(self, batch):
        if self.backend == "onnx":
            return np.concatenate([self.session.run(["predictions"], {"images": array[None]})[0] for array in batch])
        output = self.model(torch.from_numpy(batch).to(self.device))
        return output[0] if isinstance(output, tuple) else output

    def predict(self, image, **kwargs):
        return self.predict_batch([image], **kwargs)[0]

    def predict_batch(self, images, *, output_dir=None, annotate=False, crops=False, padding=0):
        if isinstance(images, (str, Path, Image.Image)) or not images:
            raise ValueError("Pass a nonempty sequence of image paths or PIL images")
        if type(padding) is not int or padding < 0:
            raise ValueError("Crop padding must be a nonnegative integer number of pixels")
        if (annotate or crops) and output_dir is None:
            raise ValueError("Annotated images and crops require an output directory")
        started = perf_counter()
        decoded = [read_image(item) for item in images]
        prepared = [letterbox(image, self.config["imgsz"]) for image, _ in decoded]
        batch = np.stack([tensor for tensor, _ in prepared])
        rows = postprocess(self.forward(batch), self.config)
        wall_ms = (perf_counter() - started) * 1000
        results = []
        for (image, image_id), (_, transform), detections in zip(decoded, prepared, rows, strict=True):
            destination = None
            if annotate or crops:
                destination = Path(output_dir) / uuid4().hex
                destination.mkdir(parents=True, exist_ok=False)
            results.append(self.format_result(image, image_id, transform, detections, wall_ms,
                                              destination=destination, annotate=annotate, crops=crops, padding=padding))
        return results

    def format_result(self, image, image_id, transform, detections, wall_ms, *,
                      destination=None, annotate=False, crops=False, padding=0):
        width,height = image.size
        counts = dict.fromkeys(self.config["classes"].values(), 0)
        boxes = restore_boxes(detections[:, :4], transform, image.size)
        items = []
        drawing = image.copy() if annotate else None
        if drawing is not None:
            draw = ImageDraw.Draw(drawing)
        for (x0,y0,x1,y1), values in zip(boxes, detections, strict=True):
            if x1 <= x0 or y1 <= y0:
                continue
            class_id = int(values[5])
            name = self.config["classes"][class_id]
            key = f"d{len(items)+1:04d}"
            counts[name] += 1
            box = [x0,y0,x1,y1]
            row = {"detection_id":key, "class_id":class_id, "class_name":name,
                   "confidence":float(values[4]), "bbox_xyxy_pixels":box,
                   "bbox_xyxy_normalized":[x0/width,y0/height,x1/width,y1/height],
                   "bbox_size_pixels":{"width":x1-x0,"height":y1-y0}, "crop":None}
            if crops:
                crop_edges, crop_padding = crop_box(box, image.size, padding)
                crop = image.crop(crop_edges)
                file = destination / f"{key}.png"
                crop.save(file)
                row["crop"] = {"path":str(file), "image_id":image_id,"detection_id":key,
                               "class_id":class_id,"class_name":name,"confidence":row["confidence"],
                               "original_bbox_xyxy_pixels":box,"crop_xyxy_pixels":crop_edges,
                               "width":crop.width,"height":crop.height,"padding":crop_padding,
                               "model_version":self.config["model_version"]}
            if drawing is not None:
                draw.rectangle(box, outline="#FFB000", width=2)
                draw.text((x0,max(0,y0-12)), f"{name} {row['confidence']:.2f}", fill="white",
                          stroke_width=2, stroke_fill="black")
            items.append(row)
        annotated = None
        if drawing is not None:
            file = destination / "annotated.png"
            drawing.save(file)
            annotated = str(file)
        return {"image_id":image_id,"width":width,"height":height,"model_version":self.config["model_version"],
                "checkpoint_sha256":self.config["checkpoint_sha256"], "backend":self.backend,
                "device":str(self.device), "inference_configuration":{k:self.config[k] for k in
                ("imgsz","confidence","nms_iou","max_det","preprocessing","coordinates","postprocessing")},
                "predicted_count":len(items),"counts_by_class":counts,"detections":items,
                "batch_processing_ms":wall_ms,"annotated_image":annotated,"warnings":list(WARNINGS)}

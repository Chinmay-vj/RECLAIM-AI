"""Reusable FP32 EfficientNet-B0 image classification for internal use."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image, UnidentifiedImageError
import torch
from torchvision.models import efficientnet_b0

from .classification_data import classification_transform
from .config import _read_yaml
from .devices import resolve_device

IMAGE_SIZE = 224
ROOT = Path(__file__).resolve().parents[2]
BEST_CHECKPOINT = ROOT / "models/checkpoints/efficientnet_b0/etidv2-effb0/best.pt"


@dataclass(frozen=True)
class ClassificationPrediction:
    class_id: int
    class_name: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str
    batch_inference_ms: float


class EfficientNetB0Classifier:
    """Load the best model once and reuse it for file paths or PIL images."""

    def __init__(self, checkpoint=BEST_CHECKPOINT, *, device="auto", expected_sha256=None):
        self.device = resolve_device(device)
        classes = _read_yaml(ROOT / "configs/taxonomies.yaml")["classification_classes"]
        if set(classes) != set(range(4)) or len(set(classes.values())) != 4:
            raise ValueError("Expected four distinct classification names with canonical IDs 0 through 3")
        self.class_names = tuple(classes[i] for i in range(4))
        raw = Path(checkpoint).read_bytes()
        self.checkpoint_sha256 = sha256(raw).hexdigest()
        if expected_sha256 is not None and self.checkpoint_sha256 != expected_sha256:
            raise ValueError("Checkpoint SHA-256 differs from expected fingerprint")
        payload = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        if (payload.get("format_version"), payload.get("run_name"), payload.get("epoch"),
                payload.get("metric_name")) != (1, "etidv2-effb0", 42, "validation_macro_f1"):
            raise ValueError("Expected the etidv2-effb0 epoch-42 best checkpoint")
        self.epoch = payload["epoch"]
        self.selection_value = payload["metric_value"]
        self.model_version = f"{payload['run_name']}-epoch{self.epoch}-{self.checkpoint_sha256[:12]}"
        self.model = efficientnet_b0(weights=None, num_classes=len(self.class_names))
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.transform = classification_transform(IMAGE_SIZE)

    def preprocess(self, image):
        """Convert a single image to the same normalized tensor used in evaluation."""
        try:
            if isinstance(image, Image.Image):
                return self.transform(image.convert("RGB"))
            if isinstance(image, (str, Path)):
                with Image.open(image) as decoded:
                    return self.transform(decoded.convert("RGB"))
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Unable to decode classification image {image!s}: {exc}") from exc
        raise TypeError("Classification images must be filesystem paths or PIL images")

    def predict(self, image):
        return self.predict_batch([image])[0]

    @torch.inference_mode()
    def predict_batch(self, images):
        if isinstance(images, (str, Path, Image.Image)):
            raise TypeError("Pass a sequence of images to predict_batch or use predict for one image")
        tensors = [self.preprocess(image) for image in images]
        if not tensors:
            raise ValueError("Classification batch must contain at least one image")
        batch = torch.stack(tensors).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        logits = self.model(batch)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = (perf_counter() - start) * 1000
        probabilities = logits.softmax(dim=1).cpu()
        if not torch.isfinite(probabilities).all():
            raise RuntimeError("Classifier returned non-finite probabilities")
        predictions = []
        for class_id, values in zip(probabilities.argmax(dim=1).tolist(), probabilities.tolist()):
            predictions.append(ClassificationPrediction(
                class_id, self.class_names[class_id], values[class_id],
                dict(zip(self.class_names, values)), self.model_version, elapsed,
            ))
        return predictions

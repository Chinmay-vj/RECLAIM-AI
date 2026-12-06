"""Focused integration checks for the frozen classifier and exported ONNX graph."""

from PIL import Image
import numpy as np
import pytest
import torch
from torchvision import transforms

from scripts.release_efficientnet_b0 import parity
from reclaim_ai.efficientnet_inference import BEST_CHECKPOINT, ROOT, EfficientNetB0Classifier


@pytest.fixture(scope="module")
def classifier():
    torch.set_num_threads(2)
    return EfficientNetB0Classifier(device="cpu")


@pytest.fixture
def rgb_input():
    rng = np.random.default_rng(5)
    return Image.fromarray(rng.integers(0, 256, size=(49, 70, 4), dtype=np.uint8))


def test_checkpoint_identity_and_class_order(classifier):
    assert classifier.epoch == 42
    assert classifier.model_version.startswith("etidv2-effb0-epoch42-")
    assert classifier.class_names == ("pcb_assembly", "discrete_electronic_component",
                                      "complete_electronic_device", "other_electronic_waste")
    assert not classifier.model.training


def test_fingerprint_guard():
    with pytest.raises(ValueError, match="SHA-256"):
        EfficientNetB0Classifier(BEST_CHECKPOINT, device="cpu", expected_sha256="0" * 64)


def test_preprocessing_matches_original_evaluation(classifier, rgb_input, tmp_path):
    path = tmp_path / "sample.png"
    rgb_input.save(path)
    original = transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    torch.testing.assert_close(classifier.preprocess(path), original(rgb_input.convert("RGB")),
                               atol=0, rtol=0)


def assert_prediction(row, classifier):
    assert row.class_name == classifier.class_names[row.class_id]
    assert tuple(row.probabilities) == classifier.class_names
    assert all(0 <= value <= 1 for value in row.probabilities.values())
    assert sum(row.probabilities.values()) == pytest.approx(1, abs=1e-6)
    assert row.confidence == max(row.probabilities.values())
    assert row.model_version == classifier.model_version
    assert row.batch_inference_ms > 0


def test_single_and_batch_cpu_inference(classifier, rgb_input):
    single = classifier.predict(rgb_input)
    batch = classifier.predict_batch([rgb_input, Image.new("L", (17, 22), 128)])
    assert classifier.device.type == "cpu"
    assert_prediction(single, classifier)
    assert len(batch) == 2
    for row in batch:
        assert_prediction(row, classifier)
    assert single.class_id == batch[0].class_id
    assert single.probabilities == pytest.approx(batch[0].probabilities, abs=1e-6)


def test_invalid_inputs(classifier, tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_text("invalid bytes")
    with pytest.raises(ValueError, match="Unable to decode"):
        classifier.predict(path)
    with pytest.raises(ValueError, match="at least one"):
        classifier.predict_batch([])
    with pytest.raises(TypeError, match="filesystem paths or PIL images"):
        classifier.predict(2026)
    with pytest.raises(TypeError, match="sequence"):
        classifier.predict_batch(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_inference(rgb_input):
    classifier = EfficientNetB0Classifier(device="cuda")
    assert classifier.device.type == "cuda"
    assert_prediction(classifier.predict(rgb_input), classifier)


def test_onnx_parity(classifier):
    path = ROOT / "models/classification/etidv2-effb0/efficientnet_b0.onnx"
    if not path.is_file():
        pytest.skip("Optional ONNX export unavailable")
    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = torch.zeros(3, 3, 224, 224)
    cases = parity(classifier.model, session, [("single", inputs[:1]), ("batch", inputs)])
    assert [case["class_agreement"] for case in cases] == [1, 3]

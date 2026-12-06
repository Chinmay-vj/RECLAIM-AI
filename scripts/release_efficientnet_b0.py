"""Freeze, export, verify, and document the internal Phase 3.7 classifier release."""

import csv
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_efficientnet_b0 import cached_dataset, read_json, require
from train_efficientnet_b0 import load_production_data
from reclaim_ai.classification_data import EVAL_MEAN, EVAL_STD
from reclaim_ai.config import load_config
from reclaim_ai.efficientnet_inference import BEST_CHECKPOINT, IMAGE_SIZE, EfficientNetB0Classifier
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.training import _atomic_json

RUN = "etidv2-effb0"
SNAPSHOT = "etid_v2_only_v1_661e85b011"
OPSET = 17
# Absolute allowance near zero and relative allowance for larger FP32 logits.
LOGIT_TOLERANCE = {"atol": 1e-4, "rtol": 1e-5}
PROBABILITY_TOLERANCE = {"atol": 5e-5, "rtol": 1e-5}


def parity(model, session, batches, *, enforce_tolerances=True):
    results = []
    for name, batch in batches:
        with torch.inference_mode():
            expected = model(batch)
        actual, = session.run(["logits"], {"images": batch.numpy()})
        target = expected.numpy()
        require(actual.shape == target.shape == (len(batch), 4), f"{name} output shape mismatch")
        require(np.isfinite(actual).all() and np.isfinite(target).all(), f"{name} non-finite logits")
        actual_probability = torch.from_numpy(actual).softmax(dim=1).numpy()
        target_probability = expected.softmax(dim=1).numpy()
        agreement = int(np.sum(actual.argmax(axis=1) == target.argmax(axis=1)))
        within_tolerance = bool(
            np.allclose(actual, target, **LOGIT_TOLERANCE)
            and np.allclose(actual_probability, target_probability, **PROBABILITY_TOLERANCE)
        )
        if enforce_tolerances:
            np.testing.assert_allclose(actual, target, **LOGIT_TOLERANCE, err_msg=name)
            np.testing.assert_allclose(actual_probability, target_probability,
                                       **PROBABILITY_TOLERANCE, err_msg=name)
            require(agreement == len(batch), f"{name} predicted class mismatch")
        logit_delta = np.abs(actual - target)
        probability_delta = np.abs(actual_probability - target_probability)
        results.append({
            "input": name, "shape": list(actual.shape), "class_agreement": agreement,
            "within_tolerance": within_tolerance,
            "logits_max_abs": float(logit_delta.max()), "logits_mean_abs": float(logit_delta.mean()),
            "probabilities_max_abs": float(probability_delta.max()),
            "probabilities_mean_abs": float(probability_delta.mean()),
        })
    return results


def export_model(classifier, validation, folder, seed, progress):
    try:
        import onnx
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        return {"status": "blocked", "reason": str(exc)}

    path = folder / "efficientnet_b0.onnx"
    temporary = folder / "efficientnet_b0.pending.onnx"
    generator = torch.Generator().manual_seed(seed)
    # Interpolated color fields exercise valid RGB ranges without pixel-scale white noise.
    fields = torch.rand(4, 3, 5, 5, generator=generator)
    pixels = torch.nn.functional.interpolate(fields, size=(IMAGE_SIZE, IMAGE_SIZE),
                                             mode="bilinear", align_corners=False)
    mean = torch.tensor(EVAL_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(EVAL_STD).view(1, 3, 1, 1)
    synthetic = (pixels - mean) / std
    progress(f"Exporting FP32 ONNX opset {OPSET}")
    try:
        torch.onnx.export(classifier.model, (synthetic[:1],), str(temporary),
                          input_names=["images"], output_names=["logits"],
                          dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=OPSET, dynamo=False, external_data=False)
        graph = onnx.load(temporary)
        onnx.checker.check_model(graph)
        require(graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "batch"
                and graph.graph.output[0].type.tensor_type.shape.dim[0].dim_param == "batch",
                "ONNX graph is missing its declared dynamic batch")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(temporary), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        require(session.get_inputs()[0].type == session.get_outputs()[0].type == "tensor(float)",
                "ONNX input and output must be FP32")
        progress("Comparing PyTorch CPU and ONNX Runtime CPU on synthetic and validation batches")
        cases = parity(classifier.model, session, (
            ("synthetic_single", synthetic[:1]), ("synthetic_batch", synthetic),
            ("validation_single", validation[:1]), ("validation_batch", validation),
        ))
        noise_generator = torch.Generator().manual_seed(seed)
        noise = (torch.rand(synthetic.shape, generator=noise_generator) - mean) / std
        stress, = parity(classifier.model, session, [("independent_RGB_pixel_noise", noise)],
                         enforce_tolerances=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "status": "verified", "file": path.name, "sha256": file_hash(path), "bytes": path.stat().st_size,
        "opset": OPSET, "dtype": "float32", "input": "images", "output": "logits",
        "dynamic_batch": True, "runtime_provider": "CPUExecutionProvider", "onnx_cuda_verified": False,
        "tolerances": {"logits": LOGIT_TOLERANCE, "probabilities": PROBABILITY_TOLERANCE},
        "tolerance_rationale": ("Allows FP32 rounding differences from convolution fusion and accumulation "
                                "order. Shape, finiteness and top-1 labels must also agree."),
        "synthetic_input": "Seeded smooth RGB color fields normalized with the evaluation transform",
        "cases": cases, "out_of_distribution_diagnostic": stress,
    }


def main():
    start = perf_counter()

    def progress(message):
        print(f"[{perf_counter() - start:6.1f}s] {message}", flush=True)

    project = load_config()
    root = project.project_root
    evaluation = root / "reports/phase_3_6" / RUN
    directory = root / "reports/phase_3_7" / RUN
    exports = root / "models/classification" / RUN
    directory.mkdir(parents=True, exist_ok=True)
    exports.mkdir(parents=True, exist_ok=True)

    progress("Verifying Phase 3.6 evaluation and frozen training artifacts")
    summary = read_json(evaluation / "evaluation_summary.json")
    config = read_json(BEST_CHECKPOINT.parent / "run_config.json")
    index = read_json(BEST_CHECKPOINT.parent / "checkpoints.json")
    training = read_json(BEST_CHECKPOINT.parent / "training.json")
    settings = config["settings"]
    production = settings["production"]
    best = summary["checkpoints"]["best"]
    require(summary["phase_status"] == "complete" and summary["run"] == RUN
            and summary["snapshot_id"] == production["snapshot_id"] == SNAPSHOT
            and summary["run_config"] == config
            and summary["freeze_version"] == config["snapshot"] == training["snapshot"]
            and summary["epoch_count"] == len(training["epochs"]) == 50
            and summary["best_validation"] == training["epochs"][41]["validation"]
            and {key: best[key] for key in index["best"]} == index["best"] == training["best_checkpoint"]
            and summary["saved_test"] == training["test_best_checkpoint"]
            and all(summary["test"][k] == summary["saved_test"][k]
                    for k in ("accuracy", "macro_f1", "loss", "samples"))
            and best["epoch"] == 42 and best["is_best"]
            and settings["architecture"] == "efficientnet_b0"
            and production["image_size"] == IMAGE_SIZE and production["num_classes"] == 4,
            "Phase 3.6, checkpoint index and training provenance disagree")
    require((evaluation / "report.md").is_file(), "Missing Phase 3.6 evaluation report")
    benchmark = read_json(evaluation / "inference_benchmark.json")
    calibration = read_json(evaluation / "calibration_metrics.json")
    errors = read_json(evaluation / "error_analysis.json")
    with (evaluation / "per_class_metrics.csv").open(newline="", encoding="utf-8") as stream:
        per_class = [
            {key: int(value) if key == "support" else float(value) if key != "label" else value
             for key, value in row.items()} for row in csv.DictReader(stream)
        ]
    require([row["label"] for row in per_class] == config["class_names"]
            and sum(row["support"] for row in per_class) == summary["test"]["samples"],
            "Phase 3.6 class metrics do not match the evaluated taxonomy and sample count")

    progress("Loading and fingerprinting the epoch-42 checkpoint once for export and parity")
    torch.set_num_threads(2)
    classifier = EfficientNetB0Classifier(BEST_CHECKPOINT, device="cpu", expected_sha256=best["sha256"])
    require(list(classifier.class_names) == config["class_names"]
            and classifier.selection_value == best["metric_value"]
            and BEST_CHECKPOINT.stat().st_size == best["bytes"], "Checkpoint identity or class order mismatch")
    data = load_production_data(project, production)
    digest = sha256(json.dumps(
        {split: [(sample.digest, sample.label) for sample in samples] for split, samples in data["rows"].items()},
        sort_keys=True,
    ).encode()).hexdigest()
    require(digest == config["input_sha256"] and data["snapshot"] == config["snapshot"]
            and data["class_counts"] == summary["class_counts"], "Approved snapshot differs from Phase 3.6")
    rng = np.random.default_rng(project.seed)
    indices = [int(index) for label in data["classes"]
               for index in rng.choice([i for i, sample in enumerate(data["rows"]["val"]) if sample.label == label],
                                       size=3, replace=False)]
    workspace = project.workspace_root or root / ".cache"
    cache = (workspace / settings["cache"]).resolve() / "approved" / data["snapshot"]
    subset = cached_dataset([data["rows"]["val"][i] for i in indices], cache,
                            read_json(cache / "cache_index.json"), IMAGE_SIZE)
    inputs = torch.stack([classifier.preprocess(row.path) for row in subset.rows])
    export = export_model(classifier, inputs, exports, project.seed, progress)
    if export["status"] == "verified":
        export["validation_manifest_indices_zero_based"] = indices

    progress("Running CPU single-image and batch smoke tests on verified SSD inputs")
    example_paths = [row.path for row in subset.rows[:2]]
    single = classifier.predict(example_paths[0])
    batch = classifier.predict_batch(example_paths)
    require(single.class_id == batch[0].class_id and len(batch) == 2
            and all(abs(sum(row.probabilities.values()) - 1) < 1e-6 for row in batch),
            "Failed CPU inference smoke checks")

    progress("Generating release metadata")
    freeze = read_json(root / "reports/phase_2_9_snapshots" / SNAPSHOT / "dataset_freeze.json")
    packages = ["torch", "torchvision", "Pillow", "PyYAML", "numpy"]
    if export["status"] == "verified":
        packages.extend(("onnx", "onnxruntime"))
    release = {
        "model_name": "RECLAIM-AI EfficientNet-B0",
        "model_version": classifier.model_version, "architecture": settings["architecture"],
        "checkpoint": dict(best, path=BEST_CHECKPOINT.relative_to(root).as_posix()),
        "taxonomy": {i: name for i, name in enumerate(classifier.class_names)},
        "input": {"shape": ["batch", 3, IMAGE_SIZE, IMAGE_SIZE], "dtype": "float32", "layout": "NCHW"},
        "output": {"shape": ["batch", 4], "dtype": "float32", "kind": "logits",
                   "probabilities": "softmax over class axis"},
        "preprocessing": {"decoder": "Pillow", "mode": "RGB", "exif_orientation_applied": False,
                          "resize": [IMAGE_SIZE, IMAGE_SIZE], "interpolation": "bilinear", "antialias": True,
                          "resize_policy": "direct resize, no crop or aspect-ratio preservation",
                          "pixel_scale": "uint8 / 255", "mean": EVAL_MEAN, "std": EVAL_STD},
        "dataset": {"snapshot_id": SNAPSHOT, "freeze_version": data["snapshot"], "input_sha256": digest,
                    "split_counts": data["split_counts"], "class_counts": summary["class_counts"],
                    "provenance": freeze["source_provenance"]["etid_v2"]},
        "training_configuration": production, "completed_epochs": summary["epoch_count"],
        "early_stopping": summary["early_stopping"],
        "evaluation": {"source": f"reports/phase_3_6/{RUN}/evaluation_summary.json",
                       "scope": "ETID V2 internal held-out evaluation",
                       "validation": summary["best_validation"], "test": summary["test"],
                       "per_class": per_class, "inference_benchmark": benchmark, "calibration": calibration},
        "runtime": {"python": sys.version.split()[0], "cuda": torch.version.cuda,
                    "packages": {package: metadata.version(package) for package in packages}},
        "export": export,
        "intended_use": "Internal four-class RGB e-waste categorization and supervised integration research",
        "restrictions": ["No independent external validation", "Per-image source attribution unresolved",
                         "No unrestricted redistribution or commercial deployment authorization",
                         "No direct material-composition inference from RGB"],
    }
    _atomic_json(directory / "model_metadata.json", release)

    progress("Writing the model card")
    from reclaim_ai.phase_3_7_docs import model_card, closure
    (directory / "model_card.md").write_text(model_card(release, errors), encoding="utf-8")

    progress("Running focused CPU, CUDA and ONNX tests")
    test = subprocess.run([sys.executable, "-u", "-m", "pytest", "-q", "tests/test_efficientnet_inference.py"],
                          cwd=root, text=True, capture_output=True)
    print(test.stdout, end="", flush=True)
    if test.stderr:
        print(test.stderr, end="", file=sys.stderr, flush=True)
    require(test.returncode == 0, "Phase 3.7 focused tests failed")
    require(not torch.cuda.is_available() or "skipped" not in test.stdout or export["status"] != "verified",
            "Available CUDA or verified ONNX path was skipped by focused tests")

    progress("Checking Git ignore coverage and writing the Phase 3 closure report")
    paths = [BEST_CHECKPOINT, exports / "efficientnet_b0.onnx", exports / "efficientnet_b0.onnx.data",
             evaluation / "predictions/test_logits.npz", directory / "model_metadata.json",
             root / "datasets/raw/classification/sample.jpg"]
    for path in paths:
        relative = path.relative_to(root).as_posix()
        require(subprocess.run(["git", "check-ignore", "-q", "--", relative], cwd=root).returncode == 0,
                f"Restricted artifact is not Git-ignored: {relative}")
        require(not subprocess.check_output(["git", "ls-files", "--", relative], cwd=root).strip(),
                f"Restricted artifact is Git-tracked: {relative}")
    elapsed = perf_counter() - start
    (directory / "phase_3_closure.md").write_text(closure(release, test.stdout, elapsed), encoding="utf-8")
    progress(f"Phase 3.7 complete with export status {export['status']}. Artifacts in {directory}")


if __name__ == "__main__":
    main()

"""Collect and reuse a single internal validation pass from the Phase 4.4 best model."""

import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["YOLO_OFFLINE"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops

from reclaim_ai.config import load_config
from reclaim_ai.detection_data import load_config_file, read_json
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.yolo11s_performance import offline_ultralytics
from reclaim_ai.yolo11s_training import real_preflight, require_real_preflight


class CapturingValidator(DetectionValidator):
    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for index, prediction in enumerate(preds):
            target = self._prepare_batch(index, batch)

            def original(boxes):
                return ops.scale_boxes(target["imgsz"], boxes.clone(), target["ori_shape"],
                                       target["ratio_pad"]).cpu().tolist()

            self.records.append({
                "image": str(Path(target["im_file"]).resolve()),
                "shape": list(target["ori_shape"]), "target_boxes": original(target["bboxes"]),
                "target_classes": target["cls"].int().cpu().tolist(),
                "pred_boxes": original(prediction["bboxes"]),
                "pred_classes": prediction["cls"].int().cpu().tolist(),
                "scores": prediction["conf"].float().cpu().tolist(),
            })


def collect(checkpoint, dataset_yaml, staged_val, output, *, max_det=300, imgsz=640, split="val"):
    specification = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    directory = Path(specification["path"]).resolve()
    assert directory == dataset_yaml.parent.resolve()
    val = (directory / specification[split]).resolve()
    assert val == directory / "images" / split
    expected = {str((directory / row["cached_image"]).resolve()) for row in staged_val}
    if any(Path(path).parent != val for path in expected):
        raise ValueError("Unexpected validation inventory path")
    # Ultralytics dataset parsing requires a train key. Both keys point only to validation.
    val_yaml = output / f"{'validation' if split == 'val' else split}_only.yaml"
    paths = {name: f"images/{split}" for name in ("train", "val", split)}
    val_yaml.write_text(yaml.safe_dump({"path": str(directory), **paths,
                                       "names": specification["names"]}), encoding="utf-8")
    with offline_ultralytics():
        model = YOLO(str(checkpoint), task="detect")
        records = []
        start = perf_counter()

        class Validator(CapturingValidator):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.records = records

        def progress(validator):
            batch = validator.batch_i + 1
            total = len(validator.dataloader)
            elapsed = perf_counter() - start
            print(f"{split} batch {batch}/{total} | elapsed {elapsed:.1f}s "
                  f"| ETA {elapsed * (total - batch) / batch:.1f}s", flush=True)

        model.add_callback("on_val_batch_end", progress)
        metrics = model.val(validator=Validator, data=str(val_yaml), split=split, imgsz=imgsz,
                            batch=16, workers=2, device="0", half=True, conf=.001, iou=.7,
                            max_det=max_det, plots=False, augment=False, project=str(output), name="native_val",
                            exist_ok=True)
    if len(records) != len(expected) or {row["image"] for row in records} != expected:
        raise ValueError("Inference images differ from the recorded frozen validation inventory")
    result = {"records": records, "native": {k: float(v) for k, v in metrics.results_dict.items()},
              "speed_ms_per_image": metrics.speed, "pass_elapsed_seconds": perf_counter() - start,
              "pr_curves": {"recall_grid": metrics.box.px.tolist(), "precision": metrics.box.prec_values.tolist()},
              "native_classes": {int(idx): {"precision": float(metrics.box.p[i]),
                                          "recall": float(metrics.box.r[i]), "ap50": float(metrics.box.ap50[i]),
                                          "ap50_95": float(metrics.box.ap[i])}
                                 for i, idx in enumerate(metrics.box.ap_class_index)}}
    result["native"]["map75"] = float(metrics.box.map75)
    for i, idx in enumerate(metrics.box.ap_class_index):
        result["native_classes"][int(idx)]["ap75"] = float(metrics.box.all_ap[i, 5])
    return result


def main():
    start = perf_counter()
    project = load_config()
    root = project.project_root
    run = root / "models/checkpoints/yolo11s/phase-4-4-yolo11s"
    output = root / "reports/phase_4_5"
    output.mkdir(parents=True, exist_ok=True)
    print("Verifying completed run, evaluation scope and staged validation provenance", flush=True)
    config = load_config_file(root / "configs/yolo11s_dataset.yaml", project)
    state = real_preflight(config)
    require_real_preflight(state)
    done = read_json(run / "completed.json")
    receipt = read_json(run / "run_config.json")
    checkpoint = run / "weights/best.pt"
    if (done["status"] != "complete" or done["test_used"] or Path(done["best"]).resolve() != checkpoint.resolve()
            or receipt["scope"] != "production" or receipt["snapshot"] != state["snapshot"]
            or receipt["manifests"] != state["manifest_fingerprints"]
            or receipt["selection_metric"] != "validation_map50_95"
            or receipt["classes"] != list(config.classes.values())):
        raise ValueError("Run provenance or evaluation scope does not match the approved snapshot")
    args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    dataset_yaml = Path(args["data"]).resolve()
    if not dataset_yaml.is_relative_to(config.cache.resolve()):
        raise ValueError("Run dataset is outside the authorized SSD cache")
    inventory = read_json(dataset_yaml.with_name("inventory.json"))
    staged_val = [row for row in inventory["samples"] if row["split"] == "val"]
    if (inventory["cache_key"] != receipt["cache_key"] or inventory["snapshot"] != receipt["snapshot"]
            or inventory["manifests"]["val"] != receipt["manifests"]["val"] or len(staged_val) != 496):
        raise ValueError("Wrong staged validation inventory")
    fingerprint = {"checkpoint_sha256": file_hash(checkpoint), "validation_manifest_sha256": inventory["manifests"]["val"],
                   "cache_key": inventory["cache_key"], "confidence_floor": .001, "nms_iou": .7,
                   "imgsz": 640, "batch": 16, "amp": "FP16", "max_det": 300}
    cache = output / "validation_predictions.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        if data["fingerprint"] != fingerprint:
            raise ValueError("Saved predictions are tied to different weights, inputs, or settings")
        print("Reusing saved validation predictions", flush=True)
    else:
        print("Starting one CUDA validation pass on 496 frozen validation images", flush=True)
        data = collect(checkpoint, dataset_yaml, staged_val, output)
        data["fingerprint"] = fingerprint
        temporary = cache.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            json.dump(data, stream, allow_nan=False)
        temporary.replace(cache)
    from reclaim_ai.yolo11s_evaluation import analyze_run
    analyze_run(run, output, config.classes, data, staged_val, read_json(run / "checkpoint_receipt.json"),
                checkpoint.stat().st_size, start)
    print(f"Phase 4.5 complete in {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()

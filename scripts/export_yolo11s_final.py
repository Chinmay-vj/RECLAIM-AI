"""Export the locked YOLO11s detector and verify local validation parity."""

import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["YOLO_OFFLINE"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import onnx
import onnxruntime as ort
import torch

from reclaim_ai.component_detection import (ComponentDetector, FINAL_CONFIGURATION, FINAL_DIRECTORY,
                                            ROOT, letterbox, postprocess, read_image, restore_boxes)
from reclaim_ai.config import load_config
from reclaim_ai.detection_data import load_config_file, read_json
from reclaim_ai.scientific_discovery.downloader import file_hash
from reclaim_ai.training import _atomic_json
from reclaim_ai.yolo11s_evaluation import iou_matrix, match
from reclaim_ai.yolo11s_training import real_preflight, require_real_preflight


class ExportHead(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(images)[0]


def pair_detections(expected, actual):
    similarity = iou_matrix(expected[:, :4], actual[:, :4])
    similarity = np.where(expected[:, 5:6] == actual[:, 5][None], similarity, -1)
    ei, ai = match(similarity).T
    differences = np.abs(expected[ei] - actual[ai])
    return {"pytorch_count":len(expected), "onnx_count":len(actual), "same_class_matches":len(ei),
            "minimum_iou":float(similarity[ei,ai].min(initial=1)),
            "max_coordinate_delta_pixels":float(differences[:,:4].max(initial=0)),
            "max_score_delta":float(differences[:,4].max(initial=0))}


def session(path, provider):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), sess_options=options, providers=[provider])


def benchmark(detector, paths, device):
    detector.device = torch.device(device)
    detector.model.to(detector.device).eval()
    detector.predict(paths[0])
    timings=[]
    for path in paths:
        start = perf_counter()
        detector.predict(path)
        timings.append((perf_counter()-start)*1000)
    return {"device": device, "images":len(paths), "dtype":"FP32",
            "mean_ms":float(np.mean(timings)), "median_ms":float(np.median(timings)),
            "p95_ms":float(np.percentile(timings,95)),
            "method":"Batch-one file decode, letterbox, model forward, host result transfer, NMS and result formatting. One warmup."}


def main():
    torch.set_num_threads(2)
    output = ROOT / "reports/phase_4_6"
    metadata_path = FINAL_DIRECTORY / "export_metadata.json"
    existing_graph = FINAL_DIRECTORY / "detector.onnx"
    if metadata_path.is_file() and existing_graph.is_file():
        metadata = read_json(metadata_path)
        if metadata["status"] == "verified":
            selection = read_json(output / "model_selection.json")
            if (metadata["onnx_sha256"] != file_hash(existing_graph)
                    or metadata["checkpoint_sha256"] != selection["checkpoint_sha256"]
                    or selection["configuration_sha256"] != file_hash(FINAL_CONFIGURATION)
                    or read_json(output / "export_validation.json") != metadata):
                raise ValueError("Existing verified export differs from its receipts")
            print("Reusing the verified ONNX export and parity receipt", flush=True)
            return
    project = load_config()
    require_real_preflight(real_preflight(load_config_file(ROOT / "configs/yolo11s_dataset.yaml", project)))
    selection=read_json(output/"model_selection.json")
    if selection["configuration_sha256"] != file_hash(FINAL_CONFIGURATION):
        raise ValueError("Export configuration differs from sealed selection")
    FINAL_DIRECTORY.mkdir(parents=True,exist_ok=True)
    detector = ComponentDetector(device="cpu")
    if detector.config["checkpoint_sha256"] != selection["checkpoint_sha256"]:
        raise ValueError("Export checkpoint differs from sealed selection")
    with gzip.open(ROOT/"reports/phase_4_5_1/validation_predictions.json.gz","rt",encoding="utf-8") as stream:
        source=json.load(stream)
    directory = Path(source["records"][0]["image"]).parent
    if (source["fingerprint"]["checkpoint_sha256"] != selection["checkpoint_sha256"]
            or directory.name != "val" or not directory.is_relative_to(project.workspace_root.resolve())):
        raise ValueError("Parity images must come from the identical validation cache")
    ordered=sorted(source["records"],key=lambda r:(len(r["target_classes"]),r["image"]))
    cases=[ordered[i] for i in np.linspace(0,len(ordered)-1,6,dtype=int)]
    paths=[Path(case["image"]) for case in cases]
    if any(path.resolve().parent != directory for path in paths):
        raise ValueError("Parity path escapes validation")
    sample=np.stack([letterbox(read_image(path)[0])[0] for path in paths])
    destination=FINAL_DIRECTORY/"detector.onnx"
    pending=FINAL_DIRECTORY/"detector.pending.onnx"
    print("Exporting FP32 ONNX and checking six validation tiles",flush=True)
    try:
        with torch.inference_mode():
            torch.onnx.export(ExportHead(detector.model).eval(), torch.from_numpy(sample[:1]), str(pending),
                              input_names=["images"],output_names=["predictions"],opset_version=17,
                              dynamo=False,external_data=False)
        graph=onnx.load(pending)
        onnx.checker.check_model(graph)
        providers=["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")
        parity={}
        for provider in providers:
            execution=session(pending,provider)
            if execution.get_inputs()[0].shape != [1,3,640,640] or execution.get_outputs()[0].shape != [1,17,8400]:
                raise ValueError("ONNX graph does not match the documented static tensor shapes")
            rows=[]
            for path,array in zip(paths,sample):
                reference=detector.forward(array[None]).cpu().numpy()
                actual=execution.run(["predictions"],{"images":array[None]})[0]
                if not np.isfinite(actual).all():
                    raise ValueError("Nonfinite ONNX predictions")
                np.testing.assert_allclose(actual, reference, atol=.002,rtol=.0001)
                raw_delta=float(np.max(np.abs(actual-reference)))
                expected_nms=postprocess(reference,detector.config)[0]
                actual_nms=postprocess(actual,detector.config)[0]
                image,_=read_image(path)
                transform=letterbox(image)[1]
                for detections in (expected_nms,actual_nms):
                    detections[:,:4]=restore_boxes(detections[:,:4],transform,image.size)
                score=pair_detections(expected_nms,actual_nms)
                if (score["same_class_matches"] != score["pytorch_count"] or
                    score["pytorch_count"] != score["onnx_count"] or score["minimum_iou"] < .99 or
                    score["max_coordinate_delta_pixels"] > .1 or score["max_score_delta"] > .0005):
                    raise ValueError(f"Post-NMS parity failed: {score}")
                rows.append({"validation_image":path.name,"raw_max_abs_delta":raw_delta,**score})
            parity[provider]=rows
        pending.replace(destination)
        result={"status":"verified","checkpoint_sha256":selection["checkpoint_sha256"],
                "onnx_sha256":file_hash(destination),"bytes":destination.stat().st_size,
                "dtype":"FP32","opset":17,"input":{"name":"images","shape":[1,3,640,640]},
                "output":{"name":"predictions","shape":[1,17,8400],
                          "format":"Decoded xywh in letterbox pixels plus 13 class probabilities. External NMS."},
                "verified_providers":providers, "available_providers":ort.get_available_providers(),
                "tolerances":{"raw_atol":.002,"raw_rtol":.0001,"minimum_matched_iou":.99,
                              "original_coordinate_atol_px":.1,"score_atol":.0005},
                "validation_parity":parity}
    except (RuntimeError, ValueError, AssertionError, onnx.checker.ValidationError) as exc:
        result={"status":"failed","checkpoint_sha256":selection["checkpoint_sha256"],"error":str(exc)}
        print(f"ONNX verification failed: {exc}",flush=True)
    finally:
        pending.unlink(missing_ok=True)
    _atomic_json(FINAL_DIRECTORY/"export_metadata.json",result)
    _atomic_json(output/"export_validation.json",result)
    print("Measuring six validation images on the PyTorch CPU and CUDA paths",flush=True)
    timing={device:benchmark(detector,paths,device) for device in ("cpu","cuda")}
    _atomic_json(output/"inference_benchmark.json",timing)
    example=detector.predict_batch(paths[:2],output_dir=output/"inference_smoke",crops=True,padding=4,annotate=True)
    if not any(row["predicted_count"] for row in example):
        example=detector.predict_batch(paths[-2:],output_dir=output/"inference_smoke",crops=True,padding=4,annotate=True)
    _atomic_json(output/"inference_smoke.json",example)
    if result["status"]=="verified":
        ort_detector=ComponentDetector(backend="onnx",device="cpu")
        outputs=ort_detector.predict_batch(paths[:2])
        print(f"ONNX CPU smoke returned {len(outputs)} image results",flush=True)
    print(f"Export status: {result['status']}",flush=True)


if __name__=="__main__":
    main()

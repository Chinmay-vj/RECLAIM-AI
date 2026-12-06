"""Isolated offline worker for Phase 4.3 CUDA measurements."""

import argparse
from copy import deepcopy
import os
from pathlib import Path
import sys

os.environ["YOLO_OFFLINE"] = "true"
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclaim_ai.config import load_config
from reclaim_ai.detection_data import load_config_file
from reclaim_ai.yolo11s_training import load_model_config, run_training
from reclaim_ai.yolo11s_performance import SmokePaused, TrainingProbe, offline_ultralytics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "resume", "trial"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    project = load_config()
    config = load_model_config(project.project_root / "configs/yolo11s.yaml")
    with offline_ultralytics():
        if args.mode == "trial":
            from reclaim_ai.yolo11s_benchmark import benchmark_trial
            benchmark_trial(config, args)
            return
        config = deepcopy(config)
        config["synthetic"]["options"].update(amp=True, imgsz=128, batch=2, workers=0)
        dataset = load_config_file(project.project_root / config["dataset_config"], project)
        resume = args.mode == "resume"
        observer = TrainingProbe(args.output, smoke=True, pause=not resume)
        try:
            run_training(project, dataset, config, run_name=args.run_name, resume=resume,
                         scope=None if resume else "synthetic", device=None if resume else "cuda",
                         observer=observer)
        except SmokePaused:
            if resume:
                raise


if __name__ == "__main__":
    main()

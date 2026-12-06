"""Run the locked RECLAIM-AI component detector on local images."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ["YOLO_OFFLINE"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.component_detection import ComponentDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--backend", choices=("pytorch","onnx"), default="pytorch")
    parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--crops", action="store_true")
    parser.add_argument("--padding", type=int, default=0)
    args = parser.parse_args()
    detector = ComponentDetector(backend=args.backend, device=args.device)
    result = detector.predict_batch(args.images, output_dir=args.output_dir, annotate=args.annotate,
                                    crops=args.crops, padding=args.padding)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

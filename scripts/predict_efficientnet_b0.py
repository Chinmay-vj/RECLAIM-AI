"""Classify local images with the frozen EfficientNet-B0 checkpoint."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.efficientnet_inference import BEST_CHECKPOINT, EfficientNetB0Classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=BEST_CHECKPOINT)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        classifier = EfficientNetB0Classifier(args.checkpoint, device=args.device,
                                               expected_sha256=args.checkpoint_sha256)
        results = classifier.predict_batch(args.images)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"Classification failed: {exc}\n")
    print(json.dumps([dict(asdict(result), image=str(image))
                      for image, result in zip(args.images, results)], indent=2), flush=True)


if __name__ == "__main__":
    main()

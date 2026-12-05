"""Run the dependency-light generated-tensor training smoke test."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclaim_ai.config import ConfigurationError, load_config
from reclaim_ai.logging_utils import configure_logging
from reclaim_ai.smoke import run_synthetic_smoke


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    try:
        config = load_config()
        device = args.device or config.device
        logger = configure_logging(config)
        result = run_synthetic_smoke(config, logger, device)
    except (ConfigurationError, OSError, RuntimeError, ValueError) as exc:
        logging.getLogger("reclaim_ai").exception("synthetic_smoke_failed: %s", exc)
        return 1
    print(f"Smoke test {result['status']}: device={result['device']}")
    print(f"Results: {config.experiments_dir / 'synthetic_smoke_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

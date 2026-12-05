"""Discover, inspect, and audit configured local e-waste datasets."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclaim_ai.config import ConfigurationError, load_config
from reclaim_ai.dataset_audit.pipeline import DEFAULT_WORKERS, audit_datasets
from reclaim_ai.logging_utils import configure_logging


def main() -> int:
    try:
        config = load_config()
        logger = configure_logging(config)
        default_audit_config = config.project_root / "configs" / "dataset_audit.yaml"
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--workers",
            type=int,
            default=DEFAULT_WORKERS,
            help=f"Bounded image workers (default: {DEFAULT_WORKERS}; HDD-friendly).",
        )
        parser.add_argument(
            "--force-refresh",
            action="store_true",
            help="Ignore cached per-image inspections and re-audit all images.",
        )
        parser.add_argument(
            "--dataset",
            action="append",
            help="Select one or more dataset IDs; default audits all configured datasets.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Discover dataset layouts and image paths without decoding or writing reports/cache.",
        )
        parser.add_argument(
            "--config",
            type=Path,
            default=default_audit_config,
            help="Dataset root configuration YAML.",
        )
        args = parser.parse_args()
        selected_ids = set(args.dataset) if args.dataset else None
        result = audit_datasets(
            config,
            logger,
            dataset_ids=selected_ids,
            workers=args.workers,
            force_refresh=args.force_refresh,
            dry_run=args.dry_run,
            audit_config_path=args.config,
        )
    except (
        ConfigurationError,
        OSError,
        RuntimeError,
        ValueError,
        sqlite3.Error,
        yaml.YAMLError,
    ) as exc:
        logging.getLogger("reclaim_ai").exception("dataset_audit_failed: %s", exc)
        return 1

    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("dry_run"):
        return 0 if all(item["status"] in {"ready", "inactive"} for item in result["datasets"]) else 2
    return int(result.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())

"""Discover scientific publications and retrieve explicitly open-access documents."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclaim_ai.config import load_config
from reclaim_ai.logging_utils import configure_logging
from reclaim_ai.scientific_discovery.config import PROVIDERS, read_settings
from reclaim_ai.scientific_discovery.pipeline import run


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--config", type=Path)
    command.add_argument("--providers", nargs="+", choices=PROVIDERS)
    for flag in ("dry-run", "offline", "smoke-test", "refresh-cache", "skip-llm", "skip-download", "resume"):
        command.add_argument("--" + flag, action="store_true")
    for flag in ("max-queries", "max-results-per-provider", "max-downloads", "max-download-mb"):
        command.add_argument("--" + flag, type=int)
    return command


def main():
    command = parser()
    if len(sys.argv) == 1:
        command.print_help()
        return 0
    args = command.parse_args()
    try:
        project = load_config()
        settings = read_settings(project, args.config or project.project_root / "configs/scientific_discovery.yaml", args)
        logger = configure_logging(project)
        result = run(settings, args, logger)
    except (ValueError, OSError, KeyError, TypeError, sqlite3.Error, RuntimeError) as exc:
        print(f"Scientific discovery failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


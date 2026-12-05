"""Extract bounded, cited evidence from the scientific discovery inventory."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.logging_utils import configure_logging
from reclaim_ai.scientific_evidence.pipeline import run


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--config", type=Path)
    for flag in ("offline", "dry-run", "skip-manufacturer", "skip-llm", "refresh-cache"):
        command.add_argument("--" + flag, action="store_true")
    for flag in ("max-pdfs", "max-declarations", "max-calls"):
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
        settings = _read_yaml(args.config or project.project_root / "configs/scientific_evidence.yaml")
        print(json.dumps(run(project, settings, args, configure_logging(project)), indent=2, sort_keys=True),
              flush=True)
    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
        print(f"Evidence extraction failed: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


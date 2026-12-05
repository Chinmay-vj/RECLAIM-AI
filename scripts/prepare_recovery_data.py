"""Prepare and query the Phase 2.8 evidence inventory."""

import argparse
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reclaim_ai.config import _read_yaml, load_config
from reclaim_ai.logging_utils import configure_logging
from reclaim_ai.recovery_data.inventory import FILTERS, query
from reclaim_ai.recovery_data.pipeline import assemble
from reclaim_ai.recovery_data.references import fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--observations", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build locally without network or LLM calls")
    build.add_argument("--read-cache", action="store_true", help="Open the SSD cache read-only")
    commands.add_parser("fetch-references", help="Retrieve the explicitly listed official benchmark PDFs")
    lookup = commands.add_parser("query")
    lookup.add_argument("--assumptions", action="store_true")
    for field in FILTERS:
        lookup.add_argument("--" + field.replace("_", "-"))
    args = parser.parse_args()
    try:
        project = load_config()
        settings = _read_yaml(args.config or project.project_root / "configs/recovery_data.yaml")
        root = (project.project_root / settings["knowledge_base"]).resolve()
        workspace = project.workspace_root or project.project_root / ".cache"
        if args.command == "query":
            result = query(root / "recovery_data/recovery.sqlite3",
                           {field: getattr(args, field) for field in FILTERS}, assumptions=args.assumptions)
        else:
            specs = _read_yaml(args.observations or project.project_root / "configs/recovery_observations.yaml")
            logger = configure_logging(project)
            if args.command == "fetch-references":
                provenance = {name: spec["url"] for name, spec in specs.items() if spec.get("reference_report")}
                result = fetch(root, (workspace / "preprocessing_cache/scientific_discovery/discovery.sqlite3").resolve(),
                               provenance, logger)
            else:
                result = assemble(root, (project.project_root / settings["report_directory"]).resolve(),
                                  (workspace / settings["cache"]).resolve(), settings, specs, logger,
                                  cache_read_only=args.read_cache)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        print(f"Recovery preparation failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result, sort_keys=True, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


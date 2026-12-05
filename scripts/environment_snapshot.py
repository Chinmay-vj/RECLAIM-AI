"""Print or save a safe, focused snapshot of the active Python environment."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from reclaim_ai.config import load_config
from reclaim_ai.devices import device_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON destination.")
    args = parser.parse_args()
    config = load_config()
    snapshot = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_build_version": torch.version.cuda,
        "project_root": str(config.project_root),
        "workspace_root": str(config.workspace_root) if config.workspace_root else None,
        "devices": device_snapshot(),
    }
    rendered = json.dumps(snapshot, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Environment snapshot written to {args.output}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

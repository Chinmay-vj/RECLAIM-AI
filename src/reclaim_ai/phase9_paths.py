"""External paths for explicit Phase 9 operations."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def workspace():
    value = os.environ.get("RECLAIM_WORKSPACE")
    if not value:
        raise ValueError("Set RECLAIM_WORKSPACE to an existing external directory")
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_dir() or path.is_relative_to(ROOT):
        raise ValueError("External workspace required")
    return path

def interpreter(name=None):
    if name:
        path = workspace() / name / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    else:
        path = Path(os.environ.get("RECLAIM_PLOT_PYTHON", sys.executable)).expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(f"Python executable required at {path}")
    return path

def configure():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--workspace")
    parser.add_argument("--plot-python")
    args, sys.argv[1:] = parser.parse_known_args()
    for value, key in [(args.workspace, "RECLAIM_WORKSPACE"), (args.plot_python, "RECLAIM_PLOT_PYTHON")]:
        if value is not None:
            os.environ[key] = str(Path(value).expanduser().absolute()) if value else ""
    os.chdir(ROOT)

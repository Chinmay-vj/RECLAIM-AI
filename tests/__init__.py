"""Foundation tests; expose the src-layout package when run via unittest."""

from pathlib import Path
import sys

_SOURCE_ROOT = str(Path(__file__).resolve().parents[1] / "src")
if _SOURCE_ROOT not in sys.path:
    sys.path.insert(0, _SOURCE_ROOT)

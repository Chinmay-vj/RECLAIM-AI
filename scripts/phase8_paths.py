"""Portable process launch and missing-file diagnostics for Phase 8 commands."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def plot_python():
    override = os.environ.get('RECLAIM_PLOT_PYTHON')
    if not override:
        return sys.executable
    path = (ROOT / Path(override).expanduser()).resolve()
    if not path.is_file():
        raise FileNotFoundError('RECLAIM_PLOT_PYTHON must point to an installed Python interpreter')
    return str(path)


def launch(command):
    try:
        command()
    except FileNotFoundError as exc:
        if exc.filename:
            path = Path(exc.filename)
            display = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path.name
            detail = f'Missing required file {display}'
        else:
            detail = str(exc)
        raise SystemExit(f'{detail}. Check the private evidence and runtime prerequisites in '
                         'reports/phase_8_3_1/portability_report.md.') from None

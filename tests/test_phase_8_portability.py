"""Public checks with no scientific evidence or database access."""
from decimal import Decimal
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ('scripts', 'src')]
from phase8_paths import plot_python
from phase8_portable_pins import publication_pins, REPLACEMENTS
from reclaim_ai.recovery.coverage import baseline_path
from reclaim_ai.recovery.engine import point
from run_material_recovery import demo


def test_interpreter(monkeypatch):
    monkeypatch.delenv('RECLAIM_PLOT_PYTHON', raising=False)
    assert plot_python() == sys.executable
    monkeypatch.setenv('RECLAIM_PLOT_PYTHON', sys.executable)
    assert Path(plot_python()) == Path(sys.executable).resolve()
    monkeypatch.setenv('RECLAIM_PLOT_PYTHON', 'missing/interpreter')
    with pytest.raises(FileNotFoundError, match='RECLAIM_PLOT_PYTHON'):
        plot_python()


def test_private_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('RECLAIM_EVIDENCE_DB', raising=False)
    with pytest.raises(FileNotFoundError, match='RECLAIM_EVIDENCE_DB'):
        baseline_path()
    monkeypatch.setenv('RECLAIM_EVIDENCE_DB', str(tmp_path / 'absent'))
    with pytest.raises(FileNotFoundError, match='RECLAIM_EVIDENCE_DB'):
        baseline_path()
    # Exercise resolution only. Never open the target as a database.
    monkeypatch.setenv('RECLAIM_EVIDENCE_DB', 'configs/phase_8_1_demo.json')
    assert baseline_path() == ROOT / 'configs/phase_8_1_demo.json'


def test_archived_pins():
    for name, (before, after) in REPLACEMENTS.items():
        original = {name: before, 'unrelated': 'unchanged'}
        assert publication_pins(original) == {name: after, 'unrelated': 'unchanged'}
        assert original[name] == before
        with pytest.raises(ValueError):
            publication_pins({name: 'drift'})


def test_synthetic_point():
    assert point('Cu', Decimal(171), demo('single'), []).recovered_g == Decimal('153.9')

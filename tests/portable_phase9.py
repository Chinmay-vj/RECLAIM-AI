import os
import sys
from pathlib import Path
import pytest
from scripts.phase9_identity import POLICY, verify
from scripts import regression_phase_9_6c as runner
from reclaim_ai import phase9_paths as paths

@pytest.mark.parametrize("name", POLICY["files"])
@pytest.mark.parametrize("case", ["lf","crlf","edit","space","mixed","wrong","missing","unknown","swap","strict"])
def test_identity(name, case, tmp_path):
    other, = set(POLICY["files"]) - {name}
    pin = POLICY["files"][name]["original"]
    path = tmp_path/name
    path.parent.mkdir()
    raw = (paths.ROOT/name).read_bytes().replace(b"\r\n",b"\n")
    path.write_bytes({"crlf":raw.replace(b"\n",b"\r\n"),"edit":b"!"+raw[1:],
                      "space":raw+b" ", "mixed":raw.replace(b"\n",b"\r\n",1),
                      "swap":(paths.ROOT/other).read_bytes()}.get(case,raw))
    if case in ("lf","crlf"):
        verify(tmp_path,name,path,pin,True)
        return
    if case == "missing":
        path.unlink()
    with pytest.raises((ValueError,FileNotFoundError)):
        verify(tmp_path,other if case=="wrong" else name,path,
               "0"*64 if case=="unknown" else pin,case!="strict")

def test_paths(tmp_path,monkeypatch):
    assert paths.ROOT == Path(__file__).resolve().parents[1]
    monkeypatch.delenv("RECLAIM_WORKSPACE",raising=False)
    with pytest.raises(ValueError):
        paths.workspace()
    monkeypatch.setenv("RECLAIM_WORKSPACE",str(tmp_path/"absent"))
    with pytest.raises(FileNotFoundError):
        paths.workspace()
    monkeypatch.setenv("RECLAIM_PLOT_PYTHON",str(tmp_path/"missing"))
    with pytest.raises(FileNotFoundError):
        paths.interpreter()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys,"argv",["cli","--workspace",str(tmp_path),"--plot-python",sys.executable,"REVIEW"])
    paths.configure()
    assert paths.workspace()==tmp_path and paths.interpreter()==Path(sys.executable)
    assert Path.cwd()==paths.ROOT and sys.argv==["cli","REVIEW"]

def test_selection(monkeypatch):
    assert len(runner.EXCLUDED)==2
    for mode in runner.GROUPS:
        assert runner.selection(mode)[:2]==["--deselect="+x for x in runner.EXCLUDED]
    assert runner.CONSOLIDATION not in runner.PORTABLE
    assert set(runner.GATES).isdisjoint(runner.PORTABLE)
    monkeypatch.setitem(runner.GROUPS,"bad",runner.EXCLUDED)
    with pytest.raises(ValueError):
        runner.selection("bad")

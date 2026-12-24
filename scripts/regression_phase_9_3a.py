"""One authenticated historical plus search test run, with a source-bound receipt."""
import argparse
import sys
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from time import perf_counter
from regression_phase_9_2 import TESTS, NEW, sources
from run_deterministic_optimization import ROOT, authenticate, OUT, write, digest
from reclaim_ai.optimization.search93.campaign import versions

TEST = 'tests/test_optimization_search.py'


def fingerprints():
    return sources() | versions()['source'] | {TEST:digest(ROOT/TEST),
        'scripts/regression_phase_9_3a.py':digest(Path(__file__))}


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--operating-mode',default='SCIENTIFIC')
    parser.add_argument('--acknowledge-illustrative',action='store_true')
    a = parser.parse_args()
    authenticate(a.operating_mode,a.acknowledge_illustrative)
    before = fingerprints()
    print('[13/15] Combined regression',flush=True)
    t = perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        name = Path(tmp)/'cases.xml'
        code = subprocess.call([sys.executable,'-u','-m','pytest','-q','--tb=short','--junitxml',str(name),
                                *TESTS,NEW,TEST],cwd=ROOT)
        rows = list(ET.parse(name).iter('testcase'))
    counts = {k:sum(c.find(k) is not None for c in rows) for k in ('skipped','error','failure')}
    passed = [c for c in rows if all(c.find(k) is None for k in counts)]
    new = sum('test_optimization_search' in c.get('classname','') for c in passed)
    counts.update(historical=len(passed)-new,new=new,passed=len(passed),exit_code=code,seconds=perf_counter()-t)
    if before!=fingerprints():
        raise SystemExit('Source drift')
    print(counts,flush=True)
    write(OUT/'regression_results.json',dict(counts,sources=before))
    sys.exit(code)

"""One combined run with measured test counts and exact source identity."""
from pathlib import Path
import sys
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from time import perf_counter
import json
from hashlib import sha256
import argparse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/phase_9_1'
TESTS = ['tests/test_'+k+'.py' for k in ('material_estimation','material_simulation',
         'material_recovery','recovery_extension','phase_8_2_integration',
         'integrated_assessment','phase_8_portability','optimization_baseline')]


def hashes():
    paths = [ROOT/n for n in TESTS]+list((ROOT/'src/reclaim_ai/optimization').glob('*.py'))
    paths += [ROOT/'scripts/run_optimization_baseline.py',ROOT/'configs/phase_9_1_demo.json',Path(__file__).resolve()]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--operating-mode',choices=['REVIEW'],required=True)
    p.add_argument('--acknowledge-illustrative',action='store_true',required=True)
    p.parse_args()
    before = hashes()
    OUT.mkdir(parents=True,exist_ok=True)
    print('Combined Phase 7 through 9.1 regression | 8 test files',flush=True)
    start = perf_counter()
    with tempfile.TemporaryDirectory() as temp:
        report = Path(temp)/'results.xml'
        code = subprocess.call([sys.executable,'-u','-m','pytest','-q','--tb=short',
                                '--junitxml',str(report),*TESTS],cwd=ROOT)
        cases = list(ET.parse(report).iter('testcase'))
    status = {n:sum(c.find(n) is not None for c in cases) for n in ('skipped','failure','error')}
    status.update(passed=len(cases)-sum(status.values()),seconds=perf_counter()-start,
                  counts={n:sum(Path(n).stem==c.attrib['classname'].split('.')[-1] for c in cases)
                          for n in TESTS},exit_code=code,hashes=before)
    if hashes()!=before:
        raise SystemExit('Source drift during regression')
    (OUT/'regression_results.json').write_text(json.dumps(status,indent=2),encoding='utf8')
    print(status['passed'],'passed in',status['seconds'],'seconds',flush=True)
    sys.exit(code)

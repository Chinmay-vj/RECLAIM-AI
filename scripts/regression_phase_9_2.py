"""Run the frozen tests and the new cases once, rejecting source drift."""
from pathlib import Path
import argparse
import json
import sys
import subprocess
import tempfile
from time import perf_counter
import xml.etree.ElementTree as ET
from hashlib import sha256
from regression_phase_9_1 import ROOT, TESTS, hashes
from run_optimization_objectives import Context

OUT = ROOT/'reports/phase_9_2'
NEW = 'tests/test_optimization_problem.py'


def sources():
    return hashes() | {n:sha256((ROOT/n).read_bytes()).hexdigest() for n in
                        [NEW,'scripts/run_optimization_objectives.py','configs/phase_9_2_demo.json',
                         'scripts/regression_phase_9_2.py']}


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--operating-mode',default='SCIENTIFIC')
    p.add_argument('--acknowledge-illustrative',action='store_true')
    Context(**vars(p.parse_args()))
    OUT.mkdir(parents=True,exist_ok=True)
    before = sources()
    print('Running combined Phase 7 through 9.2 regression',flush=True)
    t = perf_counter()
    with tempfile.TemporaryDirectory() as temp:
        report = Path(temp)/'receipt.xml'
        code = subprocess.call([sys.executable,'-u','-m','pytest','--tb=short','-q','--junitxml',
                                str(report),*TESTS,NEW],cwd=ROOT)
        cases = list(ET.parse(report).iter('testcase'))
    counts = {k:sum(c.find(k) is not None for c in cases) for k in ('skipped','failure','error')}
    counts['passed'] = len(cases)-sum(counts.values())
    counts['new'] = sum('test_optimization_problem' in c.get('classname','') and
                        not any(c.find(k) is not None for k in ('skipped','failure','error')) for c in cases)
    counts.update(historical=counts['passed']-counts['new'],seconds=perf_counter()-t,exit_code=code)
    if sources()!=before:
        raise SystemExit('Source drift')
    print(counts,flush=True)
    (OUT/'regression_results.json').write_text(json.dumps(dict(**counts,sources=before,files=TESTS+[NEW]),
                                                          indent=2),encoding='utf8')
    sys.exit(code)

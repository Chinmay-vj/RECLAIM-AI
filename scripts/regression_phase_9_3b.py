"""Review-only combined test receipt."""
from pathlib import Path
import tempfile
import subprocess
import xml.etree.ElementTree as ET
from run_evolutionary_optimization import parser, setup, ROOT, OUT, write, clock, sys, digest, require
from regression_phase_9_3a import TESTS, NEW, TEST, fingerprints

if __name__=='__main__':
    a = parser().parse_args()
    setup(a.operating_mode,a.acknowledge_illustrative)
    require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed release')
    test = 'tests/test_evolution93.py'
    def sources():
        return fingerprints() | {str(path.relative_to(ROOT)):digest(path) for path in
            [ROOT/test,*sorted((ROOT/'src/reclaim_ai/optimization/evolution93').glob('*.py')),
             ROOT/'scripts/study93b.py',ROOT/'scripts/run_evolutionary_optimization.py']}
    pins = sources()
    start = clock()
    print('Combined regression',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/'suite.xml'
        code = subprocess.call([sys.executable,'-u','-m','pytest','-q','--tb=short','--junitxml',
            str(file),*TESTS,NEW,TEST,test],cwd=ROOT)
        rows = list(ET.parse(file).iter('testcase'))
    require(sources()==pins,'Source drift')
    counts = {k:sum(r.find(k) is not None for r in rows) for k in ['error','failure','skipped']}
    passed = [r for r in rows if all(r.find(k) is None for k in counts)]
    cases = [r.get('name') for r in passed if 'test_evolution93' in r.get('classname','')]
    counts.update(passed=len(passed),historical=len(passed)-len(cases),new=len(cases),
                  seconds=clock()-start,exit_code=code)
    print(counts,flush=True)
    write(OUT/'regression_results.json',dict(counts,sources=pins,cases=cases))
    sys.exit(code)

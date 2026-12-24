"""One combined pytest run with test-file and implementation provenance."""
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from run_robust_optimization import *
from reclaim_ai.optimization.robust94.release import inventory


if __name__=='__main__':
    args,r,b = context()
    require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed')
    previous = load(OLD/'regression_results.json')
    files = [k for k in previous['sources'] if k.startswith('tests/')]+['tests/test_robust94.py']
    def pins():
        return previous['sources'] | {k:v for k,v in inventory().items() if k.endswith('.py')}
    before = pins()
    require(all(digest(ROOT/k)==v for k,v in before.items()),'Source drift')
    start = clock()
    print('Combined regression 507 historical + robust tests',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'tests.xml'
        code = subprocess.call([sys.executable,'-B','-u','-m','pytest','-q','--tb=short','--junitxml',str(path),*files],cwd=ROOT)
        cases = list(ET.parse(path).iter('testcase'))
    counts = {k:sum(c.find(k) is not None for c in cases) for k in ('failure','error','skipped')}
    passed = [c for c in cases if all(c.find(k) is None for k in counts)]
    names = [c.get('name') for c in passed if 'test_robust94' in c.get('classname','')]
    counts.update(seconds=clock()-start,passed=len(passed),historical=len(passed)-len(names),new=len(names),exit_code=code)
    require(before==pins(),'Changed source')
    save(OUT/'regression.json',dict(counts,sources=before,cases=names))
    print(counts,flush=True)
    sys.exit(code)


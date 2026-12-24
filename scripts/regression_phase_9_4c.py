"""Run the 524 historical tests with independent validation coverage."""
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from freeze_phase_9_4c import *
from reclaim_ai.optimization.validation94.release import *


if __name__=='__main__':
    r = context(parser().parse_args())
    authenticate(r)
    require(not MAN.exists(),'Sealed')
    prior = load(B/'regression.json')
    files = [k for k in prior['sources'] if k.startswith('tests/')]+['tests/test_validation94.py']
    def pins():
        return prior['sources'] | {k:v for k,v in inventory().items() if k.endswith('.py')}
    before = pins()
    require(all(digest(ROOT/k)==v for k,v in before.items()),'Source drift')
    start = clock()
    print('Combined regression 524 historical + validation tests',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'tests.xml'
        code = subprocess.call([sys.executable,'-B','-u','-m','pytest','-q','--tb=short','--junitxml',str(path),*files],cwd=ROOT)
        cases = list(ET.parse(path).iter('testcase'))
    counts = {k:sum(c.find(k) is not None for c in cases) for k in ('failure','error','skipped')}
    passed = [c for c in cases if all(c.find(k) is None for k in counts)]
    names = [c.get('name') for c in passed if 'test_validation94' in c.get('classname','')]
    counts.update(seconds=clock()-start,passed=len(passed),historical=len(passed)-len(names),new=len(names),exit_code=code)
    require(before==pins(),'Changed source')
    save(OUT/'regression.json',dict(counts,sources=before,cases=names))
    print(counts,flush=True)
    sys.exit(code)


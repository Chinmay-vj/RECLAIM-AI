"""Combined historical and decision regression with source pins."""
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from validate_phase_9_5 import *


if __name__=='__main__':
    a = parser().parse_args()
    engine = Engine(a.operating_mode,a.acknowledge_illustrative)
    require(not MAN.exists(),'Sealed')
    prior = historical('regression.json')
    files = [k for k in prior['sources'] if k.startswith('tests/')]+['tests/test_decision95.py']
    def pins():
        return prior['sources'] | {k:v for k,v in inventory().items() if k.endswith('.py')}
    before = pins()
    require(all(digest(ROOT/k)==v for k,v in before.items()),'Source drift')
    start = clock()
    print('Combined regression 543 historical + decision tests',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'tests.xml'
        code = subprocess.call([sys.executable,'-B','-u','-m','pytest','-q','--tb=short','--junitxml',str(path),*files],cwd=ROOT)
        cases = list(ET.parse(path).iter('testcase'))
    counts = {k:sum(c.find(k) is not None for c in cases) for k in ('failure','error','skipped')}
    passed = [c for c in cases if all(c.find(k) is None for k in counts)]
    names = [c.get('name') for c in passed if 'test_decision95' in c.get('classname','')]
    counts.update(seconds=clock()-start,passed=len(passed),historical=len(passed)-len(names),new=len(names),exit_code=code)
    require(before==pins(),'Changed source')
    save(OUT/'regression.json',dict(counts,sources=before,cases=names))
    print(counts,flush=True)
    sys.exit(code)


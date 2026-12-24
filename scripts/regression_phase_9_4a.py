"""Single combined regression for the historical and new numerical interfaces."""
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from run_uncertainty_simulation import Review, OUT, ROOT, clock, digest, parser, require, write
from regression_phase_9_3a import TESTS, NEW, TEST


if __name__=='__main__':
    a = parser().parse_args()
    Review(a.operating_mode,a.acknowledge_illustrative)
    require(not (OUT/'artifact_fingerprints.json').exists(),'Sealed release')
    files = [*TESTS,NEW,TEST,'tests/test_evolution93.py','tests/test_uncertainty94.py']
    def pins():
        paths = [ROOT/f for f in files]+list((ROOT/'src/reclaim_ai/optimization/uncertainty94').glob('*.py'))
        paths += [ROOT/'scripts/run_uncertainty_simulation.py',Path(__file__).resolve()]
        return {f.relative_to(ROOT).as_posix():digest(f) for f in paths}
    before = pins()
    start = clock()
    print('Combined regression / 489 historical plus uncertainty tests',flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'results.xml'
        code = subprocess.call([sys.executable,'-u','-m','pytest','-q','--tb=short','--junitxml',str(path),*files],cwd=ROOT)
        cases = list(ET.parse(path).iter('testcase'))
    counts = {k:sum(c.find(k) is not None for c in cases) for k in ('failure','error','skipped')}
    passed = [c for c in cases if all(c.find(k) is None for k in counts)]
    names = [c.get('name') for c in passed if 'test_uncertainty94' in c.get('classname','')]
    counts.update(seconds=clock()-start,passed=len(passed),historical=len(passed)-len(names),new=len(names),exit_code=code)
    require(before==pins(),'Source drift')
    write(OUT/'regression_results.json',dict(counts,sources=before,cases=names))
    print(counts,flush=True)
    sys.exit(code)

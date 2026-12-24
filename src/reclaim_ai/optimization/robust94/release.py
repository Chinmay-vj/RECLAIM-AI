"""Portable SHA256 inventory and frozen interface reader."""
from .core import *
import jsonschema


def inventory(out=OUT):
    files = list(Path(__file__).parent.glob('*.py')) + [CFG,ROOT/'tests/test_robust94.py',
        ROOT/'scripts/run_robust_optimization.py',*(ROOT/'scripts').glob('*_phase_9_4b.py')]
    files += [f for f in out.rglob('*') if f.is_file() and f!=out/'artifact_fingerprints.json']
    return {f.relative_to(ROOT).as_posix():digest(f) for f in sorted(files)}


def verify(out,expected):
    path = out/'artifact_fingerprints.json'
    require(digest(path)==expected.lower(),'Untrusted release')
    require(load(path)==inventory(out),'File drift')


def consume(r,h,schema):
    guard(r)
    jsonschema.validate(h,schema)
    require(h['prior']==PIN and h['candidates'],'Untrusted interface')
    for k,v in h['candidates'].items():
        c = candidate(r,v['target'],v['controls'])
        require(c.label==k and c.record()['id']==v['record'] and v['roles'],'Invalid finalist')
    return len(h['candidates'])


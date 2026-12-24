"""Authenticated problem construction and reproducible, bounded designs."""
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import qmc
from ..baseline import ROOT, require
from ..problem import Context, verify_checkpoint
from ..handoff import Handoff, handoff
from ..objectives import Spec, Limit, PROFIT, BURDEN, SELECTED, BALANCE, TARGET_OPTIONS

OLD = ROOT/'reports/phase_9_2'
CONFIG = ROOT/'configs/phase_9_3a_demo.json'
PIN = 'e0bb250eeaac6634165ff65576d8b572eb143a9868b549f54c5e9f8b74b91332'
TARGETS = tuple(TARGET_OPTIONS)
PLAN = json.loads(CONFIG.read_bytes())
EXPERIMENTS = tuple('E'+str(i) for i in range(1,11))


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def authenticate(mode='SCIENTIFIC', ack=False):
    start = perf_counter()
    ctx = Context(mode,ack)
    manifest = OLD/'artifact_fingerprints.json'
    require(digest(manifest)==PIN,'Phase 9.2 manifest drift')
    pins = json.loads(manifest.read_bytes())
    for name,h in pins.items():
        require(digest(ROOT/name)==h,'Historical drift '+name)
    h = Handoff.model_validate_json((OLD/'phase_9_3_handoff.json').read_bytes())
    require(handoff(ctx.problem(h.spec))==h,'Handoff mismatch')
    audit = dict(phase91=verify_checkpoint(),phase92=len(pins),manifest=PIN,
                 phase83=json.loads((OLD/'historical_dependency_audit.json').read_bytes())['phase83_matched'],
                 handoff_equal=True,seconds=perf_counter()-start)
    return ctx,audit


def problems(ctx, mass=1000., experiments=EXPERIMENTS, target=None, custom=None):
    require(type(ctx) is Context,'Missing review authorization')
    base = ctx.problem(Spec(mode='MAX_PROFIT',mass_g=mass)).baseline
    profit = base[PROFIT]
    cost = base['expenditure']
    metal = dict(E4='GOLD',E5='COPPER',E6='SILVER',E7='BALANCED',E10='GOLD')
    cases = dict(E1=((PROFIT,),{}),E2=((PROFIT,),dict(max_resource_burden=base[BURDEN])),
                 E3=((BURDEN,),dict(min_profit_eur=profit)),
                 E7=((BALANCE,),dict(min_profit_eur=profit)),E8=((PROFIT,BURDEN),{}),
                 E9=((PROFIT,BALANCE,BURDEN),{}),
                 E10=((PROFIT,SELECTED,BURDEN),dict(max_expenditure_eur=25,min_profit_eur=23,
                                                    min_cu_recovery=.85,max_resource_burden=120)))
    for e in ('E4','E5','E6'):
        cases[e] = ((SELECTED,),dict(max_expenditure_eur=cost))
    if custom is not None:
        return {custom.target:{'custom':ctx.problem(custom)}}
    result = {}
    for e in experiments:
        require(e in cases,'Unknown experiment')
        names,limits = cases[e]
        for label in TARGETS:
            if label!=metal.get(e,label) or target and label!=target:
                continue
            spec = Spec(mode='CUSTOM',mass_g=mass,target=label,objectives=names,
                        limits=tuple(Limit(id=k,threshold=v) for k,v in limits.items()))
            result.setdefault(label,{})[e] = ctx.problem(spec)
    require(result and set(experiments)==set.union(*(set(v) for v in result.values())),
            'Incompatible experiment and target')
    return result


def compatible(a,b):
    if a.spec.target != b.spec.target and (SELECTED in a.names or
            any(r.metric==SELECTED for r in a.active)):
        return False
    return (a.spec.model_dump(exclude={'target'})==b.spec.model_dump(exclude={'target'})
            and a._model._origin==b._model._origin and a._k==b._k)


def grid(d,n,chunk):
    require(d in (2,3) and type(n) is int and 2<=n<=256 and type(chunk) is int and chunk>0,
            'Invalid grid')
    for start in range(0,n**d,chunk):
        ids = np.arange(start,min(start+chunk,n**d))
        yield np.column_stack(np.unravel_index(ids,(n,)*d))/(n-1)


@lru_cache(maxsize=4)
def sobol(d,power,seed):
    require(d in (2,3) and type(power) is int and 1<=power<=20 and type(seed) is int
            and 0<=seed<2**32,'Invalid Sobol specification')
    x = qmc.Sobol(d,scramble=True,seed=seed).random_base2(power)
    x.flags.writeable = False
    return x


def anchors(d):
    require(d in (2,3),'Invalid dimension')
    rows = list(product((0.,1.),repeat=d))
    if d==3:
        rows += [(i,.5,r) for i,r in product((0.,1.),repeat=2)]
    return np.array(rows+[(.5,)*(d-1)+(0.,)])


def full(x,target):
    require(target in TARGETS and x.ndim==2 and x.shape[1]==(2 if target=='BALANCED' else 3)
            and x.dtype.kind in 'fiu' and np.isfinite(x).all() and ((x>=0)&(x<=1)).all(),'Invalid decisions')
    return np.insert(x,1,.5,axis=1) if target=='BALANCED' else x


def active(rows,target):
    return rows[:,[1,3]] if target=='BALANCED' else rows[:,1:4]


def keys(x):
    a = np.ascontiguousarray(x+0.,dtype='<f8')
    return a.view(np.dtype((np.void,a.shape[1]*8))).ravel()


def identity(p,row):
    return sha256(p.id.encode()+keys(row[None,1:4]).tobytes()).hexdigest()


def distinct(rows):
    """Only collapse exact neutral control aliases after checking actual physics."""
    if not len(rows):
        return rows
    x = rows[:,:4].copy()
    x[x[:,2]==.5,0] = 0
    _,idx,inv = np.unique(keys(x),return_index=True,return_inverse=True)
    require(np.allclose(rows[:,4:19],rows[idx[inv.ravel()],4:19],rtol=0,atol=1e-10),'Physics collision')
    return rows[np.sort(idx)]

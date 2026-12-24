"""Atomic design checkpoints. Search data never writes into an accepted phase."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import scipy
from ..baseline import ROOT, require
from ..problem import Problem
from .space import CONFIG, PLAN, PIN, TARGETS, compatible, digest, distinct
from .engine import search, archive, quality, EMPTY

OUT = ROOT/'reports/phase_9_3a'


def write(file,obj):
    file.parent.mkdir(exist_ok=True,parents=True)
    temp = file.with_suffix(file.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(file)


def pack(file,arrays):
    file.parent.mkdir(exist_ok=True,parents=True)
    temp = file.with_suffix('.partial')
    with temp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    temp.replace(file)


def versions():
    paths = [CONFIG,*sorted(Path(__file__).parent.glob('*.py')),ROOT/'scripts/run_deterministic_optimization.py']
    return dict(source={f.relative_to(ROOT).as_posix():digest(f) for f in paths},
                checkpoint=PIN,python=sys.version,numpy=np.__version__,scipy=scipy.__version__)


def plans():
    jobs = [('grid',[n],None,'native') for n in PLAN['grid']]
    jobs += [('sobol',PLAN['powers'],seed,'native') for seed in PLAN['seeds']]
    for j,pair in enumerate(PLAN['matched']):
        jobs.extend([('grid',pair,None,'matched'),('sobol',pair,PLAN['matched_seed']+j,'matched')])
    jobs.append(('grid',[PLAN['conditional_high']],None,'conditional'))
    return jobs


def load(file,spec):
    obj = json.loads(file.read_bytes())
    data = file.with_suffix('.npz')
    require(obj['spec']==spec and digest(data)==obj['sha256'],'Incompatible or corrupt result')
    token = obj.pop('receipt')
    require(sha256(json.dumps(obj).encode()).hexdigest()==token,'Damaged receipt')
    with np.load(data,allow_pickle=False) as f:
        return obj['counts'],dict(f)


def score(p,front):
    t = perf_counter()
    result = quality(p,front)
    result['quality_seconds'] = perf_counter()-t
    return result


def execute(groups,job,index,out=OUT,chunk=16384,resume=False,replay=False,log=print):
    require(all(type(p) is Problem for g in groups.values() for p in g.values()) and groups,
            'Authenticated groups required')
    out = Path(out).resolve()
    require(out==OUT.resolve() or ROOT/'reports' not in (out,*out.parents) or OUT.resolve() in out.parents,
            'Use a fresh output outside historical reports')
    method,settings,seed,protocol = job
    matched = protocol=='matched'
    versions_now = versions()
    cache = []
    collected = {}
    for target,group in groups.items():
        d = len(next(iter(group.values())).axes)
        if matched:
            n = settings[str(d)]
            levels = [n if method=='grid' else int(np.log2(n**d))]
        else:
            levels = list(settings)
        pending = []
        prior = None
        files = {}
        for position,l in enumerate(levels):
            tag = f'J{index:02}_{position}'
            path = out/'checkpoints'/f'{tag}_{target}.json'
            spec = dict(versions=versions_now,method=method,level=l,seed=seed,protocol=protocol,
                        design=index,target=target,chunk=chunk,levels=levels,
                        problems={e:p.id for e,p in group.items()})
            files[l] = path,spec,tag
            if path.exists():
                require((resume or replay) and not pending,'Use --resume for matching sequential checkpoints')
                prior = load(path,spec)
                collected.setdefault(tag,{})[target] = (spec,*prior)
                log(f'{tag} {target} verified saved prefix',flush=True)
            else:
                require(not replay,'Missing checkpoint '+str(path))
                pending.append(l)
        if not pending:
            continue
        last = [-10.]
        def progress(done,total,counts,archives,elapsed):
            if done!=total and elapsed-last[0]<3:
                return
            last[0] = elapsed
            e = next(iter(group))
            rate = done/max(elapsed,1e-9)
            a = archives[e]
            best = ''
            if len(a) and len(group[e].names)==1:
                from .engine import values
                best = f' best={values(group[e],a)[0,0]:.7g}'
            log(f'J{index} {method} seed={seed} {target} {e} {done}/{total} {100*done/total:.1f}% '
                f'feasible={counts[e]} front={len(a)}{best} {elapsed:.2f}s {rate:.0f}/s '
                f'ETA={((total-done)/rate if rate else 0):.1f}s errors=0',flush=True)
        shared = None if matched or prior or (cache and cache[0][4]!=tuple(pending)) else cache
        for l,b,arrays in search(group,method,pending,seed,chunk,index,shared,progress,prior):
            path,spec,tag = files[l]
            t = perf_counter()
            pack(path.with_suffix('.npz'),arrays)
            h = digest(path.with_suffix('.npz'))
            b['serialization'] = perf_counter()-t
            obj = dict(spec=spec,counts=b,sha256=h)
            obj['receipt'] = sha256(json.dumps(obj).encode()).hexdigest()
            write(path,obj)
            collected.setdefault(tag,{})[target] = (spec,b,arrays)
    return collected


def pool(groups,parts):
    pooled,fronts = {},{}
    for e in sorted(set.union(*(set(g) for g in groups.values()))):
        targets = [t for t in groups if e in groups[t]]
        p = groups[targets[0]][e]
        require(all(compatible(p,groups[t][e]) for t in targets),'Incompatible archive')
        a = np.vstack([parts[t][2][e] for t in targets])
        b = np.vstack([parts[t][2]['raw_'+e] for t in targets])
        t0 = perf_counter()
        f = archive(p,distinct(a))
        raw = archive(p,distinct(b))
        elapsed = perf_counter()-t0
        fronts[e] = f
        records = [parts[t][1]['experiments'][e] for t in targets]
        feasible = sum(r['feasible'] for r in records)
        valid = sum(parts[t][1]['valid'] for t in targets)
        aliases = sum(r['neutral_feasible'] for r in records[1:])
        pooled[e] = dict(score(p,f),feasible=feasible,infeasible=valid-feasible,
            unique_feasible=feasible-aliases,feasible_fraction=feasible/valid,
            dominated_unique=feasible-aliases-len(f),merge_s=elapsed,
            neutral_aliases=aliases,premerge_rows=len(a),without_anchors=score(p,raw),
            status='KNOWN_FEASIBLE' if len(f) else 'PROVEN_INFEASIBLE' if all(r['proofs'] for r in records)
            else 'NO_FEASIBLE_IN_SAMPLE',min_cv=min(r['min_cv'] for r in records))
    return pooled,fronts


def changes(before,after):
    result = {}
    for e,a in after.items():
        b = before[e]
        metric = 'best' if a['best'] is not None else 'hv'
        tol = PLAN['stability']['absolute_hypervolume' if metric=='hv' else
            'profit_eur_per_kg' if e in ('E1','E2') else 'burden' if e=='E3' else 'recovery']
        delta = a[metric]-b[metric]
        result[e] = dict(metric=metric,delta=delta,threshold=tol,stable=abs(delta)<=tol)
    return result

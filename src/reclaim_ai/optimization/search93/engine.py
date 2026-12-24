"""Stream one design through all compatible Phase 9.2 projections."""
from collections import defaultdict
from time import perf_counter
import numpy as np
import psutil
from ..baseline import require
from ..problem import Problem
from ..constraints import _residuals
from ..objectives import PROFIT, SELECTED, BURDEN, BALANCE
from .space import TARGETS, active, full, keys, anchors, grid, sobol, distinct
from .pareto import front, hypervolume

# target, i,t,r, Phase 9.1 COLUMNS, geometric mean, design id, supplemental anchor
WIDTH = 21
COL = {PROFIT:16,BURDEN:17,BALANCE:18,SELECTED:None}
EMPTY = np.empty((0,WIDTH))


def values(p,rows):
    return rows[:,[{'Cu':4,'Au':5,'Ag':6}[p.target] if n==SELECTED else COL[n] for n in p.names]]


def archive(p,rows):
    return rows[front(values(p,rows)*p._sign)]


def quality(p,rows):
    if not len(rows):
        return dict(size=0,hv=None)
    v = values(p,rows)
    f = v*p._sign
    base = np.all(rows[:,1:4]==[.5,.5,0],axis=1)
    # Exact ordering determines the front. Use the same numerical reference for membership.
    ref = np.array([p.baseline[n] for n in p.names])*p._sign
    allowed = p.reference()['feasibility']['feasible']
    norm = p._scores({n:v[:,j] for j,n in enumerate(p.names)})[2]
    return dict(size=len(rows),objective_duplicates=len(v)-len(np.unique(keys(v))),
                minimum=v.min(0).tolist(),maximum=v.max(0).tolist(),
                best=(v[0,0].item() if len(p.names)==1 else None),
                baseline_member=bool(base.any()),baseline_feasible=allowed,
                baseline_dominated=bool(allowed and not base.any() and
                    np.any((f<=ref).all(1)&(f<ref).any(1))),
                hv=hypervolume(norm) if 2<=v.shape[1]<=3 else None)


def improvements(p,rows):
    b = p.baseline
    delta = rows[:,[16,17,18,4,5,6]]-np.array([b[k] for k in (PROFIT,BURDEN,BALANCE,'Cu','Au','Ag')])
    dp,db,dg = delta[:,:3].T
    metals = delta[:,3:]
    eps = 1e-10
    weak = (dp>=-eps)&(db<=eps)
    return dict(A=(dp>eps)&(db<=eps),B=(dp>=-eps)&(db< -eps),C=(dp>eps)&(db< -eps),
                D=weak&(dg>eps),E=weak&(metals>=-eps).all(1)&
                ((dp>eps)|(db< -eps)|(metals>eps).any(1)))


def _evaluate(p,x,design,supplement,neutral,times):
    t = perf_counter()
    u = full(x,p.spec.target)
    mask = u[:,1]==.5
    # Cache only neutral rows of the same design and immutable evidence context.
    hits = np.zeros(len(x),bool)
    a = np.empty((len(x),14))
    if mask.any() and neutral:
        cache_x,cache_a = neutral[0]
        k = keys(cache_x)
        order = k.argsort()
        want = keys(u[mask])
        ids = order[np.minimum(np.searchsorted(k[order],want),len(k)-1)]
        ok = k[ids]==want
        hits[mask] = ok
        a[hits] = cache_a[ids[ok]]
    times['dedup'] += perf_counter()-t
    t = perf_counter()
    if not hits.all():
        a[~hits] = p._model.numeric([p._decision(r) for r in x[~hits]])
    m = p._metrics(x,a)
    times['numerical'] += perf_counter()-t
    if p.spec.target=='BALANCED':
        neutral.append((u,a))
    rows = np.column_stack((np.full(len(x),TARGETS.index(p.spec.target)),u,a,m[BALANCE],
                            np.full(len(x),design),np.full(len(x),supplement)))
    return rows,m,int(hits.sum())


def search(group,method,levels,seed,chunk,design,neutral=None,progress=None,prior=None):
    """Yield cumulative prefix receipts. A grid job has one resolution."""
    require(group and all(type(p) is Problem for p in group.values()),'Authorized problems required')
    p = next(iter(group.values()))
    require(all(q._model is p._model and q.spec.mass_g==p.spec.mass_g and q.spec.target==p.spec.target
                for q in group.values()),'Incompatible physics')
    require(method in ('grid','sobol') and levels and sorted(set(levels))==list(levels)
            and type(chunk) is int and 0<chunk<=1048576,'Invalid design')
    d = len(p.axes)
    t0 = perf_counter()
    times = defaultdict(float)
    common = anchors(d)
    if method=='grid':
        require(len(levels)==1,'One grid per job')
        n = levels[0]
        require(type(n) is int and 2<=n<=256,'Invalid grid')
        extra = common[~((common*(n-1))%1==0).all(1)]
    else:
        sample = sobol(d,levels[-1],seed)
        extra = common[~np.isin(keys(common),keys(sample))]
        require(len(extra)==len(common),'Sobol anchor collision requires explicit accounting')
    times['generation'] = perf_counter()-t0
    cache = [] if neutral is None else neutral
    if cache:
        require(cache[0]==(id(p._model),p.spec.mass_g,design,method,tuple(levels),seed),'Invalid cache')
    shared = cache[1:] if cache else []
    if p.spec.target=='BALANCED':
        shared = []
    archives = {e:EMPTY for e in group}
    raw = archives.copy()
    counts = defaultdict(int)
    neutral_counts = defaultdict(int)
    neutral_total = 0
    worst = {e:np.zeros(len(q.active),dtype=int) for e,q in group.items()}
    minimum = defaultdict(lambda:float('inf'))
    qualifying = []
    seen = 0
    hits = 0
    if prior is not None:
        old,arrays = prior
        require(method=='sobol' and old['generated']<2**levels[0],'Invalid prefix')
        seen,hits,neutral_total = old['generated'],old['cache_hits'],old['neutral']
        times.update(old['times'])
        t0 -= old['elapsed']
        qualifying.append(arrays['sim'])
        for e,rec in old['experiments'].items():
            counts[e],neutral_counts[e] = rec['feasible'],rec['neutral_feasible']
            minimum[e] = rec['min_cv']
            worst[e] = np.array([rec['violations'][r.id] for r in group[e].active],dtype=int)
            archives[e],raw[e] = arrays[e],arrays['raw_'+e]
    for level in levels:
        total = level**d if method=='grid' else 2**level
        def blocks():
            if not seen and len(extra):
                yield extra,True
            if method=='grid':
                for x in grid(d,level,chunk):
                    yield x,False
            else:
                for j in range(seen,total,chunk):
                    yield sample[j:min(j+chunk,total)],False
        iterator = blocks()
        while True:
            t = perf_counter()
            block = next(iterator,None)
            times['generation'] += perf_counter()-t
            if block is None:
                break
            x,supplement = block
            rows,m,h = _evaluate(p,x,design,supplement,shared,times)
            hits += h
            neutral_total += int((rows[:,2]==.5).sum())
            if not supplement:
                seen += len(x)
            if 'E1' in group:
                qualifying.append(rows[np.logical_or.reduce(list(improvements(p,rows).values()))])
            for e,q in group.items():
                t = perf_counter()
                if q.target:
                    m[SELECTED] = m[q.target]
                g,cv = _residuals(m,q.active,len(x))
                good = cv==0
                worst[e] += (g>1e-10).sum(0)
                minimum[e] = min(minimum[e],float(cv.min()))
                counts[e] += int(good.sum())
                valid = rows[good]
                neutral_counts[e] += int((valid[:,2]==.5).sum())
                times['filter'] += perf_counter()-t
                t = perf_counter()
                local = archive(q,valid)
                if not supplement:
                    raw[e] = archive(q,np.vstack((raw[e],local)))
                if supplement or len(extra):
                    archives[e] = archive(q,np.vstack((archives[e],local)))
                else:
                    archives[e] = raw[e]
                times['pareto'] += perf_counter()-t
            if progress:
                progress(seen,total,counts,archives,perf_counter()-t0)
        require(seen==total,'Incomplete design')
        if p.spec.target=='BALANCED' and neutral is not None:
            neutral[:] = [(id(p._model),p.spec.mass_g,design,method,tuple(levels),seed),
                          (np.vstack([z[0] for z in shared]),np.vstack([z[1] for z in shared]))]
        info = {}
        for e,q in group.items():
            info[e] = dict(feasible=counts[e],neutral_feasible=neutral_counts[e],
                           infeasible=seen+len(extra)-counts[e],
                           violations=dict(zip([r.id for r in q.active],worst[e].tolist())),
                           min_cv=minimum[e],proofs=q.proofs,problem_id=q.id,
                           status='PROVEN_INFEASIBLE' if q.proofs else 'KNOWN_FEASIBLE' if counts[e]
                           else 'NO_FEASIBLE_IN_SAMPLE')
            require(not(q.proofs and counts[e]),'Certificate contradiction')
        pause = perf_counter()
        yield level,dict(generated=seen,anchors=len(common),additional=len(extra),
                         attempted=seen+len(common),duplicate_decisions=len(common)-len(extra),
                         valid=seen+len(extra),neutral=neutral_total,invalid=0,cache_hits=hits,evaluated=seen+len(extra)-hits,
                         experiments=info,times=dict(times),elapsed=perf_counter()-t0,
                         peak_bytes=psutil.Process().memory_info().peak_wset),(
            archives | {'raw_'+e:a for e,a in raw.items()} |
            {'sim':np.vstack(qualifying) if qualifying else EMPTY})
        t0 += perf_counter()-pause

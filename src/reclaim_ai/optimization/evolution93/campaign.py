"""Repeated independent searches and matched finite designs."""
from scipy.spatial import cKDTree
from .engine import *
from ..search93.engine import improvements


def select(groups,e,target=None):
    ps = [g[e] for k,g in groups.items() if e in g and (not target or target==k)]
    require(ps and all(compatible(ps[0],q) for q in ps),'Incompatible merge')
    return ps


def run_search(groups,out,sizes=(64,128),cases=CASES,seeds=SEEDS,target=None,**options):
    results = {}
    for n in sizes:
        for e in cases:
            for seed in seeds:
                for p in select(groups,e,target):
                    name = f'{e}_{n}_{seed}_{p.spec.target}'
                    rec,data = evolution(p,e,n,options.get('generations') or n,seed,
                        out/'checkpoints'/(name+'.npz'),**{k:v for k,v in options.items() if k!='generations'})
                    pop = data['rows'][data['ids']]
                    ok = data['feasible'][data['ids']]
                    results[name] = dict(summary=rec['history'][-1],spec=p.metadata(),
                        classification='ILLUSTRATIVE_SYNTHETIC_RESPONSE',scientific_eligible=False,
                        population=quality(p,archive(p,distinct(pop[ok]))),external=quality(p,data['external']),
                        baseline=p.reference()['metrics'],seed=seed,algorithm='NSGA-II',
                        status='PROVEN_INFEASIBLE' if p.proofs else 'FEASIBLE' if len(data['external'])
                        else 'NO_FEASIBLE_IN_SAMPLE')
    return results


def design(d,n,method,seed,e,target):
    if method=='Sobol':
        child = int(np.random.SeedSequence([seed,int(e[1:]),target,n,n,2]).generate_state(1)[0])
        return sobol(d,12 if n==64 else 14,child),child
    shape = [n,n] if d==2 else ([16]*3 if n==64 else
              {'Grid':[16,32,32],'Grid25':[25]*3,'Grid26':[26]*3}[method])
    return np.indices(shape).reshape(d,-1).T/(np.array(shape)-1),shape


def jobs():
    for n in (64,128):
        for e in CASES:
            for method in ['NSGA','Sobol','Grid']+(['Grid25','Grid26'] if n==128 else []):
                for seed in SEEDS if method in ('NSGA','Sobol') else [0]:
                    yield n,e,method,seed,f'{e}_{n}_{method}_{seed}'


def compare(groups,out):
    results = {}
    for n,e,method,seed,name in jobs():
        print('Comparison',name,flush=True)
        file = out/'fronts'/(name+'.npz')
        receipt = file.with_suffix('.json')
        ps = select(groups,e)
        sig = dict(search=signature(ps[0],dict(name=name)),comparison=digest(Path(__file__)))
        if receipt.exists():
            result = read(receipt)
            require(result['signature']==sig and digest(file)==result['sha256'],'Comparison drift')
            results[name] = result
            continue
        blocks,extras,populations,streams = [],[],[],[]
        seconds = 0.
        times = defaultdict(float)
        for p in ps:
            d = len(p.axes)
            code = TARGETS.index(p.spec.target)
            if method=='NSGA':
                rec,data = evolution(p,e,n,n,seed,out/'checkpoints'/f'{e}_{n}_{seed}_{p.spec.target}.npz',replay=True)
                seconds += rec['seconds']
                streams.append(rec['signature']['config']['stream'])
                populations.append(data['rows'][data['ids']][data['feasible'][data['ids']]])
                for key,v in rec['timings'].items():
                    times[key] += v
            else:
                t = clock()
                x,stream = design(d,n,method,seed,e,code)
                streams.append(stream)
                data = evaluate(p,x,0,times)
                seconds += clock()-t
            blocks.append(data)
            t = clock()
            extras.append(evaluate(p,anchors(d),0,times,True))
            seconds += clock()-t
        start = clock()
        p = ps[0]
        rows = np.vstack([b['rows'] for b in blocks])
        ok = np.concatenate([b['feasible'] for b in blocks])
        extra = np.vstack([b['rows'] for b in extras])
        valid = np.vstack([b['rows'][b['feasible']] for b in extras])
        generated = distinct(rows)
        together = distinct(np.vstack((rows,extra)))
        raw = archive(p,distinct(rows[ok]))
        merged = archive(p,distinct(np.vstack((raw,valid))))
        final = archive(p,distinct(np.vstack(populations))) if populations else rows[:0]
        merge = clock()-start
        t = clock()
        q = quality(p,merged)
        hv_time = clock()-t
        z = normalize(p,merged)
        distances = cKDTree(z).query(z,k=2)[0][:,1]
        result = dict(signature=sig,e=e,method=method,seed=seed,n=n,streams=streams,nominal=len(rows),
            feasible_fraction=float(ok.mean()),unique=len(generated),duplicates=len(rows)-len(generated),
            unique_outcomes=len(np.unique(keys(rows[:,4:19]))),anchors=len(extra),
            anchor_duplicates=len(extra)+len(generated)-len(together),cache_hits=0,regeneration=0,
            actual=len(rows)+len(extra),physical_failures=0,generated=quality(p,raw),
            final=quality(p,final),anchored=q,spacing_mean=float(distances.mean()),
            spacing_sd=float(distances.std()),improvements={k:int(v.sum()) for k,v in improvements(p,merged).items()},
            search_seconds=seconds,merge_seconds=merge,quality_seconds=hv_time,
            total_seconds=seconds+merge+hv_time,per_second=(len(rows)+len(extra))/seconds,
            peak_MiB=peak(),timings=dict(times))
        pack(file,dict(rows=merged,generated=raw,final=final,normalized=z,original=values(p,merged),
                       F=values(p,merged)*p._sign,anchors=extra))
        result['sha256'] = digest(file)
        write(receipt,result)
        results[name] = result
    return results

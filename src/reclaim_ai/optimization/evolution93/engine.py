"""Authenticated search and generation-boundary receipts."""
from collections import defaultdict
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import psutil
from ..baseline import ROOT, require
from ..problem import Problem
from ..constraints import _residuals
from ..search93.space import (TARGETS, digest, anchors, keys, active, distinct,
                              authenticate, problems, compatible, sobol)
from ..search93.engine import _evaluate, values, archive, quality
from ..search93.pareto import front, hypervolume
from ..search93.campaign import write, pack, versions
from .operators import survive, offspring

OLD = ROOT/'reports/phase_9_3a'
OUT = ROOT/'reports/phase_9_3b'
PIN = '6dda43b942f50f4a373bbf7771375e9232f468313766b5a682a80bea2c3e99e2'
SEEDS = [42,7,19,73,101]
CASES = ['E8','E9','E10']


def read(path):
    return json.loads(path.read_bytes())


def setup(mode,ack):
    t = clock()
    ctx, info = authenticate(mode,ack)
    manifest = OLD/'artifact_fingerprints.json'
    require(digest(manifest)==PIN,'9.3A manifest drift')
    pins = read(manifest)
    require(len(pins)==349,'Historical count')
    for path,h in pins.items():
        require(digest(ROOT/path)==h,'Historical drift '+path)
    groups = problems(ctx)
    hand = read(OLD/'phase_9_3b_handoff.json')
    require(hand['problem_ids']=={k:{e:p.id for e,p in g.items()} for k,g in groups.items()}
            and hand['reference']==1.1 and hand['targets']==list(TARGETS),'Incompatible handoff')
    info.update(phase93a=len(pins),pin=PIN,total_seconds=clock()-t)
    return ctx,groups,info


def peak():
    m = psutil.Process().memory_info()
    return getattr(m,'peak_wset',m.rss)/2**20


def evaluate(p,x,g,times,anchor=False):
    require(type(p) is Problem,'Authenticated problem required')
    start = clock()
    rows,m,_ = _evaluate(p,x,g,anchor,[],times)
    raw,f,z = p._scores(m)
    G,cv = _residuals(m,p.active,len(x))
    times['evaluation'] += clock()-start
    return dict(rows=rows,original=raw,F=f,normalized=z,G=G,CV=cv,feasible=cv==0)


def normalize(p,rows):
    return p._scores(dict(zip(p.names,values(p,rows).T)))[2]


def signature(p,config):
    require(type(p) is Problem,'Review required')
    return dict(config=config,problem=p.id,model=PIN,environment=versions(),
                source={name:digest(Path(__file__).with_name(name)) for name in ('engine.py','operators.py')})


def restore(p,path,config):
    spec = signature(p,config)
    receipt = read(path.with_suffix('.json'))
    checksum = receipt.pop('checksum')
    require(checksum==sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest(),'Receipt corruption')
    require(receipt['signature']==spec and digest(path)==receipt['sha256'],'Stale or corrupted checkpoint')
    with np.load(path,allow_pickle=False) as z:
        data = dict(z)
    g,n = receipt['generation'],config['n']
    require(1<=g<=config['generations'] and receipt['complete']==(g==config['generations'])
            and len(receipt['history'])==g and len(data['ids'])==n and
            all(len(data[k])==g*n for k in ('rows','F','original','normalized','CV','G','feasible'))
            and len(data['rank'])==len(data['crowding'])==n and data['external'].ndim==2,
            'Partial checkpoint')
    return receipt,data


def evolution(p,e,n,total,seed,path,interval=32,resume=False,replay=False,
              pc=.9,pm=None,eta=15.,mutation_eta=20.,stop=None):
    require(type(p) is Problem and e in CASES and type(n) is int and 2<=n<=512 and n%2==0
            and type(total) is int and total>=1 and type(seed) is int and 0<=seed<2**32
            and interval>0 and 0<=pc<=1 and (pm is None or 0<=pm<=1)
            and 0<eta<=1000 and 0<mutation_eta<=1000,'Invalid configuration')
    stream = [seed,int(e[1:]),TARGETS.index(p.spec.target),n,total,1]
    config = dict(e=e,target=p.spec.target,n=n,generations=total,stream=stream,
                  pc=pc,pm=pm,eta=eta,mutation_eta=mutation_eta,interval=interval)
    sig = signature(p,config)
    rng = np.random.default_rng(stream)
    start = clock()
    d = len(p.axes)
    history,blocks,seen = [],[],set()
    times = defaultdict(float)
    prior = 0.
    receipt_path = path.with_suffix('.json')
    if replay or path.exists() or receipt_path.exists():
        require(resume or replay,'Existing run. Use resume or another destination')
        receipt,data = restore(p,path,config)
        if receipt['complete']:
            print('Verified',path.stem,flush=True)
            return receipt,data
        require(not replay,'Incomplete replay')
        rng.bit_generator.state = receipt['rng']
        history = receipt['history']
        prior = receipt['seconds']
        times.update(receipt['timings'])
        ids,r,c = (data.pop(k) for k in ('ids','rank','crowding'))
        data.pop('external')
        blocks.append(data)
        previous = {k:v[ids] for k,v in data.items()}
        pop = previous['rows']
        seen.update(keys(active(data['rows'],p.spec.target)).tolist())
    for g in range(len(history)+1,total+1):
        t = clock()
        if g==1:
            x = rng.random((n,d))
            times['initialization'] += clock()-t
        else:
            x = offspring(active(pop,p.spec.target),r,c,rng,times,pc,pm,eta,mutation_eta)
        before = len(seen)
        seen.update(keys(x).tolist())
        block = evaluate(p,x,g,times)
        blocks.append(block)
        if g==1:
            combined = block
            candidates = np.arange(n)
        else:
            combined = {k:np.concatenate((previous[k],v)) for k,v in block.items()}
            candidates = np.r_[ids,np.arange((g-1)*n,g*n)]
        chosen,r,c = survive(combined['F'],combined['CV'],n,rng,times)
        ids = candidates[chosen]
        previous = {k:v[chosen] for k,v in combined.items()}
        pop = previous['rows']
        ok = previous['feasible']
        t = clock()
        hv = hypervolume(previous['normalized'][ok])
        times['hv'] += clock()-t
        valid = block['rows'][block['feasible']]
        best = history[-1]['best'][:] if history else [None]*3
        for j,col in enumerate([16,17,18 if e=='E9' else 5]):
            if len(valid) and (j<2 or e!='E8'):
                fn = min if j==1 else max
                v = float(fn(valid[:,col]))
                best[j] = v if best[j] is None else fn(v,best[j])
        save = g%interval==0 or g==total or g==stop
        ext_hv = None
        if save or g==1:
            t = clock()
            data = {k:np.concatenate([b[k] for b in blocks]) for k in block}
            ext = archive(p,distinct(data['rows'][data['feasible']]))
            times['archive'] += clock()-t
            t = clock()
            ext_hv = hypervolume(normalize(p,ext))
            times['hv'] += clock()-t
        elapsed = prior+clock()-start
        item = dict(g=g,total=total,generated=g*n,evaluations=g*n,unique=len(seen),
                    duplicate_rate=(n+before-len(seen))/n,feasible=int(ok.sum()),fraction=float(ok.mean()),
                    generated_feasible=int(block['feasible'].sum()),physical_failures=0,
                    violations=(previous['G']>1e-10).sum(0).tolist(),min_cv=float(previous['CV'].min()),
                    mean_cv=float(previous['CV'].mean()),nd=int(((r==0)&ok).sum()),best=best,
                    diversity=float(pop[:,1:4].std(0).mean()),population_hv=hv,external_hv=ext_hv,
                    elapsed=elapsed,eta=elapsed*(total-g)/g,per_second=g*n/elapsed)
        history.append(item)
        if save or g==1:
            print(e,p.spec.target,'seed',seed,'N',n,'generation',g,'/',total,'budget',n*total,item,flush=True)
        if save:
            data.update(ids=ids,rank=r,crowding=c,external=ext)
            t = clock()
            pack(path,data)
            h = digest(path)
            times['serialization'] += clock()-t
            receipt = dict(signature=sig,sha256=h,generation=g,complete=g==total,history=history,
                           rng=rng.bit_generator.state,timings=dict(times),seconds=prior+clock()-start,
                           peak_MiB=peak())
            write(receipt_path,dict(receipt,checksum=sha256(json.dumps(receipt,sort_keys=True).encode()).hexdigest()))
            print('Saved',path.name,flush=True)
            if g==stop or g==total:
                return receipt,data



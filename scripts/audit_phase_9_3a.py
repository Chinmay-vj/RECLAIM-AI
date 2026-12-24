"""Independent first-front oracle and detailed review-only solution audit."""
from time import perf_counter
from collections import defaultdict
import numpy as np
from run_deterministic_optimization import TARGETS,active,identity,CLASS
from reclaim_ai.optimization.baseline import require
from reclaim_ai.optimization.response_model import columns
from reclaim_ai.optimization.search93.engine import values,improvements,quality
from reclaim_ai.optimization.search93.space import keys,distinct


def independent(f):
    """Lexicographic divide-and-conquer cross-check, independent of Fenwick trees."""
    u,inv = np.unique(f,axis=0,return_inverse=True)
    if f.shape[1]==1:
        return np.flatnonzero(f[:,0]==f[:,0].min())
    if f.shape[1]==2:
        return np.flatnonzero((u[:,1]<np.r_[np.inf,np.minimum.accumulate(u[:-1,1])])[inv.ravel()])
    require(f.shape[1]==3,'Campaign oracle supports up to three columns')
    keep = np.ones(len(u),bool)
    def split(start,stop):
        if stop-start<=48:
            a = u[start:stop]
            keep[start:stop] &= ~np.triu((a[:,None,1:]<=a[None,:,1:]).all(2),1).any(0)
            return
        mid = (start+stop)//2
        left,right = u[start:mid],u[mid:stop]
        idx = left[:,1].argsort()
        y = left[idx,1]
        z = np.r_[np.inf,np.minimum.accumulate(left[idx,2])]
        keep[mid:stop] &= right[:,2]<z[np.searchsorted(y,right[:,1],side='right')]
        split(start,mid)
        split(mid,stop)
    split(0,len(u))
    return np.flatnonzero(keep[inv.ravel()])


def certificates(groups,fronts,union):
    results = {}
    for e,f in fronts.items():
        p = next(g[e] for g in groups.values() if e in g)
        rows = distinct(np.vstack(union[e]))
        ids = independent(values(p,rows)*p._sign)
        require(np.array_equal(np.sort(keys(f[:,:4])),np.sort(keys(rows[ids,:4]))),'Oracle mismatch '+e)
        results[e] = dict(unique_local_survivors=len(rows),independent=len(ids),reported=len(f),matched=True)
    return results


def audit(groups,fronts,sim,extra):
    t = perf_counter()
    errors = defaultdict(float)
    scalar = []
    records = {}
    def check(key,a,b):
        delta = float(np.max(np.abs(np.asarray(a)-np.asarray(b)),initial=0.))
        require(delta<=1e-10,'Validation mismatch '+key+' '+str(delta))
        errors[key] = max(errors[key],delta)
    def detail(e,row,reason):
        target = TARGETS[int(row[0])]
        p = groups[target][e]
        x = active(row[None,:],target)
        s = p.evaluate_candidate(x[0])
        b = p.evaluate_batch(x)
        require(s['feasibility']['feasible'] and b.feasible[0] and
                s['metadata']['classification']==CLASS and s['feasibility']['authorized']
                and not s['metadata']['scientific_eligible'],'Ineligible solution')
        for k in ('F','normalized','original'):
            check(k,s[k],getattr(b,k)[0])
        check('G',[v['signed'] for v in s['feasibility']['constraints'].values()],b.G[0])
        check('CV',s['feasibility']['aggregate'],b.CV[0])
        m = s['metrics']
        check('archive',[m[k] for k in ['Cu','Au','Ag','gross','payable','expenditure',
              'operating_profit','resource_burden','balanced_recovery']],row[[4,5,6,13,14,15,16,17,18]])
        state = s['comparison']['candidate']
        for j,k in enumerate(('Cu','Au','Ag')):
            check('metal_g',float(state['recovered_g'][k]),row[j+7])
            check('loss_g',float(state['unrecovered_g'][k]),row[j+10])
        delta = s['changes']
        change = dict(profit_eur=delta['operating_profit'],profit_percent=m['profit_gain_percent'],
            recovery_pp={k:100*delta[k] for k in ('Cu','Au','Ag','balanced_recovery')},
            recovered_g={k:float(state['contained_g'][k])*delta[k] for k in ('Cu','Au','Ag')},
            tracked_gain_g=delta['tracked'],loss_reduction_g=-delta['loss'],
            expenditure_eur=delta['expenditure'],burden_reduction_percent=m['burden_reduction'])
        item = dict(experiment=e,id=identity(p,row),problem=p.id,reason=reason,design=int(row[19]),
                    supplemental=bool(row[20]),target=target,x=x[0].tolist(),full=row[1:4].tolist(),mass_g=p.spec.mass_g,
                    metrics=m,recovered_g=row[7:10].tolist(),original=s['original'],F=s['F'],
                    normalized=s['normalized'],feasibility=s['feasibility'],change=change)
        scalar.append(item)
        return item
    for e,f in fronts.items():
        p = next(g[e] for g in groups.values() if e in g)
        v = values(p,f)
        for j,target in enumerate(TARGETS):
            block = f[f[:,0]==j]
            if not len(block):
                continue
            q = groups[target][e]
            x = active(block,target)
            b = q.evaluate_batch(x,8192)
            require(b.feasible.all() and (b.CV==0).all(),'Front feasibility')
            check('batch_original',values(q,block),b.original)
            check('batch_F',values(q,block)*q._sign,b.F)
            check('mass',block[:,7:10]+block[:,10:13],q._mass)
            check('gross',block[:,7:10]@np.asarray(q._prices)/1000,block[:,13])
            check('payable',block[:,13]*.95,block[:,14])
            check('profit',block[:,14]-block[:,15],block[:,16])
            check('balanced',np.cbrt(block[:,4:7].prod(1)),block[:,18])
            check('recovery',block[:,7:10]/q._mass,block[:,4:7])
            # Recheck archived non-objective fields against the physical model.
            q._metrics(x,block[:,4:18])
        ids = sorted(set(v.argmin(0).tolist()+v.argmax(0).tolist()+
                     np.linspace(0,len(f)-1,min(21,len(f)),dtype=int).tolist()))
        records[e] = [detail(e,f[i],'winner' if v.shape[1]==1 else 'front audit') for i in ids]
        print('Verified',e,len(f),'vectorized,',len(ids),'detailed',flush=True)
    for e,row,reason in extra:
        detail(e,row,reason)
    masks = improvements(groups['BALANCED']['E1'],sim)
    tests = {}
    for k,mask in masks.items():
        sub = sim[mask]
        tests[k] = dict(count=len(sub))
        if len(sub):
            extrema = {'profit':16,'burden':17,'balanced':18,'Cu':4,'Au':5,'Ag':6}
            tests[k]['representatives'] = {name:detail('E1',sub[np.argmin(sub[:,j]) if j==17 else
                 np.argmax(sub[:,j])],'criterion '+k+' '+name) for name,j in extrema.items()}
    return dict(vector_rows=sum(map(len,fronts.values())),scalar_count=len(scalar),
                seconds=perf_counter()-t,errors=dict(errors),records=scalar),records,tests

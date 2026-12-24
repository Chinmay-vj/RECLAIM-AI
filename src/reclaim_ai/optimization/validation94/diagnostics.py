"""Paired resampling and counterfactual simulations on the fixed primary rows."""
from .evaluation import *
from ..robust94.core import fitness,efficient,interval


def data_for(r,p,b,cs):
    data = {}
    for a,c in cs.items():
        obj = checkpoint(CP/f'main_{a}.json',sign('main_'+a,c.label,b.meta['id']))
        data[a] = unpack(CP/f'main_{a}.npz',obj['hash'])
        require(set(data[a])==set(SAVE) and all(x.shape==(b.n,) for x in data[a].values()),'Archive dimensions')
    return data


def diagkey(name):
    return sign(digest(Path(__file__)),name)


def bootstrap(data,p,path):
    key = diagkey('bootstrap')
    rng = np.random.default_rng(p['bootstrap_seed'])
    names = p['bootstrap']
    x = [data[a]['operating_profit'] for a in names]
    vals,elapsed,pilot = [],0.,0.
    if path.exists():
        old = checkpoint(path,key)
        vals,elapsed,pilot = old['values'],old['seconds'],old['pilot_seconds']
        rng.bit_generator.state = old['rng']
    start = clock()
    for j in range(len(vals)+1,p['replicates']+1):
        idx = rng.integers(len(x[0]),size=len(x[0]))
        vals.append([cvar(v[idx]) for v in x])
        if j==p['pilot']:
            pilot = clock()-start
            print('Pilot',j,'seconds',pilot,'projected',pilot*p['replicates']/j,flush=True)
        if j%25==0 or j==p['replicates'] or j==p['pilot']:
            checkpoint(path,key,dict(values=vals,rng=rng.bit_generator.state,seconds=elapsed+clock()-start,pilot_seconds=pilot))
            if j%100==0 or j==p['pilot']:
                progress(4,'Paired bootstrap '+path.name,j,p['replicates'],start,len(idx),f'{j} replicates')
    return checkpoint(path,key)


def transformed(d,c,b,p,k,w):
    i,t,r = c.controls
    t -= .5
    cost = p['costs']
    processing = cost['processing']*(1+k['cost_i']*(i*i-.25)+k['cost_p']*t*t+k['cost_r']*(w*r+(1-w)*r*r))
    charge = (sum(cost.values())-cost['processing']+processing)*(b.raw[:,0]/1000)
    burden = 100*(1+k['burden_i']*(i-.5)+k['burden_p']*abs(t)+k['burden_r']*r)
    return d | dict(operating_profit=d['operating_profit']+(d['expenditure']-charge),expenditure=charge,
                    resource_burden=np.full(b.n,burden))


def summarize_model(d,c):
    x = d['operating_profit']
    s = dict(profit=x.mean(),tail=cvar(x),balanced=d['balanced_recovery'].mean(),Au=d['Au'].mean(),
             burden=d['resource_burden'][0],expenditure=d['expenditure'].mean())
    if c.problem.active:
        ok = np.ones(len(x),bool)
        for rule in c.problem.active:
            ok &= (d[rule.metric]-rule.threshold)*(1 if rule.direction=='upper' else -1)<=rule.tolerance
        lo,hi = interval(int(ok.sum()),len(ok))
        s['chance'] = dict(p=ok.mean(),lo=lo,hi=hi,vacuous=False,mean=0.)
    return s


def members(rows,e):
    ids = [k for k,v in rows.items() if e not in ('R8','R9') or 'chance' in v]
    f,cv = fitness([rows[k] for k in ids],e)
    return [ids[j] for j in efficient(f,cv)]


def contrasts(base,rows):
    def changes(m):
        a,b = [np.array([v[k][m] for k in base]) for v in (base,rows)]
        return int(np.triu(np.subtract.outer(a,a)*np.subtract.outer(b,b)<0).sum())
    return dict(profit_reversals=changes('profit'),tail_reversals=changes('tail'),
        delta={k:{m:v[m]-base[k][m] for m in ('profit','tail','balanced','burden','expenditure')} for k,v in rows.items()},
        changed={str(t):[k for k,v in rows.items() if 'chance' in v and
            (v['chance']['lo']>=t)!=(base[k]['chance']['lo']>=t)] for t in LEVELS},
        front_changes={e:sorted(set(members(base,e))^set(members(rows,e))) for e in ('R4','R6','R8','R9')})


def sensitivity(r,b,cs,data,p):
    start = clock()
    jobs = [(k,0.) for k in p['profiles']]+[('nominal',w) for w in p['weights'][1:]]
    results = {}
    for i,(profile,w) in enumerate(jobs,1):
        name = profile if not w else 'blend_'+str(w)
        path = CP/('sensitivity_'+name+'.json')
        key = diagkey(name)
        if not path.exists():
            t = clock()
            k = p['profiles'][profile]
            fresh = any(k[m]!=p['profiles']['nominal'][m] for m in ('strength','tilt','coupling','rate'))
            if fresh:
                byid = {c.label:a for a,c in cs.items()}
                rows = {byid[c.label]:summarize_model(d,c) for c,d in batches(r,b,list(cs.values()),cb=1,sb=4096,profile=profile)}
            else:
                rows = {a:summarize_model(transformed(data[a],c,b,p,k,w),c) for a,c in cs.items()}
            if i==1:
                for a,v in rows.items():
                    require(abs(v['profit']-data[a]['operating_profit'].mean())<=1e-10,'Nominal drift')
                    if 'chance' in v:
                        require(v['chance']['p']==data[a]['feasible'].mean(),'Nominal mask drift')
            checkpoint(path,key,dict(rows=rows,seconds=clock()-t,fresh=fresh,
                    **contrasts(results['nominal']['rows'] if i>1 else rows,rows)))
        results[name] = checkpoint(path,key)
        progress(5,'Profile '+name,i,len(jobs),start,len(cs)*b.n,'checkpoint '+path.name)
    return results

